// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <winerror.h>
#endif

#include <gtest/gtest.h>

#include "config.h"
#include "engine/kv_cache_format.h"
#include "engine_test_helpers.h"
#include "models/io/kv_cache.h"
#include "models/model_state_manifest.h"
#include "models/model_type.h"
#include "models/paged_cache_graph.h"
#include "models/qwen4_decode_device.h"
#include "models/qwen4_dflash_prompt.h"
#include "models/qwen4_graph.h"
#include "models/qwen4_ort_env.h"
#include "models/qwen4_replay_geometry.h"
#include "scoped-environment-variable.h"
#include "span.h"

namespace Generators::test {

namespace {

std::filesystem::path MakeScratchDir(const std::string& suffix) {
  const auto dir = std::filesystem::temp_directory_path() / ("genai_qwen4_graph_" + suffix);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::filesystem::path WriteFile(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out{path, std::ios::binary};
  out << text;
  return path;
}

struct MockPlaneTracker {
  enum class DeviceAlias { kBiased,
                           kFails,
                           kNull,
                           kIdentity };

  static inline int alloc_calls = 0;
  static inline int fail_on_alloc_call = -1;
  static inline DeviceAlias device_alias = DeviceAlias::kBiased;
  static inline std::vector<void*> live_device_ptrs;
  static inline std::vector<void*> registered_host_ptrs;  // accepted registrations only
  static inline std::vector<void*> unregistered_host_ptrs;
  static inline std::vector<std::pair<uintptr_t, uintptr_t>> live_host_ranges;
  static inline std::vector<uintptr_t> alias_queries;  // every host pointer a device alias was requested for
  static inline int rejected_host_registrations = 0;
  // CUDA's current device is per thread; the calls that create CUDA state record the device of the thread they ran on.
  static inline thread_local int current_device = 0;
  static inline std::mutex device_uses_mutex;
  static inline std::vector<std::pair<std::string, int>> device_uses;
  static constexpr uintptr_t kDevBias = 0x200000u;
  static constexpr int kHostMemoryAlreadyRegistered = 712;  // cudaErrorHostMemoryAlreadyRegistered

  static void Reset(int fail_alloc = -1) {
    for (void* p : live_device_ptrs) std::free(p);
    live_device_ptrs.clear();
    registered_host_ptrs.clear();
    unregistered_host_ptrs.clear();
    live_host_ranges.clear();
    alias_queries.clear();
    rejected_host_registrations = 0;
    current_device = 0;
    {
      std::lock_guard<std::mutex> lock(device_uses_mutex);
      device_uses.clear();
    }
    alloc_calls = 0;
    fail_on_alloc_call = fail_alloc;
    device_alias = DeviceAlias::kBiased;
  }

  static void RecordDeviceUse(const char* call) {
    std::lock_guard<std::mutex> lock(device_uses_mutex);
    device_uses.emplace_back(call, current_device);
  }

  static const char* ErrorString(int) { return "mock cuda error"; }
  static int SetDevice(int device) {
    current_device = device;
    return 0;
  }
  static int DeviceAlloc(void** p, size_t bytes) {
    ++alloc_calls;
    if (fail_on_alloc_call > 0 && alloc_calls == fail_on_alloc_call) return 2;  // cudaErrorMemoryAllocation
    *p = std::calloc(1, bytes ? bytes : 16);
    live_device_ptrs.push_back(*p);
    return 0;
  }
  static int DeviceFree(void* p) {
    auto it = std::find(live_device_ptrs.begin(), live_device_ptrs.end(), p);
    if (it != live_device_ptrs.end()) {
      live_device_ptrs.erase(it);
      std::free(p);
    }
    return 0;
  }
  static int HostAlloc(void** p, size_t bytes) {
    RecordDeviceUse("host_alloc");
    *p = std::calloc(1, bytes ? bytes : 16);
    return 0;
  }
  static int HostFree(void* p) {
    std::free(p);
    return 0;
  }
  // Like cudaHostRegister, refuses a range that overlaps one that is still registered.
  static int HostRegister(void* p, size_t bytes, unsigned) {
    const auto begin = reinterpret_cast<uintptr_t>(p);
    const auto end = begin + bytes;
    for (const auto& [live_begin, live_end] : live_host_ranges) {
      if (begin < live_end && live_begin < end) {
        ++rejected_host_registrations;
        return kHostMemoryAlreadyRegistered;
      }
    }
    live_host_ranges.emplace_back(begin, end);
    registered_host_ptrs.push_back(p);
    return 0;
  }
  static int HostUnregister(void* p) {
    const auto begin = reinterpret_cast<uintptr_t>(p);
    live_host_ranges.erase(std::remove_if(live_host_ranges.begin(), live_host_ranges.end(),
                                          [begin](const auto& range) { return range.first == begin; }),
                           live_host_ranges.end());
    unregistered_host_ptrs.push_back(p);
    return 0;
  }
  static int HostGetDevicePointer(void** dp, void* hp, unsigned) {
    const auto host = reinterpret_cast<uintptr_t>(hp);
    alias_queries.push_back(host);
    switch (device_alias) {
      case DeviceAlias::kFails:
        return 1;  // cudaErrorInvalidValue
      case DeviceAlias::kNull:
        *dp = nullptr;
        return 0;
      case DeviceAlias::kIdentity:
      case DeviceAlias::kBiased:
        break;
    }
    // Like the real call, only memory that lies in a registered range has a device address.
    const bool registered = std::any_of(live_host_ranges.begin(), live_host_ranges.end(), [host](const auto& range) {
      return range.first <= host && host < range.second;
    });
    if (!registered) return 1;
    *dp = device_alias == DeviceAlias::kIdentity ? hp : reinterpret_cast<void*>(host + kDevBias);
    return 0;
  }
  static int DeviceMemset(void* p, int v, size_t bytes, void*) {
    std::memset(p, v, bytes);
    return 0;
  }
  static int MemcpyH2D(void* dst, const void* src, size_t bytes, void*) {
    std::memcpy(dst, src, bytes);
    return 0;
  }
  static int StreamCreate(void** s) {
    RecordDeviceUse("stream_create");
    *s = reinterpret_cast<void*>(uintptr_t{1});
    return 0;
  }
  static int StreamDestroy(void*) { return 0; }
  static int StreamSync(void*) { return 0; }
};

void InitMockPlane(Qwen4Plane& plane, int fail_alloc = -1) {
  MockPlaneTracker::Reset(fail_alloc);
  plane.error_string = &MockPlaneTracker::ErrorString;
  plane.set_device = &MockPlaneTracker::SetDevice;
  plane.device_alloc = &MockPlaneTracker::DeviceAlloc;
  plane.device_free = &MockPlaneTracker::DeviceFree;
  plane.host_alloc = &MockPlaneTracker::HostAlloc;
  plane.host_free = &MockPlaneTracker::HostFree;
  plane.host_register = &MockPlaneTracker::HostRegister;
  plane.host_unregister = &MockPlaneTracker::HostUnregister;
  plane.host_get_device_pointer = &MockPlaneTracker::HostGetDevicePointer;
  plane.device_memset = &MockPlaneTracker::DeviceMemset;
  plane.memcpy_h2d = &MockPlaneTracker::MemcpyH2D;
  plane.stream_create = &MockPlaneTracker::StreamCreate;
  plane.stream_destroy = &MockPlaneTracker::StreamDestroy;
  plane.stream_sync = &MockPlaneTracker::StreamSync;
}

}  // namespace

// ---- config ----------------------------------------------------------------------------------

TEST(Qwen4GraphConfigTest, DefaultsAreUnconfigured) {
  Config config;
  EXPECT_FALSE(config.model.qwen4_graph.IsConfigured());
  EXPECT_EQ(config.model.qwen4_graph.kv_capacity, 33028);
  EXPECT_TRUE(config.model.qwen4_graph.warmup);
  EXPECT_FALSE(config.model.qwen4_graph.verify_active_rows_margin.has_value());
  EXPECT_TRUE(config.model.qwen4_graph.mtp.enabled);
  EXPECT_TRUE(config.model.qwen4_graph.mtp.prefill_head);
}

TEST(Qwen4GraphConfigTest, ParsesEverySetting) {
  Config config;
  OverlayConfig(config, R"({"model":{"type":"qwen4_graph","qwen4_graph":{
    "plane_library":"libs/libqwen4_plane.so",
    "ple_table":"ple_table.txt",
    "parallel_devices":"0,1",
    "kv_capacity":1024,
    "warmup":false,
    "verify_active_rows_margin":1,
    "verify_row_cost":0.045,
    "mtp":{"enabled":false,"prefill_head":false},
    "head":{"filename_s1":"head/s1.onnx","filename_s2":"head/s2.onnx",
            "session_options":{"custom_ops_libraries":["libs/a.so","libs/b.so"],
                               "provider_options":[{"cuda":{"enable_cuda_graph":"1"}}]}}
  }}})");

  const auto& q = config.model.qwen4_graph;
  EXPECT_TRUE(q.IsConfigured());
  EXPECT_EQ(q.plane_library, "libs/libqwen4_plane.so");
  EXPECT_EQ(q.ple_table, "ple_table.txt");
  EXPECT_EQ(q.parallel_devices, "0,1");
  EXPECT_EQ(q.kv_capacity, 1024);
  EXPECT_FALSE(q.warmup);
  ASSERT_TRUE(q.verify_active_rows_margin.has_value());
  EXPECT_EQ(*q.verify_active_rows_margin, 1);
  EXPECT_FLOAT_EQ(q.verify_row_cost.value_or(0.0f), 0.045f);
  EXPECT_FALSE(q.mtp.enabled);
  EXPECT_FALSE(q.mtp.prefill_head);
  EXPECT_EQ(q.head.filename_s1, "head/s1.onnx");
  EXPECT_EQ(q.head.filename_s2, "head/s2.onnx");
  ASSERT_TRUE(q.head.session_options.has_value());
  EXPECT_EQ(q.head.session_options->custom_ops_libraries, (std::vector<std::string>{"libs/a.so", "libs/b.so"}));
}

TEST(Qwen4GraphConfigTest, FoldAndPrefillDefaultToOff) {
  Config config;
  const auto& q = config.model.qwen4_graph;
  EXPECT_FALSE(q.fold.enabled);
  EXPECT_FALSE(q.prefill.enabled);
  EXPECT_EQ(q.prefill.chunk, 0);
  EXPECT_EQ(q.prefill.warmup_lengths, (std::vector<int>{8192, 2048, 512, 128, 37}));
}

TEST(Qwen4GraphConfigTest, ParsesTheFoldAndPrefillSections) {
  Config config;
  OverlayConfig(config, R"({"model":{"type":"qwen4_graph","qwen4_graph":{
    "plane_library":"libs/libqwen4_plane.so",
    "ple_table":"ple_table.txt",
    "fold":{"enabled":true,
            "head_r2":{"filename":"head_r2/model.onnx",
                       "session_options":{"custom_ops_libraries":["libs/a.so"]}}},
    "prefill":{"enabled":true,"chunk":4096,"weights_pool":"pool.txt","constants":"qsa.txt",
               "dense":{"filename":"dense/model.onnx","session_options":{"provider_options":[{"cuda":{}}]}},
               "head_kv":{"filename":"head_kv/model.onnx"},
               "warmup_lengths":[64,16]}
  }}})");

  const auto& q = config.model.qwen4_graph;
  EXPECT_TRUE(q.IsConfigured());  // no head.filename_s1: the fold head_r2 session is enough
  EXPECT_TRUE(q.fold.enabled);
  EXPECT_EQ(q.fold.head_r2.filename, "head_r2/model.onnx");
  ASSERT_TRUE(q.fold.head_r2.session_options.has_value());
  EXPECT_EQ(q.fold.head_r2.session_options->custom_ops_libraries, (std::vector<std::string>{"libs/a.so"}));
  EXPECT_TRUE(q.prefill.enabled);
  EXPECT_EQ(q.prefill.chunk, 4096);
  EXPECT_EQ(q.prefill.weights_pool, "pool.txt");
  EXPECT_EQ(q.prefill.constants, "qsa.txt");
  EXPECT_EQ(q.prefill.dense.filename, "dense/model.onnx");
  ASSERT_TRUE(q.prefill.dense.session_options.has_value());
  EXPECT_EQ(q.prefill.head_kv.filename, "head_kv/model.onnx");
  EXPECT_FALSE(q.prefill.head_kv.session_options.has_value());
  EXPECT_EQ(q.prefill.warmup_lengths, (std::vector<int>{64, 16}));
}

TEST(Qwen4GraphConfigTest, RejectsUnknownFoldAndPrefillKeys) {
  Config config;
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"fold":{"unknown":true}}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"fold":{"head_r2":{"unknown":1}}}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"unknown":1}}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"dense":{"unknown":1}}}}})"), std::exception);
}

TEST(Qwen4GraphConfigTest, ParsesPrefillMaxChunkAndRuntimeProfileOverlay) {
  Config config;
  EXPECT_FALSE(config.model.qwen4_graph.prefill.max_chunk.has_value());
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"max_chunk":0}}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"max_chunk":-1}}}} )"), std::exception);

  OverlayConfig(config, R"({
    "model":{"type":"qwen4_graph","qwen4_graph":{"prefill":{"enabled":true,"chunk":8192,"max_chunk":4096}}},
    "runtime_profiles":[{
      "id":"gpu-256k",
      "eligibility":{"minimum_total_device_memory_bytes":48000000001},
      "overlay":{"model":{"qwen4_graph":{"prefill":{"chunk":8192,"max_chunk":8192}}}}
    }]
  })");
  ASSERT_TRUE(config.model.qwen4_graph.prefill.max_chunk.has_value());
  EXPECT_EQ(*config.model.qwen4_graph.prefill.max_chunk, 4096);

  ApplyRuntimeProfile(config, 64000000000ULL);
  EXPECT_EQ(config.model.qwen4_graph.prefill.chunk, 8192);
  ASSERT_TRUE(config.model.qwen4_graph.prefill.max_chunk.has_value());
  EXPECT_EQ(*config.model.qwen4_graph.prefill.max_chunk, 8192);

  Config other;
  EXPECT_THROW(OverlayConfig(other, R"({
    "model":{"type":"qwen3"},
    "runtime_profiles":[{
      "id":"gpu-256k",
      "eligibility":{"minimum_total_device_memory_bytes":48000000001},
      "overlay":{"model":{"qwen4_graph":{"prefill":{"max_chunk":8192}}}}
    }]
  })"),
               std::runtime_error);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"max_chunk":2147483648}}}})"),
               std::exception);
}

TEST(Qwen4GraphConfigTest, ARuntimeProfileCanDisableWarmup) {
  Config config;
  OverlayConfig(config, R"({
    "model":{"type":"qwen4_graph","qwen4_graph":{"warmup":true}},
    "runtime_profiles":[{
      "id":"no-warmup",
      "eligibility":{"minimum_total_device_memory_bytes":30000000000},
      "overlay":{"model":{"qwen4_graph":{"warmup":false}}}
    }]
  })");
  EXPECT_TRUE(config.model.qwen4_graph.warmup);
  ApplyRuntimeProfile(config, 32000000000ULL);
  EXPECT_FALSE(config.model.qwen4_graph.warmup);
}

TEST(Qwen4GraphConfigTest, ARuntimeProfileCanSetTheVerifyRowCost) {
  const auto profile = [](const char* cost) {
    return std::string(R"({"model":{"type":"qwen4_graph"},"runtime_profiles":[{
      "id":"consumer-gpu-32gb",
      "eligibility":{"minimum_total_device_memory_bytes":30000000000},
      "overlay":{"model":{"qwen4_graph":{"verify_row_cost":)") +
           cost + "}}}}]}";
  };
  Config config;
  OverlayConfig(config, profile("0.045"));
  EXPECT_FALSE(config.model.qwen4_graph.verify_row_cost.has_value());
  ApplyRuntimeProfile(config, 32000000000ULL);
  EXPECT_FLOAT_EQ(config.model.qwen4_graph.verify_row_cost.value_or(0.0f), 0.045f);
  Config invalid;
  EXPECT_THROW(OverlayConfig(invalid, profile("0")), std::exception);
}

TEST(Qwen4GraphConfigTest, ARuntimeProfileCanSetTheTreeBatchRows) {
  const auto profile = [](const char* rows) {
    return std::string(R"({"model":{"type":"qwen4_graph"},"runtime_profiles":[{
      "id":"consumer-gpu-32gb",
      "eligibility":{"minimum_total_device_memory_bytes":30000000000},
      "overlay":{"model":{"qwen4_graph":{"tree_batch_rows":)") +
           rows + "}}}}]}";
  };
  Config config;
  OverlayConfig(config, profile("32"));
  EXPECT_EQ(config.model.qwen4_graph.tree_batch_rows, 16);
  ApplyRuntimeProfile(config, 32000000000ULL);
  EXPECT_EQ(config.model.qwen4_graph.tree_batch_rows, 32);
  for (const char* rows : {"15", "65"}) {
    Config invalid;
    EXPECT_THROW(OverlayConfig(invalid, profile(rows)), std::exception);
  }
}

TEST(Qwen4GraphConfigTest, TheSharingOfTreeRowsCanBeTurnedOff) {
  Config config;
  OverlayConfig(config, R"({"model":{"type":"qwen4_graph"},"runtime_profiles":[{
      "id":"consumer-gpu-32gb",
      "eligibility":{"minimum_total_device_memory_bytes":30000000000},
      "overlay":{"model":{"qwen4_graph":{"share_tree_rows":false}}}}]})");
  EXPECT_TRUE(config.model.qwen4_graph.share_tree_rows);
  ApplyRuntimeProfile(config, 32000000000ULL);
  EXPECT_FALSE(config.model.qwen4_graph.share_tree_rows);
}

TEST(Qwen4GraphConfigTest, ARuntimeProfileCanKeepTheEmbeddingInHostMemory) {
  // The overlay of a profile may consist of the setting alone, and `false` is a setting too.
  const auto config_for = [](const char* model, const char* overlay) {
    return std::string(R"({"model":{"type":"qwen4_graph","qwen4_graph":{)") + model + R"(}},"runtime_profiles":[{
      "id":"consumer-gpu-24gb",
      "eligibility":{"minimum_total_device_memory_bytes":1,"maximum_total_device_memory_bytes":25769803776},
      "overlay":{"model":{"qwen4_graph":{"host_embedding":)" +
           overlay + "}}}}]}";
  };
  constexpr uint64_t kGiB = 1ULL << 30;
  Config small_gpu;
  OverlayConfig(small_gpu, config_for("", "true"));
  EXPECT_FALSE(small_gpu.model.qwen4_graph.host_embedding.has_value());
  ApplyRuntimeProfile(small_gpu, 24 * kGiB);
  EXPECT_EQ(small_gpu.model.qwen4_graph.host_embedding, true);
  Config large_gpu;
  OverlayConfig(large_gpu, config_for("", "true"));
  ApplyRuntimeProfile(large_gpu, 32 * kGiB);
  EXPECT_FALSE(large_gpu.model.qwen4_graph.host_embedding.has_value());
  Config turned_off;
  OverlayConfig(turned_off, config_for(R"("host_embedding":true)", "false"));
  EXPECT_EQ(turned_off.model.qwen4_graph.host_embedding, true);
  ApplyRuntimeProfile(turned_off, 24 * kGiB);
  EXPECT_EQ(turned_off.model.qwen4_graph.host_embedding, false);
}

TEST(Qwen4GraphConfigTest, ParsesPrefillMinChunkAndRuntimeProfileOverlay) {
  Config config;
  EXPECT_FALSE(config.model.qwen4_graph.prefill.min_chunk.has_value());
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"min_chunk":0}}}})"), std::exception);
  // The overlay of a profile may consist of the setting alone.
  OverlayConfig(config, R"({
    "model":{"type":"qwen4_graph","qwen4_graph":{"prefill":{"enabled":true,"min_chunk":4096}}},
    "runtime_profiles":[{
      "id":"consumer-gpu-32gb",
      "eligibility":{"minimum_total_device_memory_bytes":30000000001},
      "overlay":{"model":{"qwen4_graph":{"prefill":{"min_chunk":2048}}}}
    }]
  })");
  EXPECT_EQ(config.model.qwen4_graph.prefill.min_chunk, 4096);
  ApplyRuntimeProfile(config, 34000000000ULL);
  EXPECT_EQ(config.model.qwen4_graph.prefill.min_chunk, 2048);
}

TEST(Qwen4PromptMemoryTest, EstimateMatchesTheLargeChunk) {
  constexpr uint64_t kMiB = 1ULL << 20;
  // Large chunks need less per token than small ones: a line with an offset.
  const auto with_offset = FitQwen4PromptBuffers(2048, 678 * kMiB, 8192, 1857 * kMiB);
  EXPECT_GT(with_offset.fixed_bytes, 0u);
  EXPECT_NEAR(static_cast<double>(with_offset.Bytes(2048)), 678.0 * kMiB, 8192);
  EXPECT_NEAR(static_cast<double>(with_offset.Bytes(8192)), 1857.0 * kMiB, 8192);
  // The small chunk needs less than its share. The buffers of the large chunk must not look too small for it.
  const auto without = FitQwen4PromptBuffers(512, 110 * kMiB, 2048, 680 * kMiB);
  EXPECT_NEAR(static_cast<double>(without.Bytes(2048)), 680.0 * kMiB, 2048);
  EXPECT_GE(without.Bytes(512), 110 * kMiB);
  const auto choice = ChooseQwen4PromptChunk(2048, 512, without, {1088 * kMiB, 612 * kMiB, 667 * kMiB});
  EXPECT_EQ(choice.chunk, 2048);
  EXPECT_FALSE(choice.release);
}

TEST(Qwen4PromptMemoryTest, AChunkUsesTheMemoryBesidesTheKvCache) {
  // In MiB: 1878 for 8192 tokens, 1078 for 4096 and 678 for 2048
  constexpr Qwen4PromptBuffers buffers{278ULL << 20, 200ULL << 10};
  const auto choose = [&](uint64_t free_mib, uint64_t needed_mib, uint64_t held_mib, int min_chunk = 2048) {
    const auto choice = ChooseQwen4PromptChunk(8192, min_chunk, buffers,
                                               {free_mib << 20, needed_mib << 20, held_mib << 20});
    return std::pair{choice.chunk, choice.release};
  };
  EXPECT_EQ(choose(6000, 600, 0), (std::pair{8192, false}));
  EXPECT_EQ(choose(600, 600, 1878), (std::pair{8192, false}));  // with the buffers of the last chunk
  EXPECT_EQ(choose(500, 600, 1878), (std::pair{4096, true}));   // the KV cache has grown
  EXPECT_EQ(choose(1300, 600, 1078), (std::pair{4096, false}));
  EXPECT_EQ(choose(0, 600, 1078), (std::pair{2048, true}));
  // The memory came back. Larger buffers are new ones, so the old ones go first unless both fit.
  EXPECT_EQ(choose(2478, 600, 1078), (std::pair{8192, false}));
  EXPECT_EQ(choose(2477, 600, 1078), (std::pair{8192, true}));
  // Nothing is gained by giving back what the smallest chunk allocates again.
  EXPECT_EQ(choose(0, 600, 678), (std::pair{2048, false}));
  EXPECT_EQ(choose(0, 600, 0, 3000), (std::pair{3000, false}));
}

TEST(Qwen4GraphConfigTest, RejectsANegativeVerifyActiveRowsMargin) {
  Config config;
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"verify_active_rows_margin":-1}}})"),
               std::exception);
  EXPECT_FALSE(config.model.qwen4_graph.verify_active_rows_margin.has_value());
  OverlayConfig(config, R"({"model":{"qwen4_graph":{"verify_active_rows_margin":0}}})");
  ASSERT_TRUE(config.model.qwen4_graph.verify_active_rows_margin.has_value());
  EXPECT_EQ(*config.model.qwen4_graph.verify_active_rows_margin, 0);
}

TEST(Qwen4GraphConfigTest, RejectsAVerifyRowCostOutOfRange) {
  for (const char* cost : {"0", "-0.03", "4.1"}) {
    SCOPED_TRACE(cost);
    Config config;
    const std::string overlay = std::string(R"({"model":{"qwen4_graph":{"verify_row_cost":)") + cost + "}}}";
    EXPECT_THROW(OverlayConfig(config, overlay), std::exception);
    EXPECT_FALSE(config.model.qwen4_graph.verify_row_cost.has_value());
  }
}

// Experimental, test-only and derivable settings are not part of the public configuration.
TEST(Qwen4GraphConfigTest, RejectsKeysThatAreNotPublicConfiguration) {
  const char* const overlays[] = {
      R"({"model":{"qwen4_graph":{"mtp":{"skip_refeed":true}}}})",
      R"({"model":{"qwen4_graph":{"fold":{"force_reject":true}}}})",
      R"({"model":{"qwen4_graph":{"fold":{"mtp":{"filename":"mtp.onnx"}}}}})",
      R"({"model":{"qwen4_graph":{"fold":{"drafter":{"filename":"drafter.onnx"}}}}})",
      R"({"model":{"qwen4_graph":{"prefill_chunk_tokens":512}}})",
      R"({"model":{"qwen4_graph":{"target_s1_graph_id":41}}})",
      R"({"model":{"qwen4_graph":{"target_s2_graph_id":51}}})",
      R"({"model":{"qwen4_graph":{"head_s1_graph_id":61}}})",
      R"({"model":{"qwen4_graph":{"head_s2_graph_id":63}}})",
      R"({"model":{"qwen4_graph":{"fold":{"target_graph_id":0}}}})",
      R"({"model":{"qwen4_graph":{"fold":{"head_r2":{"graph_id":0}}}}})",
      R"({"model":{"qwen4_graph":{"fold":{"target_graph_id":71,"head_r2":{"graph_id":71}}}}})",
  };
  for (const char* overlay : overlays) {
    Config config;
    EXPECT_THROW(OverlayConfig(config, overlay), std::exception) << overlay;
  }
}

TEST(Qwen4GraphConfigTest, AcceptsLegacyRc5FoldGraphIdsThroughCompatibilityLayer) {
  Config config;
  EXPECT_NO_THROW(OverlayConfig(
      config, R"({"model":{"qwen4_graph":{"fold":{"enabled":true,"target_graph_id":71,"head_r2":{"filename":"r2.onnx","graph_id":81}}}}})"));
  EXPECT_EQ(config.model.qwen4_graph.fold.legacy_target_graph_id, 71);
  EXPECT_EQ(config.model.qwen4_graph.fold.head_r2.legacy_graph_id, 81);
}

TEST(Qwen4GraphConfigTest, FoldAndPrefillPathsMustStayInsideTheModelFolder) {
  const auto dir = MakeScratchDir("fold_paths");
  const auto write_config = [&](const std::string& qwen_section) {
    WriteFile(dir / "genai_config.json",
              R"({"model":{"type":"qwen4_graph","vocab_size":8,"context_length":16,
                  "decoder":{"filename":"model.onnx","hidden_size":4,"num_attention_heads":1,"num_hidden_layers":1,
                             "num_key_value_heads":1,"head_size":4},
                  "qwen4_graph":)" +
                  qwen_section + R"(},
                  "search":{"max_length":16}})");
  };
  write_config(R"({"plane_library":"p.so","ple_table":"ple.txt","fold":{"head_r2":{"filename":"r2.onnx"}},
                   "prefill":{"weights_pool":"pool.txt","constants":"c.txt","dense":{"filename":"d.onnx"},
                              "head_kv":{"filename":"k.onnx"}}})");
  EXPECT_NO_THROW(Config(fs::path(dir.string()), {}));
  for (const char* section : {R"("fold":{"head_r2":{"filename":"../r2.onnx"}})", R"("prefill":{"weights_pool":"/abs/pool.txt"})",
                              R"("prefill":{"constants":"../c.txt"})", R"("prefill":{"dense":{"filename":"/abs/d.onnx"}})",
                              R"("prefill":{"head_kv":{"filename":"../k.onnx"}})"}) {
    write_config(std::string(R"({"plane_library":"p.so","ple_table":"ple.txt",)") + section + "}");
    EXPECT_THROW(Config(fs::path(dir.string()), {}), std::runtime_error) << section;
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4GraphConfigTest, RejectsUnknownKeys) {
  Config config;
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"unknown":1}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"mtp":{"unknown":true}}}})"), std::exception);
  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"head":{"unknown":"x"}}}})"), std::exception);
}

TEST(Qwen4GraphConfigTest, HeadProviderOptionsBecomeProviders) {
  Config config;
  OverlayConfig(config, R"({"model":{"qwen4_graph":{"head":{"filename_s1":"h.onnx","session_options":{
    "provider_options":[{"cuda":{"enable_cuda_graph":"1"}}]}}}}})");
  // The Config constructor normalises provider_options into providers; an overlay alone must at least keep the options.
  ASSERT_TRUE(config.model.qwen4_graph.head.session_options.has_value());
  ASSERT_EQ(config.model.qwen4_graph.head.session_options->provider_options.size(), 1u);
  EXPECT_EQ(config.model.qwen4_graph.head.session_options->provider_options[0].name, "cuda");
}

TEST(Qwen4GraphConfigTest, TypeIsRegisteredAsALanguageModel) {
  EXPECT_TRUE(ModelType::IsLLM("qwen4_graph"));
}

TEST(Qwen4GraphConfigTest, ModelPathsMustStayInsideTheModelFolder) {
  const auto dir = MakeScratchDir("paths");
  const auto write_config = [&](const std::string& qwen_section) {
    WriteFile(dir / "genai_config.json",
              R"({"model":{"type":"qwen4_graph","vocab_size":8,"context_length":16,
                  "decoder":{"filename":"model.onnx","hidden_size":4,"num_attention_heads":1,"num_hidden_layers":1,
                             "num_key_value_heads":1,"head_size":4},
                  "qwen4_graph":)" +
                  qwen_section + R"(},
                  "search":{"max_length":16}})");
  };
  std::error_code ec;
  write_config(R"({"plane_library":"libs/plane.so","ple_table":"ple.txt","head":{"filename_s1":"h1.onnx"}})");
  EXPECT_NO_THROW(Config(fs::path(dir.string()), {}));
  for (const char* key : {"plane_library", "ple_table"}) {
    write_config(std::string(R"({")") + key + R"(":"../escape","head":{"filename_s1":"h1.onnx"}})");
    EXPECT_THROW(Config(fs::path(dir.string()), {}), std::runtime_error) << key;
    write_config(std::string(R"({")") + key + R"(":"/abs/path","head":{"filename_s1":"h1.onnx"}})");
    EXPECT_THROW(Config(fs::path(dir.string()), {}), std::runtime_error) << key;
  }
  write_config(R"({"head":{"filename_s1":"../h1.onnx"}})");
  EXPECT_THROW(Config(fs::path(dir.string()), {}), std::runtime_error);
  write_config(R"({"head":{"filename_s1":"h1.onnx","filename_s2":"/abs/h2.onnx"}})");
  EXPECT_THROW(Config(fs::path(dir.string()), {}), std::runtime_error);
  std::filesystem::remove_all(dir, ec);
}

// ---- host ledger -----------------------------------------------------------------------------

TEST(Qwen4DecodeLedgerTest, CompactPingPongAlternatesBanksAcrossOneToEightRowSteps) {
  Qwen4DecodeLedger ledger{64};
  ledger.SetCompactPingPong(true, 8);
  EXPECT_EQ(ledger.NumBanks(), 2);
  EXPECT_EQ(ledger.Bank(), 0);
  const size_t steps[] = {8, 1, 5, 7, 3, 8, 2};
  size_t length = 0;
  for (size_t i = 0; i < std::size(steps); ++i) {
    ledger.Advance(steps[i]);
    length += steps[i];
    EXPECT_EQ(ledger.Bank(), static_cast<int>((i + 1) % 2));
    EXPECT_EQ(ledger.Length(), length);
  }
  EXPECT_THROW(ledger.Advance(9), std::logic_error);
}

TEST(Qwen4DecodeLedgerTest, RingBankFollowsTheCommittedRows) {
  Qwen4DecodeLedger ledger{64};
  EXPECT_EQ(ledger.Bank(), 0);
  EXPECT_EQ(ledger.Length(), 0u);

  // Steps of 2, 1, 2, 2, 1, 1, 1: bank = (bank + step) % 3, length = sum.
  const size_t steps[] = {2, 1, 2, 2, 1, 1, 1};
  const int expected_bank[] = {2, 0, 2, 1, 2, 0, 1};
  size_t length = 0;
  for (size_t i = 0; i < std::size(steps); ++i) {
    ledger.Advance(steps[i]);
    length += steps[i];
    EXPECT_EQ(ledger.Bank(), expected_bank[i]) << "step " << i;
    EXPECT_EQ(ledger.Length(), length) << "step " << i;
  }
  ledger.Reset();
  EXPECT_EQ(ledger.Bank(), 0);
  EXPECT_EQ(ledger.Length(), 0u);
}

TEST(Qwen4DecodeLedgerTest, DensePromptRowsAdvanceTheLengthAtBankZero) {
  Qwen4DecodeLedger ledger{64};
  ledger.AdvancePrompt(8);
  ledger.AdvancePrompt(5);
  EXPECT_EQ(ledger.Length(), 13u);
  EXPECT_EQ(ledger.Bank(), 0);
  ledger.Advance(2);  // the decode loop continues from the hand-off bank 0
  EXPECT_EQ(ledger.Length(), 15u);
  EXPECT_EQ(ledger.Bank(), 2);
  EXPECT_THROW(ledger.AdvancePrompt(1), std::logic_error);  // a dense chunk after decoding / S=2 steps is a bug
  EXPECT_EQ(ledger.Length(), 15u);
  EXPECT_NO_THROW(Qwen4DecodeLedger{8}.RequireRoom(8, "x"));
}

TEST(Qwen4DecodeLedgerTest, AStepCommitsOneOrTwoRows) {
  Qwen4DecodeLedger ledger{64};
  EXPECT_THROW(ledger.Advance(0), std::logic_error);
  EXPECT_THROW(ledger.Advance(3), std::logic_error);
  EXPECT_EQ(ledger.Length(), 0u);
}

// The refusal names the rows the ledger does commit, whatever the verify width, not the 1 or 2 of the S=2 ring.
TEST(Qwen4DecodeLedgerTest, TheRefusalOfAStepNamesTheRowsTheLedgerCommits) {
  const auto message_of = [](Qwen4DecodeLedger& ledger, size_t step) {
    try {
      ledger.Advance(step);
    } catch (const std::logic_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  Qwen4DecodeLedger ring{64};
  EXPECT_NE(message_of(ring, 3).find("commits 1 to 2 rows, not 3"), std::string::npos);
  Qwen4DecodeLedger ping_pong{64};
  ping_pong.SetCompactPingPong(true, 8);
  EXPECT_NE(message_of(ping_pong, 9).find("commits 1 to 8 rows, not 9"), std::string::npos);
  EXPECT_NE(message_of(ping_pong, 0).find("commits 1 to 8 rows, not 0"), std::string::npos);
  EXPECT_TRUE(message_of(ping_pong, 8).empty());
}

TEST(Qwen4DecodeLedgerTest, CapacityIncludesTheReservedTail) {
  Qwen4DecodeLedger ledger{10};
  EXPECT_NO_THROW(ledger.RequireRoom(10, "x"));
  EXPECT_THROW(ledger.RequireRoom(11, "x"), std::runtime_error);
  EXPECT_NO_THROW(ledger.RequireRoom(7, "x", 3));
  EXPECT_THROW(ledger.RequireRoom(8, "x", 3), std::runtime_error);
  for (int i = 0; i < 4; ++i) ledger.Advance(2);
  EXPECT_NO_THROW(ledger.RequireRoom(2, "x"));
  EXPECT_THROW(ledger.RequireRoom(3, "x"), std::runtime_error);
}

TEST(Qwen4DecodeLedgerTest, DeviceLengthMustMatchTheHost) {
  Qwen4DecodeLedger ledger{16};
  ledger.Advance(2);
  EXPECT_NO_THROW(ledger.CheckDeviceLength(2));
  EXPECT_THROW(ledger.CheckDeviceLength(3), std::runtime_error);
}

TEST(Qwen4FoldIoTest, StateOutputsBindOverTheMatchingInputs) {
  EXPECT_STREQ(Qwen4FoldStateInput("fold.ctl_out"), "fold.ctl");
  EXPECT_STREQ(Qwen4FoldStateInput("fold.ctx_commit_out"), "fold.ctx_commit");
  EXPECT_EQ(Qwen4FoldStateInput("fold.tail_done"), nullptr);
  EXPECT_EQ(Qwen4FoldStateInput("fold.ctl"), nullptr);
  EXPECT_EQ(Qwen4FoldStateInput("fold.ctx_b"), nullptr);
  EXPECT_EQ(Qwen4FoldStateInput("next_tokens"), nullptr);
}

// The engine owns a device buffer for each input of the SpeculativePrefixCommit node (rc4 contract) and for nothing else. The
// rc3 node had a fifth input, fold.ctx_b: the target of such a package has to be refused by name when it is built, not fail with
// the "map::at" of a container lookup.
TEST(Qwen4FoldIoTest, TheFoldModelMayOnlyTakeTheInputsOfTheContract) {
  const char* const contract_inputs[] = {"fold.ctl", "fold.ctx_commit", "fold.ctx_a", "fold.ptrs"};
  EXPECT_STREQ(kQwen4FoldCtl, contract_inputs[0]);
  EXPECT_STREQ(kQwen4FoldCtxCommit, contract_inputs[1]);
  EXPECT_STREQ(kQwen4FoldCtxA, contract_inputs[2]);
  EXPECT_STREQ(kQwen4FoldPtrs, contract_inputs[3]);
  for (const char* name : contract_inputs) {
    EXPECT_NO_THROW(RequireQwen4FoldInput(name)) << name;
  }

  // The rc3 input, near misses, and the names of the outputs of the node: none of them is an input the engine can bind.
  for (const char* name : {"fold.ctx_b", "fold.ptrs2", "fold.ctx_a ", "fold.CTL", "fold.", "fold", "fold.tail_done",
                           "fold.ctl_out", "fold.ctx_commit_out"}) {
    try {
      RequireQwen4FoldInput(name);
      ADD_FAILURE() << "the fold input '" << name << "' was accepted";
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find(std::string("the input '") + name + "'"), std::string::npos) << message;
      EXPECT_NE(message.find("SpeculativePrefixCommit contract of ORT #33474"), std::string::npos) << message;
      for (const char* valid : contract_inputs) EXPECT_NE(message.find(valid), std::string::npos) << message;
      EXPECT_EQ(message.find("map::at"), std::string::npos) << message;
    }
  }

  // RequireQwen4FoldContract requires all four fold inputs and both state outputs when building the fold target.
  const std::vector<std::string> valid_inputs = {"input_ids", "fold.ctl", "fold.ctx_commit", "fold.ctx_a", "fold.ptrs"};
  const std::vector<std::string> valid_outputs = {"logits", "next_tokens", "fold.ctl_out", "fold.ctx_commit_out"};
  EXPECT_NO_THROW(RequireQwen4FoldContract(valid_inputs, valid_outputs));
  for (const char* missing_in : contract_inputs) {
    std::vector<std::string> partial_in = valid_inputs;
    partial_in.erase(std::remove(partial_in.begin(), partial_in.end(), missing_in), partial_in.end());
    EXPECT_THROW(RequireQwen4FoldContract(partial_in, valid_outputs), std::runtime_error) << missing_in;
  }
  for (const char* missing_out : {kQwen4FoldCtlOut, kQwen4FoldCtxCommitOut}) {
    std::vector<std::string> partial_out = valid_outputs;
    partial_out.erase(std::remove(partial_out.begin(), partial_out.end(), missing_out), partial_out.end());
    EXPECT_THROW(RequireQwen4FoldContract(valid_inputs, partial_out), std::runtime_error) << missing_out;
  }
  EXPECT_THROW(RequireQwen4FoldContract(valid_inputs, std::vector<std::string>{"logits", "next_tokens"}),
               std::runtime_error);

  // SpeculativePrefixCommit head_rows attribute validation from ONNX protobuf and against verify_rows_.
  EXPECT_NO_THROW(ValidateQwen4FoldHeadRows(std::nullopt, 4));
  EXPECT_NO_THROW(ValidateQwen4FoldHeadRows(4, 4));
  EXPECT_THROW(ValidateQwen4FoldHeadRows(3, 4), std::runtime_error);
}

TEST(Qwen4CycleRecordTest, AcceptedCyclesCommitTwoTokens) {
  Qwen4CycleRecord record;
  EXPECT_EQ(record.TokenCount(), 1u);
  record.accepted = true;
  EXPECT_EQ(record.TokenCount(), 2u);
  record.accepted_count = 3;
  EXPECT_EQ(record.TokenCount(), 4u);
}

TEST(Qwen4DecodeLedgerTest, SupportsMultiDraftFiveBankRing) {
  Qwen4DecodeLedger ledger{64};
  ledger.SetNumBanks(5);
  EXPECT_EQ(ledger.NumBanks(), 5);
  ledger.Advance(4);
  EXPECT_EQ(ledger.Bank(), 4);
  EXPECT_EQ(ledger.Length(), 4u);
  ledger.Advance(3);
  EXPECT_EQ(ledger.Bank(), 2);
  EXPECT_EQ(ledger.Length(), 7u);
  EXPECT_THROW(ledger.Advance(5), std::logic_error);
}

TEST(Qwen4SuffixDrafterTest, ProposesMatchingNgramContinuations) {
  Qwen4SuffixDrafter drafter;
  const int32_t prompt[] = {10, 20, 30, 40, 50, 60};
  drafter.AppendSpan(std::span<const int32_t>(prompt, 6));
  drafter.AppendToken(10);
  drafter.AppendToken(20);
  int32_t drafts[3] = {-1, -1, -1};
  const int n = drafter.ProposeDrafts(30, 3, drafts, 3);
  ASSERT_EQ(n, 3);
  EXPECT_EQ(drafts[0], 40);
  EXPECT_EQ(drafts[1], 50);
  EXPECT_EQ(drafts[2], 60);
}

TEST(Qwen4GraphConfigTest, EffectivePrefillChunkIsOneSettingWithAPerPathDefault) {
  Config config;
  EXPECT_EQ(config.model.qwen4_graph.prefill.chunk, 0);
  EXPECT_EQ(EffectiveQwen4PrefillChunkTokens(config.model.qwen4_graph), 2048u);  // decode-graph steps

  OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"chunk":512}}}})");
  EXPECT_EQ(EffectiveQwen4PrefillChunkTokens(config.model.qwen4_graph), 512u);

  OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"enabled":true,"chunk":4096}}}})");
  EXPECT_EQ(EffectiveQwen4PrefillChunkTokens(config.model.qwen4_graph), 4096u);

  Config fast;
  OverlayConfig(fast, R"({"model":{"qwen4_graph":{"prefill":{"enabled":true}}}})");
  EXPECT_EQ(EffectiveQwen4PrefillChunkTokens(fast.model.qwen4_graph), 8192u);  // dense prefill

  Config explicit_default;
  OverlayConfig(explicit_default, R"({"model":{"qwen4_graph":{"prefill":{"chunk":0}}}})");
  EXPECT_EQ(EffectiveQwen4PrefillChunkTokens(explicit_default.model.qwen4_graph), 2048u);

  EXPECT_THROW(OverlayConfig(config, R"({"model":{"qwen4_graph":{"prefill":{"chunk":-2}}}})"), std::runtime_error);
}

TEST(Qwen4GraphConfigTest, PrefillMaxChunkCapsBothUnifiedAndSeparatePrefill) {
  Config::Model::Qwen4Graph q;
  q.prefill.enabled = true;

  // Separate dense/head-KV prefill: no default cap beyond kv_capacity, but prefill.max_chunk bounds the chunk too.
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 262144, false, false, 0), 8192);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 4096, false, false, 0), 4096);
  q.prefill.chunk = 16384;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 262144, false, false, 0), 16384);
  q.prefill.max_chunk = 4096;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 262144, false, false, 0), 4096);
  q.prefill.chunk = 0;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 262144, false, false, 0), 4096);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 2048, false, false, 0), 2048);
  q.prefill.chunk = 1024;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 262144, false, false, 0), 1024);

  // Unified prefill: the default cap depends on kv_capacity and elastic offload; prefill.max_chunk replaces it.
  Config::Model::Qwen4Graph u;
  u.prefill.enabled = true;
  u.prefill.chunk = 16384;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 65536, true, false, 0), 8192);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 262144, true, false, 0), 4096);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 262144, true, true, 0), 2048);
  u.prefill.max_chunk = 8192;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 262144, true, false, 0), 8192);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 4096, true, false, 0), 4096);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 262144, true, false, 12000), 12000);  // ORT_QWEN4_PREFILL_CHUNK
  u.prefill.chunk = 0;
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(u, 262144, true, false, 0), 2048);
}

TEST(Qwen4GraphConfigTest, PrefillChunkValidation) {
  Config config;
  config.model.qwen4_graph.kv_capacity = 4096;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph));  // default 2048, even, step path

  // Through the decode graphs every chunk but the last must keep the S=2 pairs aligned: even sizes only.
  config.model.qwen4_graph.prefill.chunk = 15;
  EXPECT_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph), std::runtime_error);
  config.model.qwen4_graph.prefill.chunk = 16;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph));
  config.model.qwen4_graph.prefill.chunk = -1;
  EXPECT_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph), std::runtime_error);

  // The dense prefill takes any size in [1, kv_capacity].
  config.model.qwen4_graph.prefill.enabled = true;
  config.model.qwen4_graph.prefill.chunk = 15;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph));
  config.model.qwen4_graph.prefill.chunk = 4096;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph));
  config.model.qwen4_graph.prefill.chunk = 4097;
  EXPECT_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph), std::runtime_error);
  config.model.qwen4_graph.prefill.chunk = 0;  // the 8192 default does not fit a 4096 capacity
  EXPECT_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph), std::runtime_error);

  // The Engine's dependencies check only the part that does not look at kv_capacity: after a context tier it is the capacity
  // of the graph (2056 positions for a 2K graph: 2048 of context and the verify rows), and the device clamps the chunk to it.
  config.model.qwen4_graph.kv_capacity = 2056;
  for (const int chunk : {0, 4096, 8192}) {
    config.model.qwen4_graph.prefill.chunk = chunk;
    EXPECT_THROW(ValidateQwen4PrefillChunk(config.model.qwen4_graph), std::runtime_error) << chunk;
    EXPECT_NO_THROW(ValidateQwen4PrefillChunkShape(config.model.qwen4_graph)) << chunk;
  }
  // What does not depend on the capacity is still refused.
  config.model.qwen4_graph.prefill.chunk = -1;
  EXPECT_THROW(ValidateQwen4PrefillChunkShape(config.model.qwen4_graph), std::runtime_error);
  config.model.qwen4_graph.prefill.enabled = false;
  config.model.qwen4_graph.prefill.chunk = 15;
  EXPECT_THROW(ValidateQwen4PrefillChunkShape(config.model.qwen4_graph), std::runtime_error);
  config.model.qwen4_graph.prefill.chunk = 16;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunkShape(config.model.qwen4_graph));
}

TEST(Qwen4GraphConfigTest, PrefillPreflightValidatesTheCappedChunk) {
  Config config;
  auto& q = config.model.qwen4_graph;
  q.kv_capacity = 4096;
  q.prefill.enabled = true;
  q.prefill.chunk = 8192;
  q.prefill.max_chunk = 4096;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(q));
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 4096, false, false, 0), 4096);
  EXPECT_EQ(ResolveQwen4FastPrefillChunk(q, 4096, true, false, 0), 4096);
  q.prefill.max_chunk = 4097;
  EXPECT_THROW(ValidateQwen4PrefillChunk(q), std::runtime_error);
  q.prefill.chunk = 0;
  q.prefill.max_chunk = 4096;
  EXPECT_NO_THROW(ValidateQwen4PrefillChunk(q));
}

// The documented slot range is enforced where the key is parsed, with the key and the value in the message, not by a later
// resolution that would map the value to one slot or clamp it.
TEST(Qwen4GraphConfigTest, MaxBatchSizeMustLieInTheDocumentedSlotRange) {
  const auto parse = [](const std::string& value) {
    Config config;
    OverlayConfig(config, R"({"model":{"qwen4_graph":{"max_batch_size":)" + value + "}}}");
    return config.model.qwen4_graph.max_batch_size;
  };
  EXPECT_EQ(Config{}.model.qwen4_graph.max_batch_size, 1);
  EXPECT_EQ(parse("1"), 1);
  EXPECT_EQ(parse("2"), 2);
  EXPECT_EQ(parse("8"), Config::Model::Qwen4Graph::kMaxBatchSize);
  for (const char* value : {"-1", "0", "9", "16", "1000"}) {
    try {
      parse(value);
      ADD_FAILURE() << "max_batch_size " << value << " was accepted";
    } catch (const std::exception& error) {  // the JSON reader reports it with the position in the file
      const std::string message = error.what();
      EXPECT_NE(message.find("max_batch_size"), std::string::npos) << message;
      EXPECT_NE(message.find("[1, 8]"), std::string::npos) << message;
      EXPECT_NE(message.find(std::string{"got "} + value), std::string::npos) << message;
    }
  }
}

TEST(Qwen4GraphConfigTest, TheSlotCountIsResolvedFromItsSettingsAndNeverClampedSilently) {
  Config config;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 1u);
  config.model.qwen4_graph.max_batch_size = 4;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 4u);
  config.model.qwen4_graph.max_batch_size = Config::Model::Qwen4Graph::kMaxBatchSize;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 8u);

  // A programmatically built Config is checked like a parsed one: no value maps to one slot or to the maximum.
  for (const int value : {-1, 0, 9, 64}) {
    config.model.qwen4_graph.max_batch_size = value;
    try {
      ResolveQwen4MaxBatchSize(config);
      ADD_FAILURE() << "max_batch_size " << value << " was resolved";
    } catch (const std::out_of_range& error) {
      EXPECT_NE(std::string{error.what()}.find("model.qwen4_graph.max_batch_size"), std::string::npos) << error.what();
    }
  }

  // The dynamic engine's setting takes precedence, and it is held to the same range. The single-slot backend refused a
  // package with this section, so no configuration that loaded before can carry it.
  Config dynamic;
  dynamic.model.qwen4_graph.max_batch_size = 2;
  dynamic.engine.dynamic_batching.emplace();
  dynamic.engine.dynamic_batching->max_batch_size = 3;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(dynamic), 3u);
  dynamic.engine.dynamic_batching->max_batch_size = 16;  // the default of the dynamic engine
  EXPECT_THROW(ResolveQwen4MaxBatchSize(dynamic), std::out_of_range);
  dynamic.engine.dynamic_batching->max_batch_size = 0;
  EXPECT_THROW(ResolveQwen4MaxBatchSize(dynamic), std::out_of_range);

  // engine.static_batching configures the Engine's static path in general and the single-slot backend always ignored
  // it, so a package may carry it with any value (the Engine's own default of four included). It never sizes the
  // device: only a setting that asks for slots does.
  Config fixed;
  fixed.engine.static_batching.emplace();
  EXPECT_EQ(ResolveQwen4MaxBatchSize(fixed), 1u);
  fixed.engine.static_batching->max_batch_size = 9;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(fixed), 1u);
  fixed.model.qwen4_graph.max_batch_size = 3;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(fixed), 3u);
  fixed.search.batch_size = 2;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(fixed), 3u);
  fixed.model.qwen4_graph.max_batch_size = 1;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(fixed), 2u);

  Config search;
  search.search.batch_size = 3;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(search), 3u);
  search.search.batch_size = 9;
  EXPECT_THROW(ResolveQwen4MaxBatchSize(search), std::out_of_range);
  for (const int value : {-1, 0}) {
    search.search.batch_size = value;
    EXPECT_THROW(ResolveQwen4MaxBatchSize(search), std::out_of_range) << "search.batch_size " << value;
  }
  search.search.batch_size = 1;
  EXPECT_EQ(ResolveQwen4MaxBatchSize(search), 1u);
}

// ORT_QWEN4_MAX_BATCH_SIZE, the last source of the slot count, is read as strictly as the settings: text that is not an
// integer, zero, a negative or an out-of-range value used to map to one slot silently.
TEST(Qwen4GraphConfigTest, TheSlotCountTestHookIsParsedStrictly) {
  ScopedEnvironmentVariable hook{"ORT_QWEN4_MAX_BATCH_SIZE", std::nullopt};
  EXPECT_EQ(ResolveQwen4MaxBatchSize(Config{}), 1u);
  hook.Set("");  // an empty value is an unset one
  EXPECT_EQ(ResolveQwen4MaxBatchSize(Config{}), 1u);
  struct Accepted {
    const char* text;
    size_t slots;
  };
  for (const Accepted& accepted : {Accepted{"1", 1}, Accepted{"5", 5}, Accepted{"8", 8}}) {
    hook.Set(std::string{accepted.text});
    EXPECT_EQ(ResolveQwen4MaxBatchSize(Config{}), accepted.slots) << accepted.text;
  }

  for (const char* value : {"abc", "4x", "4 ", " ", "0x4", "0", "-3", "9", "99999999999", "99999999999999999999999"}) {
    hook.Set(std::string{value});
    try {
      ResolveQwen4MaxBatchSize(Config{});
      ADD_FAILURE() << "ORT_QWEN4_MAX_BATCH_SIZE=\"" << value << "\" was resolved";
    } catch (const std::out_of_range& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("ORT_QWEN4_MAX_BATCH_SIZE"), std::string::npos) << message;
      EXPECT_NE(message.find("[1, 8]"), std::string::npos) << message;
    }
  }

  // The hook is the last source: a setting that is present wins over it, valid or not.
  Config configured;
  configured.model.qwen4_graph.max_batch_size = 3;
  hook.Set(std::string{"abc"});
  EXPECT_EQ(ResolveQwen4MaxBatchSize(configured), 3u);
}

namespace {

// A folded package: prefill, the dense graph and the slot count are what the tests vary.
Config FoldedPackageConfig(const std::string& qwen4_graph_overlay) {
  Config config;
  OverlayConfig(config,
                R"({"model":{"type":"qwen4_graph","decoder":{"filename":"model.onnx"},"qwen4_graph":)" +
                    qwen4_graph_overlay + "}}");
  return config;
}

void ExpectConfigDiagnostic(const Config& config, const std::string& needle) {
  try {
    ValidateQwen4MultiSlotConfig(config);
    ADD_FAILURE() << "the configuration was accepted, expected a diagnostic with '" << needle << "'";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find(needle), std::string::npos) << error.what();
  }
}

// Hand-encoded protobuf: the framing of the few ONNX fields the output-name reader walks (onnx.ModelProto.graph = 7,
// GraphProto.{node = 1, name = 2, initializer = 5, input = 11, output = 12, value_info = 13}, ValueInfoProto.{name = 1,
// type = 2}).
std::string ProtoVarint(uint64_t value) {
  std::string bytes;
  while (value >= 0x80) {
    bytes.push_back(static_cast<char>((value & 0x7F) | 0x80));
    value >>= 7;
  }
  bytes.push_back(static_cast<char>(value));
  return bytes;
}

std::string ProtoBytes(uint32_t field, const std::string& payload) {
  return ProtoVarint((uint64_t{field} << 3) | 2) + ProtoVarint(payload.size()) + payload;
}

std::string ProtoVarintField(uint32_t field, uint64_t value) {
  return ProtoVarint(uint64_t{field} << 3) + ProtoVarint(value);
}

std::string ProtoValueInfo(const std::string& name) {
  return ProtoBytes(1, name) + ProtoBytes(2, std::string(40, '\x08')) + ProtoBytes(3, "doc");
}

// Encodes an ONNX tensor ValueInfoProto whose dimensions are positive static values or symbolic (-1 -> dim_param,
// -2 -> empty Dimension). `elem_type > 0` writes Tensor.elem_type; `elem_type == 0` defaults to FLOAT (1);
// `elem_type < 0` omits Tensor.elem_type to test missing-dtype graphs.
std::string ProtoTensorValueInfo(const std::string& name, const std::vector<int64_t>& shape, int elem_type = 1) {
  std::string shape_proto;
  for (int64_t dim : shape) {
    std::string dim_proto;
    if (dim >= 0) {
      dim_proto = ProtoVarintField(1, static_cast<uint64_t>(dim));
    } else if (dim == -1) {
      dim_proto = ProtoBytes(2, "sym_dim");
    }
    shape_proto += ProtoBytes(1, dim_proto);
  }
  std::string tensor_proto;
  if (elem_type >= 0) {
    tensor_proto += ProtoVarintField(1, static_cast<uint64_t>(elem_type > 0 ? elem_type : 1));
  }
  tensor_proto += ProtoBytes(2, shape_proto);
  const std::string type_proto = ProtoBytes(1, tensor_proto);
  return ProtoBytes(1, name) + ProtoBytes(2, type_proto) + ProtoBytes(3, "doc");
}

std::string OnnxCacheModelBytes(const std::vector<Qwen4CacheInput>& cache_inputs, size_t initializer_bytes = 0) {
  std::string graph;
  graph += ProtoBytes(1, "node payload");
  graph += ProtoBytes(2, "main_graph");
  graph += ProtoBytes(5, std::string(initializer_bytes, '\x7f'));
  graph += ProtoBytes(11, ProtoValueInfo("input_ids"));
  for (const auto& input : cache_inputs) {
    graph += ProtoBytes(11, ProtoTensorValueInfo(input.name, input.shape, input.elem_type));
  }
  graph += ProtoBytes(12, ProtoValueInfo("logits"));
  return ProtoVarintField(1, 9) + ProtoBytes(7, graph);
}

// A symbolic-cache target graph that declares the limits it was exported for: the `experiment.fixed_kv_capacity` metadata
// (ModelProto.metadata_props = 14) and a `model.rotary_emb.cos_cache` initializer (TensorProto.{dims = 1, data_type = 2,
// name = 8}) of `rotary_rows` x 32 with packed dims, next to another initializer with unpacked dims.
std::string OnnxSymbolicModelWithLimitsBytes(int64_t fixed_kv_capacity, int64_t rotary_rows) {
  std::string graph;
  graph += ProtoBytes(2, "main_graph");
  graph += ProtoBytes(5, ProtoVarintField(1, 4) + ProtoVarintField(2, 1) + ProtoBytes(8, "model.rotary_emb.sin_cache"));
  graph += ProtoBytes(5, ProtoBytes(1, ProtoVarint(static_cast<uint64_t>(rotary_rows)) + ProtoVarint(32)) +
                             ProtoVarintField(2, 1) + ProtoBytes(8, "model.rotary_emb.cos_cache") +
                             ProtoBytes(9, std::string(64, '\x01')));
  graph += ProtoBytes(11, ProtoValueInfo("input_ids"));
  graph += ProtoBytes(11, ProtoTensorValueInfo("past_position_ids", {-1, -1}));
  graph += ProtoBytes(11, ProtoTensorValueInfo("past_key_values.3.key", {-1, 2, -1, 256}));
  graph += ProtoBytes(12, ProtoValueInfo("logits"));
  std::string model = ProtoVarintField(1, 9) + ProtoBytes(7, graph);
  model += ProtoBytes(14, ProtoBytes(1, "producer.note") + ProtoBytes(2, "unrelated"));
  model += ProtoBytes(14, ProtoBytes(1, "experiment.fixed_kv_capacity") + ProtoBytes(2, std::to_string(fixed_kv_capacity)));
  return model;
}

std::string OnnxModelBytes(const std::vector<std::string>& outputs, size_t initializer_bytes = 0) {
  std::string graph;
  graph += ProtoBytes(1, "node payload");
  graph += ProtoBytes(2, "main_graph");
  graph += ProtoBytes(5, std::string(initializer_bytes, '\x7f'));
  graph += ProtoBytes(11, ProtoValueInfo("input_ids"));
  for (const std::string& name : outputs) graph += ProtoBytes(12, ProtoValueInfo(name));
  graph += ProtoBytes(13, ProtoValueInfo("intermediate"));

  std::string model;
  model += ProtoVarintField(1, 9);  // ir_version
  model += ProtoBytes(2, "tests");  // producer_name
  model += ProtoBytes(7, graph);
  model += ProtoBytes(8, ProtoVarintField(2, 21));                // opset_import
  model += ProtoVarint((15u << 3) | 1) + std::string(8, '\x01');  // a fixed64 field
  model += ProtoVarint((16u << 3) | 5) + std::string(4, '\x02');  // a fixed32 field
  return model;
}

}  // namespace

// Several slots are decoded by the batched fold target and prefilled chunk by chunk through it. Everything else is refused when
// the model is created (source validation, no GPU), not at the first decode of an admitted request.
TEST(Qwen4MultiSlotConfigTest, ASingleSlotHasNoRestriction) {
  for (const char* overlay : {R"({"max_batch_size":1})",
                              R"({"max_batch_size":1,"fold":{"enabled":true},"prefill":{"enabled":false}})",
                              R"({"fold":{"enabled":true},"prefill":{"enabled":true,"dense":{"filename":"dense.onnx"}}})"}) {
    EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(FoldedPackageConfig(overlay))) << overlay;
  }
}

TEST(Qwen4MultiSlotConfigTest, SeveralSlotsNeedTheFoldStack) {
  ExpectConfigDiagnostic(FoldedPackageConfig(R"({"max_batch_size":2})"), "model.qwen4_graph.fold.enabled");
  ExpectConfigDiagnostic(FoldedPackageConfig(R"({"max_batch_size":8,"prefill":{"enabled":true}})"),
                         "model.qwen4_graph.fold.enabled");
}

TEST(Qwen4MultiSlotConfigTest, SeveralSlotsNeedTheUnifiedFastPrefill) {
  // prefill.enabled=false: the prompt would go through the decode graphs, which cannot address a slot.
  ExpectConfigDiagnostic(FoldedPackageConfig(R"({"max_batch_size":2,"fold":{"enabled":true}})"),
                         "unified fast prefill");
  ExpectConfigDiagnostic(FoldedPackageConfig(R"({"max_batch_size":2,"fold":{"enabled":true},"prefill":{"enabled":false}})"),
                         "prefill.enabled");
  // A separate dense prefill graph is not slot-addressed either.
  ExpectConfigDiagnostic(
      FoldedPackageConfig(R"({"max_batch_size":4,"fold":{"enabled":true},
                              "prefill":{"enabled":true,"dense":{"filename":"dense/model.onnx"}}})"),
      "separate prefill.dense.filename");
  EXPECT_TRUE(Qwen4HasSeparatePrefillSessions(
      FoldedPackageConfig(R"({"fold":{"enabled":true},"prefill":{"enabled":true,"dense":{"filename":"dense/model.onnx"}}})")));
}

TEST(Qwen4MultiSlotConfigTest, TheUnifiedFastPrefillOfTheFoldTargetServesEverySlotCount) {
  for (int slots = 2; slots <= Config::Model::Qwen4Graph::kMaxBatchSize; ++slots) {
    const std::string overlay = R"({"max_batch_size":)" + std::to_string(slots) +
                                R"(,"fold":{"enabled":true},"prefill":{"enabled":true}})";
    EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(FoldedPackageConfig(overlay))) << slots;
  }
  // Naming the decoder itself as the dense graph is still the unified prefill.
  const Config same = FoldedPackageConfig(
      R"({"max_batch_size":2,"fold":{"enabled":true},"prefill":{"enabled":true,"dense":{"filename":"model.onnx"}}})");
  EXPECT_FALSE(Qwen4HasSeparatePrefillSessions(same));
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(same));
}

TEST(Qwen4MultiSlotConfigTest, SeveralSlotsWithAnInternalMtpHeadNeedTheDflash2Drafter) {
  const std::string overlay =
      R"({"max_batch_size":2,"fold":{"enabled":true,"head_r2":{"filename":"head_r2.onnx"}},"prefill":{"enabled":true}})";
  Config config = FoldedPackageConfig(overlay);
  ExpectConfigDiagnostic(config, "model.dflash2.filename");
  config.model.dflash2.filename = "dflash2.onnx";
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(config));

  // One slot keeps the internal head.
  Config single = FoldedPackageConfig(
      R"({"max_batch_size":1,"fold":{"enabled":true,"head_r2":{"filename":"head_r2.onnx"}},"prefill":{"enabled":true}})");
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(single));
}

TEST(Qwen4MultiSlotConfigTest, TheSlotCountOfTheEngineSettingsIsValidatedLikeTheModelKey) {
  Config config = FoldedPackageConfig(R"({"fold":{"enabled":true},"prefill":{"enabled":false}})");
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(config));  // one slot
  config.engine.dynamic_batching.emplace();
  config.engine.dynamic_batching->max_batch_size = 4;
  ExpectConfigDiagnostic(config, "unified fast prefill");
  config.engine.dynamic_batching->max_batch_size = 9;
  EXPECT_THROW(ValidateQwen4MultiSlotConfig(config), std::out_of_range);
}

// A package that shipped before several slots existed (or that was written for another model type) may carry
// engine.static_batching with the Engine's default of four or a value of its own. The section is configuration of the
// Engine's static path, which the single-slot backend ignored: it must neither size the device nor make a package that
// cannot serve several slots fail to load.
TEST(Qwen4MultiSlotConfigTest, AnEngineStaticBatchingSectionDoesNotAskForSlots) {
  const std::vector<std::string> packages = {
      // no fold stack
      R"({})",
      // the prompt goes through the decode graphs
      R"({"fold":{"enabled":true},"prefill":{"enabled":false}})",
      // a separate prefill graph
      R"({"fold":{"enabled":true},"prefill":{"enabled":true,"dense":{"filename":"dense/model.onnx"}}})",
      // able to serve several slots
      R"({"fold":{"enabled":true},"prefill":{"enabled":true}})",
  };
  for (const std::string& package : packages) {
    for (const char* section : {R"({"max_batch_size":1})", R"({"max_batch_size":4})", R"({"max_batch_size":9})"}) {
      Config config = FoldedPackageConfig(package);
      OverlayConfig(config, std::string{R"({"engine":{"static_batching":)"} + section + "}}");
      ASSERT_TRUE(config.engine.static_batching.has_value()) << package << " " << section;
      EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 1u) << package << " " << section;
      EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(config)) << package << " " << section;
    }
  }

  // The slots a package asks for with its own setting are the ones it gets, whatever the section says.
  Config config = FoldedPackageConfig(R"({"max_batch_size":3,"fold":{"enabled":true},"prefill":{"enabled":true}})");
  OverlayConfig(config, R"({"engine":{"static_batching":{"max_batch_size":9}}})");
  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 3u);
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(config));
  // and a package that cannot serve them is refused for that setting, with the diagnostic that names it.
  Config refused = FoldedPackageConfig(R"({"max_batch_size":3})");
  OverlayConfig(refused, R"({"engine":{"static_batching":{"max_batch_size":1}}})");
  EXPECT_EQ(ResolveQwen4MaxBatchSize(refused), 3u);
  ExpectConfigDiagnostic(refused, "model.qwen4_graph.fold.enabled");
}

// A ring-bank target keeps one bank per row count for the whole batch, so it cannot restore the accepted prefix of every slot.
// The check names the output and runs before the engine binds anything.
TEST(Qwen4MultiSlotConfigTest, SeveralSlotsNeedACompactStateTarget) {
  const std::vector<std::string> compact = {"logits",
                                            "hidden_states_out",
                                            "next_tokens",
                                            "validation.aggregate",
                                            "aux_hidden_states",
                                            "fold.tail_done",
                                            "present_position_ids",
                                            "present.0.key",
                                            "present.1.recurrent_state",
                                            "state_update.1.conv_value",
                                            "state_update.1.recurrent_value"};
  for (size_t slots = 1; slots <= 8; ++slots) {
    EXPECT_NO_THROW(ValidateQwen4BatchedTargetOutputs(slots, compact)) << slots;
  }

  for (const char* ring_output : {"present_mid.0.key", "present_mid2.1.recurrent_state", "present_mid3.1.conv_state",
                                  "head.present_mid.0.key"}) {
    std::vector<std::string> ring = compact;
    ring.emplace_back(ring_output);
    EXPECT_NO_THROW(ValidateQwen4BatchedTargetOutputs(1, ring)) << ring_output;  // single-slot ring targets stay supported
    for (size_t slots = 2; slots <= 8; ++slots) {
      try {
        ValidateQwen4BatchedTargetOutputs(slots, ring);
        ADD_FAILURE() << slots << " slots accepted " << ring_output;
      } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(ring_output), std::string::npos) << message;
        EXPECT_NE(message.find(std::to_string(slots) + " request slots"), std::string::npos) << message;
        EXPECT_NE(message.find("state_update"), std::string::npos) << message;
      }
    }
  }

  // No state_update.* outputs and no ring outputs: nothing restores the accepted prefix either.
  const std::vector<std::string> plain = {"logits", "hidden_states_out", "next_tokens", "present.0.key"};
  EXPECT_NO_THROW(ValidateQwen4BatchedTargetOutputs(1, plain));
  EXPECT_THROW(ValidateQwen4BatchedTargetOutputs(2, plain), std::runtime_error);
  EXPECT_THROW(ValidateQwen4BatchedTargetOutputs(2, {}), std::runtime_error);
}

// validation.aggregate concatenates a [1] DynamicSparseAttention status and a [batch] indexer state status per QSA layer, so
// the batched binding must grow by the selected graph's QSA layer count per extra slot, not by Qwen3.8's twelve.
TEST(Qwen4MultiSlotConfigTest, BatchedStatusWidthFollowsTheGraphsQsaLayers) {
  const auto aggregate_words = [](size_t qsa_layers, size_t slots) { return qsa_layers * 1 + qsa_layers * slots; };
  // Qwen4-35B-A3B (40 layers, QSA every 4th): ten index_key inputs and 20 validation_status_names.
  constexpr size_t kQwen4QsaLayers = 10;
  const size_t qwen4_single = aggregate_words(kQwen4QsaLayers, 1);
  ASSERT_EQ(qwen4_single, 20u);
  EXPECT_EQ(Qwen4BatchedTargetStatusCount(qwen4_single, kQwen4QsaLayers, 1), qwen4_single);
  // Two concurrent requests: 10 + 2 * 10 = 30 words, where a hard-coded twelve would bind 32.
  EXPECT_EQ(Qwen4BatchedTargetStatusCount(qwen4_single, kQwen4QsaLayers, 2), aggregate_words(kQwen4QsaLayers, 2));
  EXPECT_EQ(Qwen4BatchedTargetStatusCount(qwen4_single, kQwen4QsaLayers, 2), 30u);
  for (int slots = 1; slots <= 8; ++slots) {
    EXPECT_EQ(Qwen4BatchedTargetStatusCount(qwen4_single, kQwen4QsaLayers, slots),
              aggregate_words(kQwen4QsaLayers, static_cast<size_t>(slots)))
        << slots;
  }
  // Qwen3.8 keeps twelve QSA layers: 24 words for one slot, 36 for two.
  EXPECT_EQ(Qwen4BatchedTargetStatusCount(aggregate_words(12, 1), 12, 2), 36u);
}

// The batched fold inputs of a target that verifies two rows keep the single-slot control and context sizes, which the
// plane's per-slot layout does not match: several slots are refused for it, and a single slot or a wider verify step is not.
TEST(Qwen4MultiSlotConfigTest, SeveralSlotsNeedAtLeastThreeVerifyRows) {
  for (const int rows : {2, 3, 4, 8}) {
    EXPECT_NO_THROW(ValidateQwen4BatchedVerifyRows(1, rows)) << rows;
  }
  for (size_t slots = 2; slots <= 8; ++slots) {
    for (const int rows : {3, 4, 8}) {
      EXPECT_NO_THROW(ValidateQwen4BatchedVerifyRows(slots, rows)) << slots << " slots, " << rows << " rows";
    }
    for (const int rows : {1, 2}) {
      try {
        ValidateQwen4BatchedVerifyRows(slots, rows);
        ADD_FAILURE() << slots << " slots accepted a target that verifies " << rows << " rows";
      } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(std::to_string(slots) + " request slots"), std::string::npos) << message;
        EXPECT_NE(message.find("verifies " + std::to_string(rows)), std::string::npos) << message;
        EXPECT_NE(message.find("max_batch_size"), std::string::npos) << message;
      }
    }
  }
}

// The same check runs on the model file before any weight is uploaded: the output names come from the protobuf framing of the
// graph, whose initializers are skipped, not parsed.
TEST(Qwen4MultiSlotConfigTest, TheOutputNamesOfTheModelFileAreReadWithoutParsingItsInitializers) {
  const auto dir = MakeScratchDir("onnx_outputs");
  const std::vector<std::string> outputs = {"logits", "present_mid.0.key", "state_update.1.conv_value", "next_tokens"};

  const auto small = WriteFile(dir / "small.onnx", OnnxModelBytes(outputs));
  ASSERT_TRUE(ReadQwen4OnnxOutputNames(small).has_value());
  EXPECT_EQ(*ReadQwen4OnnxOutputNames(small), outputs);  // the input and value_info entries are not outputs

  const auto big = WriteFile(dir / "big.onnx", OnnxModelBytes(outputs, size_t{3} << 20));
  ASSERT_GT(std::filesystem::file_size(big), size_t{3} << 20);
  EXPECT_EQ(ReadQwen4OnnxOutputNames(big), std::optional<std::vector<std::string>>{outputs});

  std::vector<std::string> many;
  for (int i = 0; i < 300; ++i) many.push_back("state_update." + std::to_string(i) + ".conv_value");
  EXPECT_EQ(ReadQwen4OnnxOutputNames(WriteFile(dir / "many.onnx", OnnxModelBytes(many, 1000))),
            std::optional<std::vector<std::string>>{many});

  // SpeculativePrefixCommit head_rows attribute is parsed from NodeProto without reading initializers.
  const std::string attr_head_rows = ProtoBytes(1, "head_rows") + ProtoVarintField(3, 3);
  const std::string spc_node = ProtoBytes(4, "SpeculativePrefixCommit") + ProtoBytes(5, attr_head_rows);
  const std::string spc_graph = ProtoBytes(1, spc_node) + ProtoBytes(12, ProtoValueInfo("logits"));
  const std::string spc_model = ProtoVarintField(1, 9) + ProtoBytes(7, spc_graph);
  const auto spc_file = WriteFile(dir / "spc.onnx", spc_model);
  EXPECT_EQ(ReadQwen4OnnxSpeculativePrefixCommitHeadRows(spc_file), std::optional<int64_t>{3});
  EXPECT_THROW(ValidateQwen4FoldHeadRows(ReadQwen4OnnxSpeculativePrefixCommitHeadRows(spc_file), 4),
               std::runtime_error);

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4ActiveVerifyRowsTest, RequiresSelectedGraphToOptInToActiveRowCommits) {
  const auto dir = MakeScratchDir("onnx_active_rows");
  const auto write_graph = [&](const char* filename, const std::string& attr) {
    const std::string node = ProtoBytes(4, "SpeculativePrefixCommit") + attr;
    return WriteFile(dir / filename, ProtoVarintField(1, 9) + ProtoBytes(7, ProtoBytes(1, node)));
  };
  const auto opt_in = [](uint64_t value) {
    return ProtoBytes(5, ProtoBytes(1, "use_active_verify_rows") + ProtoVarintField(3, value));
  };
  EXPECT_FALSE(Qwen4OnnxPrefixCommitUsesActiveRows(write_graph("reused.onnx", "")));
  EXPECT_FALSE(Qwen4OnnxPrefixCommitUsesActiveRows(write_graph("disabled.onnx", opt_in(0))));
  EXPECT_TRUE(Qwen4OnnxPrefixCommitUsesActiveRows(write_graph("fresh.onnx", opt_in(1))));

  // The target session loads by path; the opt-in is read from that file around the load, and a file replaced while the
  // session loads is rejected rather than paired with the other graph's setting.
  const auto swapped = write_graph("swapped.onnx", opt_in(1));
  int loads = 0;
  EXPECT_TRUE(LoadQwen4TargetGraphByPath(swapped, [&] { ++loads; }));
  EXPECT_EQ(loads, 1);
  EXPECT_THROW(LoadQwen4TargetGraphByPath(swapped, [&] { write_graph("swapped.onnx", opt_in(0)); }),
               std::runtime_error);
  EXPECT_FALSE(LoadQwen4TargetGraphByPath(swapped, [] {}));
  EXPECT_THROW(LoadQwen4TargetGraphByPath(dir / "missing.onnx", [&] { ++loads; }), std::runtime_error);
  EXPECT_EQ(loads, 1);

  // Non-ASCII package folders are opened through the wide path on Windows, and a symlinked graph reads its target.
#if defined(__cpp_char8_t)
  const auto unicode_dir = dir / std::filesystem::path(u8"\u00e9t\u00e9_\u6a21\u578b");
#else
  const auto unicode_dir = dir / std::filesystem::u8path("\xc3\xa9t\xc3\xa9_\xe6\xa8\xa1\xe5\x9e\x8b");
#endif
  std::filesystem::create_directories(unicode_dir);
  const std::string unicode_model =
      ProtoVarintField(1, 9) + ProtoBytes(7, ProtoBytes(1, ProtoBytes(4, "SpeculativePrefixCommit") + opt_in(1)));
  const auto unicode_graph = WriteFile(unicode_dir / "model.onnx", unicode_model);
  EXPECT_TRUE(LoadQwen4TargetGraphByPath(unicode_graph, [] {}));
  std::error_code link_error;
  std::filesystem::create_symlink(unicode_graph, dir / "linked.onnx", link_error);
  if (!link_error) EXPECT_TRUE(LoadQwen4TargetGraphByPath(dir / "linked.onnx", [] {}));

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4ActiveVerifyRowsTest, TrimsWithoutCommitAttributeOnlyForCapturedRunsOnAFixedProvider) {
  // Eager runs (no CUDA graph, or no warmup capture before live decoding) never trim without the graph attribute.
  for (const char* override_value : {"", "1", "0"}) {
    EXPECT_FALSE(Qwen4TrimsVerifyRowsWithoutCommitAttribute(override_value, false, true));
    EXPECT_FALSE(Qwen4TrimsVerifyRowsWithoutCommitAttribute(override_value, true, false));
  }
  // The CUDA EP is loaded independently of the ORT core and cannot prove onnxruntime#34551, so a captured run trims
  // only when the user declares the fixed provider; any core version alone keeps full-width verification.
  EXPECT_FALSE(Qwen4TrimsVerifyRowsWithoutCommitAttribute("", true, true));
  EXPECT_FALSE(Qwen4TrimsVerifyRowsWithoutCommitAttribute("0", true, true));
  EXPECT_FALSE(Qwen4TrimsVerifyRowsWithoutCommitAttribute("auto", true, true));
  EXPECT_TRUE(Qwen4TrimsVerifyRowsWithoutCommitAttribute("1", true, true));

  // warmup=true does not capture the target when its capacity cannot hold one rotation of every bank after a
  // verify window.
  const Qwen4DflashWarmupPlan on = PlanQwen4DflashWarmup(true, 8, 2);
  EXPECT_FALSE(Qwen4DflashWarmupRunsTarget(on, 24, 8, 2));
  EXPECT_TRUE(Qwen4DflashWarmupRunsTarget(on, 25, 8, 2));
  EXPECT_FALSE(Qwen4DflashWarmupRunsTarget(PlanQwen4DflashWarmup(false, 8, 2), 4096, 8, 2));
}

TEST(Qwen4SessionOptionsTest, CudaPrefillFastPathsDefaultOnButKeepExplicitEntries) {
  const auto entry = [](const OrtSessionOptions& options, const char* key) {
    if (!options.HasConfigEntry(key)) return std::string{"<unset>"};
    size_t size = 0;
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, nullptr, &size));
    std::string value(size, '\0');
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, value.data(), &size));
    if (!value.empty() && value.back() == '\0') value.pop_back();
    return value;
  };
  constexpr const char* kKeys[] = {"ep.cuda.matmul_nbits_w8a8_prefill", "ep.cuda.hyper_connection_hc8_fused_up",
                                   "ep.cuda.hyper_connection_hc8_w8a8_down_prefill",
                                   "ep.cuda.router_gate_up_w8a8_prefill"};
  // The target and the split Stage 0 sessions both start from options the config may already have filled in.
  for (const int compute_major : {0, 8, 9, 12}) {
    for (const char* disabled : kKeys) {
      auto options = OrtSessionOptions::Create();
      options->AddConfigEntry(disabled, "0");
      ApplyQwen4CudaPrefillDefaults(*options, compute_major);
      for (const char* key : kKeys) {
        const bool left_to_ep = compute_major == 9 && std::string_view{key} == kKeys[1];
        const char* default_value = left_to_ep ? "<unset>" : "1";
        EXPECT_EQ(entry(*options, key), std::string_view{key} == disabled ? "0" : default_value)
            << key << " on SM " << compute_major;
      }
    }
  }

  auto forced = OrtSessionOptions::Create();
  forced->AddConfigEntry(kKeys[1], "1");
  ApplyQwen4CudaPrefillDefaults(*forced, 9);
  EXPECT_EQ(entry(*forced, kKeys[1]), "1");
}

TEST(Qwen4MultiSlotConfigTest, ARingBankTargetFileIsRefusedForSeveralSlotsBeforeAnyWeightIsUploaded) {
  const auto dir = MakeScratchDir("onnx_ring_target");
  const std::vector<std::string> compact = {"logits", "next_tokens", "present.0.key", "state_update.1.conv_value"};
  const auto compact_file = WriteFile(dir / "compact.onnx", OnnxModelBytes(compact, 4096));
  for (size_t slots = 1; slots <= 8; ++slots) EXPECT_NO_THROW(ValidateQwen4TargetModelFile(slots, compact_file)) << slots;

  for (const char* ring_output : {"present_mid.0.key", "present_mid2.1.recurrent_state", "present_mid3.1.conv_state"}) {
    std::vector<std::string> ring = compact;
    ring.emplace_back(ring_output);
    const auto ring_file = WriteFile(dir / "ring.onnx", OnnxModelBytes(ring, 4096));
    EXPECT_NO_THROW(ValidateQwen4TargetModelFile(1, ring_file)) << ring_output;
    for (size_t slots = 2; slots <= 8; ++slots) {
      try {
        ValidateQwen4TargetModelFile(slots, ring_file);
        ADD_FAILURE() << slots << " slots accepted " << ring_output;
      } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(ring_output), std::string::npos) << message;
        EXPECT_NE(message.find(std::to_string(slots) + " request slots"), std::string::npos) << message;
      }
    }
  }

  const auto plain_file = WriteFile(dir / "plain.onnx", OnnxModelBytes({"logits", "present.0.key"}));
  EXPECT_THROW(ValidateQwen4TargetModelFile(2, plain_file), std::runtime_error);  // no state_update.* outputs

  // A single slot has no restriction and reads nothing: not even a file that does not exist.
  EXPECT_NO_THROW(ValidateQwen4TargetModelFile(1, dir / "missing.onnx"));

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// A file the reader cannot make sense of (an ORT-format model, a truncated or damaged one) is not an error of its own: the
// outputs of the session, which ORT loads and checks anyway, stay authoritative.
TEST(Qwen4MultiSlotConfigTest, AFileThatIsNotAnOnnxProtobufIsLeftToTheCheckAgainstTheSession) {
  const auto dir = MakeScratchDir("onnx_malformed");
  const std::string model = OnnxModelBytes({"logits", "present_mid.0.key"}, 256);

  std::map<std::string, std::string> files;
  files["empty"] = "";
  files["text"] = "this is not a model";
  files["ort_format"] = std::string("\x1c\x00\x00\x00ORTM\x00\x00\x00\x00", 12);
  files["truncated_in_the_graph"] = model.substr(0, model.size() / 2);
  files["truncated_in_a_varint"] = ProtoVarint(1u << 3) + ProtoVarint(7) + std::string(1, '\x80');
  files["no_graph"] = ProtoVarintField(1, 9) + ProtoBytes(2, "tests");
  files["a_graph_without_outputs"] = ProtoBytes(7, ProtoBytes(2, "main_graph") + ProtoBytes(11, ProtoValueInfo("x")));
  files["two_graphs"] = model + model;
  files["a_name_that_leaves_its_message"] =
      ProtoBytes(7, ProtoBytes(12, ProtoVarint((1u << 3) | 2) + ProtoVarint(100) + "short"));
  files["an_output_without_a_name"] = ProtoBytes(7, ProtoBytes(12, ProtoBytes(2, "type only")));
  files["a_group"] = ProtoBytes(7, ProtoBytes(12, ProtoValueInfo("logits")) + ProtoVarint((9u << 3) | 3));
  files["an_endless_varint"] = ProtoVarint((7u << 3) | 2) + std::string(12, '\xff');
  files["a_huge_value_info"] = ProtoBytes(7, ProtoBytes(12, ProtoBytes(2, std::string((size_t{1} << 20) + 1, '\x08'))));

  for (const auto& [label, bytes] : files) {
    const auto file = WriteFile(dir / (label + ".onnx"), bytes);
    EXPECT_FALSE(ReadQwen4OnnxOutputNames(file).has_value()) << label;
    EXPECT_NO_THROW(ValidateQwen4TargetModelFile(8, file)) << label;
  }
  EXPECT_FALSE(ReadQwen4OnnxOutputNames(dir / "missing.onnx").has_value());
  EXPECT_NO_THROW(ValidateQwen4TargetModelFile(8, dir / "missing.onnx"));
  EXPECT_FALSE(ReadQwen4OnnxOutputNames(dir).has_value());  // a directory

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

// Creates the empty files of a package folder, relative to `root`.
void TouchPackageFiles(const std::filesystem::path& root, const std::vector<std::string>& files) {
  for (const std::string& file : files) {
    std::filesystem::create_directories((root / file).parent_path());
    WriteFile(root / file, "");
  }
}

// What the model constructor asks of the package folder: a regular file under the model folder.
std::function<bool(const std::string&)> FilesOf(const std::filesystem::path& root) {
  return [root](const std::string& file) {
    std::error_code error;
    return std::filesystem::is_regular_file(root / file, error);
  };
}

std::string ResolveTarget(const std::filesystem::path& root, const std::string& decoder, const std::string& context_request,
                          const std::string& mtp_drafts = "") {
  return ResolveQwen4TargetGraphFilename(decoder, context_request, mtp_drafts, FilesOf(root));
}

std::string ResolveTargetError(const std::filesystem::path& root, const std::string& decoder, const std::string& context_request) {
  try {
    const std::string chosen = ResolveTarget(root, decoder, context_request);
    ADD_FAILURE() << "'" << chosen << "' was chosen for the tier request '" << context_request << "'";
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return {};
}

void RemoveScratchDir(const std::filesystem::path& dir) {
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

}  // namespace

// The tier graphs of a package whose decoder sits in a sub-folder (target/model.onnx) are its siblings, not files of the model
// folder. Filesystem only: no GPU, no Windows.
TEST(Qwen4ContextTierTest, TierGraphsAreResolvedNextToTheConfiguredDecoder) {
  const auto dir = MakeScratchDir("tier_subfolder");
  TouchPackageFiles(dir, {"target/model.onnx", "target/model_8k.onnx", "target/model_16k.onnx", "target/model_dynamic_ctx.onnx",
                          "model_128k.onnx", "a/b/model.onnx", "a/b/model_2k.onnx"});

  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "8k"), "target/model_8k.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "8192"), "target/model_8k.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "16K"), "target/model_16k.onnx");
  EXPECT_EQ(ResolveTarget(dir, "a/b/model.onnx", "2048"), "a/b/model_2k.onnx");
  // No graph of the tier: the dynamic-context graph next to the decoder. The model_128k.onnx of the model folder is not a sibling.
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "64k"), "target/model_dynamic_ctx.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "128k"), "target/model_dynamic_ctx.onnx");
  // A decoder in the model folder keeps resolving there.
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "128k"), "model_128k.onnx");
  // The 32k tier is the package graph.
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "32k"), "target/model.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "32768"), "target/model.onnx");

  // The callable decides what exists: a graph supplied from memory is as good as a file.
  const auto from_memory = [](const std::string& file) { return file == "target/model_8k.onnx"; };
  EXPECT_EQ(ResolveQwen4TargetGraphFilename("target/model.onnx", "8k", "", from_memory), "target/model_8k.onnx");

  // Auxiliary MTP heads (head_r2, head_s1, head_s2) resolve their matching tier / dynamic_ctx sibling in the same way.
  TouchPackageFiles(dir, {"mtp/head_r2.onnx", "mtp/head_r2_2k.onnx", "mtp/head_r2_dynamic_ctx.onnx",
                          "mtp/head_s1.onnx", "mtp/head_s1_8k.onnx", "mtp/head_s2.onnx", "mtp/head_s2_8k.onnx"});
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_r2.onnx", "", FilesOf(dir)), "mtp/head_r2.onnx");
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_r2.onnx", "2k", FilesOf(dir)), "mtp/head_r2_2k.onnx");
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_r2.onnx", "16k", FilesOf(dir)), "mtp/head_r2_dynamic_ctx.onnx");
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_r2.onnx", "32k", FilesOf(dir)), "mtp/head_r2.onnx");
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_s1.onnx", "8k", FilesOf(dir)), "mtp/head_s1_8k.onnx");
  EXPECT_EQ(ResolveQwen4AuxiliaryGraphFilename("mtp/head_s2.onnx", "8k", FilesOf(dir)), "mtp/head_s2_8k.onnx");
  RemoveScratchDir(dir);
}

// A 32K package need not contain the default graph, and the 32k tier is existence-checked like the others.
TEST(Qwen4ContextTierTest, TheThirtyTwoKTierFollowsTheFallbackChainOfTheOtherTiers) {
  for (const std::string& folder : {std::string{}, std::string{"target/"}}) {
    SCOPED_TRACE("folder '" + folder + "'");
    const std::string decoder = folder + "model.onnx";
    const auto dir = MakeScratchDir("tier_32k");

    // Only model_32k.onnx.
    TouchPackageFiles(dir, {folder + "model_32k.onnx"});
    EXPECT_EQ(ResolveTarget(dir, decoder, "32k"), folder + "model_32k.onnx");
    EXPECT_EQ(ResolveTarget(dir, decoder, "32768"), folder + "model_32k.onnx");
    EXPECT_EQ(ResolveTarget(dir, decoder, "32K"), folder + "model_32k.onnx");

    // Only model_dynamic_ctx.onnx.
    RemoveScratchDir(dir);
    std::filesystem::create_directories(dir);
    TouchPackageFiles(dir, {folder + "model_dynamic_ctx.onnx"});
    EXPECT_EQ(ResolveTarget(dir, decoder, "32k"), folder + "model_dynamic_ctx.onnx");
    EXPECT_EQ(ResolveTarget(dir, decoder, "8k"), folder + "model_dynamic_ctx.onnx");

    // The package graph is the 32K one, so it is preferred to the dynamic-context graph, but not to an explicit model_32k.onnx.
    TouchPackageFiles(dir, {decoder});
    EXPECT_EQ(ResolveTarget(dir, decoder, "32k"), decoder);
    EXPECT_EQ(ResolveTarget(dir, decoder, "8k"), folder + "model_dynamic_ctx.onnx");
    TouchPackageFiles(dir, {folder + "model_32k.onnx"});
    EXPECT_EQ(ResolveTarget(dir, decoder, "32k"), folder + "model_32k.onnx");

    // Only the decoder: the other tiers fall back to it as they always did.
    RemoveScratchDir(dir);
    std::filesystem::create_directories(dir);
    TouchPackageFiles(dir, {decoder});
    EXPECT_EQ(ResolveTarget(dir, decoder, "32k"), decoder);
    EXPECT_EQ(ResolveTarget(dir, decoder, "64k"), decoder);
    RemoveScratchDir(dir);
  }
}

TEST(Qwen4ContextTierTest, ARequestThatMatchesNoGraphIsAClearErrorNamingEveryTriedPath) {
  const auto dir = MakeScratchDir("tier_missing");
  TouchPackageFiles(dir, {"unrelated.onnx", "model_8k.onnx"});  // not next to target/model.onnx

  const std::string tier_8k = ResolveTargetError(dir, "target/model.onnx", "8k");
  for (const char* needle : {"ORT_QWEN4_CONTEXT_LENGTH=8k", "'target/model_8k.onnx'", "'target/model_dynamic_ctx.onnx'", "'target/model.onnx'"}) {
    EXPECT_NE(tier_8k.find(needle), std::string::npos) << needle << " in: " << tier_8k;
  }
  EXPECT_EQ(tier_8k.find("'model_8k.onnx'"), std::string::npos) << tier_8k;

  const std::string tier_32k = ResolveTargetError(dir, "model.onnx", "32768");
  for (const char* needle : {"ORT_QWEN4_CONTEXT_LENGTH=32768", "'32k'", "'model_32k.onnx'", "'model.onnx'", "'model_dynamic_ctx.onnx'"}) {
    EXPECT_NE(tier_32k.find(needle), std::string::npos) << needle << " in: " << tier_32k;
  }
  RemoveScratchDir(dir);
}

// Without a context request the decoder is the configured one: no file is looked up, so a missing decoder is still reported by
// the session creation, and an empty request is no request.
TEST(Qwen4ContextTierTest, WithoutARequestTheDecoderIsKeptAsConfigured) {
  std::vector<std::string> looked_up;
  const auto exists = [&looked_up](const std::string& file) {
    looked_up.push_back(file);
    return false;
  };
  for (const char* drafts : {"", "0", "4", "-1", "x"}) {
    EXPECT_EQ(ResolveQwen4TargetGraphFilename("target/model.onnx", "", drafts, exists), "target/model.onnx") << drafts;
    EXPECT_EQ(ResolveQwen4TargetGraphFilename("model.onnx", "", drafts, exists), "model.onnx") << drafts;
  }
  EXPECT_TRUE(looked_up.empty());
}

TEST(Qwen4ContextTierTest, TheMtpDraftsHookPicksTheGraphOfThatWidthNextToTheDecoderOrUnderTarget) {
  const auto dir = MakeScratchDir("tier_drafts");
  TouchPackageFiles(dir, {"model.onnx", "model_s3.onnx", "target/model_s3.onnx", "target/model_s2.onnx", "target/model.onnx",
                          "target/model_s4.onnx", "model_8k.onnx"});
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "", "2"), "model_s3.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "", "1"), "target/model_s2.onnx");  // no model_s2.onnx next to the decoder
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "", "3"), "target/model_s4.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "", "2"), "target/model_s3.onnx");
  // No graph of that width: the decoder.
  std::filesystem::remove(dir / "target/model_s4.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "", "3"), "model.onnx");
  EXPECT_EQ(ResolveTarget(dir, "target/model.onnx", "", "3"), "target/model.onnx");
  // A context request takes precedence over the hook.
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "8k", "2"), "model_8k.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "", "2"), "model_s3.onnx");
  RemoveScratchDir(dir);
}

TEST(Qwen4ContextTierTest, ARequestIsLowerCasedAndTheTierCountsFoldToTheirNames) {
  EXPECT_EQ(NormalizeQwen4ContextTier(""), "");
  const std::vector<std::pair<std::string, std::string>> tiers = {
      {"2k", "2k"}, {"8K", "8k"}, {"128K", "128k"}, {"256K", "256k"}, {"512K", "512k"}, {"1M", "1m"}, {"2048", "2k"}, {"8192", "8k"}, {"16384", "16k"}, {"32768", "32k"}, {"65536", "64k"}, {"131072", "128k"}, {"262144", "256k"}, {"524288", "512k"}, {"1048576", "1m"}, {"4096", "4096"}, {"Dynamic", "dynamic"}};
  for (const auto& [request, tier] : tiers) EXPECT_EQ(NormalizeQwen4ContextTier(request), tier) << request;

  const auto dir = MakeScratchDir("tier_1m_coexist");
  TouchPackageFiles(dir, {"model.onnx", "model_1m.onnx"});
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "256k"), "model.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "512k"), "model_1m.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "524288"), "model_1m.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "1m"), "model_1m.onnx");
  EXPECT_EQ(ResolveTarget(dir, "model.onnx", "1048576"), "model_1m.onnx");
  RemoveScratchDir(dir);

  // A tier becomes part of a file name: nothing that could leave the folder or name another file is accepted.
  for (const char* request : {"../8k", "8 k", "8k\n", "model_8k.onnx", "8k/", "8k\\", "k\xc3\xa9"}) {
    EXPECT_THROW(NormalizeQwen4ContextTier(request), std::invalid_argument) << request;
  }
  bool looked_up = false;
  const auto exists = [&looked_up](const std::string&) {
    looked_up = true;
    return true;
  };
  EXPECT_THROW(ResolveQwen4TargetGraphFilename("model.onnx", "../8k", "", exists), std::invalid_argument);
  EXPECT_FALSE(looked_up);
}

// The pre-upload reader of the output names must see the graph that CreateSession opens: the constructor resolves the file once
// and hands the one name to both.
TEST(Qwen4ContextTierTest, TheOutputNamesAreReadFromTheGraphThatTheTierSelects) {
  const auto dir = MakeScratchDir("tier_reader");
  const std::vector<std::string> compact = {"logits", "next_tokens", "present.0.key", "state_update.1.conv_value"};
  const std::vector<std::string> ring = {"logits", "next_tokens", "present.0.key", "present_mid.0.key"};
  std::filesystem::create_directories(dir / "target");
  WriteFile(dir / "target/model.onnx", OnnxModelBytes(ring, 64));
  WriteFile(dir / "target/model_8k.onnx", OnnxModelBytes(compact, 64));

  const std::string decoder = ResolveTarget(dir, "target/model.onnx", "");
  EXPECT_EQ(decoder, "target/model.onnx");
  EXPECT_THROW(ValidateQwen4TargetModelFile(2, dir / decoder), std::runtime_error);  // a ring-bank graph cannot serve 2 slots

  const std::string tier = ResolveTarget(dir, "target/model.onnx", "8k");
  EXPECT_EQ(tier, "target/model_8k.onnx");
  EXPECT_NO_THROW(ValidateQwen4TargetModelFile(2, dir / tier));
  ASSERT_TRUE(ReadQwen4OnnxOutputNames(dir / tier).has_value());
  EXPECT_EQ(*ReadQwen4OnnxOutputNames(dir / tier), compact);
  RemoveScratchDir(dir);
}

// Synchronizing the capacity of the target graph is distinct from enlarging the generation budget of a request. Source checks,
// no Engine allocation run: Engine::CreateRequest takes the budget from search.max_length.
TEST(Qwen4ContextSyncTest, WithoutAContextRequestASmallerLimitIsKeptAndALargerOneIsClamped) {
  const int64_t positions = 33032;  // the 32K graph
  const Qwen4GraphContext limited = SyncQwen4GraphContext(positions, 4096, false);
  EXPECT_EQ(limited.kv_capacity, 33032);
  EXPECT_EQ(limited.context_length, 33024);
  EXPECT_EQ(limited.max_length, 4096);  // not 33024

  EXPECT_EQ(SyncQwen4GraphContext(positions, 1, false).max_length, 1);
  EXPECT_EQ(SyncQwen4GraphContext(positions, 33023, false).max_length, 33023);
  EXPECT_EQ(SyncQwen4GraphContext(positions, 33024, false).max_length, 33024);
  for (const int limit : {33025, 33032, 40000, 131072, std::numeric_limits<int>::max()}) {
    const Qwen4GraphContext clamped = SyncQwen4GraphContext(positions, limit, false);
    EXPECT_EQ(clamped.max_length, 33024) << limit;
    EXPECT_EQ(clamped.kv_capacity, 33032) << limit;
    EXPECT_EQ(clamped.context_length, 33024) << limit;
  }
  // A missing limit has nothing to keep: the whole context.
  for (const int limit : {0, -1}) EXPECT_EQ(SyncQwen4GraphContext(positions, limit, false).max_length, 33024) << limit;
}

TEST(Qwen4ContextSyncTest, ARequestedContextTierTakesTheWholeContextAsDocumented) {
  for (const int limit : {0, 1, 4096, 33024, 40000}) {
    const Qwen4GraphContext context = SyncQwen4GraphContext(33032, limit, true);
    EXPECT_EQ(context.kv_capacity, 33032) << limit;
    EXPECT_EQ(context.context_length, 33024) << limit;
    EXPECT_EQ(context.max_length, 33024) << limit;
  }
}

TEST(Qwen4ContextSyncTest, TheCapacityFollowsEveryGraphWhateverTheLimit) {
  for (const int64_t positions : {2056, 8200, 16392, 33032, 65544, 131080}) {
    const int context_length = static_cast<int>(positions) - kQwen4GraphIdMaxRows;
    for (const bool requested : {false, true}) {
      for (const int limit : {0, 4096, 70000}) {
        const Qwen4GraphContext context = SyncQwen4GraphContext(positions, limit, requested);
        EXPECT_EQ(context.kv_capacity, positions) << positions;
        EXPECT_EQ(context.context_length, context_length) << positions;
        EXPECT_LE(context.max_length, context.context_length) << positions << " " << limit << " " << requested;
        const int expected = requested || limit == 0 ? context_length : std::min(limit, context_length);
        EXPECT_EQ(context.max_length, expected) << positions << " " << limit << " " << requested;
      }
    }
  }
  // A graph no wider than the verify rows still leaves one position of context; one that has no positions is no graph.
  for (const int64_t positions : {1, 8, 9}) {
    EXPECT_EQ(SyncQwen4GraphContext(positions, 4096, false).kv_capacity, positions);
    EXPECT_EQ(SyncQwen4GraphContext(positions, 4096, false).context_length, std::max<int64_t>(1, positions - kQwen4GraphIdMaxRows));
  }
  EXPECT_THROW(SyncQwen4GraphContext(0, 4096, false), std::invalid_argument);
  EXPECT_THROW(SyncQwen4GraphContext(-1, 4096, true), std::invalid_argument);
  EXPECT_EQ(SyncQwen4GraphContext(int64_t{1} << 40, 4096, false).kv_capacity, std::numeric_limits<int>::max());

  // Padded past_position_ids (e.g. 33040 positions for a 33028 KV cache) must not override the static KV cache capacity.
  const std::vector<Qwen4CacheInput> padded = {
      {"past_position_ids", {-1, 33040}},
      {"past_key_values.3.key", {-1, 2, 33028, 256}},
      {"past_key_values.3.index_key", {-1, 8260, 128}},
  };
  const int64_t kv_cap = ResolveQwen4GraphKvCapacity(padded);
  EXPECT_EQ(kv_cap, 33028);
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(padded, static_cast<int>(kv_cap), "target"));
}

TEST(Qwen4ContextSyncTest, MaxRequestLengthCapsToRotaryPositionsMinusVerifyRows) {
  Qwen4GraphLimits exact_256k{};
  exact_256k.rotary_positions = 262144;
  // Unpadded 262,144-row rotary table leaves 8 verify rows of headroom for DFlash2 (block_size = 8).
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, exact_256k, 8), 262136u);
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, exact_256k, 2), 262142u);
  // A smaller kv_limit or context_length still wins.
  EXPECT_EQ(ResolveQwen4MaxRequestLength(131072, 262144, exact_256k, 8), 131072u);
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 65536, exact_256k, 8), 65536u);

  // Padded rotary tables (>= 262,144 + verify_rows) preserve the full 262,144 ceiling.
  Qwen4GraphLimits padded_256k{};
  padded_256k.rotary_positions = 262160;
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, padded_256k, 8), 262144u);

  // Undeclared rotary limits leave the KV / context limit unchanged.
  Qwen4GraphLimits undeclared{};
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, std::nullopt, 8), 262144u);
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, undeclared, 8), 262144u);
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 0, std::nullopt, 8), 262144u);

  // Degenerate rotary_positions <= verify_rows clamps to 1 rather than 0 (unlimited).
  Qwen4GraphLimits tiny{};
  tiny.rotary_positions = 8;
  EXPECT_EQ(ResolveQwen4MaxRequestLength(262144, 262144, tiny, 8), 1u);
}

// The DFlash drafter's prompt-feature buffer gives every slot Qwen4DflashPromptSlotRows rows. The warm-up of the drafter views
// verify_rows rows of every slot from it, so a prefill.chunk below the verify width (chunk 4 against S=8) must not shrink it.
TEST(Qwen4DflashPromptBufferTest, EverySlotOwnsAtLeastAChunkAndTheVerifyWidthOfRows) {
  EXPECT_EQ(Qwen4DflashPromptSlotRows(4, 8), 8u);
  EXPECT_EQ(Qwen4DflashPromptSlotRows(1, 2), 2u);
  EXPECT_EQ(Qwen4DflashPromptSlotRows(8, 8), 8u);
  EXPECT_EQ(Qwen4DflashPromptSlotRows(9, 8), 9u);
  EXPECT_EQ(Qwen4DflashPromptSlotRows(2048, 8), 2048u);
  for (const int chunk : {1, 2, 3, 4, 7, 8, 9, 16, 512, 2048}) {
    for (int verify_rows = 2; verify_rows <= 8; ++verify_rows) {
      const size_t slot_rows = Qwen4DflashPromptSlotRows(chunk, verify_rows);
      EXPECT_GE(slot_rows, static_cast<size_t>(chunk));
      EXPECT_GE(slot_rows, static_cast<size_t>(verify_rows));
      for (size_t batch = 1; batch <= 8; ++batch) {
        // The rows of the warm-up view (batch x verify_rows) fit the buffer (batch x slot_rows).
        EXPECT_LE(batch * static_cast<size_t>(verify_rows), batch * slot_rows) << chunk << "/" << verify_rows << "/" << batch;
      }
    }
  }
  EXPECT_THROW(Qwen4DflashPromptSlotRows(0, 8), std::invalid_argument);
  EXPECT_THROW(Qwen4DflashPromptSlotRows(4, 0), std::invalid_argument);
  EXPECT_THROW(Qwen4DflashPromptSlotRows(-1, 8), std::invalid_argument);
}

// Reset() and ResetSlot(0) forget the prompt of the request the slot served, so a long-lived engine holds the prompt of the
// request in flight only and its host memory does not grow with the number of tokens served.
TEST(Qwen4PromptTokensTest, ForgettingAPromptDropsItsTokensAndTheBufferOfALongOne) {
  std::vector<int32_t> tokens;
  Qwen4ForgetPromptTokens(tokens);  // nothing to forget
  EXPECT_TRUE(tokens.empty());

  // A request whose prompt arrives in 8-token chunks.
  for (int chunk = 0; chunk < 100; ++chunk) tokens.insert(tokens.end(), 8, chunk);
  ASSERT_EQ(tokens.size(), 800u);
  const size_t short_capacity = tokens.capacity();
  Qwen4ForgetPromptTokens(tokens);
  EXPECT_TRUE(tokens.empty());
  EXPECT_EQ(tokens.capacity(), short_capacity) << "a short prompt keeps its buffer for the next request";

  // The next request starts from an empty prompt, not from the previous one.
  tokens.insert(tokens.end(), {1, 2, 3});
  EXPECT_EQ(tokens, (std::vector<int32_t>{1, 2, 3}));
  Qwen4ForgetPromptTokens(tokens);

  tokens.assign(4 * kQwen4RetainedPromptTokens, 7);
  ASSERT_GT(tokens.capacity(), kQwen4RetainedPromptTokens);
  Qwen4ForgetPromptTokens(tokens);
  EXPECT_TRUE(tokens.empty());
  EXPECT_LE(tokens.capacity(), kQwen4RetainedPromptTokens) << "the buffer of a long prompt is given back";

  // Many requests, none longer than the retained size: the allocation stays where it is.
  for (int request = 0; request < 1000; ++request) {
    tokens.assign(kQwen4RetainedPromptTokens, request);
    Qwen4ForgetPromptTokens(tokens);
    EXPECT_TRUE(tokens.empty());
    EXPECT_LE(tokens.capacity(), kQwen4RetainedPromptTokens);
  }
}

// A device with several slots keeps the validation bits of a decode in the slot that ran it. Its decode status is the status of
// every slot that started a decode, slot 0 or not, and a slot that never started is not even read.
namespace {

struct ScriptedStatusBits {
  std::map<size_t, int64_t> bits;
  std::vector<size_t> read;
  std::function<int64_t(size_t)> Reader() {
    return [this](size_t slot) {
      read.push_back(slot);
      const auto found = bits.find(slot);
      return found == bits.end() ? int64_t{0} : found->second;
    };
  }
};

std::string StatusMessage(std::span<const bool> started, const std::function<int64_t(size_t)>& reader) {
  try {
    CheckQwen4DecodeStatus(started, reader);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

}  // namespace

TEST(Qwen4DecodeStatusTest, OnlySlotsThatStartedADecodeAreReadAndCleanBitsPass) {
  ScriptedStatusBits device;
  const std::array<bool, 4> started{true, true, false, true};
  const auto reader = device.Reader();
  EXPECT_NO_THROW(CheckQwen4DecodeStatus(started, reader));
  EXPECT_EQ(device.read, (std::vector<size_t>{0, 1, 3}));

  device.read.clear();
  device.bits[2] = 8;  // bits of a slot that never started a decode (stale memory) are not looked at
  EXPECT_NO_THROW(CheckQwen4DecodeStatus(started, reader));
  EXPECT_EQ(device.read, (std::vector<size_t>{0, 1, 3}));

  const std::array<bool, 3> none{false, false, false};
  device.read.clear();
  EXPECT_NO_THROW(CheckQwen4DecodeStatus(none, reader));
  EXPECT_TRUE(device.read.empty());
  EXPECT_NO_THROW(CheckQwen4DecodeStatus(std::span<const bool>{}, reader));
}

TEST(Qwen4DecodeStatusTest, ErrorBitsOfANonZeroSlotAreReportedAndNameTheSlot) {
  const std::array<bool, 4> started{true, true, false, true};
  for (const size_t failing : {size_t{1}, size_t{3}}) {
    ScriptedStatusBits device;
    device.bits[failing] = 4;
    const std::string message = StatusMessage(started, device.Reader());
    EXPECT_NE(message.find("slot " + std::to_string(failing) + "=4"), std::string::npos) << message;
    EXPECT_NE(message.find("device error bits"), std::string::npos) << message;
    EXPECT_EQ(message.find("slot 0"), std::string::npos) << message;
  }
}

TEST(Qwen4DecodeStatusTest, EverySlotWithErrorBitsIsNamedAndEveryStartedSlotIsStillRead) {
  ScriptedStatusBits device;
  device.bits[0] = 1;
  device.bits[3] = 6;
  const std::array<bool, 4> started{true, true, false, true};
  const std::string message = StatusMessage(started, device.Reader());
  EXPECT_NE(message.find("slot 0=1"), std::string::npos) << message;
  EXPECT_NE(message.find("slot 3=6"), std::string::npos) << message;
  EXPECT_EQ(message.find("slot 1"), std::string::npos) << message;
  EXPECT_EQ(device.read, (std::vector<size_t>{0, 1, 3}));
}

TEST(Qwen4DecodeStatusTest, ADeviceWithASingleSlotKeepsItsMessage) {
  ScriptedStatusBits device;
  device.bits[0] = 2;
  const std::array<bool, 1> started{true};
  EXPECT_EQ(StatusMessage(started, device.Reader()), "qwen4_graph: device error bits 2 after decode");

  const std::array<bool, 1> not_started{false};
  device.read.clear();
  EXPECT_EQ(StatusMessage(not_started, device.Reader()), "");  // nothing to check before the decode started
  EXPECT_TRUE(device.read.empty());
}

TEST(Qwen4GraphConfigTest, DflashWarmupAtModelCreationHonorsTheWarmupSetting) {
  // warmup=false: the engine runs no forward while the model is created, neither the drafter's nor the target's.
  Config off;
  OverlayConfig(off, R"({"model":{"type":"qwen4_graph","qwen4_graph":{"warmup":false}}})");
  ASSERT_FALSE(off.model.qwen4_graph.warmup);
  const Qwen4DflashWarmupPlan skipped = PlanQwen4DflashWarmup(off.model.qwen4_graph.warmup, 8, 2);
  EXPECT_FALSE(skipped.drafter);
  EXPECT_EQ(skipped.target_tokens, 0u);

  // The default warms up: twelve S=8 target forwards (every ring bank of the compact replay, enough runs to capture each).
  Config on;
  ASSERT_TRUE(on.model.qwen4_graph.warmup);
  const Qwen4DflashWarmupPlan s8 = PlanQwen4DflashWarmup(on.model.qwen4_graph.warmup, 8, 2);
  EXPECT_TRUE(s8.drafter);
  EXPECT_EQ(s8.target_tokens, 8u * 2u * static_cast<size_t>(kQwen4WarmupRunsPerGraph));
  EXPECT_EQ(s8.target_tokens / 8, 12u);

  const Qwen4DflashWarmupPlan s4 = PlanQwen4DflashWarmup(true, 4, 5);
  EXPECT_TRUE(s4.drafter);
  EXPECT_EQ(s4.target_tokens, 4u * 5u * static_cast<size_t>(kQwen4WarmupRunsPerGraph));

  // A pipeline without verify rows or ring banks has nothing to warm up.
  EXPECT_FALSE(PlanQwen4DflashWarmup(true, 0, 2).drafter);
  EXPECT_EQ(PlanQwen4DflashWarmup(true, 8, 0).target_tokens, 0u);
}

TEST(Qwen4ReplayCoverageTest, RequiresEveryBankedStateToHaveAStateUpdateOutput) {
  const std::vector<std::string> bank_names = {
      "past_key_values.0.conv_state",
      "past_key_values.0.recurrent_state",
      "past_key_values.1.ple_conv_state",
      "past_key_values.1.ple_context",
      "past_key_values.3.index_buffer",
      "past_key_values.3.index_lengths",
  };
  const std::vector<std::string> complete_updates = {
      "state_update.0.conv_value",
      "state_update.0.recurrent_capsule",
      "state_update.1.ple_conv_value",
      "state_update.3.indexer_value",
  };
  // ple_context is exempt in folded SpeculativePrefixCommit targets because the plane prepares PLE rows from
  // fold.ctx_commit / fold.ctx_a and SpeculativePrefixCommit commits the accepted n-gram context to fold.ctx_commit_out.
  EXPECT_NO_THROW(RequireQwen4ReplayCoverage(bank_names, complete_updates));
  EXPECT_NO_THROW(RequireQwen4ReplayCoverage({"past_key_values.1.ple_context"}, {}));

  // Missing recurrent_capsule, conv_value, ple_conv_value, or indexer_value must still be rejected naming both tensors.
  try {
    RequireQwen4ReplayCoverage(
        bank_names, {"state_update.0.conv_value", "state_update.1.ple_conv_value", "state_update.3.indexer_value"});
    ADD_FAILURE() << "expected missing state_update.0.recurrent_capsule to be rejected";
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    EXPECT_NE(msg.find("state_update.0.recurrent_capsule"), std::string::npos) << msg;
    EXPECT_NE(msg.find("past_key_values.0.recurrent_state"), std::string::npos) << msg;
  }
  EXPECT_THROW(RequireQwen4ReplayCoverage(
                   bank_names, {"state_update.0.recurrent_capsule", "state_update.1.ple_conv_value", "state_update.3.indexer_value"}),
               std::runtime_error);
  EXPECT_THROW(RequireQwen4ReplayCoverage(
                   bank_names, {"state_update.0.conv_value", "state_update.0.recurrent_capsule", "state_update.3.indexer_value"}),
               std::runtime_error);
  EXPECT_THROW(RequireQwen4ReplayCoverage(
                   bank_names, {"state_update.0.conv_value", "state_update.0.recurrent_capsule", "state_update.1.ple_conv_value"}),
               std::runtime_error);
  EXPECT_THROW(RequireQwen4ReplayCoverage({"past_key_values.1.unknown_state"}, complete_updates), std::runtime_error);
}

// The plane replays no recurrent state for a target that applies the pending updates itself, so a layer without the pending
// input would keep a stale state after a partial acceptance.
TEST(Qwen4GraphConfigTest, DeferredStateUpdatesNeedAnInputForEveryRecurrentState) {
  const std::vector<std::string> updates = {"state_update.0.conv_value", "state_update.0.recurrent_capsule",
                                            "state_update.1.conv_value", "state_update.1.recurrent_capsule",
                                            "state_update.3.indexer_value"};
  EXPECT_NO_THROW(RequireQwen4DeferredRecurrentStates(
      updates, {"state_update.0.recurrent_capsule", "state_update.1.recurrent_capsule"}));
  try {
    RequireQwen4DeferredRecurrentStates(updates, {"state_update.0.recurrent_capsule", "state_update.1.conv_value"});
    ADD_FAILURE() << "expected the target without pending_state_update.1.recurrent_capsule to be rejected";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("pending_state_update.1.recurrent_capsule"), std::string::npos) << e.what();
  }
}

// Every graph the engine warms up (the single-slot target and head graphs and each batched target graph, one per batch size and
// bank) gets one run when its session does not capture CUDA graphs, and enough runs to be captured and replayed when it does:
// ORT captures a graph on its third run by default, so a single run would leave the capture to a live request.
TEST(Qwen4GraphConfigTest, AGraphIsRunEnoughTimesToBeCapturedOnlyWhenItsSessionCaptures) {
  EXPECT_EQ(Qwen4WarmupRuns(false), 1);
  EXPECT_EQ(Qwen4WarmupRuns(true), kQwen4WarmupRunsPerGraph);
  EXPECT_GE(Qwen4WarmupRuns(true), 3 + 1);  // the capture run (the third) and one replay
}

namespace {

using DflashChunk = Qwen4DflashPromptFeatures::Chunk;

struct DflashPromptRun {
  std::vector<DflashChunk> ingested;  // what the drafter is given while the prompt is prefilled, in order
  std::optional<DflashChunk> last;    // what decoding takes when it begins
};

// What Qwen4GraphEngine::FastAppend does with the features of a prompt that arrives in calls of `call_rows` tokens, each
// run as forwards of at most `forward_rows`. `announced` is the prompt length the executor announces up front, 0 when it is
// not: a call then knows only the end of its own tokens.
DflashPromptRun RunDflashPrompt(Qwen4DflashPromptFeatures& features, size_t prompt, size_t call_rows, size_t forward_rows,
                                size_t announced) {
  DflashPromptRun run;
  for (size_t base = 0; base < prompt; base += call_rows) {
    const size_t n = prompt - base < call_rows ? prompt - base : call_rows;
    const size_t total_expected = base + n > announced ? base + n : announced;
    if (const auto saved = features.BeginCall(total_expected)) run.ingested.push_back(*saved);
    for (size_t lo = 0; lo < n;) {
      const size_t m = n - lo < forward_rows ? n - lo : forward_rows;
      if (const auto ingest = features.ChunkDone({base + lo, m}, lo + m == n, total_expected)) run.ingested.push_back(*ingest);
      lo += m;
    }
  }
  run.last = features.TakeSavedChunk();
  return run;
}

// The drafter has the last `window` positions of the prompt without a gap: what it ingested and the chunk decoding takes
// follow one another and end at the end of the prompt, and the first of them starts no later than the window does.
void ExpectDrafterHasTheWindow(const DflashPromptRun& run, size_t prompt, size_t window) {
  ASSERT_TRUE(run.last.has_value());
  EXPECT_EQ(run.last->position + run.last->rows, prompt);
  const size_t first = run.ingested.empty() ? run.last->position : run.ingested.front().position;
  size_t next = first;
  for (const DflashChunk& chunk : run.ingested) {
    EXPECT_EQ(chunk.position, next);
    next = chunk.position + chunk.rows;
  }
  EXPECT_EQ(run.last->position, next);
  EXPECT_LE(first, prompt > window ? prompt - window : size_t{0});
}

}  // namespace

TEST(Qwen4DflashPromptFeaturesTest, WithoutAWindowEveryChunkButTheLastIsIngestedInOrder) {
  Qwen4DflashPromptFeatures features;  // the drafter attends to the whole prompt
  const DflashPromptRun run = RunDflashPrompt(features, 1000, 256, 128, 0);
  EXPECT_EQ(run.ingested.size(), 7u);
  ExpectDrafterHasTheWindow(run, 1000, 1000);
  ASSERT_TRUE(run.last.has_value());
  EXPECT_EQ(run.last->position, 896u);
  EXPECT_EQ(run.last->rows, 104u);

  // A window larger than the prompt is the same.
  Qwen4DflashPromptFeatures wide(5000);
  EXPECT_EQ(RunDflashPrompt(wide, 1000, 256, 128, 1000).ingested.size(), 7u);
}

TEST(Qwen4DflashPromptFeaturesTest, ChunksBeforeTheWindowAreSkippedByAbsolutePosition) {
  // The window of 100 positions at the end of a 1000-token prompt is [900, 1000).
  Qwen4DflashPromptFeatures features(100);
  EXPECT_FALSE(features.ChunkDone({700, 100}, false, 1000).has_value());
  EXPECT_FALSE(features.ChunkDone({800, 100}, false, 1000).has_value());  // [800, 900) ends where the window begins
  const auto reaching = features.ChunkDone({801, 100}, false, 1000);      // [801, 901) holds position 900
  ASSERT_TRUE(reaching.has_value());
  EXPECT_EQ(reaching->position, 801u);
  EXPECT_EQ(reaching->rows, 100u);

  // A prompt length below the end of a chunk (it is never announced so) is not an unsigned wrap to "far before the window".
  Qwen4DflashPromptFeatures unsure(50);
  EXPECT_TRUE(unsure.ChunkDone({0, 500}, false, 100).has_value());
}

TEST(Qwen4DflashPromptFeaturesTest, IngestionStaysContiguousOnceItHasBegun) {
  Qwen4DflashPromptFeatures features(100);
  ASSERT_TRUE(features.ChunkDone({900, 50}, false, 1000).has_value());
  // The prompt turns out longer than it was known to be. Chunks that now fall before the window are still ingested, as the
  // context of the drafter would otherwise have a gap.
  EXPECT_TRUE(features.ChunkDone({950, 50}, false, 1200).has_value());
  EXPECT_TRUE(features.ChunkDone({1000, 50}, false, 1200).has_value());
}

TEST(Qwen4DflashPromptFeaturesTest, ALongPromptIngestsOnlyItsWindowHoweverTheExecutorSplitsIt) {
  // The window is sliding_window 512 plus block 16. The executor calls with prefill chunks (256 tokens here, one forward
  // per call), and every call ends with a chunk saved for the next one: ingesting that unconditionally began the ingestion
  // of the whole history.
  constexpr size_t kPrompt = 4096;
  constexpr size_t kWindow = 528;
  constexpr size_t kForward = 256;
  for (const size_t call_rows : {size_t{256}, size_t{512}, size_t{1024}, size_t{4096}}) {
    SCOPED_TRACE("call_rows=" + std::to_string(call_rows));
    Qwen4DflashPromptFeatures features(kWindow);
    const DflashPromptRun run = RunDflashPrompt(features, kPrompt, call_rows, kForward, kPrompt);
    // [3328, 3584) and [3584, 3840) reach into the window [3568, 4096); the chunk before them ends at 3328, outside it.
    ASSERT_EQ(run.ingested.size(), 2u);
    EXPECT_EQ(run.ingested[0].position, 3328u);
    EXPECT_EQ(run.ingested[1].position, 3584u);
    ASSERT_TRUE(run.last.has_value());
    EXPECT_EQ(run.last->position, 3840u);
    EXPECT_EQ(run.last->rows, 256u);
    ExpectDrafterHasTheWindow(run, kPrompt, kWindow);
  }
}

TEST(Qwen4DflashPromptFeaturesTest, APromptLengthThatIsNotAnnouncedNeverDropsWhatTheWindowNeeds) {
  // Without ExpectPrefillTokens a call knows the end of its own tokens, a lower bound of the prompt length: a chunk it
  // drops is before the window for sure, one it keeps may reach back further than needed.
  constexpr size_t kWindow = 528;
  for (const size_t prompt : {size_t{300}, size_t{1000}, size_t{3000}, size_t{4097}}) {
    for (const size_t call_rows : {size_t{100}, size_t{256}, size_t{700}, size_t{1024}}) {
      for (const size_t forward_rows : {size_t{64}, size_t{256}, size_t{1024}}) {
        SCOPED_TRACE("prompt=" + std::to_string(prompt) + " call_rows=" + std::to_string(call_rows) +
                     " forward_rows=" + std::to_string(forward_rows));
        Qwen4DflashPromptFeatures features(kWindow);
        ExpectDrafterHasTheWindow(RunDflashPrompt(features, prompt, call_rows, forward_rows, 0), prompt, kWindow);
      }
    }
  }

  // Calls at least as large as the window prove with their own length that the earlier chunks are outside it, so only the
  // chunk next to the last one is ingested here.
  Qwen4DflashPromptFeatures features(kWindow);
  const DflashPromptRun run = RunDflashPrompt(features, 3000, 700, 700, 0);
  ASSERT_EQ(run.ingested.size(), 1u);
  EXPECT_EQ(run.ingested[0].position, 2100u);
}

TEST(Qwen4DflashPromptFeaturesTest, TheLastChunkOfACallIsSavedForTheNextCallOrForDecoding) {
  Qwen4DflashPromptFeatures features(100);
  // Decoding takes the last chunk of the prompt whatever the window says, far before it here.
  EXPECT_FALSE(features.ChunkDone({0, 10}, true, 10000).has_value());
  const auto saved = features.TakeSavedChunk();
  ASSERT_TRUE(saved.has_value());
  EXPECT_EQ(saved->position, 0u);
  EXPECT_EQ(saved->rows, 10u);
  EXPECT_FALSE(features.TakeSavedChunk().has_value());
}

TEST(Qwen4DflashPromptFeaturesTest, ASavedChunkIsIngestedOnceByTheNextCallAndDroppedBeforeTheWindow) {
  Qwen4DflashPromptFeatures features(100);
  EXPECT_FALSE(features.ChunkDone({0, 100}, true, 100).has_value());
  EXPECT_FALSE(features.BeginCall(1000).has_value());   // [0, 100) is 900 positions short of the end
  EXPECT_FALSE(features.TakeSavedChunk().has_value());  // and nothing stale is left behind

  EXPECT_FALSE(features.ChunkDone({850, 100}, true, 1000).has_value());
  const auto reaching = features.BeginCall(1000);  // [850, 950) is within the window [900, 1000)
  ASSERT_TRUE(reaching.has_value());
  EXPECT_EQ(reaching->position, 850u);
  EXPECT_EQ(reaching->rows, 100u);
  EXPECT_FALSE(features.TakeSavedChunk().has_value());  // the next call ingests a chunk once
}

TEST(Qwen4DflashPromptFeaturesTest, ResetStartsTheNextTurnFromScratch) {
  Qwen4DflashPromptFeatures features(528);
  const DflashPromptRun first = RunDflashPrompt(features, 4096, 256, 256, 4096);
  ASSERT_EQ(first.ingested.size(), 2u);

  // A turn that ends with a chunk saved and ingestion under way leaves neither behind.
  features.ChunkDone({3840, 256}, true, 4096);
  features.Reset();
  EXPECT_FALSE(features.TakeSavedChunk().has_value());
  const DflashPromptRun second = RunDflashPrompt(features, 4096, 256, 256, 4096);
  ASSERT_EQ(second.ingested.size(), first.ingested.size());
  EXPECT_EQ(second.ingested.front().position, first.ingested.front().position);
}

namespace {

// One slot of a multi-slot engine while its prompt is prefilled, driven as Qwen4GraphExecutor and FastAppendSlot do: the
// first call of the slot announces the prompt length, every call prefills a chunk of at most `call_rows` tokens as forwards
// of at most `forward_rows`, and the last chunk of the prompt goes to decoding with the slot's hand-off.
struct DflashSlotPrompt {
  DflashSlotPrompt(size_t prompt_tokens, size_t window) : prompt{prompt_tokens}, features{window} {}

  size_t prompt;
  Qwen4DflashPromptFeatures features;
  size_t prefilled{0};
  DflashPromptRun run;
};

// `hint_slot` is the slot of `hints` that holds the prompt length of the slot: its own, unless a test shares one.
void PrefillDflashSlotCall(Qwen4OrtRunHints& hints, size_t hint_slot, DflashSlotPrompt& slot, size_t call_rows,
                           size_t forward_rows) {
  const size_t base = slot.prefilled;
  const size_t n = std::min(call_rows, slot.prompt - base);
  if (base == 0) hints.ExpectPrefillTokens(hint_slot, slot.prompt);
  const size_t total_expected = hints.BeginPromptChunk(hint_slot, base, n);
  if (const auto saved = slot.features.BeginCall(total_expected)) slot.run.ingested.push_back(*saved);
  for (size_t lo = 0; lo < n;) {
    const size_t m = std::min(forward_rows, n - lo);
    if (const auto ingest = slot.features.ChunkDone({base + lo, m}, lo + m == n, total_expected)) {
      slot.run.ingested.push_back(*ingest);
    }
    lo += m;
  }
  slot.prefilled += n;
  if (slot.prefilled == slot.prompt) {
    slot.run.last = slot.features.TakeSavedChunk();
    hints.ExpectPrefillTokens(hint_slot, 0);
  }
}

struct DflashPromptMix {
  size_t short_prompt;  // slot 0
  size_t long_prompt;   // slot 1
  size_t window;
  size_t call_rows;
  size_t forward_rows;

  size_t Calls(size_t prompt) const { return (prompt + call_rows - 1) / call_rows; }
  size_t ShortCalls() const { return Calls(short_prompt); }
  size_t LongCalls() const { return Calls(long_prompt); }
};

// The prompts of both slots when the executor hands the slots their calls in `order` (the slot each next call is for).
// `shared_length` has the slots read one prompt length, as the process-wide variable they used to did.
std::array<DflashPromptRun, 2> RunInterleavedDflashPrompts(const std::vector<size_t>& order, const DflashPromptMix& mix,
                                                           bool shared_length) {
  Qwen4OrtRunHints hints(2);
  std::array<DflashSlotPrompt, 2> slots = {DflashSlotPrompt{mix.short_prompt, mix.window},
                                           DflashSlotPrompt{mix.long_prompt, mix.window}};
  for (const size_t s : order) {
    PrefillDflashSlotCall(hints, shared_length ? 0 : s, slots[s], mix.call_rows, mix.forward_rows);
  }
  return {slots[0].run, slots[1].run};
}

// Every order of the calls of the two slots, each slot's own calls staying in sequence.
std::vector<std::vector<size_t>> EveryInterleaving(const DflashPromptMix& mix) {
  std::vector<size_t> order(mix.ShortCalls(), 0);
  order.insert(order.end(), mix.LongCalls(), 1);  // sorted, so next_permutation visits each distinct order once
  std::vector<std::vector<size_t>> orders;
  do {
    orders.push_back(order);
  } while (std::next_permutation(order.begin(), order.end()));
  return orders;
}

void ExpectSameDflashRun(const DflashPromptRun& actual, const DflashPromptRun& expected) {
  ASSERT_EQ(actual.ingested.size(), expected.ingested.size());
  for (size_t i = 0; i < expected.ingested.size(); ++i) {
    EXPECT_EQ(actual.ingested[i].position, expected.ingested[i].position) << "ingested chunk " << i;
    EXPECT_EQ(actual.ingested[i].rows, expected.ingested[i].rows) << "ingested chunk " << i;
  }
  ASSERT_EQ(actual.last.has_value(), expected.last.has_value());
  if (expected.last) {
    EXPECT_EQ(actual.last->position, expected.last->position);
    EXPECT_EQ(actual.last->rows, expected.last->rows);
  }
}

size_t RowsOfDflashRun(const DflashPromptRun& run) {
  size_t rows = run.last ? run.last->rows : 0;
  for (const DflashChunk& chunk : run.ingested) rows += chunk.rows;
  return rows;
}

// 9000- and 32768-token prompts, the drafter window of 2056 positions (sliding window 2048 plus a block of 8).
constexpr DflashPromptMix kTwoPrompts8192{9000, 32768, 2056, 8192, 8192};

}  // namespace

TEST(Qwen4DflashPromptFeaturesTest, TwoSlotsThatInterleaveTheirChunksEachKeepTheirOwnPromptLength) {
  const DflashPromptMix mix = kTwoPrompts8192;
  // Slot 0 holds back its first 8192 rows until its second chunk, and reaches decoding with the 808 rows of its tail: that
  // is short of the window, so the held-back rows are needed and ingested, whatever the other slot announced meanwhile.
  const std::vector<std::vector<size_t>> orders = {{0, 1, 0, 1, 1, 1}, {1, 0, 1, 0, 1, 1}};
  for (const std::vector<size_t>& order : orders) {
    SCOPED_TRACE("first call for slot " + std::to_string(order.front()));
    const auto runs = RunInterleavedDflashPrompts(order, mix, false);

    ASSERT_EQ(runs[0].ingested.size(), 1u);
    EXPECT_EQ(runs[0].ingested[0].position, 0u);
    EXPECT_EQ(runs[0].ingested[0].rows, 8192u);
    ASSERT_TRUE(runs[0].last.has_value());
    EXPECT_EQ(runs[0].last->position, 8192u);
    EXPECT_EQ(runs[0].last->rows, 808u);
    EXPECT_EQ(RowsOfDflashRun(runs[0]), 8192u + 808u);
    ExpectDrafterHasTheWindow(runs[0], mix.short_prompt, mix.window);

    // The 32768-token prompt is past its window until its last chunk, which alone holds more than the window.
    EXPECT_TRUE(runs[1].ingested.empty());
    ASSERT_TRUE(runs[1].last.has_value());
    EXPECT_EQ(runs[1].last->position, 24576u);
    EXPECT_EQ(runs[1].last->rows, 8192u);
    ExpectDrafterHasTheWindow(runs[1], mix.long_prompt, mix.window);
  }
}

TEST(Qwen4DflashPromptFeaturesTest, EveryInterleavingOfTwoSlotsGivesEachPromptItsOwnOutcome) {
  // Whole 8192-token calls decide the held-back chunk of a slot when its next call begins; the small forwards of the other
  // chunkings make the calls decide chunks while they run, so both predicates meet every order of the calls of the slots.
  const DflashPromptMix mixes[] = {kTwoPrompts8192,
                                   {9000, 32768, 2056, 8192, 2048},
                                   {9000, 32768, 2056, 4096, 1024},
                                   {9000, 32768, 2056, 3000, 3000},
                                   {2057, 9000, 2056, 1024, 512}};
  for (const DflashPromptMix& mix : mixes) {
    SCOPED_TRACE("call_rows=" + std::to_string(mix.call_rows) + " forward_rows=" + std::to_string(mix.forward_rows) +
                 " prompts=" + std::to_string(mix.short_prompt) + "/" + std::to_string(mix.long_prompt));
    Qwen4DflashPromptFeatures alone_short(mix.window), alone_long(mix.window);
    const DflashPromptRun short_alone =
        RunDflashPrompt(alone_short, mix.short_prompt, mix.call_rows, mix.forward_rows, mix.short_prompt);
    const DflashPromptRun long_alone =
        RunDflashPrompt(alone_long, mix.long_prompt, mix.call_rows, mix.forward_rows, mix.long_prompt);
    ExpectDrafterHasTheWindow(short_alone, mix.short_prompt, mix.window);
    ExpectDrafterHasTheWindow(long_alone, mix.long_prompt, mix.window);

    const auto orders = EveryInterleaving(mix);
    ASSERT_GE(orders.size(), 2u);
    for (const std::vector<size_t>& order : orders) {
      std::string trace;
      for (const size_t s : order) trace += static_cast<char>('0' + s);
      SCOPED_TRACE("order " + trace);
      const auto runs = RunInterleavedDflashPrompts(order, mix, false);
      ExpectSameDflashRun(runs[0], short_alone);
      ExpectSameDflashRun(runs[1], long_alone);
    }
  }

  // A 4096-token call is run as forwards of 1024: the forward [6144, 7168) of the second call of the 9000-token prompt
  // reaches into its window [6944, 9000), is ingested while the call runs, and starts the contiguous ingestion.
  const DflashPromptMix inner = {9000, 32768, 2056, 4096, 1024};
  const auto runs = RunInterleavedDflashPrompts({0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1}, inner, false);
  ASSERT_EQ(runs[0].ingested.size(), 2u);
  EXPECT_EQ(runs[0].ingested[0].position, 6144u);
  EXPECT_EQ(runs[0].ingested[1].position, 7168u);
  ASSERT_TRUE(runs[0].last.has_value());
  EXPECT_EQ(runs[0].last->position, 8192u);
  EXPECT_EQ(runs[0].last->rows, 808u);
}

TEST(Qwen4DflashPromptFeaturesTest, APromptLengthSharedBetweenSlotsLetsTheLongerPromptDropRowsOfTheShorterOne) {
  // What the process-wide prompt length did: the 32768 announced by the longer prompt after the first chunk of the 9000-token
  // one is what its second chunk then sees, so its held-back 8192 rows look 24576 positions short of the end and are
  // dropped, leaving the 808 rows of its tail for a window of 2056.
  const auto whole = RunInterleavedDflashPrompts({0, 1, 0, 1, 1, 1}, kTwoPrompts8192, true);
  EXPECT_TRUE(whole[0].ingested.empty());
  EXPECT_EQ(RowsOfDflashRun(whole[0]), 808u);
  EXPECT_LT(RowsOfDflashRun(whole[0]), kTwoPrompts8192.window);

  // The forwards of a call decide the same way: the forward the second call ingested, and the chunk held back for the third,
  // are both dropped.
  const DflashPromptMix inner = {9000, 32768, 2056, 4096, 1024};
  const auto forwards = RunInterleavedDflashPrompts({0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1}, inner, true);
  EXPECT_TRUE(forwards[0].ingested.empty());
  EXPECT_EQ(RowsOfDflashRun(forwards[0]), 808u);

  // With a length of their own the same order loses nothing.
  const auto own = RunInterleavedDflashPrompts({0, 1, 0, 1, 1, 1}, kTwoPrompts8192, false);
  EXPECT_EQ(RowsOfDflashRun(own[0]), 8192u + 808u);
}

TEST(Qwen4GraphIdTest, IdsAreDerivedFromTheRunAndAreDistinct) {
  std::set<int> seen;
  const Qwen4GraphRun runs[] = {Qwen4GraphRun::kTarget, Qwen4GraphRun::kHead, Qwen4GraphRun::kHeadR2};
  ASSERT_EQ(std::size(runs), static_cast<size_t>(kQwen4GraphRunCount));
  for (const Qwen4GraphRun run : runs) {
    for (int rows = 1; rows <= kQwen4GraphIdMaxRows; ++rows) {
      for (int phase = 0; phase < kQwen4GraphIdMaxPhases; ++phase) {
        const int id = Qwen4GraphAnnotationId(run, rows, phase);
        EXPECT_GT(id, 0);                                         // 0 is ORT's default annotation, -1 disables capture
        EXPECT_EQ(id, Qwen4GraphAnnotationId(run, rows, phase));  // a pure function of its arguments
        EXPECT_TRUE(seen.insert(id).second) << "duplicate id " << id;
      }
    }
  }
  EXPECT_EQ(seen.size(), static_cast<size_t>(kQwen4GraphRunCount) * kQwen4GraphIdMaxRows * kQwen4GraphIdMaxPhases);
}

TEST(Qwen4GraphIdTest, EveryVerifyWidthUpToSevenDraftsHasAnIdPerRingPhase) {
  // S=8 verification (seven drafts) runs the target with 8 rows; the S=1 .. S=7 widths stay available too.
  EXPECT_GE(kQwen4GraphIdMaxRows, 8);
  std::set<int> target_ids;
  for (int rows = 1; rows <= 8; ++rows) {
    for (int phase = 0; phase < 5; ++phase) {  // the non-compact fold rings up to five banks, the compact one two
      EXPECT_TRUE(target_ids.insert(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, phase)).second);
    }
  }
  // Rows or phases of one run never alias another run's ids.
  EXPECT_NE(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, kQwen4GraphIdMaxPhases - 1),
            Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, 0));
  EXPECT_LT(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, kQwen4GraphIdMaxPhases - 1),
            Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, 0));
}

TEST(Qwen4GraphIdTest, RejectsRunsRowsAndPhasesBeyondTheLimits) {
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 0, 0), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, kQwen4GraphIdMaxRows + 1, 0), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 9, 0), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 1, kQwen4GraphIdMaxPhases), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, -1), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHeadR2, 2, kQwen4GraphIdMaxPhases), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(static_cast<Qwen4GraphRun>(kQwen4GraphRunCount), 1, 0), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(static_cast<Qwen4GraphRun>(-1), 1, 0), std::out_of_range);
}

// The batched runs of the fold target (B = 2 .. 8 request slots) have ids of their own: none is shared with a single-slot run
// or with a run of another width, and the ids of a single slot do not depend on the batch dimension.
TEST(Qwen4GraphIdTest, BatchedTargetRunsHaveTheirOwnIds) {
  std::set<int> seen;
  for (const Qwen4GraphRun run : {Qwen4GraphRun::kTarget, Qwen4GraphRun::kHead, Qwen4GraphRun::kHeadR2}) {
    for (int rows = 1; rows <= kQwen4GraphIdMaxRows; ++rows) {
      for (int phase = 0; phase < kQwen4GraphIdMaxPhases; ++phase) {
        const int single = Qwen4GraphAnnotationId(run, rows, phase);
        EXPECT_EQ(single, Qwen4GraphAnnotationId(run, rows, phase, 1));
        EXPECT_TRUE(seen.insert(single).second);
      }
    }
  }
  const size_t single_slot_ids = seen.size();
  for (int batch = 2; batch <= kQwen4GraphIdMaxBatch; ++batch) {
    for (int rows = 1; rows <= kQwen4GraphIdMaxRows; ++rows) {
      for (int phase = 0; phase < kQwen4GraphIdMaxPhases; ++phase) {
        const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, phase, batch);
        EXPECT_GT(id, 0);
        EXPECT_EQ(id, Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, phase, batch));
        EXPECT_TRUE(seen.insert(id).second) << "duplicate id " << id << " for batch " << batch;
      }
    }
  }
  EXPECT_EQ(seen.size() - single_slot_ids,
            static_cast<size_t>(kQwen4GraphIdMaxBatch - 1) * kQwen4GraphIdMaxRows * kQwen4GraphIdMaxPhases);
}

TEST(Qwen4GraphIdTest, OnlyTheTargetRunsBatchedAndTheBatchStaysWithinTheLimits) {
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 2, 0, 0), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 2, 0, kQwen4GraphIdMaxBatch + 1), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 2, 0, -1), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, 0, 2), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHeadR2, 2, 0, 2), std::out_of_range);
  EXPECT_NO_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, 0, 1));
}

TEST(Qwen4GraphIdTest, OffsetSlotIntervalsHaveDistinctGraphIds) {
  std::set<int> ids;
  for (const Qwen4GraphRun run : {Qwen4GraphRun::kTarget, Qwen4GraphRun::kHead, Qwen4GraphRun::kHeadR2}) {
    for (int rows = 1; rows <= kQwen4GraphIdMaxRows; ++rows) {
      for (int phase = 0; phase < kQwen4GraphIdMaxPhases; ++phase) {
        EXPECT_TRUE(ids.insert(Qwen4GraphAnnotationId(run, rows, phase)).second);
      }
    }
  }
  for (int first = 0; first < kQwen4GraphIdMaxBatch; ++first) {
    for (int batch = 1; first + batch <= kQwen4GraphIdMaxBatch; ++batch) {
      if (first == 0 && batch == 1) continue;
      for (int rows = 1; rows <= kQwen4GraphIdMaxRows; ++rows) {
        for (int phase = 0; phase < kQwen4GraphIdMaxPhases; ++phase) {
          EXPECT_TRUE(ids.insert(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, phase, batch, first)).second);
        }
      }
    }
  }
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, 0, 1, -1), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, 0, 2, 7), std::out_of_range);
  EXPECT_THROW(Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, 1, 0, 1, 1), std::out_of_range);
}

TEST(Qwen4GraphConfigTest, NonInheritedPrefillSessionOptionsRetainCudaProviderWithoutGraphCapture) {
  Config config;
  OverlayConfig(config, R"({"model":{"decoder":{"session_options":{
    "custom_ops_libraries":["libs/a.so"],
    "provider_options":[{"cuda":{"device_id":"1","enable_cuda_graph":"1"}}]
  }}}})");
  config.model.decoder.session_options.providers = {"cuda"};

  // Omitted prefill.head_kv.session_options (inherit=false): retains CUDA + device_id, drops enable_cuda_graph and custom_ops_libraries.
  const auto resolved_omitted =
      ResolveQwen4AuxiliarySessionOptions(config.model.decoder.session_options, std::nullopt, /*inherit=*/false);
  EXPECT_EQ(resolved_omitted.providers, (std::vector<std::string>{"cuda"}));
  EXPECT_TRUE(resolved_omitted.custom_ops_libraries.empty());
  ASSERT_EQ(resolved_omitted.provider_options.size(), 1u);
  EXPECT_EQ(resolved_omitted.provider_options[0].name, "cuda");
  EXPECT_FALSE(IsGraphCaptureEnabled(resolved_omitted));
  bool found_device_id = false;
  for (const auto& [k, v] : resolved_omitted.provider_options[0].options) {
    if (k == "device_id" && v == "1") found_device_id = true;
    EXPECT_NE(k, "enable_cuda_graph");
  }
  EXPECT_TRUE(found_device_id);

  // Inherited head session (inherit=true): keeps custom_ops_libraries and enable_cuda_graph.
  const auto resolved_inherited =
      ResolveQwen4AuxiliarySessionOptions(config.model.decoder.session_options, std::nullopt, /*inherit=*/true);
  EXPECT_EQ(resolved_inherited.custom_ops_libraries, (std::vector<std::string>{"libs/a.so"}));
  EXPECT_TRUE(IsGraphCaptureEnabled(resolved_inherited));
}

// Warmup() runs the standalone R=2 head the number of times a captured graph needs; the answer has to come from the
// options the head session is created with (the decoder's merged into the configured ones), not from the configured ones
// alone, or a graph is captured inside a live request.
TEST(Qwen4GraphConfigTest, HeadR2CapturesGraphsWhenItsMergedSessionOptionsDo) {
  const auto decoder_options = [](const char* cuda_options) {
    Config config;
    OverlayConfig(config, std::string(R"({"model":{"decoder":{"session_options":{"provider_options":[{"cuda":)") +
                              cuda_options + "}]}}}}");
    config.model.decoder.session_options.providers = {"cuda"};
    return config.model.decoder.session_options;
  };
  // The head_r2 options as the configuration loader leaves them: `providers` names the provider_options sections.
  const auto head_r2_options = [](const char* session_options) {
    Config config;
    OverlayConfig(config, std::string(R"({"model":{"qwen4_graph":{"fold":{"head_r2":{"session_options":)") +
                              session_options + "}}}}}");
    auto options = config.model.qwen4_graph.fold.head_r2.session_options;
    for (const auto& provider : options->provider_options) options->providers.push_back(provider.name);
    return options;
  };

  const auto capturing = decoder_options(R"({"device_id":"0","enable_cuda_graph":"1"})");
  ASSERT_TRUE(IsGraphCaptureEnabled(capturing));
  EXPECT_TRUE(Qwen4HeadR2CapturesGraph(capturing, std::nullopt));

  // Options that name unrelated settings only: the head session still inherits the decoder's CUDA provider and with it
  // the graph capture, although the configured options alone enable none.
  const auto unrelated = head_r2_options(R"({"intra_op_num_threads":2})");
  EXPECT_FALSE(IsGraphCaptureEnabled(*unrelated));
  EXPECT_TRUE(Qwen4HeadR2CapturesGraph(capturing, unrelated));

  // A provider section that does not mention graph capture inherits it from the decoder's section of the same provider.
  const auto device_only = head_r2_options(R"({"provider_options":[{"cuda":{"device_id":"1"}}]})");
  EXPECT_FALSE(IsGraphCaptureEnabled(*device_only));
  EXPECT_TRUE(Qwen4HeadR2CapturesGraph(capturing, device_only));

  // An explicit opt-out of the head session wins over the decoder's setting.
  const auto opted_out = head_r2_options(R"({"provider_options":[{"cuda":{"enable_cuda_graph":"0"}}]})");
  EXPECT_FALSE(Qwen4HeadR2CapturesGraph(capturing, opted_out));

  // A decoder that does not capture does not make its head capture.
  const auto eager = decoder_options(R"({"device_id":"0"})");
  EXPECT_FALSE(Qwen4HeadR2CapturesGraph(eager, std::nullopt));
  EXPECT_FALSE(Qwen4HeadR2CapturesGraph(eager, unrelated));
  EXPECT_FALSE(Qwen4HeadR2CapturesGraph(eager, device_only));
}

TEST(Qwen4GraphConfigTest, AdjustMoeOffloadForVmmKvReservesAlignmentAtAndBelowInitialWindow) {
  constexpr uint64_t kAlignBytes = 256ULL << 20;
  Qwen4MoeOffloadSettings base{};
  base.enabled = true;
  base.has_device_expert_bytes = true;
  base.device_expert_bytes = 10039486054ULL;
  base.reserve_device_bytes = 2576980378ULL;

  // 8K explicit context (budget_kv_capacity == vmm_initial_kv_tokens == 8456): VMM KV is still active and
  // Qwen4MoeOffloadSessionEntries credits +384 MiB from 32K->8K KV reduction, so the 256 MiB alignment reserve
  // must still be applied to prevent CUDA graph capture OOM on 16 GiB GPUs.
  int admission_8k = 0;
  const auto adj_8k = AdjustQwen4MoeOffloadForVmmKv(base, /*budget_kv_capacity=*/8456, /*vmm_initial_kv_tokens=*/8456,
                                                    /*elastic_offload_coord=*/true, &admission_8k);
  EXPECT_EQ(admission_8k, 8456);
  EXPECT_EQ(adj_8k.device_expert_bytes, base.device_expert_bytes - kAlignBytes);
  EXPECT_EQ(adj_8k.reserve_device_bytes, base.reserve_device_bytes + kAlignBytes);

  // Sub-8K explicit context (e.g. 2K -> 2312 < 8456): admission KV capacity clamps down to budget_kv_capacity (2312)
  // rather than inflating to 8456, and still applies the VMM page-alignment reserve.
  int admission_2k = 0;
  const auto adj_2k = AdjustQwen4MoeOffloadForVmmKv(base, /*budget_kv_capacity=*/2312, /*vmm_initial_kv_tokens=*/8456,
                                                    /*elastic_offload_coord=*/true, &admission_2k);
  EXPECT_EQ(admission_2k, 2312);
  EXPECT_EQ(adj_2k.device_expert_bytes, base.device_expert_bytes - kAlignBytes);
  EXPECT_EQ(adj_2k.reserve_device_bytes, base.reserve_device_bytes + kAlignBytes);

  // 64K context (65800 > 8456): admission KV capacity uses initial VMM window (8456) and applies alignment reserve.
  int admission_64k = 0;
  const auto adj_64k = AdjustQwen4MoeOffloadForVmmKv(base, /*budget_kv_capacity=*/65800,
                                                     /*vmm_initial_kv_tokens=*/8456,
                                                     /*elastic_offload_coord=*/true, &admission_64k);
  EXPECT_EQ(admission_64k, 8456);
  EXPECT_EQ(adj_64k.device_expert_bytes, base.device_expert_bytes - kAlignBytes);
  EXPECT_EQ(adj_64k.reserve_device_bytes, base.reserve_device_bytes + kAlignBytes);

  // When VMM coordination is inactive, neither capacity nor budgets are altered.
  int admission_off = 0;
  const auto adj_off = AdjustQwen4MoeOffloadForVmmKv(base, /*budget_kv_capacity=*/8456,
                                                     /*vmm_initial_kv_tokens=*/8456,
                                                     /*elastic_offload_coord=*/false, &admission_off);
  EXPECT_EQ(admission_off, 8456);
  EXPECT_EQ(adj_off.device_expert_bytes, base.device_expert_bytes);
  EXPECT_EQ(adj_off.reserve_device_bytes, base.reserve_device_bytes);
}

TEST(Qwen4DflashFeatureLayoutTest, OnlyTheRowsTheEngineProducesAreAccepted) {
  EXPECT_NO_THROW(ValidateQwen4DflashFeatureLayout(kQwen4DflashFeatureWidth, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  EXPECT_NO_THROW(ValidateQwen4DflashFeatureLayout(12800, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  // Qwen4-35B-A3B extracts 5 target layers * 2048 hidden_size = 10240.
  EXPECT_NO_THROW(ValidateQwen4DflashFeatureLayout(10240, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, 10240));
}

// Propose slices the engine's feature buffer with the stride of the drafter's own input, so any other width or element type
// would read outside every row. The message names what the drafter declares and what the engine produces.
TEST(Qwen4DflashFeatureLayoutTest, ADrafterOfAnotherWidthOrTypeIsRefusedAtLoad) {
  const auto message_of = [](size_t width, ONNXTensorElementDataType type,
                             size_t expected_width = kQwen4DflashFeatureWidth) {
    try {
      ValidateQwen4DflashFeatureLayout(width, type, expected_width);
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  const std::string wider = message_of(kQwen4DflashFeatureWidth * 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  EXPECT_NE(wider.find("25600"), std::string::npos) << wider;
  EXPECT_NE(wider.find("12800"), std::string::npos) << wider;
  const std::string qwen4_mismatch = message_of(12800, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, 10240);
  EXPECT_NE(qwen4_mismatch.find("12800"), std::string::npos) << qwen4_mismatch;
  EXPECT_NE(qwen4_mismatch.find("10240"), std::string::npos) << qwen4_mismatch;
  EXPECT_FALSE(message_of(kQwen4DflashFeatureWidth - 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16).empty());
  EXPECT_FALSE(message_of(kQwen4DflashFeatureWidth + 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16).empty());
  EXPECT_FALSE(message_of(0, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16).empty());
  EXPECT_FALSE(message_of(kQwen4DflashFeatureWidth, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16).empty());
  EXPECT_FALSE(message_of(kQwen4DflashFeatureWidth, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT).empty());
  EXPECT_FALSE(message_of(kQwen4DflashFeatureWidth, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED).empty());
}

namespace {

// The inputs of a DFlash drafter graph by name; an unknown input is reported as SessionInfo reports it.
class FakeDrafterInputs final : public ModelStateMetadata {
 public:
  void AddInput(std::string name, std::vector<int64_t> shape) { inputs_[std::move(name)] = std::move(shape); }

  bool HasInput(const std::string& name) const override { return inputs_.count(name) != 0; }
  bool HasOutput(const std::string&) const override { return false; }
  ONNXTensorElementDataType GetInputDataType(const std::string&) const override {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  }
  ONNXTensorElementDataType GetOutputDataType(const std::string&) const override {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  }
  std::vector<int64_t> GetInputShape(const std::string& name) const override {
    const auto input = inputs_.find(name);
    if (input == inputs_.end()) throw std::runtime_error("Model input was not found: " + name);
    return input->second;
  }
  std::vector<int64_t> GetOutputShape(const std::string& name) const override {
    throw std::runtime_error("Model output was not found: " + name);
  }

 private:
  std::map<std::string, std::vector<int64_t>> inputs_;
};

}  // namespace

TEST(Qwen4DflashCachePageSizeTest, TheDefaultPastKeyInputGivesThePageSize) {
  const std::string default_template = Config{}.model.dflash2.inputs.past_key_names;
  ASSERT_EQ(ComposeKeyValueName(default_template, 0), "past_key_values.0.key");
  for (const int64_t page : {16, 128, 256}) {
    FakeDrafterInputs drafter;
    drafter.AddInput("past_key_values.0.key", {-1, page, 4, 64});
    EXPECT_EQ(Qwen4DflashCachePageSize(drafter, default_template), static_cast<size_t>(page));
  }
}

// A drafter exported with its own cache input names says so in model.dflash2.inputs.past_key_names, and the drafter
// allocates its cache by that name: the page size must come from the same input, not from "past_key_values.0.key".
TEST(Qwen4DflashCachePageSizeTest, ACustomPastKeyNameIsHonored) {
  FakeDrafterInputs drafter;
  drafter.AddInput("drafter.layers.0.k_cache", {-1, 128, 4, 64});
  EXPECT_EQ(Qwen4DflashCachePageSize(drafter, "drafter.layers.%d.k_cache"), 128u);

  // The default name is not consulted when the config names another input, even if the graph also has that one.
  drafter.AddInput("past_key_values.0.key", {-1, 16, 4, 64});
  EXPECT_EQ(Qwen4DflashCachePageSize(drafter, "drafter.layers.%d.k_cache"), 128u);

  // The first layer's input is the one asked for.
  FakeDrafterInputs layers;
  layers.AddInput("kv.0.k", {-1, 256, 2, 128});
  layers.AddInput("kv.1.k", {-1, 16, 2, 128});
  EXPECT_EQ(Qwen4DflashCachePageSize(layers, "kv.%d.k"), 256u);
}

TEST(Qwen4DflashCachePageSizeTest, AnInputTheGraphLacksOrACacheOfAnotherShapeIsRefused) {
  FakeDrafterInputs drafter;
  drafter.AddInput("past_key_values.0.key", {-1, 128, 4, 64});
  EXPECT_THROW(Qwen4DflashCachePageSize(drafter, "drafter.layers.%d.k_cache"), std::runtime_error);

  const auto message_of = [](const std::vector<int64_t>& shape) {
    FakeDrafterInputs graph;
    graph.AddInput("kv.0.k", shape);
    try {
      Qwen4DflashCachePageSize(graph, "kv.%d.k");
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  for (const std::vector<int64_t>& shape : {std::vector<int64_t>{-1, 64, 4, 64}, std::vector<int64_t>{-1, 0, 4, 64},
                                            std::vector<int64_t>{-1, -1, 4, 64}, std::vector<int64_t>{-1, 128, 64},
                                            std::vector<int64_t>{-1, 128, 4, 64, 1}, std::vector<int64_t>{}}) {
    const std::string message = message_of(shape);
    EXPECT_NE(message.find("16, 128, or 256"), std::string::npos) << message;
    EXPECT_NE(message.find("kv.0.k"), std::string::npos) << message;
  }
  EXPECT_TRUE(message_of({-1, 16, 4, 64}).empty());
}

TEST(Qwen4DflashSanitizerTest, IsSkippedUnlessTheSwitchKeepsIt) {
  {
    ScopedEnvironmentVariable unset{"ORT_PAGED_ATTENTION_SKIP_SANITIZER", std::nullopt};
    EXPECT_TRUE(Qwen4DflashSkipsInputSanitizer());
  }
  {
    ScopedEnvironmentVariable empty{"ORT_PAGED_ATTENTION_SKIP_SANITIZER", std::string{}};
    EXPECT_TRUE(Qwen4DflashSkipsInputSanitizer());
  }
  for (const char* value : {"1", "true"}) {
    ScopedEnvironmentVariable skip{"ORT_PAGED_ATTENTION_SKIP_SANITIZER", std::string{value}};
    EXPECT_TRUE(Qwen4DflashSkipsInputSanitizer()) << value;
  }
  // "false" used to leave the sanitizer skipped: only the literal "0" kept it.
  for (const char* value : {"0", "false"}) {
    ScopedEnvironmentVariable keep{"ORT_PAGED_ATTENTION_SKIP_SANITIZER", std::string{value}};
    EXPECT_FALSE(Qwen4DflashSkipsInputSanitizer()) << value;
  }
}

TEST(Qwen4DflashSanitizerTest, AValueThatIsNotABooleanIsRefusedNamingTheSwitch) {
  for (const char* value : {"yes", "off", "2", "FALSE", "True"}) {
    ScopedEnvironmentVariable invalid{"ORT_PAGED_ATTENTION_SKIP_SANITIZER", std::string{value}};
    try {
      Qwen4DflashSkipsInputSanitizer();
      ADD_FAILURE() << "expected " << value << " to be refused";
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string{e.what()}.find("ORT_PAGED_ATTENTION_SKIP_SANITIZER"), std::string::npos) << e.what();
    }
  }
}

// Dflash2Drafter decides whether it may pad from the projected config, not from the session options, so the policy the
// session runs with has to be recorded there, replacing what the package set.
TEST(Qwen4DflashSanitizerTest, ThePolicyIsRecordedInTheDrafterConfig) {
  constexpr const char* kPolicy = "session.paged_attention.skip_input_sanitizer";
  for (const bool skip : {true, false}) {
    Config config;
    auto& entries = config.model.decoder.session_options.config_entries;
    entries.emplace_back(kPolicy, skip ? "0" : "1");
    entries.emplace_back("session.other", "x");
    SetQwen4DflashSanitizerPolicy(config, skip);
    const std::vector<Config::NamedString> expected{{"session.other", "x"}, {kPolicy, skip ? "1" : "0"}};
    EXPECT_EQ(entries, expected) << skip;
  }
  Config config;
  SetQwen4DflashSanitizerPolicy(config, true);
  EXPECT_EQ(config.model.decoder.session_options.config_entries, (std::vector<Config::NamedString>{{kPolicy, "1"}}));
}

TEST(Qwen4DflashSanitizerTest, DecodeStepsArePaddedOnlyWhenTheRuntimeKeepsTheLogicalLengths) {
  EXPECT_TRUE(Qwen4DflashPadsDecodeSteps(1, 2048, true, 32));
  EXPECT_TRUE(Qwen4DflashPadsDecodeSteps(1, 2048, true, 33));
  // Otherwise every step short of a full block would run eagerly: the drafter keeps one graph per row count.
  EXPECT_FALSE(Qwen4DflashPadsDecodeSteps(1, 2048, true, 31));   // the sanitizer extends the lengths to the padded rows
  EXPECT_FALSE(Qwen4DflashPadsDecodeSteps(1, 2048, false, 33));  // ORT_PAGED_ATTENTION_SKIP_SANITIZER=0 keeps it
  EXPECT_FALSE(Qwen4DflashPadsDecodeSteps(2, 2048, true, 33));   // fixed proposals serve a single request
  EXPECT_FALSE(Qwen4DflashPadsDecodeSteps(1, 0, true, 33));      // fixed proposals need a windowed drafter
}

TEST(Qwen4PromptTokenTest, AcceptsEveryIdOfTheVocabulary) {
  const std::vector<int32_t> tokens = {0, 1, 1000, 248319};
  EXPECT_NO_THROW(ValidateQwen4PromptTokens(tokens, 248320));
  EXPECT_NO_THROW(ValidateQwen4PromptTokens(std::span<const int32_t>{}, 248320));
}

TEST(Qwen4PromptTokenTest, RejectsIdsOutsideTheVocabularyAndNamesTheOffender) {
  const auto message_of = [](std::vector<int32_t> tokens, int vocab) {
    try {
      ValidateQwen4PromptTokens(tokens, vocab);
    } catch (const std::invalid_argument& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  EXPECT_NE(message_of({5, -1}, 10).find("prompt token 1 has id -1"), std::string::npos);
  EXPECT_NE(message_of({3, 4, 10}, 10).find("prompt token 2 has id 10"), std::string::npos);
  EXPECT_NE(message_of({0, std::numeric_limits<int32_t>::max()}, 248320).find("prompt token 1"), std::string::npos);
  EXPECT_NE(message_of({std::numeric_limits<int32_t>::min()}, 248320).find("prompt token 0"), std::string::npos);
  EXPECT_TRUE(message_of({9}, 10).empty());
  EXPECT_FALSE(message_of({0}, 0).empty());  // an empty vocabulary accepts nothing
}

TEST(Qwen4DenseLogitsTest, ReadsBfloat16AndFloatRowsAsTheirOwnType) {
  EXPECT_EQ(Qwen4DenseLogitsElementBytes(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16), 2u);
  EXPECT_EQ(Qwen4DenseLogitsElementBytes(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT), 4u);

  // bfloat16 is the upper half of a float: 5, 1, 10, 0.
  const std::vector<uint16_t> bf16 = {0x40A0, 0x3F80, 0x4120, 0x0000};
  EXPECT_EQ(Qwen4ArgmaxLogits(bf16.data(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, bf16.size()), 2);

  // The same values as float32 must not be reinterpreted as two-byte rows (which would select token 1).
  const std::vector<float> fp32 = {5.0f, 1.0f, 10.0f, 0.0f};
  EXPECT_EQ(Qwen4ArgmaxLogits(fp32.data(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, fp32.size()), 2);

  // Ties resolve to the smallest index, like the device argmax.
  const std::vector<float> tie = {1.0f, 3.0f, 3.0f};
  EXPECT_EQ(Qwen4ArgmaxLogits(tie.data(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, tie.size()), 1);
}

TEST(Qwen4DenseLogitsTest, RejectsOtherElementTypes) {
  for (const auto type : {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
                          ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED}) {
    EXPECT_THROW(Qwen4DenseLogitsElementBytes(type), std::runtime_error) << type;
    const std::vector<float> row = {1.0f, 2.0f};
    EXPECT_THROW(Qwen4ArgmaxLogits(row.data(), type, row.size()), std::runtime_error) << type;
  }
}

TEST(Qwen4CacheShapeTest, AcceptsTheExportedGeometry) {
  const std::vector<Qwen4CacheInput> target = {
      {"input_ids", {-1, 1}},
      {"past_position_ids", {-1, 33028}},
      {"past_key_values.3.key", {-1, 2, 33028, 256}},
      {"past_key_values.3.value", {-1, 2, 33028, 256}},
      {"past_key_values.3.index_key", {-1, 8257, 128}},
      {"past_key_values.3.index_buffer", {-1, 7, 128}},
      {"past_key_values.3.index_lengths", {-1, 2}},
      {"past_key_values.0.conv_state", {-1, 6144, 4}},
      {"past_key_values.0.recurrent_state", {-1, 32, 128, 128}},
  };
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(target, 33028, "target"));
  // The position and index-key buffers may be longer than needed; only the KV cache length must match exactly.
  const std::vector<Qwen4CacheInput> padded = {
      {"past_position_ids", {-1, 33040}},
      {"past_key_values.0.key", {-1, 2, 33028, 256}},
      {"past_key_values.0.index_key", {-1, 9000, 128}},
  };
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(padded, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({}, 33028, "target"));
}

TEST(Qwen4CacheShapeTest, RejectsAnotherKvCapacity) {
  const std::vector<Qwen4CacheInput> inputs = {
      {"past_position_ids", {-1, 33028}},
      {"past_key_values.3.key", {-1, 2, 33028, 256}},
      {"past_key_values.3.index_key", {-1, 8257, 128}},
  };
  const auto message_for = [&](int kv_capacity) {
    try {
      ValidateQwen4CacheShapes(inputs, kv_capacity, "target");
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };

  // A smaller capacity: the engine would stride the 33028-long buffers as 16384-long.
  const std::string smaller = message_for(16384);
  EXPECT_NE(smaller.find("kv_capacity (16384)"), std::string::npos) << smaller;
  EXPECT_NE(smaller.find("target"), std::string::npos) << smaller;
  EXPECT_NE(smaller.find("past_key_values.3.key"), std::string::npos) << smaller;
  EXPECT_NE(smaller.find("[-1, 2, 33028, 256]"), std::string::npos) << smaller;

  // A larger capacity: the position buffer is too short, which is found first.
  const std::string larger = message_for(65536);
  EXPECT_NE(larger.find("kv_capacity (65536)"), std::string::npos) << larger;
  EXPECT_NE(larger.find("past_position_ids"), std::string::npos) << larger;

  // Only the key/value length is exact: with a matching position buffer, a larger capacity fails on the cache.
  const std::vector<Qwen4CacheInput> longer_positions = {
      {"past_position_ids", {-1, 65536}},
      {"past_key_values.3.key", {-1, 2, 33028, 256}},
  };
  EXPECT_THROW(ValidateQwen4CacheShapes(longer_positions, 65536, "target"), std::runtime_error);
}

// The plane fills the position ids of slot b at b * kv_capacity while ORT reads the tensor by the row length the graph
// declares, so a padded row only works for one slot: with several, every slot but the first would read the wrong ids.
TEST(Qwen4CacheShapeTest, SeveralRequestSlotsNeedPositionRowsOfExactlyTheCapacity) {
  const std::vector<Qwen4CacheInput> exact = {
      {"past_position_ids", {-1, 33032}},
      {"past_key_values.3.key", {-1, 2, 33032, 256}},
  };
  const std::vector<Qwen4CacheInput> padded = {
      {"past_position_ids", {-1, 33040}},
      {"past_key_values.3.key", {-1, 2, 33032, 256}},
  };
  for (const size_t slots : {1u, 2u, 8u}) {
    EXPECT_NO_THROW(ValidateQwen4CacheShapes(exact, 33032, "target", slots)) << slots << " slots";
  }
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(padded, 33032, "target", 1));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(padded, 33032, "target"));  // one slot unless told otherwise
  for (const size_t slots : {2u, 8u}) {
    try {
      ValidateQwen4CacheShapes(padded, 33032, "target", slots);
      ADD_FAILURE() << slots << " slots accepted a padded position row";
    } catch (const std::runtime_error& e) {
      const std::string message = e.what();
      EXPECT_NE(message.find("past_position_ids"), std::string::npos) << message;
      EXPECT_NE(message.find("[-1, 33040]"), std::string::npos) << message;
      EXPECT_NE(message.find(std::to_string(slots) + " request slots"), std::string::npos) << message;
      EXPECT_NE(message.find("exactly kv_capacity"), std::string::npos) << message;
    }
  }
}

TEST(Qwen4CacheShapeTest, RejectsUnexpectedCacheDimensions) {
  const auto rejects = [](const Qwen4CacheInput& input, const char* graph = "target") {
    try {
      ValidateQwen4CacheShapes({input}, 33028, graph);
    } catch (const std::runtime_error& e) {
      const std::string message = e.what();
      EXPECT_NE(message.find(input.name), std::string::npos) << message;
      EXPECT_NE(message.find(graph), std::string::npos) << message;
      return;
    }
    ADD_FAILURE() << "accepted " << input.name;
  };

  // Supported symbolic cache-length dimensions on dynamic-context graphs are accepted and materialized from kv_capacity.
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_position_ids", {-1, -1}}}, 33028, "target", 4));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.key", {-1, 2, -1, 256}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.value", {-1, 2, -1, 256}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.key", {-1, 2, -1, 128}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.value", {-1, 2, -1, 128}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.value", {-1, 2, -1, 64}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.key_side", {-1, 2, -1, 16}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.value_side", {-1, 2, -1, 16}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"past_key_values.0.index_key", {-1, -1, 128}}}, 33028, "target"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"head.past_key_values.0.key", {-1, 2, -1, 256}}}, 33028, "fold head"));
  EXPECT_NO_THROW(ValidateQwen4CacheShapes({{"head.past_key_values.0.index_key", {-1, -1, 128}}}, 33028, "fold head"));

  rejects({"past_position_ids", {-1, 33000}});
  rejects({"past_position_ids", {-1, 0}});
  rejects({"past_position_ids", {33028}});
  rejects({"past_key_values.0.key", {-1, 2, 0, 256}});
  rejects({"past_key_values.0.value", {-1, 2, 32768, 256}});
  rejects({"past_key_values.0.key", {-1, 2, 33028}});
  rejects({"past_key_values.0.key", {-1, 4, 33028, 256}});
  rejects({"past_key_values.0.value", {-1, 2, 33028, 32}});
  rejects({"past_key_values.0.value", {-1, 2, 33028, 512}});
  rejects({"past_key_values.0.key_side", {-1, 2, 33028, 0}});
  rejects({"past_key_values.0.index_key", {-1, 8000, 128}});
  rejects({"past_key_values.0.index_key", {-1, 0, 128}});
  rejects({"past_key_values.0.index_key", {-1, 8257}});
  rejects({"past_key_values.0.index_key", {-1, 8257, 64}});
  // Auxiliary graphs name themselves in the error.
  rejects({"head.past_key_values.0.key", {-1, 2, 16384, 256}}, "fold head");
  rejects({"past_key_values.0.key", {-1, 2, 16384, 256}}, "head (S=2)");
  rejects({"past_key_values.0.value", {-1, 2, 16384, 256}}, "head_r2");
}

TEST(Qwen4CacheShapeTest, KvFormatFeaturesAndMultiSlotGuards) {
  // The formats a config declares classify a graph that cannot be read.
  auto make_cfg = [](const std::string& preset, int max_batch) {
    Config cfg;
    cfg.model.qwen4_graph.fold.enabled = true;
    cfg.model.qwen4_graph.prefill.enabled = true;
    cfg.model.qwen4_graph.max_batch_size = max_batch;
    cfg.model.decoder.num_hidden_layers = 2;
    if (!preset.empty()) cfg.model.decoder.kv_cache.emplace().format.preset = preset;
    return cfg;
  };

  // Auto, native fp16/bf16, and static per-channel int8 keep host-mapped QSA streaming eligible.
  {
    const auto f_auto = ResolveQwen4KvFormatFeatures(make_cfg("auto", 1));
    EXPECT_FALSE(f_auto.disables_host_streaming);
    EXPECT_FALSE(f_auto.uses_cptc_or_window);

    const auto f_fp16 = ResolveQwen4KvFormatFeatures(make_cfg("fp16", 1));
    EXPECT_FALSE(f_fp16.disables_host_streaming);
    EXPECT_FALSE(f_fp16.uses_cptc_or_window);
    EXPECT_EQ(f_fp16.resolved_elem_bytes, 2);

    Config cfg_int8 = make_cfg(
        "k=linear;elem=int8;scale=channel;st=f32|v=linear;elem=int8;scale=channel;st=f32", 1);
    const auto f_int8 = ResolveQwen4KvFormatFeatures(cfg_int8);
    EXPECT_FALSE(f_int8.disables_host_streaming);
    EXPECT_FALSE(f_int8.uses_cptc_or_window);
    EXPECT_EQ(f_int8.resolved_elem_bytes, 1);
  }

  // Stateless dynamic KV formats disable host streaming but allow multi-slot batching.
  for (const char* p : {"k8v4", "nvfp4_g16"}) {
    SCOPED_TRACE(p);
    const auto cfg = make_cfg(p, 4);
    const auto f = ResolveQwen4KvFormatFeatures(cfg);
    EXPECT_TRUE(f.disables_host_streaming);
    EXPECT_FALSE(f.uses_cptc_or_window);
    EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg));
  }

  // SealKV CPTC formats disable host streaming, flag kernel-private window state, and reject max_batch_size > 1.
  for (const char* p : {"k4v4_cptc", "k4v2_cptc", "k2v2_cptc"}) {
    SCOPED_TRACE(p);
    const auto cfg1 = make_cfg(p, 1);
    const auto f = ResolveQwen4KvFormatFeatures(cfg1);
    EXPECT_TRUE(f.disables_host_streaming);
    EXPECT_TRUE(f.uses_cptc_or_window);
    EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg1));
    EXPECT_THROW(ValidateQwen4MultiSlotConfig(make_cfg(p, 2)), std::runtime_error);
  }

  // The canonical CPTC pair keeps the CPTC encoding and its recent window.
  {
    namespace kvc = onnxruntime::kv_cache;
    kvc::KvCacheFormatPair cptc;
    std::string err;
    ASSERT_TRUE(kvc::ParseKvFormatPair("k4v4_cptc", cptc, err)) << err;
    const Config cfg = make_cfg(kvc::KvFormatPairToString(cptc), 2);
    const auto f = ResolveQwen4KvFormatFeatures(cfg);
    EXPECT_TRUE(f.disables_host_streaming);
    EXPECT_TRUE(f.uses_cptc_or_window);
    EXPECT_THROW(ValidateQwen4MultiSlotConfig(cfg), std::runtime_error);
  }
}

// ORT runs the k_cache_format / v_cache_format a graph stores, so a CPTC graph keeps kernel-private sink/ring state
// whatever its config declares.
TEST(Qwen4CacheShapeTest, CptcGraphFormatsCountWhateverTheConfigDeclares) {
  namespace kvc = onnxruntime::kv_cache;
  kvc::KvCacheFormatPair cptc;
  std::string err;
  ASSERT_TRUE(kvc::ParseKvFormatPair("k4v4_cptc", cptc, err)) << err;
  const auto attr = [](const std::string& name, const std::string& value) {
    return ProtoBytes(1, name) + ProtoBytes(4, value) + ProtoVarintField(20, 3);
  };
  const std::string cptc_node = ProtoBytes(1, "query") + ProtoBytes(1, "past_key_values.3.key") +
                                ProtoBytes(1, "past_key_values.3.value") + ProtoBytes(4, "DynamicSparseAttention") +
                                ProtoBytes(5, attr("k_cache_format", kvc::KvFormatToString(cptc.k))) +
                                ProtoBytes(5, attr("v_cache_format", kvc::KvFormatToString(cptc.v)));
  const std::string plain_node = ProtoBytes(1, "past_key_values.7.key") + ProtoBytes(1, "past_key_values.7.value") +
                                 ProtoBytes(4, "DynamicSparseAttention");
  const std::string graph = ProtoBytes(1, cptc_node) + ProtoBytes(1, plain_node) + ProtoBytes(12, ProtoValueInfo("logits"));
  const auto dir = MakeScratchDir("onnx_kv_formats");
  const auto file = WriteFile(dir / "cptc.onnx", ProtoVarintField(1, 9) + ProtoBytes(7, graph));
  const auto layers = ReadQwen4OnnxKvCacheLayerFormats(file);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  ASSERT_TRUE(layers.has_value());
  ASSERT_EQ(layers->size(), 2u);
  EXPECT_EQ((*layers)[0].key_input, "past_key_values.3.key");
  EXPECT_EQ((*layers)[0].k_cache_format, kvc::KvFormatToString(cptc.k));
  EXPECT_EQ((*layers)[0].v_cache_format, kvc::KvFormatToString(cptc.v));
  EXPECT_EQ((*layers)[1].key_input, "past_key_values.7.key");
  EXPECT_TRUE((*layers)[1].k_cache_format.empty());

  for (const char* declared : {"", "auto", "fp16"}) {
    SCOPED_TRACE(declared);
    Config cfg;
    cfg.model.qwen4_graph.fold.enabled = true;
    cfg.model.qwen4_graph.prefill.enabled = true;
    cfg.model.qwen4_graph.max_batch_size = 2;
    cfg.model.decoder.num_hidden_layers = 8;
    if (*declared) cfg.model.decoder.kv_cache.emplace().format.preset = declared;
    const auto f = ResolveQwen4KvFormatFeatures(cfg, *layers);
    EXPECT_TRUE(f.uses_cptc_or_window);
    EXPECT_TRUE(f.disables_host_streaming);
    EXPECT_THROW(ValidateQwen4MultiSlotConfig(cfg, *layers), std::runtime_error);

    // A graph without format attributes stores a native or legacy static cache of its own.
    const std::vector<Qwen4KvCacheLayerFormat> plain = {(*layers)[1]};
    EXPECT_FALSE(ResolveQwen4KvFormatFeatures(cfg, plain).uses_cptc_or_window);
    EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg, plain));
  }
}

// The storage width replaces the constructor's estimate only when every cache layer resolves one: a layer without a
// format keeps the element type it was exported with.
TEST(Qwen4CacheShapeTest, KvElementWidthNeedsEveryLayerResolved) {
  const std::string int8_side = "linear;elem=int8;scale=channel;st=f32";
  std::vector<Qwen4KvCacheLayerFormat> layers = {{"past_key_values.3.key", int8_side, int8_side},
                                                 {"past_key_values.7.key", "", ""}};
  Config cfg;
  const auto partial = ResolveQwen4KvFormatFeatures(cfg, layers);
  EXPECT_FALSE(partial.disables_host_streaming);
  EXPECT_EQ(partial.resolved_elem_bytes, 0);
  layers[1].k_cache_format = layers[1].v_cache_format = int8_side;
  EXPECT_EQ(ResolveQwen4KvFormatFeatures(cfg, layers).resolved_elem_bytes, 1);

  // An unread graph: the declared formats, which leave the layers without an override on auto.
  cfg.model.decoder.num_hidden_layers = 8;
  auto& fmt = cfg.model.decoder.kv_cache.emplace().format;
  Config::Model::Decoder::KvCache::FormatOverride int8;
  int8.layers = {3};
  int8.preset = "k=" + int8_side + "|v=" + int8_side;
  fmt.overrides.push_back(int8);
  EXPECT_EQ(ResolveQwen4KvFormatFeatures(cfg).resolved_elem_bytes, 0);
  fmt.preset = int8.preset;
  EXPECT_EQ(ResolveQwen4KvFormatFeatures(cfg).resolved_elem_bytes, 1);
}

// A relaxed declaration need not match a graph that cannot be read, which may keep CPTC state, so it fails closed.
TEST(Qwen4CacheShapeTest, RelaxedDeclarationOfAnUnreadGraphFailsClosed) {
  Config cfg;
  cfg.model.qwen4_graph.fold.enabled = true;
  cfg.model.qwen4_graph.prefill.enabled = true;
  cfg.model.qwen4_graph.max_batch_size = 2;
  cfg.model.decoder.num_hidden_layers = 8;
  auto& fmt = cfg.model.decoder.kv_cache.emplace().format;
  fmt.preset = "fp16";
  EXPECT_FALSE(ResolveQwen4KvFormatFeatures(cfg).uses_cptc_or_window);
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg));

  fmt.strict = false;
  const auto f = ResolveQwen4KvFormatFeatures(cfg);
  EXPECT_TRUE(f.uses_cptc_or_window);
  EXPECT_TRUE(f.disables_host_streaming);
  EXPECT_THROW(ValidateQwen4MultiSlotConfig(cfg), std::runtime_error);

  // A graph that was read and has no KV cache layer keeps no kernel-private cache state, whatever the declaration.
  const std::vector<Qwen4KvCacheLayerFormat> no_cache_layers;
  const auto read = ResolveQwen4KvFormatFeatures(cfg, no_cache_layers);
  EXPECT_FALSE(read.uses_cptc_or_window);
  EXPECT_FALSE(read.disables_host_streaming);
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg, no_cache_layers));
}

Qwen4KvCacheLayerFormat StoredLayer(const std::string& key_input, int elem_type, const std::string& format = {}) {
  Qwen4KvCacheLayerFormat layer{key_input, format, format, {}, {}};
  layer.k_storage.elem_type = layer.v_storage.elem_type = elem_type;
  layer.k_storage.head_extent = layer.v_storage.head_extent = 256;
  return layer;
}

// A graph run in place of the decoder graph (a context tier, an MTP draft count, an offload target) must store the
// decoder graph's KV cache formats when it stores a non-native one, a format is declared, or it cannot be read.
TEST(Qwen4CacheShapeTest, TargetGraphChoiceKeepsTheDecoderKvFormats) {
  using Layers = std::vector<Qwen4KvCacheLayerFormat>;
  const std::string rotated = "linear;elem=int8;scale=g64;st=f16;rot=hd";
  const Layers native = {StoredLayer("past_key_values.3.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
                         StoredLayer("past_key_values.7.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)};
  const Layers legacy_int8 = {StoredLayer("past_key_values.3.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8),
                              StoredLayer("past_key_values.7.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8)};
  const Layers variant = {StoredLayer("past_key_values.3.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, rotated),
                          StoredLayer("past_key_values.7.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, rotated)};
  EXPECT_FALSE(Qwen4GraphChoiceKeepsKvFormats(native, /*format_declared=*/false));
  EXPECT_TRUE(Qwen4GraphChoiceKeepsKvFormats(native, /*format_declared=*/true));
  EXPECT_TRUE(Qwen4GraphChoiceKeepsKvFormats(variant, /*format_declared=*/false));
  EXPECT_TRUE(Qwen4GraphChoiceKeepsKvFormats(legacy_int8, /*format_declared=*/false));
  EXPECT_TRUE(Qwen4GraphChoiceKeepsKvFormats(std::nullopt, /*format_declared=*/false));

  EXPECT_TRUE(SameQwen4KvFormats(variant, Layers(variant.rbegin(), variant.rend())));
  EXPECT_FALSE(SameQwen4KvFormats(native, Layers{native[0]}));
  // Neither graph has a format attribute: only the storage type tells them apart.
  EXPECT_FALSE(SameQwen4KvFormats(legacy_int8, native));
  EXPECT_FALSE(SameQwen4KvFormats(legacy_int8, variant));
  // Static per-channel INT8 written as a format attribute is what an INT8 graph without one stores.
  const std::string static_int8 = "linear;elem=int8;scale=channel;st=f32";
  auto declared_int8 = legacy_int8;
  for (auto& layer : declared_int8) layer.k_cache_format = layer.v_cache_format = static_int8;
  EXPECT_TRUE(SameQwen4KvFormats(legacy_int8, declared_int8));
  auto per_token = legacy_int8;
  per_token[1].v_storage.quant_type = "PER_TOKEN_HEAD";
  EXPECT_FALSE(SameQwen4KvFormats(legacy_int8, per_token));
  // A format that cannot be determined is never confirmed.
  const Layers unknown = {{"past_key_values.3.key", "", "", {}, {}}};
  EXPECT_FALSE(SameQwen4KvFormats(unknown, unknown));
}

// The storage type and the attributes of a graph without cache formats come from its inputs and attention nodes.
TEST(Qwen4CacheShapeTest, KvCacheLayerReaderReportsHowTheCachesAreStored) {
  const auto attr = [](const std::string& name, const std::string& value) {
    return ProtoBytes(1, name) + ProtoBytes(4, value) + ProtoVarintField(20, 3);
  };
  const std::string node = ProtoBytes(1, "query") + ProtoBytes(1, "head.past_key_values.0.key") +
                           ProtoBytes(1, "head.past_key_values.0.value") + ProtoBytes(4, "PagedAttention") +
                           ProtoBytes(5, attr("k_quant_type", "PER_CHANNEL")) +
                           ProtoBytes(5, attr("v_cache_dtype", "float4e2m1"));
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const auto uint8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const std::string graph =
      ProtoBytes(1, node) + ProtoBytes(11, ProtoValueInfo("input_ids")) +
      ProtoBytes(11, ProtoTensorValueInfo("head.past_key_values.0.key", {-1, 2, -1, 256}, int8)) +
      ProtoBytes(11, ProtoTensorValueInfo("head.past_key_values.0.value", {-1, 2, -1, 128}, uint8));
  const std::string model = ProtoVarintField(1, 9) + ProtoBytes(7, graph);
  const std::span<const char> bytes(model.data(), model.size());
  const auto layers = ReadQwen4OnnxKvCacheLayerFormats(std::as_bytes(bytes));
  ASSERT_TRUE(layers.has_value());
  ASSERT_EQ(layers->size(), 1u);
  const auto& layer = layers->front();
  EXPECT_EQ(layer.k_storage.elem_type, int8);
  EXPECT_EQ(layer.k_storage.head_extent, 256);
  EXPECT_EQ(layer.k_storage.quant_type, "PER_CHANNEL");
  EXPECT_EQ(layer.v_storage.elem_type, uint8);
  EXPECT_EQ(layer.v_storage.head_extent, 128);
  EXPECT_EQ(layer.v_storage.cache_dtype, "float4e2m1");
}

// Rotated and unrotated INT8 have the same tensors, so only the graphs' formats show that they cannot share a cache.
TEST(Qwen4CacheShapeTest, HeadGraphsThatShareACacheMustStoreOneFormat) {
  using Layers = std::vector<Qwen4KvCacheLayerFormat>;
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const std::string rotated = "linear;elem=int8;scale=g64;st=f16;rot=hd";
  const std::string unrotated = "linear;elem=int8;scale=g64;st=f16";
  const auto error = [](std::optional<Layers> fold, std::optional<Layers> head) {
    try {
      ValidateQwen4SharedHeadKvFormats({"fold.onnx", std::move(fold)}, {"head_r2.onnx", std::move(head)});
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  const Layers fold = {StoredLayer("head.past_key_values.0.key", int8, rotated)};
  EXPECT_EQ(error(fold, Layers{StoredLayer("past_key_values.0.key", int8, rotated)}), "");
  const std::string mismatch = error(fold, Layers{StoredLayer("past_key_values.0.key", int8, unrotated)});
  EXPECT_NE(mismatch.find("fold.onnx and head_r2.onnx"), std::string::npos) << mismatch;
  EXPECT_NE(mismatch.find("different formats"), std::string::npos) << mismatch;
  EXPECT_NE(error(fold, std::nullopt).find("format of head_r2.onnx cannot be read"), std::string::npos);
  EXPECT_EQ(error(std::nullopt, std::nullopt), "");
}

std::string FloatBytes(const std::vector<float>& values) {
  return {reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float)};
}

// The onnx.TensorProto fields that describe the scales `name`; the caller appends their data.
std::string ProtoScaleHeader(const std::string& name, int64_t count, int elem_type = 1) {
  return ProtoVarintField(1, static_cast<uint64_t>(count)) + ProtoVarintField(2, static_cast<uint64_t>(elem_type)) +
         ProtoBytes(8, name);
}

std::string InlineScales(const std::string& name, const std::vector<float>& values) {
  return ProtoScaleHeader(name, static_cast<int64_t>(values.size())) + ProtoBytes(9, FloatBytes(values));
}

std::string ExternalScales(const std::string& name, int64_t count, const std::string& file, size_t offset) {
  const auto entry = [](const std::string& key, const std::string& value) {
    return ProtoBytes(13, ProtoBytes(1, key) + ProtoBytes(2, value));
  };
  return ProtoScaleHeader(name, count) + entry("location", file) + entry("offset", std::to_string(offset)) +
         entry("length", std::to_string(static_cast<size_t>(count) * sizeof(float))) + ProtoVarintField(14, 1);
}

struct ScaledAttention {
  std::string op_type = "DynamicSparseAttention";
  size_t k_scale_input = 18;
  size_t v_scale_input = 19;
};

// A model whose attention node reads an INT8 cache with the scale inputs "ks" and "vs", which `initializers` define.
std::string Int8CacheModel(const std::string& cache, const std::vector<std::string>& initializers,
                           const ScaledAttention& attention = {}, const std::string& format = {}) {
  std::vector<std::string> inputs(std::max(attention.k_scale_input, attention.v_scale_input) + 1);
  inputs[3] = cache + ".key";
  inputs[4] = cache + ".value";
  inputs[attention.k_scale_input] = "ks";
  inputs[attention.v_scale_input] = "vs";
  std::string node;
  for (const auto& input : inputs) node += ProtoBytes(1, input);
  node += ProtoBytes(4, attention.op_type);
  for (const std::string name : {"k_cache_format", "v_cache_format"}) {
    if (!format.empty()) node += ProtoBytes(5, ProtoBytes(1, name) + ProtoBytes(4, format) + ProtoVarintField(20, 3));
  }
  std::string graph = ProtoBytes(1, node);
  for (const auto& initializer : initializers) graph += ProtoBytes(5, initializer);
  for (const char* side : {".key", ".value"}) {
    graph += ProtoBytes(11, ProtoTensorValueInfo(cache + side, {1, 2, -1, 256}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8));
  }
  return ProtoVarintField(1, 9) + ProtoBytes(7, graph);
}

// Two INT8 graphs of one layout read each other's bytes with their own scales, so graphs that share the head cache need
// equal key scales and equal value scales, wherever each graph stores them.
TEST(Qwen4CacheShapeTest, HeadGraphsThatShareACacheMustUseTheSameStaticScales) {
  const auto dir = MakeScratchDir("onnx_kv_scales");
  std::vector<float> k(512), v(512);
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = 0.01f + static_cast<float>(i) * 1e-4f;
    v[i] = 0.02f + static_cast<float>(i) * 1e-4f;
  }
  auto other_k = k;
  auto other_v = v;
  other_k.back() *= 2.0f;
  other_v.back() *= 2.0f;
  WriteFile(dir / "scales.data", std::string(64, '\x7f') + FloatBytes(k) + FloatBytes(v));

  const std::string fold = Int8CacheModel("head.past_key_values.0", {InlineScales("ks", k), InlineScales("vs", v)});
  const auto error = [&](const std::string& fold_model, const std::vector<std::string>& head_initializers,
                         const std::string& format = {}) {
    const auto fold_file = WriteFile(dir / "fold.onnx", fold_model);
    const auto head_file =
        WriteFile(dir / "head_r2.onnx", Int8CacheModel("past_key_values.0", head_initializers, {}, format));
    try {
      ValidateQwen4SharedHeadKvFormats({"fold.onnx", ReadQwen4OnnxKvCacheLayerFormats(fold_file)},
                                       {"head_r2.onnx", ReadQwen4OnnxKvCacheLayerFormats(head_file)});
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  const auto expect_error = [](const std::string& message, const std::vector<std::string>& parts) {
    for (const auto& part : parts) EXPECT_NE(message.find(part), std::string::npos) << part << " in: " << message;
  };

  EXPECT_EQ(error(fold, {InlineScales("ks", k), InlineScales("vs", v)}), "");
  EXPECT_EQ(error(fold, {ExternalScales("ks", 512, "scales.data", 64), ExternalScales("vs", 512, "scales.data", 2112)}),
            "");
  EXPECT_EQ(error(fold, {ProtoScaleHeader("ks", 512) + ProtoBytes(4, FloatBytes(k)), InlineScales("vs", v)}), "");
  // The per-channel format written as an attribute is the one the INT8 graph without attributes stores.
  EXPECT_EQ(error(fold, {InlineScales("ks", k), InlineScales("vs", v)}, "linear;elem=int8;scale=channel;st=f32"), "");

  expect_error(error(fold, {InlineScales("ks", other_k), InlineScales("vs", v)}),
               {"fold.onnx and head_r2.onnx", "static key scales for 'past_key_values.0.key' differ"});
  expect_error(error(fold, {InlineScales("ks", k), InlineScales("vs", other_v)}),
               {"fold.onnx and head_r2.onnx", "static value scales for 'past_key_values.0.value' differ"});
  // The external bytes at this offset are the value scales.
  expect_error(error(fold, {ExternalScales("ks", 512, "scales.data", 2112), InlineScales("vs", v)}),
               {"static key scales", "differ"});

  // Scales that cannot be verified are refused.
  const std::string unverified = "static key scales of head_r2.onnx for 'past_key_values.0.key' cannot be verified";
  expect_error(error(fold, {InlineScales("vs", v)}), {unverified, "'ks' is not an initializer"});
  expect_error(error(fold, {ExternalScales("ks", 512, "missing.data", 0), InlineScales("vs", v)}),
               {unverified, "external data in 'missing.data' cannot be read"});
  expect_error(error(fold, {ExternalScales("ks", 512, "scales.data", 2116), InlineScales("vs", v)}),
               {unverified, "external data in 'scales.data' cannot be read"});
  expect_error(error(fold, {ExternalScales("ks", 512, "../scales.data", 64), InlineScales("vs", v)}),
               {unverified, "cannot be read"});
  expect_error(error(fold, {ProtoScaleHeader("ks", 512, 10) + ProtoBytes(9, std::string(1024, '\1')),
                            InlineScales("vs", v)}),
               {unverified, "not an FP32 tensor"});
  expect_error(error(fold, {ProtoScaleHeader("ks", 256) + ProtoBytes(9, FloatBytes(k)), InlineScales("vs", v)}),
               {unverified, "malformed"});
  // Also when both graphs lack them.
  expect_error(error(Int8CacheModel("head.past_key_values.0", {InlineScales("ks", k)}), {InlineScales("ks", k)}),
               {"static value scales of fold.onnx for 'past_key_values.0.value' cannot be verified"});

  // The scales of a dynamic format are a side plane that the sessions share, not a property of each graph.
  const std::string dynamic = "linear;elem=int8;scale=g64;st=f16;rot=hd";
  EXPECT_EQ(error(Int8CacheModel("head.past_key_values.0", {}, {}, dynamic), {}, dynamic), "");
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// Each attention operator takes its scales at other input positions.
TEST(Qwen4CacheShapeTest, KvCacheLayerReaderFindsTheScalesOfEachAttentionOperator) {
  const std::vector<float> k{0.5f, 0.25f}, v{0.125f, 2.0f};
  for (const ScaledAttention& attention : {ScaledAttention{"DynamicSparseAttention", 18, 19},
                                           ScaledAttention{"SparsePagedAttention", 19, 20},
                                           ScaledAttention{"PagedAttention", 14, 15},
                                           ScaledAttention{"GroupQueryAttention", 12, 13}}) {
    SCOPED_TRACE(attention.op_type);
    const std::string model =
        Int8CacheModel("past_key_values.3", {InlineScales("ks", k), InlineScales("vs", v)}, attention);
    const auto layers = ReadQwen4OnnxKvCacheLayerFormats(std::as_bytes(std::span<const char>(model)));
    ASSERT_TRUE(layers.has_value());
    ASSERT_EQ(layers->size(), 1u);
    EXPECT_EQ(layers->front().k_storage.static_scales, k);
    EXPECT_EQ(layers->front().v_storage.static_scales, v);
  }
  // Without a reader the external data of a graph in memory is unknown.
  const std::string external =
      Int8CacheModel("past_key_values.3", {ExternalScales("ks", 2, "scales.data", 8), InlineScales("vs", v)});
  const auto bytes = std::as_bytes(std::span<const char>(external));
  EXPECT_TRUE(ReadQwen4OnnxKvCacheLayerFormats(bytes)->front().k_storage.static_scales.empty());
  const auto read = ReadQwen4OnnxKvCacheLayerFormats(
      bytes, [&](const std::string& location, uint64_t offset, std::span<std::byte> data) {
        EXPECT_EQ(location, "scales.data");
        EXPECT_EQ(offset, 8u);
        std::memcpy(data.data(), k.data(), data.size());
        return true;
      });
  EXPECT_EQ(read->front().k_storage.static_scales, k);
}

// The separate prefill quantizes the rows it hands off with the scales of its constants file.
TEST(Qwen4CacheShapeTest, SeparatePrefillMustQuantizeWithTheScalesOfTheGraph) {
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const std::vector<float> k(512, 0.5f), v(512, 0.25f);
  std::vector<Qwen4KvCacheLayerFormat> layers = {StoredLayer("past_key_values.3.key", int8),
                                                 StoredLayer("head.past_key_values.0.key", int8)};
  for (auto& layer : layers) {
    layer.k_storage.static_scales = k;
    layer.v_storage.static_scales = v;
  }
  Qwen4QsaConstants::Set target, head;
  target.host_kscale[3] = head.host_kscale[0] = k;
  target.host_vscale[3] = head.host_vscale[0] = v;
  const auto error = [&] {
    try {
      ValidateQwen4PrefillKvScales("model_64k.onnx", layers, target, head);
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  EXPECT_EQ(error(), "");
  target.host_vscale[3].back() = 1.0f;
  EXPECT_NE(error().find("static value scales for 'past_key_values.3.value' differ"), std::string::npos) << error();
  target.host_vscale[3] = v;
  head.host_kscale[0].front() = 1.0f;
  EXPECT_NE(error().find("static key scales for 'head.past_key_values.0.key' differ"), std::string::npos) << error();
  head.host_kscale[0] = k;
  layers[0].k_storage.static_scales = {0.5f};  // PER_TENSOR
  EXPECT_EQ(error(), "");
  layers[0].k_storage.static_scales.clear();
  layers[0].k_storage.scale_error = "no scales";
  EXPECT_NE(error().find("cannot be verified: no scales"), std::string::npos) << error();
}

// Two graphs that cannot be read pass the format comparison; their sessions show whether the cache has static scales.
TEST(Qwen4CacheShapeTest, SharedQuantizedCachesNeedAReadableGraph) {
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const auto fp16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  Qwen4KvCacheContract contract;
  contract.tensors = {{"past_key_values.0.key", {1, 2, 32, 256}, fp16}, {"present.0.key", {1, 2, 32, 256}, fp16}};
  EXPECT_NO_THROW(RequireReadableQwen4SharedKvScales("head_s1.onnx", contract));
  contract.tensors[0].elem_type = int8;
  EXPECT_THROW(RequireReadableQwen4SharedKvScales("head_s1.onnx", contract), std::runtime_error);
  contract.tensors.push_back({"past_key_values.0.key_side", {1, 2, 32, 4}, fp16});
  EXPECT_NO_THROW(RequireReadableQwen4SharedKvScales("head_s1.onnx", contract));
}

// The other graphs of a shared cache were checked against the static scales of the original graph.
TEST(Qwen4CacheShapeTest, ReopenedGraphMustKeepTheOriginalStaticScales) {
  const auto contract = [](std::vector<float> k, std::vector<float> v) {
    auto layer = StoredLayer("past_key_values.0.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
    for (auto [side, scales] : {std::pair(&layer.k_storage, &k), std::pair(&layer.v_storage, &v)}) {
      if (scales->empty()) side->scale_error = "no scales";
      side->static_scales = std::move(*scales);
    }
    return Qwen4KvCacheContract{std::vector<Qwen4KvCacheLayerFormat>{std::move(layer)}, {}};
  };
  const auto error = [](const Qwen4KvCacheContract& original, const Qwen4KvCacheContract& reopened) {
    try {
      RequireSameQwen4KvCacheContract("head_s2.onnx", original, reopened);
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  const auto original = contract({0.5f, 1.0f}, {2.0f, 4.0f});
  EXPECT_EQ(error(original, contract({0.5f, 1.0f}, {2.0f, 4.0f})), "");
  const std::string key = error(original, contract({0.5f, 1.5f}, {2.0f, 4.0f}));
  EXPECT_NE(key.find("other static key scales for 'past_key_values.0.key'"), std::string::npos) << key;
  const std::string value = error(original, contract({0.5f, 1.0f}, {2.0f, 3.0f}));
  EXPECT_NE(value.find("other static value scales for 'past_key_values.0.value'"), std::string::npos) << value;
  const std::string unknown = error(original, contract({}, {2.0f, 4.0f}));
  EXPECT_NE(unknown.find("of the reopened graph for 'past_key_values.0.key' cannot be verified: no scales"),
            std::string::npos)
      << unknown;
  // A cache that nothing else writes: model creation refuses unknown scales for a shared one.
  EXPECT_EQ(error(contract({}, {}), contract({}, {})), "");
}

TEST(Qwen4CacheShapeTest, ReopenedGraphMustKeepTheOriginalCacheContract) {
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const std::string rotated = "linear;elem=int8;scale=g64;st=f16;rot=hd";
  const Qwen4KvCacheContract original{
      std::vector<Qwen4KvCacheLayerFormat>{StoredLayer("past_key_values.3.key", int8, rotated)},
      {{"past_key_values.3.key", {-1, 2, 32, 256}, int8}, {"present.3.key", {-1, 2, 32, 256}, int8}}};
  const auto error = [&](const Qwen4KvCacheContract& reopened) {
    try {
      RequireSameQwen4KvCacheContract("model.onnx", original, reopened);
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  EXPECT_EQ(error(original), "");
  auto codec = original;
  codec.layers->front().v_cache_format = "linear;elem=int8;scale=g64;st=f16";
  EXPECT_NE(error(codec).find("other KV cache formats"), std::string::npos) << error(codec);
  auto unread = original;
  unread.layers.reset();
  EXPECT_NE(error(unread).find("cannot be compared"), std::string::npos) << error(unread);
  auto capacity = original;
  capacity.tensors[0].shape[2] = 64;
  EXPECT_NE(error(capacity).find("another type or shape"), std::string::npos) << error(capacity);
  auto missing = original;
  missing.tensors.pop_back();
  EXPECT_NE(error(missing).find("it has no 'present.3.key'"), std::string::npos) << error(missing);
  auto added = original;
  added.tensors.push_back({"past_key_values.3.key_side", {-1, 2, 32, 4}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16});
  EXPECT_NE(error(added).find("it adds 'past_key_values.3.key_side'"), std::string::npos) << error(added);
}

// For a graph that cannot be read, a declared global CPTC preset counts only on the paged layers the overrides leave to
// it.
TEST(Qwen4CacheShapeTest, DeclaredGlobalCptcPresetCountsOnlyOnTheLayersThatInheritIt) {
  Config cfg;
  cfg.model.qwen4_graph.fold.enabled = true;
  cfg.model.qwen4_graph.prefill.enabled = true;
  cfg.model.qwen4_graph.max_batch_size = 2;
  cfg.model.dflash2.filename = "dflash2.onnx";
  cfg.model.decoder.num_hidden_layers = 8;
  Config::Model::Decoder::StateGroup paged;
  paged.kind = Config::Model::Decoder::StateGroupKind::PagedKeyValue;
  paged.layer_ids = {3, 7};
  cfg.model.decoder.state_groups = std::vector<Config::Model::Decoder::StateGroup>{paged};
  cfg.model.decoder.kv_cache.emplace();
  auto& fmt = cfg.model.decoder.kv_cache->format;
  fmt.preset = "k4v4_cptc";
  Config::Model::Decoder::KvCache::FormatOverride bf16;
  bf16.layers = {3, 7};
  bf16.preset = "bf16";
  fmt.overrides.push_back(bf16);

  const auto f = ResolveQwen4KvFormatFeatures(cfg);
  EXPECT_FALSE(f.uses_cptc_or_window);
  EXPECT_FALSE(f.disables_host_streaming);
  EXPECT_NO_THROW(ValidateQwen4MultiSlotConfig(cfg));

  // A paged layer the overrides leave out inherits the global CPTC preset.
  (*cfg.model.decoder.state_groups)[0].layer_ids = {3, 5, 7};
  EXPECT_TRUE(ResolveQwen4KvFormatFeatures(cfg).uses_cptc_or_window);
  EXPECT_THROW(ValidateQwen4MultiSlotConfig(cfg), std::runtime_error);
}

// Each ORT session keeps the sink/ring state of a CPTC cache privately, so a CPTC MTP head cache cannot be shared by
// several sessions.
TEST(Qwen4CacheShapeTest, CptcMtpHeadCacheIsRefusedWhenSeveralSessionsShareIt) {
  Config cfg;
  cfg.model.qwen4_graph.mtp.enabled = false;
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 0);
  EXPECT_NO_THROW(ValidateQwen4MtpHeadKvFormat(cfg, true));

  cfg.model.qwen4_graph.mtp.enabled = true;  // the S=1 and S=2 head sessions
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 2);
  EXPECT_THROW(ValidateQwen4MtpHeadKvFormat(cfg, true), std::runtime_error);
  EXPECT_NO_THROW(ValidateQwen4MtpHeadKvFormat(cfg, false));

  cfg.model.qwen4_graph.fold.enabled = true;  // the fold target alone binds the head state
  cfg.model.qwen4_graph.prefill.enabled = true;
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 1);
  EXPECT_NO_THROW(ValidateQwen4MtpHeadKvFormat(cfg, true));

  cfg.model.qwen4_graph.fold.head_r2.filename = "mtp.onnx";
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 2);
  try {
    ValidateQwen4MtpHeadKvFormat(cfg, true);
    ADD_FAILURE() << "a CPTC head cache shared with fold.head_r2 was accepted";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("sink/ring state"), std::string::npos) << e.what();
  }
  cfg.model.dflash2.filename = "dflash2.onnx";  // the DFlash2 drafter replaces head_r2
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 1);

  cfg.model.decoder.filename = "model.onnx";
  cfg.model.qwen4_graph.prefill.dense.filename = "dense.onnx";
  cfg.model.qwen4_graph.prefill.head_kv.filename = "head_kv.onnx";
  EXPECT_EQ(Qwen4MtpHeadKvSessionCount(cfg), 2);
  EXPECT_THROW(ValidateQwen4MtpHeadKvFormat(cfg, true), std::runtime_error);
}

TEST(Qwen4CacheShapeTest, DenseHandoffRejectsPackedAndSidePlaneStoresAtLoadTime) {
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const auto u8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const auto f16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  const std::vector<int64_t> dense{1, 2, -1, 256};
  EXPECT_NO_THROW(RequireQwen4DenseHandoffStore("past_key_values.3.key", bf16, {1, 2, 33028, 256}, bf16, dense));
  EXPECT_NO_THROW(RequireQwen4DenseHandoffStore("past_key_values.3.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
                                                {1, 2, 33028, 256}, bf16, dense));
  EXPECT_NO_THROW(RequireQwen4DenseHandoffStore("past_position_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                {1, 33028}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1, -1}));
  EXPECT_NO_THROW(RequireQwen4DenseHandoffStore("past_key_values.3.conv_state", f16, {1, 6144, 4}, f16, {1, 6144, 4}));

  const auto rejects = [](const std::string& name, ONNXTensorElementDataType store_type,
                          const std::vector<int64_t>& store_shape, ONNXTensorElementDataType dense_type,
                          const std::vector<int64_t>& dense_shape, const std::string& why) {
    try {
      RequireQwen4DenseHandoffStore(name, store_type, store_shape, dense_type, dense_shape);
    } catch (const std::runtime_error& e) {
      const std::string message = e.what();
      EXPECT_NE(message.find(name), std::string::npos) << message;
      EXPECT_NE(message.find(why), std::string::npos) << message;
      return;
    }
    ADD_FAILURE() << "accepted " << name;
  };
  // A runtime-format side plane, a packed 4-bit decode cache, or a quantized dense cache would be copied as if it held
  // 256 bf16 channels per row.
  rejects("past_key_values.3.key_side", f16, {1, 2, 33028, 1}, f16, {1, 2, -1, 1}, "no side-plane path");
  rejects("past_key_values.3.value", u8, {1, 2, 33028, 128}, bf16, dense, "decode rows only");
  rejects("past_key_values.3.key", bf16, {1, 2, 33028, 256}, u8, {1, 2, -1, 128}, "bfloat16 dense rows only");
}

// FastHeadKvPrefill strides K and V by one element width, so a head cache it was not written for must fail to load.
TEST(Qwen4CacheShapeTest, SeparateHeadPrefillRejectsUnsupportedHeadStoresAtLoadTime) {
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const auto f16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  const auto int8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
  const auto fp8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
  const auto u8 = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  const std::vector<int64_t> wide{1, 2, 33028, 256}, packed{1, 2, 33028, 128};
  EXPECT_NO_THROW(RequireQwen4HeadPrefillStore({bf16, bf16, wide, wide, false, bf16, bf16}));
  EXPECT_NO_THROW(RequireQwen4HeadPrefillStore({f16, f16, wide, wide, false, f16, f16}));
  EXPECT_NO_THROW(RequireQwen4HeadPrefillStore({int8, int8, wide, wide, false, bf16, bf16}));
  EXPECT_NO_THROW(RequireQwen4HeadPrefillStore({fp8, fp8, wide, wide, false, bf16, bf16}));

  const auto error = [](const Qwen4HeadPrefillStore& store) {
    try {
      RequireQwen4HeadPrefillStore(store);
    } catch (const std::runtime_error& e) {
      return std::string{e.what()};
    }
    return std::string{};
  };
  EXPECT_NE(error({fp8, u8, wide, packed, true, bf16, bf16}).find("no side-plane path"), std::string::npos);  // k8v4
  EXPECT_NE(error({bf16, int8, wide, wide, false, bf16, bf16}).find("one storage type"), std::string::npos);
  EXPECT_NE(error({u8, u8, packed, packed, false, bf16, bf16}).find("256 channels only"), std::string::npos);
  EXPECT_NE(error({u8, u8, wide, wide, false, bf16, bf16}).find("rows only"), std::string::npos);
  EXPECT_NE(error({f16, f16, wide, wide, false, bf16, bf16}).find("outputs another type"), std::string::npos);
  EXPECT_NE(error({int8, int8, wide, wide, false, f16, f16}).find("quantizes bfloat16"), std::string::npos);
}

TEST(Qwen4CacheShapeTest, TransformedAttentionLayerStatesAreInPlaceStoresOnEveryStage) {
  // Stage 1 and Stage 0 share one classification: the side planes of a runtime KV format bind in place like the caches.
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.key"), Qwen4CacheStateKind::kStore);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.value"), Qwen4CacheStateKind::kStore);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.key_side"), Qwen4CacheStateKind::kStore);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.17.value_side"), Qwen4CacheStateKind::kStore);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.index_key"), Qwen4CacheStateKind::kShared);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.conv_state"), Qwen4CacheStateKind::kBank);
  EXPECT_EQ(ClassifyQwen4CacheState("past_key_values.7.recurrent_state"), Qwen4CacheStateKind::kBank);
  // A side plane's symbolic cache length materializes from kv_capacity like its cache.
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.7.value_side", {-1, 2, -1, 8}, 262152),
            (std::vector<int64_t>{1, 2, 262152, 8}));
}

TEST(Qwen4CacheShapeTest, MaterializesSymbolicCacheDimensionsAndPreservesStaticOnes) {
  // Static dimensions (including padded past_position_ids and exact kv_capacity / 4 index_key) are preserved verbatim.
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_position_ids", {-1, 33040}, 33028), (std::vector<int64_t>{1, 33040}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.3.key", {-1, 2, 33028, 256}, 33028),
            (std::vector<int64_t>{1, 2, 33028, 256}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.3.index_key", {-1, 8257, 128}, 33028),
            (std::vector<int64_t>{1, 8257, 128}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("head.past_key_values.0.index_key", {-1, 8257, 128}, 33028),
            (std::vector<int64_t>{1, 8257, 128}));

  // Symbolic dimensions on target and auxiliary head caches materialize from kv_capacity.
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_position_ids", {-1, -1}, 262152), (std::vector<int64_t>{1, 262152}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.3.key", {-1, 2, -1, 256}, 262152),
            (std::vector<int64_t>{1, 2, 262152, 256}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.3.value", {-1, 2, -1, 256}, 262152),
            (std::vector<int64_t>{1, 2, 262152, 256}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("past_key_values.3.index_key", {-1, -1, 128}, 262152),
            (std::vector<int64_t>{1, 65539, 128}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("head.past_key_values.0.key", {-1, 2, -1, 256}, 262152),
            (std::vector<int64_t>{1, 2, 262152, 256}));
  EXPECT_EQ(ResolveQwen4CacheSlotShape("head.past_key_values.0.index_key", {-1, -1, 128}, 262152),
            (std::vector<int64_t>{1, 65539, 128}));
}

TEST(Qwen4CacheShapeTest, PromptRunsBindTheIndexKeysTheyNeed) {
  const auto blocks = [](int64_t slot_blocks, size_t end) {
    const auto shape = Qwen4PromptIndexKeyShape({1, slot_blocks, 128}, end);
    EXPECT_EQ(shape.at(0), 1);
    EXPECT_EQ(shape.at(2), 128);
    return shape.at(1);
  };
  EXPECT_EQ(blocks(65539, 37), 16384);
  EXPECT_EQ(blocks(65539, 65535), 16384);
  EXPECT_EQ(blocks(65539, 65536), 32768);
  EXPECT_EQ(blocks(65539, 131072), 65536);
  EXPECT_EQ(blocks(65539, 262144), 65539);
  EXPECT_EQ(blocks(8259, 33000), 8259);
}

TEST(Qwen4DynamicBatchingConfigTest, DflashReservationScalesWithConfiguredBlockSizeAndSnapshots) {
  Config config;
  config.model.dflash2.filename = "dflash2.onnx";
  config.engine.dynamic_batching.emplace();
  config.engine.dynamic_batching->block_size = 256;
  config.engine.dynamic_batching->max_batch_size = 1;
  config.engine.dynamic_batching->dflash2_max_snapshots = 1;
  config.engine.dynamic_batching->num_blocks = 1037;

  // At block_size=256 with 1 slot + 1 snapshot, DFlash2 reserves 13 target-equivalent blocks, leaving 1024 blocks (256K).
  EXPECT_EQ(ResolveQwen4DflashReservedBlocks(config, 256, 1), 13u);
  // Halving block_size to 128 halves the target bytes per block, so the same drafter buffers reserve 25 blocks (~double).
  EXPECT_EQ(ResolveQwen4DflashReservedBlocks(config, 128, 1), 25u);

  EXPECT_TRUE(ApplyQwen4DynamicBatchingConfig(config));
  EXPECT_EQ(config.model.context_length, 262144);
  EXPECT_EQ(config.model.qwen4_graph.kv_capacity, 262144 + kQwen4GraphIdMaxRows);
  EXPECT_EQ(config.search.max_length, 262144);
  EXPECT_EQ(NormalizeQwen4ContextTier(std::to_string(config.model.context_length)), "256k");

  // Disabling snapshots reserves only the active drafter ring.
  Config no_snapshots;
  no_snapshots.model.dflash2.filename = "dflash2.onnx";
  no_snapshots.engine.dynamic_batching.emplace();
  no_snapshots.engine.dynamic_batching->dflash2_max_snapshots = 0;
  EXPECT_EQ(ResolveQwen4DflashReservedBlocks(no_snapshots, 256, 1), 7u);
  EXPECT_EQ(ResolveQwen4DflashReservedBlocks(no_snapshots, 128, 1), 13u);
}

TEST(Qwen4DynamicBatchingConfigTest, SingleSlotDynamicBatchingPreservesPrecedenceAfterReset) {
  ScopedEnvironmentVariable env_batch{"ORT_QWEN4_MAX_BATCH_SIZE", std::string{"4"}};
  Config config;
  config.model.qwen4_graph.max_batch_size = 4;
  config.search.batch_size = 4;
  config.engine.dynamic_batching.emplace();
  config.engine.dynamic_batching->max_batch_size = 1;
  config.engine.dynamic_batching->block_size = 256;
  config.engine.dynamic_batching->num_blocks = 128;

  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 1u);
  EXPECT_TRUE(ApplyQwen4DynamicBatchingConfig(config));
  EXPECT_FALSE(config.engine.dynamic_batching.has_value());
  // Even after dynamic_batching is cleared for the static Engine path, its single-slot choice overrides
  // qwen4_graph.max_batch_size, search.batch_size, and ORT_QWEN4_MAX_BATCH_SIZE.
  EXPECT_EQ(ResolveQwen4MaxBatchSize(config), 1u);
}

TEST(Qwen4DynamicBatchingConfigTest, RejectsTargetCapacityOverflowingIntRange) {
  Config config;
  config.engine.dynamic_batching.emplace();
  config.engine.dynamic_batching->max_batch_size = 1;
  config.engine.dynamic_batching->block_size = 256;
  // 8,388,608 * 256 = 2,147,483,648 > INT_MAX - kQwen4GraphIdMaxRows.
  config.engine.dynamic_batching->num_blocks = 8388608;
  EXPECT_THROW(ApplyQwen4DynamicBatchingConfig(config), std::runtime_error);
}

TEST(Qwen4DynamicBatchingConfigTest, MaxScheduledTokensSuppliesUnsetChunkAndCapsLargeChunkOnSmallBudgets) {
  // Explicit model.qwen4_graph.prefill.chunk is preserved when search.chunk_size is absent and the step budget exceeds
  // 2048 tokens.
  Config explicit_chunk;
  explicit_chunk.model.qwen4_graph.prefill.enabled = true;
  explicit_chunk.model.qwen4_graph.prefill.chunk = 8192;
  explicit_chunk.engine.dynamic_batching.emplace();
  explicit_chunk.engine.dynamic_batching->max_batch_size = 2;
  explicit_chunk.engine.dynamic_batching->max_scheduled_tokens = 4096;
  EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(explicit_chunk));
  EXPECT_EQ(explicit_chunk.model.qwen4_graph.prefill.chunk, 8192);

  // A step budget of at most 2048 tokens (the 16 GB GPU runtime profiles) caps a larger explicit prefill chunk.
  Config capped_chunk;
  capped_chunk.model.qwen4_graph.prefill.enabled = true;
  capped_chunk.model.qwen4_graph.prefill.chunk = 8192;
  capped_chunk.engine.dynamic_batching.emplace();
  capped_chunk.engine.dynamic_batching->max_batch_size = 2;
  capped_chunk.engine.dynamic_batching->max_scheduled_tokens = 2048;
  EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(capped_chunk));
  EXPECT_EQ(capped_chunk.model.qwen4_graph.prefill.chunk, 2048);

  // A smaller explicit chunk stays below a small step budget.
  Config small_chunk;
  small_chunk.model.qwen4_graph.prefill.enabled = true;
  small_chunk.model.qwen4_graph.prefill.chunk = 1024;
  small_chunk.engine.dynamic_batching.emplace();
  small_chunk.engine.dynamic_batching->max_batch_size = 2;
  small_chunk.engine.dynamic_batching->max_scheduled_tokens = 2048;
  EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(small_chunk));
  EXPECT_EQ(small_chunk.model.qwen4_graph.prefill.chunk, 1024);

  // When prefill.chunk is unset (0), max_scheduled_tokens supplies the prefill chunk.
  Config unset_chunk;
  unset_chunk.model.qwen4_graph.prefill.enabled = true;
  unset_chunk.model.qwen4_graph.prefill.chunk = 0;
  unset_chunk.engine.dynamic_batching.emplace();
  unset_chunk.engine.dynamic_batching->max_batch_size = 2;
  unset_chunk.engine.dynamic_batching->max_scheduled_tokens = 2048;
  EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(unset_chunk));
  EXPECT_EQ(unset_chunk.model.qwen4_graph.prefill.chunk, 2048);

  // Explicit search.chunk_size overrides prefill.chunk and is then cleared.
  Config search_override;
  search_override.model.qwen4_graph.prefill.enabled = true;
  search_override.model.qwen4_graph.prefill.chunk = 8192;
  search_override.search.chunk_size = 4096;
  search_override.engine.dynamic_batching.emplace();
  search_override.engine.dynamic_batching->max_batch_size = 1;
  search_override.engine.dynamic_batching->max_scheduled_tokens = 2048;
  EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(search_override));
  EXPECT_EQ(search_override.model.qwen4_graph.prefill.chunk, 4096);
  EXPECT_FALSE(search_override.search.chunk_size.has_value());

  // Decode-graph prefill (prefill.enabled=false) requires an even chunk and must retain an explicit even prefill.chunk
  // even when max_scheduled_tokens <= 2048 is odd or smaller.
  for (const size_t scheduled : {size_t{1023}, size_t{1024}}) {
    Config decode_prefill;
    decode_prefill.model.qwen4_graph.prefill.enabled = false;
    decode_prefill.model.qwen4_graph.prefill.chunk = 2048;
    decode_prefill.engine.dynamic_batching.emplace();
    decode_prefill.engine.dynamic_batching->max_batch_size = 1;
    decode_prefill.engine.dynamic_batching->max_scheduled_tokens = scheduled;
    EXPECT_FALSE(ApplyQwen4DynamicBatchingConfig(decode_prefill)) << scheduled;
    EXPECT_EQ(decode_prefill.model.qwen4_graph.prefill.chunk, 2048) << scheduled;
  }

  // A negative prefill.chunk must still be rejected by ValidateQwen4PrefillChunkShape rather than wrapping to size_t
  // and being silently capped to max_scheduled_tokens.
  Config negative_chunk;
  negative_chunk.model.qwen4_graph.prefill.enabled = true;
  negative_chunk.model.qwen4_graph.prefill.chunk = -2;
  negative_chunk.engine.dynamic_batching.emplace();
  negative_chunk.engine.dynamic_batching->max_batch_size = 2;
  negative_chunk.engine.dynamic_batching->max_scheduled_tokens = 2048;
  EXPECT_THROW(ApplyQwen4DynamicBatchingConfig(negative_chunk), std::runtime_error);
}

TEST(Qwen4CacheShapeTest, IgnoresInputsThatDoNotDependOnTheCapacity) {
  const std::vector<Qwen4CacheInput> inputs = {
      {"hidden_states", {-1, 1, 2048}},
      {"attention_mask", {-1, 5}},
      {"key", {-1, 7}},  // not a cache input
      {"past_key_values.0.conv_state", {-1, 6144, 4}},
      {"past_key_values.0.recurrent_state", {-1, 32, 128, 128}},
      {"past_key_values.0.index_buffer", {-1, 7, 128}},
      {"past_key_values.0.index_lengths", {-1, 2}},
  };
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(inputs, 33028, "target"));
}

TEST(Qwen4MoeOffloadTest, ParsesTheModeAndBudgetEntries) {
  const auto parse = [](const std::vector<Config::NamedString>& entries) {
    return ParseQwen4MoeOffloadSettings(entries);
  };

  auto settings = parse({});
  EXPECT_FALSE(settings.enabled);
  EXPECT_FALSE(settings.constrained);
  EXPECT_EQ(settings.reserve_device_bytes, 6442450944ULL);
  EXPECT_FALSE(parse({{"session.moe.offload.mode", "disabled"}}).enabled);

  // "auto" offloads only when the experts do not fit; the other modes always offload.
  settings = parse({{"session.moe.offload.mode", "auto"}});
  EXPECT_TRUE(settings.enabled);
  EXPECT_FALSE(settings.constrained);
  for (const char* mode : {"required", "1", "on"}) {
    settings = parse({{"session.moe.offload.mode", mode}});
    EXPECT_TRUE(settings.enabled) << mode;
    EXPECT_TRUE(settings.constrained) << mode;
  }

  // Budgets do not enable offload without a mode. "auto" and 0 are not budgets to adapt.
  settings = parse({{"session.moe.offload.device_expert_bytes", "21474836480"}});
  EXPECT_FALSE(settings.enabled);
  EXPECT_FALSE(settings.constrained);
  EXPECT_TRUE(settings.has_device_expert_bytes);
  EXPECT_EQ(settings.device_expert_bytes, 21474836480ULL);
  for (const char* unset : {"auto", "0"}) {
    settings = parse({{"session.moe.offload.device_expert_bytes", unset}});
    EXPECT_FALSE(settings.enabled) << unset;
    EXPECT_FALSE(settings.has_device_expert_bytes) << unset;
  }
  settings = parse({{"session.moe.offload.device_expert_bytes", "not-a-number"}});
  EXPECT_FALSE(settings.constrained);
  EXPECT_FALSE(settings.has_device_expert_bytes);

  EXPECT_FALSE(parse({{"session.moe.offload.source_root", ""}}).has_source_root);
  EXPECT_TRUE(parse({{"session.moe.offload.source_root", "/models/pkg"}}).has_source_root);

  settings = parse({{"session.moe.offload.reserve_device_bytes", "1073741824"}});
  EXPECT_TRUE(settings.has_reserve_device_bytes);
  EXPECT_EQ(settings.reserve_device_bytes, 1073741824ULL);
  EXPECT_FALSE(parse({{"session.moe.offload.reserve_device_bytes", "auto"}}).has_reserve_device_bytes);
}

TEST(Qwen4MoeOffloadTest, ASixtyFourKTargetTakesTheMatchingHeadGraphForTheConfigAndTheSession) {
  const auto has_both = [](const std::string& file) { return file == "mtp.onnx" || file == "mtp_64k.onnx"; };
  const auto has_default_only = [](const std::string& file) { return file == "mtp.onnx"; };
  const auto tier_of = [](const char* target) { return Qwen4ContextTierForTarget(target); };

  // A tier-named decoder without a context request: the head that is created follows the target's tier.
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", tier_of("model_64k.onnx"), has_both), "mtp_64k.onnx");
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", tier_of("target/model_s4_64k.onnx"), has_both), "mtp_64k.onnx");
  // Nothing to switch to, another tier, no tier, or a head the package or the context request already chose.
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", tier_of("model_64k.onnx"), has_default_only), "mtp.onnx");
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", tier_of("model_8k.onnx"), has_both), "mtp.onnx");
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", tier_of("model.onnx"), has_both), "mtp.onnx");
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp_64k.onnx", tier_of("model_64k.onnx"), has_both), "mtp_64k.onnx");
  EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp/head_r2.onnx", tier_of("model_64k.onnx"), has_both), "mtp/head_r2.onnx");
}

TEST(Qwen4MoeOffloadTest, ContextTierFollowsTheTargetFileName) {
  const auto two_fifty_six = Qwen4ContextTierForTarget("model_256k.onnx");
  ASSERT_TRUE(two_fifty_six.has_value());
  EXPECT_EQ(two_fifty_six->name, "256k");
  EXPECT_EQ(two_fifty_six->kv_capacity, 262152);

  const auto tier = Qwen4ContextTierForTarget("model_128k.onnx");
  ASSERT_TRUE(tier.has_value());
  EXPECT_EQ(tier->name, "128k");
  EXPECT_EQ(tier->kv_capacity, 133128);

  const auto sixty_four = Qwen4ContextTierForTarget("target/model_s4_64k.onnx");
  ASSERT_TRUE(sixty_four.has_value());
  EXPECT_EQ(sixty_four->name, "64k");
  EXPECT_EQ(sixty_four->kv_capacity, 65800);

  const auto eight = Qwen4ContextTierForTarget("model_8k.onnx");
  ASSERT_TRUE(eight.has_value());
  EXPECT_EQ(eight->kv_capacity, 8456);

  const auto two = Qwen4ContextTierForTarget("model_2k.onnx");
  ASSERT_TRUE(two.has_value());
  EXPECT_EQ(two->kv_capacity, 2312);

  const auto sixteen = Qwen4ContextTierForTarget("target/model_s4_16k.onnx");
  ASSERT_TRUE(sixteen.has_value());
  EXPECT_EQ(sixteen->name, "16k");
  EXPECT_EQ(sixteen->kv_capacity, 16648);

  const auto thirty_two = Qwen4ContextTierForTarget("model_32k.onnx");
  ASSERT_TRUE(thirty_two.has_value());
  EXPECT_EQ(thirty_two->name, "32k");
  EXPECT_EQ(thirty_two->kv_capacity, 33032);

  // The tier table includes padding; the shared context rule subtracts the reserved tail. Execution applies that rule
  // to the loaded graph's actual capacity, not to this estimate.
  const std::pair<const char*, int> context_lengths[] = {
      {"model_1m.onnx", 1048576}, {"model_512k.onnx", 524288}, {"model_256k.onnx", 262144}, {"model_128k.onnx", 133120}, {"model_64k.onnx", 65792}, {"model_32k.onnx", 33024}, {"model_16k.onnx", 16640}, {"model_8k.onnx", 8448}, {"model_2k.onnx", 2304}};
  for (const auto& [file, context_length] : context_lengths) {
    const auto of_file = Qwen4ContextTierForTarget(file);
    ASSERT_TRUE(of_file.has_value()) << file;
    const Qwen4GraphContext context = SyncQwen4GraphContext(of_file->kv_capacity, 0, /*context_requested=*/true);
    EXPECT_EQ(context.kv_capacity, of_file->kv_capacity) << file;
    EXPECT_EQ(context.context_length, context_length) << file;
  }

  // Any other file has no tier: its budget capacity is resolved by ResolveQwen4TargetBudget from declared ONNX cache
  // shapes or configured kv_capacity. "model_32k" must not be read as "2k" or "128k" as "8k".
  for (const char* other : {"model.onnx", "model_s4.onnx", "model_dynamic_ctx.onnx", "model_132k.onnx", "model_2kextra.onnx"}) {
    EXPECT_FALSE(Qwen4ContextTierForTarget(other).has_value()) << other;
  }
}

TEST(Qwen4MoeOffloadTest, PreSessionTargetBudgetUsesRequestedTierOnlyForConfirmedSymbolicGraphs) {
  const auto dir = MakeScratchDir("onnx_cache_inputs");
  const std::string fixed_32k_bytes = OnnxCacheModelBytes(
      {{"past_position_ids", {-1, 33032}},
       {"past_key_values.0.conv_state", {-1, 6144, 4}},
       {"past_key_values.3.key", {-1, 2, 33032, 256}},
       {"past_key_values.3.index_key", {-1, 8259, 128}}},
      size_t{1} << 20);
  const std::string symbolic_bytes = OnnxCacheModelBytes(
      {{"past_position_ids", {-1, -1}},
       {"past_key_values.0.conv_state", {-1, 6144, 4}},
       {"past_key_values.3.key", {-1, 2, -2, 256}},
       {"past_key_values.3.index_key", {-1, -1, 128}}},
      size_t{1} << 20);

  const auto fixed_file = WriteFile(dir / "fixed_model.onnx", fixed_32k_bytes);
  const auto symbolic_file = WriteFile(dir / "symbolic_model.onnx", symbolic_bytes);

  const auto fixed_inputs = ReadQwen4OnnxCacheInputs(fixed_file);
  ASSERT_TRUE(fixed_inputs.has_value());
  EXPECT_EQ(ResolveQwen4GraphKvCapacity(*fixed_inputs), 33032);
  EXPECT_FALSE(HasQwen4SymbolicKvCapacity(*fixed_inputs));

  const auto symbolic_inputs = ReadQwen4OnnxCacheInputs(symbolic_file);
  ASSERT_TRUE(symbolic_inputs.has_value());
  EXPECT_EQ(ResolveQwen4GraphKvCapacity(*symbolic_inputs), 0);
  EXPECT_TRUE(HasQwen4SymbolicKvCapacity(*symbolic_inputs));

  // In-memory ONNX bytes produce the same cache inputs without file I/O.
  const auto memory_inputs = ReadQwen4OnnxCacheInputs(std::span<const std::byte>{
      reinterpret_cast<const std::byte*>(symbolic_bytes.data()), symbolic_bytes.size()});
  ASSERT_TRUE(memory_inputs.has_value());
  EXPECT_TRUE(HasQwen4SymbolicKvCapacity(*memory_inputs));
  EXPECT_FALSE(ReadQwen4OnnxCacheInputs(std::span<const std::byte>{}).has_value());
  EXPECT_FALSE(ReadQwen4OnnxCacheInputs(dir / "missing.onnx").has_value());
  EXPECT_FALSE(ReadQwen4OnnxCacheInputs(WriteFile(dir / "invalid.ort", "not a protobuf")).has_value());

  // Non-KV cache inputs or static zero lengths never count as symbolic KV capacity.
  EXPECT_FALSE(HasQwen4SymbolicKvCapacity({}));
  EXPECT_FALSE(HasQwen4SymbolicKvCapacity({{"past_key_values.0.conv_state", {-1, 6144, 4}}}));
  EXPECT_FALSE(HasQwen4SymbolicKvCapacity({{"past_key_values.3.key", {-1, 2, 0, 256}}}));

  // Unified symbolic model.onnx adopts an explicit ORT_QWEN4_CONTEXT_LENGTH tier for pre-session budgeting.
  {
    const Qwen4TargetBudget budget_2k =
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, "2k", 33032, symbolic_inputs);
    ASSERT_TRUE(budget_2k.context_tier.has_value());
    EXPECT_EQ(budget_2k.context_tier->name, "2k");
    EXPECT_EQ(budget_2k.kv_capacity, 2312);

    const Qwen4TargetBudget budget_64k =
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, "64k", 33032, symbolic_inputs);
    ASSERT_TRUE(budget_64k.context_tier.has_value());
    EXPECT_EQ(budget_64k.context_tier->name, "64k");
    EXPECT_EQ(budget_64k.kv_capacity, 65800);
    EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", budget_64k.context_tier,
                                            [](const std::string& f) { return f == "mtp_64k.onnx"; }),
              "mtp_64k.onnx");

    // Without explicit ORT_QWEN4_CONTEXT_LENGTH (e.g. dynamic_batching.num_blocks), symbolic model.onnx keeps the
    // configured capacity.
    const Qwen4TargetBudget from_blocks =
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/false, "262144", 262152, symbolic_inputs);
    EXPECT_FALSE(from_blocks.context_tier.has_value());
    EXPECT_EQ(from_blocks.kv_capacity, 262152);
  }

  // Fixed-32K fallback (ORT_QWEN4_CONTEXT_LENGTH=2k or 64k falling back to static 32K model.onnx) must NOT budget for
  // the requested tier; it retains the graph's actual static 33032 capacity, and an unreadable non-protobuf fallback
  // retains configured_kv_capacity.
  for (const char* requested : {"2k", "64k", "256k"}) {
    const Qwen4TargetBudget fixed_fallback =
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, requested, 33028, fixed_inputs);
    EXPECT_FALSE(fixed_fallback.context_tier.has_value()) << requested;
    EXPECT_EQ(fixed_fallback.kv_capacity, 33032) << requested;
    EXPECT_EQ(SelectQwen4TierHeadR2Filename("mtp.onnx", fixed_fallback.context_tier,
                                            [](const std::string& f) { return f == "mtp_64k.onnx"; }),
              "mtp.onnx");

    const Qwen4TargetBudget unparsed_fallback =
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, requested, 33028, std::nullopt);
    EXPECT_FALSE(unparsed_fallback.context_tier.has_value()) << requested;
    EXPECT_EQ(unparsed_fallback.kv_capacity, 33028) << requested;
  }

  RemoveScratchDir(dir);
}

TEST(Qwen4MoeOffloadTest, RequestedLongContextTierMustFitTheSelectedGraphLimits) {
  const auto dir = MakeScratchDir("onnx_graph_limits");
  const std::string graph_256k = OnnxSymbolicModelWithLimitsBytes(262152, 262160);
  const std::string graph_1m = OnnxSymbolicModelWithLimitsBytes(1048584, 1048592);
  const auto file_256k = WriteFile(dir / "model.onnx", graph_256k);
  const auto file_1m = WriteFile(dir / "model_1m.onnx", graph_1m);

  const auto inputs_256k = ReadQwen4OnnxCacheInputs(file_256k);
  ASSERT_TRUE(inputs_256k.has_value());
  ASSERT_TRUE(HasQwen4SymbolicKvCapacity(*inputs_256k));
  const auto limits_256k = ReadQwen4OnnxGraphLimits(file_256k);
  ASSERT_TRUE(limits_256k.has_value());
  EXPECT_EQ(limits_256k->exported_kv_capacity, 262152);
  EXPECT_EQ(limits_256k->rotary_positions, 262160);
  const auto limits_1m = ReadQwen4OnnxGraphLimits(std::span<const std::byte>{
      reinterpret_cast<const std::byte*>(graph_1m.data()), graph_1m.size()});
  ASSERT_TRUE(limits_1m.has_value());
  EXPECT_EQ(limits_1m->exported_kv_capacity, 1048584);
  EXPECT_EQ(limits_1m->rotary_positions, 1048592);
  EXPECT_FALSE(ReadQwen4OnnxGraphLimits(dir / "missing.onnx").has_value());
  EXPECT_FALSE(ReadQwen4OnnxGraphLimits(WriteFile(dir / "invalid.ort", "not a protobuf")).has_value());
  const auto undeclared = ReadQwen4OnnxGraphLimits(WriteFile(
      dir / "undeclared.onnx", OnnxCacheModelBytes({{"past_key_values.3.key", {-1, 2, -1, 256}}})));
  ASSERT_TRUE(undeclared.has_value());
  EXPECT_EQ(undeclared->exported_kv_capacity, 0);
  EXPECT_EQ(undeclared->rotary_positions, 0);

  // The 256K symbolic model.onnx serves every tier up to 256K.
  for (const char* requested : {"128k", "256k", "262144"}) {
    const Qwen4TargetBudget budget = ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, requested,
                                                              262152, inputs_256k, false, limits_256k);
    ASSERT_TRUE(budget.context_tier.has_value()) << requested;
  }

  // When model_1m.onnx is absent, 512k / 1m fall back to model.onnx, which must not be promoted beyond what it exports:
  // with its declared limits, and without them (a symbolic graph declaring no limits is a 256K export).
  for (const char* requested : {"512k", "1m", "1048576"}) {
    for (const auto& limits : {limits_256k, std::optional<Qwen4GraphLimits>{}}) {
      try {
        ResolveQwen4TargetBudget("model.onnx", /*explicit_context_env=*/true, requested, 262152, inputs_256k, false,
                                 limits);
        FAIL() << requested << " must not be served by the 256K graph";
      } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string{error.what()}.find("model.onnx"), std::string::npos) << error.what();
      }
    }
  }

  // A graph whose metadata claims a large capacity is still bounded by its rotary rows.
  const Qwen4GraphLimits short_rotary{1048584, 262160};
  EXPECT_THROW(ResolveQwen4TargetBudget("model.onnx", true, "1m", 262152, inputs_256k, false, short_rotary),
               std::runtime_error);

  // Renaming a legacy symbolic graph must not grant it long-context capacity.
  for (const char* renamed : {"model_512k.onnx", "model_1m.onnx"}) {
    for (const auto& limits : {undeclared, std::optional<Qwen4GraphLimits>{}}) {
      EXPECT_THROW(ResolveQwen4TargetBudget(renamed, true, "512k", 262152, inputs_256k, false, limits),
                   std::runtime_error);
      EXPECT_THROW(ResolveQwen4TargetBudget(renamed, false, "", 262152, inputs_256k, false, limits),
                   std::runtime_error);
    }
  }

  // model_1m.onnx serves 512k and 1m only with capacity evidence from the graph.
  const auto inputs_1m = ReadQwen4OnnxCacheInputs(file_1m);
  ASSERT_TRUE(inputs_1m.has_value());
  {
    const Qwen4TargetBudget budget_512k =
        ResolveQwen4TargetBudget("model_1m.onnx", true, "512k", 262152, inputs_1m, false, limits_1m);
    ASSERT_TRUE(budget_512k.context_tier.has_value());
    EXPECT_EQ(budget_512k.context_tier->name, "512k");
    EXPECT_EQ(budget_512k.kv_capacity, 524296);
    const Qwen4TargetBudget budget_1m =
        ResolveQwen4TargetBudget("model_1m.onnx", true, "1m", 262152, inputs_1m, false, limits_1m);
    ASSERT_TRUE(budget_1m.context_tier.has_value());
    EXPECT_EQ(budget_1m.context_tier->name, "1m");
    EXPECT_EQ(budget_1m.kv_capacity, 1048584);
  }

  RemoveScratchDir(dir);
}

TEST(Qwen4MoeOffloadTest, SessionEntriesAreEmptyUnlessOffloadIsEnabled) {
  EXPECT_TRUE(Qwen4MoeOffloadSessionEntries(Qwen4MoeOffloadSettings{}, "/models/pkg", 133128, true).empty());
}

TEST(Qwen4MoeOffloadTest, OffloadedTargetWarmupNeverCapturesOrReplaysACudaGraph) {
  for (const char* mode : {"required", "auto", "ON"}) {
    const auto settings = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", mode}});
    auto warmup = CreateQwen4OffloadWarmupRunOptions(settings);
    ASSERT_NE(warmup, nullptr) << mode;
    EXPECT_STREQ(Ort::api->GetRunConfigEntry(warmup.get(), "gpu_graph_id"), "-1");
    EXPECT_STREQ(Ort::api->GetRunConfigEntry(warmup.get(), Qwen4OrtRunEntry::kInWarmup), "1");
    EXPECT_STREQ(Ort::api->GetRunConfigEntry(warmup.get(), "disable_synchronize_execution_providers"), "1");
  }
}

TEST(Qwen4MoeOffloadTest, NonOffloadedTargetsKeepTheirConfiguredWarmupGraphIds) {
  EXPECT_EQ(CreateQwen4OffloadWarmupRunOptions(ParseQwen4MoeOffloadSettings({})), nullptr);
  for (const char* mode : {"disabled", "off", "0"}) {
    const auto settings = ParseQwen4MoeOffloadSettings(
        {{"session.moe.offload.mode", mode}, {"session.moe.offload.device_expert_bytes", "21474836480"}});
    EXPECT_EQ(CreateQwen4OffloadWarmupRunOptions(settings), nullptr) << mode;
  }
}

TEST(Qwen4MoeOffloadTest, OffloadedTargetDirectionsCaptureOnFirstWarmupUseEagerOnSubsequentWarmupsAndRestoreGraphIdOnLiveRuns) {
  static_cast<void>(GetOrtEnv());
  const auto settings = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"}});
  auto offload_warmup = CreateQwen4OffloadWarmupRunOptions(settings);
  ASSERT_NE(offload_warmup, nullptr);

  const std::string bank0_id = std::to_string(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, 0));
  const std::string bank1_id = std::to_string(Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, 8, 1));
  auto dir0_options = OrtRunOptions::Create();
  dir0_options->AddConfigEntry("gpu_graph_id", bank0_id.c_str());
  auto dir1_options = OrtRunOptions::Create();
  dir1_options->AddConfigEntry("gpu_graph_id", bank1_id.c_str());
  bool dir0_captured = false;
  bool dir1_captured = false;

  Qwen4OrtRunHints hints;
  hints.SetWarmup(true);

  // Direction 0's first warmup uses its own graph id (with ep.cuda.qmoe_in_warmup=1) so ORT captures the graph during warmup,
  // while leaving Direction 1 uncaptured.
  OrtRunOptions* first_dir0 =
      SelectQwen4TargetRunOptions(hints, dir0_options.get(), offload_warmup.get(), dir0_captured);
  EXPECT_EQ(first_dir0, dir0_options.get());
  EXPECT_TRUE(dir0_captured);
  EXPECT_FALSE(dir1_captured);
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(first_dir0, "gpu_graph_id"), bank0_id.c_str());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(first_dir0, Qwen4OrtRunEntry::kInWarmup), "1");

  // Subsequent warmups on Direction 0 switch to the eager offload warmup options (gpu_graph_id=-1).
  for (int rep = 0; rep < 3; ++rep) {
    OrtRunOptions* next_dir0 =
        SelectQwen4TargetRunOptions(hints, dir0_options.get(), offload_warmup.get(), dir0_captured);
    EXPECT_EQ(next_dir0, offload_warmup.get()) << rep;
    EXPECT_STREQ(Ort::api->GetRunConfigEntry(next_dir0, "gpu_graph_id"), "-1") << rep;
    EXPECT_STREQ(Ort::api->GetRunConfigEntry(next_dir0, Qwen4OrtRunEntry::kInWarmup), "1") << rep;
  }

  // Direction 1 independently uses its own graph id on its first warmup, then switches to gpu_graph_id=-1 on later warmups.
  OrtRunOptions* first_dir1 =
      SelectQwen4TargetRunOptions(hints, dir1_options.get(), offload_warmup.get(), dir1_captured);
  EXPECT_EQ(first_dir1, dir1_options.get());
  EXPECT_TRUE(dir1_captured);
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(first_dir1, "gpu_graph_id"), bank1_id.c_str());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(first_dir1, Qwen4OrtRunEntry::kInWarmup), "1");

  OrtRunOptions* next_dir1 =
      SelectQwen4TargetRunOptions(hints, dir1_options.get(), offload_warmup.get(), dir1_captured);
  EXPECT_EQ(next_dir1, offload_warmup.get());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(next_dir1, "gpu_graph_id"), "-1");
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(next_dir1, Qwen4OrtRunEntry::kInWarmup), "1");

  // Live runs restore each direction's normal graph id and stamp ep.cuda.qmoe_in_warmup=0.
  hints.SetWarmup(false);
  OrtRunOptions* live_dir0 =
      SelectQwen4TargetRunOptions(hints, dir0_options.get(), offload_warmup.get(), dir0_captured);
  EXPECT_EQ(live_dir0, dir0_options.get());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(live_dir0, "gpu_graph_id"), bank0_id.c_str());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(live_dir0, Qwen4OrtRunEntry::kInWarmup), "0");

  OrtRunOptions* live_dir1 =
      SelectQwen4TargetRunOptions(hints, dir1_options.get(), offload_warmup.get(), dir1_captured);
  EXPECT_EQ(live_dir1, dir1_options.get());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(live_dir1, "gpu_graph_id"), bank1_id.c_str());
  EXPECT_STREQ(Ort::api->GetRunConfigEntry(live_dir1, Qwen4OrtRunEntry::kInWarmup), "0");
}

TEST(Qwen4MoeOffloadTest, SessionEntriesDefaultTheSourceRootAndReserve) {
  const auto settings = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"}});
  EXPECT_EQ(Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 33032, false),
            (std::vector<Config::NamedString>{{"session.moe.offload.source_root", "/models/pkg"},
                                              {"session.moe.offload.reserve_device_bytes", "6442450944"}}));

  const auto configured = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                        {"session.moe.offload.source_root", "/elsewhere"},
                                                        {"session.moe.offload.reserve_device_bytes", "1073741824"}});
  EXPECT_TRUE(Qwen4MoeOffloadSessionEntries(configured, "/models/pkg", 33032, false).empty());
}

TEST(Qwen4MoeOffloadTest, AdaptiveBudgetMovesWithTheKvCapacity) {
  const auto settings = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                      {"session.moe.offload.source_root", "/models/pkg"},
                                                      {"session.moe.offload.device_expert_bytes", "21474836480"}});
  const auto budget = [&](const Qwen4MoeOffloadSettings& s, int kv_capacity, bool adaptive) {
    return Qwen4MoeOffloadSessionEntries(s, "/models/pkg", kv_capacity, adaptive);
  };
  const auto entries = [](const char* expert, const char* reserve) {
    return std::vector<Config::NamedString>{{"session.moe.offload.device_expert_bytes", expert},
                                            {"session.moe.offload.reserve_device_bytes", reserve}};
  };

  // 16 KiB of KV cache per token against the 33032-token reference: a longer context is paid for by the expert cache ...
  EXPECT_EQ(budget(settings, 133128, true), entries("19834863616", "8082423808"));
  EXPECT_EQ(budget(settings, 65800, true), entries("20937965568", "6979321856"));
  // ... and the memory a shorter one frees goes to it.
  EXPECT_EQ(budget(settings, 16648, true), entries("21743271936", "6174015488"));
  EXPECT_EQ(budget(settings, 8456, true), entries("21877489664", "6039797760"));
  EXPECT_EQ(budget(settings, 2312, true), entries("21978152960", "5939134464"));

  // Not adaptive, or at the reference capacity: only the missing reserve is defaulted.
  const std::vector<Config::NamedString> default_reserve{{"session.moe.offload.reserve_device_bytes", "6442450944"}};
  EXPECT_EQ(budget(settings, 133128, false), default_reserve);
  EXPECT_EQ(budget(settings, 33032, true), default_reserve);

  // Without an explicit expert budget only the reserve is adapted.
  const auto reserve_only = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                          {"session.moe.offload.source_root", "/models/pkg"}});
  EXPECT_EQ(budget(reserve_only, 133128, true),
            (std::vector<Config::NamedString>{{"session.moe.offload.reserve_device_bytes", "8082423808"}}));

  // The adaptation never takes the budgets below 1 GB (experts) and 2 GiB (reserve); a budget configured below them is not
  // lifted either (TheFloorsOnlyStopTheAdaptationAndNeverLiftABudget).
  const auto small_experts = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                           {"session.moe.offload.source_root", "/models/pkg"},
                                                           {"session.moe.offload.device_expert_bytes", "1500000000"}});
  EXPECT_EQ(budget(small_experts, 133128, true), entries("1000000000", "8082423808"));
  const auto small_reserve = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                           {"session.moe.offload.source_root", "/models/pkg"},
                                                           {"session.moe.offload.reserve_device_bytes", "2200000000"}});
  EXPECT_EQ(budget(small_reserve, 2312, true),
            (std::vector<Config::NamedString>{{"session.moe.offload.reserve_device_bytes", "2147483648"}}));
}

TEST(Qwen4MoeOffloadTest, ElasticKvOptOutPreservesExplicitBudgets) {
  // A 256K configuration with an explicit 7 GiB reserve and 13.5 GiB expert budget: disabling adaptive_context_budget
  // (ORT_QWEN4_ADAPTIVE_CTX_BUDGET=0) must leave both explicit budgets untouched even when elastic_kv=true.
  const auto explicit_256k =
      ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                    {"session.moe.offload.source_root", "/models/pkg"},
                                    {"session.moe.offload.device_expert_bytes", "14495514624"},
                                    {"session.moe.offload.reserve_device_bytes", "7516192768"}});
  EXPECT_TRUE(Qwen4MoeOffloadSessionEntries(explicit_256k, "/models/pkg", 262152, /*adaptive_context_budget=*/false,
                                            /*request_slots=*/1, /*elastic_kv=*/true)
                  .empty());

  // With adaptive_context_budget=true and elastic_kv=true, unmapped KV headroom is reclaimed down to the elastic reserve
  // floor and shifted into device_expert_bytes.
  const auto adapted = Qwen4MoeOffloadSessionEntries(explicit_256k, "/models/pkg", 262152,
                                                     /*adaptive_context_budget=*/true, /*request_slots=*/1,
                                                     /*elastic_kv=*/true);
  ASSERT_EQ(adapted.size(), 2u);
  EXPECT_EQ(adapted[0].first, "session.moe.offload.device_expert_bytes");
  EXPECT_GT(std::stoull(adapted[0].second), 14495514624ULL);
  EXPECT_EQ(adapted[1].first, "session.moe.offload.reserve_device_bytes");
  EXPECT_EQ(adapted[1].second, "2791728742");

  // With QSA KV streaming also active alongside elastic index_key, the reserve floor accounts for the fixed VRAM hot
  // cache and shared single-layer prefill stage above the 18K initial elastic KV floor.
  const auto elastic_stream = Qwen4MoeOffloadSessionEntries(explicit_256k, "/models/pkg", 262152,
                                                            /*adaptive_context_budget=*/true, /*request_slots=*/1,
                                                            /*elastic_kv=*/true, /*kv_hot_cache_tokens=*/16448,
                                                            /*streamed_qsa_layers=*/12, /*kv_elem_bytes=*/2);
  ASSERT_EQ(elastic_stream.size(), 2u);
  EXPECT_EQ(elastic_stream[1].first, "session.moe.offload.reserve_device_bytes");
  EXPECT_GT(std::stoull(elastic_stream[1].second), 2791728742ULL);
}

TEST(Qwen4MoeOffloadTest, StreamedKvHotCachePreservesExpertBudgetAtLongContext) {
  const ScopedEnvironmentVariable env_mode{"ORT_QWEN4_KV_STREAMING", std::nullopt};
  const ScopedEnvironmentVariable env_hot{"ORT_DSA_KV_HOT_CACHE_TOKENS", std::nullopt};
  const ScopedEnvironmentVariable env_res{"ORT_QWEN4_KV_RESIDENT", std::nullopt};
  const ScopedEnvironmentVariable env_layers{"ORT_QWEN4_KV_STREAM_LAYERS", std::nullopt};

  const auto settings = ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "required"},
                                                      {"session.moe.offload.source_root", "/models/pkg"},
                                                      {"session.moe.offload.device_expert_bytes", "10351538176"}});
  // Without elastic VMM KV, full-VRAM KV at 128K deducts ~1.51 GiB from device_expert_bytes, whereas streamed KV
  // (hot=16448, 12/12 INT8 layers) keeps only the fixed hot-block cache + index_key + 1-layer staging in VRAM
  // (unclamped delta_kv_bytes = (hot + idx_and_stage) - ref_vram_bytes, with no artificial prefill-chunk credit).
  const auto unstreamed_128k =
      Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 132104, true, 1, /*elastic_kv=*/false, 0);
  const auto streamed_128k =
      Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 132104, true, 1, /*elastic_kv=*/false, 16448, 12, 1);
  EXPECT_EQ(unstreamed_128k,
            (std::vector<Config::NamedString>{{"session.moe.offload.device_expert_bytes", "8728342528"},
                                              {"session.moe.offload.reserve_device_bytes", "8065646592"}}));
  // hot = 12 * 16448 * (1024 + 86) = 219,087,360; idx_and_stage = 132104 * 3072 = 405,823,488;
  // ref = 33032 * 16384 = 541,196,288 => delta = +83,714,560.
  EXPECT_EQ(streamed_128k,
            (std::vector<Config::NamedString>{{"session.moe.offload.device_expert_bytes", "10267823616"},
                                              {"session.moe.offload.reserve_device_bytes", "6526165504"}}));

  // Partial FP16 streaming (6/12 layers streamed, 6/12 layers full-VRAM FP16 at 128K):
  // hot = 6 * 16448 * (2048 + 86) = 210,600,192; unstreamed = 6 * 132104 * 2048 = 1,623,293,952;
  // idx_and_stage = 132104 * 4096 = 541,097,984; ref = 541,196,288 => delta = +1,833,795,840.
  const auto partial_fp16_128k =
      Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 132104, true, 1, /*elastic_kv=*/false, 16448, 6, 2);
  EXPECT_EQ(partial_fp16_128k,
            (std::vector<Config::NamedString>{{"session.moe.offload.device_expert_bytes", "8517742336"},
                                              {"session.moe.offload.reserve_device_bytes", "8276246784"}}));

  Config cfg;
  cfg.model.qwen4_graph.fold.enabled = true;
  cfg.model.qwen4_graph.mtp.enabled = true;
  cfg.model.qwen4_graph.prefill.enabled = true;
  // Elastic VMM, prefix caching, small/unresolved container memory (< 20 GiB) keep auto streaming off.
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 1, /*elastic_kv=*/true,
                                         /*prefix_cache_enabled=*/false, uint64_t{64} << 30),
            0);
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 1, /*elastic_kv=*/false,
                                         /*prefix_cache_enabled=*/true, uint64_t{64} << 30),
            0);
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 1, /*elastic_kv=*/false,
                                         /*prefix_cache_enabled=*/false, uint64_t{16} << 30),
            0);
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 1, /*elastic_kv=*/false,
                                         /*prefix_cache_enabled=*/false, uint64_t{64} << 30),
            32768);
  // Explicit session config overrides elastic/prefix-cache auto-off while still rejecting invalid capacities/batches.
  cfg.model.decoder.session_options.config_entries.emplace_back("ep.cuda.dsa_kv_hot_cache_tokens", "16448");
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 1, /*elastic_kv=*/true,
                                         /*prefix_cache_enabled=*/true, uint64_t{16} << 30),
            16448);
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 16448, 1, /*elastic_kv=*/true), 0);
  EXPECT_EQ(ResolveQwen4KvHotCacheTokens(cfg, settings, 132104, 2, /*elastic_kv=*/true), 0);

  // Cgroup-aware layer count selection and strict ORT_QWEN4_KV_STREAM_LAYERS validation.
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/1, uint64_t{64} << 30), 12);
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/2, uint64_t{30} << 30), 6);
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/1, uint64_t{30} << 30), 12);
  {
    const ScopedEnvironmentVariable valid_zero{"ORT_QWEN4_KV_STREAM_LAYERS", std::string{"0"}};
    EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, 1, uint64_t{64} << 30), 0);
  }
  {
    const ScopedEnvironmentVariable valid_six{"ORT_QWEN4_KV_STREAM_LAYERS", std::string{"6"}};
    EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, 1, uint64_t{64} << 30), 6);
  }
  for (const char* bad : {"12x", "all", "-1", "13"}) {
    const ScopedEnvironmentVariable invalid{"ORT_QWEN4_KV_STREAM_LAYERS", std::string{bad}};
    EXPECT_THROW(ResolveQwen4StreamedQsaLayers(132104, 16448, 1, uint64_t{64} << 30), std::invalid_argument) << bad;
  }

  // Dynamic QSA layer count (e.g. Qwen4 10 QSA layers) and RAM safety cap on package-configured stream layers:
  // 16 GiB RAM caps 128K FP16 layers to floor((16 GiB / 8) / 270.5 MiB) = 7; 30 GiB and 64 GiB allow all 10.
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/2, uint64_t{16} << 30,
                                          /*total_qsa_layers=*/10, /*configured_stream_layers=*/10),
            7);
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/2, uint64_t{30} << 30,
                                          /*total_qsa_layers=*/10, /*configured_stream_layers=*/10),
            10);
  EXPECT_EQ(ResolveQwen4StreamedQsaLayers(132104, 16448, /*kv_elem_bytes=*/2, uint64_t{64} << 30,
                                          /*total_qsa_layers=*/10, /*configured_stream_layers=*/12),
            10);
  // Full 10/10 streaming on a 10-QSA-layer model must not charge 2 phantom unstreamed layers:
  // hot = 10 * 16448 * (2048 + 86) = 351,000,320; unstreamed = 0; idx_and_stage = 132104 * 4096 = 541,097,984;
  // ref = 33032 * 16384 = 541,196,288 => delta = +350,902,016.
  const auto full_10layer_fp16_128k =
      Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 132104, true, 1, /*elastic_kv=*/false, 16448, 10, 2, 10);
  EXPECT_EQ(full_10layer_fp16_128k,
            (std::vector<Config::NamedString>{{"session.moe.offload.device_expert_bytes", "10000636160"},
                                              {"session.moe.offload.reserve_device_bytes", "6793352960"}}));

  // Dynamic-batching execution capacity governs budgeting when no explicit context env overrides a symbolic fallback.
  const std::vector<Qwen4CacheInput> sym_kv{{"past_key_values.3.key", {-1, 2, -1, 256}, 10}};
  const Qwen4TargetBudget dyn_budget =
      ResolveQwen4TargetBudget("model_64k.onnx", /*explicit_context_env=*/false, "", 262152, sym_kv,
                               /*has_dynamic_batching_kv=*/true);
  EXPECT_EQ(dyn_budget.kv_capacity, 262152);

  // Dtype-aware ONNX cache input parsing (INT8, FP16, BF16, and missing elem_type) across file and memory inputs.
  const auto dir = MakeScratchDir("onnx_cache_dtypes");
  const std::string dtype_bytes = OnnxCacheModelBytes(
      {{"past_key_values.0.key", {-1, 2, 65800, 256}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8},
       {"past_key_values.1.key", {-1, 2, 65800, 256}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16},
       {"past_key_values.2.key", {-1, 2, 65800, 256}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16},
       {"past_key_values.3.key", {-1, 2, 65800, 256}, -1}},
      size_t{64});
  const auto dtype_file = WriteFile(dir / "dtype_model.onnx", dtype_bytes);
  const auto from_file = ReadQwen4OnnxCacheInputs(dtype_file);
  const auto from_mem = ReadQwen4OnnxCacheInputs(std::span<const std::byte>{
      reinterpret_cast<const std::byte*>(dtype_bytes.data()), dtype_bytes.size()});
  ASSERT_TRUE(from_file.has_value());
  ASSERT_TRUE(from_mem.has_value());
  for (const auto& parsed : {*from_file, *from_mem}) {
    ASSERT_EQ(parsed.size(), 4u);
    EXPECT_EQ(parsed[0].elem_type, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
    EXPECT_EQ(parsed[1].elem_type, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    EXPECT_EQ(parsed[2].elem_type, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    EXPECT_EQ(parsed[3].elem_type, 0);
  }
}

TEST(Qwen4ElasticKvPolicyTest, NonOffloadSessionsKeepFullKvAllocation) {
  EXPECT_FALSE(ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/false, /*separate_prefill_sessions=*/false, 131080,
                                       /*supports_elastic_kv=*/true));
  EXPECT_FALSE(ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/true, /*separate_prefill_sessions=*/true, 131080,
                                       /*supports_elastic_kv=*/true));
  EXPECT_FALSE(ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/true, /*separate_prefill_sessions=*/false, 18432,
                                       /*supports_elastic_kv=*/true));
  EXPECT_FALSE(ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/true, /*separate_prefill_sessions=*/false, 131080,
                                       /*supports_elastic_kv=*/false));
  EXPECT_TRUE(ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/true, /*separate_prefill_sessions=*/false, 131080,
                                      /*supports_elastic_kv=*/true));
}

TEST(Qwen4SampledDraftProposalTest, RecoverableFailuresDropTheDraftsAndStateErrorsPropagate) {
  using SampledProposal = Config::Model::Dflash2::SampledProposal;
  std::vector<int32_t> tokens{99};
  std::vector<std::vector<int32_t>> indices{{99}};
  std::vector<std::vector<float>> probs{{1.0f}};
  std::string failure;
  int draws = 0;
  int lattice_walks = 0;
  Qwen4DecodeDevice::SampledDraftCallbacks callbacks;
  callbacks.verify_draft = [](std::span<const float>, int32_t token, std::span<const int32_t>, std::span<const float>) {
    return Qwen4DecodeDevice::SampledDraftVerification{token, true, false};
  };
  callbacks.sample_lattice = [&](size_t, std::span<const int32_t>, std::span<const float>, size_t,
                                 std::vector<int32_t>&, std::vector<std::vector<int32_t>>&,
                                 std::vector<std::vector<float>>&) { ++lattice_walks; };
  // The second draw of a proposal meets a distribution the Request cannot sample.
  callbacks.sample_distribution = [&](std::span<const int32_t> idx, std::span<const float>) -> int32_t {
    if (++draws == 2) throw Qwen4DraftProposalError{"non-finite draft distribution"};
    return idx[0];
  };
  std::vector<std::vector<TargetTokenSelection>> distributions(1, std::vector<TargetTokenSelection>(3));
  for (auto& dist : distributions[0]) {
    dist.indices = {12};
    dist.probs = {1.0f};
  }
  const std::vector<std::vector<int32_t>> no_drafts;
  const std::vector<std::vector<TargetTokenSelection>> no_distributions;
  const std::vector<Dflash2Lattice> no_lattices;
  const auto expect_dropped = [&](const char* fragment) {
    EXPECT_TRUE(tokens.empty());
    EXPECT_TRUE(indices.empty());
    EXPECT_TRUE(probs.empty());
    EXPECT_NE(failure.find(fragment), std::string::npos) << failure;
  };

  // A failure part way through drops every draft; the draw already taken stays consumed and is not replayed.
  EXPECT_FALSE(SampleQwen4DraftProposal(SampledProposal::Independent, 3, no_drafts, distributions, no_lattices, callbacks,
                                        tokens, indices, probs, failure));
  expect_dropped("non-finite");
  EXPECT_EQ(draws, 2);

  // An empty draft distribution is refused before any draw.
  draws = 0;
  distributions[0][1].indices.clear();
  distributions[0][1].probs.clear();
  EXPECT_FALSE(SampleQwen4DraftProposal(SampledProposal::Independent, 3, no_drafts, distributions, no_lattices, callbacks,
                                        tokens, indices, probs, failure));
  expect_dropped("step 1");
  EXPECT_EQ(draws, 0);

  // A lattice shorter than the verify window is refused before the walk.
  std::vector<Dflash2Lattice> lattices(1);
  lattices[0].top_k = 2;
  lattices[0].candidate_ids = {12, 13};
  lattices[0].scores = {4.0f, 0.0f, 0.0f, 4.0f};
  EXPECT_FALSE(SampleQwen4DraftProposal(SampledProposal::Lattice, 3, no_drafts, no_distributions, lattices, callbacks,
                                        tokens, indices, probs, failure));
  expect_dropped("lattice");
  EXPECT_EQ(lattice_walks, 0);

  // A short greedy path is dropped; a complete one is taken as is.
  std::vector<std::vector<int32_t>> drafts{{12, 13}};
  EXPECT_FALSE(SampleQwen4DraftProposal(SampledProposal::GreedyPath, 3, drafts, no_distributions, no_lattices, callbacks,
                                        tokens, indices, probs, failure));
  expect_dropped("greedy-path");
  drafts[0].push_back(14);
  EXPECT_TRUE(SampleQwen4DraftProposal(SampledProposal::GreedyPath, 3, drafts, no_distributions, no_lattices, callbacks,
                                       tokens, indices, probs, failure));
  EXPECT_EQ(tokens, (std::vector<int32_t>{12, 13, 14}));
  EXPECT_TRUE(failure.empty());

  // A Request that no longer runs a sampled turn is not a proposal failure.
  distributions[0][1].indices = {12};
  distributions[0][1].probs = {1.0f};
  callbacks.sample_distribution = [](std::span<const int32_t>, std::span<const float>) -> int32_t {
    throw std::logic_error("External draft distribution sampling requires an active sampled turn.");
  };
  EXPECT_THROW(SampleQwen4DraftProposal(SampledProposal::Independent, 3, no_drafts, distributions, no_lattices, callbacks,
                                        tokens, indices, probs, failure),
               std::logic_error);
}

TEST(Qwen4SampledDraftProposalTest, InvalidIndependentScoresProduceAnUnusableProposalNotAnIngestionFailure) {
  const std::array<int32_t, 2> candidates{12, 13};
  for (const auto& scores : std::vector<std::array<float, 2>>{
           {4.0f, std::numeric_limits<float>::quiet_NaN()},
           {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()},
           {std::numeric_limits<float>::infinity(), 0.0f}}) {
    const auto distribution = BlockDrafterIndependentDraftDistribution(
        candidates.data(), scores.data(), candidates.size(), 1.0f, 1.0f, 0.0f);
    EXPECT_TRUE(distribution.indices.empty());
    EXPECT_TRUE(distribution.probs.empty());
  }
}

TEST(Qwen4SampledDraftProposalTest, InvalidProbabilitiesAreRejectedBeforeDrawing) {
  const std::array<int32_t, 2> candidates{12, 13};
  std::mt19937 rng{42};
  const auto before = rng;
  for (const auto& probabilities : std::vector<std::array<float, 2>>{
           {0.0f, 0.0f}, {-1.0f, 2.0f}, {1.0f, std::numeric_limits<float>::quiet_NaN()}, {1.0f, std::numeric_limits<float>::infinity()}}) {
    EXPECT_THROW(SampleSparseToken(candidates, probabilities, rng), std::runtime_error);
    EXPECT_EQ(rng, before);
  }
}

TEST(Qwen4ActiveVerifyRowsTest, FeedbackUsesSelectedRowCountAndCommittedTokens) {
  // With a cap of 8, selecting 4 rows and accepting all 3 drafts commits 4 tokens (TokenCount() == 4 == selected_rows),
  // which triggers the +2 full-window growth allowance: 4 + margin(1) + 2 = 7.
  EXPECT_EQ(NextQwen4ActiveVerifyRows(/*committed_tokens=*/4, /*selected_rows=*/4, /*margin=*/1, /*floor_rows=*/2,
                                      /*verify_rows=*/8),
            7);
  // Accepting 2 of 3 drafts commits 3 tokens (< selected_rows 4): no +2 bonus, 3 + 1 = 4.
  EXPECT_EQ(NextQwen4ActiveVerifyRows(/*committed_tokens=*/3, /*selected_rows=*/4, /*margin=*/1, /*floor_rows=*/2,
                                      /*verify_rows=*/8),
            4);
  // Accepting 0 drafts commits 1 token: 1 + 1 = 2 (clamped to floor 2).
  EXPECT_EQ(NextQwen4ActiveVerifyRows(/*committed_tokens=*/1, /*selected_rows=*/4, /*margin=*/1, /*floor_rows=*/2,
                                      /*verify_rows=*/8),
            2);
  // Accepting all 7 drafts on an 8-row window clamps to verify_rows (8).
  EXPECT_EQ(NextQwen4ActiveVerifyRows(/*committed_tokens=*/8, /*selected_rows=*/8, /*margin=*/1, /*floor_rows=*/2,
                                      /*verify_rows=*/8),
            8);
}

namespace {

Qwen4ActiveVerifyRowsInputs FullGpuActiveRowsInputs() {
  Qwen4ActiveVerifyRowsInputs inputs;
  inputs.placement = Qwen4ExpertPlacement::kFullGpu;
  inputs.supports_rule_mode = true;
  inputs.selector_is_top16 = true;
  inputs.has_select_req = true;
  inputs.verify_rows = 8;
  inputs.configured_margin = 1;
  return inputs;
}

}  // namespace

TEST(Qwen4ActiveVerifyRowsTest, ASampledChainVerifiesTheDraftsThatItsDistributionsPromise) {
  const std::vector<float> certain{1.0f}, likely{0.8f, 0.2f}, open{0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
  const auto rows = [](const std::vector<std::vector<float>>& distributions, float row_cost) {
    return BestQwen4SampledChainRows(distributions, distributions.size(), row_cost);
  };
  EXPECT_EQ(rows({certain, certain, certain, certain}, 0.03f), 5);
  EXPECT_EQ(rows({certain, certain, open, open}, 0.05f), 4);
  EXPECT_EQ(rows({certain, certain, open, open}, 0.1f), 3);
  EXPECT_EQ(rows({open, certain, certain, certain}, 0.3f), 2);  // the first draft is always verified
  EXPECT_EQ(rows({likely, likely, likely, likely}, 0.0f), 5);
  EXPECT_GE(rows({likely, likely, likely, likely}, 0.05f), rows({likely, likely, likely, likely}, 0.2f));
  EXPECT_EQ(BestQwen4SampledChainRows({}, 4, 0.2f), 5);  // a greedy path has no distributions
  EXPECT_EQ(BestQwen4SampledChainRows({}, 0, 0.2f), 1);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, ResolvedPlacementChoosesTheDefaultRuleAndCost) {
  auto inputs = FullGpuActiveRowsInputs();
  // A package that configures offload but whose session resolved to the full GPU takes the full-GPU default.
  inputs.package_offload_enabled = true;
  auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_TRUE(policy.enabled);
  EXPECT_FALSE(policy.explicit_request);
  EXPECT_EQ(policy.rule, Qwen4DflashRule::kCalRate);
  EXPECT_EQ(policy.param_milli, kQwen4CalibratedFullGpuVerifyRowCostMilli);
  EXPECT_EQ(policy.floor_rows, 2);
  EXPECT_EQ(policy.margin, 0);  // the configured margin is an offload setting
  EXPECT_EQ(policy.initial_rows, 8);

  inputs.placement = Qwen4ExpertPlacement::kOffload;
  inputs.package_offload_enabled = false;
  policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_EQ(policy.rule, Qwen4DflashRule::kRawRate);
  EXPECT_EQ(policy.param_milli, kQwen4OffloadVerifyRowCostMilli);
  EXPECT_EQ(policy.margin, 1);

  // Without the rule-mode capability or with another top-k, the full GPU keeps raw_rate.
  inputs = FullGpuActiveRowsInputs();
  inputs.supports_rule_mode = false;
  policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_EQ(policy.rule, Qwen4DflashRule::kRawRate);
  EXPECT_EQ(policy.param_milli, kQwen4FullGpuVerifyRowCostMilli);
  inputs = FullGpuActiveRowsInputs();
  inputs.selector_is_top16 = false;
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).rule, Qwen4DflashRule::kRawRate);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, TheConfiguredRowCostReplacesTheDefaultAndTheEnvironmentReplacesIt) {
  auto inputs = FullGpuActiveRowsInputs();
  inputs.configured_cost = 0.045f;
  auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_FALSE(policy.explicit_request);  // a package setting must not fail a run that cannot trim
  EXPECT_EQ(policy.rule, Qwen4DflashRule::kCalRate);
  EXPECT_EQ(policy.param_milli, 45);
  inputs.row_cost = "0.06";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, 60);
  inputs.row_cost.clear();
  inputs.rule = "cal_curve";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, kQwen4DefaultCurveScaleMilli);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, ATreeTakesTheRowCostButNoChainRule) {
  Qwen4ActiveVerifyRowsInputs inputs;
  inputs.placement = Qwen4ExpertPlacement::kFullGpu;
  inputs.tree = true;
  inputs.verify_rows = 8;
  auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);  // needs nothing of the device selector
  EXPECT_TRUE(policy.enabled);
  EXPECT_EQ(policy.param_milli, kQwen4CalibratedFullGpuVerifyRowCostMilli);
  EXPECT_EQ(policy.floor_rows, 2);
  inputs.active_rows = "4";
  policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_EQ(policy.floor_rows, 4);
  EXPECT_EQ(policy.margin, 0);
  inputs.active_rows = "off";
  EXPECT_FALSE(ResolveQwen4ActiveVerifyRowsPolicy(inputs).enabled);
  inputs.active_rows.clear();
  inputs.dspine2 = true;
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, kQwen4Dspine2TreeVerifyRowCostMilli);
  inputs.placement = Qwen4ExpertPlacement::kOffload;
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, kQwen4OffloadVerifyRowCostMilli);
  inputs.rule = "cal_rate";
  EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, SingleGpuPlacementFollowsTheOffloadModeTheSessionWasCreatedWith) {
  const auto placement = [](const std::vector<Config::NamedString>& entries) {
    return ResolveQwen4SingleGpuExpertPlacement(ParseQwen4MoeOffloadSettings(entries));
  };
  EXPECT_EQ(placement({}), Qwen4ExpertPlacement::kFullGpu);
  EXPECT_EQ(placement({{"session.moe.offload.mode", "disabled"}}), Qwen4ExpertPlacement::kFullGpu);
  for (const char* mode : {"required", "1", "on"}) {
    EXPECT_EQ(placement({{"session.moe.offload.mode", mode}}), Qwen4ExpertPlacement::kOffload) << mode;
  }
  // "auto" keeps every expert on the GPU when they fit and offloads otherwise; the CUDA EP decides at session
  // creation and does not report which, so the placement stays unresolved. An explicit expert budget constrains it.
  EXPECT_EQ(placement({{"session.moe.offload.mode", "auto"}}), Qwen4ExpertPlacement::kAutoOffload);
  EXPECT_EQ(placement({{"session.moe.offload.mode", "auto"}, {"session.moe.offload.device_expert_bytes", "auto"}}),
            Qwen4ExpertPlacement::kAutoOffload);
  EXPECT_EQ(
      placement({{"session.moe.offload.mode", "auto"}, {"session.moe.offload.device_expert_bytes", "8589934592"}}),
      Qwen4ExpertPlacement::kOffload);
}

// Both outcomes of an unconstrained "auto" offload (every expert resident, or some offloaded) resolve to the same
// kAutoOffload placement, so neither may take the calibrated full-GPU default: the session keeps the package rule
// (raw_rate at the offload cost). A session known to keep every expert resident can request the full-GPU rule.
TEST(Qwen4ActiveVerifyRowsPolicyTest, AutoOffloadKeepsThePackageRuleForEitherOutcome) {
  for (const bool experts_fit : {true, false}) {
    SCOPED_TRACE(experts_fit ? "all experts resident" : "experts offloaded");
    auto inputs = FullGpuActiveRowsInputs();
    inputs.placement = ResolveQwen4SingleGpuExpertPlacement(
        ParseQwen4MoeOffloadSettings({{"session.moe.offload.mode", "auto"}}));
    inputs.package_offload_enabled = true;
    auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
    EXPECT_TRUE(policy.enabled);
    EXPECT_EQ(policy.rule, Qwen4DflashRule::kRawRate);
    EXPECT_EQ(policy.param_milli, kQwen4OffloadVerifyRowCostMilli);
    EXPECT_EQ(policy.margin, 1);
    inputs.rule = "cal_rate";
    inputs.row_cost = "0.03";
    policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
    EXPECT_EQ(policy.rule, Qwen4DflashRule::kCalRate);
    EXPECT_EQ(policy.param_milli, kQwen4CalibratedFullGpuVerifyRowCostMilli);
  }
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, PeerSplitAutoAndUnknownPlacementsKeepThePackageRule) {
  for (const auto placement : {Qwen4ExpertPlacement::kPeer, Qwen4ExpertPlacement::kSplit,
                               Qwen4ExpertPlacement::kAutoOffload, Qwen4ExpertPlacement::kUnknown}) {
    SCOPED_TRACE(Qwen4ExpertPlacementName(placement));
    auto inputs = FullGpuActiveRowsInputs();
    inputs.placement = placement;
    auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
    EXPECT_TRUE(policy.enabled);
    EXPECT_EQ(policy.rule, Qwen4DflashRule::kRawRate);
    EXPECT_EQ(policy.param_milli, kQwen4FullGpuVerifyRowCostMilli);
    EXPECT_EQ(policy.margin, 0);
    inputs.package_offload_enabled = true;
    policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
    EXPECT_EQ(policy.rule, Qwen4DflashRule::kRawRate);
    EXPECT_EQ(policy.param_milli, kQwen4OffloadVerifyRowCostMilli);
    EXPECT_EQ(policy.margin, 1);
    // An explicit rule still applies.
    inputs.rule = "cal_curve";
    policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
    EXPECT_EQ(policy.rule, Qwen4DflashRule::kCalCurve);
    EXPECT_EQ(policy.param_milli, kQwen4DefaultCurveScaleMilli);
  }
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, RejectsUnknownRulesAndRowFloors) {
  auto inputs = FullGpuActiveRowsInputs();
  for (const char* rule : {"cal-rate", "calrate", "raw", "1"}) {
    SCOPED_TRACE(rule);
    inputs.rule = rule;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  }
  inputs.rule = "AUTO";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).rule, Qwen4DflashRule::kCalRate);
  inputs.rule = "Raw_Rate";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).rule, Qwen4DflashRule::kRawRate);
  inputs.rule.clear();
  for (const char* rows : {"1", "8", "x", "4x", "-3", " 4"}) {
    SCOPED_TRACE(rows);
    inputs.active_rows = rows;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  }
  inputs.active_rows = "4";
  const auto fixed = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_TRUE(fixed.explicit_request);
  EXPECT_EQ(fixed.floor_rows, 4);
  EXPECT_EQ(fixed.margin, 2);
  EXPECT_EQ(fixed.initial_rows, 8);
  inputs.margin = "0";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).initial_rows, 4);
  inputs.margin = "-1";
  EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  inputs.margin = "99";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).margin, 8);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, OffRejectsRulesAndCostsItCannotApply) {
  auto inputs = FullGpuActiveRowsInputs();
  for (const char* off : {"0", "off", "FALSE"}) {
    SCOPED_TRACE(off);
    inputs.active_rows = off;
    EXPECT_FALSE(ResolveQwen4ActiveVerifyRowsPolicy(inputs).enabled);
    inputs.rule = "raw_rate";
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
    inputs.rule.clear();
    inputs.row_cost = "0.05";
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
    inputs.row_cost.clear();
  }
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, CostAndCurveScaleHaveSeparateValidatedUnits) {
  auto inputs = FullGpuActiveRowsInputs();
  inputs.row_cost = "0.001";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, 1);
  inputs.row_cost = "4.095";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, 4095);
  inputs.row_cost = "0.0656";
  EXPECT_EQ(ResolveQwen4ActiveVerifyRowsPolicy(inputs).param_milli, 66);
  // Zero and values that round to zero would select the device selector's built-in default, so they are rejected.
  for (const char* bad : {"0", "0.0", "0.0004", "-0.05", "4.1", "abc", "0.05x", "nan", "inf", "1e999"}) {
    SCOPED_TRACE(bad);
    inputs.row_cost = bad;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  }
  inputs.row_cost = "0.05";
  inputs.rule = "cal_curve";
  EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  inputs.row_cost.clear();
  inputs.curve_scale = "0.25";
  auto policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_EQ(policy.rule, Qwen4DflashRule::kCalCurve);
  EXPECT_EQ(policy.param_milli, 250);
  inputs.curve_scale = "0";
  EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  inputs.curve_scale = "1.5";
  for (const char* rule : {"", "raw_rate", "cal_rate"}) {
    SCOPED_TRACE(rule);
    inputs.rule = rule;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::invalid_argument);
  }
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, ExplicitCalibratedRulesRequireTheirSelector) {
  auto inputs = FullGpuActiveRowsInputs();
  for (const char* rule : {"cal_rate", "cal_curve"}) {
    SCOPED_TRACE(rule);
    inputs = FullGpuActiveRowsInputs();
    inputs.rule = rule;
    inputs.supports_rule_mode = false;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::runtime_error);
    inputs.supports_rule_mode = true;
    inputs.selector_is_top16 = false;
    EXPECT_THROW(ResolveQwen4ActiveVerifyRowsPolicy(inputs), std::runtime_error);
  }
  // raw_rate runs on any selector.
  inputs = FullGpuActiveRowsInputs();
  inputs.rule = "raw_rate";
  inputs.supports_rule_mode = false;
  inputs.selector_is_top16 = false;
  EXPECT_TRUE(ResolveQwen4ActiveVerifyRowsPolicy(inputs).enabled);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, AutomaticFullGpuTrimmingNeedsTheRequestSelector) {
  auto inputs = FullGpuActiveRowsInputs();
  inputs.has_select_req = false;
  const auto automatic = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_FALSE(automatic.enabled);
  EXPECT_FALSE(automatic.explicit_request);
  inputs.row_cost = "0.05";
  const auto requested = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  EXPECT_TRUE(requested.enabled);
  EXPECT_TRUE(requested.explicit_request);
  EXPECT_EQ(requested.param_milli, 50);
  // Offload trims without it.
  inputs = FullGpuActiveRowsInputs();
  inputs.has_select_req = false;
  inputs.placement = Qwen4ExpertPlacement::kOffload;
  EXPECT_TRUE(ResolveQwen4ActiveVerifyRowsPolicy(inputs).enabled);
}

TEST(Qwen4ActiveVerifyRowsPolicyTest, ExplicitRequestsAreTheSettingsThatMustRun) {
  Qwen4ActiveVerifyRowsInputs inputs;
  EXPECT_FALSE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
  inputs.active_rows = "auto";
  inputs.rule = "Auto";
  inputs.margin = "3";
  EXPECT_FALSE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
  inputs.active_rows = "off";
  EXPECT_FALSE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
  inputs.active_rows = "4";
  EXPECT_TRUE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
  inputs.active_rows.clear();
  inputs.rule = "raw_rate";
  EXPECT_TRUE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
  inputs.rule.clear();
  inputs.curve_scale = "1";
  EXPECT_TRUE(IsExplicitQwen4ActiveVerifyRowsRequest(inputs));
}

namespace {

using OffloadEntries = std::vector<Config::NamedString>;

constexpr const char* kMode = "session.moe.offload.mode";
constexpr const char* kRoot = "session.moe.offload.source_root";
constexpr const char* kExpert = "session.moe.offload.device_expert_bytes";
constexpr const char* kReserve = "session.moe.offload.reserve_device_bytes";

// What the target session gets for a decoder that configures `configured`, on a graph of `kv_capacity` positions that serves
// `request_slots` requests at a time.
OffloadEntries SessionEntries(const OffloadEntries& configured, int kv_capacity, bool adaptive, size_t request_slots = 1) {
  const auto settings = ParseQwen4MoeOffloadSettings(configured);
  return Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", kv_capacity, adaptive, request_slots);
}

bool HasEntry(const OffloadEntries& entries, const char* key) {
  return std::any_of(entries.begin(), entries.end(), [key](const Config::NamedString& e) { return e.first == key; });
}

// A decoder that offloads (mode=required) from the model folder, plus the entries in `more`: only the budgets are left
// to be defaulted.
OffloadEntries Required(const OffloadEntries& more = {}) {
  OffloadEntries entries{{kMode, "required"}, {kRoot, "/models/pkg"}};
  entries.insert(entries.end(), more.begin(), more.end());
  return entries;
}

// Text that is not a byte count for the runtime, which reads decimal digits and nothing else. std::stoull takes most
// of these: it skips white space, accepts a sign, and stops at the first character that is not a digit.
const std::vector<std::string>& NotByteCounts() {
  static const std::vector<std::string> values = {
      "not-a-number", "123abc", " 123", "123 ", "\t123", "-5", "+123", "", " ", "0x10", "1e9", "1.5", "1,000",
      "18446744073709551616",       // 2^64
      "999999999999999999999999"};  // far beyond 64 bits
  return values;
}

constexpr int kBudgetCapacities[] = {133128, 65800, 33032, 16648, 8456, 2312};

}  // namespace

TEST(Qwen4MoeOffloadTest, ByteCountsAreReadAsDecimalDigitsOnly) {
  for (const char* valid : {"0", "00", "7", "0001073741824", "9223372036854775808", "18446744073709551615"}) {
    const auto reserve = ParseQwen4MoeOffloadSettings({{kReserve, valid}});
    EXPECT_TRUE(reserve.has_reserve_device_bytes) << valid;
    EXPECT_FALSE(reserve.malformed_reserve_device_bytes) << valid;
    EXPECT_EQ(reserve.reserve_device_bytes, std::stoull(valid)) << valid;

    const auto expert = ParseQwen4MoeOffloadSettings({{kExpert, valid}});
    EXPECT_FALSE(expert.malformed_device_expert_bytes) << valid;
    // A count of 0 is a zero budget in any spelling, and not a request to offload by itself; every other count is an explicit
    // budget.
    const bool zero = std::stoull(valid) == 0;
    EXPECT_EQ(expert.has_device_expert_bytes, !zero) << valid;
    EXPECT_FALSE(expert.constrained) << valid;
    EXPECT_FALSE(expert.enabled) << valid;
  }

  for (const std::string& text : NotByteCounts()) {
    SCOPED_TRACE("'" + text + "'");
    const auto reserve = ParseQwen4MoeOffloadSettings({{kMode, "required"}, {kReserve, text}});
    EXPECT_TRUE(reserve.malformed_reserve_device_bytes);
    EXPECT_FALSE(reserve.has_reserve_device_bytes);
    EXPECT_EQ(reserve.reserve_device_bytes, 6442450944ULL);  // nothing is taken from the text

    const auto expert = ParseQwen4MoeOffloadSettings({{kMode, "required"}, {kExpert, text}});
    EXPECT_TRUE(expert.malformed_device_expert_bytes);
    EXPECT_FALSE(expert.has_device_expert_bytes);
    EXPECT_TRUE(expert.enabled);
    EXPECT_TRUE(expert.constrained);
    EXPECT_EQ(expert.device_expert_bytes, 0ULL);
  }

  // "auto" is the one word: it leaves the reserve to the default and the expert cache to the runtime.
  const auto auto_reserve = ParseQwen4MoeOffloadSettings({{kReserve, "auto"}});
  EXPECT_FALSE(auto_reserve.has_reserve_device_bytes);
  EXPECT_FALSE(auto_reserve.malformed_reserve_device_bytes);
  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kExpert, "auto"}}).malformed_device_expert_bytes);
}

TEST(Qwen4MoeOffloadTest, AMalformedReserveIsNeverReplacedWhetherOrNotTheBudgetAdapts) {
  // The reported case: required mode, a reserve that is not a number, the 128K graph, adaptive budgets. The reserve
  // became 8082423808, and the configuration error never reached the runtime.
  EXPECT_FALSE(HasEntry(SessionEntries({{kMode, "required"}, {kReserve, "not-a-number"}}, 133128, true), kReserve));

  const OffloadEntries only_root{{kRoot, "/models/pkg"}};
  for (const std::string& text : NotByteCounts()) {
    for (const int kv_capacity : kBudgetCapacities) {
      for (const bool adaptive : {true, false}) {
        SCOPED_TRACE("'" + text + "' kv_capacity=" + std::to_string(kv_capacity) + (adaptive ? " adaptive" : " fixed"));
        // Neither a default nor an adapted number: the entry stays as configured, and the other defaults are as ever.
        EXPECT_EQ(SessionEntries({{kMode, "required"}, {kReserve, text}}, kv_capacity, adaptive), only_root);
        // A valid expert budget next to it does not change that.
        const OffloadEntries more{{kExpert, "21474836480"}, {kReserve, text}};
        EXPECT_FALSE(HasEntry(SessionEntries(Required(more), kv_capacity, adaptive), kReserve));
      }
    }
  }
  EXPECT_EQ(SessionEntries(Required({{kExpert, "21474836480"}, {kReserve, "oops"}}), 133128, true),
            (OffloadEntries{{kExpert, "19834863616"}}));
}

TEST(Qwen4MoeOffloadTest, AMalformedExpertBudgetIsNeverReplacedWhetherOrNotTheBudgetAdapts) {
  const OffloadEntries adapted{{kRoot, "/models/pkg"}, {kReserve, "8082423808"}};
  const OffloadEntries defaulted{{kRoot, "/models/pkg"}, {kReserve, "6442450944"}};
  for (const std::string& text : NotByteCounts()) {
    for (const int kv_capacity : kBudgetCapacities) {
      for (const bool adaptive : {true, false}) {
        SCOPED_TRACE("'" + text + "' kv_capacity=" + std::to_string(kv_capacity) + (adaptive ? " adaptive" : " fixed"));
        const auto entries = SessionEntries({{kMode, "required"}, {kExpert, text}}, kv_capacity, adaptive);
        EXPECT_FALSE(HasEntry(entries, kExpert));
        // It is still a constrained offload, so the other entries are added.
        EXPECT_TRUE(HasEntry(entries, kRoot));
        EXPECT_TRUE(HasEntry(entries, kReserve));
      }
    }
    SCOPED_TRACE("'" + text + "'");
    // The reserve follows the context as ever.
    EXPECT_EQ(SessionEntries({{kMode, "required"}, {kExpert, text}}, 133128, true), adapted);
    EXPECT_EQ(SessionEntries({{kMode, "required"}, {kExpert, text}}, 133128, false), defaulted);
  }
}

TEST(Qwen4MoeOffloadTest, ValidByteCountsAdaptOrStayAsConfigured) {
  const auto reserve = [](const char* text, int kv_capacity, bool adaptive) {
    return SessionEntries(Required({{kReserve, text}}), kv_capacity, adaptive);
  };
  const auto only_reserve = [](const char* bytes) { return OffloadEntries{{kReserve, bytes}}; };

  // A valid reserve moves with the context when the budget adapts (1 GiB + 100096 positions of 16 KiB) ...
  EXPECT_EQ(reserve("1073741824", 133128, true), only_reserve("2713714688"));
  EXPECT_EQ(reserve("0001073741824", 133128, true), only_reserve("2713714688"));
  // ... a count of 0 is a valid reserve, and only grows by what the longer context costs. The 2 GiB floor stops the
  // shrinking, so a shorter context leaves a reserve that is configured below it as it is.
  EXPECT_EQ(reserve("0", 133128, true), only_reserve("1639972864"));
  EXPECT_EQ(reserve("1073741824", 8456, true), only_reserve("1073741824"));
  EXPECT_EQ(reserve("0", 8456, true), only_reserve("0"));
  // ... and the entry stays as configured when it does not, or when the capacity is the reference one.
  EXPECT_TRUE(reserve("1073741824", 133128, false).empty());
  EXPECT_TRUE(reserve("1073741824", 33032, true).empty());
  EXPECT_TRUE(reserve("0001073741824", 2312, false).empty());
  // "auto" takes the default, adapted like any other reserve.
  EXPECT_EQ(reserve("auto", 133128, true), only_reserve("8082423808"));
  EXPECT_EQ(reserve("auto", 133128, false), only_reserve("6442450944"));

  // An explicit expert budget is adapted as ever, in any spelling of the number.
  for (const char* expert : {"21474836480", "000021474836480"}) {
    const auto adapted = SessionEntries(Required({{kExpert, expert}, {kReserve, "6442450944"}}), 133128, true);
    EXPECT_EQ(adapted, (OffloadEntries{{kExpert, "19834863616"}, {kReserve, "8082423808"}})) << expert;
  }
}

TEST(Qwen4MoeOffloadTest, TheLastEntryOfAKeyIsTheOneThatCounts) {
  // The session options keep the last value of a key, so an earlier duplicate must neither hide a malformed value nor
  // stand in for it.
  const auto entries = [](const OffloadEntries& more, bool adaptive) {
    return SessionEntries(Required(more), 133128, adaptive);
  };
  for (const bool adaptive : {true, false}) {
    EXPECT_FALSE(HasEntry(entries({{kReserve, "1073741824"}, {kReserve, "oops"}}, adaptive), kReserve)) << adaptive;
    EXPECT_FALSE(HasEntry(entries({{kExpert, "21474836480"}, {kExpert, "123abc"}}, adaptive), kExpert)) << adaptive;
  }
  EXPECT_EQ(entries({{kReserve, "oops"}, {kReserve, "1073741824"}}, true), (OffloadEntries{{kReserve, "2713714688"}}));
  EXPECT_TRUE(entries({{kReserve, "oops"}, {kReserve, "1073741824"}}, false).empty());
  EXPECT_EQ(entries({{kExpert, "oops"}, {kExpert, "21474836480"}}, true),
            (OffloadEntries{{kExpert, "19834863616"}, {kReserve, "8082423808"}}));

  // The mode follows the same rule: the last one decides.
  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kMode, "required"}, {kMode, "disabled"}}).enabled);
  EXPECT_TRUE(ParseQwen4MoeOffloadSettings({{kMode, "disabled"}, {kMode, "required"}}).constrained);
}

TEST(Qwen4MoeOffloadTest, BudgetsUpToTheLargestCountAdaptWithoutWrappingAround) {
  // The runtime accepts budgets up to UINT64_MAX; read as signed numbers they would wrap around to the floors.
  const char* const largest = "18446744073709551615";
  const char* const two_pow_63 = "9223372036854775808";
  const auto reserve = [](const char* text, int kv_capacity) {
    return SessionEntries(Required({{kReserve, text}}), kv_capacity, true);
  };
  const auto only_reserve = [](const char* bytes) { return OffloadEntries{{kReserve, bytes}}; };
  EXPECT_EQ(reserve(largest, 133128), only_reserve(largest));  // saturates
  EXPECT_EQ(reserve(largest, 2312), only_reserve("18446744073206235135"));
  EXPECT_EQ(reserve(two_pow_63, 133128), only_reserve("9223372038494748672"));
  EXPECT_EQ(reserve(two_pow_63, 2312), only_reserve("9223372036351459328"));

  const auto expert = [](const char* text, int kv_capacity) {
    return SessionEntries(Required({{kExpert, text}, {kReserve, "6442450944"}}), kv_capacity, true);
  };
  EXPECT_EQ(expert(largest, 133128), (OffloadEntries{{kExpert, "18446744072069578751"}, {kReserve, "8082423808"}}));
  EXPECT_EQ(expert(largest, 2312), (OffloadEntries{{kExpert, largest}, {kReserve, "5939134464"}}));
}

TEST(Qwen4MoeOffloadTest, TheModeAndTheWordAutoAreReadWithoutRegardToCase) {
  // The runtime lower-cases the mode and "auto" before it compares them, so a decoder that spells them "Required" or "AUTO"
  // configures the same offload there and has to be treated the same way here.
  for (const char* mode : {"Required", "REQUIRED", "ON", "On"}) {
    const auto settings = ParseQwen4MoeOffloadSettings({{kMode, mode}});
    EXPECT_TRUE(settings.enabled) << mode;
    EXPECT_TRUE(settings.constrained) << mode;
  }
  for (const char* mode : {"Auto", "AUTO"}) {
    const auto settings = ParseQwen4MoeOffloadSettings({{kMode, mode}});
    EXPECT_TRUE(settings.enabled) << mode;
    EXPECT_FALSE(settings.constrained) << mode;
  }
  for (const char* mode : {"Disabled", "DISABLED", "OFF", "Off"}) {
    EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kMode, mode}}).enabled) << mode;
  }
  // A word that is not a mode at all offloads nothing here (the runtime refuses it when it creates the session).
  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kMode, "sometimes"}}).enabled);

  // "AUTO" is the word of both budgets, not a malformed count: the expert cache is left to the runtime, and the reserve takes
  // the default.
  const auto expert = ParseQwen4MoeOffloadSettings({{kExpert, "AUTO"}});
  EXPECT_FALSE(expert.enabled);
  EXPECT_FALSE(expert.has_device_expert_bytes);
  EXPECT_FALSE(expert.malformed_device_expert_bytes);
  const auto reserve = ParseQwen4MoeOffloadSettings({{kReserve, "Auto"}});
  EXPECT_FALSE(reserve.has_reserve_device_bytes);
  EXPECT_FALSE(reserve.malformed_reserve_device_bytes);
  EXPECT_EQ(SessionEntries(Required({{kReserve, "AUTO"}}), 133128, true), (OffloadEntries{{kReserve, "8082423808"}}));
  EXPECT_EQ(SessionEntries(Required({{kReserve, "AUTO"}}), 133128, false), (OffloadEntries{{kReserve, "6442450944"}}));
  EXPECT_EQ(SessionEntries(Required({{kExpert, "AUTO"}}), 133128, true), (OffloadEntries{{kReserve, "8082423808"}}));
}

TEST(Qwen4MoeOffloadTest, AnExplicitDisabledModeWinsOverTheBudgets) {
  // In mode disabled the runtime offloads nothing, whatever the budgets say, so the decoder must not be taken for an
  // offloading one (that would pick the S=4 graph and set budgets for experts that stay on the device).
  for (const char* mode : {"disabled", "0", "off", "Disabled", "OFF"}) {
    SCOPED_TRACE(mode);
    const auto settings =
        ParseQwen4MoeOffloadSettings({{kMode, mode}, {kExpert, "21474836480"}, {kReserve, "1073741824"}});
    EXPECT_FALSE(settings.enabled);
    EXPECT_FALSE(settings.constrained);
    EXPECT_TRUE(SessionEntries({{kMode, mode}, {kExpert, "21474836480"}}, 133128, true).empty());
    // The order of the entries does not matter, and neither does a budget that is not a byte count.
    EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kExpert, "21474836480"}, {kMode, mode}}).enabled);
    EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kMode, mode}, {kExpert, "oops"}}).constrained);
  }

  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kExpert, "21474836480"}}).constrained);
  EXPECT_TRUE(ParseQwen4MoeOffloadSettings({{kMode, "auto"}, {kExpert, "21474836480"}}).constrained);
  EXPECT_TRUE(ParseQwen4MoeOffloadSettings({{kMode, "required"}, {kExpert, "21474836480"}}).constrained);
  // The last mode is the one that counts.
  EXPECT_TRUE(ParseQwen4MoeOffloadSettings({{kMode, "disabled"}, {kMode, "required"}}).constrained);
  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kMode, "required"}, {kMode, "disabled"}, {kExpert, "1"}}).enabled);
}

TEST(Qwen4MoeOffloadTest, OffloadDecisionsAgreeWithTheFinalNativeSessionOptions) {
  const auto model = LoadDummyDecoderModel();
  struct Case {
    const char* mode;
    bool enabled;
  };
  const Case cases[] = {{nullptr, false}, {"disabled", false}, {"off", false}, {"0", false}, {"OFF", false}, {"", false}, {"sometimes", false}, {"required", true}, {"auto", true}, {"ON", true}};
  for (const auto& [mode, enabled] : cases) {
    SCOPED_TRACE(mode ? mode : "<missing mode>");
    Config::SessionOptions configured;
    configured.config_entries = {{kExpert, "21474836480"}, {kReserve, "6442450944"}};
    if (mode != nullptr) configured.config_entries.emplace_back(kMode, mode);
    auto options = OrtSessionOptions::Create();
    model->CreateSessionOptionsFromConfig(configured, *options, false, false, false, false);
    const auto settings = ParseQwen4MoeOffloadSettings(configured.config_entries);
    for (const auto& [key, value] : Qwen4MoeOffloadSessionEntries(settings, "/models/pkg", 133128, true)) {
      options->AddConfigEntry(key.c_str(), value.c_str());
    }
    const auto read = [&options](const char* key) {
      size_t size = 0;
      Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options.get(), key, nullptr, &size));
      std::string value(size, '\0');
      Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options.get(), key, value.data(), &size));
      if (!value.empty() && value.back() == '\0') value.pop_back();
      return value;
    };
    EXPECT_EQ(options->HasConfigEntry(kMode), mode != nullptr);
    if (mode != nullptr) EXPECT_EQ(read(kMode), mode);
    EXPECT_EQ(settings.enabled, enabled);
    EXPECT_EQ(settings.constrained, enabled);
    EXPECT_EQ(read(kExpert), enabled ? "19834863616" : "21474836480");
    EXPECT_EQ(read(kReserve), enabled ? "8082423808" : "6442450944");
    EXPECT_EQ(options->HasConfigEntry(kRoot), enabled);
    EXPECT_EQ(CreateQwen4OffloadWarmupRunOptions(settings) != nullptr, enabled);
    EXPECT_EQ(SelectQwen4OffloadTargetGraph("model.onnx", settings, "", "", false, 1,
                                            [](const std::string& file) { return file == "model_s4.onnx"; }),
              enabled ? "model_s4.onnx" : "model.onnx");
  }
}

TEST(Qwen4MoeOffloadTest, AZeroExpertBudgetIsAZeroBudgetThatIsNeverAdapted) {
  // For the runtime a count of 0 is a zero budget (raised to the fixed tables in mode required, refused otherwise), not
  // "auto": it is no request to offload on its own, and there is no entry here to adapt: it stays as configured.
  EXPECT_FALSE(ParseQwen4MoeOffloadSettings({{kExpert, "0"}}).enabled);
  EXPECT_TRUE(SessionEntries({{kExpert, "0"}}, 133128, true).empty());
  const OffloadEntries zero{{kExpert, "0"}};
  for (const int kv_capacity : kBudgetCapacities) {
    for (const bool adaptive : {true, false}) {
      EXPECT_FALSE(HasEntry(SessionEntries(Required(zero), kv_capacity, adaptive), kExpert))
          << kv_capacity << (adaptive ? " adaptive" : " fixed");
    }
  }
  // The reserve still follows the context.
  EXPECT_EQ(SessionEntries(Required(zero), 133128, true), (OffloadEntries{{kReserve, "8082423808"}}));
  EXPECT_EQ(SessionEntries(Required(zero), 133128, false), (OffloadEntries{{kReserve, "6442450944"}}));
}

TEST(Qwen4MoeOffloadTest, EveryRequestSlotHoldsItsOwnKvCache) {
  // The target allocates the KV store of every slot (kv_capacity positions each), so the budgets are adapted to
  // request_slots x kv_capacity positions against the reference: one slot of 33032.
  const OffloadEntries configured = Required({{kExpert, "21474836480"}, {kReserve, "6442450944"}});
  const auto entries = [](const char* expert, const char* reserve) {
    return OffloadEntries{{kExpert, expert}, {kReserve, reserve}};
  };

  // One slot is the model as ever, and it is the default.
  EXPECT_EQ(SessionEntries(configured, 133128, true, 1), entries("19834863616", "8082423808"));
  EXPECT_EQ(SessionEntries(configured, 133128, true), SessionEntries(configured, 133128, true, 1));
  EXPECT_TRUE(SessionEntries(configured, 33032, true, 1).empty());

  EXPECT_EQ(SessionEntries(configured, 133128, true, 2), entries("17653694464", "10263592960"));
  EXPECT_EQ(SessionEntries(configured, 133128, true, 8), entries("4566679552", "23350607872"));
  EXPECT_EQ(SessionEntries(configured, 65800, true, 4), entries("17703763968", "10213523456"));
  // A second slot costs memory at the reference capacity, where the first one costs none beyond the reference ...
  EXPECT_EQ(SessionEntries(configured, 33032, true, 2), entries("20933640192", "6983647232"));
  // ... and two slots of half the reference capacity hold as many positions as the reference: nothing to adapt. Three slots
  // of the 8K tier still hold fewer, and give memory back.
  EXPECT_TRUE(SessionEntries(configured, 16516, true, 2).empty());
  EXPECT_EQ(SessionEntries(configured, 8456, true, 3), entries("21600403456", "6316883968"));

  // Not adaptive: the slots change nothing.
  EXPECT_TRUE(SessionEntries(configured, 133128, false, 8).empty());

  // The slot count is the one the model clamps to 1..8: 0 reads as 1, and more than the device has slots reads as 8.
  EXPECT_EQ(SessionEntries(configured, 133128, true, 0), SessionEntries(configured, 133128, true, 1));
  EXPECT_EQ(SessionEntries(configured, 133128, true, 9), SessionEntries(configured, 133128, true, 8));
  EXPECT_EQ(SessionEntries(configured, 133128, true, std::numeric_limits<size_t>::max()),
            SessionEntries(configured, 133128, true, 8));
}

TEST(Qwen4MoeOffloadTest, TheFloorsOnlyStopTheAdaptationAndNeverLiftABudget) {
  const auto adapted = [](const char* expert, const char* reserve, int kv_capacity) {
    return SessionEntries(Required({{kExpert, expert}, {kReserve, reserve}}), kv_capacity, true);
  };
  const auto entries = [](const char* expert, const char* reserve) {
    return OffloadEntries{{kExpert, expert}, {kReserve, reserve}};
  };

  // An expert budget below the 1 GB floor is not lifted to it: a longer context leaves it as it is, and a shorter one adds
  // what it frees (902653184 is still below the floor).
  EXPECT_EQ(adapted("500000000", "6442450944", 133128), entries("500000000", "8082423808"));
  EXPECT_EQ(adapted("500000000", "6442450944", 8456), entries("902653184", "6039797760"));
  // Above the floor, the adaptation stops there (the cases of AdaptiveBudgetMovesWithTheKvCapacity).
  EXPECT_EQ(adapted("1500000000", "6442450944", 133128), entries("1000000000", "8082423808"));
  EXPECT_EQ(adapted("1000000000", "6442450944", 133128), entries("1000000000", "8082423808"));

  // The same holds for the reserve and its 2 GiB floor.
  EXPECT_EQ(adapted("21474836480", "1073741824", 8456), entries("21877489664", "1073741824"));
  EXPECT_EQ(adapted("21474836480", "0", 8456), entries("21877489664", "0"));
  EXPECT_EQ(adapted("21474836480", "2200000000", 2312), entries("21978152960", "2147483648"));
  EXPECT_EQ(adapted("21474836480", "2147483648", 2312), entries("21978152960", "2147483648"));
}

TEST(Qwen4MoeOffloadTest, AConstrainedOffloadPrefersTheMultiDraftGraphOnlyWhereItCanRun) {
  const auto offload = [](const OffloadEntries& configured) { return ParseQwen4MoeOffloadSettings(configured); };
  const auto constrained = offload(Required());

  struct Package {
    std::string target = "model.onnx";
    std::string context_request;
    std::string mtp_drafts;
    bool dflash2 = false;
    size_t request_slots = 1;
    bool has_multi_draft = true;
  };
  const auto select = [](const Qwen4MoeOffloadSettings& settings, const Package& package = {}) {
    return SelectQwen4OffloadTargetGraph(
        package.target, settings, package.context_request, package.mtp_drafts, package.dflash2, package.request_slots,
        [&package](const std::string& file) { return package.has_multi_draft && file == "model_s4.onnx"; });
  };

  EXPECT_EQ(select(constrained), "model_s4.onnx");

  // Only a constrained offload asks for it: not an offload that is left to the runtime, not one that is switched off, and not
  // a budget of 0, which is no request to offload.
  EXPECT_EQ(select(offload({})), "model.onnx");
  EXPECT_EQ(select(offload({{kMode, "auto"}})), "model.onnx");
  EXPECT_EQ(select(offload({{kMode, "disabled"}, {kExpert, "21474836480"}})), "model.onnx");
  EXPECT_EQ(select(offload({{kExpert, "0"}})), "model.onnx");
  EXPECT_EQ(select(offload({{kExpert, "21474836480"}})), "model.onnx");
  EXPECT_EQ(select(offload({{kMode, "auto"}, {kExpert, "21474836480"}})), "model_s4.onnx");

  // The environment that chooses the graph wins, whatever it says: a context request, or any value of the MTP-drafts hook
  // (the value 0 is the way to keep the decoder, and a value the resolver does not read is still the user's choice).
  Package package;
  package.context_request = "128k";
  EXPECT_EQ(select(constrained, package), "model.onnx");
  package.context_request.clear();
  for (const char* drafts : {"0", "1", "3", "junk"}) {
    package.mtp_drafts = drafts;
    EXPECT_EQ(select(constrained, package), "model.onnx") << drafts;
  }
  package.mtp_drafts.clear();

  // The graphs that cannot serve it: the DFlash2 drafter needs the target's prefix-state width, and the S=4 graph keeps its
  // state in ring banks that several request slots cannot share.
  package.dflash2 = true;
  EXPECT_EQ(select(constrained, package), "model.onnx");
  package.dflash2 = false;
  for (const size_t slots : {2u, 4u, 8u}) {
    package.request_slots = slots;
    EXPECT_EQ(select(constrained, package), "model.onnx") << slots;
  }
  package.request_slots = 1;

  // Only the plain decoder is replaced: a context-tier graph or any other file the package names stays.
  for (const char* target : {"model_128k.onnx", "model_s4.onnx", "decoder/model.onnx", "my_decoder.onnx"}) {
    package.target = target;
    EXPECT_EQ(select(constrained, package), target) << target;
  }
  package.target = "model.onnx";

  // And only when the package ships it.
  package.has_multi_draft = false;
  EXPECT_EQ(select(constrained, package), "model.onnx");
}

TEST(Qwen4DualGpuSplitTest, ResolvesPipelineDevicesAndPlansDynamicVramPartition) {
  Qwen4GpuDeviceSpec rtx5060ti{};
  rtx5060ti.device_id = 0;
  rtx5060ti.free_vram_bytes = 15ULL << 30;
  rtx5060ti.total_vram_bytes = 16ULL << 30;
  rtx5060ti.sm_count = 36;
  rtx5060ti.clock_khz = 2572000;
  rtx5060ti.compute_major = 12;
  rtx5060ti.compute_minor = 0;
  rtx5060ti.name = "NVIDIA GeForce RTX 5060 Ti";

  Qwen4GpuDeviceSpec rtx3060{};
  rtx3060.device_id = 1;
  rtx3060.free_vram_bytes = 11ULL << 30;
  rtx3060.total_vram_bytes = 12ULL << 30;
  rtx3060.sm_count = 28;
  rtx3060.clock_khz = 1777000;
  rtx3060.compute_major = 8;
  rtx3060.compute_minor = 6;
  rtx3060.name = "NVIDIA GeForce RTX 3060";

  const std::vector<Qwen4GpuDeviceSpec> gpus{rtx5060ti, rtx3060};

  // "auto" places Stage 0 (lower layers) on the smaller/secondary GPU (id 1) and Stage 1 (upper + head + dflash) on
  // the larger/faster GPU (id 0).
  const auto auto_pair = ResolveQwen4PipelineDevices("auto", gpus);
  ASSERT_TRUE(auto_pair.has_value());
  EXPECT_EQ(auto_pair->first, 1);
  EXPECT_EQ(auto_pair->second, 0);

  // Explicit ordering is preserved.
  const auto explicit_pair = ResolveQwen4PipelineDevices("1,0", gpus);
  ASSERT_TRUE(explicit_pair.has_value());
  EXPECT_EQ(explicit_pair->first, 1);
  EXPECT_EQ(explicit_pair->second, 0);

  const auto reversed_pair = ResolveQwen4PipelineDevices("0,1", gpus);
  ASSERT_TRUE(reversed_pair.has_value());
  EXPECT_EQ(reversed_pair->first, 0);
  EXPECT_EQ(reversed_pair->second, 1);

  EXPECT_FALSE(ResolveQwen4PipelineDevices("", gpus).has_value());
  EXPECT_FALSE(ResolveQwen4PipelineDevices("off", gpus).has_value());
  EXPECT_FALSE(ResolveQwen4PipelineDevices("none", gpus).has_value());
  EXPECT_FALSE(ResolveQwen4PipelineDevices("single", gpus).has_value());
  EXPECT_FALSE(ResolveQwen4PipelineDevices("auto", {rtx5060ti}).has_value());
  EXPECT_THROW(ResolveQwen4PipelineDevices("0,0", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("-1,0", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("0,1,2", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("0,abc", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("1", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("autoo", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4PipelineDevices("0,2", gpus), std::runtime_error);

  EXPECT_EQ(ParseQwen4SplitLayerOverride(""), 0);
  EXPECT_EQ(ParseQwen4SplitLayerOverride("0"), 0);
  EXPECT_EQ(ParseQwen4SplitLayerOverride(" AUTO "), 0);
  EXPECT_EQ(ParseQwen4SplitLayerOverride("24"), 24);
  EXPECT_THROW(ParseQwen4SplitLayerOverride("-2"), std::invalid_argument);
  EXPECT_THROW(ParseQwen4SplitLayerOverride("12x"), std::invalid_argument);

  // Dynamic VRAM split assigns fewer layers to the 12 GB Stage 0 GPU and more layers (plus head + dflash2) to the
  // 16 GB Stage 1 GPU, while giving both GPUs positive expert cache budgets.
  Qwen4ModelLayerFootprint fp;
  fp.num_layers = 48;
  fp.hidden_size = 2560;
  fp.num_branches = 4;
  fp.dense_weight_bytes.assign(48, 34ULL << 20);
  fp.moe_expert_bytes.assign(48, 780ULL << 20);
  fp.moe_base_bytes.assign(48, 2ULL << 20);
  fp.moe_num_experts.assign(48, 256);
  fp.kv_state_bytes.assign(48, 12ULL << 20);
  fp.post_layer_dense_bytes = 640ULL << 20;

  const auto plan = PlanQwen4DualGpuSplit(rtx3060, rtx5060ti, fp, /*has_dflash=*/true, /*prefill_chunk=*/4096);
  EXPECT_EQ(plan.stage0_device_id, 1);
  EXPECT_EQ(plan.stage1_device_id, 0);
  EXPECT_GE(plan.split_layer, 14);
  EXPECT_LE(plan.split_layer, 26);
  EXPECT_GT(plan.stage0_device_expert_bytes, 4ULL << 30);
  EXPECT_GT(plan.stage1_device_expert_bytes, 6ULL << 30);

  // Also test STRP 8-byte popularity profile ranking (magic "STRP" = 0x50525453, version 1).
  const auto dir = MakeScratchDir("dual_gpu_strp");
  {
    const uint32_t hdr[6] = {0x50525453u, 1u, 48u, 256u, 0u, 96u};
    std::string strp_bytes(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (uint32_t i = 0; i < 96; ++i) {
      const uint16_t rec[4] = {static_cast<uint16_t>(i % 48), static_cast<uint16_t>(i / 48), 0u, 0x3F80u};
      strp_bytes.append(reinterpret_cast<const char*>(rec), sizeof(rec));
    }
    WriteFile(dir / "expert-profile.bin", strp_bytes);
  }
  const auto strp_plan = PlanQwen4DualGpuSplit(rtx3060, rtx5060ti, fp, /*has_dflash=*/true, /*prefill_chunk=*/4096,
                                               dir / "expert-profile.bin");
  EXPECT_GE(strp_plan.split_layer, 14);
  EXPECT_LE(strp_plan.split_layer, 28);
  EXPECT_GT(strp_plan.estimated_held_mass, 0.0);
  EXPECT_THROW(PlanQwen4DualGpuSplit(rtx3060, rtx5060ti, fp, true, 4096, {}, /*explicit_split_layer=*/48),
               std::out_of_range);
  RemoveScratchDir(dir);
}

TEST(Qwen4DualGpuSplitTest, SplitsSyntheticMultiLayerQwen4OnnxModelAndWritesManifest) {
  auto make_typed_vi = [](const std::string& name, int32_t elem_type, const std::vector<int64_t>& dims) {
    std::string shape_proto;
    for (int64_t d : dims) {
      std::string dim_proto = d >= 0 ? ProtoVarintField(1, static_cast<uint64_t>(d)) : ProtoBytes(2, "sym");
      shape_proto += ProtoBytes(1, dim_proto);
    }
    const std::string tensor_type = ProtoVarintField(1, static_cast<uint64_t>(elem_type)) + ProtoBytes(2, shape_proto);
    return ProtoBytes(1, name) + ProtoBytes(2, ProtoBytes(1, tensor_type));
  };
  auto make_node = [](const std::string& name, const std::string& op_type, const std::vector<std::string>& ins,
                      const std::vector<std::string>& outs, const std::string& domain = "") {
    std::string n;
    for (const auto& s : ins) n += ProtoBytes(1, s);
    for (const auto& s : outs) n += ProtoBytes(2, s);
    n += ProtoBytes(3, name) + ProtoBytes(4, op_type);
    if (!domain.empty()) n += ProtoBytes(7, domain);
    return n;
  };
  auto make_ext_init = [](const std::string& name, int32_t elem_type, const std::vector<int64_t>& dims,
                          uint64_t ext_len) {
    std::string t;
    for (int64_t d : dims) t += ProtoVarintField(1, static_cast<uint64_t>(d));
    t += ProtoVarintField(2, static_cast<uint64_t>(elem_type));
    t += ProtoBytes(8, name);
    t += ProtoBytes(13, ProtoBytes(1, "location") + ProtoBytes(2, "model.onnx.data"));
    t += ProtoBytes(13, ProtoBytes(1, "length") + ProtoBytes(2, std::to_string(ext_len)));
    t += ProtoVarintField(14, 1);
    return t;
  };

  // Build a 4-layer unified Qwen3.8 graph with capture.seqlens_k, past_position_ids -> present_position_ids,
  // ple_embeddings.1, HyperConnectionLowRankMix, QMoE, dflash_aux taps at layers 1 and 3, KV/GDN caches, and lm_head.
  std::string graph;
  graph += ProtoBytes(2, "synthetic_qwen4");
  graph += ProtoBytes(1, make_node("seqlens_add", "Add", {"committed_length", "sequence_length_minus_one"},
                                   {"capture.seqlens_k"}));
  graph += ProtoBytes(1, make_node("pos_id_copy", "Identity", {"past_position_ids"}, {"present_position_ids"}));

  std::string cur_stream = "inputs_embeds";
  for (int l = 0; l < 4; ++l) {
    const std::string ls = std::to_string(l);
    const std::string w_dense = "model.layers." + ls + ".attn.q_proj.weight";
    const std::string w_fc1 = "model.layers." + ls + ".mlp.experts.fc1.weight";
    const std::string w_fc2 = "model.layers." + ls + ".mlp.experts.fc2.weight";
    graph += ProtoBytes(5, make_ext_init(w_dense, 16, {2560, 2560}, 16ULL << 20));
    graph += ProtoBytes(5, make_ext_init(w_fc1, 2, {256, 4096}, 256ULL << 20));
    graph += ProtoBytes(5, make_ext_init(w_fc2, 2, {256, 4096}, 256ULL << 20));

    const std::string hc_out0 = "layers." + ls + ".hc_main";
    const std::string hc_out1 = "layers." + ls + ".hc_gates";
    const std::string hc_out2 = "layers." + ls + ".hc_post";
    std::vector<std::string> hc_ins = {cur_stream, w_dense, "capture.seqlens_k"};
    if (l == 0) hc_ins.push_back("ple_embeddings.1");
    graph += ProtoBytes(1, make_node("model.layers." + ls + "/hc", "HyperConnectionLowRankMix", hc_ins,
                                     {hc_out0, hc_out1, hc_out2}, "com.microsoft"));

    const std::string moe_out = "layers." + ls + ".moe_out";
    graph += ProtoBytes(1, make_node("model.layers." + ls + "/moe", "QMoE",
                                     {hc_out0, hc_out1, w_fc1, "", w_fc2}, {moe_out}, "com.microsoft"));
    graph += ProtoBytes(1, make_node("model.layers." + ls + "/kv", "Identity",
                                     {"past_key_values." + ls + ".key"}, {"present." + ls + ".key"}));
    if (l == 0) {
      // Layer 0 is a transformed attention layer: a runtime KV format added its key side plane.
      graph += ProtoBytes(1, make_node("model.layers.0/kv_side", "Identity", {"past_key_values.0.key_side"},
                                       {"present.0.key_side"}));
    }
    graph += ProtoBytes(1, make_node("model.layers." + ls + "/su", "Identity",
                                     {"past_key_values." + ls + ".conv_state"},
                                     {"state_update." + ls + ".conv_value"}));
    cur_stream = hc_out2;
  }

  graph += ProtoBytes(1, make_node("dflash_aux/layer_1/ReduceMean", "ReduceMean", {"layers.1.hc_post"},
                                   {"dflash_aux.1"}));
  graph += ProtoBytes(1, make_node("dflash_aux/layer_3/ReduceMean", "ReduceMean", {"layers.3.hc_post"},
                                   {"dflash_aux.3"}));
  graph += ProtoBytes(5, make_ext_init("lm_head.weight", 16, {248320, 2560}, 512ULL << 20));
  graph += ProtoBytes(1, make_node("dflash_concat", "Concat", {"dflash_aux.1", "dflash_aux.3"}, {"aux_hidden_states"}));
  graph += ProtoBytes(1, make_node("lm_head_node", "MatMul", {cur_stream, "lm_head.weight"}, {"logits"}));
  graph += ProtoBytes(1, make_node("fold_commit", "SpeculativePrefixCommit",
                                   {"logits", "fold.ctl", "fold.ctx_commit", "fold.ctx_a", "fold.ptrs"},
                                   {"next_tokens", "fold.ctl_out", "fold.ctx_commit_out"}, "com.microsoft"));

  // Inputs and outputs
  graph += ProtoBytes(11, make_typed_vi("inputs_embeds", 16, {-1, -1, 2560}));
  graph += ProtoBytes(11, make_typed_vi("ple_embeddings.1", 16, {-1, -1, 512}));
  graph += ProtoBytes(11, make_typed_vi("committed_length", 6, {1}));
  graph += ProtoBytes(11, make_typed_vi("sequence_length_minus_one", 6, {1}));
  graph += ProtoBytes(11, make_typed_vi("past_position_ids", 7, {-1, 33032}));
  graph += ProtoBytes(11, make_typed_vi("fold.ctl", 7, {16}));
  graph += ProtoBytes(11, make_typed_vi("fold.ctx_commit", 7, {2}));
  graph += ProtoBytes(11, make_typed_vi("fold.ctx_a", 7, {16}));
  graph += ProtoBytes(11, make_typed_vi("fold.ptrs", 7, {2}));
  for (int l = 0; l < 4; ++l) {
    const std::string ls = std::to_string(l);
    graph += ProtoBytes(11, make_typed_vi("past_key_values." + ls + ".key", 16, {-1, 2, 33032, 256}));
    graph += ProtoBytes(11, make_typed_vi("past_key_values." + ls + ".conv_state", 16, {-1, 6144, 4}));
    graph += ProtoBytes(12, make_typed_vi("present." + ls + ".key", 16, {-1, 2, 33032, 256}));
    if (l == 0) {
      graph += ProtoBytes(11, make_typed_vi("past_key_values.0.key_side", 10, {-1, 2, -1, 1}));
      graph += ProtoBytes(12, make_typed_vi("present.0.key_side", 10, {-1, 2, -1, 1}));
    }
    graph += ProtoBytes(12, make_typed_vi("state_update." + ls + ".conv_value", 16, {-1, 7, 6144}));
  }
  graph += ProtoBytes(12, make_typed_vi("present_position_ids", 7, {-1, 33032}));
  graph += ProtoBytes(12, make_typed_vi("aux_hidden_states", 16, {-1, -1, 5120}));
  graph += ProtoBytes(12, make_typed_vi("logits", 16, {-1, -1, 248320}));
  graph += ProtoBytes(12, make_typed_vi("next_tokens", 7, {-1, -1}));
  graph += ProtoBytes(12, make_typed_vi("fold.ctl_out", 7, {16}));
  graph += ProtoBytes(12, make_typed_vi("fold.ctx_commit_out", 7, {2}));

  // Declare explicit value_info on dflash_aux.1 to verify ValueInfoProto-guided bridge sizing.
  graph += ProtoBytes(13, make_typed_vi("dflash_aux.1", 16, {-1, -1, 2560}));

  const std::string opset = ProtoBytes(1, "") + ProtoVarintField(2, 21);
  const std::string ms_opset = ProtoBytes(1, "com.microsoft") + ProtoVarintField(2, 1);
  const std::string model_str =
      ProtoVarintField(1, 9) + ProtoBytes(8, opset) + ProtoBytes(8, ms_opset) + ProtoBytes(7, graph);
  const std::span<const std::byte> model_span{reinterpret_cast<const std::byte*>(model_str.data()), model_str.size()};

  const auto fp = InspectQwen4OnnxLayerFootprint(model_span, 33032, 1, 2);
  ASSERT_EQ(fp.num_layers, 4);
  for (int l = 0; l < 4; ++l) {
    EXPECT_EQ(fp.dense_weight_bytes[l], 16ULL << 20);
    EXPECT_EQ(fp.moe_expert_bytes[l], 512ULL << 20);
    EXPECT_EQ(fp.moe_num_experts[l], 256);
    EXPECT_GT(fp.kv_state_bytes[l], 32ULL << 20);
  }
  EXPECT_EQ(fp.post_layer_dense_bytes, 512ULL << 20);
  EXPECT_TRUE(fp.HasOnlyQMoE());
  // Four layers with a cache of [1, 2, 33032, 256] BFLOAT16 grow by 14600 of the 33032 positions.
  constexpr uint64_t kUnmappedKvBytes = 4ULL * 2 * 14600 * 256 * 2;
  EXPECT_GE(fp.ElasticKvGrowthBytes(33032, 18432), kUnmappedKvBytes);
  EXPECT_LT(fp.ElasticKvGrowthBytes(33032, 18432), kUnmappedKvBytes * 5 / 4);
  EXPECT_EQ(fp.ElasticKvGrowthBytes(8192, 18432), 0u);
  auto mixed = fp;
  mixed.num_moe_packed_nodes = 1;
  EXPECT_FALSE(mixed.HasOnlyQMoE());

  const auto split = SplitQwen4OnnxModel(model_span, /*split_layer=*/2, 2560, 4);
  EXPECT_EQ(split.num_layers, 4);
  EXPECT_EQ(split.split_layer, 2);
  EXPECT_EQ(split.bridge_tensors.size(), 2u);  // dflash_aux.1 (2560) and layers.1.hc_post (10240)
  EXPECT_EQ(split.bridge_tensors[0].name, "dflash_aux.1");
  EXPECT_EQ(split.bridge_tensors[0].last_dim, 2560);
  EXPECT_EQ(split.bridge_tensors[1].name, "layers.1.hc_post");
  EXPECT_EQ(split.bridge_tensors[1].last_dim, 10240);

  // Stage 0 owns layers 0..1 initializers and PLE/embed inputs; Stage 1 owns layers 2..3 + lm_head + fold + past_position_ids.
  EXPECT_EQ(split.stage0_initializers.count("model.layers.0.mlp.experts.fc1.weight"), 1u);
  EXPECT_EQ(split.stage0_initializers.count("model.layers.2.mlp.experts.fc1.weight"), 0u);
  EXPECT_EQ(split.stage1_initializers.count("model.layers.2.mlp.experts.fc1.weight"), 1u);
  EXPECT_EQ(split.stage1_initializers.count("lm_head.weight"), 1u);

  const auto dir = MakeScratchDir("split_manifest_out");
  Qwen4DualGpuSplitPlan dummy_plan{};
  dummy_plan.stage0_device_id = 1;
  dummy_plan.stage1_device_id = 0;
  dummy_plan.split_layer = 2;
  dummy_plan.num_layers = 4;
  dummy_plan.stage0_device_expert_bytes = 512ULL << 20;
  dummy_plan.stage1_device_expert_bytes = 768ULL << 20;
  WriteQwen4SplitModelsToDirectory(split, dummy_plan, dir, "model.onnx");
  EXPECT_TRUE(std::filesystem::is_regular_file(dir / "model_stage0.onnx"));
  EXPECT_TRUE(std::filesystem::is_regular_file(dir / "model_stage1.onnx"));
  EXPECT_TRUE(std::filesystem::is_regular_file(dir / "split_manifest.json"));
  // A diagnostic dump never overwrites: a second dump into the same directory fails before touching the files.
  const auto stage0_size = std::filesystem::file_size(dir / "model_stage0.onnx");
  WriteFile(dir / "split_manifest.json", "keep");
  EXPECT_THROW(WriteQwen4SplitModelsToDirectory(split, dummy_plan, dir, "model.onnx"), std::runtime_error);
  EXPECT_EQ(std::filesystem::file_size(dir / "model_stage0.onnx"), stage0_size);
  {
    std::ifstream manifest{dir / "split_manifest.json"};
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(manifest), {}), "keep");
  }

  const auto s0_outs = ReadQwen4OnnxOutputNames(dir / "model_stage0.onnx");
  const auto s1_outs = ReadQwen4OnnxOutputNames(dir / "model_stage1.onnx");
  ASSERT_TRUE(s0_outs.has_value());
  ASSERT_TRUE(s1_outs.has_value());
  EXPECT_NE(std::find(s0_outs->begin(), s0_outs->end(), "layers.1.hc_post"), s0_outs->end());
  EXPECT_NE(std::find(s0_outs->begin(), s0_outs->end(), "dflash_aux.1"), s0_outs->end());
  EXPECT_EQ(std::find(s0_outs->begin(), s0_outs->end(), "logits"), s0_outs->end());
  EXPECT_NE(std::find(s1_outs->begin(), s1_outs->end(), "logits"), s1_outs->end());
  EXPECT_NE(std::find(s1_outs->begin(), s1_outs->end(), "present_position_ids"), s1_outs->end());

  // The transformed layer runs on Stage 0, which binds its side plane in place like its cache: Stage 0 shares Stage 1's
  // classification and cache-length resolution, so the plane is a full-capacity store rather than a ring-bank state.
  EXPECT_NE(std::find(s0_outs->begin(), s0_outs->end(), "present.0.key_side"), s0_outs->end());
  EXPECT_EQ(std::find(s1_outs->begin(), s1_outs->end(), "present.0.key_side"), s1_outs->end());
  const auto s0_caches = ReadQwen4OnnxCacheInputs(dir / "model_stage0.onnx");
  ASSERT_TRUE(s0_caches.has_value());
  const auto side = std::find_if(s0_caches->begin(), s0_caches->end(),
                                 [](const Qwen4CacheInput& input) { return input.name == "past_key_values.0.key_side"; });
  ASSERT_NE(side, s0_caches->end());
  EXPECT_EQ(ClassifyQwen4CacheState(side->name), Qwen4CacheStateKind::kStore);
  EXPECT_NO_THROW(ValidateQwen4CacheShapes(*s0_caches, 33032, "target stage0"));
  EXPECT_EQ(ResolveQwen4CacheSlotShape(side->name, side->shape, 33032), (std::vector<int64_t>{1, 2, 33032, 1}));

  // Malformed / out-of-range inputs are rejected cleanly.
  EXPECT_THROW(SplitQwen4OnnxModel(model_span, 0, 2560, 4), std::invalid_argument);
  EXPECT_THROW(SplitQwen4OnnxModel(model_span, 4, 2560, 4), std::out_of_range);
  const std::string bad_varint = ProtoVarint((7u << 3) | 2) + std::string(10, '\x82');
  EXPECT_THROW(InspectQwen4OnnxLayerFootprint(
                   {reinterpret_cast<const std::byte*>(bad_varint.data()), bad_varint.size()}, 33032),
               std::runtime_error);
  RemoveScratchDir(dir);
}

TEST(Qwen4DualGpuSplitTest, ArchitectureAsymmetryBalancesDenseWorkTowardFasterBlackwellGpu) {
  Qwen4ModelLayerFootprint fp;
  fp.num_layers = 48;
  fp.hidden_size = 2560;
  fp.num_branches = 4;
  fp.dense_weight_bytes.assign(48, 30ULL << 20);
  fp.moe_expert_bytes.assign(48, 768ULL << 20);
  fp.moe_base_bytes.assign(48, 2ULL << 20);
  fp.moe_num_experts.assign(48, 256);
  fp.kv_state_bytes.assign(48, 8ULL << 20);
  fp.post_layer_dense_bytes = 512ULL << 20;

  Qwen4GpuDeviceSpec stage0_sm120{1, 12ULL << 30, 16ULL << 30, 36, 2572000, 12, 0, "RTX 5060 Ti #1"};
  Qwen4GpuDeviceSpec stage1_sm120{0, 14ULL << 30, 16ULL << 30, 36, 2572000, 12, 0, "RTX 5060 Ti #0"};
  Qwen4GpuDeviceSpec stage0_sm86{1, 12ULL << 30, 12ULL << 30, 28, 1777000, 8, 6, "RTX 3060"};

  const auto sym_plan = PlanQwen4DualGpuSplit(stage0_sm120, stage1_sm120, fp, /*has_dflash=*/true, 4096);
  const auto asym_plan = PlanQwen4DualGpuSplit(stage0_sm86, stage1_sm120, fp, /*has_dflash=*/true, 4096);
  EXPECT_LE(asym_plan.split_layer, sym_plan.split_layer);
  EXPECT_GE(asym_plan.split_layer, 14);
}

TEST(Qwen4ParallelDevicesTest, ResolvesAutoAndExplicitParallelGpuListsUpToEightGpus) {
  std::vector<Qwen4GpuDeviceSpec> gpus{
      {0, 14ULL << 30, 16ULL << 30, 36, 2572000, 12, 0, "RTX 5060 Ti"},
      {1, 10ULL << 30, 12ULL << 30, 28, 1777000, 8, 6, "RTX 3060"},
  };
  const auto auto_two = ResolveQwen4ParallelDevices("auto", gpus);
  ASSERT_EQ(auto_two.size(), 2u);
  EXPECT_EQ(auto_two[0], 0);  // primary = faster/larger RTX 5060 Ti
  EXPECT_EQ(auto_two[1], 1);  // peer = secondary RTX 3060

  const auto exp_two = ResolveQwen4ParallelDevices("0,1", gpus);
  EXPECT_EQ(exp_two, (std::vector<int>{0, 1}));

  // Scale to 8 GPUs (and cap "auto" at 8 when >8 GPUs are visible).
  std::vector<Qwen4GpuDeviceSpec> nine_gpus;
  for (int d = 0; d < 9; ++d) {
    nine_gpus.push_back({d, (16ULL + static_cast<uint64_t>(d)) << 30,
                         (16ULL + static_cast<uint64_t>(d)) << 30, 48, 2200000, 12, 0, "GPU"});
  }
  const auto auto_eight = ResolveQwen4ParallelDevices("auto", nine_gpus);
  ASSERT_EQ(auto_eight.size(), 8u);
  EXPECT_EQ(auto_eight[0], 8);  // largest VRAM GPU chosen as primary
  EXPECT_EQ(auto_eight[7], 1);

  const auto exp_eight = ResolveQwen4ParallelDevices("0,1,2,3,4,5,6,7", nine_gpus);
  EXPECT_EQ(exp_eight, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
  EXPECT_THROW(ResolveQwen4ParallelDevices("0,1,2,3,4,5,6,7,8", nine_gpus), std::invalid_argument);

  EXPECT_TRUE(ResolveQwen4ParallelDevices("", gpus).empty());
  EXPECT_TRUE(ResolveQwen4ParallelDevices("off", gpus).empty());
  EXPECT_THROW(ResolveQwen4ParallelDevices("0", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4ParallelDevices("0,0", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4ParallelDevices("0,1,0", nine_gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4ParallelDevices("bad", gpus), std::invalid_argument);
  EXPECT_THROW(ResolveQwen4ParallelDevices("0,5", gpus), std::runtime_error);

  Config cfg;
  OverlayConfig(cfg, R"({"model":{"qwen4_graph":{"parallel_devices":"0,1,2,3"}}})");
  EXPECT_EQ(cfg.model.qwen4_graph.parallel_devices, "0,1,2,3");
}

TEST(Qwen4MultiGpuLayoutTest, AnAutoPipelineOnOneGpuKeepsTheSingleGpuElasticKvCache) {
  const std::vector<Qwen4GpuDeviceSpec> one_gpu{{0, 14ULL << 30, 16ULL << 30, 36, 2572000, 12, 0, "RTX 5060 Ti"}};
  // The preflight sees ORT_QWEN4_PIPELINE_DEVICES=auto and finds a single GPU: no pipeline, and the stored layout says so.
  const ScopedEnvironmentVariable env_pipeline{"ORT_QWEN4_PIPELINE_DEVICES", std::string{"auto"}};
  std::string pipeline_devices = "auto";
  std::string parallel_devices;
  const auto stored =
      StoreResolvedQwen4MultiGpuLayout("auto", "", one_gpu, pipeline_devices, parallel_devices);
  EXPECT_FALSE(stored.pipeline.has_value());
  EXPECT_TRUE(stored.parallel.empty());
  EXPECT_TRUE(pipeline_devices.empty());
  EXPECT_TRUE(parallel_devices.empty());
  // The model reads that stored layout, not the environment or an "auto" spec, so the cache policy is the single-GPU one.
  const auto read = ReadResolvedQwen4MultiGpuLayout(pipeline_devices, parallel_devices);
  EXPECT_FALSE(read.pipeline.has_value());
  EXPECT_FALSE(ReadResolvedQwen4MultiGpuLayout("auto", "auto").pipeline.has_value());
  EXPECT_TRUE(!read.pipeline && ShouldUseQwen4ElasticKv(/*moe_offload_enabled=*/true, /*separate_prefill_sessions=*/false,
                                                        131080, /*supports_elastic_kv=*/true));

  // Two eligible GPUs: the explicit pair is stored and read back unchanged.
  const std::vector<Qwen4GpuDeviceSpec> two_gpus{one_gpu[0], {1, 10ULL << 30, 12ULL << 30, 28, 1777000, 8, 6, "RTX 3060"}};
  const auto pair = StoreResolvedQwen4MultiGpuLayout("auto", "", two_gpus, pipeline_devices, parallel_devices);
  ASSERT_TRUE(pair.pipeline.has_value());
  EXPECT_EQ(pipeline_devices, "1,0");
  EXPECT_EQ(ReadResolvedQwen4MultiGpuLayout(pipeline_devices, parallel_devices).pipeline, pair.pipeline);
  const auto parallel = StoreResolvedQwen4MultiGpuLayout("off", "auto", two_gpus, pipeline_devices, parallel_devices);
  EXPECT_TRUE(pipeline_devices.empty());
  EXPECT_EQ(parallel_devices, "0,1");
  EXPECT_EQ(ReadResolvedQwen4MultiGpuLayout(pipeline_devices, parallel_devices).parallel, parallel.parallel);
  EXPECT_THROW(StoreResolvedQwen4MultiGpuLayout("1,0", "0,1", two_gpus, pipeline_devices, parallel_devices),
               std::invalid_argument);
}

TEST(Qwen4SplitModelDumpTest, DumpingIsAnExplicitAbsoluteHostSideDiagnostic) {
  // No genai_config.json key selects a write destination.
  Config cfg;
  EXPECT_ANY_THROW(OverlayConfig(cfg, R"({"model":{"qwen4_graph":{"split_model_dir":"dump"}}})"));
  EXPECT_TRUE(ResolveQwen4SplitModelDumpDir("").empty());
  EXPECT_TRUE(ResolveQwen4SplitModelDumpDir("  ").empty());
  EXPECT_THROW(ResolveQwen4SplitModelDumpDir("dump"), std::invalid_argument);
  const auto absolute = std::filesystem::temp_directory_path() / "genai_qwen4_split_dump";
  EXPECT_EQ(ResolveQwen4SplitModelDumpDir(absolute.string()), absolute);
}

TEST(Qwen4SplitModelDumpTest, SplitSessionsResolveExternalDataFromTheSelectedGraphsDirectory) {
  const auto root = std::filesystem::temp_directory_path() / "genai_qwen4_pkg";
  EXPECT_EQ(Qwen4SplitExternalInitializersFolder(root, "model.onnx"), std::filesystem::absolute(root));
  EXPECT_EQ(Qwen4SplitExternalInitializersFolder(root, "decoder/model.onnx"), std::filesystem::absolute(root / "decoder"));
}

TEST(Qwen4SplitModelDumpTest, ConcurrentWritersCreateEachFileExclusively) {
  const auto dir = MakeScratchDir("split_dump_race");
  std::atomic<int> ready{0};
  auto dump = [&](char value) {
    Qwen4SplitOnnxModels split;
    split.stage0_model_bytes.assign(4096, static_cast<std::byte>(value));
    split.stage1_model_bytes = split.stage0_model_bytes;
    ++ready;
    while (ready.load() != 2) std::this_thread::yield();
    try {
      WriteQwen4SplitModelsToDirectory(split, {}, dir, std::string(1, value));
      return true;
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  auto first = std::async(std::launch::async, dump, 'A');
  auto second = std::async(std::launch::async, dump, 'B');
  const bool first_won = first.get();
  EXPECT_NE(first_won, second.get());
  for (const char* name : {"model_stage0.onnx", "model_stage1.onnx"}) {
    std::ifstream file{dir / name, std::ios::binary};
    EXPECT_EQ(std::string(std::istreambuf_iterator<char>(file), {}), std::string(4096, first_won ? 'A' : 'B'));
  }
}

namespace {

struct StreamDeviceRecorder {
  static inline int current_device = 0;
  static inline std::vector<std::string> calls;
  static int GetDevice(int* device) {
    *device = current_device;
    return 0;
  }
  static int SetDevice(int device) {
    current_device = device;
    return 0;
  }
  static int StreamCreate(void** stream) {
    calls.push_back("create@" + std::to_string(current_device));
    *stream = reinterpret_cast<void*>(uintptr_t{0x50});
    return 0;
  }
  static int StreamDestroy(void*) {
    calls.push_back("destroy@" + std::to_string(current_device));
    return 0;
  }
  static const char* ErrorString(int) { return "mock error"; }
};

}  // namespace

TEST(Qwen4PlaneStreamTest, AStage0StreamIsDestroyedOnItsDeviceWhenStage1CreationFails) {
  Qwen4Plane plane;
  plane.error_string = &StreamDeviceRecorder::ErrorString;
  plane.get_device = &StreamDeviceRecorder::GetDevice;
  plane.set_device = &StreamDeviceRecorder::SetDevice;
  plane.stream_create = &StreamDeviceRecorder::StreamCreate;
  plane.stream_destroy = &StreamDeviceRecorder::StreamDestroy;
  StreamDeviceRecorder::current_device = 0;
  StreamDeviceRecorder::calls.clear();

  // Mirrors Qwen4GraphModel: the Stage 0 stream is created in the constructor body, then the Stage 1 session fails.
  struct PipelineModel {
    PlaneStream stage0_stream;
    explicit PipelineModel(Qwen4Plane& p) {
      stage0_stream = PlaneStream{p, 1};
      throw std::runtime_error("injected Stage 1 session creation failure");
    }
  };
  EXPECT_THROW(PipelineModel{plane}, std::runtime_error);
  EXPECT_EQ(StreamDeviceRecorder::calls, (std::vector<std::string>{"create@1", "destroy@1"}));
  EXPECT_EQ(StreamDeviceRecorder::current_device, 0);

  // Moving keeps a single owner; reset() releases it once.
  StreamDeviceRecorder::calls.clear();
  {
    PlaneStream a{plane, 1};
    PlaneStream b{std::move(a)};
    EXPECT_EQ(a.get(), nullptr);
    EXPECT_NE(b.get(), nullptr);
    b.reset();
    EXPECT_EQ(b.get(), nullptr);
  }
  EXPECT_EQ(StreamDeviceRecorder::calls, (std::vector<std::string>{"create@1", "destroy@1"}));
  EXPECT_EQ(StreamDeviceRecorder::current_device, 0);
}

TEST(Qwen4PlaneEventTest, PartialStage0AndPrefillSetupReleaseTheFirstEventOnItsDevice) {
  Qwen4Plane plane;
  plane.error_string = &StreamDeviceRecorder::ErrorString;
  plane.get_device = &StreamDeviceRecorder::GetDevice;
  plane.set_device = &StreamDeviceRecorder::SetDevice;
  plane.event_create = &StreamDeviceRecorder::StreamCreate;
  plane.event_destroy = &StreamDeviceRecorder::StreamDestroy;
  // Both state holders allocate events before further fallible allocations.
  struct PipelineState {
    PlaneEvent inputs_ready;
    PlaneEvent stage0_done;
  };
  for (int failure : {0, 1}) {
    StreamDeviceRecorder::current_device = 0;
    StreamDeviceRecorder::calls.clear();
    EXPECT_THROW({
      PipelineState state;
      state.inputs_ready = (PlaneEvent{plane, 1});
      if (failure == 0) throw std::bad_alloc{};
      plane.event_create = [](void**) { return 1; };
      state.stage0_done = (PlaneEvent{plane, 0}); }, std::exception);
    plane.event_create = &StreamDeviceRecorder::StreamCreate;
    EXPECT_EQ(StreamDeviceRecorder::calls, (std::vector<std::string>{"create@1", "destroy@1"}));
    EXPECT_EQ(StreamDeviceRecorder::current_device, 0);
  }
}

namespace {

// A Stage 0 stream whose host-to-device copies run only when another stream waits for one of its events (or at the end), so
// its uploads are delayed past the next refill of their pinned source unless something waits for them.
struct DelayedUploadPlane {
  static inline void* const kHostStream = reinterpret_cast<void*>(uintptr_t{0x10});
  static inline void* const kStage0Stream = reinterpret_cast<void*>(uintptr_t{0x20});
  struct Op {
    void* dst{};
    const void* src{};
    size_t bytes{};
    void* event{};
  };
  static inline std::vector<Op> stage0_queue;
  static inline int waits = 0;

  // Runs the queued Stage 0 work up to the record of `event` (everything when null).
  static void RunStage0Until(void* event) {
    while (!stage0_queue.empty()) {
      const Op op = stage0_queue.front();
      stage0_queue.erase(stage0_queue.begin());
      if (op.event) {
        if (op.event == event) return;
        continue;
      }
      std::memcpy(op.dst, op.src, op.bytes);
    }
  }
  static int MemcpyH2D(void* dst, const void* src, size_t bytes, void* stream) {
    if (stream == kStage0Stream) {
      stage0_queue.push_back({dst, src, bytes, nullptr});
    } else {
      std::memcpy(dst, src, bytes);
    }
    return 0;
  }
  static int EventRecord(void* event, void* stream) {
    if (stream == kStage0Stream) stage0_queue.push_back({nullptr, nullptr, 0, event});
    return 0;
  }
  static int StreamWaitEvent(void*, void* event) {
    ++waits;
    RunStage0Until(event);
    return 0;
  }
  static int StreamSync(void*) { return 0; }
  static const char* ErrorString(int) { return "mock error"; }
};

}  // namespace

TEST(Qwen4PinnedUploadFenceTest, EveryChunkOfADelayedStage0UploadReadsItsOwnEmbeddings) {
  Qwen4Plane plane;
  plane.error_string = &DelayedUploadPlane::ErrorString;
  plane.memcpy_h2d = &DelayedUploadPlane::MemcpyH2D;
  plane.event_record = &DelayedUploadPlane::EventRecord;
  plane.stream_wait_event = &DelayedUploadPlane::StreamWaitEvent;
  plane.stream_sync = &DelayedUploadPlane::StreamSync;
  void* const upload_event = reinterpret_cast<void*>(uintptr_t{0x30});

  constexpr size_t kChunks = 4;
  constexpr size_t kRowBytes = 32;
  // The pipelined prefill refills one pinned buffer per chunk, uploads it on the Stage 0 stream and moves on.
  const auto prefill = [&](bool fenced) {
    DelayedUploadPlane::stage0_queue.clear();
    DelayedUploadPlane::waits = 0;
    std::vector<uint8_t> embeds_host(kRowBytes);
    std::vector<std::vector<uint8_t>> stage0_embeds(kChunks, std::vector<uint8_t>(kRowBytes));
    Qwen4PinnedUploadFence fence;
    for (size_t c = 0; c < kChunks; ++c) {
      if (fenced) fence.WaitBeforeRefill(plane, DelayedUploadPlane::kHostStream);
      std::fill(embeds_host.begin(), embeds_host.end(), static_cast<uint8_t>('A' + c));
      plane.Check(plane.memcpy_h2d(stage0_embeds[c].data(), embeds_host.data(), kRowBytes,
                                   DelayedUploadPlane::kStage0Stream),
                  "upload");
      if (fenced) fence.RecordUpload(plane, upload_event, DelayedUploadPlane::kStage0Stream);
    }
    DelayedUploadPlane::RunStage0Until(nullptr);
    std::vector<uint8_t> first_bytes;
    for (const auto& row : stage0_embeds) first_bytes.push_back(row.front());
    return first_bytes;
  };

  EXPECT_EQ(prefill(/*fenced=*/true), (std::vector<uint8_t>{'A', 'B', 'C', 'D'}));
  EXPECT_EQ(DelayedUploadPlane::waits, static_cast<int>(kChunks) - 1);
  // Without the fence every delayed upload reads the last refill: the hazard the fence removes.
  EXPECT_EQ(prefill(/*fenced=*/false), (std::vector<uint8_t>{'D', 'D', 'D', 'D'}));
}

TEST(Qwen4QsaConstantsTest, RequiresBothCosAndSinForTargetAndHead) {
  const auto dir = MakeScratchDir("qsa_complete");
  WriteFile(dir / "qsa_consts.bin", std::string(4096, '\0'));

  const auto check_index = [&](const std::string& text) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    const auto idx = WriteFile(dir / "qsa.txt", text);
    Qwen4QsaConstants consts{plane, idx, dir, nullptr};
    (void)consts;
  };

  // Missing target sin
  EXPECT_THROW(check_index("qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-06\nwidth 64\n"
                           "tensor target cos 0 512\n"
                           "tensor target knorm.3 512 256\n"
                           "tensor head cos 768 512\n"
                           "tensor head sin 1280 512\n"
                           "tensor head knorm.0 1792 256\n"),
               std::runtime_error);

  // Missing head sin
  EXPECT_THROW(check_index("qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-06\nwidth 64\n"
                           "tensor target cos 0 512\n"
                           "tensor target sin 512 512\n"
                           "tensor target knorm.3 1024 256\n"
                           "tensor head cos 1280 512\n"
                           "tensor head knorm.0 1792 256\n"),
               std::runtime_error);

  // Complete index succeeds and records each RoPE table's row count (512 bytes / (64 * 2) = 4 rows).
  {
    Qwen4Plane plane;
    InitMockPlane(plane);
    const auto idx = WriteFile(dir / "qsa.txt",
                               "qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-06\nwidth 64\n"
                               "tensor target cos 0 512\n"
                               "tensor target sin 512 512\n"
                               "tensor target knorm.3 1024 256\n"
                               "tensor head cos 1280 512\n"
                               "tensor head sin 1792 512\n"
                               "tensor head knorm.0 2304 256\n");
    Qwen4QsaConstants consts{plane, idx, dir, nullptr};
    EXPECT_EQ(consts.target.cos_rows, 4u);
    EXPECT_EQ(consts.target.sin_rows, 4u);
    EXPECT_EQ(consts.head.cos_rows, 4u);
    EXPECT_EQ(consts.head.sin_rows, 4u);
    EXPECT_NO_THROW(consts.target.RequireRopePositions(0, "target"));
    EXPECT_NO_THROW(consts.target.RequireRopePositions(1, "target"));                   // 4 tokens -> row 0
    EXPECT_THROW(consts.target.RequireRopePositions(2, "target"), std::runtime_error);  // 8 tokens -> row 4
    EXPECT_THROW(consts.head.RequireRopePositions(2, "head"), std::runtime_error);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4QsaConstantsTest, KvScalesMustHoldExactly512Floats) {
  const auto dir = MakeScratchDir("qsa_scales");
  WriteFile(dir / "qsa_consts.bin", std::string(16384, '\0'));

  const std::string base =
      "qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-06\nwidth 64\n"
      "tensor target cos 0 512\n"
      "tensor target sin 512 512\n"
      "tensor target knorm.3 1024 256\n"
      "tensor head cos 1280 512\n"
      "tensor head sin 1792 512\n"
      "tensor head knorm.0 2304 256\n";
  // Returns the error text of a failed construction, empty when it succeeded.
  const auto construct = [&](const std::string& scale_lines) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    const auto idx = WriteFile(dir / "qsa.txt", base + scale_lines);
    try {
      Qwen4QsaConstants consts{plane, idx, dir, nullptr};
      (void)consts;
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };

  EXPECT_EQ(construct(""), "");
  EXPECT_EQ(construct("tensor target kscale.3 4096 2048\ntensor target vscale.3 6144 2048\n"
                      "tensor head kscale.0 8192 2048\ntensor head vscale.0 10240 2048\n"),
            "");

  const auto scale_error = [&](const std::string& line, const std::string& name) {
    const std::string error = construct(line);
    EXPECT_NE(error.find("512 floats"), std::string::npos) << line << " -> " << error;
    EXPECT_NE(error.find(name), std::string::npos) << line << " -> " << error;
  };
  scale_error("tensor target kscale.3 4096 4\n", "kscale.3");  // one float
  scale_error("tensor target vscale.3 4096 4\n", "vscale.3");
  scale_error("tensor target kscale.3 4096 2044\n", "kscale.3");  // 511 floats
  scale_error("tensor target vscale.3 4096 2052\n", "vscale.3");  // 513 floats
  scale_error("tensor head kscale.0 4096 4096\n", "kscale.0");    // 1024 floats
  scale_error("tensor head vscale.0 4096 2046\n", "vscale.0");    // not a whole number of floats
  // A valid scale does not make its invalid partner acceptable.
  scale_error("tensor target kscale.3 4096 2048\ntensor target vscale.3 6144 1024\n", "vscale.3");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4QsaConstantsTest, EveryConstantMustStartOnItsElementBoundary) {
  const auto dir = MakeScratchDir("qsa_alignment");
  WriteFile(dir / "qsa_consts.bin", std::string(16384, '\0'));

  // Returns the error text of a failed construction, empty when it succeeded. The target set's cos, sin and knorm.3 and
  // any extra lines are placed by the caller; the head set's constants sit on aligned offsets.
  const auto construct = [&](size_t cos_offset, size_t sin_offset, size_t knorm_offset, const std::string& extra) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    const auto tensor = [](const char* set, const char* name, size_t offset, size_t bytes) {
      return "tensor " + std::string(set) + " " + name + " " + std::to_string(offset) + " " + std::to_string(bytes) +
             "\n";
    };
    std::string index = "qwen4_qsa_consts 1\nfile qsa_consts.bin\nepsilon 1e-06\nwidth 64\n";
    index += tensor("target", "cos", cos_offset, 512);
    index += tensor("target", "sin", sin_offset, 512);
    index += tensor("target", "knorm.3", knorm_offset, 256);
    index += tensor("head", "cos", 1280, 512);
    index += tensor("head", "sin", 1792, 512);
    index += tensor("head", "knorm.0", 2304, 256);
    const auto idx = WriteFile(dir / "qsa.txt", index + extra);
    try {
      Qwen4QsaConstants consts{plane, idx, dir, nullptr};
      (void)consts;
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto expect_misaligned = [](const std::string& error, const std::string& name, size_t offset, size_t alignment) {
    EXPECT_NE(error.find("not aligned to " + std::to_string(alignment) + " bytes"), std::string::npos) << error;
    EXPECT_NE(error.find("constant " + name + " at offset " + std::to_string(offset)), std::string::npos) << error;
  };

  EXPECT_EQ(construct(0, 512, 1024, ""), "");

  // The bf16 constants (cos, sin, knorm) need even offsets.
  expect_misaligned(construct(2561, 512, 1024, ""), "cos", 2561, 2);
  expect_misaligned(construct(0, 2563, 1024, ""), "sin", 2563, 2);
  expect_misaligned(construct(0, 512, 3073, ""), "knorm.3", 3073, 2);

  // The fp32 scales need offsets that are a multiple of 4: an even offset is not enough.
  expect_misaligned(construct(0, 512, 1024, "tensor target kscale.3 4097 2048\n"), "kscale.3", 4097, 4);
  expect_misaligned(construct(0, 512, 1024, "tensor target vscale.3 4098 2048\n"), "vscale.3", 4098, 4);
  expect_misaligned(construct(0, 512, 1024, "tensor head kscale.0 6150 2048\n"), "kscale.0", 6150, 4);
  expect_misaligned(construct(0, 512, 1024, "tensor head vscale.0 8195 2048\n"), "vscale.0", 8195, 4);

  // Each constant is held to its own element size.
  EXPECT_EQ(construct(0, 512, 1026, "tensor target kscale.3 4100 2048\ntensor target vscale.3 6148 2048\n"), "");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

#if !defined(_WIN32)
TEST(Qwen4WeightPoolTest, CleansUpEarlierAllocationsOnConstructorFailureAndSupportsHostPool) {
  const auto dir = MakeScratchDir("weight_pool");
  WriteFile(dir / "w0.bin", std::string(64, 'a'));
  WriteFile(dir / "w1.bin", std::string(64, 'b'));
  WriteFile(dir / "embed.bin", std::string(128, 'e'));
  const auto manifest_path = WriteFile(dir / "pool.txt",
                                       "qwen4_weights_pool 1\n"
                                       "pool 0 1 0 32 1 8 w0.bin\n"
                                       "pool 1 1 0 32 1 8 w1.bin\n"
                                       "host_pool 2 1 32 64 2 2 8 embed.bin\n"
                                       "session target w0 0\n"
                                       "session target w1 1\n"
                                       "session target embed 2\n");
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // Fail on the 2nd device_alloc call: the 1st device allocation must be released. Host ranges are registered only after
  // every entry is placed, so none exists yet; cleanup after a registration is covered by the tests further down.
  {
    Qwen4Plane plane;
    InitMockPlane(plane, /*fail_alloc=*/2);
    EXPECT_THROW((Qwen4WeightPool{plane, manifest_path, dir, *mem_info, 1}), std::runtime_error);
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  }

  // Succeed and verify device bytes, host_mapped_bytes, and cleanup on destruction.
  {
    Qwen4Plane plane;
    InitMockPlane(plane);
    {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 2};
      EXPECT_EQ(pool.bytes, 64u);
      EXPECT_EQ(pool.host_mapped_bytes, 64u);
      EXPECT_EQ(MockPlaneTracker::live_device_ptrs.size(), 2u);
      EXPECT_EQ(MockPlaneTracker::registered_host_ptrs.size(), 1u);
    }
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

// One device entry (#0), one host-mapped entry (#1) of the same file, and (optionally) one CPU entry (#2).
std::filesystem::path WriteMappedPoolManifest(const std::filesystem::path& dir, bool with_cpu_entry) {
  WriteFile(dir / "w0.bin", std::string(64, 'a'));
  WriteFile(dir / "embed.bin", std::string(128, 'e'));
  std::string manifest =
      "qwen4_weights_pool 1\n"
      "pool 0 1 0 32 1 8 w0.bin\n"
      "host_pool 1 1 32 64 2 2 8 embed.bin\n"
      "session target w0 0\n"
      "session target embed 1\n";
  if (with_cpu_entry) {
    manifest +=
        "pool 2 1 0 32 1 8 w0.bin cpu\n"
        "session dense cpu_weight 2\n";
  }
  return WriteFile(dir / "pool.txt", manifest);
}

}  // namespace

TEST(Qwen4WeightPoolTest, HostMappedEntriesRequireADeviceAlias) {
  const auto dir = MakeScratchDir("weight_pool_alias");
  const auto manifest_path = WriteMappedPoolManifest(dir, /*with_cpu_entry=*/false);
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  const auto expect_failure = [&](const std::function<void(Qwen4Plane&)>& break_alias) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    break_alias(plane);
    try {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
      ADD_FAILURE() << "a host-mapped entry without a device alias must fail the construction";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("host-mapped weight pool entry 1"), std::string::npos) << e.what();
    }
    // The failure goes through the cleanup path: the device copy is freed and the mapped range is unregistered.
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
    EXPECT_FALSE(MockPlaneTracker::registered_host_ptrs.empty());
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  };

  expect_failure([](Qwen4Plane&) { MockPlaneTracker::device_alias = MockPlaneTracker::DeviceAlias::kFails; });
  expect_failure([](Qwen4Plane&) { MockPlaneTracker::device_alias = MockPlaneTracker::DeviceAlias::kNull; });
  expect_failure([](Qwen4Plane& plane) { plane.host_get_device_pointer = nullptr; });

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, HostMappedEntriesAcceptAliasesAndUnifiedAddresses) {
  const auto dir = MakeScratchDir("weight_pool_alias_ok");
  const auto manifest_path = WriteMappedPoolManifest(dir, /*with_cpu_entry=*/false);
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  for (const auto alias : {MockPlaneTracker::DeviceAlias::kBiased, MockPlaneTracker::DeviceAlias::kIdentity}) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    MockPlaneTracker::device_alias = alias;
    {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
      EXPECT_EQ(pool.host_mapped_bytes, 64u);
    }
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, CpuEntriesWithoutADeviceAliasStayCpuTensors) {
  const auto dir = MakeScratchDir("weight_pool_cpu");
  const auto manifest_path = WriteMappedPoolManifest(dir, /*with_cpu_entry=*/true);
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // The CPU-only fallback is separate from the host-mapped requirement: with every lookup failing, the host-mapped
  // entry is what fails the construction, and a pool without one still builds.
  {
    Qwen4Plane plane;
    InitMockPlane(plane);
    MockPlaneTracker::device_alias = MockPlaneTracker::DeviceAlias::kFails;
    EXPECT_THROW((Qwen4WeightPool{plane, manifest_path, dir, *mem_info, 1}), std::runtime_error);
  }

  WriteFile(dir / "pool_cpu_only.txt",
            "qwen4_weights_pool 1\n"
            "pool 0 1 0 32 1 8 w0.bin cpu\n"
            "session dense cpu_weight 0\n");
  for (const auto alias : {MockPlaneTracker::DeviceAlias::kFails, MockPlaneTracker::DeviceAlias::kNull}) {
    Qwen4Plane plane;
    InitMockPlane(plane);
    MockPlaneTracker::device_alias = alias;
    {
      Qwen4WeightPool pool{plane, dir / "pool_cpu_only.txt", dir, *mem_info, 1};
      EXPECT_EQ(pool.cpu_bytes, 32u);
      auto options = OrtSessionOptions::Create();
      EXPECT_EQ(pool.AddTo(*options, "dense"), 1u);
    }
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, PinningTheCpuPoolRegistersEachMappedRangeOnce) {
  const auto dir = MakeScratchDir("weight_pool_pin_cpu_pool");
  const auto manifest_path = WriteMappedPoolManifest(dir, /*with_cpu_entry=*/true);
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  for (const char* pin : {"1", "0"}) {
    ScopedEnvironmentVariable pin_cpu_pool{"ORTGENAI_PIN_CPU_POOL", pin};
    Qwen4Plane plane;
    InitMockPlane(plane);
    {
      // The file mapping must leave the registration to the pool: a whole-file registration made under
      // ORTGENAI_PIN_CPU_POOL=1 would overlap the pool's own range and CUDA rejects that (712).
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
      EXPECT_EQ(MockPlaneTracker::rejected_host_registrations, 0) << "ORTGENAI_PIN_CPU_POOL=" << pin;
      EXPECT_EQ(MockPlaneTracker::registered_host_ptrs.size(), 2u) << "one range per mapped file";
      EXPECT_EQ(pool.cpu_bytes, 32u);
      EXPECT_EQ(pool.host_mapped_bytes, 64u);
    }
    EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
    EXPECT_TRUE(MockPlaneTracker::live_host_ranges.empty());
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, TheBoundedHostCacheCannotBeCombinedWithPinningTheCpuPool) {
  const auto dir = MakeScratchDir("weight_pool_env_switches");
  const auto manifest_path = WriteMappedPoolManifest(dir, /*with_cpu_entry=*/true);
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  // Returns the error text of a failed construction, empty when it succeeded.
  const auto construct = [&](std::optional<std::string> host_cache_mib, std::optional<std::string> pin_cpu_pool) {
    ScopedEnvironmentVariable host_cache{"ORT_QMOE_HOST_CACHE_MIB", host_cache_mib};
    ScopedEnvironmentVariable pin{"ORTGENAI_PIN_CPU_POOL", pin_cpu_pool};
    Qwen4Plane plane;
    InitMockPlane(plane);
    try {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
    } catch (const std::runtime_error& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto expect_refused = [&](const std::string& host_cache_mib, const std::string& pin_cpu_pool) {
    const std::string error = construct(host_cache_mib, pin_cpu_pool);
    EXPECT_NE(error.find("cannot be combined"), std::string::npos)
        << "ORT_QMOE_HOST_CACHE_MIB=" << host_cache_mib << " ORTGENAI_PIN_CPU_POOL=" << pin_cpu_pool << ": " << error;
  };

  // Both switches on is refused, whichever way the boolean is spelled.
  expect_refused("64", "1");
  expect_refused("64", "true");

  // The pin switch is a boolean like the other GenAI switches: "false" and "0" leave it off.
  EXPECT_EQ(construct("64", "false"), "");
  EXPECT_EQ(construct("64", "0"), "");
  EXPECT_EQ(construct("64", std::nullopt), "");
  EXPECT_EQ(construct("64", ""), "");

  // The host cache is off when its variable is unset, empty or "0", so pinning the pool is allowed then.
  EXPECT_EQ(construct(std::nullopt, "1"), "");
  EXPECT_EQ(construct("", "1"), "");
  EXPECT_EQ(construct("0", "true"), "");

  // A value that is not a boolean is an error of its own instead of being read as "on".
  {
    ScopedEnvironmentVariable host_cache{"ORT_QMOE_HOST_CACHE_MIB", "64"};
    ScopedEnvironmentVariable pin{"ORTGENAI_PIN_CPU_POOL", "banana"};
    Qwen4Plane plane;
    InitMockPlane(plane);
    EXPECT_THROW((Qwen4WeightPool{plane, manifest_path, dir, *mem_info, 1}), std::invalid_argument);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, ACpuEntryLeftOutOfTheRegistrationGetsNoDeviceAlias) {
  const auto dir = MakeScratchDir("weight_pool_unpinned_cpu");
  constexpr uint64_t kLarge = uint64_t{2} << 20;  // CPU entries of 1 MiB and more stay unregistered under the host cache
  // The large entry starts on the page that the small one registers.
  WriteFile(dir / "mixed.bin", std::string(64 + kLarge, 'm'));
  const auto manifest_path = WriteFile(dir / "pool.txt",
                                       "qwen4_weights_pool 1\n"
                                       "pool 0 1 0 64 1 16 mixed.bin cpu\n"
                                       "pool 1 1 64 2097152 1 524288 mixed.bin cpu\n"
                                       "session dense small 0\n"
                                       "session dense large 1\n");
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  ScopedEnvironmentVariable pin_cpu_pool{"ORTGENAI_PIN_CPU_POOL", std::nullopt};

  {
    ScopedEnvironmentVariable host_cache{"ORT_QMOE_HOST_CACHE_MIB", "64"};
    Qwen4Plane plane;
    InitMockPlane(plane);
    MockPlaneTracker::device_alias = MockPlaneTracker::DeviceAlias::kIdentity;
    {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
      ASSERT_EQ(MockPlaneTracker::live_host_ranges.size(), 1u);
      const auto [begin, end] = MockPlaneTracker::live_host_ranges.front();
      EXPECT_EQ(end - begin, 4096u) << "only the page of the small entry is registered";
      // The page lookup of the large entry would succeed (it starts on that page) although most of the entry is not
      // registered, so the pool must not ask for its alias at all.
      EXPECT_EQ(MockPlaneTracker::alias_queries, std::vector<uintptr_t>{begin});
      EXPECT_EQ(pool.cpu_bytes, 64u + kLarge);
      auto options = OrtSessionOptions::Create();
      EXPECT_EQ(pool.AddTo(*options, "dense"), 2u);
    }
    EXPECT_TRUE(MockPlaneTracker::live_host_ranges.empty());
  }

  // Without the host cache both entries are registered, and both get their alias.
  {
    ScopedEnvironmentVariable host_cache{"ORT_QMOE_HOST_CACHE_MIB", std::nullopt};
    Qwen4Plane plane;
    InitMockPlane(plane);
    MockPlaneTracker::device_alias = MockPlaneTracker::DeviceAlias::kIdentity;
    Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
    ASSERT_EQ(MockPlaneTracker::live_host_ranges.size(), 1u);
    const auto [begin, end] = MockPlaneTracker::live_host_ranges.front();
    EXPECT_EQ(end - begin, 64u + kLarge);
    EXPECT_EQ(MockPlaneTracker::alias_queries, (std::vector<uintptr_t>{begin, begin + 64}));
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, UploadWorkersSelectTheDeviceOfTheMemoryInfo) {
  const auto dir = MakeScratchDir("weight_pool_worker_device");
  WriteFile(dir / "w0.bin", std::string(64, 'a'));
  WriteFile(dir / "w1.bin", std::string(64, 'b'));
  const auto manifest_path = WriteFile(dir / "pool.txt",
                                       "qwen4_weights_pool 1\n"
                                       "pool 0 1 0 32 1 8 w0.bin\n"
                                       "pool 1 1 0 32 1 8 w1.bin\n"
                                       "session target w0 0\n"
                                       "session target w1 1\n");
  // The name and the id are all that the pool reads from the memory info; no CUDA runtime is involved.
  auto mem_info = OrtMemoryInfo::Create("Cuda", OrtDeviceAllocator, /*id=*/1, OrtMemTypeDefault);

  {
    Qwen4Plane plane;
    InitMockPlane(plane);
    {
      // One worker per device entry. The thread that builds the pool stays on device 0: the workers must not inherit
      // their device from it (CUDA starts every thread on device 0).
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 2};
      EXPECT_EQ(pool.bytes, 64u);
    }
    ASSERT_EQ(MockPlaneTracker::device_uses.size(), 4u);  // host_alloc + stream_create of each of the two workers
    for (const auto& [call, device] : MockPlaneTracker::device_uses)
      EXPECT_EQ(device, 1) << call << " ran on device " << device;
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
  }

  // A worker that cannot select the device fails the construction and gives back what was allocated.
  {
    Qwen4Plane plane;
    InitMockPlane(plane);
    plane.set_device = [](int) { return 101; };  // cudaErrorInvalidDevice
    try {
      Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 2};
      ADD_FAILURE() << "a failing cudaSetDevice must fail the construction";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("cudaSetDevice"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(MockPlaneTracker::device_uses.empty()) << "nothing may be created on a device that was not selected";
    EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolTest, AFailedDeviceCopyUnregistersTheHostRangesAndFreesTheDeviceMemory) {
  const auto dir = MakeScratchDir("weight_pool_short_read");
  WriteFile(dir / "w0.bin", std::string(8, 'a'));  // the entry below declares 32 bytes
  WriteFile(dir / "embed.bin", std::string(128, 'e'));
  const auto manifest_path = WriteFile(dir / "pool.txt",
                                       "qwen4_weights_pool 1\n"
                                       "pool 0 1 0 32 1 8 w0.bin\n"
                                       "host_pool 1 1 32 64 2 2 8 embed.bin\n"
                                       "session target w0 0\n"
                                       "session target embed 1\n");
  auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);

  Qwen4Plane plane;
  InitMockPlane(plane);
  try {
    Qwen4WeightPool pool{plane, manifest_path, dir, *mem_info, 1};
    ADD_FAILURE() << "a weight file shorter than its entry must fail the construction";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("short read"), std::string::npos) << e.what();
  }
  // The host range was registered before the upload failed: the failure path must give it back, and the device copy.
  EXPECT_EQ(MockPlaneTracker::registered_host_ptrs.size(), 1u);
  EXPECT_EQ(MockPlaneTracker::unregistered_host_ptrs, MockPlaneTracker::registered_host_ptrs);
  EXPECT_TRUE(MockPlaneTracker::live_host_ranges.empty());
  EXPECT_TRUE(MockPlaneTracker::live_device_ptrs.empty());

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#endif

TEST(Qwen4BackwardCompatTest, AcceptsLegacyModelTypeAndConfigKeysAndHeaders) {
  EXPECT_TRUE(ModelType::IsLLM("qwen4_graph"));
  EXPECT_TRUE(ModelType::IsLLM("qwen4_flash_graph"));
  EXPECT_TRUE(ModelType::IsLLM("qwen38_flash_graph"));
  EXPECT_TRUE(ModelType::IsQwen4Graph("qwen4_graph"));
  EXPECT_TRUE(ModelType::IsQwen4Graph("qwen4_flash_graph"));
  EXPECT_TRUE(ModelType::IsQwen4Graph("qwen38_flash_graph"));
  EXPECT_FALSE(ModelType::IsQwen4Graph("qwen3_5_text"));

  // Legacy model.type ("qwen38_flash_graph") and model.qwen38_graph section parse into Config::Model::qwen4_graph,
  // including runtime_profiles overlays using qwen38_graph.
  Config config;
  OverlayConfig(config, R"({
    "model": {
      "type": "qwen38_flash_graph",
      "qwen38_graph": {
        "kv_capacity": 33032,
        "warmup": false,
        "prefill": {"enabled": true, "chunk": 8192, "max_chunk": 4096}
      }
    },
    "runtime_profiles": [
      {
        "id": "legacy-32gb",
        "eligibility": {"minimum_total_device_memory_bytes": 1},
        "overlay": {
          "model": {
            "qwen38_graph": {"prefill": {"chunk": 4096, "max_chunk": 2048}}
          }
        }
      }
    ]
  })");
  EXPECT_EQ(config.model.type, "qwen38_flash_graph");
  EXPECT_EQ(config.model.qwen4_graph.kv_capacity, 33032);
  EXPECT_FALSE(config.model.qwen4_graph.warmup);
  EXPECT_EQ(config.model.qwen4_graph.prefill.chunk, 8192);
  ASSERT_TRUE(config.model.qwen4_graph.prefill.max_chunk.has_value());
  EXPECT_EQ(*config.model.qwen4_graph.prefill.max_chunk, 4096);
  ASSERT_EQ(config.runtime_profiles.size(), 1u);
  ASSERT_TRUE(config.runtime_profiles[0].overlay.model.qwen4_graph_prefill.chunk.has_value());
  EXPECT_EQ(*config.runtime_profiles[0].overlay.model.qwen4_graph_prefill.chunk, 4096);
  ASSERT_TRUE(config.runtime_profiles[0].overlay.model.qwen4_graph_prefill.max_chunk.has_value());
  EXPECT_EQ(*config.runtime_profiles[0].overlay.model.qwen4_graph_prefill.max_chunk, 2048);

  // Both spellings in one object are rejected instead of letting JSON key order pick the winner, for the model section
  // and for a runtime profile overlay; distinct documents (base and overlay) may use different spellings.
  for (const char* both : {R"({"model": {"qwen4_graph": {"kv_capacity": 4096}, "qwen38_graph": {"kv_capacity": 8192}}})",
                           R"({"model": {"qwen38_graph": {"kv_capacity": 8192}, "qwen4_graph": {"kv_capacity": 4096}}})",
                           R"({"runtime_profiles": [{"id": "both", "eligibility": {"minimum_total_device_memory_bytes": 1},
                               "overlay": {"model": {"qwen38_graph": {"prefill": {"chunk": 2048}},
                                                     "qwen4_graph": {"prefill": {"chunk": 4096}}}}}]})"}) {
    Config conflicting;
    try {
      OverlayConfig(conflicting, both);
      ADD_FAILURE() << "both graph spellings in one object must be rejected: " << both;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("qwen38_graph may be configured"), std::string::npos) << e.what();
    }
  }
  Config mixed{fs::path{}, R"({"model": {"qwen4_graph": {"kv_capacity": 4096}}})",
               R"({"model": {"type": "qwen38_flash_graph", "context_length": 16, "qwen38_graph": {"kv_capacity": 8192}}})"};
  EXPECT_EQ(mixed.model.qwen4_graph.kv_capacity, 4096);
  OverlayConfig(mixed, R"({"model": {"qwen38_graph": {"kv_capacity": 2048}}})");
  EXPECT_EQ(mixed.model.qwen4_graph.kv_capacity, 2048);
  Config profiles;
  OverlayConfig(profiles, R"({"model": {"type": "qwen4_graph"}, "runtime_profiles": [
      {"id": "a", "eligibility": {"minimum_total_device_memory_bytes": 1, "maximum_total_device_memory_bytes": 1000},
       "overlay": {"model": {"qwen4_graph": {"prefill": {"chunk": 2048}}}}},
      {"id": "b", "eligibility": {"minimum_total_device_memory_bytes": 2000},
       "overlay": {"model": {"qwen38_graph": {"prefill": {"chunk": 1024}}}}}]})");
  ASSERT_EQ(profiles.runtime_profiles.size(), 2u);
  EXPECT_EQ(*profiles.runtime_profiles[0].overlay.model.qwen4_graph_prefill.chunk, 2048);
  EXPECT_EQ(*profiles.runtime_profiles[1].overlay.model.qwen4_graph_prefill.chunk, 1024);

  // Legacy package file headers ("qwen38_ple_table 1", "qwen38_weights_pool 1", "qwen38_qsa_consts 1") are accepted.
  const auto dir = MakeScratchDir("legacy_qwen38_headers");
  const auto ple_path = WriteFile(dir / "ple.txt",
                                  "qwen38_ple_table 1\n"
                                  "n_heads 1\n"
                                  "head_dim 4\n"
                                  "heads_per_ngram 1\n"
                                  "eos 0\n"
                                  "scale 0.5\n"
                                  "mult 1 2 3 4\n"
                                  "vocab 2\n"
                                  "offset 0\n"
                                  "shard s0.bin 0 2\n");
  const auto ple_desc = ParseQwen4PleDescription(ple_path);
  EXPECT_EQ(ple_desc.params.n_heads, 1);
  EXPECT_EQ(ple_desc.params.head_dim, 4);

  const auto pool_path = WriteFile(dir / "pool.txt",
                                   "qwen38_weights_pool 1\n"
                                   "pool 0 1 0 16 1 4 w0.bin\n"
                                   "session target w0 0\n");
  const auto pool_manifest = ParseQwen4WeightPoolManifest(pool_path);
  EXPECT_EQ(pool_manifest.entries.size(), 1u);

  const auto qsa_path = WriteFile(dir / "qsa.txt",
                                  "qwen38_qsa_consts 1\n"
                                  "file qsa.bin\n"
                                  "epsilon 1e-6\n"
                                  "width 64\n");
  const auto qsa_desc = ParseQwen4QsaConstantsIndex(qsa_path);
  EXPECT_EQ(qsa_desc.file, "qsa.bin");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4BackwardCompatTest, GetQwen4EnvPrefersQwen4AndFallsBackToQwen38) {
  auto set_var = [](const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
      setenv(name, value, 1);
    else
      unsetenv(name);
#endif
  };
  set_var("ORT_QWEN4_COMPAT_TEST_KEY", nullptr);
  set_var("ORT_QWEN38_COMPAT_TEST_KEY", "legacy_val");
  EXPECT_EQ(GetQwen4Env("COMPAT_TEST_KEY"), "legacy_val");

  set_var("ORT_QWEN4_COMPAT_TEST_KEY", "new_val");
  EXPECT_EQ(GetQwen4Env("COMPAT_TEST_KEY"), "new_val");

  set_var("ORT_QWEN4_COMPAT_TEST_BOOL", nullptr);
  set_var("ORT_QWEN38_COMPAT_TEST_BOOL", "true");
  bool flag = false;
  GetQwen4Env("COMPAT_TEST_BOOL", flag);
  EXPECT_TRUE(flag);

  set_var("ORT_QWEN4_COMPAT_TEST_BOOL", "0");
  GetQwen4Env("COMPAT_TEST_BOOL", flag);
  EXPECT_FALSE(flag);

  set_var("ORT_QWEN4_COMPAT_TEST_KEY", nullptr);
  set_var("ORT_QWEN38_COMPAT_TEST_KEY", nullptr);
  set_var("ORT_QWEN4_COMPAT_TEST_BOOL", nullptr);
  set_var("ORT_QWEN38_COMPAT_TEST_BOOL", nullptr);
}

TEST(PagedCacheGraphTest, LeavesSymlinkedGraphAndWeightsOnTheFileLoader) {
  const auto dir = MakeScratchDir("paged_cache_symlink");
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{dir};
  const auto blobs = dir / "blobs";
  const auto snapshot = dir / "snapshots" / "revision";
  std::filesystem::create_directories(blobs);
  std::filesystem::create_directories(snapshot);
  auto options = OrtSessionOptions::Create();
  options->SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  const auto graph = blobs / "model";
  options->SetOptimizedModelFilePath(graph.c_str());
  options->AddConfigEntry("session.optimized_model_external_initializers_file_name", "weights.bin");
  options->AddConfigEntry("session.optimized_model_external_initializers_min_size_in_bytes", "0");
  const fs::path source{MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32/past.onnx"};
  OrtSession::Create(GetOrtEnv(), source.c_str(), options.get());
  const auto weights = blobs / "weights.bin";
  ASSERT_GT(std::filesystem::file_size(weights), 0u);

  const auto linked_graph = snapshot / "model.onnx";
  for (const auto& [target, link] :
       {std::pair{graph, linked_graph}, std::pair{weights, snapshot / "weights.bin"}}) {
    std::error_code ec;
    std::filesystem::create_symlink(target, link, ec);
#ifdef _WIN32
    if (ec == std::error_code{ERROR_PRIVILEGE_NOT_HELD, std::system_category()})
      GTEST_SKIP() << "Cannot create symlink " << link << ": " << ec.message();
#endif
    if (ec == std::errc::operation_not_permitted || ec == std::errc::permission_denied ||
        ec == std::errc::operation_not_supported)
      GTEST_SKIP() << "Cannot create symlink " << link << ": " << ec.message();
    ASSERT_FALSE(ec) << link << ": " << ec.message();
  }

  EXPECT_FALSE(ReadPagedCacheGraphFile(graph).empty());
  EXPECT_TRUE(ReadPagedCacheGraphFile(linked_graph).empty());
  auto file_options = OrtSessionOptions::Create();
  EXPECT_NO_THROW(OrtSession::Create(GetOrtEnv(), linked_graph.c_str(), file_options.get()));
}

TEST(PagedCacheGraphTest, RequiresIsolatedPagedAttentionBindingsAndDirectBlockTable) {
  const std::array keys{std::pair{std::string{"past.key"}, std::string{"present.key"}}};
  const std::array values{std::pair{std::string{"past.value"}, std::string{"present.value"}}};
  const auto node = [](const std::string& table, const std::string& slot_map, const std::string& extra,
                       const std::string& key = "past.key", const std::string& value = "past.value",
                       const std::string& present_key = "present.key", const std::string& present_value = "present.value",
                       const std::string& key_scale = "", const std::string& value_scale = "") {
    std::string bytes = ProtoBytes(4, "PagedAttention") + ProtoBytes(7, "com.microsoft");
    for (const std::string& input : std::vector<std::string>{
             "q", "k", "v", key, value, "cumulative", "past_length", table,
             "", "", slot_map, "", "", "", key_scale, value_scale, "metadata"}) {
      bytes += ProtoBytes(1, input);
    }
    return bytes + ProtoBytes(2, "attention") + ProtoBytes(2, present_key) +
           ProtoBytes(2, present_value) + extra;
  };
  const auto model = [&](const std::string& main_node, const std::string& extra_node = {},
                         const std::vector<std::string>& initializers = {},
                         const std::vector<std::string>& extra_inputs = {},
                         const std::vector<std::string>& extra_outputs = {}) {
    std::string graph = ProtoBytes(1, main_node);
    for (const std::string& init : initializers)
      graph += ProtoBytes(5, ProtoBytes(8, init));
    for (const std::string input : {"past.key", "past.value", "block_table", "other_table"})
      graph += ProtoBytes(11, ProtoValueInfo(input));
    for (const std::string& input : extra_inputs)
      graph += ProtoBytes(11, ProtoValueInfo(input));
    for (const std::string output : {"attention", "present.key", "present.value"})
      graph += ProtoBytes(12, ProtoValueInfo(output));
    for (const std::string& output : extra_outputs)
      graph += ProtoBytes(12, ProtoValueInfo(output));
    if (!extra_node.empty()) graph += ProtoBytes(1, extra_node);
    return ProtoBytes(7, graph);
  };
  const auto accepts = [&](const std::string& bytes) {
    return HasIsolatedPagedCacheBindings(bytes, "block_table", keys, values);
  };
  const auto good = node("block_table", "", "");
  const auto valid = model(good);
  EXPECT_TRUE(accepts(valid));
  EXPECT_FALSE(accepts(model(good, ProtoBytes(4, "Shape") + ProtoBytes(1, "past.key") + ProtoBytes(2, "shape"))));
  EXPECT_FALSE(accepts(model(good, ProtoBytes(4, "Shape") + ProtoBytes(1, "present.value") + ProtoBytes(2, "shape"))));
  EXPECT_FALSE(accepts(model(node("other_table", "", ""))));
  EXPECT_FALSE(accepts(model(node("block_table", "slots", ""))));
  EXPECT_FALSE(accepts(model(node("block_table", "", ProtoBytes(5, ProtoBytes(6, ""))))));
  EXPECT_FALSE(accepts(model(node("block_table", "", "", "past.value", "past.key"))));
  EXPECT_FALSE(accepts(model(node("block_table", "", "", "past.key", "other.value", "present.key", "other.present"),
                             node("block_table", "", "", "other.key", "past.value", "other.present", "present.value"))));
  EXPECT_FALSE(accepts(model(good, good)));
  EXPECT_FALSE(accepts(valid + valid));
  EXPECT_FALSE(accepts({}));
  EXPECT_FALSE(accepts(valid.substr(0, valid.size() - 1)));
  EXPECT_FALSE(accepts(valid + ProtoBytes(20, "")));
  EXPECT_FALSE(accepts(valid + ProtoBytes(25, "")));
  EXPECT_FALSE(accepts(valid + "\x08" + std::string(9, '\x80') + "\x02"));

  // Static per-tensor INT8 KV scale initializers on inputs 14/15 are accepted only when they are
  // pure graph initializers (not inputs, outputs, or node-produced tensors).
  const auto scaled = node("block_table", "", "", "past.key", "past.value", "present.key", "present.value",
                           "k_scale", "v_scale");
  EXPECT_TRUE(accepts(model(scaled, "", {"k_scale", "v_scale"})));
  EXPECT_FALSE(accepts(model(scaled, "", {"k_scale"})));
  EXPECT_FALSE(accepts(model(scaled, "", {"k_scale", "v_scale"}, {"k_scale"})));
  EXPECT_FALSE(accepts(model(scaled, "", {"k_scale", "v_scale"}, {}, {"v_scale"})));
  EXPECT_FALSE(accepts(model(scaled, ProtoBytes(4, "Constant") + ProtoBytes(2, "k_scale"), {"k_scale", "v_scale"})));
}

}  // namespace Generators::test
