// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <filesystem>

#include <gtest/gtest.h>

#include "models/io/shared_kv_cache.h"
#include "telemetry_test_environment.h"

namespace {

std::unique_ptr<Generators::Config> MakeConfig(bool is_pipeline) {
  auto config = std::make_unique<Generators::Config>();
  config->model.decoder.sliding_window.emplace();
  config->model.decoder.sliding_window->window_size = 64;
  if (is_pipeline)
    config->model.decoder.pipeline.emplace_back();
  return config;
}

struct CacheTestModel : Generators::Model {
  explicit CacheTestModel(bool is_pipeline) : Model{MakeConfig(is_pipeline)} {}

  std::unique_ptr<Generators::State> CreateState(
      Generators::DeviceSpan<int32_t>, const Generators::GeneratorParams&) const override {
    return nullptr;
  }
};

struct CacheTestState : Generators::State {
  CacheTestState(const Generators::GeneratorParams& params, const Generators::Model& model)
      : State{params, model} {}

  Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                    Generators::DeviceSpan<int32_t>) override {
    return {};
  }
};

TEST(KvCacheTests, UsesDeviceWindowSizeForSingleSessionModel) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  EXPECT_TRUE(Generators::UsesNonRewindableWindowedKeyValueCache(
      model, model.config_->model.decoder));
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 80);
}

TEST(KvCacheTests, IgnoresTopLevelDeviceWindowSizeForPipelineModel) {
  CacheTestModel model{true};
  Generators::Config::Search search;
  EXPECT_FALSE(Generators::UsesNonRewindableWindowedKeyValueCache(
      model, model.config_->model.decoder));
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 0);
}

TEST(KvCacheTests, KeepsFullWindowWhenMaxLengthIsShorter) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  for (const int max_length : {16, 63, 64}) {
    EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, max_length), 64);
  }
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 70), 70);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 80), 80);

  model.config_->model.decoder.sliding_window.reset();
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);
}

TEST(KvCacheTests, LimitsSlackWithoutTruncatingWindow) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  search.chunk_size = 33;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 80), 80);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 96);

  model.config_->model.decoder.sliding_window->cache_slack = 48;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 100), 100);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 112);
}

// Packages exported before the builder omitted sliding_window for full-attention graphs still carry
// e.g. Phi-4-mini's window_size 262144 with no layers. A short request must not be sized to that window.
TEST(KvCacheTests, TreatsWindowLongerThanContextAsFullAttention) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  auto& sliding_window = *model.config_->model.decoder.sliding_window;
  model.config_->model.context_length = 131072;

  sliding_window.window_size = 262144;
  ASSERT_TRUE(sliding_window.layers.empty());
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 131072), 0);

  // A window exactly as long as the context cannot evict either.
  sliding_window.window_size = 131072;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);

  // A window shorter than the context is a real sliding window and keeps the GQA minimum.
  sliding_window.window_size = 64;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 80);

  // Without a known context length the window is trusted as before.
  model.config_->model.context_length = 0;
  sliding_window.window_size = 262144;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 262144);
}

TEST(KvCacheTests, AllocatesFullAndSlidingCachesWithGraphDerivedHeadShapes) {
  struct TestCase {
    bool windowed;
    bool explicit_layers;
    int max_length;
    int capacity;
    int window_size = 64;
    int context_length = 0;
  };
  for (const auto& test : {TestCase{false, false, 200, 200},
                           TestCase{true, false, 16, 64},
                           TestCase{true, true, 16, 64},
                           // Legacy full-attention package: stale window metadata, bounded by max_length.
                           TestCase{true, false, 200, 200, 262144, 131072},
                           // Real sliding window with a short max_length keeps the full window.
                           TestCase{true, true, 200, 80, 64, 131072}}) {
    SCOPED_TRACE(test.windowed);
    SCOPED_TRACE(test.explicit_layers);
    SCOPED_TRACE(test.window_size);
    CacheTestModel model{false};
    auto& decoder = model.config_->model.decoder;
    model.config_->model.context_length = test.context_length;
    if (decoder.sliding_window)
      decoder.sliding_window->window_size = test.window_size;
    decoder.num_hidden_layers = 1;
    decoder.num_key_value_heads = 1;
    decoder.head_size = 128;
    if (!test.windowed)
      decoder.sliding_window.reset();
    else if (test.explicit_layers)
      decoder.sliding_window->layers = {0};
    auto session = OrtSession::Create(
        Generators::GetOrtEnv(), std::filesystem::path{MODEL_PATH "gemma4/dummy_text.onnx"}.c_str(),
        model.session_options_.get());
    model.session_info_.Add(*session);
    auto params = std::make_shared<Generators::GeneratorParams>(*model.config_);
    params->search.max_length = test.max_length;
    params->search.past_present_share_buffer = true;
    CacheTestState state{*params, model};
    Generators::SharedKeyValueCache cache{state};

    ASSERT_EQ(cache.GetPresents().size(), 2U);
    for (const auto& present : cache.GetPresents()) {
      EXPECT_EQ(present->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{1, 4, test.capacity, 256}));
    }
    cache.Update({}, 16);
    EXPECT_NO_THROW(cache.RewindTo(4));
  }
}

TEST(KvCacheTests, QnnSkipsRedundantKvZeroingWhileCpuPreservesDefaultZeroPolicy) {
  EXPECT_TRUE(Generators::GetDeviceInterface(Generators::DeviceType::CPU)->ShouldZeroKeyValueCacheTensors());
  EXPECT_FALSE(Generators::GetDeviceInterface(Generators::DeviceType::QnnHtp)->ShouldZeroKeyValueCacheTensors());
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
