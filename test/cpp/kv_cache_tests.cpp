// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <filesystem>

#include <gtest/gtest.h>
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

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

TEST(KvCacheTests, ComposeKeyValueNameAcceptsExactlyOneDecimalPlaceholder) {
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%d.key", 3), "past.3.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("%d_suffix", -7), "-7_suffix");
}

TEST(KvCacheTests, ComposeKeyValueNamePreservesSupportedIndexedNameFormats) {
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%02d.key", 3), "past.03.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%03d.key", 1234), "past.1234.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%03d.key", -1), "past.-01.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%3d.key", 7), "past.  7.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("past.%i.key", 5), "past.5.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("100%%.%d.key", 2), "100%.2.key");
  EXPECT_EQ(Generators::ComposeKeyValueName("%%%d%%", 4), "%4%");
  EXPECT_EQ(Generators::ComposeKeyValueName("past_key", 0), "past_key");
  EXPECT_EQ(Generators::ComposeKeyValueName("past%%key", 0), "past%key");
}

TEST(KvCacheTests, ComposeKeyValueNameRejectsUnsafeFormatSyntax) {
  for (const std::string_view value : {
           "past_%",
           "past_%%%",
           "past_%n",
           "past_%s",
           "past_%p",
           "past_%x",
           "past_%ld",
           "past_%-3d",
           "past_%+d",
           "past_%.2d",
           "past_%*d",
           "past_%999d",
           "past_%d%s",
           "past_%d%n",
           "past_%d_%d",
           "past_%02d_%i",
       }) {
    EXPECT_THROW(
        Generators::ComposeKeyValueName(std::string{value}, 3),
        std::runtime_error)
        << value;
    EXPECT_THROW(Generators::ValidateIndexedNameTemplate(value, "test name"), std::runtime_error) << value;
  }
}

TEST(KvCacheTests, IndexedNameTemplatesRejectEmbeddedNul) {
  const std::string in_prefix{"past\0.%d.key", 12};
  const std::string in_suffix{"past.%d.key\0x", 13};
  const std::string trailing{"past.%d.key\0", 12};
  for (const auto& value : {in_prefix, in_suffix, trailing}) {
    EXPECT_THROW(Generators::ComposeKeyValueName(value, 3), std::runtime_error);
    EXPECT_THROW(Generators::ValidateIndexedNameTemplate(value, "test name"), std::runtime_error);
    EXPECT_THROW(Generators::DiscoverIndexedNameLayers(value, {"past.3.key"}, "test name"), std::runtime_error);
  }
}

TEST(KvCacheTests, IndexedNameDiscoveryValidatesTemplateBeforeMatching) {
  // A malformed template must fail even when no session name could match, rather than look like absent state.
  EXPECT_THROW(Generators::DiscoverIndexedNameLayers("past.%s.key", {}, "test name"), std::runtime_error);
  EXPECT_THROW(Generators::DiscoverIndexedNameLayers("past.%d.%d", {"past.1.2"}, "test name"), std::runtime_error);

  // An empty template disables the state.
  EXPECT_NO_THROW(Generators::ValidateIndexedNameTemplate("", "test name"));
  EXPECT_TRUE(Generators::DiscoverIndexedNameLayers("", {"past.1.key"}, "test name").empty());
  EXPECT_TRUE(Generators::DiscoverIndexedNameLayers("past_key", {"past_key"}, "test name").empty());
}

TEST(KvCacheTests, IndexedNameDiscoveryMatchesComposedNames) {
  const std::vector<std::string> names{
      "ple%.10.token", "other", "ple%.02.token", "ple%.2.token", "ple%.xx.token", "ple%..token"};
  EXPECT_EQ(Generators::DiscoverIndexedNameLayers("ple%%.%02d.token", names, "test name"),
            (std::vector<int>{2, 10}));
  EXPECT_EQ(Generators::DiscoverIndexedNameLayers("ple%%.%d.token", names, "test name"),
            (std::vector<int>{2, 10}));
  for (int layer : Generators::DiscoverIndexedNameLayers("ple%%.%02d.token", names, "test name")) {
    const auto name = Generators::ComposeKeyValueName("ple%%.%02d.token", layer);
    EXPECT_NE(std::find(names.begin(), names.end(), name), names.end()) << name;
  }
}

TEST(KvCacheTests, IndexedNameDiscoveryAcceptsWideZeroPaddedLayerIndices) {
  EXPECT_EQ(Generators::DiscoverIndexedNameLayers(
                "past.%010d.key", {"past.0000000002.key", "past.9999999999.key"}, "test name"),
            (std::vector<int>{2}));
}

TEST(KvCacheTests, ComposeKeyValueNamePreservesLengthLimits) {
  EXPECT_EQ(Generators::ComposeKeyValueName(std::string(62, 'a') + "%d", 3).size(), 63u);
  EXPECT_THROW(
      Generators::ComposeKeyValueName(std::string(63, 'a') + "%d", 3),
      std::runtime_error);
  EXPECT_EQ(Generators::ComposeKeyValueName(std::string(126, 'a') + "%d", 3, 128, "test name").size(), 127u);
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

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
