// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

#include "models/io/static_kv_cache.h"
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

TEST(KvCacheTests, ComposeKeyValueNamePreservesLengthLimits) {
  EXPECT_EQ(Generators::ComposeKeyValueName(std::string(62, 'a') + "%d", 3).size(), 63u);
  EXPECT_THROW(
      Generators::ComposeKeyValueName(std::string(63, 'a') + "%d", 3),
      std::runtime_error);
  EXPECT_EQ(Generators::ComposeKeyValueName(std::string(126, 'a') + "%d", 3, 128, "test name").size(), 127u);
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
