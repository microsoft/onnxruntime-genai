// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ep/cuda/session_options.h"
#include "models/env_utils.h"
#include "models/session_options.h"

namespace Generators::test {

namespace {

constexpr size_t kOrtDefault = static_cast<size_t>(-1);

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

std::string SelectionError(const std::vector<std::string>& ids, const std::optional<std::string>& requested,
                           bool hardware_filtered) {
  try {
    SelectCudaDeviceIndex(ids, requested, hardware_filtered);
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return {};
}

}  // namespace

#if USE_CUDA
class CudaBridgeProbeTest : public testing::Test {
 protected:
  const OrtApi* saved_api{};
  OrtApi test_api{};
  inline static bool available{};

  static OrtStatus* ORT_API_CALL Create(OrtCUDAProviderOptionsV2** out) noexcept {
    static int sentinel;
    *out = reinterpret_cast<OrtCUDAProviderOptionsV2*>(&sentinel);
    return nullptr;
  }
  static void ORT_API_CALL Release(OrtCUDAProviderOptionsV2*) noexcept {}

  static OrtStatus* ORT_API_CALL Update(OrtCUDAProviderOptionsV2*, const char* const* keys,
                                        const char* const* values, size_t count) noexcept {
    EXPECT_EQ(count, 1u);
    if (count != 1) return nullptr;  // Empty updates cannot establish provider availability.
    EXPECT_STREQ(keys[0], "device_id");
    EXPECT_STREQ(values[0], "0");
    return available ? nullptr : Ort::api->CreateStatus(ORT_FAIL, "Provider bridge unavailable");
  }

  void SetUp() override {
    saved_api = Ort::api;
    test_api = *saved_api;
    test_api.CreateCUDAProviderOptions = Create;
    test_api.ReleaseCUDAProviderOptions = Release;
    test_api.UpdateCUDAProviderOptions = Update;
    Ort::api = &test_api;
  }
  void TearDown() override { Ort::api = saved_api; }
};

TEST_F(CudaBridgeProbeTest, LoadableBridgeIsAvailable) {
  available = true;
  EXPECT_TRUE(CUDAExecutionProvider::IsProviderBridgeAvailable());
}

TEST_F(CudaBridgeProbeTest, MissingBridgeAllowsPluginFallback) {
  available = false;
  EXPECT_FALSE(CUDAExecutionProvider::IsProviderBridgeAvailable());
}

TEST(CudaProviderRegistrationTest, AvailableBridgeDoesNotAutoRegisterAPlugin) {
  if (!GetEnv("ORT_CUDA_PLUGIN_EP_PATH").empty()) {
    GTEST_SKIP() << "The caller explicitly requested plugin registration";
  }
  if (!FindRegisteredEpDevices("CUDAExecutionProvider").empty()) {
    GTEST_SKIP() << "CUDA is already registered as a plugin";
  }
  if (!CUDAExecutionProvider::IsProviderBridgeAvailable())
    GTEST_SKIP() << "A CUDA provider bridge is unavailable";

  auto session_options = OrtSessionOptions::Create();
  session_options->AddConfigEntry("ep.cuda.gated_delta_net_bf16_precision", "bf16");
  Config config;
  ProviderOptions provider_options;
  provider_options.name = "cuda";
  ASSERT_NE(CUDAExecutionProvider::AppendExecutionProvider(*session_options, provider_options, config), nullptr);
  EXPECT_TRUE(FindRegisteredEpDevices("CUDAExecutionProvider").empty());
}
#endif

class CudaDeviceMetadataTest : public testing::Test {
 protected:
  struct KeyValue {
    const char* key;
    const char* value;
  };
  struct Device {
    const KeyValue* metadata;
    const KeyValue* options;
  };

  const OrtApi* saved_api{};
  OrtApi test_api{};

  static const OrtKeyValuePairs* ORT_API_CALL Metadata(const OrtEpDevice* device) noexcept {
    return reinterpret_cast<const OrtKeyValuePairs*>(reinterpret_cast<const Device*>(device)->metadata);
  }
  static const OrtKeyValuePairs* ORT_API_CALL Options(const OrtEpDevice* device) noexcept {
    return reinterpret_cast<const OrtKeyValuePairs*>(reinterpret_cast<const Device*>(device)->options);
  }
  static void ORT_API_CALL Pairs(const OrtKeyValuePairs* pairs, const char* const** keys,
                                 const char* const** values, size_t* count) noexcept {
    const auto* pair = reinterpret_cast<const KeyValue*>(pairs);
    *keys = &pair->key;
    *values = &pair->value;
    *count = 1;
  }

  void SetUp() override {
    saved_api = Ort::api;
    test_api = *saved_api;
    test_api.EpDevice_EpMetadata = Metadata;
    test_api.EpDevice_EpOptions = Options;
    test_api.GetKeyValuePairs = Pairs;
    Ort::api = &test_api;
  }
  void TearDown() override { Ort::api = saved_api; }

  static std::string ReadId(const char* metadata_id, const char* option_id) {
    const KeyValue metadata{"cuda_device_id", metadata_id};
    const KeyValue options{"device_id", option_id};
    const Device device{metadata_id ? &metadata : nullptr, option_id ? &options : nullptr};
    return GetCudaDeviceIdMetadata(reinterpret_cast<const OrtEpDevice*>(&device));
  }
};

TEST_F(CudaDeviceMetadataTest, PluginOptionsSupplyTheIdWhenMetadataIsAbsent) {
  EXPECT_EQ(ReadId(nullptr, "1"), "1");
}

TEST_F(CudaDeviceMetadataTest, LegacyMetadataStillSuppliesTheId) {
  EXPECT_EQ(ReadId("1", nullptr), "1");
}

TEST_F(CudaDeviceMetadataTest, MetadataTakesPrecedenceOverPluginOptions) {
  EXPECT_EQ(ReadId("1", "0"), "1");
}

TEST_F(CudaDeviceMetadataTest, EmptyMetadataFallsBackToPluginOptions) {
  EXPECT_EQ(ReadId("", "1"), "1");
}

TEST_F(CudaDeviceMetadataTest, MissingMetadataAndOptionsReportNoId) {
  EXPECT_TRUE(ReadId(nullptr, nullptr).empty());
}

TEST_F(CudaDeviceMetadataTest, EmptyPluginOptionsReportNoId) {
  EXPECT_TRUE(ReadId(nullptr, "").empty());
}

TEST_F(CudaDeviceMetadataTest, MultiDigitOrdinalsArePreserved) {
  EXPECT_EQ(ReadId(nullptr, "11"), "11");
}

TEST(CudaArenaOptionTest, StrategyAcceptsTheSymbolicNamesAndNumbers) {
  using CUDAExecutionProvider::ParseArenaOptionValue;
  EXPECT_EQ(ParseArenaOptionValue("arena_extend_strategy", "kNextPowerOfTwo"), 0u);
  EXPECT_EQ(ParseArenaOptionValue("arena_extend_strategy", "kSameAsRequested"), 1u);
  EXPECT_EQ(ParseArenaOptionValue("arena_extend_strategy", "0"), 0u);
  EXPECT_EQ(ParseArenaOptionValue("arena_extend_strategy", "1"), 1u);
  EXPECT_EQ(ParseArenaOptionValue("arena_extend_strategy", "-1"), kOrtDefault);
}

TEST(CudaArenaOptionTest, StrategyRejectsUnknownNames) {
  using CUDAExecutionProvider::ParseArenaOptionValue;
  EXPECT_THROW(ParseArenaOptionValue("arena_extend_strategy", "kSomethingElse"), std::invalid_argument);
  EXPECT_THROW(ParseArenaOptionValue("arena_extend_strategy", "ksameasrequested"), std::invalid_argument);
  EXPECT_THROW(ParseArenaOptionValue("arena_extend_strategy", ""), std::invalid_argument);
}

TEST(CudaArenaOptionTest, EveryByteFieldRejectsTheStrategyNames) {
  using CUDAExecutionProvider::ParseArenaOptionValue;
  for (const char* key : {"max_mem", "initial_chunk_size_bytes", "max_dead_bytes_per_chunk",
                          "initial_growth_chunk_size_bytes"}) {
    for (const char* name : {"kNextPowerOfTwo", "kSameAsRequested"}) {
      try {
        ParseArenaOptionValue(key, name);
        ADD_FAILURE() << key << "=" << name << " must be rejected";
      } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(Contains(error.what(), key)) << error.what();
      }
    }
  }
}

TEST(CudaArenaOptionTest, ByteFieldsKeepValidatedNumericParsing) {
  using CUDAExecutionProvider::ParseArenaOptionValue;
  for (const char* key : {"max_mem", "initial_chunk_size_bytes", "max_dead_bytes_per_chunk",
                          "initial_growth_chunk_size_bytes"}) {
    EXPECT_EQ(ParseArenaOptionValue(key, "0"), 0u) << key;
    EXPECT_EQ(ParseArenaOptionValue(key, "1073741824"), 1073741824u) << key;
    EXPECT_EQ(ParseArenaOptionValue(key, "-1"), kOrtDefault) << key;
    EXPECT_THROW(ParseArenaOptionValue(key, "-2"), std::out_of_range) << key;
    EXPECT_THROW(ParseArenaOptionValue(key, "99999999999999999999"), std::out_of_range) << key;
    EXPECT_THROW(ParseArenaOptionValue(key, "lots"), std::invalid_argument) << key;
  }
}

TEST(CudaArenaOptionTest, ByteFieldsRejectTextAfterTheNumber) {
  using CUDAExecutionProvider::ParseArenaOptionValue;
  for (const char* key : {"max_mem", "initial_chunk_size_bytes", "max_dead_bytes_per_chunk",
                          "initial_growth_chunk_size_bytes", "arena_extend_strategy"}) {
    for (const char* value : {"1GB", "1073741824 ", "12k", "1.5", "0x10", "1e3", "5-", "1 2"}) {
      try {
        ParseArenaOptionValue(key, value);
        ADD_FAILURE() << key << "='" << value << "' must be rejected";
      } catch (const std::invalid_argument& error) {
        EXPECT_TRUE(Contains(error.what(), key)) << error.what();
        EXPECT_TRUE(Contains(error.what(), value)) << error.what();
      }
    }
  }
}

TEST(CudaDeviceSelectionTest, MatchesTheRequestedIdWhateverTheEnumerationOrder) {
  const std::vector<std::string> ids = {"2", "0", "3", "1"};
  EXPECT_EQ(SelectCudaDeviceIndex(ids, std::string("0"), false), 1u);
  EXPECT_EQ(SelectCudaDeviceIndex(ids, std::string("1"), false), 3u);
  EXPECT_EQ(SelectCudaDeviceIndex(ids, std::string("2"), false), 0u);
  EXPECT_EQ(SelectCudaDeviceIndex(ids, std::string("3"), false), 2u);
}

TEST(CudaDeviceSelectionTest, WithoutAnExplicitIdUsesCudaDeviceZeroEvenWhenEnumeratedLater) {
  EXPECT_EQ(SelectCudaDeviceIndex({"1", "0"}, std::nullopt, false), 1u);
  EXPECT_EQ(SelectCudaDeviceIndex({"0", "1"}, std::nullopt, false), 0u);
}

TEST(CudaDeviceSelectionTest, AnAbsentExplicitIdIsRejectedInsteadOfFallingBackToTheFirstDevice) {
  const std::string error = SelectionError({"0", "1"}, std::string("7"), false);
  ASSERT_FALSE(error.empty());
  EXPECT_TRUE(Contains(error, "device_id=7")) << error;
  EXPECT_TRUE(Contains(error, "[0, 1]")) << error;
  EXPECT_FALSE(Contains(error, "device_filtering_options")) << error;
}

TEST(CudaDeviceSelectionTest, HardwareFilteringTakesPrecedenceOverAnExplicitId) {
  // Filtering left only the GPU with CUDA id 1, but the session explicitly asks for GPU 0.
  const std::string conflict = SelectionError({"1"}, std::string("0"), true);
  ASSERT_FALSE(conflict.empty());
  EXPECT_TRUE(Contains(conflict, "device_id=0")) << conflict;
  EXPECT_TRUE(Contains(conflict, "[1]")) << conflict;
  EXPECT_TRUE(Contains(conflict, "device_filtering_options")) << conflict;

  EXPECT_EQ(SelectCudaDeviceIndex({"1"}, std::string("1"), true), 0u);
  EXPECT_EQ(SelectCudaDeviceIndex({"3", "1"}, std::string("1"), true), 1u);
}

TEST(CudaDeviceSelectionTest, HardwareFilteringPicksTheSurvivorWhenNoIdIsRequested) {
  EXPECT_EQ(SelectCudaDeviceIndex({"3", "1"}, std::nullopt, true), 0u);
}

TEST(CudaDeviceSelectionTest, DevicesThatReportNoIdNeverSatisfyAnExplicitId) {
  const std::string error = SelectionError({""}, std::string("0"), false);
  ASSERT_FALSE(error.empty());
  EXPECT_TRUE(Contains(error, "<not reported>")) << error;
  EXPECT_EQ(SelectCudaDeviceIndex({""}, std::nullopt, false), 0u);
}

TEST(CudaDeviceSelectionTest, NoCandidatesIsAnError) {
  EXPECT_THROW(SelectCudaDeviceIndex({}, std::nullopt, false), std::runtime_error);
  EXPECT_THROW(SelectCudaDeviceIndex({}, std::string("0"), false), std::runtime_error);
}

namespace {

ProviderOptions CudaOptions(std::vector<NamedString> entries) {
  ProviderOptions options;
  options.name = "cuda";
  options.options = std::move(entries);
  return options;
}

// The device_id values of the options in order, which is what the stream binding reads (the first non-empty one wins).
std::vector<std::string> DeviceIds(const ProviderOptions& options) {
  std::vector<std::string> ids;
  for (const auto& [key, value] : options.options)
    if (key == "device_id") ids.push_back(value);
  return ids;
}

}  // namespace

TEST(CudaStreamBindingOptionsTest, WithoutAPluginDeviceAnOmittedIdMeansGpuZero) {
  // The provider-bridge EP puts a session that names no device on GPU 0 whatever the calling thread's device is, so
  // the shared stream must be bound to GPU 0 too instead of to the device that happens to be current.
  const auto resolved = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({}), std::nullopt);
  EXPECT_EQ(DeviceIds(resolved), std::vector<std::string>{"0"});

  const auto unrelated = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({{"enable_cuda_graph", "1"}}), std::nullopt);
  EXPECT_EQ(DeviceIds(unrelated), std::vector<std::string>{"0"});
  EXPECT_EQ(unrelated.options.size(), 2u) << "the other options are kept";
  EXPECT_EQ(unrelated.options.front(), (NamedString{"enable_cuda_graph", "1"}));
}

TEST(CudaStreamBindingOptionsTest, AnExplicitIdIsNeverReplaced) {
  for (const auto& plugin_id : {std::optional<std::string>{}, std::optional<std::string>{"0"}, std::optional<std::string>{"3"}, std::optional<std::string>{""}}) {
    const auto resolved = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({{"device_id", "1"}}), plugin_id);
    EXPECT_EQ(DeviceIds(resolved), std::vector<std::string>{"1"}) << "plugin id " << plugin_id.value_or("<none>");
  }
}

TEST(CudaStreamBindingOptionsTest, AnEmptyIdCountsAsOmitted) {
  const auto resolved = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({{"device_id", ""}}), std::nullopt);
  // The first non-empty value is the one that applies.
  const auto ids = DeviceIds(resolved);
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_EQ(ids.back(), "0");

  const auto plugin = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({{"device_id", ""}}), std::string("2"));
  EXPECT_EQ(DeviceIds(plugin).back(), "2");
}

TEST(CudaStreamBindingOptionsTest, ThePluginDeviceFillsAnOmittedId) {
  const auto resolved = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({}), std::string("2"));
  EXPECT_EQ(DeviceIds(resolved), std::vector<std::string>{"2"});
}

TEST(CudaStreamBindingOptionsTest, APluginDeviceThatReportsNoIdAddsNothing) {
  // There is nothing to bind to then; the stream follows the current device as before.
  const auto resolved = CUDAExecutionProvider::ResolveStreamBindingOptions(CudaOptions({{"enable_cuda_graph", "1"}}), std::string());
  EXPECT_TRUE(DeviceIds(resolved).empty());
  EXPECT_EQ(resolved.options.size(), 1u);
}

TEST(SessionOptionsHybridProviderTest, NormalizesProviderNamesInPlace) {
  Config::SessionOptions options;
  options.providers = {"webgpu", "CUDA", "dml"};
  options.provider_options = {{"webgpu", {{"dawnProcTable", "0x1"}}}, {"CUDA", {}}, {"dml", {}}};

  NormalizeSessionOptionsProviderNames(options);

  EXPECT_EQ(options.providers, (std::vector<std::string>{"WebGPU", "cuda", "DML"}));
  ASSERT_EQ(options.provider_options.size(), 3u);
  EXPECT_EQ(options.provider_options[0].name, "WebGPU");
  EXPECT_EQ(options.provider_options[1].name, "cuda");
  EXPECT_EQ(options.provider_options[2].name, "DML");
}

TEST(SessionOptionsHybridProviderTest, PrimaryResolutionHonorsClearedProviders) {
  Config::SessionOptions options;
  options.provider_options = {{"WebGPU", {{"dawnProcTable", "0x1"}}}};

  DeviceInterface* primary_device =
      ResolveSessionDevice(options, /*is_primary_session_options=*/true);
  ASSERT_NE(primary_device, nullptr);
  EXPECT_EQ(primary_device->GetType(), DeviceType::CPU);
}

TEST(SessionOptionsHybridProviderTest, InitProviderOptionsSkipsInactiveDecoderAndMatchesCaseInsensitively) {
  Config config;
  config.model.decoder.session_options.provider_options = {
      {"WebGPU", {{"dawnProcTable", "0xSTALE"}}}};
  // Decoder providers cleared (e.g. via ClearProviders) — retained decoder options are inactive.
  config.model.decoder.session_options.providers.clear();

  Config::SessionOptions encoder_options;
  encoder_options.provider_options = {{"webgpu", {{"dawnProcTable", "0xENCODER"}}}};
  config.model.encoder.session_options = std::move(encoder_options);

  const Config::ProviderOptions* resolved = FindInitSessionProviderOptions(config, "WebGPU");
  ASSERT_NE(resolved, nullptr);
  ASSERT_EQ(resolved->options.size(), 1u);
  EXPECT_EQ(resolved->options[0].first, "dawnProcTable");
  EXPECT_EQ(resolved->options[0].second, "0xENCODER");

  // Once WebGPU is active on the decoder, decoder options take precedence.
  config.model.decoder.session_options.providers = {"webgpu"};
  resolved = FindInitSessionProviderOptions(config, "WebGPU");
  ASSERT_NE(resolved, nullptr);
  ASSERT_EQ(resolved->options.size(), 1u);
  EXPECT_EQ(resolved->options[0].second, "0xSTALE");
}

}  // namespace Generators::test
