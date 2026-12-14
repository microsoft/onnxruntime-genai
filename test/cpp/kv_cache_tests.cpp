// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include "models/io/dynamic_kv_cache.h"
#include "models/io/logits.h"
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

TEST(KvCacheTests, StorageSupportsAdditionalFixedWidthTypes) {
  EXPECT_EQ(Ort::SizeOf(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16), sizeof(uint16_t));
  EXPECT_EQ(Ort::SizeOf(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2), sizeof(uint8_t));
}

TEST(KvCacheTests, BFloat16BeamReorderPreservesValues) {
  auto& device = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  const std::array<int64_t, 4> shape{2, 1, 1, 4};
  auto source = OrtValue::CreateTensor(
      device.GetAllocator(), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto destination = OrtValue::CreateTensor(
      device.GetAllocator(), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto* source_data = source->GetTensorMutableData<Ort::BFloat16_t>();
  for (uint16_t i = 0; i < 8; ++i) source_data[i] = Ort::BFloat16_t{i};

  auto source_span = Generators::KeyValueCacheDetail::WrapKvCacheTensor<Ort::BFloat16_t>(
      device, *source, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto destination_span = Generators::KeyValueCacheDetail::WrapKvCacheTensor<Ort::BFloat16_t>(
      device, *destination, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  const std::array<int32_t, 2> indices{1, 0};
  Generators::KeyValueCacheDetail::CopyReorderedBlocks(
      destination_span, source_span, indices, 4);

  const auto* reordered = destination->GetTensorData<Ort::BFloat16_t>();
  for (uint16_t i = 0; i < 4; ++i) {
    EXPECT_EQ(reordered[i], Ort::BFloat16_t{static_cast<uint16_t>(i + 4)});
    EXPECT_EQ(reordered[i + 4], Ort::BFloat16_t{i});
  }
}

TEST(KvCacheTests, RewindPreservesUint16RowsInUncappedLayers) {
  // Metadata-only ONNX graph: UINT16 inputs k.0 [1,2,s,2] and k.1 [1,1,s,3].
  constexpr uint8_t graph[]{
      0x08, 0x08, 0x3a, 0x84, 0x01, 0x12, 0x02, 0x6b, 0x76,
      0x5a, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x30, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x02,
      0x5a, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x31, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x03,
      0x62, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x30, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x02,
      0x62, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x31, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x03,
      0x42, 0x04, 0x0a, 0x00, 0x10, 0x11};

  auto model = std::make_shared<CacheTestModel>(false);
  auto& config = *model->config_;
  config.model.decoder.sliding_window.reset();
  config.model.decoder.num_hidden_layers = 2;
  config.model.decoder.num_key_value_heads = 2;
  config.model.decoder.head_size = 2;
  config.model.decoder.inputs.past_key_names = "k.%d";
  config.model.decoder.inputs.past_value_names = "v.%d";
  config.model.decoder.outputs.present_key_names = "pk.%d";
  config.model.decoder.outputs.present_value_names = "pv.%d";
  config.search.batch_size = 1;
  config.search.num_beams = 1;
  config.search.past_present_share_buffer = false;
  auto session = OrtSession::Create(Generators::GetOrtEnv(), graph, sizeof(graph), model->session_options_.get());
  model->session_info_.Add(*session);

  struct CacheTestState : Generators::State {
    using State::State;
    Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                      Generators::DeviceSpan<int32_t>) override { return {}; }
  };
  auto params = std::make_shared<Generators::GeneratorParams>(*model);
  CacheTestState state{*params, *model};
  Generators::DynamicKeyValueCache cache{state};
  cache.Add();
  cache.Update({}, 4);

  auto& presents = cache.GetPresents();
  ASSERT_EQ(presents.size(), 4u);
  for (size_t tensor = 0; tensor < presents.size(); ++tensor) {
    auto& present = *presents[tensor];
    auto* data = present.GetTensorMutableData<uint16_t>();
    auto count = present.GetTensorTypeAndShapeInfo()->GetElementCount();
    for (size_t i = 0; i < count; ++i)
      data[i] = static_cast<uint16_t>(0x8100 + tensor * 0x10 + i);
  }

  EXPECT_THROW(cache.RewindTo(4), std::runtime_error);
  cache.RewindTo(2);
  const std::array<const char*, 4> names{"k.0", "v.0", "k.1", "v.1"};
  for (size_t tensor = 0; tensor < names.size(); ++tensor) {
    const auto* past = state.GetInput(names[tensor]);
    ASSERT_NE(past, nullptr);
    auto info = past->GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info->GetShape(), (tensor < 2 ? std::vector<int64_t>{1, 2, 2, 2}
                                            : std::vector<int64_t>{1, 1, 2, 3}));
    EXPECT_EQ(info->GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    auto* data = past->GetTensorData<uint16_t>();
    const auto base = static_cast<uint16_t>(0x8100 + tensor * 0x10);
    for (size_t i = 0; i < info->GetElementCount(); ++i) {
      const auto source_index = tensor < 2 && i >= 4 ? i + 4 : i;
      EXPECT_EQ(data[i], static_cast<uint16_t>(base + source_index));
    }
  }
}

TEST(LogitsTests, ValidatesSupportedElementTypes) {
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  EXPECT_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8), std::runtime_error);
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
