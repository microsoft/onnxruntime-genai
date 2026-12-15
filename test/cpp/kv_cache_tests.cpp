// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <cstring>
#include <filesystem>

#include <gtest/gtest.h>

#include "models/io/dynamic_kv_cache.h"
#include "models/io/logits.h"
#include "models/io/shared_kv_cache.h"
#include "search.h"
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

TEST(KvCacheTests, BeamReorderAndRewindPreserveUint16RowsInUncappedLayers) {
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
  config.search.num_beams = 2;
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
    const size_t elements_per_beam = count / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      for (size_t i = 0; i < elements_per_beam; ++i) {
        data[beam * elements_per_beam + i] =
            static_cast<uint16_t>(0x8100 + tensor * 0x100 + beam * 0x40 + i);
      }
    }
  }

  EXPECT_THROW(cache.RewindTo(4), std::runtime_error);
  auto& cpu_device = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  const std::array<int64_t, 1> beam_indices_shape{2};
  auto beam_indices_value = OrtValue::CreateTensor(
      cpu_device.GetAllocator(), beam_indices_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  auto* beam_indices_data = beam_indices_value->GetTensorMutableData<int32_t>();
  beam_indices_data[0] = 1;
  beam_indices_data[1] = 0;
  auto beam_indices = Generators::WrapTensor<int32_t>(cpu_device, *beam_indices_value);
  cache.Update(beam_indices, 4);

  const std::array<const char*, 4> names{"k.0", "v.0", "k.1", "v.1"};
  for (size_t tensor = 0; tensor < names.size(); ++tensor) {
    const auto* reordered_past = state.GetInput(names[tensor]);
    ASSERT_NE(reordered_past, nullptr);
    auto info = reordered_past->GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info->GetShape(), (tensor < 2 ? std::vector<int64_t>{2, 2, 4, 2}
                                            : std::vector<int64_t>{2, 1, 4, 3}));
    EXPECT_EQ(info->GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    const auto* data = reordered_past->GetTensorData<uint16_t>();
    const size_t elements_per_beam = info->GetElementCount() / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      const size_t source_beam = 1 - beam;
      const auto expected_base = static_cast<uint16_t>(
          0x8100 + tensor * 0x100 + source_beam * 0x40);
      for (size_t i = 0; i < elements_per_beam; ++i) {
        EXPECT_EQ(data[beam * elements_per_beam + i],
                  static_cast<uint16_t>(expected_base + i));
      }
    }
  }

  for (size_t tensor = 0; tensor < presents.size(); ++tensor) {
    auto& present = *presents[tensor];
    auto* data = present.GetTensorMutableData<uint16_t>();
    const auto count = present.GetTensorTypeAndShapeInfo()->GetElementCount();
    const size_t elements_per_beam = count / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      for (size_t i = 0; i < elements_per_beam; ++i) {
        data[beam * elements_per_beam + i] =
            static_cast<uint16_t>(0x9100 + tensor * 0x100 + beam * 0x40 + i);
      }
    }
  }

  cache.RewindTo(2);
  for (size_t tensor = 0; tensor < names.size(); ++tensor) {
    const auto* past = state.GetInput(names[tensor]);
    ASSERT_NE(past, nullptr);
    auto info = past->GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info->GetShape(), (tensor < 2 ? std::vector<int64_t>{2, 2, 2, 2}
                                            : std::vector<int64_t>{2, 1, 2, 3}));
    EXPECT_EQ(info->GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    const auto* data = past->GetTensorData<uint16_t>();
    const size_t head_count = tensor < 2 ? 2 : 1;
    const size_t head_size = tensor < 2 ? 2 : 3;
    const size_t target_elements_per_beam = head_count * 2 * head_size;
    for (size_t beam = 0; beam < 2; ++beam) {
      const auto base = static_cast<uint16_t>(0x9100 + tensor * 0x100 + beam * 0x40);
      for (size_t head = 0; head < head_count; ++head) {
        for (size_t token = 0; token < 2; ++token) {
          for (size_t feature = 0; feature < head_size; ++feature) {
            const size_t target_index =
                beam * target_elements_per_beam + head * 2 * head_size + token * head_size + feature;
            const size_t source_index =
                head * 4 * head_size + token * head_size + feature;
            EXPECT_EQ(data[target_index], static_cast<uint16_t>(base + source_index));
          }
        }
      }
    }
  }
}

TEST(LogitsTests, ValidatesSupportedElementTypes) {
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  EXPECT_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8), std::runtime_error);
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

TEST(KvCacheTests, PreservesDefaultZeroPolicyOnCpuAndQnnDevices) {
  EXPECT_TRUE(Generators::GetDeviceInterface(Generators::DeviceType::CPU)->ShouldZeroKeyValueCacheTensors());
  EXPECT_TRUE(Generators::GetDeviceInterface(Generators::DeviceType::QnnHtp)->ShouldZeroKeyValueCacheTensors());
}

TEST(KvCacheTests, ZerosUnboundedSharedCachesAndSkipsBoundedPastSeqLenCaches) {
  struct ZeroCountingBuffer final : Generators::DeviceBuffer {
    ZeroCountingBuffer(void* p, size_t size, size_t& zero_calls) : zero_calls_{zero_calls} {
      size_in_bytes_ = size;
      p_cpu_ = p_device_ = static_cast<uint8_t*>(p);
    }
    const char* GetType() const override { return "cpu-counting"; }
    void AllocateCpu() override {}
    void CopyDeviceToCpu() override {}
    void CopyCpuToDevice() override {}
    void CopyFrom(size_t, Generators::DeviceBuffer&, size_t, size_t) override {}
    void Zero() override {
      ++zero_calls_;
      std::memset(p_device_, 0, size_in_bytes_);
    }
    size_t& zero_calls_;
  };

  struct ZeroCountingDevice final : Generators::DeviceInterface {
    Generators::DeviceInterface* base{Generators::GetDeviceInterface(Generators::DeviceType::CPU)};
    size_t zero_calls{};

    Generators::DeviceType GetType() const override { return Generators::DeviceType::CPU; }
    bool IsHostAccessible() const override { return true; }
    void InitOrt(const OrtApi&, Ort::Allocator&) override {}
    Ort::Allocator& GetAllocator() override { return base->GetAllocator(); }
    std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return base->GetMemoryInfo(); }
    std::string GetExecutionProviderName() const override { return base->GetExecutionProviderName(); }
    std::shared_ptr<Generators::DeviceBuffer> AllocateBase(size_t size) override {
      return base->AllocateBase(size);
    }
    std::shared_ptr<Generators::DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
      return std::make_shared<ZeroCountingBuffer>(p, size, zero_calls);
    }
    std::unique_ptr<Generators::Search> CreateGreedy(const Generators::GeneratorParams& p) override {
      return base->CreateGreedy(p);
    }
    std::unique_ptr<Generators::Search> CreateBeam(const Generators::GeneratorParams& p) override {
      return base->CreateBeam(p);
    }
    std::unique_ptr<Generators::KeyValueCache> CreateKeyValueCache(Generators::State& s) override {
      return base->CreateKeyValueCache(s);
    }
    void Synchronize() override {}
  };

  // dummy_text.onnx declares inputs: inputs_embeds, attention_mask, position_ids, past_key_values.0.{key,value}.
  auto count_zero_calls = [&](std::string past_seq_name,
                              std::string total_seq_name,
                              std::string current_seq_name,
                              bool slide_inputs) {
    CacheTestModel model{true};
    auto& decoder = model.config_->model.decoder;
    decoder.num_hidden_layers = 1;
    decoder.num_key_value_heads = 1;
    decoder.head_size = 128;
    decoder.inputs.past_sequence_length = std::move(past_seq_name);
    decoder.inputs.total_sequence_length = std::move(total_seq_name);
    decoder.inputs.current_sequence_length = std::move(current_seq_name);
    if (slide_inputs) {
      decoder.sliding_window->slide_inputs = true;
      decoder.sliding_window->slide_key_value_cache = false;
    } else {
      decoder.sliding_window.reset();
    }

    auto session = OrtSession::Create(
        Generators::GetOrtEnv(), std::filesystem::path{MODEL_PATH "gemma4/dummy_text.onnx"}.c_str(),
        model.session_options_.get());
    model.session_info_.Add(*session);

    ZeroCountingDevice counting_device;
    model.p_device_kvcache_ = &counting_device;

    auto params = std::make_shared<Generators::GeneratorParams>(*model.config_);
    params->search.max_length = 16;
    params->search.past_present_share_buffer = true;
    CacheTestState state{*params, model};
    Generators::SharedKeyValueCache cache{state};
    return counting_device.zero_calls;
  };

  // 1. Standard attention_mask-only model zeros both K and V tensors.
  EXPECT_EQ(count_zero_calls("past_sequence_length", "total_sequence_length", "", false), 2U);
  // 2. Unpaired past_sequence_length (e.g. IndexerCache) still zeros attention KV tensors.
  EXPECT_EQ(count_zero_calls("position_ids", "total_sequence_length", "", false), 2U);
  // 3. past_sequence_length + total_sequence_length without slide_inputs still zeros attention KV tensors.
  EXPECT_EQ(count_zero_calls("position_ids", "attention_mask", "", false), 2U);
  // 4. Windowed slide_inputs with past_sequence_length + total_sequence_length skips redundant host Zero().
  EXPECT_EQ(count_zero_calls("position_ids", "attention_mask", "", true), 0U);
  // 5. DefaultInputIDs-style past_sequence_length + current_sequence_length skips redundant host Zero().
  EXPECT_EQ(count_zero_calls("position_ids", "total_sequence_length", "attention_mask", false), 0U);
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
