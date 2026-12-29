// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Each state allocates against the device of the session it drives, never the decoder's
// (see SessionCanAccess).

#include <algorithm>
#include <memory>

#include <gtest/gtest.h>

#include "models/model.h"
#include "models/multi_modal.h"
#include "models/io/embeddings.h"
#include "models/io/hidden_states.h"

namespace {

TEST(MultiModalDevicePlacementTests, HipEpPairsEachQwenInstanceBeforeCreatingVision) {
  Ort::InitApi();
  using Generators::DeviceType;
  auto read = [](OrtSessionOptions& options, const char* key) {
    size_t size{};
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, nullptr, &size));
    std::string value(size, '\0');
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, value.data(), &size));
    return std::string(value.c_str());
  };
  for (const auto* type : {"qwen3_5", "qwen3_5_moe", "qwen4_exp"}) {
    auto pair = [&] {
      auto decoder = OrtSessionOptions::Create();
      auto vision = OrtSessionOptions::Create();
      EXPECT_TRUE(Generators::ConfigureHipEpVisionPair(type, DeviceType::AMDGPU, DeviceType::AMDGPU,
                                                       *decoder, *vision));
      const auto id = read(*decoder, "hip_ep.decoder_id");
      EXPECT_FALSE(id.empty());
      EXPECT_EQ(id, read(*vision, "hip_ep.vision_for"));
      EXPECT_FALSE(vision->HasConfigEntry("hip_ep.decoder_id"));
      EXPECT_FALSE(decoder->HasConfigEntry("hip_ep.vision_for"));
      return id;
    };
    const auto first = pair();
    EXPECT_NE(first, pair()) << type;
  }
}

TEST(MultiModalDevicePlacementTests, UnpairedSessionsKeepVisionFirst) {
  Ort::InitApi();
  using Generators::DeviceType;
  auto check = [](const char* type, DeviceType text, DeviceType image) {
    auto decoder = OrtSessionOptions::Create();
    auto vision = OrtSessionOptions::Create();
    EXPECT_FALSE(Generators::ConfigureHipEpVisionPair(type, text, image, *decoder, *vision));
    EXPECT_FALSE(decoder->HasConfigEntry("hip_ep.decoder_id"));
    EXPECT_FALSE(vision->HasConfigEntry("hip_ep.vision_for"));
  };
  check("qwen4_exp", DeviceType::CPU, DeviceType::CPU);
  check("qwen3_5_moe", DeviceType::CPU, DeviceType::AMDGPU);
  check("qwen3_5", DeviceType::AMDGPU, DeviceType::CPU);
  check("gemma4", DeviceType::AMDGPU, DeviceType::AMDGPU);
}

struct PlacementTestModel : Generators::Model {
  PlacementTestModel() : Model{std::make_unique<Generators::Config>()} {}

  std::unique_ptr<Generators::State> CreateState(
      Generators::DeviceSpan<int32_t>, const Generators::GeneratorParams&) const override {
    return nullptr;
  }
};

struct PlacementTestState : Generators::State {
  PlacementTestState(const Generators::GeneratorParams& params, const Generators::Model& model,
                     Generators::DeviceInterface* session_device)
      : State{params, model, session_device} {}

  Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                    Generators::DeviceSpan<int32_t>) override {
    return {};
  }
};

TEST(MultiModalDevicePlacementTests, HiddenStateWidthUsesGraphOrLegacyConfigFallback) {
  for (const auto* variant : {"symbolic", "static"}) {
    auto model = Generators::CreateModel(Generators::GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
    auto session = model->CreateSession(
        Generators::GetOrtEnv(), std::string{"../synthetic-rotary-history/hidden-"} + variant + ".onnx",
        model->session_options_.get());
    model->session_info_ = Generators::SessionInfo{};
    model->session_info_.Add(*session);
    model->config_->model.decoder.inputs.hidden_states = "hidden_states";
    model->config_->model.decoder.outputs.hidden_states = "hidden_states_out";
    model->config_->model.decoder.hidden_size = 8;
    auto params = Generators::CreateGeneratorParams(*model);
    PlacementTestState state{*params, *model, nullptr};
    Generators::HiddenStatesInputs input{state};
    Generators::HiddenStatesOutputs output{state};
    input.Add();
    output.Add();
    const int64_t width = std::string_view{variant} == "symbolic" ? 8 : 16;
    auto source = OrtValue::CreateTensor<float>(model->allocator_cpu_, std::array<int64_t, 3>{1, 2, width});
    std::fill_n(source->GetTensorMutableData<float>(), 2 * width, 0.0f);
    input.SetValue(source.get());
    input.Update(2);
    output.Update(2);
    EXPECT_EQ(state.inputs_.back()->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{1, 2, width}));
    EXPECT_EQ(state.outputs_.back()->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{1, 2, width}));
    if (width == 8) {
      model->config_->model.decoder.hidden_size = 0;
      EXPECT_THROW(Generators::HiddenStatesInputs{state}, std::runtime_error);
      EXPECT_THROW(Generators::HiddenStatesOutputs{state}, std::runtime_error);
    }
  }
}

TEST(MultiModalDevicePlacementTests, SessionCanAccessOnlyHostOrItsOwnMemory) {
  auto& cpu = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  auto& gpu = *Generators::GetDeviceInterface(Generators::DeviceType::WEBGPU);

  EXPECT_TRUE(Generators::SessionCanAccess(cpu, cpu));
  EXPECT_TRUE(Generators::SessionCanAccess(gpu, gpu));
  // Host memory is always reachable: ORT copies it to and from the session's own device.
  EXPECT_TRUE(Generators::SessionCanAccess(gpu, cpu));
  // A CPU-EP session has no data transfer for device memory, which is the case that corrupts
  // the heap when the buffer is bound anyway.
  EXPECT_FALSE(Generators::SessionCanAccess(cpu, gpu));
}

TEST(MultiModalDevicePlacementTests, SessionCanAccessHostAccessibleDeviceMemory) {
  auto& cpu = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  // OpenVINO allocates from the CPU interface and QNN from shared memory: host memory that a CPU
  // session writes in place, so binding it needs no staging copy.
  EXPECT_TRUE(Generators::SessionCanAccess(cpu, *Generators::GetDeviceInterface(Generators::DeviceType::OpenVINO)));
  EXPECT_TRUE(Generators::SessionCanAccess(cpu, *Generators::GetDeviceInterface(Generators::DeviceType::QnnHtp)));
}

TEST(MultiModalDevicePlacementTests, StateDefaultsToTheModelDevices) {
  auto model = std::make_shared<PlacementTestModel>();
  auto params = std::make_shared<Generators::GeneratorParams>(*model);
  // A CPU model has p_device_inputs_ == p_device_, which would hide a state that picks the wrong one.
  model->p_device_inputs_ = Generators::GetDeviceInterface(Generators::DeviceType::WEBGPU);

  PlacementTestState state{*params, *model, nullptr};

  EXPECT_EQ(state.p_session_device_, model->p_device_);
  EXPECT_EQ(state.p_session_device_inputs_, model->p_device_inputs_);
}

TEST(MultiModalDevicePlacementTests, StateOnAnotherDeviceKeepsItsOwnInputsDevice) {
  auto model = std::make_shared<PlacementTestModel>();
  auto params = std::make_shared<Generators::GeneratorParams>(*model);
  auto* elsewhere = Generators::GetDeviceInterface(Generators::DeviceType::WEBGPU);
  ASSERT_NE(elsewhere, model->p_device_);

  PlacementTestState state{*params, *model, elsewhere};

  EXPECT_EQ(state.p_session_device_, elsewhere);
  // p_device_inputs_ was picked for the *model's* device, so a session that runs somewhere else
  // must not allocate its inputs from it.
  EXPECT_EQ(state.p_session_device_inputs_, elsewhere);
}

// Uncaptured prefills and chunk views must preserve the persistent graph-capture decode buffer.
TEST(MultiModalDevicePlacementTests, EmbeddingsPreserveCapturedDecodeBufferAcrossPrefills) {
  Ort::InitApi();
  auto model = Generators::CreateModel(Generators::GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = Generators::CreateGeneratorParams(*model);
  params->use_graph_capture = true;
  params->max_graph_capture_length = 3;
  PlacementTestState state{*params, *model, nullptr};
  const auto& name = model->config_->model.decoder.inputs.input_ids;

  for (int64_t hidden_size : {32, 128}) {
    Generators::Embeddings embeddings(state, Generators::Embeddings::Mode::Input, name, hidden_size);
    embeddings.Add();
    embeddings.UpdateSequenceLength(8);
    std::array<void*, 3> captured_buffers{};
    for (size_t length = 1; length <= captured_buffers.size(); ++length) {
      embeddings.UpdateSequenceLength(length);
      captured_buffers[length - 1] = embeddings.Get()->GetTensorMutableRawData();
    }
    embeddings.UpdateSequenceLength(1);
    void* decode_buffer = embeddings.Get()->GetTensorMutableRawData();

    for (size_t prompt_length : {4, 19, 2}) {
      embeddings.UpdateSequenceLength(prompt_length);
      auto competing_buffer = OrtValue::CreateTensor(
          state.p_session_device_inputs_->GetAllocator(),
          std::array<int64_t, 3>{1, 1, hidden_size},
          model->session_info_.GetInputDataType(name));
      EXPECT_NE(competing_buffer->GetTensorMutableRawData(), decode_buffer);
      auto* prefill_tensor = embeddings.Get();
      embeddings.UseChunkView(1, prompt_length - 1);
      EXPECT_EQ(state.inputs_.back()->GetTensorTypeAndShapeInfo()->GetShape(),
                (std::vector<int64_t>{1, static_cast<int64_t>(prompt_length - 1), hidden_size}));
      embeddings.RestoreFullView();
      EXPECT_EQ(state.inputs_.back(), prefill_tensor);
      embeddings.UpdateSequenceLength(1);
      EXPECT_EQ(embeddings.Get()->GetTensorMutableRawData(), decode_buffer);
      EXPECT_EQ(state.inputs_.back(), embeddings.Get());
      for (size_t length = 1; length <= captured_buffers.size(); ++length) {
        embeddings.UpdateSequenceLength(length);
        EXPECT_EQ(embeddings.Get()->GetTensorMutableRawData(), captured_buffers[length - 1]);
      }
    }
  }
}

TEST(MultiModalDevicePlacementTests, EmbeddingsPreserveAdditionalFeatureDimension) {
  Ort::InitApi();
  auto model = Generators::CreateModel(Generators::GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  auto params = Generators::CreateGeneratorParams(*model);
  PlacementTestState state{*params, *model, nullptr};
  const auto& name = model->config_->model.decoder.inputs.input_ids;

  Generators::Embeddings embeddings(
      state, Generators::Embeddings::Mode::Input, name, /*hidden_size=*/256, /*feature_count=*/35);
  embeddings.Add();
  embeddings.UpdateSequenceLength(4);
  EXPECT_EQ(embeddings.GetShape(), (std::vector<int64_t>{1, 4, 35, 256}));
  EXPECT_EQ(embeddings.Get()->GetTensorTypeAndShapeInfo()->GetShape(),
            (std::vector<int64_t>{1, 4, 35, 256}));

  embeddings.UseChunkView(1, 2);
  EXPECT_EQ(state.inputs_.back()->GetTensorTypeAndShapeInfo()->GetShape(),
            (std::vector<int64_t>{1, 2, 35, 256}));
  embeddings.RestoreFullView();
  EXPECT_EQ(state.inputs_.back(), embeddings.Get());
}

// Plugin execution providers reject OrtMemTypeCPU views, and a host description would misplace device features.
TEST(MultiModalDevicePlacementTests, TensorViewsKeepTheSourceMemoryInfo) {
  Ort::InitApi();
  auto& allocator = Generators::GetDeviceInterface(Generators::DeviceType::CPU)->GetAllocator();
  auto source = OrtValue::CreateTensor<int64_t>(allocator, std::array<int64_t, 2>{2, 3});

  auto view = source->CreateTensorView(3 * sizeof(int64_t), 3 * sizeof(int64_t),
                                       std::array<int64_t, 2>{1, 3}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);

  EXPECT_EQ(view->GetTensorMemoryInfo().GetMemoryType(), OrtMemTypeDefault);
  EXPECT_TRUE(view->GetTensorMemoryInfo() == source->GetTensorMemoryInfo());
  EXPECT_EQ(view->GetTensorData<int64_t>(), source->GetTensorData<int64_t>() + 3);
}

TEST(MultiModalDevicePlacementTests, TensorViewsKeepDeviceIdentity) {
  Ort::InitApi();
  // Descriptor-only test: no kernel or device copy accesses this buffer.
  // This proves metadata and offsets only; the backing buffer is host memory. The per-image path on a
  // real CUDA plugin EP is covered by QwenVisionMultiImageTest.CudaMixedSizeImagesRunPerImagePath.
  std::array<int64_t, 6> storage{10, 11, 12, 13, 14, 15};
  auto memory_info = OrtMemoryInfo::Create("Cuda", OrtDeviceAllocator, 3, OrtMemTypeDefault);
  auto source = OrtValue::CreateTensor<int64_t>(*memory_info, storage, std::array<int64_t, 2>{2, 3});

  auto view = source->CreateTensorView(3 * sizeof(int64_t), 3 * sizeof(int64_t),
                                       std::array<int64_t, 2>{1, 3}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);

  EXPECT_TRUE(view->GetTensorMemoryInfo() == *memory_info);
  EXPECT_EQ(view->GetTensorMemoryInfo().GetDeviceId(), 3);
  EXPECT_EQ(view->GetTensorMemoryInfo().GetDeviceType(), OrtMemoryInfoDeviceType_GPU);
  EXPECT_EQ(view->GetTensorData<int64_t>(), storage.data() + 3);
  // The view must expose the second row, not just point at it: a wrong byte offset would shift these.
  EXPECT_EQ(view->GetTensorData<int64_t>()[0], 13);
  EXPECT_EQ(view->GetTensorData<int64_t>()[2], 15);
}

}  // namespace