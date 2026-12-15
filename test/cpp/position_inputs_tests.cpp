// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "models/io/default_position_inputs.h"
#include "models/io/windowed_position_inputs.h"

namespace Generators {
namespace {

// ONNX IR 8/opset 13: four Identity nodes with [batch, sequence] inputs.
// mask32/pos32 use INT32; mask64/pos64 use INT64. No external model assets.
constexpr uint8_t kMetadataGraph[] = {
    0x08,
    0x08,
    0x3a,
    0xd1,
    0x03,
    0x0a,
    0x1e,
    0x0a,
    0x06,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x33,
    0x32,
    0x12,
    0x0a,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x33,
    0x32,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x22,
    0x08,
    0x49,
    0x64,
    0x65,
    0x6e,
    0x74,
    0x69,
    0x74,
    0x79,
    0x0a,
    0x1c,
    0x0a,
    0x05,
    0x70,
    0x6f,
    0x73,
    0x33,
    0x32,
    0x12,
    0x09,
    0x70,
    0x6f,
    0x73,
    0x33,
    0x32,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x22,
    0x08,
    0x49,
    0x64,
    0x65,
    0x6e,
    0x74,
    0x69,
    0x74,
    0x79,
    0x0a,
    0x1e,
    0x0a,
    0x06,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x36,
    0x34,
    0x12,
    0x0a,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x36,
    0x34,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x22,
    0x08,
    0x49,
    0x64,
    0x65,
    0x6e,
    0x74,
    0x69,
    0x74,
    0x79,
    0x0a,
    0x1c,
    0x0a,
    0x05,
    0x70,
    0x6f,
    0x73,
    0x36,
    0x34,
    0x12,
    0x09,
    0x70,
    0x6f,
    0x73,
    0x36,
    0x34,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x22,
    0x08,
    0x49,
    0x64,
    0x65,
    0x6e,
    0x74,
    0x69,
    0x74,
    0x79,
    0x12,
    0x0f,
    0x70,
    0x6f,
    0x73,
    0x69,
    0x74,
    0x69,
    0x6f,
    0x6e,
    0x5f,
    0x69,
    0x6e,
    0x70,
    0x75,
    0x74,
    0x73,
    0x5a,
    0x25,
    0x0a,
    0x06,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x33,
    0x32,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x06,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x5a,
    0x24,
    0x0a,
    0x05,
    0x70,
    0x6f,
    0x73,
    0x33,
    0x32,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x06,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x5a,
    0x25,
    0x0a,
    0x06,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x36,
    0x34,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x07,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x5a,
    0x24,
    0x0a,
    0x05,
    0x70,
    0x6f,
    0x73,
    0x36,
    0x34,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x07,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x62,
    0x29,
    0x0a,
    0x0a,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x33,
    0x32,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x06,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x62,
    0x28,
    0x0a,
    0x09,
    0x70,
    0x6f,
    0x73,
    0x33,
    0x32,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x06,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x62,
    0x29,
    0x0a,
    0x0a,
    0x6d,
    0x61,
    0x73,
    0x6b,
    0x36,
    0x34,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x07,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x62,
    0x28,
    0x0a,
    0x09,
    0x70,
    0x6f,
    0x73,
    0x36,
    0x34,
    0x5f,
    0x6f,
    0x75,
    0x74,
    0x12,
    0x1b,
    0x0a,
    0x19,
    0x08,
    0x07,
    0x12,
    0x15,
    0x0a,
    0x07,
    0x12,
    0x05,
    0x62,
    0x61,
    0x74,
    0x63,
    0x68,
    0x0a,
    0x0a,
    0x12,
    0x08,
    0x73,
    0x65,
    0x71,
    0x75,
    0x65,
    0x6e,
    0x63,
    0x65,
    0x42,
    0x04,
    0x0a,
    0x00,
    0x10,
    0x0d,
};

std::unique_ptr<Config> MakeConfig(bool int64, int batch_size, int num_beams) {
  auto config = std::make_unique<Config>();
  config->model.type = "llama";
  config->model.context_length = 8;
  config->model.vocab_size = 16;
  config->model.pad_token_id = 0;
  config->model.decoder.inputs.attention_mask = int64 ? "mask64" : "mask32";
  config->model.decoder.inputs.position_ids = int64 ? "pos64" : "pos32";
  config->model.decoder.session_options.intra_op_num_threads = 1;
  config->search.max_length = 6;
  config->search.batch_size = batch_size;
  config->search.num_beams = num_beams;
  return config;
}

struct PositionTestModel : Model {
  PositionTestModel(bool int64, int batch_size, int num_beams)
      : Model{MakeConfig(int64, batch_size, num_beams)} {
    auto session = OrtSession::Create(GetOrtEnv(), kMetadataGraph, sizeof(kMetadataGraph), session_options_.get());
    session_info_.Add(*session);
  }

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const override {
    return nullptr;
  }
};

struct PositionTestState : State {
  using State::State;
  DeviceSpan<float> Run(int, DeviceSpan<int32_t>&, DeviceSpan<int32_t>) override { return {}; }
};

struct PositionInputsTest : testing::TestWithParam<std::tuple<bool, bool>> {
  void Initialize(int batch_size = 1, int num_beams = 1, bool has_positions = true, bool has_mask = true) {
    model = std::make_shared<PositionTestModel>(IsInt64(), batch_size, num_beams);
    if (!has_positions)
      model->config_->model.decoder.inputs.position_ids = "absent_positions";
    if (!has_mask)
      model->config_->model.decoder.inputs.attention_mask = "absent_mask";
    params = std::make_shared<GeneratorParams>(*model);
    state = std::make_unique<PositionTestState>(*params, *model);
    lengths = params->p_device->Allocate<int32_t>(static_cast<size_t>(batch_size) * num_beams);
    const auto& name = model->config_->model.decoder.inputs.attention_mask;
    if (IsStatic())
      inputs = std::make_unique<DefaultPositionInputs>(*model, *state, lengths, name, 8);
    else
      inputs = std::make_unique<DefaultPositionInputs>(*model, *state, lengths, name);
    inputs->Add();
  }

  bool IsStatic() const { return std::get<0>(GetParam()); }
  bool IsInt64() const { return std::get<1>(GetParam()); }

  void Update(std::vector<int32_t> values, int total_length, int new_length) {
    auto tokens = params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), tokens.CpuSpan().begin());
    inputs->Update(tokens, total_length, new_length);
  }

  OrtValue& Mask() { return *state->GetInput(model->config_->model.decoder.inputs.attention_mask.c_str()); }

  std::vector<int64_t> Read(OrtValue& tensor) {
    const auto count = tensor.GetTensorTypeAndShapeInfo()->GetElementCount();
    if (IsInt64()) {
      auto* data = tensor.GetTensorData<int64_t>();
      return {data, data + count};
    }
    auto* data = tensor.GetTensorData<int32_t>();
    return {data, data + count};
  }

  void ExpectMask(const std::vector<std::vector<int64_t>>& rows) {
    const size_t width = IsStatic() ? 8 : rows.front().size();
    EXPECT_EQ(Mask().GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{static_cast<int64_t>(rows.size()), static_cast<int64_t>(width)}));
    std::vector<int64_t> expected;
    for (auto row : rows) {
      row.resize(width, 0);
      expected.insert(expected.end(), row.begin(), row.end());
    }
    EXPECT_EQ(Read(Mask()), expected);
  }

  std::shared_ptr<PositionTestModel> model;
  std::shared_ptr<GeneratorParams> params;
  std::unique_ptr<PositionTestState> state;
  DeviceSpan<int32_t> lengths;
  std::unique_ptr<DefaultPositionInputs> inputs;
};

TEST_P(PositionInputsTest, PrefillDecodeRewindAndRestart) {
  Initialize();
  Update({2, 3, 4}, 3, 3);
  ExpectMask({{1, 1, 1}});
  EXPECT_EQ(Read(*state->GetInput(model->config_->model.decoder.inputs.position_ids.c_str())),
            (std::vector<int64_t>{0, 1, 2}));
  const auto* initial_mask = Mask().GetTensorRawData();
  for (int length = 4; length <= 6; ++length) {
    Update({5}, length, 1);
    ExpectMask({std::vector<int64_t>(length, 1)});
    EXPECT_EQ(Read(*state->GetInput(model->config_->model.decoder.inputs.position_ids.c_str())),
              (std::vector<int64_t>{length - 1}));
    if (IsStatic()) EXPECT_EQ(Mask().GetTensorRawData(), initial_mask);
  }
  inputs->RewindTo(2);
  if (IsStatic()) ExpectMask({{1, 1}});
  Update({6}, 3, 1);
  ExpectMask({{1, 1, 1}});
  inputs->RewindTo(0);
  Update({2, 3}, 2, 2);
  ExpectMask({{1, 1}});
}

TEST_P(PositionInputsTest, PreservesPaddingAndExpandsBeams) {
  Initialize(2, 2);
  Update({2, 3, 0, 4, 0, 0}, 3, 3);
  ExpectMask({{1, 1, 0}, {1, 1, 0}, {1, 0, 0}, {1, 0, 0}});
  Update({5, 5, 6, 6}, 4, 1);
  ExpectMask({{1, 1, 0, 1}, {1, 1, 0, 1}, {1, 0, 0, 1}, {1, 0, 0, 1}});
  EXPECT_THROW(inputs->RewindTo(2), std::runtime_error);
}

TEST_P(PositionInputsTest, FactoryRetainsGraphCaptureSelection) {
  Initialize();
  params->use_graph_capture = IsStatic();

  PositionTestState default_state{*params, *model};
  const auto& name = model->config_->model.decoder.inputs.attention_mask;
  DefaultPositionInputs default_inputs{*model, default_state, lengths, name};
  default_inputs.Add();
  auto tokens = params->p_device->Allocate<int32_t>(3);
  std::fill(tokens.CpuSpan().begin(), tokens.CpuSpan().end(), 2);
  default_inputs.Update(tokens, 3, 3);
  EXPECT_EQ(default_state.GetInput(name.c_str())->GetTensorTypeAndShapeInfo()->GetShape()[1],
            IsStatic() ? params->search.max_length : 3);
}

TEST_P(PositionInputsTest, MaskWithoutPositionIds) {
  Initialize(2, 2, false);
  Update({2, 3, 0, 4, 0, 0}, 3, 3);
  ExpectMask({{1, 1, 0}, {1, 1, 0}, {1, 0, 0}, {1, 0, 0}});
  Update({5, 5, 6, 6}, 4, 1);
  ExpectMask({{1, 1, 0, 1}, {1, 1, 0, 1}, {1, 0, 0, 1}, {1, 0, 0, 1}});
  inputs->RewindTo(0);
  Update({2, 0, 3, 0}, 2, 2);
  ExpectMask({{1, 0}, {1, 0}, {1, 0}, {1, 0}});
}

TEST_P(PositionInputsTest, PositionIdsWithoutMask) {
  Initialize(1, 1, true, false);
  const auto& name = model->config_->model.decoder.inputs.position_ids;
  Update({2, 3, 4}, 3, 3);
  EXPECT_EQ(state->inputs_.size(), 1);
  EXPECT_EQ(Read(*state->GetInput(name.c_str())), (std::vector<int64_t>{0, 1, 2}));
  Update({5}, 4, 1);
  EXPECT_EQ(Read(*state->GetInput(name.c_str())), (std::vector<int64_t>{3}));
  inputs->RewindTo(0);
  Update({2, 3}, 2, 2);
  EXPECT_EQ(Read(*state->GetInput(name.c_str())), (std::vector<int64_t>{0, 1}));
}

INSTANTIATE_TEST_SUITE_P(MaskModesAndTypes, PositionInputsTest,
                         testing::Combine(testing::Bool(), testing::Bool()));

TEST(PositionInputsCapacityTest, UsesExplicitCapacityAndRejectsOverflow) {
  auto model = std::make_shared<PositionTestModel>(true, 1, 1);
  auto params = std::make_shared<GeneratorParams>(*model);
  PositionTestState state{*params, *model};
  auto lengths = params->p_device->Allocate<int32_t>(1);
  const auto& name = model->config_->model.decoder.inputs.attention_mask;
  EXPECT_THROW(DefaultPositionInputs(*model, state, lengths, name, 0), std::runtime_error);
  EXPECT_THROW(DefaultPositionInputs(*model, state, lengths, name, -1), std::runtime_error);
  DefaultPositionInputs inputs{*model, state, lengths, name, 8};
  inputs.Add();
  auto tokens = params->p_device->Allocate<int32_t>(9);
  std::fill(tokens.CpuSpan().begin(), tokens.CpuSpan().end(), 2);
  EXPECT_THROW(inputs.Update(tokens, 9, 9), std::runtime_error);
  inputs.Update(tokens.subspan(0, 3), 3, 3);
  EXPECT_EQ(state.GetInput(name.c_str())->GetTensorTypeAndShapeInfo()->GetShape()[1], 8);
  inputs.Update(tokens.subspan(0, 1), 8, 1);
  EXPECT_THROW(inputs.Update(tokens.subspan(0, 1), 9, 1), std::runtime_error);
  EXPECT_THROW(inputs.ValidateRewindTo(9), std::runtime_error);
  EXPECT_THROW(inputs.RewindTo(9), std::runtime_error);

  auto batched_params = std::make_shared<GeneratorParams>(*model);
  batched_params->search.batch_size = 2;
  PositionTestState batched_state{*batched_params, *model};
  auto batched_lengths = batched_params->p_device->Allocate<int32_t>(2);
  DefaultPositionInputs batched_inputs{*model, batched_state, batched_lengths, name, 8};
  batched_inputs.Add();
  auto batched_tokens = batched_params->p_device->Allocate<int32_t>(4);
  std::fill(batched_tokens.CpuSpan().begin(), batched_tokens.CpuSpan().end(), 2);
  batched_inputs.Update(batched_tokens, 2, 2);
  EXPECT_THROW(batched_inputs.ValidateRewindTo(1), std::runtime_error);
}

TEST(WindowedPositionInputsTest, RejectsWindowOutsideContextLength) {
  for (int window_size : {0, -1, 9}) {
    auto model = std::make_shared<PositionTestModel>(true, 1, 1);
    auto& sliding_window = model->config_->model.decoder.sliding_window.emplace();
    sliding_window.window_size = window_size;
    sliding_window.slide_inputs = true;
    sliding_window.slide_key_value_cache = false;
    auto params = std::make_shared<GeneratorParams>(*model);
    PositionTestState state{*params, *model};

    EXPECT_THROW(WindowedPositionInputs{state}, std::runtime_error) << window_size;
  }
}

TEST(WindowedPositionInputsTest, FillsMaskToCapacityAndRejectsFurtherDecode) {
  auto model = std::make_shared<PositionTestModel>(true, 1, 1);
  auto& sliding_window = model->config_->model.decoder.sliding_window.emplace();
  sliding_window.window_size = model->config_->model.context_length;
  sliding_window.slide_inputs = true;
  sliding_window.slide_key_value_cache = false;
  auto params = std::make_shared<GeneratorParams>(*model);
  PositionTestState state{*params, *model};

  WindowedPositionInputs inputs{state};
  inputs.Add();
  auto tokens = params->p_device->Allocate<int32_t>(static_cast<size_t>(sliding_window.window_size));
  auto values = tokens.CpuSpan();
  std::fill(values.begin(), values.end(), 2);
  values[0] = model->config_->model.pad_token_id;
  inputs.Update(tokens, sliding_window.window_size, sliding_window.window_size);

  const auto& name = model->config_->model.decoder.inputs.attention_mask;
  const auto* mask = state.GetInput(name.c_str())->GetTensorData<int64_t>();
  EXPECT_EQ(mask[0], 0);
  inputs.Update(tokens.subspan(1, 1), sliding_window.window_size, 1);
  EXPECT_EQ(mask[0], 1);
  EXPECT_THROW(inputs.Update(tokens.subspan(1, 1), sliding_window.window_size + 1, 1), std::runtime_error);
}

TEST(WindowedPositionInputsTest, RejectsExtendingMaskAfterAnAllPaddingFirstWindow) {
  auto model = std::make_shared<PositionTestModel>(true, 1, 1);
  auto& sliding_window = model->config_->model.decoder.sliding_window.emplace();
  sliding_window.window_size = 3;
  auto params = std::make_shared<GeneratorParams>(*model);
  PositionTestState state{*params, *model};
  WindowedPositionInputs inputs{state};
  inputs.Add();
  auto tokens = params->p_device->Allocate<int32_t>(3);
  auto values = tokens.CpuSpan();
  std::fill(values.begin(), values.end(), model->config_->model.pad_token_id);
  inputs.Update(tokens, 3, 3);
  values[0] = 2;
  EXPECT_THROW(inputs.Update(tokens.subspan(0, 1), 4, 1), std::runtime_error);
}

TEST(WindowedPositionInputsTest, RejectsPromptWindowThatDoesNotFitMask) {
  auto model = std::make_shared<PositionTestModel>(false, 1, 1);
  auto& sliding_window = model->config_->model.decoder.sliding_window.emplace();
  sliding_window.window_size = 3;
  auto params = std::make_shared<GeneratorParams>(*model);
  PositionTestState state{*params, *model};
  WindowedPositionInputs inputs{state};
  inputs.Add();
  auto tokens = params->p_device->Allocate<int32_t>(9);
  auto values = tokens.CpuSpan();
  std::fill(values.begin(), values.end(), 2);
  inputs.Update(tokens, 9, 3);
  inputs.Update(tokens.subspan(3, 3), 9, 3);
  EXPECT_THROW(inputs.Update(tokens.subspan(6, 3), 9, 3), std::runtime_error);
}

TEST(WindowedPositionInputsTest, PreservesPerSlotMaskForSlidingKvAndCompactedMaskForSharedKv) {
  auto read_i32 = [](OrtValue& tensor) {
    const auto count = tensor.GetTensorTypeAndShapeInfo()->GetElementCount();
    const auto* data = tensor.GetTensorData<int32_t>();
    return std::vector<int32_t>(data, data + count);
  };

  // 1. Physically sliding KV cache (slide_key_value_cache=true, left-aligned): current window occupies
  //    slots [8..15] with per-slot pad awareness, and decode shifts left by 1.
  {
    auto model = std::make_shared<PositionTestModel>(false, 1, 1);
    model->config_->model.context_length = 16;
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = 8;
    sw.alignment = "left";
    sw.slide_key_value_cache = true;
    sw.slide_inputs = true;
    model->config_->model.decoder.sliding_window = sw;
    auto params = std::make_shared<GeneratorParams>(*model);
    PositionTestState state{*params, *model};
    WindowedPositionInputs inputs{state};
    inputs.Add();

    const std::vector<int32_t> padded_prompt{2, 4, 6, 0, 0, 0, 0, 0};
    auto prompt_tokens = params->p_device->Allocate<int32_t>(padded_prompt.size());
    std::copy(padded_prompt.begin(), padded_prompt.end(), prompt_tokens.CpuSpan().begin());
    inputs.Update(prompt_tokens, 8, 8);
    EXPECT_EQ(read_i32(*state.GetInput("mask32")),
              (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0}));
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{0, 1, 2, 0, 0, 0, 0, 0}));

    auto gen_tok = params->p_device->Allocate<int32_t>(1);
    gen_tok.CpuSpan()[0] = 9;
    inputs.Update(gen_tok, 9, 1);
    EXPECT_EQ(read_i32(*state.GetInput("mask32")),
              (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1}));
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{3}));
    EXPECT_THROW(inputs.ValidateRewindTo(0), std::runtime_error);
    EXPECT_THROW(inputs.RewindTo(0), std::runtime_error);
  }

  // 2. Non-sliding shared KV cache (slide_key_value_cache=false, past_present_share_buffer=true, left-aligned):
  //    compacted mask, multi-window prompt containing an internal token equal to pad_token_id, and RewindTo.
  {
    auto model = std::make_shared<PositionTestModel>(false, 1, 1);
    model->config_->model.context_length = 8;
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = 4;
    sw.alignment = "left";
    sw.slide_key_value_cache = false;
    sw.slide_inputs = true;
    model->config_->model.decoder.sliding_window = sw;
    auto params = std::make_shared<GeneratorParams>(*model);
    params->search.past_present_share_buffer = true;
    PositionTestState state{*params, *model};
    WindowedPositionInputs inputs{state};
    inputs.Add();

    const std::vector<int32_t> multi_window_prompt{0, 4, 6, 8, 10, 0, 0, 0};
    auto prompt_tokens = params->p_device->Allocate<int32_t>(multi_window_prompt.size());
    std::copy(multi_window_prompt.begin(), multi_window_prompt.end(), prompt_tokens.CpuSpan().begin());
    inputs.Update(prompt_tokens, 8, 4);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{0, 1, 2, 3}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 0, 1, 1, 1, 1}));

    inputs.Update(prompt_tokens, 8, 4);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{4, 0, 0, 0}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 1, 1, 1, 1, 1}));

    auto gen_tok = params->p_device->Allocate<int32_t>(1);
    gen_tok.CpuSpan()[0] = 12;
    inputs.Update(gen_tok, 9, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{5}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 1, 1, 1, 1, 1, 1}));

    inputs.RewindTo(2);
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 1, 1}));
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{1}));
  }

  // 3. Single-token prompt with window_size == 1 on shared KV cache initializes attention_mask_ cleanly when
  //    StartTurn() marks a prompt turn, while SetLogits-seeded decode (no StartTurn(), even when token == pad_token_id)
  //    stays on the decode path on fresh state and after RewindTo(0).
  {
    auto model = std::make_shared<PositionTestModel>(false, 1, 1);
    model->config_->model.context_length = 4;
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = 1;
    sw.alignment = "left";
    sw.slide_key_value_cache = false;
    sw.slide_inputs = true;
    model->config_->model.decoder.sliding_window = sw;
    auto params = std::make_shared<GeneratorParams>(*model);
    params->search.past_present_share_buffer = true;
    PositionTestState state{*params, *model};
    WindowedPositionInputs inputs{state};
    inputs.Add();

    // Prompt path (StartTurn called by AppendTokens):
    inputs.StartTurn();
    auto prompt_tok = params->p_device->Allocate<int32_t>(1);
    prompt_tok.CpuSpan()[0] = 5;
    inputs.Update(prompt_tok, 1, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{0}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 1}));

    auto gen_tok = params->p_device->Allocate<int32_t>(1);
    gen_tok.CpuSpan()[0] = 7;
    inputs.Update(gen_tok, 2, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{1}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 1, 1}));

    // After RewindTo(0), SetLogits-seeded decode (no StartTurn) with token == pad_token_id (0) must NOT strip
    // the sampled token as prompt padding, and subsequent decode must extend the mask cleanly.
    inputs.RewindTo(0);
    auto pad_id_tok = params->p_device->Allocate<int32_t>(1);
    pad_id_tok.CpuSpan()[0] = model->config_->model.pad_token_id;
    inputs.Update(pad_id_tok, 1, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{0}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 1}));
    inputs.Update(gen_tok, 2, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{1}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 1, 1}));

    // Prompt after RewindTo(0) (StartTurn called):
    inputs.RewindTo(0);
    inputs.StartTurn();
    inputs.Update(prompt_tok, 1, 1);
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{0}));
    EXPECT_EQ(read_i32(*state.GetInput("mask32")), (std::vector<int32_t>{0, 0, 0, 1}));
  }

  // 4. Non-shared dynamic KV cache (slide_key_value_cache=false, past_present_share_buffer=false, left-aligned):
  //    preserves per-slot masks on initial prompt (including context_length == window_size == 8) and decode updates,
  //    and rejects partial RewindTo.
  {
    auto model_eq = std::make_shared<PositionTestModel>(false, 1, 1);
    model_eq->config_->model.context_length = 8;
    Config::Model::Decoder::SlidingWindow sw_eq{};
    sw_eq.window_size = 8;
    sw_eq.alignment = "left";
    sw_eq.slide_key_value_cache = false;
    sw_eq.slide_inputs = true;
    model_eq->config_->model.decoder.sliding_window = sw_eq;
    auto params_eq = std::make_shared<GeneratorParams>(*model_eq);
    params_eq->search.past_present_share_buffer = false;
    PositionTestState state_eq{*params_eq, *model_eq};
    WindowedPositionInputs inputs_eq{state_eq};
    inputs_eq.Add();

    const std::vector<int32_t> padded_prompt{2, 4, 6, 0, 0, 0, 0, 0};
    auto prompt_tokens = params_eq->p_device->Allocate<int32_t>(padded_prompt.size());
    std::copy(padded_prompt.begin(), padded_prompt.end(), prompt_tokens.CpuSpan().begin());
    inputs_eq.Update(prompt_tokens, 8, 8);
    EXPECT_EQ(read_i32(*state_eq.GetInput("mask32")), (std::vector<int32_t>{1, 1, 1, 0, 0, 0, 0, 0}));
    EXPECT_EQ(read_i32(*state_eq.GetInput("pos32")), (std::vector<int32_t>{0, 1, 2, 0, 0, 0, 0, 0}));

    auto model = std::make_shared<PositionTestModel>(false, 1, 1);
    model->config_->model.context_length = 16;
    model->config_->model.decoder.sliding_window = sw_eq;
    auto params = std::make_shared<GeneratorParams>(*model);
    params->search.past_present_share_buffer = false;
    PositionTestState state{*params, *model};
    WindowedPositionInputs inputs{state};
    inputs.Add();

    inputs.Update(prompt_tokens, 8, 8);
    EXPECT_EQ(read_i32(*state.GetInput("mask32")),
              (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0}));

    auto gen_tok = params->p_device->Allocate<int32_t>(1);
    gen_tok.CpuSpan()[0] = 9;
    inputs.Update(gen_tok, 9, 1);
    EXPECT_EQ(read_i32(*state.GetInput("mask32")),
              (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1}));
    EXPECT_EQ(read_i32(*state.GetInput("pos32")), (std::vector<int32_t>{3}));
    EXPECT_THROW(inputs.ValidateRewindTo(2), std::runtime_error);
    EXPECT_THROW(inputs.RewindTo(2), std::runtime_error);
  }
}
}  // namespace
}  // namespace Generators
