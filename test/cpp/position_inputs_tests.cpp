// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "models/io/default_position_inputs.h"
#include "models/io/input_ids.h"
#include "models/io/logits.h"
#include "models/io/windowed_position_inputs.h"
#include "models/model.h"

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

TEST_P(PositionInputsTest, AllPadBatchRowInitializesNextPositions) {
  Initialize(2, 1);
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;
  Update({2, 3, 0, 0, 0, 0}, 3, 3);
  ExpectMask({{1, 1, 0}, {0, 0, 0}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{0, 1, 0, 0, 0, 0}));
  Update({5, 6}, 4, 1);
  ExpectMask({{1, 1, 0, 1}, {0, 0, 0, 1}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{2, 0}));
  Update({7, 8}, 5, 1);
  ExpectMask({{1, 1, 0, 1, 1}, {0, 0, 0, 1, 1}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{3, 1}));

  // One-slot batched prefill does not resize on decode; still consumes -1 sentinel.
  inputs->RewindTo(0);
  Update({2, 0}, 1, 1);
  ExpectMask({{1}, {0}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{0, 0}));
  Update({5, 6}, 2, 1);
  ExpectMask({{1, 1}, {0, 1}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{1, 0}));
  Update({7, 8}, 3, 1);
  ExpectMask({{1, 1, 1}, {0, 1, 1}});
  EXPECT_EQ(Read(*state->GetInput(pos_name.c_str())),
            (std::vector<int64_t>{2, 1}));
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
  EXPECT_THROW(inputs.RewindTo(9), std::runtime_error);
}

struct WindowedPositionInputsTest : testing::TestWithParam<bool> {
  void Initialize(int context_length = 6, int window_size = 3, const std::string& alignment = "right") {
    inputs.reset();
    state.reset();
    params.reset();
    model.reset();
    model = std::make_shared<PositionTestModel>(GetParam(), 1, 1);
    model->config_->model.context_length = context_length;
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = window_size;
    sw.alignment = alignment;
    sw.slide_inputs = true;
    model->config_->model.decoder.sliding_window = sw;
    params = std::make_shared<GeneratorParams>(*model);
    state = std::make_unique<PositionTestState>(*params, *model);
    inputs = std::make_unique<WindowedPositionInputs>(*state);
    inputs->Add();
  }

  void Update(std::vector<int32_t> values, int total_length, int new_length) {
    auto tokens = params->p_device->Allocate<int32_t>(values.size());
    std::copy(values.begin(), values.end(), tokens.CpuSpan().begin());
    inputs->Update(tokens, total_length, new_length);
  }

  std::vector<int64_t> ReadInput(const std::string& name) {
    auto& tensor = *state->GetInput(name.c_str());
    const auto count = tensor.GetTensorTypeAndShapeInfo()->GetElementCount();
    if (GetParam()) {
      const auto* data = tensor.GetTensorData<int64_t>();
      return {data, data + count};
    }
    const auto* data = tensor.GetTensorData<int32_t>();
    return {data, data + count};
  }

  std::shared_ptr<PositionTestModel> model;
  std::shared_ptr<GeneratorParams> params;
  std::unique_ptr<PositionTestState> state;
  std::unique_ptr<WindowedPositionInputs> inputs;
};

TEST_P(WindowedPositionInputsTest, MultiWindowPrefillAndDecode) {
  Initialize(6, 3);
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({0, 2, 3, 4, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 0, 1}));

  Update({0, 2, 3, 4, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 1, 1, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{2, 3, 4}));

  Update({7}, 7, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{5}));
}

TEST_P(WindowedPositionInputsTest, AllPadFirstWindowDoesNotOverflow) {
  Initialize(6, 3);
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({0, 0, 0, 4, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 0, 0}));

  Update({0, 0, 0, 4, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 1, 2}));

  Update({7}, 7, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 1, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{3}));
}

TEST_P(WindowedPositionInputsTest, MultipleAllPadWindowsPreserveZeroMaskAndStartPosition) {
  Initialize(6, 3);
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({0, 0, 0, 0, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 0, 0}));

  Update({0, 0, 0, 0, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 0, 0}));

  Update({7}, 7, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0}));
}

TEST_P(WindowedPositionInputsTest, PartiallyPaddedSecondWindowPreservesMaskAndPositions) {
  Initialize(6, 3, "left");
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({2, 3, 4, 5, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 1, 2}));

  Update({2, 3, 4, 5, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{1, 1, 1, 1, 0, 0}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{3, 0, 0}));

  Update({7}, 7, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{1, 1, 1, 0, 0, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{4}));
}

TEST_P(WindowedPositionInputsTest, PreservesInteriorAndBosTokensEqualToPadTokenId) {
  const auto& mask_name_right = [this]() {
    Initialize(6, 3, "right");
    return model->config_->model.decoder.inputs.attention_mask;
  }();
  const auto& pos_name_right = model->config_->model.decoder.inputs.position_ids;

  // Leading 0 is left-padding; interior 0 at index 3 is a real prompt token.
  Update({0, 2, 3, 0, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name_right), (std::vector<int64_t>{0, 0, 0, 0, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name_right), (std::vector<int64_t>{0, 0, 1}));

  Update({0, 2, 3, 0, 5, 6}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name_right), (std::vector<int64_t>{0, 1, 1, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name_right), (std::vector<int64_t>{2, 3, 4}));

  // Left-aligned (right-padded): leading BOS=0 is a real token; trailing 0s are padding.
  Initialize(6, 3, "left");
  const auto& mask_name_left = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name_left = model->config_->model.decoder.inputs.position_ids;

  Update({0, 3, 4, 5, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name_left), (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name_left), (std::vector<int64_t>{0, 1, 2}));

  Update({0, 3, 4, 5, 0, 0}, 6, 3);
  EXPECT_EQ(ReadInput(mask_name_left), (std::vector<int64_t>{1, 1, 1, 1, 0, 0}));
  EXPECT_EQ(ReadInput(pos_name_left), (std::vector<int64_t>{3, 0, 0}));
}

TEST_P(WindowedPositionInputsTest, ContinuousDecodingResizesAndPreservesHistory) {
  Initialize(8, 3, "right");
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({0, 2, 3}, 3, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 0, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 0, 1}));

  Update({4}, 4, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 0, 0, 0, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{2}));

  // Second AppendTokens during continuous decoding (padded to window_size=3).
  Update({0, 5, 6}, 7, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 0, 1, 1, 1, 0, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 3, 4}));

  Update({7}, 8, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{0, 1, 1, 1, 0, 1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{5}));
}

TEST_P(WindowedPositionInputsTest, ContextLengthEqualToWindowSizeDoesNotUnderflow) {
  Initialize(3, 3);
  const auto& mask_name = model->config_->model.decoder.inputs.attention_mask;
  const auto& pos_name = model->config_->model.decoder.inputs.position_ids;

  Update({2, 3, 4}, 3, 3);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{0, 1, 2}));

  Update({5}, 4, 1);
  EXPECT_EQ(ReadInput(mask_name), (std::vector<int64_t>{1, 1, 1}));
  EXPECT_EQ(ReadInput(pos_name), (std::vector<int64_t>{3}));
}

TEST_P(WindowedPositionInputsTest, RejectsInvalidWindowDimensionsAndShortInput) {
  EXPECT_THROW(Initialize(6, 0), std::runtime_error);
  EXPECT_THROW(Initialize(6, -2), std::runtime_error);
  EXPECT_THROW(Initialize(2, 3), std::runtime_error);

  Initialize(6, 3);
  EXPECT_THROW(Update({2, 3}, 2, 2), std::runtime_error);
  EXPECT_THROW(Update({2, 3, 4, 5}, 4, 3), std::runtime_error);
  Update({2, 3, 4, 5, 6, 7}, 6, 3);
  EXPECT_THROW(Update({2, 3, 4}, 6, 3), std::runtime_error);

  Initialize(6, 3);
  Update({2, 3, 4}, 3, 3);
  EXPECT_THROW(Update({}, 3, 0), std::runtime_error);

  // WindowedInputIDs also rejects non-positive window_size independently of position/mask inputs.
  auto base_model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
  Config::Model::Decoder::SlidingWindow sw{};
  sw.window_size = 0;
  sw.slide_inputs = true;
  base_model->config_->model.decoder.sliding_window = sw;
  auto base_params = std::make_shared<GeneratorParams>(*base_model);
  PositionTestState base_state{*base_params, *base_model};
  EXPECT_THROW(CreateInputIDs(base_state), std::runtime_error);
}

INSTANTIATE_TEST_SUITE_P(IntTypes, WindowedPositionInputsTest, testing::Bool());

TEST(WindowedInputIdsTest, HandlesOneTokenWindowAndAlignmentEdgePastSequenceLength) {
  auto make_state = [](int window_size, const std::string& alignment,
                       std::shared_ptr<PositionTestModel>& out_model,
                       std::shared_ptr<GeneratorParams>& out_params) {
    out_model = std::make_shared<PositionTestModel>(false, 1, 1);
    out_model->config_->model.decoder.inputs.input_ids = "mask32";
    out_model->config_->model.decoder.inputs.total_sequence_length = "mask32";
    out_model->config_->model.decoder.inputs.past_sequence_length = "pos32";
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = window_size;
    sw.alignment = alignment;
    sw.slide_inputs = true;
    out_model->config_->model.decoder.sliding_window = sw;
    out_params = std::make_shared<GeneratorParams>(*out_model);
    return std::make_unique<PositionTestState>(*out_params, *out_model);
  };

  auto run_update = [](InputIDs& ids, GeneratorParams& params, std::initializer_list<int32_t> vals) {
    auto span = params.p_device->Allocate<int32_t>(vals.size());
    std::copy(vals.begin(), vals.end(), span.CpuSpan().begin());
    ids.Update(span);
  };

  // 1. window_size=1 with a 1-token first update allocates value_ without null dereference.
  {
    std::shared_ptr<PositionTestModel> model;
    std::shared_ptr<GeneratorParams> params;
    auto state = make_state(1, "right", model, params);
    auto ids = CreateInputIDs(*state);
    ids->Add();

    run_update(*ids, *params, {7});
    ASSERT_NE(ids->Get(), nullptr);
    EXPECT_EQ(ids->Get()->GetTensorData<int32_t>()[0], 7);
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 0);

    run_update(*ids, *params, {9});
    EXPECT_EQ(ids->Get()->GetTensorData<int32_t>()[0], 9);
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 1);

    run_update(*ids, *params, {10});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 2);
  }

  // 2. Right-aligned [0, 0, 2, 3, 4, 5] counts 4 valid tokens for past_sequence_length.
  {
    std::shared_ptr<PositionTestModel> model;
    std::shared_ptr<GeneratorParams> params;
    auto state = make_state(3, "right", model, params);
    auto ids = CreateInputIDs(*state);
    ids->Add();

    run_update(*ids, *params, {0, 0, 2, 3, 4, 5});
    run_update(*ids, *params, {0, 0, 2, 3, 4, 5});
    run_update(*ids, *params, {8});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 4);
    run_update(*ids, *params, {9});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 5);
  }

  // 3. Left-aligned [0, 3, 4, 5, 0, 0] preserves leading BOS==0 and counts 4 valid tokens,
  //    and a single decode step followed by continuation keeps past_sequence_length aligned.
  {
    std::shared_ptr<PositionTestModel> model;
    std::shared_ptr<GeneratorParams> params;
    auto state = make_state(3, "left", model, params);
    auto ids = CreateInputIDs(*state);
    ids->Add();

    run_update(*ids, *params, {0, 3, 4, 5, 0, 0});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 2);
    run_update(*ids, *params, {0, 3, 4, 5, 0, 0});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 5);

    // Single decode step (5th valid token -> index 4), then continuation [6, 7, 0] (2 valid tokens).
    run_update(*ids, *params, {8});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 4);

    run_update(*ids, *params, {6, 7, 0});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 7);

    // Post-continuation decode (8th valid token -> index 7).
    run_update(*ids, *params, {9});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 7);
    run_update(*ids, *params, {10});
    EXPECT_EQ(state->GetInput("pos32")->GetTensorData<int32_t>()[0], 8);
  }
}

TEST(LogitsAllPadTest, SlicesValidBoundsOnAllPadSequences) {
  auto base_model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
  const size_t vocab_size = static_cast<size_t>(base_model->config_->model.vocab_size);

  // Single-sequence all-pad prefill uses the final prompt token slot.
  {
    auto params = std::make_shared<GeneratorParams>(*base_model);
    PositionTestState state{*params, *base_model};
    Logits logits{state};
    logits.Add();

    auto tokens = params->p_device->Allocate<int32_t>(3);
    std::fill(tokens.CpuSpan().begin(), tokens.CpuSpan().end(), base_model->config_->model.pad_token_id);
    logits.Update(tokens, 3);

    auto* raw_logits = state.outputs_[0]->GetTensorMutableData<float>();
    for (size_t pos = 0; pos < 3; ++pos) {
      for (size_t v = 0; v < vocab_size; ++v) {
        raw_logits[pos * vocab_size + v] = static_cast<float>(pos * 100 + v);
      }
    }

    auto sliced = logits.Get();
    auto sliced_cpu = sliced.CopyDeviceToCpu();
    ASSERT_EQ(sliced_cpu.size(), vocab_size);
    EXPECT_FLOAT_EQ(sliced_cpu[0], 200.0f);
    EXPECT_FLOAT_EQ(sliced_cpu[vocab_size - 1], static_cast<float>(200 + vocab_size - 1));
  }

  // Batched prefill with an all-pad batch row clamps that row to slot 0 without underflowing.
  {
    auto params = std::make_shared<GeneratorParams>(*base_model);
    params->search.batch_size = 2;
    PositionTestState state{*params, *base_model};
    Logits logits{state};
    logits.Add();

    const int32_t pad = base_model->config_->model.pad_token_id;
    std::array<int32_t, 6> batch_tokens{2, 3, pad, pad, pad, pad};
    auto tokens = params->p_device->Allocate<int32_t>(batch_tokens.size());
    std::copy(batch_tokens.begin(), batch_tokens.end(), tokens.CpuSpan().begin());
    logits.Update(tokens, 3);

    auto* raw_logits = state.outputs_[0]->GetTensorMutableData<float>();
    for (size_t b = 0; b < 2; ++b) {
      for (size_t pos = 0; pos < 3; ++pos) {
        for (size_t v = 0; v < vocab_size; ++v) {
          raw_logits[(b * 3 + pos) * vocab_size + v] = static_cast<float>(b * 1000 + pos * 100 + v);
        }
      }
    }

    auto sliced = logits.Get();
    auto sliced_cpu = sliced.CopyDeviceToCpu();
    ASSERT_EQ(sliced_cpu.size(), 2 * vocab_size);
    // Batch 0 last non-pad token is pos=1; Batch 1 is all-pad and clamps to pos=0.
    EXPECT_FLOAT_EQ(sliced_cpu[0], 100.0f);
    EXPECT_FLOAT_EQ(sliced_cpu[vocab_size], 1000.0f);
  }

  // Left-aligned sliding_window only right-pads when slide_inputs is true.
  for (bool slide_inputs : {false, true}) {
    auto model_copy = CreateModel(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = 3;
    sw.alignment = "left";
    sw.slide_inputs = slide_inputs;
    model_copy->config_->model.decoder.sliding_window = sw;

    auto params = std::make_shared<GeneratorParams>(*model_copy);
    PositionTestState state{*params, *model_copy};
    Logits logits{state};
    logits.Add();

    auto tokens = params->p_device->Allocate<int32_t>(3);
    std::fill(tokens.CpuSpan().begin(), tokens.CpuSpan().end(), model_copy->config_->model.pad_token_id);
    logits.Update(tokens, 3);

    auto* raw_logits = state.outputs_[0]->GetTensorMutableData<float>();
    for (size_t pos = 0; pos < 3; ++pos) {
      for (size_t v = 0; v < vocab_size; ++v) {
        raw_logits[pos * vocab_size + v] = static_cast<float>(pos * 100 + v);
      }
    }

    auto sliced = logits.Get();
    auto sliced_cpu = sliced.CopyDeviceToCpu();
    ASSERT_EQ(sliced_cpu.size(), vocab_size);
    EXPECT_FLOAT_EQ(sliced_cpu[0], slide_inputs ? 0.0f : 200.0f);
  }

  // Right-aligned sliding_window (left-padded) preserves trailing PAD/EOS slot.
  {
    auto model_copy = CreateModel(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
    Config::Model::Decoder::SlidingWindow sw{};
    sw.window_size = 3;
    sw.alignment = "right";
    sw.slide_inputs = true;
    model_copy->config_->model.decoder.sliding_window = sw;

    auto params = std::make_shared<GeneratorParams>(*model_copy);
    PositionTestState state{*params, *model_copy};
    Logits logits{state};
    logits.Add();

    const int32_t pad = model_copy->config_->model.pad_token_id;
    std::array<int32_t, 3> window_tokens{4, 5, pad};
    auto tokens = params->p_device->Allocate<int32_t>(window_tokens.size());
    std::copy(window_tokens.begin(), window_tokens.end(), tokens.CpuSpan().begin());
    logits.Update(tokens, 3);

    auto* raw_logits = state.outputs_[0]->GetTensorMutableData<float>();
    for (size_t pos = 0; pos < 3; ++pos) {
      for (size_t v = 0; v < vocab_size; ++v) {
        raw_logits[pos * vocab_size + v] = static_cast<float>(pos * 100 + v);
      }
    }

    auto sliced = logits.Get();
    auto sliced_cpu = sliced.CopyDeviceToCpu();
    ASSERT_EQ(sliced_cpu.size(), vocab_size);
    EXPECT_FLOAT_EQ(sliced_cpu[0], 200.0f);
  }
}

TEST(WindowedKvCacheEndToEndTest, EvictsOldestEntriesAcrossDecodeToPrefillTransitions) {
  static constexpr uint8_t kWindowedKvGraph[] = {
      0x08, 0x08, 0x3a, 0xee, 0x10, 0x0a, 0x25, 0x0a, 0x09, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69,
      0x64, 0x73, 0x12, 0x07, 0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x04, 0x43, 0x61, 0x73,
      0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07, 0xa0, 0x01, 0x02, 0x0a, 0x25, 0x0a, 0x07,
      0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61,
      0x70, 0x65, 0x12, 0x06, 0x74, 0x6f, 0x6b, 0x5f, 0x34, 0x64, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68,
      0x61, 0x70, 0x65, 0x0a, 0x24, 0x0a, 0x06, 0x74, 0x6f, 0x6b, 0x5f, 0x34, 0x64, 0x0a, 0x0b, 0x6b,
      0x65, 0x79, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x12, 0x08, 0x70, 0x6b, 0x65, 0x79,
      0x5f, 0x69, 0x36, 0x34, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x2a, 0x0a, 0x08, 0x70, 0x6b, 0x65,
      0x79, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0d, 0x70, 0x72, 0x65, 0x73, 0x65, 0x6e, 0x74, 0x2e, 0x30,
      0x2e, 0x6b, 0x65, 0x79, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f,
      0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x27, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f,
      0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a, 0x07, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x09,
      0x70, 0x6f, 0x73, 0x5f, 0x70, 0x6c, 0x75, 0x73, 0x31, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x27,
      0x0a, 0x09, 0x70, 0x6f, 0x73, 0x5f, 0x70, 0x6c, 0x75, 0x73, 0x31, 0x0a, 0x09, 0x76, 0x61, 0x6c,
      0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x06, 0x70, 0x6f, 0x73, 0x5f, 0x34, 0x64, 0x22, 0x07,
      0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x24, 0x0a, 0x06, 0x70, 0x6f, 0x73, 0x5f, 0x34,
      0x64, 0x0a, 0x0b, 0x76, 0x61, 0x6c, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x12, 0x08,
      0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a, 0x2c, 0x0a,
      0x08, 0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0f, 0x70, 0x72, 0x65, 0x73, 0x65,
      0x6e, 0x74, 0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74,
      0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x36, 0x0a, 0x15, 0x70,
      0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30,
      0x2e, 0x6b, 0x65, 0x79, 0x12, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x69,
      0x36, 0x34, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07,
      0xa0, 0x01, 0x02, 0x0a, 0x37, 0x0a, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f,
      0x69, 0x36, 0x34, 0x0a, 0x08, 0x70, 0x6b, 0x65, 0x79, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x08, 0x66,
      0x75, 0x6c, 0x6c, 0x5f, 0x6b, 0x65, 0x79, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a,
      0x0b, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x03, 0xa0, 0x01, 0x02, 0x0a, 0x2e, 0x0a, 0x0e,
      0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x0a, 0x09,
      0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f,
      0x6b, 0x65, 0x79, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x25, 0x0a, 0x08,
      0x66, 0x75, 0x6c, 0x6c, 0x5f, 0x6b, 0x65, 0x79, 0x0a, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x6b,
      0x65, 0x79, 0x12, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x6b, 0x65, 0x79, 0x22, 0x03,
      0x4d, 0x75, 0x6c, 0x0a, 0x31, 0x0a, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x6b, 0x65,
      0x79, 0x12, 0x07, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x22, 0x09, 0x52, 0x65, 0x64, 0x75,
      0x63, 0x65, 0x53, 0x75, 0x6d, 0x2a, 0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d,
      0x73, 0x18, 0x00, 0xa0, 0x01, 0x02, 0x0a, 0x38, 0x0a, 0x17, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b,
      0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75,
      0x65, 0x12, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x22,
      0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x07, 0xa0, 0x01, 0x02,
      0x0a, 0x37, 0x0a, 0x0c, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34,
      0x0a, 0x08, 0x70, 0x76, 0x61, 0x6c, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x08, 0x66, 0x75, 0x6c, 0x6c,
      0x5f, 0x76, 0x61, 0x6c, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a, 0x0b, 0x0a, 0x04,
      0x61, 0x78, 0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x0a, 0x2e, 0x0a, 0x0e, 0x61, 0x74, 0x74,
      0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73, 0x6b, 0x0a, 0x09, 0x76, 0x61, 0x6c,
      0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x12, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x76, 0x61, 0x6c,
      0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x25, 0x0a, 0x08, 0x66, 0x75, 0x6c,
      0x6c, 0x5f, 0x76, 0x61, 0x6c, 0x0a, 0x08, 0x6d, 0x61, 0x73, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x12,
      0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x76, 0x61, 0x6c, 0x22, 0x03, 0x4d, 0x75, 0x6c,
      0x0a, 0x31, 0x0a, 0x0a, 0x6d, 0x61, 0x73, 0x6b, 0x65, 0x64, 0x5f, 0x76, 0x61, 0x6c, 0x12, 0x07,
      0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x22, 0x09, 0x52, 0x65, 0x64, 0x75, 0x63, 0x65, 0x53,
      0x75, 0x6d, 0x2a, 0x0f, 0x0a, 0x08, 0x6b, 0x65, 0x65, 0x70, 0x64, 0x69, 0x6d, 0x73, 0x18, 0x00,
      0xa0, 0x01, 0x02, 0x0a, 0x29, 0x0a, 0x07, 0x74, 0x6f, 0x6b, 0x5f, 0x69, 0x36, 0x34, 0x0a, 0x0a,
      0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78, 0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x30, 0x5f,
      0x69, 0x36, 0x34, 0x22, 0x09, 0x55, 0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a, 0x1f,
      0x0a, 0x07, 0x63, 0x68, 0x30, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x30, 0x22, 0x04,
      0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a,
      0x2e, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a,
      0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61, 0x78, 0x69, 0x73, 0x32, 0x12, 0x07, 0x63, 0x68, 0x31,
      0x5f, 0x69, 0x36, 0x34, 0x22, 0x09, 0x55, 0x6e, 0x73, 0x71, 0x75, 0x65, 0x65, 0x7a, 0x65, 0x0a,
      0x1f, 0x0a, 0x07, 0x63, 0x68, 0x31, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x03, 0x63, 0x68, 0x31, 0x22,
      0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02,
      0x0a, 0x1d, 0x0a, 0x03, 0x63, 0x68, 0x30, 0x0a, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x12,
      0x09, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71, 0x22, 0x03, 0x4d, 0x75, 0x6c, 0x0a,
      0x25, 0x0a, 0x07, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x12, 0x09, 0x6b, 0x65, 0x79, 0x5f,
      0x73, 0x75, 0x6d, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61, 0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74,
      0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2b, 0x0a, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75,
      0x6d, 0x5f, 0x66, 0x0a, 0x09, 0x73, 0x63, 0x61, 0x6c, 0x61, 0x72, 0x5f, 0x33, 0x64, 0x12, 0x0a,
      0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68,
      0x61, 0x70, 0x65, 0x0a, 0x21, 0x0a, 0x09, 0x7a, 0x65, 0x72, 0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71,
      0x0a, 0x0a, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33, 0x64, 0x12, 0x03, 0x63, 0x68,
      0x32, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x25, 0x0a, 0x07, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75,
      0x6d, 0x12, 0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x22, 0x04, 0x43, 0x61,
      0x73, 0x74, 0x2a, 0x09, 0x0a, 0x02, 0x74, 0x6f, 0x18, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x2b, 0x0a,
      0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x66, 0x0a, 0x09, 0x73, 0x63, 0x61, 0x6c,
      0x61, 0x72, 0x5f, 0x33, 0x64, 0x12, 0x0a, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d, 0x5f, 0x33,
      0x64, 0x22, 0x07, 0x52, 0x65, 0x73, 0x68, 0x61, 0x70, 0x65, 0x0a, 0x21, 0x0a, 0x09, 0x7a, 0x65,
      0x72, 0x6f, 0x73, 0x5f, 0x73, 0x65, 0x71, 0x0a, 0x0a, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x75, 0x6d,
      0x5f, 0x33, 0x64, 0x12, 0x03, 0x63, 0x68, 0x33, 0x22, 0x03, 0x41, 0x64, 0x64, 0x0a, 0x27, 0x0a,
      0x07, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x75, 0x6d, 0x0a, 0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36,
      0x34, 0x12, 0x0e, 0x61, 0x63, 0x74, 0x69, 0x76, 0x65, 0x5f, 0x74, 0x6f, 0x6b, 0x5f, 0x73, 0x75,
      0x6d, 0x22, 0x03, 0x44, 0x69, 0x76, 0x0a, 0x2c, 0x0a, 0x0c, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69,
      0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x0a, 0x0e, 0x61, 0x63, 0x74, 0x69, 0x76, 0x65, 0x5f, 0x74,
      0x6f, 0x6b, 0x5f, 0x73, 0x75, 0x6d, 0x12, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x22,
      0x03, 0x41, 0x64, 0x64, 0x0a, 0x24, 0x0a, 0x07, 0x72, 0x61, 0x77, 0x5f, 0x69, 0x64, 0x78, 0x0a,
      0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x12, 0x0b, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x6f,
      0x66, 0x66, 0x73, 0x65, 0x74, 0x22, 0x03, 0x4d, 0x6f, 0x64, 0x0a, 0x4f, 0x0a, 0x0b, 0x70, 0x65,
      0x61, 0x6b, 0x5f, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x0a, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f,
      0x64, 0x65, 0x70, 0x74, 0x68, 0x0a, 0x09, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73,
      0x12, 0x0b, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x06, 0x4f,
      0x6e, 0x65, 0x48, 0x6f, 0x74, 0x2a, 0x14, 0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0xff, 0xff,
      0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0xa0, 0x01, 0x02, 0x0a, 0x3e, 0x0a, 0x03, 0x63,
      0x68, 0x30, 0x0a, 0x03, 0x63, 0x68, 0x31, 0x0a, 0x03, 0x63, 0x68, 0x32, 0x0a, 0x03, 0x63, 0x68,
      0x33, 0x0a, 0x0b, 0x74, 0x61, 0x69, 0x6c, 0x5f, 0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x12, 0x06,
      0x6c, 0x6f, 0x67, 0x69, 0x74, 0x73, 0x22, 0x06, 0x43, 0x6f, 0x6e, 0x63, 0x61, 0x74, 0x2a, 0x0b,
      0x0a, 0x04, 0x61, 0x78, 0x69, 0x73, 0x18, 0x02, 0xa0, 0x01, 0x02, 0x12, 0x10, 0x77, 0x69, 0x6e,
      0x64, 0x6f, 0x77, 0x65, 0x64, 0x5f, 0x6b, 0x76, 0x5f, 0x74, 0x65, 0x73, 0x74, 0x2a, 0x1e, 0x08,
      0x04, 0x10, 0x07, 0x3a, 0x0d, 0x01, 0x01, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      0xff, 0x01, 0x42, 0x09, 0x6b, 0x65, 0x79, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x2a, 0x1e, 0x08,
      0x04, 0x10, 0x07, 0x3a, 0x0d, 0x01, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      0x01, 0x01, 0x42, 0x09, 0x76, 0x61, 0x6c, 0x5f, 0x73, 0x68, 0x61, 0x70, 0x65, 0x2a, 0x1d, 0x08,
      0x02, 0x08, 0x01, 0x08, 0x02, 0x08, 0x01, 0x10, 0x07, 0x3a, 0x04, 0x01, 0x02, 0x03, 0x04, 0x42,
      0x0b, 0x6b, 0x65, 0x79, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x2a, 0x1d, 0x08, 0x02,
      0x08, 0x01, 0x08, 0x01, 0x08, 0x02, 0x10, 0x07, 0x3a, 0x04, 0x01, 0x02, 0x03, 0x04, 0x42, 0x0b,
      0x76, 0x61, 0x6c, 0x5f, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x73, 0x2a, 0x10, 0x08, 0x01, 0x10,
      0x07, 0x3a, 0x01, 0x01, 0x42, 0x07, 0x6f, 0x6e, 0x65, 0x5f, 0x69, 0x36, 0x34, 0x2a, 0x10, 0x08,
      0x01, 0x10, 0x07, 0x3a, 0x01, 0x0a, 0x42, 0x07, 0x74, 0x65, 0x6e, 0x5f, 0x69, 0x36, 0x34, 0x2a,
      0x13, 0x08, 0x01, 0x10, 0x07, 0x3a, 0x01, 0x02, 0x42, 0x0a, 0x75, 0x6e, 0x73, 0x71, 0x5f, 0x61,
      0x78, 0x69, 0x73, 0x32, 0x2a, 0x14, 0x08, 0x03, 0x10, 0x07, 0x3a, 0x03, 0x01, 0x01, 0x01, 0x42,
      0x09, 0x73, 0x63, 0x61, 0x6c, 0x61, 0x72, 0x5f, 0x33, 0x64, 0x2a, 0x12, 0x08, 0x01, 0x10, 0x01,
      0x22, 0x04, 0x00, 0x00, 0x00, 0x00, 0x42, 0x06, 0x7a, 0x65, 0x72, 0x6f, 0x5f, 0x66, 0x2a, 0x11,
      0x10, 0x07, 0x3a, 0x01, 0x0c, 0x42, 0x0a, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x64, 0x65, 0x70, 0x74,
      0x68, 0x2a, 0x19, 0x08, 0x02, 0x10, 0x01, 0x22, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x1c,
      0x46, 0x42, 0x09, 0x70, 0x65, 0x61, 0x6b, 0x5f, 0x76, 0x61, 0x6c, 0x73, 0x5a, 0x1e, 0x0a, 0x09,
      0x69, 0x6e, 0x70, 0x75, 0x74, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f, 0x08, 0x06, 0x12,
      0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a, 0x21, 0x0a, 0x0c,
      0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x69, 0x64, 0x73, 0x12, 0x11, 0x0a, 0x0f,
      0x08, 0x07, 0x12, 0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x5a,
      0x23, 0x0a, 0x0e, 0x61, 0x74, 0x74, 0x65, 0x6e, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x6d, 0x61, 0x73,
      0x6b, 0x12, 0x11, 0x0a, 0x0f, 0x08, 0x07, 0x12, 0x0b, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12,
      0x03, 0x63, 0x74, 0x78, 0x5a, 0x37, 0x0a, 0x15, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79,
      0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x2e, 0x30, 0x2e, 0x6b, 0x65, 0x79, 0x12, 0x1e, 0x0a,
      0x1c, 0x08, 0x02, 0x12, 0x18, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08,
      0x02, 0x0a, 0x0a, 0x12, 0x08, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x73, 0x65, 0x71, 0x5a, 0x39, 0x0a,
      0x17, 0x70, 0x61, 0x73, 0x74, 0x5f, 0x6b, 0x65, 0x79, 0x5f, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73,
      0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x12, 0x1e, 0x0a, 0x1c, 0x08, 0x02, 0x12, 0x18,
      0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x0a, 0x12, 0x08, 0x70, 0x61, 0x73, 0x74,
      0x5f, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x02, 0x62, 0x1f, 0x0a, 0x06, 0x6c, 0x6f, 0x67, 0x69,
      0x74, 0x73, 0x12, 0x15, 0x0a, 0x13, 0x08, 0x01, 0x12, 0x0f, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05,
      0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02, 0x08, 0x10, 0x62, 0x2a, 0x0a, 0x0d, 0x70, 0x72, 0x65,
      0x73, 0x65, 0x6e, 0x74, 0x2e, 0x30, 0x2e, 0x6b, 0x65, 0x79, 0x12, 0x19, 0x0a, 0x17, 0x08, 0x02,
      0x12, 0x13, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x05,
      0x12, 0x03, 0x73, 0x65, 0x71, 0x62, 0x2c, 0x0a, 0x0f, 0x70, 0x72, 0x65, 0x73, 0x65, 0x6e, 0x74,
      0x2e, 0x30, 0x2e, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x12, 0x19, 0x0a, 0x17, 0x08, 0x02, 0x12, 0x13,
      0x0a, 0x02, 0x08, 0x02, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a,
      0x02, 0x08, 0x02, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  ScopedDir pkg{std::filesystem::temp_directory_path() / "ortgenai_windowed_kv_eviction"};
  std::error_code ec;
  std::filesystem::remove_all(pkg.path, ec);
  std::filesystem::create_directories(pkg.path);
  {
    std::ofstream model_out(pkg.path / "model.onnx", std::ios::binary);
    model_out.write(reinterpret_cast<const char*>(kWindowedKvGraph), sizeof(kWindowedKvGraph));
  }
  {
    std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
    cfg_out << R"({
  "model": {
    "type": "llama",
    "vocab_size": 16,
    "context_length": 6,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "filename": "model.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 3,
        "pad_value": 0,
        "alignment": "right",
        "slide_key_value_cache": true,
        "slide_inputs": true
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      }
    }
  },
  "search": {
    "do_sample": false,
    "max_length": 6
  }
})";
  }

  auto model = CreateModel(GetOrtEnv(), pkg.path.string().c_str());
  auto params = std::make_shared<GeneratorParams>(*model);
  auto lengths = params->p_device->Allocate<int32_t>(1);
  auto state = model->CreateState(lengths, *params);

  auto run_step = [&](std::initializer_list<int32_t> vals, int total_len, bool is_prefill) {
    auto span = params->p_device->Allocate<int32_t>(vals.size());
    std::copy(vals.begin(), vals.end(), span.CpuSpan().begin());
    if (is_prefill) {
      state->PreparePrefill();
    }
    auto out = state->Run(total_len, span);
    auto cpu = out.CopyDeviceToCpu();
    return std::vector<float>(cpu.begin(), cpu.end());
  };

  // Prefill [0, 0, 2, 3, 4, 5] (2 windows of 3, context_length=6): active [2, 3, 4, 5].
  auto logits1 = run_step({0, 0, 2, 3, 4, 5}, 6, /*is_prefill=*/true);
  EXPECT_FLOAT_EQ(logits1[0], 5.0f);
  EXPECT_FLOAT_EQ(logits1[1], 3.0f);
  EXPECT_FLOAT_EQ(logits1[2], 140.0f);
  EXPECT_FLOAT_EQ(logits1[3], 100.0f);

  // Decode 11 (evicts first pad) and 13 (evicts second pad): active [2, 3, 4, 5, 11, 13].
  auto logits2 = run_step({11}, 7, /*is_prefill=*/false);
  EXPECT_FLOAT_EQ(logits2[2], 250.0f);
  auto logits3 = run_step({13}, 8, /*is_prefill=*/false);
  EXPECT_FLOAT_EQ(logits3[2], 380.0f);

  // Decode-to-prefill [0, 6, 7]: physically evicts [2, 3, 4], retains [5, 11, 13], masks 0, adds [6, 7].
  auto logits4 = run_step({0, 6, 7}, 11, /*is_prefill=*/true);
  EXPECT_FLOAT_EQ(logits4[0], 7.0f);
  EXPECT_FLOAT_EQ(logits4[1], 7.0f);
  EXPECT_FLOAT_EQ(logits4[2], 420.0f);  // 10 * (5 + 11 + 13 + 6 + 7)
  EXPECT_FLOAT_EQ(logits4[3], 300.0f);  // 10 * (4 + 5 + 6 + 7 + 8)

  // Post-continuation decode [12]: physically evicts 5, retains [11, 13, 0(masked), 6, 7], adds 12 at pos=8.
  auto logits5 = run_step({12}, 12, /*is_prefill=*/false);
  EXPECT_FLOAT_EQ(logits5[0], 12.0f);
  EXPECT_FLOAT_EQ(logits5[1], 8.0f);
  EXPECT_FLOAT_EQ(logits5[2], 490.0f);  // 10 * (11 + 13 + 6 + 7 + 12)
  EXPECT_FLOAT_EQ(logits5[3], 350.0f);  // 10 * (5 + 6 + 7 + 8 + 9)

  // Exact-window BOS/EOS and equivalent explicitly padded vs generator-padded inputs:
  // check attention_mask, position_ids, and selected logits.
  auto read_ort_int_vec = [](OrtValue* tensor) {
    const auto info = tensor->GetTensorTypeAndShapeInfo();
    const size_t count = info->GetElementCount();
    std::vector<int64_t> out(count);
    if (info->GetElementType() == Ort::TypeToTensorType<int64_t>) {
      const auto* data = tensor->GetTensorData<int64_t>();
      std::copy_n(data, count, out.begin());
    } else {
      const auto* data = tensor->GetTensorData<int32_t>();
      for (size_t i = 0; i < count; ++i) out[i] = data[i];
    }
    return out;
  };

  {
    // Right-aligned (left-padded), window_size=3, context_length=6, BOS == PAD == 0.
    // 1a. Opt-in AppendTokenSequences([0, 5], {2}) -> [0, 0, 5] vs explicitly caller-padded [0, 0, 5] with {1, 3}.
    auto gen_padded = CreateGenerator(*model, *params);
    const std::array<int32_t, 2> bos_short{0, 5};
    std::array<std::span<const int32_t>, 1> bos_short_seqs{std::span<const int32_t>{bos_short}};
    const std::array<size_t, 1> bos_short_len{bos_short.size()};
    gen_padded->AppendTokenSequences(bos_short_seqs, bos_short_len);

    auto gen_explicit = CreateGenerator(*model, *params);
    const std::array<int32_t, 3> bos_explicit{0, 0, 5};
    gen_explicit->AppendTokens(bos_explicit, ValidTokenRange{1, 3});

    EXPECT_EQ(read_ort_int_vec(gen_padded->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 0, 1, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_padded->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_explicit->state_->GetInput("attention_mask")),
              read_ort_int_vec(gen_padded->state_->GetInput("attention_mask")));
    EXPECT_EQ(read_ort_int_vec(gen_explicit->state_->GetInput("position_ids")),
              read_ort_int_vec(gen_padded->state_->GetInput("position_ids")));

    auto logits_padded = gen_padded->GetLogits().CopyDeviceToCpu();
    auto logits_explicit = gen_explicit->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits_padded[0], 5.0f);
    EXPECT_FLOAT_EQ(logits_padded[1], 1.0f);
    EXPECT_FLOAT_EQ(logits_padded[2], 50.0f);
    EXPECT_FLOAT_EQ(logits_padded[3], 30.0f);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_FLOAT_EQ(logits_explicit[i], logits_padded[i]);
    }

    // 1b. Exact-window [0, 5, 6] on opt-in AppendTokenSequences({3}) keeps BOS unmasked at pos 0,
    // while default AppendTokenSequences and flat AppendTokens([0, 5, 6]) preserve caller-padded inference.
    auto gen_exact = CreateGenerator(*model, *params);
    const std::array<int32_t, 3> bos_exact{0, 5, 6};
    std::array<std::span<const int32_t>, 1> bos_exact_seqs{std::span<const int32_t>{bos_exact}};
    const std::array<size_t, 1> bos_exact_len{bos_exact.size()};
    gen_exact->AppendTokenSequences(bos_exact_seqs, bos_exact_len);
    EXPECT_EQ(read_ort_int_vec(gen_exact->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_exact->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 2}));
    auto logits_exact = gen_exact->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits_exact[0], 6.0f);
    EXPECT_FLOAT_EQ(logits_exact[1], 2.0f);
    EXPECT_FLOAT_EQ(logits_exact[2], 110.0f);
    EXPECT_FLOAT_EQ(logits_exact[3], 60.0f);

    auto gen_default_seq = CreateGenerator(*model, *params);
    gen_default_seq->AppendTokenSequences(bos_exact_seqs);
    EXPECT_EQ(read_ort_int_vec(gen_default_seq->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 0, 1, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_default_seq->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 1}));

    auto gen_flat_padded = CreateGenerator(*model, *params);
    gen_flat_padded->AppendTokens(bos_exact);
    EXPECT_EQ(read_ort_int_vec(gen_flat_padded->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 0, 1, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_flat_padded->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 1}));

    // 1c. Multi-window caller-padded all-pad [0, 0, 0, 0, 0, 0] with ValidTokenRange{0, 0}.
    auto gen_all_pad = CreateGenerator(*model, *params);
    auto all_pad_params = std::make_shared<GeneratorParams>(*model);
    all_pad_params->search.max_length = 8;
    model->config_->model.context_length = 8;
    gen_all_pad = CreateGenerator(*model, *all_pad_params);
    const std::array<int32_t, 6> all_pad_windows{0, 0, 0, 0, 0, 0};
    gen_all_pad->AppendTokens(all_pad_windows, ValidTokenRange{0, 0});
    EXPECT_EQ(read_ort_int_vec(gen_all_pad->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 0, 0, 0, 0, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_all_pad->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 0}));
    gen_all_pad->GenerateNextToken();  // 4
    gen_all_pad->GenerateNextToken();  // Runs 4 at pos=0 -> samples 8
    auto all_pad_seq = gen_all_pad->GetSequence(0).CopyDeviceToCpu();
    ASSERT_EQ(all_pad_seq.size(), 8u);
    EXPECT_EQ(all_pad_seq[6], 4);
    EXPECT_EQ(all_pad_seq[7], 8);
    model->config_->model.context_length = 6;
  }
  {
    // Left-aligned (right-padded), window_size=3, context_length=6, EOS == PAD == 0.
    auto left_model = CreateModel(GetOrtEnv(), pkg.path.string().c_str());
    left_model->config_->model.decoder.sliding_window->alignment = "left";
    auto left_params = std::make_shared<GeneratorParams>(*left_model);

    // 2a. 1 valid token: generator-padded [2] -> [2, 0, 0], flat caller-padded [2, 0, 0], and explicit {0, 1}.
    auto gen_one_padded = CreateGenerator(*left_model, *left_params);
    const std::array<int32_t, 1> one_tok{2};
    gen_one_padded->AppendTokens(one_tok);

    auto gen_one_flat_prepadded = CreateGenerator(*left_model, *left_params);
    const std::array<int32_t, 3> two_zeros{2, 0, 0};
    gen_one_flat_prepadded->AppendTokens(two_zeros);

    auto gen_one_explicit = CreateGenerator(*left_model, *left_params);
    gen_one_explicit->AppendTokens(two_zeros, ValidTokenRange{0, 1});

    EXPECT_EQ(read_ort_int_vec(gen_one_padded->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 1, 0, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_one_padded->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 0, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_one_flat_prepadded->state_->GetInput("attention_mask")),
              read_ort_int_vec(gen_one_padded->state_->GetInput("attention_mask")));
    EXPECT_EQ(read_ort_int_vec(gen_one_flat_prepadded->state_->GetInput("position_ids")),
              read_ort_int_vec(gen_one_padded->state_->GetInput("position_ids")));
    EXPECT_EQ(read_ort_int_vec(gen_one_explicit->state_->GetInput("attention_mask")),
              read_ort_int_vec(gen_one_padded->state_->GetInput("attention_mask")));
    EXPECT_EQ(read_ort_int_vec(gen_one_explicit->state_->GetInput("position_ids")),
              read_ort_int_vec(gen_one_padded->state_->GetInput("position_ids")));
    auto logits_one_padded = gen_one_padded->GetLogits().CopyDeviceToCpu();
    auto logits_one_flat_prepadded = gen_one_flat_prepadded->GetLogits().CopyDeviceToCpu();
    auto logits_one_explicit = gen_one_explicit->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits_one_padded[0], 2.0f);
    EXPECT_FLOAT_EQ(logits_one_padded[1], 0.0f);
    EXPECT_FLOAT_EQ(logits_one_padded[2], 20.0f);
    EXPECT_FLOAT_EQ(logits_one_padded[3], 10.0f);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_FLOAT_EQ(logits_one_flat_prepadded[i], logits_one_padded[i]);
      EXPECT_FLOAT_EQ(logits_one_explicit[i], logits_one_padded[i]);
    }

    // 2b. 2 valid tokens (trailing real EOS==0 + 1 pad): opt-in AppendTokenSequences([2, 0], {2}) vs explicit {0, 2}.
    auto gen_two_padded = CreateGenerator(*left_model, *left_params);
    const std::array<int32_t, 2> eos_short{2, 0};
    std::array<std::span<const int32_t>, 1> eos_short_seqs{std::span<const int32_t>{eos_short}};
    const std::array<size_t, 1> eos_short_len{eos_short.size()};
    gen_two_padded->AppendTokenSequences(eos_short_seqs, eos_short_len);

    auto gen_two_explicit = CreateGenerator(*left_model, *left_params);
    gen_two_explicit->AppendTokens(two_zeros, ValidTokenRange{0, 2});

    EXPECT_EQ(read_ort_int_vec(gen_two_padded->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 1, 1, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_two_padded->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_two_explicit->state_->GetInput("attention_mask")),
              read_ort_int_vec(gen_two_padded->state_->GetInput("attention_mask")));
    EXPECT_EQ(read_ort_int_vec(gen_two_explicit->state_->GetInput("position_ids")),
              read_ort_int_vec(gen_two_padded->state_->GetInput("position_ids")));
    auto logits_two_padded = gen_two_padded->GetLogits().CopyDeviceToCpu();
    auto logits_two_explicit = gen_two_explicit->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits_two_padded[0], 0.0f);
    EXPECT_FLOAT_EQ(logits_two_padded[1], 1.0f);
    EXPECT_FLOAT_EQ(logits_two_padded[2], 20.0f);
    EXPECT_FLOAT_EQ(logits_two_padded[3], 30.0f);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_FLOAT_EQ(logits_two_explicit[i], logits_two_padded[i]);
    }

    // 2c. Exact-window [2, 5, 0] on opt-in AppendTokenSequences({3}) keeps trailing EOS==0 at pos 2,
    // while default AppendTokenSequences masks trailing 0 at pos 2.
    auto gen_eos_exact = CreateGenerator(*left_model, *left_params);
    const std::array<int32_t, 3> eos_exact{2, 5, 0};
    std::array<std::span<const int32_t>, 1> eos_exact_seqs{std::span<const int32_t>{eos_exact}};
    const std::array<size_t, 1> eos_exact_len{eos_exact.size()};
    gen_eos_exact->AppendTokenSequences(eos_exact_seqs, eos_exact_len);
    EXPECT_EQ(read_ort_int_vec(gen_eos_exact->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(read_ort_int_vec(gen_eos_exact->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 2}));
    auto logits_eos_exact = gen_eos_exact->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits_eos_exact[0], 0.0f);
    EXPECT_FLOAT_EQ(logits_eos_exact[1], 2.0f);
    EXPECT_FLOAT_EQ(logits_eos_exact[2], 70.0f);
    EXPECT_FLOAT_EQ(logits_eos_exact[3], 60.0f);

    auto gen_eos_default = CreateGenerator(*left_model, *left_params);
    gen_eos_default->AppendTokenSequences(eos_exact_seqs);
    EXPECT_EQ(read_ort_int_vec(gen_eos_default->state_->GetInput("attention_mask")),
              (std::vector<int64_t>{0, 0, 0, 1, 1, 0}));
    EXPECT_EQ(read_ort_int_vec(gen_eos_default->state_->GetInput("position_ids")),
              (std::vector<int64_t>{0, 1, 0}));
  }
}

TEST(LogitsAllPadTest, NonPrefillMultiTokenRunSkipsChunkingAndPreservesAllVerifyRows) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "longrope-context-without-metadata");
  config->search.chunk_size = 2;
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  const size_t vocab_size = static_cast<size_t>(model->config_->model.vocab_size);
  const int32_t pad_id = model->config_->model.pad_token_id;
  const std::string& logits_name = model->config_->model.decoder.outputs.logits;

  auto params = std::make_shared<GeneratorParams>(*model);
  auto lengths = params->p_device->Allocate<int32_t>(1);
  auto state = model->CreateState(lengths, *params);

  // Explicit prefill of 4 tokens chunks by chunk_size=2, leaving raw logits with width 2.
  auto prompt = params->p_device->Allocate<int32_t>(4);
  const std::array<int32_t, 4> prompt_ids{0, 1, 0, 1};
  std::copy(prompt_ids.begin(), prompt_ids.end(), prompt.CpuSpan().begin());
  prompt.CopyCpuToDevice();
  state->PreparePrefill();
  (void)state->Run(4, prompt);
  ASSERT_NE(state->GetOutput(logits_name.c_str()), nullptr);
  EXPECT_EQ(state->GetOutput(logits_name.c_str())->GetTensorTypeAndShapeInfo()->GetShape()[1], 2);

  // Multi-token verification (without PreparePrefill) must not chunk and must retain all 4 rows,
  // even when the final draft token shares pad_token_id.
  auto verify = params->p_device->Allocate<int32_t>(4);
  const std::array<int32_t, 4> verify_ids{1, 0, 1, pad_id};
  std::copy(verify_ids.begin(), verify_ids.end(), verify.CpuSpan().begin());
  verify.CopyCpuToDevice();
  auto last_row = state->Run(8, verify).CopyDeviceToCpu();

  OrtValue* raw_verify = state->GetOutput(logits_name.c_str());
  ASSERT_NE(raw_verify, nullptr);
  const auto verify_shape = raw_verify->GetTensorTypeAndShapeInfo()->GetShape();
  ASSERT_EQ(verify_shape.size(), 3u);
  EXPECT_EQ(verify_shape[1], 4);

  const float* raw_data = raw_verify->GetTensorData<float>();
  EXPECT_NE(raw_data[2 * vocab_size], raw_data[3 * vocab_size]);
  for (size_t v = 0; v < vocab_size; ++v) {
    EXPECT_FLOAT_EQ(last_row[v], raw_data[3 * vocab_size + v]);
  }
}

TEST_P(WindowedPositionInputsTest, FillsNonSlidingMaskToCapacityAndRejectsFurtherDecode) {
  auto non_sliding_model = std::make_shared<PositionTestModel>(GetParam(), 1, 1);
  auto& sliding_window = non_sliding_model->config_->model.decoder.sliding_window.emplace();
  sliding_window.window_size = non_sliding_model->config_->model.context_length;
  sliding_window.slide_inputs = true;
  sliding_window.slide_key_value_cache = false;
  auto non_sliding_params = std::make_shared<GeneratorParams>(*non_sliding_model);
  PositionTestState non_sliding_state{*non_sliding_params, *non_sliding_model};

  WindowedPositionInputs non_sliding_inputs{non_sliding_state};
  non_sliding_inputs.Add();
  auto tokens = non_sliding_params->p_device->Allocate<int32_t>(static_cast<size_t>(sliding_window.window_size));
  auto values = tokens.CpuSpan();
  std::fill(values.begin(), values.end(), 2);
  values[0] = non_sliding_model->config_->model.pad_token_id;
  non_sliding_inputs.Update(tokens, sliding_window.window_size, sliding_window.window_size);

  const auto& mask_name = non_sliding_model->config_->model.decoder.inputs.attention_mask;
  auto read_mask0 = [&]() -> int64_t {
    const auto* tensor = non_sliding_state.GetInput(mask_name.c_str());
    return GetParam() ? tensor->GetTensorData<int64_t>()[0] : tensor->GetTensorData<int32_t>()[0];
  };
  EXPECT_EQ(read_mask0(), 0);
  non_sliding_inputs.Update(tokens.subspan(1, 1), sliding_window.window_size, 1);
  EXPECT_EQ(read_mask0(), 1);
  EXPECT_THROW(non_sliding_inputs.Update(tokens.subspan(1, 1), sliding_window.window_size + 1, 1),
               std::runtime_error);

  auto multi_window_model = std::make_shared<PositionTestModel>(GetParam(), 1, 1);
  auto& multi_sw = multi_window_model->config_->model.decoder.sliding_window.emplace();
  multi_sw.window_size = 3;
  multi_sw.slide_inputs = true;
  multi_sw.slide_key_value_cache = false;
  auto multi_params = std::make_shared<GeneratorParams>(*multi_window_model);
  PositionTestState multi_state{*multi_params, *multi_window_model};
  WindowedPositionInputs multi_inputs{multi_state};
  multi_inputs.Add();
  auto nine_tokens = multi_params->p_device->Allocate<int32_t>(9);
  std::fill(nine_tokens.CpuSpan().begin(), nine_tokens.CpuSpan().end(), 2);
  multi_inputs.Update(nine_tokens, 9, 3);
  multi_inputs.Update(nine_tokens, 9, 3);
  EXPECT_THROW(multi_inputs.Update(nine_tokens, 9, 3), std::runtime_error);
}

}  // namespace
}  // namespace Generators
