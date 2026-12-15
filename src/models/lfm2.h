// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once
#include "model.h"
#include "models/io/input_ids.h"
#include "models/io/logits.h"
#include "io/kv_cache.h"
#include "models/io/position_inputs.h"
#include "models/io/extra_inputs.h"

namespace Generators {

struct LFM2_Model : Model {
  LFM2_Model(std::unique_ptr<Config> config, OrtEnv& ort_env);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params) const override;

  std::unique_ptr<OrtSession> session_decoder_;
};

struct LFM2_State : State {
  LFM2_State(const LFM2_Model& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params);

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) override;

  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) override;

  void StartTurn() override {
    input_ids_.StartTurn();
    position_inputs_->StartTurn();
  }
  void RewindTo(size_t index) override;

 private:
  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> beam_indices, int total_length);
  std::vector<int64_t> PaddedRowLengths(DeviceSpan<int32_t>& next_tokens);
  void RunRowsAlone(std::span<const int64_t> lengths);

  const LFM2_Model& model_;

  DefaultInputIDs input_ids_{*this};
  Logits logits_{*this};
  std::unique_ptr<KeyValueCache> cache_;
  std::unique_ptr<PositionInputs> position_inputs_;
  ExtraInputs extra_inputs_{*this};
  size_t extra_inputs_begin_{};
};

}  // namespace Generators
