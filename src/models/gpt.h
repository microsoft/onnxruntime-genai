#pragma once
#include "model.h"
#include "models/io/input_ids.h"
#include "models/io/logits.h"
#include "io/combined_kv_cache.h"
#include "models/io/default_position_inputs.h"
#include "models/io/extra_inputs.h"

namespace Generators {

struct Gpt_Model : Model {
  Gpt_Model(std::unique_ptr<Config> config, OrtEnv& ort_env);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const override;

  std::unique_ptr<OrtSession> session_decoder_;
};

struct Gpt_State : State {
  Gpt_State(const Gpt_Model& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params);

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) override;

  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) override;

  void RewindTo(size_t index) override;
  bool SupportsExplicitPrefillLengths() const override { return true; }

 private:
  void UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> beam_indices, int current_length,
                           std::optional<ValidTokenRange> valid_range = std::nullopt,
                           std::span<const size_t> row_valid_lengths = {});

  const Gpt_Model& model_;

  DefaultInputIDs input_ids_{*this};
  Logits logits_{*this};
  CombinedKeyValueCache kv_cache_{*this};
  DefaultPositionInputs position_inputs_;
  ExtraInputs extra_inputs_{*this};
};
}  // namespace Generators
