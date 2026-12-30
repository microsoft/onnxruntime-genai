#include "generator/generators.h"
#include "gpt.h"

namespace Generators {

Gpt_Model::Gpt_Model(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{std::move(config)} {
  session_decoder_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());
  session_info_.Add(*session_decoder_);
}

std::unique_ptr<State> Gpt_Model::CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const {
  return std::make_unique<Gpt_State>(*this, sequence_lengths, params);
}

void Gpt_State::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  extra_inputs_.Add(extra_inputs, model_.session_decoder_->GetInputNames());
}

Gpt_State::Gpt_State(const Gpt_Model& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      position_inputs_{model, *this, sequence_lengths_unk, model_.config_->model.decoder.inputs.attention_mask} {
  input_ids_.Add();
  position_inputs_.Add();
  logits_.Add();
  kv_cache_.Add();
}

DeviceSpan<float> Gpt_State::Run(int total_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  const auto explicit_valid_range = std::exchange(prefill_valid_range_, std::nullopt);
  auto row_valid_lengths = std::exchange(prefill_row_valid_lengths_, {});
  const bool is_prefill = std::exchange(prefill_pending_, false);

  std::optional<ValidTokenRange> valid_range;
  if (params_->BatchBeamSize() == 1) {
    if (!is_prefill) {
      valid_range = ValidTokenRange{0, next_tokens.size()};
    } else if (explicit_valid_range.has_value()) {
      explicit_valid_range->ValidateForInputSize(next_tokens.size());
      valid_range = *explicit_valid_range;
    }
  } else if (!row_valid_lengths.empty()) {
    position_inputs_.PreparePrefillBatch(row_valid_lengths);
  }

  UpdateInputsOutputs(next_tokens, next_indices, total_length, valid_range, row_valid_lengths);

  State::Run(*model_.session_decoder_);

  return logits_.Get();
}

void Gpt_State::RewindTo(size_t index) {
  prefill_pending_ = false;
  prefill_valid_range_.reset();
  prefill_row_valid_lengths_.clear();
  position_inputs_.RewindTo(index);
  kv_cache_.RewindTo(index);
}

void Gpt_State::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> beam_indices,
                                    int total_length, std::optional<ValidTokenRange> valid_range,
                                    std::span<const size_t> row_valid_lengths) {
  input_ids_.Update(next_tokens, valid_range);
  size_t new_length = static_cast<size_t>(input_ids_.GetShape()[1]);
  position_inputs_.Update(next_tokens, total_length, static_cast<int>(new_length));
  kv_cache_.Update(beam_indices, total_length);
  logits_.Update(next_tokens, new_length, valid_range, row_valid_lengths);
}

}  // namespace Generators
