// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "kokoro_tts_processor.h"

#include <algorithm>
#include <filesystem>

#include "c_api_utils.hpp"
#include "op_def_struct.h"

namespace Generators {
namespace {
constexpr char kTokensInput[] = "tokens";
}

KokoroTTSProcessor::KokoroTTSProcessor(const Model& model)
    : model_{model.shared_from_this()}, pos_tagger_{model} {
  const auto& config = *model_->config_;
  const auto& kokoro = config.model.kokoro;
  if (kokoro.g2p_resources.empty() || kokoro.vocab_config.empty() || kokoro.inputs.tokens.empty()) {
    throw std::runtime_error("KokoroTTSProcessor requires G2P resources, vocabulary configuration, and a tokens input name.");
  }
  // G2P calls the tagger during Compute; it runs the POS model and copies the scores into G2P's tensor.
  const auto status = g2p_tokenizer_.Init(
      kokoro.lang_code,
      std::filesystem::u8path(config.ResolvePath(kokoro.g2p_resources).string()),
      std::filesystem::u8path(config.ResolvePath(kokoro.vocab_config).string()),
      [this](const Ort::Custom::Tensor<int64_t>& features, Ort::Custom::Tensor<float>& scores) -> OrtxStatus {
        const auto state = pos_tagger_.Run(features);
        const auto& result = state->GetPOSScores();
        const auto info = result.GetTensorTypeAndShapeInfo();
        std::copy_n(result.GetTensorData<float>(), info->GetElementCount(), scores.Allocate(info->GetShape()));
        return {};
      });
  if (!status.IsOk()) {
    throw std::runtime_error("KokoroTTSProcessor initialization: " + status.ToString());
  }
  model_->config_->AddMapping(kTokensInput, kokoro.inputs.tokens);
}

std::unique_ptr<NamedTensors> KokoroTTSProcessor::Process(const Tokenizer& /*tokenizer*/, const Payload& payload) const {
  if (payload.images || payload.audios) {
    throw std::runtime_error("KokoroTTSProcessor accepts text only.");
  }
  std::string_view text = payload.prompt;
  if (!payload.prompts.empty()) {
    if (payload.prompts.size() != 1 || !payload.prompts[0] || !payload.prompt.empty()) {
      throw std::runtime_error("KokoroTTSProcessor requires exactly one text prompt.");
    }
    text = payload.prompts[0];
  }

  Ort::Custom::Tensor<int64_t> input_ids(&ort_extensions::CppAllocator::Instance());
  const auto status = g2p_tokenizer_.Compute(text, input_ids);
  if (!status.IsOk()) {
    throw std::runtime_error("KokoroTTSProcessor G2P: " + status.ToString());
  }
  auto tokens = OrtValue::CreateTensor<int64_t>(model_->allocator_cpu_, input_ids.Shape());
  std::copy_n(input_ids.Data(), input_ids.NumberOfElement(), tokens->GetTensorMutableData<int64_t>());
  auto result = std::make_unique<NamedTensors>();
  result->emplace(kTokensInput, std::make_shared<Tensor>(std::move(tokens)));
  return result;
}

}  // namespace Generators
