// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "spacy_pos_tagger.h"

#include <algorithm>
#include <array>
#include <gsl/util>

#include "op_def_struct.h"
#include "session_options.h"

namespace Generators {

void SpacyPosTagger::Initialize() {
  const auto& config = model_.config_->model.pos_tagger;
  if (config.filename.empty()) {
    throw std::runtime_error("SpacyPosTagger: model.pos_tagger.filename is required.");
  }
  const auto& options = config.session_options
                            ? *config.session_options
                            : model_.config_->model.decoder.session_options;
  session_options_ = OrtSessionOptions::Create();
  ApplySessionOptionsFromConfig(*model_.config_, options, *session_options_);
  SetProviderSessionOptions(*session_options_, options.providers, options.provider_options,
                            false, *model_.config_, true);
  session_device_ = ResolveSessionDevice(options, false);
  // CreateSession is non-const only because it records paged host view state for the decoder's own session, which
  // this session never is. EnsureEngramSession calls it the same way.
  session_ = const_cast<Model&>(model_).CreateSession(GetOrtEnv(), config.filename, session_options_.get());
  if (session_->GetInputNames() != std::vector<std::string>{"features"} ||
      session_->GetOutputNames() != std::vector<std::string>{"scores"}) {
    throw std::runtime_error("SpacyPosTagger: expected one input 'features' and one output 'scores'.");
  }
  SessionInfo info;
  info.Add(*session_);
  const auto input_shape = info.GetInputShape("features");
  const auto output_shape = info.GetOutputShape("scores");
  if (info.GetInputDataType("features") != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
      info.GetOutputDataType("scores") != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      input_shape.size() != 3 || input_shape[0] >= 0 || input_shape[1] != 6 || input_shape[2] != 4 ||
      output_shape.size() != 2 || output_shape[0] >= 0 || output_shape[1] != 50) {
    throw std::runtime_error("SpacyPosTagger: expected int64[N, 6, 4] features and float32[N, 50] scores with dynamic N.");
  }
}

SpacyPosTagger::SpacyPosTagger(const Model& model) : model_{model} {
  Initialize();
}

SpacyPosTaggerState::SpacyPosTaggerState(
    const Model& model, const GeneratorParams& params, std::shared_ptr<OrtSession> session,
    DeviceInterface& session_device, std::unique_ptr<OrtValue> features)
    : State{params, model, &session_device},
      pos_session_{std::move(session)},
      features_{std::move(features)} {
  if (!pos_session_) {
    throw std::runtime_error("SpacyPosTagger: a POS session is required.");
  }
  if (!features_ ||
      features_->GetTensorTypeAndShapeInfo()->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
    throw std::runtime_error("SpacyPosTagger: features must be an int64 tensor.");
  }
  const auto shape = features_->GetTensorTypeAndShapeInfo()->GetShape();
  if (shape.size() != 3 || shape[0] < 0 || shape[1] != 6 || shape[2] != 4) {
    throw std::runtime_error("SpacyPosTagger: features must have shape [N, 6, 4].");
  }
  if (!DeviceForTensor(*features_, session_device).IsHostAccessible()) {
    throw std::runtime_error("SpacyPosTagger: feature storage must be CPU-readable.");
  }
  input_names_.push_back("features");
  inputs_.push_back(features_.get());
  output_names_.push_back("scores");
  outputs_.push_back(nullptr);
  if (model.config_->model.pos_tagger.run_options) {
    SetRunOptions(*model.config_->model.pos_tagger.run_options);
  }
}

DeviceSpan<float> SpacyPosTaggerState::Run(
    int /*total_length*/, DeviceSpan<int32_t>& /*next_tokens*/,
    DeviceSpan<int32_t> /*next_indices*/) {
  ThrowErrorIfSessionTerminated(session_terminated_);
  scores_.reset();
  outputs_[0] = nullptr;
  const auto count = features_->GetTensorTypeAndShapeInfo()->GetShape()[0];
  std::unique_ptr<OrtValue> result;
  if (count == 0) {
    result = OrtValue::CreateTensor<float>(model_.allocator_cpu_, std::array<int64_t, 2>{0, 50});
  } else {
    // Own the fetched output even if common run bookkeeping throws after ORT returns it.
    auto retain_output = gsl::finally([&] {
      result.reset(outputs_[0]);
      outputs_[0] = nullptr;
    });
    State::Run(*pos_session_);
  }
  if (!result) {
    throw std::runtime_error("SpacyPosTagger: inference did not return scores.");
  }
  const auto info = result->GetTensorTypeAndShapeInfo();
  if (info->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      info->GetShape() != std::vector<int64_t>{count, 50}) {
    throw std::runtime_error("SpacyPosTagger: scores must be float32[N, 50].");
  }
  if (!DeviceForTensor(*result, *p_session_device_).IsHostAccessible()) {
    throw std::runtime_error("SpacyPosTagger: ORT did not return CPU-readable scores.");
  }
  scores_ = std::move(result);
  outputs_[0] = scores_.get();
  return {};
}

const OrtValue& SpacyPosTaggerState::GetPOSScores() const {
  ThrowErrorIfSessionTerminated(session_terminated_);
  if (!scores_) {
    throw std::runtime_error("SpacyPosTagger: Run must succeed before GetPOSScores.");
  }
  return *scores_;
}

std::unique_ptr<SpacyPosTaggerState> SpacyPosTagger::Run(
    const Ort::Custom::Tensor<int64_t>& features) const {
  if (!features || features.Shape().size() != 3 || features.Shape()[0] < 0 ||
      features.Shape()[1] != 6 || features.Shape()[2] != 4) {
    throw std::runtime_error("SpacyPosTagger: initialized features with shape [N, 6, 4] are required.");
  }
  auto input = OrtValue::CreateTensor<int64_t>(model_.allocator_cpu_, features.Shape());
  const auto count = input->GetTensorTypeAndShapeInfo()->GetElementCount();
  if (count != 0) {
    if (!features.Data()) {
      throw std::runtime_error("SpacyPosTagger: nonempty features have no data.");
    }
    std::copy_n(features.Data(), count, input->GetTensorMutableData<int64_t>());
  }
  auto params = CreateGeneratorParams(model_);
  params->use_graph_capture = false;
  params->use_multi_profile = false;
  auto state = std::make_unique<SpacyPosTaggerState>(
      model_, *params, session_, *session_device_, std::move(input));
  DeviceSpan<int32_t> unused_tokens;
  state->Run(0, unused_tokens);
  return state;
}

}  // namespace Generators
