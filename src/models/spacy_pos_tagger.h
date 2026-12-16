// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "model.h"
#include "ortx_g2p_tokenizer.h"

namespace Generators {

struct SpacyPosTaggerState final : State {
  SpacyPosTaggerState(const Model& model, const GeneratorParams& params, std::shared_ptr<OrtSession> session,
                      DeviceInterface& session_device, std::unique_ptr<OrtValue> features);

  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices = {}) override;
  const OrtValue& GetPOSScores() const;

 private:
  std::shared_ptr<OrtSession> pos_session_;
  std::unique_ptr<OrtValue> features_;
  std::unique_ptr<OrtValue> scores_;
};

struct SpacyPosTagger {
  explicit SpacyPosTagger(const Model& model);

  std::unique_ptr<SpacyPosTaggerState> Run(
      const Ort::Custom::Tensor<int64_t>& features) const;

 private:
  void Initialize();

  const Model& model_;
  std::unique_ptr<OrtSessionOptions> session_options_;
  std::shared_ptr<OrtSession> session_;
  DeviceInterface* session_device_{};
};

}  // namespace Generators
