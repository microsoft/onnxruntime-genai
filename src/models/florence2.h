// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "model.h"

namespace Generators {

struct Florence2Model : Model {
  Florence2Model(std::unique_ptr<Config> config, OrtEnv& ort_env);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths,
                                     const GeneratorParams& params) const override;

  static constexpr char SourceIds[] = "encoder_input_ids";
  static constexpr char SourceMask[] = "source_attention_mask";
  static constexpr char CrossMask[] = "encoder_attention_mask";

  std::unique_ptr<OrtSession> encoder_;
  std::unique_ptr<OrtSession> decoder_;
};

}  // namespace Generators
