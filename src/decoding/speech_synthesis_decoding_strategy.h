// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once
#include "decoding/decoding_strategy.h"

namespace Generators {

struct Generator;
struct SpeechSynthesisState;

// Drives text-to-speech models, which bypass the search/logits pipeline: each step runs one
// synthesis pass.
struct SpeechSynthesisDecodingStrategy final : DecodingStrategy {
  explicit SpeechSynthesisDecodingStrategy(Generator& g);
  void Step(Generator& g) override;

 private:
  SpeechSynthesisState& speech_synthesis_state_;
};

}  // namespace Generators
