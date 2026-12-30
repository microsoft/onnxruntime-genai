// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "decoding/speech_synthesis_decoding_strategy.h"

#include "generator/generators.h"
#include "models/speech_synthesis_state.h"

namespace Generators {

static SpeechSynthesisState& RequireSpeechSynthesisState(Generator& g) {
  auto* state = dynamic_cast<SpeechSynthesisState*>(g.state_.get());
  if (!state) {
    throw std::runtime_error("SpeechSynthesisDecodingStrategy requires SpeechSynthesisState");
  }
  return *state;
}

SpeechSynthesisDecodingStrategy::SpeechSynthesisDecodingStrategy(Generator& g)
    : speech_synthesis_state_{RequireSpeechSynthesisState(g)} {}

void SpeechSynthesisDecodingStrategy::Step(Generator& /*g*/) {
  speech_synthesis_state_.Synthesize();
}

}  // namespace Generators
