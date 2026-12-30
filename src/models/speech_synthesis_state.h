// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared base class for text-to-speech states.
//
// Speech synthesis bypasses the search/logits pipeline. Generator::SetInputs passes the
// processor's outputs to SetExtraInputs, each Synthesize() call runs one synthesis pass, and
// the resulting audio is read through GetOutput.

#pragma once

#include <cstddef>

#include "model.h"

namespace Generators {

struct SpeechSynthesisState : State {
  using State::State;

  // Runs the next synthesis pass. Throws when no input is pending.
  virtual void Synthesize() = 0;
  // True once inputs were set and no synthesis pass remains.
  virtual bool IsDone() const = 0;
  // Number of model input tokens received through SetExtraInputs.
  virtual size_t TokenCount() const = 0;
};

}  // namespace Generators
