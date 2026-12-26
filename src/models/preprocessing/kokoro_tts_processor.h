// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "processor.h"
#include "models/spacy_pos_tagger.h"
#include "g2p_tokenizer.h"

namespace Generators {

struct KokoroTTSProcessor final : Processor {
  explicit KokoroTTSProcessor(const Model& model);

  std::unique_ptr<NamedTensors> Process(const Tokenizer& tokenizer, const Payload& payload) const override;

 private:
  std::shared_ptr<const Model> model_;
  // Declared before g2p_tokenizer_, which calls it, so it is destroyed after it.
  SpacyPosTagger pos_tagger_;
  ort_extensions::G2PTokenizer g2p_tokenizer_;
};

}  // namespace Generators
