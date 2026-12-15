// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "processor.h"
#include "ortx_g2p_tokenizer.h"

namespace Generators {

struct SpacyPosTagger;

struct KokoroTTSProcessor final : Processor {
  KokoroTTSProcessor(std::shared_ptr<const Model> model, const SpacyPosTagger& pos_tagger);

  using Processor::Process;
  std::unique_ptr<NamedTensors> Process(const Payload& payload) const override;

 private:
  std::shared_ptr<const Model> model_;
  const SpacyPosTagger& pos_tagger_;
  ort_extensions::G2PTokenizer g2p_tokenizer_;
};

}  // namespace Generators
