// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "processor.h"

namespace Generators {

struct Florence2Processor : Processor {
  Florence2Processor(Config& config, const SessionInfo& session_info);
  void ConfigureTokenizer(Tokenizer& tokenizer) const override;
  std::unique_ptr<NamedTensors> Process(const Tokenizer& tokenizer, const Payload& payload) const override;
  static std::string ExpandPrompt(std::string_view prompt);

 private:
  ort_extensions::OrtxObjectPtr<OrtxProcessor> image_processor_;
  ONNXTensorElementDataType pixel_type_;
  std::string pixel_name_;
  int32_t decoder_start_;
  int32_t bos_;
  int visual_tokens_;
  int source_limit_;
};

}  // namespace Generators
