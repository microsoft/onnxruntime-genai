// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/media.h"

namespace Generators {

inline size_t MediaAddBytes(size_t left, size_t right) {
  if (right > std::numeric_limits<size_t>::max() - left)
    throw std::overflow_error("Media allocation size overflows size_t.");
  return left + right;
}

inline size_t MediaMultiplyBytes(size_t left, size_t right) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    throw std::overflow_error("Media allocation size overflows size_t.");
  return left * right;
}

// Inputs for one vision encoder run. `owned` keeps OrtValues created over item memory alive for the run.
struct VisionInputs {
  std::vector<const char*> names;
  std::vector<OrtValue*> values;
  std::vector<std::unique_ptr<OrtValue>> owned;
};

// Everything the Engine needs from one family of vision-language models: how prompts carrying images are checked
// and expanded, how preprocessed images are split into MediaItems, and how a vision encoder is fed. A new model
// family implements this interface and one factory/validator pair; the MediaStore does not change.
class MediaCodec {
 public:
  virtual ~MediaCodec() = default;

  // Rejects text tokens that would be read as image markers.
  virtual void ValidateTextTokens(std::span<const int32_t> tokens) const = 0;

  // Validates the formatted prompt, runs the model's preprocessing and returns the expanded tokens together with
  // one interned MediaItem per image. Throws std::invalid_argument for inputs that do not fit the budgets.
  virtual PreparedMediaTurn Prepare(MediaStore& store, const std::string& prompt, std::span<const int32_t> raw_tokens,
                                    const Images* images, size_t first_row, size_t remaining_rows) = 0;

  // Names and values of the vision encoder inputs for `item`.
  virtual void BuildVisionInputs(MediaItem& item, VisionInputs& inputs) const = 0;
};

// Chooses the codec by model type.
std::unique_ptr<MediaCodec> CreateMediaCodec(DecoderOnly_Model& model);

// Checks that the decoder position inputs and the vision encoder match the contract of the model's codec.
// Called once the decoder, CPU embedding and vision session exist.
void ValidatePackedVisionContract(const DecoderOnly_Model& model);

// Per-family factories and contract checks, defined next to each codec.
std::unique_ptr<MediaCodec> CreateQwenMediaCodec(DecoderOnly_Model& model);
void ValidateQwenPackedVision(const DecoderOnly_Model& model);
std::unique_ptr<MediaCodec> CreateGemma4MediaCodec(DecoderOnly_Model& model);
void ValidateGemma4PackedVision(const DecoderOnly_Model& model);

}  // namespace Generators
