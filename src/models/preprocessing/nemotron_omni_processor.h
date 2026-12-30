// Copyright (C) [2026] Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License. See License.txt in the project root for
// license information.

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "models/model.h"
#include "models/preprocessing/processor.h"
#include "ortx_processor.h"

namespace Generators {

// Patch grid {width, height} the checkpoint's image processor picks for an image of the given
// pixel size: the aspect ratio is kept, the patch count stays inside the checkpoint's budget, and
// both sides are a multiple of the pixel-shuffle factor so the image tokens divide evenly.
std::pair<int64_t, int64_t> NemotronOmniImagePatchGrid(int64_t width, int64_t height);

// Throws unless a vision encoder that declares `declared_shape` for pixel_values takes the
// [1, 3, height, width] tensor this processor makes. An encoder exported for fixed-size tiles
// declares a height and width of its own, which an image resized to its own grid does not match.
void CheckNemotronOmniPixelShape(const std::vector<int64_t>& declared_shape, int64_t height, int64_t width);

// Replaces every <image> in the prompt with <img>, one <image> per feature row, and </img>.
// The prompt must hold exactly one <image> per entry of tokens_per_image.
std::string ExpandNemotronOmniImageTokens(const std::string& prompt, const std::vector<int64_t>& tokens_per_image);

// Antialiased bicubic resize of an interleaved 8-bit RGB image into planar float [3, height, width],
// still on the 0..255 scale. It follows torch.nn.functional.interpolate(mode="bicubic",
// antialias=True, align_corners=False), which the checkpoint's processor uses; another resampler
// moves the pixels enough to change the vision features.
std::vector<float> ResizeNemotronOmniImage(const uint8_t* rgb, int64_t source_height, int64_t source_width,
                                           int64_t target_height, int64_t target_width);

// Native processor for nemotron_h_omni. It covers text and one image per request; audio and video
// still reach the model as caller-made named tensors. The image path is the dynamic-resolution one
// of the BF16 checkpoint's processor (see docs/NemotronOmni.md for the exports it fits).
struct NemotronOmniProcessor : Processor {
  NemotronOmniProcessor(Config& config, const SessionInfo& session_info);

  std::unique_ptr<NamedTensors> Process(const Tokenizer& tokenizer, const Payload& payload) const override;

 private:
  ort_extensions::OrtxObjectPtr<OrtxProcessor> image_decoder_;
  bool has_vision_{};
  bool takes_video_frames_{};  // model.vision is a video encoder that a config overlay swapped in
  ONNXTensorElementDataType pixel_values_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  std::vector<int64_t> pixel_values_shape_;  // as the vision encoder declares it
};

}  // namespace Generators
