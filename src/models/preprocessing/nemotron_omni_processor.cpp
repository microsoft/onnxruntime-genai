// Copyright (C) [2026] Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License. See License.txt in the project root for
// license information.

#include "generator/generators.h"
#include "models/model.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/nemotron_omni_processor.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace Generators {
namespace {

// Properties of the weights, not tunables: the image settings of the processor published with the
// BF16 checkpoint, which resizes each image to one patch grid of its own. A processor that cuts an
// image into fixed-size tiles and may add a thumbnail, as the one published with the NVFP4
// checkpoint does, follows another contract that this file does not implement. The model type is
// the same for both, so Process checks the resized image against the encoder's declared input.
constexpr int64_t kPatchSize = 16;
constexpr int64_t kDownsampleFactor = 2;  // pixel-shuffle ratio 0.5
constexpr int64_t kMinPatches = 1024;
constexpr int64_t kMaxPatches = 13312;
constexpr int64_t kMaxModelLength = 16384;
constexpr std::array<float, 3> kImageMean{0.48145466f, 0.4578275f, 0.40821073f};
constexpr std::array<float, 3> kImageStd{0.26862954f, 0.26130258f, 0.27577711f};

constexpr std::string_view kImageToken = "<image>";
constexpr std::string_view kImageStartToken = "<img>";
constexpr std::string_view kImageEndToken = "</img>";

// The name the video encoder of an export gives the frames of a clip. The config overlay that
// swaps that encoder in for model.vision sets model.vision.inputs.pixel_values to it.
constexpr std::string_view kVideoFramesName = "pixel_values_videos";

// The model directory carries no processor configuration, so the decode-only workflow is given
// to ort-extensions inline.
constexpr char kImageDecoderDefinition[] =
    R"({"processor":{"name":"nemotron_omni_image_decoder","transforms":[)"
    R"({"operation":{"name":"decode_image","type":"DecodeImage","attrs":{"color_space":"RGB"}}}]}})";

// The checkpoint's processor rounds with Python's round(), which sends ties to the even neighbour.
int64_t RoundHalfToEven(double value) {
  const double floor = std::floor(value);
  const double fraction = value - floor;
  const auto lower = static_cast<int64_t>(floor);
  if (fraction > 0.5) return lower + 1;
  if (fraction < 0.5) return lower;
  return lower % 2 == 0 ? lower : lower + 1;
}

struct DecodedImage {
  const uint8_t* data;
  int64_t height;
  int64_t width;
};

DecodedImage GetDecodedImage(OrtxTensor* tensor) {
  extDataType_t type{};
  CheckResult(OrtxGetTensorType(tensor, &type));
  if (type != kOrtxUint8) {
    throw std::runtime_error("NemotronOmniProcessor: the decoded image must hold 8-bit pixels.");
  }
  const uint8_t* data{};
  const int64_t* shape{};
  size_t rank{};
  CheckResult(OrtxGetTensorData(tensor, reinterpret_cast<const void**>(&data), &shape, &rank));
  if (rank == 3 && shape[2] == 3) {
    return {data, shape[0], shape[1]};
  }
  if (rank == 4 && shape[0] == 1 && shape[3] == 3) {
    return {data, shape[1], shape[2]};
  }
  throw std::runtime_error("NemotronOmniProcessor: the decoded image must have shape [H,W,3] or [1,H,W,3].");
}

// Taps of one output position along one axis.
struct AxisTaps {
  int64_t first;
  int64_t count;
  size_t offset;  // into AxisWeights::weights
};

struct AxisWeights {
  std::vector<AxisTaps> taps;
  std::vector<float> weights;
};

float BicubicFilter(float x) {
  constexpr double a = -0.5;
  double v = std::abs(static_cast<double>(x));
  if (v < 1.0) return static_cast<float>(((a + 2.0) * v - (a + 3.0)) * v * v + 1.0);
  if (v < 2.0) return static_cast<float>((((v - 5.0) * v + 8.0) * v - 4.0) * a);
  return 0.0f;
}

// Same tap positions and single-precision weights as torch's antialiased resize: when shrinking,
// the filter is stretched by the scale so every source pixel under the footprint contributes.
AxisWeights ComputeAxisWeights(int64_t input_size, int64_t output_size) {
  constexpr float kHalfFilterWidth = 2.0f;
  const float scale = static_cast<float>(input_size) / static_cast<float>(output_size);
  const float support = scale >= 1.0f ? kHalfFilterWidth * scale : kHalfFilterWidth;
  const float inverse_scale = scale >= 1.0f ? 1.0f / scale : 1.0f;

  AxisWeights axis;
  axis.taps.reserve(static_cast<size_t>(output_size));
  for (int64_t i = 0; i < output_size; ++i) {
    const float center = scale * (static_cast<float>(i) + 0.5f);
    const int64_t first = std::max<int64_t>(static_cast<int64_t>(center - support + 0.5f), 0);
    const int64_t count = std::max<int64_t>(
        std::min<int64_t>(static_cast<int64_t>(center + support + 0.5f), input_size) - first, 0);
    const size_t offset = axis.weights.size();
    float total = 0.0f;
    for (int64_t j = 0; j < count; ++j) {
      const float weight = BicubicFilter((static_cast<float>(j + first) - center + 0.5f) * inverse_scale);
      axis.weights.push_back(weight);
      total += weight;
    }
    if (total != 0.0f) {
      for (int64_t j = 0; j < count; ++j) axis.weights[offset + static_cast<size_t>(j)] /= total;
    }
    axis.taps.push_back({first, count, offset});
  }
  return axis;
}

std::string ResolvePrompt(const Payload& payload) {
  if (payload.prompts.size() > 1) {
    throw std::runtime_error("NemotronOmniProcessor: one prompt per call is supported.");
  }
  if (!payload.prompts.empty()) {
    if (payload.prompts[0] == nullptr) {
      throw std::runtime_error("NemotronOmniProcessor: the prompt list must not contain a null prompt.");
    }
    return payload.prompts[0];
  }
  return payload.prompt;
}

std::shared_ptr<Tensor> MakeInputIds(const std::vector<int32_t>& input_ids, Ort::Allocator& allocator) {
  const std::vector<int64_t> shape{1, static_cast<int64_t>(input_ids.size())};
  auto value = OrtValue::CreateTensor<int32_t>(allocator, shape);
  std::copy(input_ids.begin(), input_ids.end(), value->GetTensorMutableData<int32_t>());
  return std::make_shared<Tensor>(std::move(value));
}

}  // namespace

std::pair<int64_t, int64_t> NemotronOmniImagePatchGrid(int64_t width, int64_t height) {
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("NemotronOmniProcessor: the image has no pixels.");
  }
  const int64_t budget =
      std::clamp((kMaxModelLength - 4) * kDownsampleFactor * kDownsampleFactor, kMinPatches, kMaxPatches);
  const int64_t closest_height = RoundHalfToEven(static_cast<double>(height) / kPatchSize + 0.5);
  const int64_t closest_width = RoundHalfToEven(static_cast<double>(width) / kPatchSize + 0.5);
  const double factor =
      std::min(std::sqrt(static_cast<double>(budget) / static_cast<double>(closest_height * closest_width)), 1.0);
  auto target_height = static_cast<int64_t>(std::floor(factor * static_cast<double>(closest_height)));
  auto target_width = static_cast<int64_t>(std::floor(factor * static_cast<double>(closest_width)));
  const auto too_elongated = [width, height] {
    return std::runtime_error("NemotronOmniProcessor: a " + std::to_string(width) + "x" + std::to_string(height) +
                              " image is too elongated for the model's patch grid.");
  };
  // Shrinking an image whose long side alone exceeds the patch budget rounds its short side down
  // to no patch at all, which leaves nothing to scale back up below.
  if (target_height <= 0 || target_width <= 0) {
    throw too_elongated();
  }
  if (budget > kMinPatches && target_height * target_width < kMinPatches) {
    const double up = std::sqrt(static_cast<double>(kMinPatches) / static_cast<double>(target_height * target_width));
    target_height = static_cast<int64_t>(std::ceil(up * static_cast<double>(target_height)));
    target_width = static_cast<int64_t>(std::ceil(up * static_cast<double>(target_width)));
  }
  // Grow a side to the next multiple of the pixel-shuffle factor when the budget allows, else shrink it.
  if (const int64_t remainder = target_height % kDownsampleFactor; remainder != 0) {
    if ((target_height + kDownsampleFactor - remainder) * target_width <= budget) {
      target_height += kDownsampleFactor - remainder;
    } else {
      target_height = std::max(kDownsampleFactor, target_height - remainder);
    }
  }
  if (const int64_t remainder = target_width % kDownsampleFactor; remainder != 0) {
    if (target_height * (target_width + kDownsampleFactor - remainder) <= budget) {
      target_width += kDownsampleFactor - remainder;
    } else {
      target_width = std::max(kDownsampleFactor, target_width - remainder);
    }
  }
  // A one-patch side is raised to the pixel-shuffle factor whatever the budget, so a long side of
  // more than the budget over that factor overruns it.
  if (target_height * target_width > budget) {
    throw too_elongated();
  }
  return {target_width, target_height};
}

void CheckNemotronOmniPixelShape(const std::vector<int64_t>& declared_shape, int64_t height, int64_t width) {
  const std::array<int64_t, 4> produced{1, 3, height, width};
  bool accepted = declared_shape.size() == produced.size();
  for (size_t i = 0; accepted && i < produced.size(); ++i) {
    accepted = declared_shape[i] <= 0 || declared_shape[i] == produced[i];  // a symbolic dimension takes any size
  }
  if (accepted) {
    return;
  }
  std::string declared;
  for (const int64_t dim : declared_shape) {
    declared += (declared.empty() ? "" : ", ") + (dim > 0 ? std::to_string(dim) : std::string("?"));
  }
  throw std::runtime_error(
      "NemotronOmniProcessor: the vision encoder takes pixel_values of shape [" + declared +
      "], but this processor resizes an image to one patch grid of its own, here [1, 3, " + std::to_string(height) +
      ", " + std::to_string(width) +
      "]. An export whose processor cuts images into fixed-size tiles is not supported: prepare pixel_values and "
      "num_image_tokens for it and pass them as named tensors.");
}

std::string ExpandNemotronOmniImageTokens(const std::string& prompt, const std::vector<int64_t>& tokens_per_image) {
  size_t num_markers = 0;
  for (size_t match = prompt.find(kImageToken); match != std::string::npos;
       match = prompt.find(kImageToken, match + kImageToken.size())) {
    ++num_markers;
  }
  // The embedding model puts one vision feature row at each <image> position, so a marker count
  // that differs from the image count would misalign the features with the text.
  if (num_markers != tokens_per_image.size()) {
    throw std::runtime_error("NemotronOmniProcessor: the prompt contains " + std::to_string(num_markers) + " " +
                             std::string(kImageToken) + " tokens but " + std::to_string(tokens_per_image.size()) +
                             " images were provided. Put exactly one " + std::string(kImageToken) +
                             " in the prompt per image.");
  }

  std::string expanded;
  expanded.reserve(prompt.size());
  size_t next_image = 0;
  size_t position = 0;
  for (size_t match = prompt.find(kImageToken, position); match != std::string::npos;
       match = prompt.find(kImageToken, position)) {
    expanded.append(prompt, position, match - position);
    expanded += kImageStartToken;
    for (int64_t i = 0; i < tokens_per_image[next_image]; ++i) expanded += kImageToken;
    expanded += kImageEndToken;
    ++next_image;
    position = match + kImageToken.size();
  }
  expanded.append(prompt, position, std::string::npos);
  return expanded;
}

std::vector<float> ResizeNemotronOmniImage(const uint8_t* rgb, int64_t source_height, int64_t source_width,
                                           int64_t target_height, int64_t target_width) {
  constexpr int64_t kChannels = 3;
  const AxisWeights columns = ComputeAxisWeights(source_width, target_width);
  const AxisWeights rows = ComputeAxisWeights(source_height, target_height);

  // Width first, then height, the order torch applies the two one-dimensional passes in.
  std::vector<float> narrowed(static_cast<size_t>(kChannels * source_height * target_width));
  for (int64_t c = 0; c < kChannels; ++c) {
    for (int64_t y = 0; y < source_height; ++y) {
      const uint8_t* source_row = rgb + y * source_width * kChannels + c;
      float* narrowed_row = narrowed.data() + (c * source_height + y) * target_width;
      for (int64_t x = 0; x < target_width; ++x) {
        const AxisTaps& taps = columns.taps[static_cast<size_t>(x)];
        const float* weights = columns.weights.data() + taps.offset;
        float sum = 0.0f;
        for (int64_t j = 0; j < taps.count; ++j) {
          sum += static_cast<float>(source_row[(taps.first + j) * kChannels]) * weights[j];
        }
        narrowed_row[x] = sum;
      }
    }
  }

  std::vector<float> resized(static_cast<size_t>(kChannels * target_height * target_width));
  for (int64_t c = 0; c < kChannels; ++c) {
    const float* narrowed_plane = narrowed.data() + c * source_height * target_width;
    for (int64_t y = 0; y < target_height; ++y) {
      const AxisTaps& taps = rows.taps[static_cast<size_t>(y)];
      const float* weights = rows.weights.data() + taps.offset;
      float* resized_row = resized.data() + (c * target_height + y) * target_width;
      for (int64_t x = 0; x < target_width; ++x) {
        float sum = 0.0f;
        for (int64_t j = 0; j < taps.count; ++j) {
          sum += narrowed_plane[(taps.first + j) * target_width + x] * weights[j];
        }
        resized_row[x] = sum;
      }
    }
  }
  return resized;
}

NemotronOmniProcessor::NemotronOmniProcessor(Config& config, const SessionInfo& session_info)
    : has_vision_{session_info.HasInput(config.model.vision.inputs.pixel_values)} {
  if (has_vision_) {
    pixel_values_type_ = session_info.GetInputDataType(config.model.vision.inputs.pixel_values);
    if (pixel_values_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        pixel_values_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
        pixel_values_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
      throw std::runtime_error("NemotronOmniProcessor: pixel_values must be float, float16 or bfloat16.");
    }
    pixel_values_shape_ = session_info.GetInputShape(config.model.vision.inputs.pixel_values);
    takes_video_frames_ = config.model.vision.inputs.pixel_values == kVideoFramesName;
    CheckResult(OrtxCreateProcessor(image_decoder_.ToBeAssigned(), kImageDecoderDefinition));
    config.AddMapping(std::string(Config::Defaults::PixelValuesName), config.model.vision.inputs.pixel_values);
  }
  config.AddMapping(std::string(Config::Defaults::InputIdsName), config.model.embedding.inputs.input_ids);
}

std::unique_ptr<NamedTensors> NemotronOmniProcessor::Process(const Tokenizer& tokenizer, const Payload& payload) const {
  if (payload.audios && payload.audios->num_audios_ != 0) {
    throw std::runtime_error(
        "NemotronOmniProcessor: audio is not handled by the native processor. Pass audio_embeds, "
        "audio_attention_mask and audio_sizes as named tensors instead.");
  }
  const std::string prompt = ResolvePrompt(payload);
  const Images* images = payload.images;
  Ort::Allocator& allocator{Ort::Allocator::GetWithDefaultOptions()};
  auto named_tensors = std::make_unique<NamedTensors>();

  if (!images || images->num_images_ == 0) {
    // With no image the prompt must not ask for one; the expansion with zero images enforces that.
    const std::string text = ExpandNemotronOmniImageTokens(prompt, {});
    named_tensors->emplace(std::string(Config::Defaults::InputIdsName),
                           MakeInputIds(tokenizer.Encode(text.c_str()), allocator));
    return named_tensors;
  }
  if (!has_vision_) {
    throw std::runtime_error("NemotronOmniProcessor: the model has no vision encoder, so it takes no image.");
  }
  // The video encoder pairs consecutive frames, so the one image made here is not an input it
  // takes, and the request would fail inside the graph.
  if (takes_video_frames_) {
    const std::string frames{kVideoFramesName};
    throw std::runtime_error("NemotronOmniProcessor: model.vision.inputs.pixel_values is \"" + frames +
                             "\": this model was created with a config overlay that puts its video encoder in the "
                             "place of model.vision, so it takes the frames of a video and no image. The native "
                             "processor does not prepare video: pass the frames as " +
                             frames +
                             " together with num_image_tokens as named tensors, or create the model without the "
                             "overlay for images.");
  }
  // The encoder runs on one patch grid per request, and images of different sizes resize to
  // different grids.
  if (images->num_images_ != 1) {
    throw std::runtime_error("NemotronOmniProcessor: one image per request is supported, got " +
                             std::to_string(images->num_images_) + ".");
  }

  ort_extensions::OrtxObjectPtr<OrtxTensorResult> result;
  CheckResult(OrtxImagePreProcess(image_decoder_.get(), images->images_.get(), result.ToBeAssigned()));
  ort_extensions::OrtxObjectPtr<OrtxTensor> decoded_owner;
  CheckResult(OrtxTensorResultGetAt(result.get(), 0, decoded_owner.ToBeAssigned()));
  const DecodedImage image = GetDecodedImage(decoded_owner.get());

  const auto [width_patches, height_patches] = NemotronOmniImagePatchGrid(image.width, image.height);
  const int64_t target_height = height_patches * kPatchSize;
  const int64_t target_width = width_patches * kPatchSize;
  const int64_t plane_size = target_height * target_width;
  CheckNemotronOmniPixelShape(pixel_values_shape_, target_height, target_width);

  std::vector<float> planar;
  if (image.height == target_height && image.width == target_width) {
    // An image already on the grid skips the resize, whose filter is not an identity at scale 1.
    planar.resize(static_cast<size_t>(3 * plane_size));
    for (int64_t c = 0; c < 3; ++c) {
      for (int64_t i = 0; i < plane_size; ++i) {
        planar[static_cast<size_t>(c * plane_size + i)] = static_cast<float>(image.data[i * 3 + c]);
      }
    }
  } else {
    planar = ResizeNemotronOmniImage(image.data, image.height, image.width, target_height, target_width);
  }

  auto pixels = OrtValue::CreateTensor<float>(allocator, std::vector<int64_t>{1, 3, target_height, target_width});
  float* output = pixels->GetTensorMutableData<float>();
  for (int64_t c = 0; c < 3; ++c) {
    for (int64_t i = 0; i < plane_size; ++i) {
      const int64_t index = c * plane_size + i;
      output[index] = (planar[static_cast<size_t>(index)] / 255.0f - kImageMean[c]) / kImageStd[c];
    }
  }

  const int64_t num_image_tokens = width_patches * height_patches / (kDownsampleFactor * kDownsampleFactor);
  const std::string text = ExpandNemotronOmniImageTokens(prompt, {num_image_tokens});
  named_tensors->emplace(std::string(Config::Defaults::InputIdsName),
                         MakeInputIds(tokenizer.Encode(text.c_str()), allocator));

  std::unique_ptr<OrtValue> pixel_values = std::move(pixels);
  if (pixel_values_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    std::unique_ptr<OrtValue> converted;
    Cast(*pixel_values, converted, *GetDeviceInterface(DeviceType::CPU), pixel_values_type_);
    pixel_values = std::move(converted);
  }
  named_tensors->emplace(std::string(Config::Defaults::PixelValuesName),
                         std::make_shared<Tensor>(std::move(pixel_values)));

  auto token_count = OrtValue::CreateTensor<int64_t>(allocator, std::vector<int64_t>{1});
  token_count->GetTensorMutableData<int64_t>()[0] = num_image_tokens;
  named_tensors->emplace(std::string(Config::Defaults::NumImageTokens),
                         std::make_shared<Tensor>(std::move(token_count)));

  return named_tensors;
}

}  // namespace Generators
