// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "image_safety_checker.h"
#include "generator/generators.h"
#include "image_resample.h"

namespace Generators::Diffusion {
namespace {

constexpr int kClipSize = 224;

std::unique_ptr<OrtValue> MakeSafetyInput(const ImageResult& image) {
  const int width = image.width;
  const int height = image.height;
  if (width <= 0 || height <= 0 || width > 1024 || height > 1024 ||
      image.rgb.size() != static_cast<size_t>(width) * height * 3)
    throw std::invalid_argument("Safety checking requires a valid RGB8 image.");

  using ort_extensions::UniqueImaging;
  UniqueImaging rgb{ImagingNew("RGB", width, height)};
  if (!rgb)
    throw std::bad_alloc{};
  for (int y = 0; y < height; ++y) {
    auto* row = rgb->image[y];
    for (int x = 0; x < width; ++x) {
      const auto offset = (static_cast<size_t>(y) * width + x) * 3;
      std::memcpy(row + x * 4, image.rgb.data() + offset, 3);
      row[x * 4 + 3] = 0;
    }
  }
  const auto shortest = std::min(width, height);
  const int resized_width = width * kClipSize / shortest;
  const int resized_height = height * kClipSize / shortest;
  float box[]{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)};
  UniqueImaging resized{ImagingResample(rgb.get(), resized_width, resized_height, IMAGING_TRANSFORM_BICUBIC, box)};
  if (!resized)
    throw std::runtime_error("Could not resize the image for safety checking.");

  constexpr std::array<int64_t, 4> shape{1, 3, kClipSize, kClipSize};
  constexpr std::array mean{0.48145466f, 0.4578275f, 0.40821073f};
  constexpr std::array deviation{0.26862954f, 0.26130258f, 0.27577711f};
  auto tensor = OrtValue::CreateTensor<float>(Ort::Allocator::GetWithDefaultOptions(), shape);
  auto* pixels = tensor->GetTensorMutableData<float>();
  const int top = (resized_height - kClipSize) / 2;
  const int left = (resized_width - kClipSize) / 2;
  for (int y = 0; y < kClipSize; ++y) {
    const auto* row = reinterpret_cast<const uint8_t*>(resized->image[top + y]) + left * 4;
    for (int x = 0; x < kClipSize; ++x) {
      for (int c = 0; c < 3; ++c) {
        float unit = static_cast<float>(row[x * 4 + c] / 255.0);
        pixels[(c * kClipSize + y) * kClipSize + x] = (unit - mean[c]) / deviation[c];
      }
    }
  }
  return tensor;
}

}  // namespace

ImageSafetyChecker::ImageSafetyChecker(std::unique_ptr<OrtSession> session) : session_(std::move(session)) {}
ImageSafetyChecker::~ImageSafetyChecker() = default;

std::unique_ptr<ImageSafetyChecker> ImageSafetyChecker::Create(std::unique_ptr<OrtSession> session) {
  if (session->GetInputNames() != std::vector<std::string>{"pixel_values"} ||
      session->GetOutputNames() != std::vector<std::string>{"has_nsfw_concepts"})
    throw std::invalid_argument("The image package has an incompatible safety checker.");
  const auto input_type = session->GetInputTypeInfo(0);
  const auto output_type = session->GetOutputTypeInfo(0);
  if (input_type->GetONNXType() != ONNX_TYPE_TENSOR || output_type->GetONNXType() != ONNX_TYPE_TENSOR)
    throw std::invalid_argument("The image safety checker requires tensor inputs and outputs.");
  const auto& input = input_type->GetTensorTypeAndShapeInfo();
  const auto& output = output_type->GetTensorTypeAndShapeInfo();
  if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      input.GetShape() != std::vector<int64_t>{1, 3, kClipSize, kClipSize} ||
      output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL || output.GetShape() != std::vector<int64_t>{1})
    throw std::invalid_argument("The image package has incompatible safety checker tensor types or shapes.");
  return std::unique_ptr<ImageSafetyChecker>(new ImageSafetyChecker(std::move(session)));
}

bool ImageSafetyChecker::IsFlagged(const ImageResult& image) const {
  auto input = MakeSafetyInput(image);
  const OrtValue* inputs[]{input.get()};
  const char* input_names[]{"pixel_values"};
  const char* output_names[]{"has_nsfw_concepts"};
  const auto outputs = session_->Run(nullptr, input_names, inputs, 1, output_names, 1);
  const auto info = outputs.front()->GetTensorTypeAndShapeInfo();
  if (info->GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL || info->GetShape() != std::vector<int64_t>{1})
    throw std::runtime_error("The image safety checker returned an invalid flag.");
  return *outputs.front()->GetTensorData<bool>();
}

}  // namespace Generators::Diffusion
