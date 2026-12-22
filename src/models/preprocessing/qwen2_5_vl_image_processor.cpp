// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/model.h"
#include "models/parallel_utils.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/qwen2_5_vl_image_processor.h"
#include "models/qwen_vl_state.h"
#include "models/threadpool.h"
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <regex>

namespace Generators {

ImagePositionLayout QwenImageProcessor::GetImagePositionLayout(const std::array<int64_t, 3>& grid) const {
  const int64_t merge = spatial_merge_size_;
  if (merge <= 0 || grid[0] != 1 || grid[1] <= 0 || grid[2] <= 0 ||
      grid[1] % merge != 0 || grid[2] % merge != 0)
    throw std::invalid_argument("Image positions require a complete spatially merged image grid.");
  const int64_t height = grid[1] / merge, width = grid[2] / merge;
  return {{0, 0, 0}, width, std::max(height, width)};
}

ImagePositionLayout LingImageProcessor::GetImagePositionLayout(const std::array<int64_t, 3>& grid) const {
  auto layout = QwenImageProcessor::GetImagePositionLayout(grid);
  layout.origin = {0, -((grid[1] / spatial_merge_size_ - 1) / 2), -((layout.width - 1) / 2)};
  layout.extent = 1;
  return layout;
}

std::vector<int32_t> LingImageProcessor::ExpandImagePrompt(const Tokenizer& tokenizer, const std::string& prompt,
                                                           std::span<const int64_t> grids) const {
  const int64_t spatial_merge_size = spatial_merge_size_;
  constexpr std::string_view start = "<|vision_start|>", end = "<|vision_end|>", pad = "<|image_pad|>";
  constexpr std::string_view marker = "<|vision_start|><|image_pad|><|vision_end|>";
  if (spatial_merge_size <= 0 || grids.size() % 3 != 0)
    throw std::invalid_argument("Ling image grids require complete T/H/W entries and a positive merge size.");
  std::string expanded;
  size_t cursor = 0;
  for (size_t image = 0; image < grids.size(); image += 3) {
    const auto height = grids[image + 1], width = grids[image + 2];
    if (grids[image] != 1 || height <= 0 || width <= 0 ||
        height % spatial_merge_size != 0 || width % spatial_merge_size != 0)
      throw std::invalid_argument("Ling supports complete spatially merged image grids, not video.");
    const size_t rows = static_cast<size_t>(height / spatial_merge_size);
    const size_t columns = static_cast<size_t>(width / spatial_merge_size);
    if (columns > std::numeric_limits<size_t>::max() / rows)
      throw std::overflow_error("Ling image row count overflows size_t.");
    const auto position = prompt.find(marker, cursor);
    if (position == std::string::npos)
      throw std::invalid_argument("Ling requires one complete ordered image marker per image.");
    expanded.append(prompt, cursor, position - cursor);
    expanded.append(start);
    const size_t tokens = rows * columns;
    if (tokens > (expanded.max_size() - expanded.size()) / pad.size())
      throw std::overflow_error("Ling image prompt expansion exceeds string capacity.");
    for (size_t row = 0; row < tokens; ++row) expanded.append(pad);
    expanded.append(end);
    expanded.push_back('\n');
    cursor = position + marker.size();
  }
  if (prompt.find(marker, cursor) != std::string::npos)
    throw std::invalid_argument("Ling image marker count exceeds the ordered image inputs.");
  expanded.append(prompt, cursor, std::string::npos);
  return tokenizer.Encode(expanded.c_str());
}

void ExtractQwenImagePatches(ThreadPool* thread_pool, const float* source, float* destination,
                             int64_t height, int64_t width, int64_t channels,
                             int64_t patch_size, int64_t temporal_patch_size) {
  const int64_t height_patches = height / patch_size;
  const int64_t width_patches = width / patch_size;
  const int64_t total_patches = height_patches * width_patches;
  const int64_t spatial_patch_dim = channels * patch_size * patch_size;
  const int64_t patch_dim = temporal_patch_size * spatial_patch_dim;
  if (spatial_patch_dim > 0 &&
      total_patches > std::numeric_limits<std::ptrdiff_t>::max() / spatial_patch_dim) {
    throw std::overflow_error("Image patch element count exceeds ptrdiff_t range");
  }
  ThreadPool::TryParallelFor(
      thread_pool, static_cast<std::ptrdiff_t>(total_patches), static_cast<double>(patch_dim),
      [=](std::ptrdiff_t first, std::ptrdiff_t last) {
        for (auto patch_idx = first; patch_idx < last; ++patch_idx) {
          const int64_t patch_row = static_cast<int64_t>(patch_idx) / width_patches;
          const int64_t patch_col = static_cast<int64_t>(patch_idx) % width_patches;
          const int64_t h_start = patch_row * patch_size;
          const int64_t w_start = patch_col * patch_size;
          float* patch_output = destination + patch_idx * patch_dim;
          int64_t write_idx = 0;
          for (int64_t c = 0; c < channels; ++c) {
            for (int64_t h = 0; h < patch_size; ++h) {
              const float* source_row = source + (h_start + h) * width * channels + w_start * channels + c;
              for (int64_t w = 0; w < patch_size; ++w) {
                patch_output[write_idx++] = source_row[w * channels];
              }
            }
          }
          for (int64_t t = 1; t < temporal_patch_size; ++t) {
            std::memcpy(patch_output + t * spatial_patch_dim, patch_output,
                        static_cast<size_t>(spatial_patch_dim) * sizeof(float));
          }
        }
      });
}

namespace {

// Helper to convert float32 tensor to target type (float16 or bfloat16)
std::unique_ptr<OrtValue> ConvertPixelValues(ThreadPool* thread_pool,
                                             const OrtValue& float_tensor,
                                             ONNXTensorElementDataType target_type,
                                             Ort::Allocator& allocator) {
  if (target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    // No conversion needed, return a copy
    auto shape = float_tensor.GetTensorTypeAndShapeInfo()->GetShape();
    auto result = OrtValue::CreateTensor<float>(allocator, shape);
    const float* src = float_tensor.GetTensorData<float>();
    float* dst = result->GetTensorMutableData<float>();
    size_t count = float_tensor.GetTensorTypeAndShapeInfo()->GetElementCount();
    ParallelCopy(thread_pool, src, dst, count);
    return result;
  }

  auto shape = float_tensor.GetTensorTypeAndShapeInfo()->GetShape();
  size_t count = float_tensor.GetTensorTypeAndShapeInfo()->GetElementCount();

  std::unique_ptr<OrtValue> result;
  if (target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
    result = OrtValue::CreateTensor<Ort::BFloat16_t>(allocator, shape);
    // Source tensor casts round to nearest-even; the general CPU Cast truncates BF16.
    ParallelTransform(thread_pool, float_tensor.GetTensorData<float>(),
                      result->GetTensorMutableData<Ort::BFloat16_t>(), count, 2.0,
                      [](float value) {
                        return Ort::BFloat16_t{Float32ToBFloat16RoundNearestEven(value)};
                      });
    return result;
  } else if (target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    result = OrtValue::CreateTensor<Ort::Float16_t>(allocator, shape);
  } else {
    throw std::runtime_error("Unsupported target type for pixel values conversion");
  }

  // Use CPU device Cast method for optimized conversion
  auto* cpu_device = GetDeviceInterface(DeviceType::CPU);
  void* input_data = const_cast<void*>(static_cast<const void*>(float_tensor.GetTensorData<float>()));
  void* output_data = result->GetTensorMutableRawData();
  cpu_device->Cast(input_data, output_data, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, target_type, count);

  return result;
}

std::tuple<std::unique_ptr<OrtValue>, std::unique_ptr<OrtValue>>
ProcessImagePrompt(const Processor& processor, const Generators::Tokenizer& tokenizer, const std::string& prompt,
                   OrtxTensor* pixel_values, OrtxTensor* image_grid_thw,
                   const int64_t* computed_grid_data, int64_t computed_grid_num_images,
                   Ort::Allocator& allocator, int64_t spatial_merge_size) {
  int64_t num_images = 0;
  int64_t total_image_tokens = 0;
  const int64_t* image_grid_thw_data = nullptr;

  if (pixel_values) {
    // Get image_grid_thw data from either processor output or computed value
    if (image_grid_thw) {
      const int64_t* image_grid_thw_shape{};
      size_t image_grid_thw_num_dims;
      CheckResult(OrtxGetTensorData(image_grid_thw, reinterpret_cast<const void**>(&image_grid_thw_data),
                                    &image_grid_thw_shape, &image_grid_thw_num_dims));
      size_t grid_elements = 1;
      for (size_t dim = 0; dim < image_grid_thw_num_dims; ++dim) {
        if (image_grid_thw_shape[dim] <= 0 ||
            static_cast<size_t>(image_grid_thw_shape[dim]) > std::numeric_limits<size_t>::max() / grid_elements)
          throw std::runtime_error("Invalid image grid shape.");
        grid_elements *= static_cast<size_t>(image_grid_thw_shape[dim]);
      }
      if (grid_elements % 3 != 0 || grid_elements / 3 > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("Image grid must contain complete T/H/W entries.");
      num_images = static_cast<int64_t>(grid_elements / 3);
    } else if (computed_grid_data) {
      image_grid_thw_data = computed_grid_data;
      num_images = computed_grid_num_images;
    }

    // Calculate total image tokens based on grid dimensions
    // For each image: (temporal * height * width) / (merge_size^2)
    for (int64_t i = 0; i < num_images; ++i) {
      int64_t t = image_grid_thw_data[i * 3 + 0];
      int64_t h = image_grid_thw_data[i * 3 + 1];
      int64_t w = image_grid_thw_data[i * 3 + 2];
      int64_t tokens = GetQwenGridTokenCount(t, h, w, spatial_merge_size);
      total_image_tokens = CheckedQwenVisionSum(total_image_tokens, tokens);
    }
  }

  const auto input_ids = processor.ExpandImagePrompt(
      tokenizer, prompt, {image_grid_thw_data, static_cast<size_t>(num_images) * 3});
  auto input_ids_value = OrtValue::CreateTensor<int32_t>(
      allocator, std::vector<int64_t>{1, static_cast<int64_t>(input_ids.size())});
  std::copy(input_ids.begin(), input_ids.end(), input_ids_value->GetTensorMutableData<int32_t>());
  auto num_img_tokens = OrtValue::CreateTensor<int64_t>(allocator, std::vector<int64_t>{1});
  num_img_tokens->GetTensorMutableData<int64_t>()[0] = total_image_tokens;
  return {std::move(input_ids_value), std::move(num_img_tokens)};
}

}  // namespace

std::vector<int32_t> QwenImageProcessor::ExpandImagePrompt(const Tokenizer& tokenizer, const std::string& prompt,
                                                           std::span<const int64_t> grids) const {
  constexpr char vision_start_token[] = "<|vision_start|>";
  constexpr char vision_end_token[] = "<|vision_end|>";
  constexpr char image_pad_token[] = "<|image_pad|>";
  const size_t num_images = grids.size() / 3;
  const int64_t* image_grid_thw_data = grids.data();
  const auto spatial_merge_size = spatial_merge_size_;
  std::string text = prompt;

  if (expand_image_patch_placeholders_) {
    constexpr char patch_token[] = "<|patch|>";
    constexpr char image_start_token[] = "<|image_start|>";
    constexpr char image_end_token[] = "<|image_end|>";
    const std::regex patch_regex{R"(<\|patch\|>)"};
    if (text.empty()) {
      for (size_t i = 0; i < num_images; ++i) {
        text += patch_token;
      }
    }
    const auto patch_tokens = static_cast<size_t>(std::distance(
        std::sregex_iterator(text.begin(), text.end(), patch_regex), std::sregex_iterator()));
    if (num_images != patch_tokens) {
      throw std::runtime_error("Prompt contained " + std::to_string(patch_tokens) +
                               " patch tokens but received " + std::to_string(num_images) + " images.");
    }

    if (num_images > 0 && image_grid_thw_data) {
      std::string modified_text;
      size_t last_pos = 0;
      size_t image_idx = 0;
      for (auto match = std::sregex_iterator(text.begin(), text.end(), patch_regex);
           match != std::sregex_iterator(); ++match, ++image_idx) {
        const auto match_pos = static_cast<size_t>(match->position());
        modified_text += text.substr(last_pos, match_pos - last_pos);
        const int64_t num_patches = GetQwenGridTokenCount(image_grid_thw_data[image_idx * 3 + 0],
                                                          image_grid_thw_data[image_idx * 3 + 1],
                                                          image_grid_thw_data[image_idx * 3 + 2],
                                                          spatial_merge_size);
        modified_text += image_start_token;
        for (int64_t i = 0; i < num_patches; ++i) {
          modified_text += patch_token;
        }
        modified_text += image_end_token;
        last_pos = match_pos + static_cast<size_t>(match->length());
      }
      modified_text += text.substr(last_pos);
      text = std::move(modified_text);
    }
    return tokenizer.Encode(text.c_str());
  }

  // If prompt is empty, add vision markers for each image
  if (text.empty()) {
    for (size_t i = 0; i < num_images; ++i) {
      text += std::string(vision_start_token) + " " + std::string(vision_end_token);
      if (i < num_images - 1) {
        text += " ";
      }
    }
  }

  // Count the number of vision_start tokens and make sure it matches the number of images
  // Need to escape special regex characters in the token
  const std::regex vision_start_regex{R"(<\|vision_start\|>)"};
  const auto vision_start_begin = std::sregex_iterator(text.begin(), text.end(), vision_start_regex);
  const auto vision_start_end = std::sregex_iterator();
  const auto vision_start_tokens = static_cast<size_t>(std::distance(vision_start_begin, vision_start_end));

  if (num_images != vision_start_tokens) {
    throw std::runtime_error("Prompt contained " + std::to_string(vision_start_tokens) +
                             " vision_start tokens but received " + std::to_string(num_images) + " images.");
  }

  // For Qwen2-VL, we need to replace vision markers with image_pad tokens
  // The number of image_pad tokens for each image depends on the image dimensions
  if (num_images > 0 && image_grid_thw_data) {
    std::string modified_text;
    size_t last_pos = 0;
    size_t image_idx = 0;

    std::smatch match;
    std::string temp_text = text;
    while (std::regex_search(temp_text, match, vision_start_regex)) {
      // Add text before the vision_start token
      modified_text += text.substr(last_pos, match.position() - (last_pos - (text.size() - temp_text.size())));

      // Calculate number of image_pad tokens for this image
      int64_t t = image_grid_thw_data[image_idx * 3 + 0];
      int64_t h = image_grid_thw_data[image_idx * 3 + 1];
      int64_t w = image_grid_thw_data[image_idx * 3 + 2];
      int64_t num_pads = GetQwenGridTokenCount(t, h, w, spatial_merge_size);

      // Add vision_start, image_pad tokens, and vision_end
      modified_text += vision_start_token;
      for (int64_t i = 0; i < num_pads; ++i) {
        modified_text += image_pad_token;
      }
      modified_text += vision_end_token;

      last_pos = match.position() + match.length() + (text.size() - temp_text.size());

      // Find and skip vision_end token
      size_t vision_end_pos = text.find(vision_end_token, last_pos);
      if (vision_end_pos != std::string::npos) {
        last_pos = vision_end_pos + strlen(vision_end_token);
      }

      temp_text = match.suffix();
      image_idx++;
    }
    modified_text += text.substr(last_pos);
    text = modified_text;
  }
  return tokenizer.Encode(text.c_str());
}

QwenImageProcessor::QwenImageProcessor(Config& config, const SessionInfo& session_info)
    : spatial_merge_size_{config.model.vision.spatial_merge_size},
      pixel_values_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT},  // Default to float, will be determined at runtime if vision session exists
      patch_size_{config.model.vision.patch_size},
      expand_image_patch_placeholders_{config.model.type == "muse_glimmer"} {
  const auto processor_config = (config.config_path / fs::path(config.model.vision.config_filename)).string();
  CheckResult(OrtxCreateProcessor(processor_.ToBeAssigned(), processor_config.c_str()));

  // Try to get pixel values type from session info if vision session exists (for MultiModalLanguageModel)
  // For pipeline models like Qwen2_5_VL_PipelineModel, vision session won't be in session_info
  try {
    pixel_values_type_ = session_info.GetInputDataType(config.model.vision.inputs.pixel_values);
  } catch (...) {
    // Vision session not in session_info (e.g., for pipeline models), keep default float type
  }

  config.AddMapping(std::string(Config::Defaults::InputIdsName), config.model.embedding.inputs.input_ids);
  config.AddMapping(std::string(Config::Defaults::PixelValuesName), config.model.vision.inputs.pixel_values);
}

std::unique_ptr<NamedTensors> QwenImageProcessor::Process(const Tokenizer& tokenizer, const Payload& payload) const {
  std::string prompt = std::string(payload.prompt);
  const Images* images = payload.images;
  Ort::Allocator& allocator{Ort::Allocator::GetWithDefaultOptions()};
  auto named_tensors = std::make_unique<NamedTensors>();

  if (!images || images->num_images_ == 0) {
    auto [input_ids, num_img_tokens] = ProcessImagePrompt(*this, tokenizer, prompt, nullptr, nullptr, nullptr, 0, allocator, spatial_merge_size_);
    named_tensors->emplace(std::string(Config::Defaults::InputIdsName), std::make_shared<Tensor>(std::move(input_ids)));
    named_tensors->emplace(std::string(Config::Defaults::NumImageTokens), std::make_shared<Tensor>(std::move(num_img_tokens)));
    return named_tensors;
  }

  ort_extensions::OrtxObjectPtr<OrtxTensorResult> result;
  CheckResult(OrtxImagePreProcess(processor_.get(), images->images_.get(), result.ToBeAssigned()));

  // OrtxTensorResultGetAt allocates a new TensorObject that the caller owns.
  // Wrap in OrtxObjectPtr so it's disposed on scope exit (avoids TensorObject leak).
  ort_extensions::OrtxObjectPtr<OrtxTensor> pixel_values_owner;
  CheckResult(OrtxTensorResultGetAt(result.get(), 0, pixel_values_owner.ToBeAssigned()));
  OrtxTensor* pixel_values = pixel_values_owner.get();

  ort_extensions::OrtxObjectPtr<OrtxTensor> image_grid_thw_owner;
  // Try to get image_grid_thw from processor (second output)
  auto status = OrtxTensorResultGetAt(result.get(), 1, image_grid_thw_owner.ToBeAssigned());
  OrtxTensor* image_grid_thw = image_grid_thw_owner.get();

  // Get pixel_values data and shape
  const float* pixel_values_data{};
  const int64_t* pixel_values_shape{};
  size_t pixel_values_num_dims;
  CheckResult(OrtxGetTensorData(pixel_values, reinterpret_cast<const void**>(&pixel_values_data),
                                &pixel_values_shape, &pixel_values_num_dims));

  // If processor doesn't provide image_grid_thw or patched pixel_values, compute them
  std::unique_ptr<OrtValue> computed_image_grid_thw;
  std::unique_ptr<OrtValue> patched_pixel_values;
  const int64_t* computed_grid_data = nullptr;
  int64_t computed_grid_num_images = 0;

  // Check if pixel_values needs patching (shape should be [1, height, width, channels] in HWC format)
  if (pixel_values_num_dims == 4 && pixel_values_shape[0] == 1) {
    const int64_t kPatchSize = patch_size_;  // Qwen2.5-VL uses 14, Qwen3-VL uses 16
    constexpr int64_t kTemporalPatchSize = 2;

    int64_t height = pixel_values_shape[1];  // HWC: [batch, height, width, channels]
    int64_t width = pixel_values_shape[2];
    int64_t channels = pixel_values_shape[3];

    int64_t height_patches = height / kPatchSize;
    int64_t width_patches = width / kPatchSize;

    if (channels <= 0) {
      throw std::runtime_error("Invalid channel count for image patching: channels=" +
                               std::to_string(channels));
    }

    // Image too small to form any patches — skip patching entirely.
    // patched_pixel_values remains null, so the non-patched pixel_values path handles it.
    if (height_patches > 0 && width_patches > 0) {
      // Check overflow for total_patches = height_patches * width_patches
      if (height_patches > std::numeric_limits<int64_t>::max() / width_patches) {
        throw std::runtime_error("Integer overflow computing total_patches: height_patches=" +
                                 std::to_string(height_patches) + " * width_patches=" +
                                 std::to_string(width_patches));
      }
      int64_t total_patches = height_patches * width_patches;

      // Check overflow for patch_dim = channels * kTemporalPatchSize * kPatchSize * kPatchSize
      int64_t patch_dim = channels;
      if (patch_dim > std::numeric_limits<int64_t>::max() / kTemporalPatchSize) {
        throw std::runtime_error("Integer overflow computing patch_dim: channels=" +
                                 std::to_string(channels) + " * kTemporalPatchSize=" +
                                 std::to_string(kTemporalPatchSize));
      }
      patch_dim *= kTemporalPatchSize;
      if (patch_dim > std::numeric_limits<int64_t>::max() / kPatchSize) {
        throw std::runtime_error("Integer overflow computing patch_dim: " +
                                 std::to_string(patch_dim) + " * kPatchSize=" +
                                 std::to_string(kPatchSize) + " (first kPatchSize multiply)");
      }
      patch_dim *= kPatchSize;
      if (patch_dim > std::numeric_limits<int64_t>::max() / kPatchSize) {
        throw std::runtime_error("Integer overflow computing patch_dim: " +
                                 std::to_string(patch_dim) + " * kPatchSize=" +
                                 std::to_string(kPatchSize) + " (second kPatchSize multiply)");
      }
      patch_dim *= kPatchSize;

      // Check overflow for total buffer size = total_patches * patch_dim
      if (total_patches > std::numeric_limits<int64_t>::max() / patch_dim) {
        throw std::runtime_error("Integer overflow computing patched buffer size: total_patches=" +
                                 std::to_string(total_patches) + " * patch_dim=" +
                                 std::to_string(patch_dim));
      }

      // Create patched pixel_values: [1, total_patches, patch_dim] for NPU pipeline compatibility
      // NPU pipeline expects rank 3, CUDA/CPU models will squeeze if needed.
      // Models that expand image patch placeholders run a vision encoder exported with rank-2
      // [total_patches, patch_dim] input (the same layout as the non-patched path below).
      patched_pixel_values = OrtValue::CreateTensor<float>(
          allocator, expand_image_patch_placeholders_
                         ? std::vector<int64_t>{total_patches, patch_dim}
                         : std::vector<int64_t>{1, total_patches, patch_dim});
      auto* patched_data = patched_pixel_values->GetTensorMutableData<float>();

      ExtractQwenImagePatches(thread_pool_, pixel_values_data, patched_data, height, width,
                              channels, kPatchSize, kTemporalPatchSize);

      // Create image_grid_thw: [1, 3] for single image
      if (status != kOrtxOK || !image_grid_thw) {
        computed_image_grid_thw = OrtValue::CreateTensor<int64_t>(
            allocator, std::vector<int64_t>{1, 3});
        auto* grid_data = computed_image_grid_thw->GetTensorMutableData<int64_t>();

        // For a single image: T=1 (one frame), H=height_patches, W=width_patches
        // The kTemporalPatchSize is embedded in the patch dimension
        grid_data[0] = 1;  // Single temporal frame for images
        grid_data[1] = height_patches;
        grid_data[2] = width_patches;

        computed_grid_data = grid_data;
        computed_grid_num_images = 1;
      }
    }
  }

  auto [input_ids, num_img_tokens] = ProcessImagePrompt(*this, tokenizer, prompt, pixel_values,
                                                        image_grid_thw, computed_grid_data, computed_grid_num_images, allocator, spatial_merge_size_);
  named_tensors->emplace(std::string(Config::Defaults::InputIdsName), std::make_shared<Tensor>(std::move(input_ids)));

  // Use patched pixel_values if we computed it, otherwise use processor output
  if (patched_pixel_values) {
    auto converted_tensor =
        ConvertPixelValues(thread_pool_, *patched_pixel_values, pixel_values_type_, allocator);
    named_tensors->emplace(std::string(Config::Defaults::PixelValuesName),
                           std::make_shared<Tensor>(std::move(converted_tensor)));
  } else {
    // For non-patched pixel_values, PatchImage may return various layouts depending on
    // the number of images and the extension version:
    //   [num_patches, patch_dim]        – already 2D (single image, some versions)
    //   [1, num_patches, patch_dim]     – single batch wrapper
    //   [N, patches_per_image, patch_dim] – N images stacked along dim 0
    //
    // vision.onnx is exported for exactly ONE image (with a symbolic 'num_patches'
    // dim) and is called repeatedly by VisionState::Run via a C++ per-image loop.
    // It therefore always expects a 2D input [patches, patch_dim].  Flatten
    // unconditionally so the processor output is layout-agnostic.
    const void* pixel_data{};
    const int64_t* pixel_shape{};
    size_t pixel_num_dims;
    CheckResult(OrtxGetTensorData(pixel_values, &pixel_data, &pixel_shape, &pixel_num_dims));

    int64_t pixel_patch_dim = pixel_shape[pixel_num_dims - 1];  // last dim is always patch_dim (e.g. 1536)
    int64_t total_pixel_elements = 1;
    for (size_t i = 0; i < pixel_num_dims; ++i) total_pixel_elements *= pixel_shape[i];
    if (pixel_patch_dim <= 0 || total_pixel_elements % pixel_patch_dim != 0)
      throw std::runtime_error("pixel_values total elements (" + std::to_string(total_pixel_elements) +
                               ") is not divisible by patch_dim (" + std::to_string(pixel_patch_dim) +
                               "). Unexpected layout from ort-extensions.");
    int64_t total_pixel_patches = total_pixel_elements / pixel_patch_dim;
    std::vector<int64_t> pixel_target_shape = {total_pixel_patches, pixel_patch_dim};

    int64_t num_pixel_elements = total_pixel_elements;

    // Create temporary float tensor from processor output
    auto float_tensor = OrtValue::CreateTensor<float>(allocator, pixel_target_shape);
    ParallelCopy(thread_pool_, static_cast<const float*>(pixel_data),
                 float_tensor->GetTensorMutableData<float>(),
                 static_cast<size_t>(num_pixel_elements));

    // Convert to target type
    auto converted_tensor =
        ConvertPixelValues(thread_pool_, *float_tensor, pixel_values_type_, allocator);
    named_tensors->emplace(std::string(Config::Defaults::PixelValuesName),
                           std::make_shared<Tensor>(std::move(converted_tensor)));
  }

  // Add image_grid_thw tensor (either from processor or computed)
  if (image_grid_thw) {
    // Get the tensor data and shape from OrtxTensor
    const int64_t* grid_data{};
    const int64_t* grid_shape{};
    size_t grid_num_dims;
    CheckResult(OrtxGetTensorData(image_grid_thw, reinterpret_cast<const void**>(&grid_data),
                                  &grid_shape, &grid_num_dims));

    // PatchImage may return image_grid_thw in several layouts depending on the
    // number of images and the extension version:
    //   [3]        – single image, flat (rank 1)
    //   [1, 3]     – single image, already [num_images, 3]
    //   [N, 3]     – N images, already correct
    //   [1, N, 3]  – single batch wrapper around N images
    //   [N, 1, 3]  – per-image wrapper (one [1,3] per image stacked)
    //
    // Rather than trying to squeeze specific dimensions (which depends on
    // knowing the exact layout), we compute num_images = total_elements / 3
    // because the last logical dimension is always 3 (T, H, W per image).
    // This is safe as long as the extension never inserts extra trailing dims,
    // which holds for all current versions of ort-extensions PatchImage.
    int64_t total_grid_elements = 1;
    for (size_t i = 0; i < grid_num_dims; ++i) total_grid_elements *= grid_shape[i];
    int64_t num_grid_images = total_grid_elements / 3;
    std::vector<int64_t> grid_target_shape = {num_grid_images, 3LL};

    // Ensure we have rank 2 [num_images, 3]
    if (grid_target_shape.size() != 2 || grid_target_shape[1] != 3) {
      throw std::runtime_error("image_grid_thw must have shape [num_images, 3], got shape with " +
                               std::to_string(grid_target_shape.size()) + " dimensions");
    }

    int64_t num_grid_elements = std::accumulate(grid_target_shape.begin(), grid_target_shape.end(), 1LL, std::multiplies<int64_t>());
    auto grid_tensor = OrtValue::CreateTensor<int64_t>(allocator, grid_target_shape);
    std::copy(grid_data, grid_data + num_grid_elements, grid_tensor->GetTensorMutableData<int64_t>());

    named_tensors->emplace("image_grid_thw", std::make_shared<Tensor>(std::move(grid_tensor)));
  } else if (computed_image_grid_thw) {
    named_tensors->emplace("image_grid_thw",
                           std::make_shared<Tensor>(std::move(computed_image_grid_thw)));
  }

  named_tensors->emplace(std::string(Config::Defaults::NumImageTokens), std::make_shared<Tensor>(std::move(num_img_tokens)));

  return named_tensors;
}

}  // namespace Generators
