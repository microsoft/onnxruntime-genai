// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "media_codec.h"
#include "json.h"
#include "models/decoder_only.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/preprocessing/processor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace Generators {
namespace {

struct ProcessingLimits : JSON::Element {
  int64_t min_pixels{}, max_pixels{}, patch_size{}, temporal_patch_size{}, merge_size{}, smart_resize{};
  std::vector<std::string> operations;

  Element& OnObject(std::string_view) override { return *this; }
  Element& OnArray(std::string_view) override { return *this; }
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "type") {
      operations.emplace_back(JSON::Get<std::string_view>(value));
    } else if (name == "min_pixels") {
      min_pixels = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "max_pixels") {
      max_pixels = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "patch_size") {
      patch_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "temporal_patch_size") {
      temporal_patch_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "merge_size") {
      merge_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "smart_resize") {
      smart_resize = SafeDoubleToInt(JSON::Get<double>(value), name);
    }
  }
};

// Qwen-VL family: images become merged-patch grids (`pixel_values` plus `image_grid_thw`), each wrapped in
// vision-start/image-pad/vision-end markers, with 3-axis rotary positions inside every image.
class QwenMediaCodec final : public MediaCodec {
 public:
  explicit QwenMediaCodec(DecoderOnly_Model& model) : model_{model} {
    const auto& config = model_.config_->model.vision;
    auto file = (model_.config_->config_path / fs::path(config.config_filename)).open(std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read the packed vision processor configuration.");
    std::ostringstream document;
    document << file.rdbuf();
    ProcessingLimits limits;
    JSON::Parse(limits, document.str());
    if (limits.operations != std::vector<std::string>{"DecodeImage", "ConvertRGB", "Resize", "Rescale", "Normalize", "PatchImage"} ||
        limits.min_pixels <= 0 || limits.max_pixels < limits.min_pixels || limits.patch_size != config.patch_size ||
        limits.temporal_patch_size != 2 || limits.merge_size != config.spatial_merge_size || limits.smart_resize != 1) {
      throw std::runtime_error("Packed vision requires the bounded Qwen PatchImage preprocessing pipeline.");
    }
    min_pixels_ = limits.min_pixels;
    max_pixels_ = limits.max_pixels;
    const auto marker = model_.vision_->processor->tokenizer_->Encode("<|vision_end|>");
    if (marker.size() != 1) throw std::logic_error("The packed vision tokenizer has no vision-end token.");
    vision_end_token_ = marker[0];
  }

  void ValidateTextTokens(std::span<const int32_t> tokens) const override {
    const auto& config = model_.config_->model;
    if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t token) {
          return token == config.image_token_id || token == config.vision_start_token_id || token == vision_end_token_;
        }))
      throw std::invalid_argument("Image markers require the formatted prompt and images overload.");
  }

  PreparedMediaTurn Prepare(MediaStore& store, const std::string& prompt, std::span<const int32_t> raw_tokens,
                            const Images* images, size_t first_row, size_t remaining_rows) override {
    const auto& config = model_.config_->model;
    const auto& processor = *model_.vision_->processor->processor_;
    const size_t count = images ? images->num_images_ : 0;
    size_t markers = 0;
    for (size_t index = 0; index < raw_tokens.size(); ++index) {
      if (raw_tokens[index] == config.vision_start_token_id) {
        if (index + 2 >= raw_tokens.size() || raw_tokens[index + 1] != config.image_token_id ||
            raw_tokens[index + 2] != vision_end_token_)
          throw std::invalid_argument("Each image must use a complete vision-start/image-pad/vision-end marker.");
        ++markers;
        index += 2;
      } else if (raw_tokens[index] == config.image_token_id || raw_tokens[index] == vision_end_token_) {
        throw std::invalid_argument("Image markers must form complete ordered image items.");
      }
    }
    if (markers != count) throw std::invalid_argument("Image marker count does not match the ordered image inputs.");
    if (raw_tokens.empty() || (count == 0 && raw_tokens.size() > remaining_rows))
      throw std::invalid_argument("The formatted turn does not fit the remaining session rows.");
    if (count == 0) return {std::vector<int32_t>{raw_tokens.begin(), raw_tokens.end()}, {}};
    if (images->info_.size() != count) throw std::invalid_argument("Image header metadata is unavailable.");
    const size_t merge = static_cast<size_t>(config.vision.spatial_merge_size);
    const size_t patch = static_cast<size_t>(config.vision.patch_size);
    const auto pixel_shape = model_.vision_->session_info.GetInputShape(config.vision.inputs.pixel_values);
    const size_t feature_row_bytes = MediaMultiplyBytes(static_cast<size_t>(model_.cpu_embedding_->hidden_size_),
                                                        Ort::SizeOf(model_.cpu_embedding_->type_));
    // Extensions output, the FP32 copy and the converted tensor coexist during preprocessing.
    const size_t patch_bytes = MediaMultiplyBytes(static_cast<size_t>(pixel_shape[1]),
                                                  2 * sizeof(float) + Ort::SizeOf(model_.cpu_embedding_->type_));
    std::vector<int64_t> expected_grids;
    if (MediaMultiplyBytes(count, 3 * sizeof(int64_t)) > store.host_limit())
      throw std::invalid_argument("Image grid metadata exceeds the configured media host budget.");
    expected_grids.reserve(MediaMultiplyBytes(count, 3));
    size_t estimate = 0, maximum_patches = 0, expected_rows = raw_tokens.size();
    for (const auto& info : images->info_) {
      if (info.width == 0 || info.height == 0)
        throw std::invalid_argument("Packed vision requires PNG or JPEG dimensions before preprocessing.");
      const size_t source_pixels = MediaMultiplyBytes(info.width, info.height);
      const auto grid = MediaImageGrid(info.width, info.height, patch, merge, min_pixels_, max_pixels_);
      expected_grids.insert(expected_grids.end(), grid.begin(), grid.end());
      const size_t height = MediaMultiplyBytes(static_cast<size_t>(grid[1]), patch);
      const size_t width = MediaMultiplyBytes(static_cast<size_t>(grid[2]), patch);
      const size_t patches = MediaMultiplyBytes(static_cast<size_t>(grid[1]), static_cast<size_t>(grid[2]));
      maximum_patches = std::max(maximum_patches, patches);
      const size_t rows = patches / MediaMultiplyBytes(merge, merge);
      expected_rows = MediaAddBytes(expected_rows, rows - 1);
      if (MediaMultiplyBytes(rows, feature_row_bytes) > store.device_limit())
        throw std::invalid_argument("An image cannot fit the configured device media budget.");
      estimate = MediaAddBytes(estimate, MediaAddBytes(MediaMultiplyBytes(source_pixels, 16),
                                                       MediaMultiplyBytes(MediaMultiplyBytes(height, width), 64)));
    }
    if (expected_rows > remaining_rows)
      throw std::invalid_argument("Expanded image rows exceed the remaining session capacity.");
    estimate = MediaAddBytes(estimate, MediaMultiplyBytes(MediaMultiplyBytes(count, maximum_patches), patch_bytes));
    estimate = MediaAddBytes(estimate, MediaMultiplyBytes(MediaAddBytes(expected_rows, count), 128));
    estimate = MediaAddBytes(estimate, MediaMultiplyBytes(prompt.size(), 16));
    estimate = MediaAddBytes(estimate, MediaMultiplyBytes(expected_grids.size(), sizeof(int64_t)));
    auto reservation = store.Reserve(estimate);
    const auto expected_tokens = processor.ExpandImagePrompt(*model_.vision_->processor->tokenizer_, prompt, expected_grids);
    if (expected_tokens.size() > remaining_rows)
      throw std::invalid_argument("Expanded image rows exceed the remaining session capacity.");
    auto processed = model_.vision_->processor->Process(prompt, images, nullptr);
    const auto ids = processed->at(std::string{Config::Defaults::InputIdsName});
    PreparedMediaTurn result;
    result.tokens.assign(ids->GetData<int32_t>(), ids->GetData<int32_t>() + ids->GetElementCount());
    if (result.tokens != expected_tokens)
      throw std::runtime_error("Image preprocessing disagreed with admission tokenization.");
    const auto grids = processed->at(std::string{Config::Defaults::ImageGridThwName});
    const auto pixels = processed->at(std::string{Config::Defaults::PixelValuesName});
    const auto shape = pixels->GetShape();
    if (grids->GetType() != Ort::TypeToTensorType<int64_t> || grids->GetElementCount() != count * 3 ||
        pixels->GetType() != model_.cpu_embedding_->type_ || (shape.size() != 2 && shape.size() != 3) ||
        shape.back() != pixel_shape[1] || (shape.size() == 3 && shape[0] != static_cast<int64_t>(count)))
      throw std::runtime_error("Image preprocessing returned an unsupported patch/grid layout.");
    if (!std::equal(expected_grids.begin(), expected_grids.end(), grids->GetData<int64_t>()))
      throw std::runtime_error("Image preprocessing disagreed with admission grids.");
    const size_t physical_patches = pixels->GetElementCount() / static_cast<size_t>(shape.back());
    size_t logical_patches = 0;
    for (size_t image = 0; image < count; ++image) {
      const auto* grid = grids->GetData<int64_t>() + image * 3;
      if (grid[0] != 1 || grid[1] <= 0 || grid[2] <= 0 || grid[1] % merge != 0 || grid[2] % merge != 0)
        throw std::runtime_error("Packed vision supports complete spatially merged image grids, not video.");
      logical_patches = MediaAddBytes(logical_patches, MediaMultiplyBytes(static_cast<size_t>(grid[1]), static_cast<size_t>(grid[2])));
    }
    const bool compact = physical_patches == logical_patches;
    if (!compact && physical_patches % count != 0)
      throw std::runtime_error("Image patch padding is not a uniform per-image stride.");
    size_t image_index = 0;
    size_t patch_offset = 0;
    for (size_t index = 0; index < result.tokens.size(); ++index) {
      if (result.tokens[index] != config.image_token_id) continue;
      if (image_index >= count) throw std::runtime_error("Expanded image rows have no corresponding grid.");
      const auto* grid = grids->GetData<int64_t>() + image_index * 3;
      const size_t patches = MediaMultiplyBytes(static_cast<size_t>(grid[1]), static_cast<size_t>(grid[2]));
      const size_t rows = patches / MediaMultiplyBytes(merge, merge);
      const size_t stride = compact ? patches : physical_patches / count;
      if (patches > stride || rows > result.tokens.size() - index ||
          !std::all_of(result.tokens.begin() + index, result.tokens.begin() + index + rows,
                       [&](int32_t token) { return token == config.image_token_id; }))
        throw std::runtime_error("Expanded image span does not match its processed geometry.");
      const size_t element = Ort::SizeOf(pixels->GetType());
      const size_t bytes = MediaMultiplyBytes(MediaMultiplyBytes(patches, static_cast<size_t>(shape.back())), element);
      const auto* data = static_cast<const uint8_t*>(pixels->GetRawData()) +
                         MediaMultiplyBytes(MediaMultiplyBytes(patch_offset, static_cast<size_t>(shape.back())), element);
      MediaCandidate candidate;
      candidate.grid = {grid[0], grid[1], grid[2]};
      candidate.positions = processor.GetImagePositionLayout(candidate.grid);
      candidate.rows = rows;
      candidate.feature_bytes = MediaMultiplyBytes(rows, feature_row_bytes);
      candidate.pixels = {data, bytes, {static_cast<int64_t>(patches), shape.back()}, pixels->GetType()};
      result.media.push_back({first_row + index, store.Intern(candidate, reservation, result.media)});
      patch_offset += stride;
      index += rows - 1;
      ++image_index;
    }
    if (image_index != count) throw std::runtime_error("Image preprocessing omitted an image.");
    return result;
  }

  void BuildVisionInputs(MediaItem& item, VisionInputs& inputs) const override {
    const auto& config = model_.config_->model.vision;
    const auto& memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
    const std::array<int64_t, 2> grid_shape{1, 3};
    inputs.owned.push_back(OrtValue::CreateTensor(memory, item.grid.data(), sizeof(item.grid), grid_shape,
                                                  Ort::TypeToTensorType<int64_t>));
    inputs.names = {config.inputs.pixel_values.c_str(), config.inputs.image_grid_thw.c_str()};
    inputs.values = {item.pixels->GetOrtTensor(), inputs.owned.back().get()};
  }

 private:
  DecoderOnly_Model& model_;
  int64_t min_pixels_{};
  int64_t max_pixels_{};
  int32_t vision_end_token_{};
};

}  // namespace

std::array<int64_t, 3> MediaImageGrid(uint32_t width, uint32_t height, size_t patch, size_t merge,
                                      int64_t min_pixels, int64_t max_pixels) {
  if (width == 0 || height == 0 || width > INT32_MAX || height > INT32_MAX ||
      patch == 0 || merge == 0 || min_pixels <= 0 || max_pixels < min_pixels)
    throw std::invalid_argument("Invalid dimensions or resize limits for packed vision.");
  if (static_cast<double>(std::max(width, height)) / std::min(width, height) > 200.0)
    throw std::invalid_argument("Image aspect ratio exceeds the Qwen preprocessing limit.");
  const size_t factor = MediaMultiplyBytes(patch, merge);
  const auto rounded = [factor](size_t dimension) {
    const size_t quotient = dimension / factor, remainder = dimension % factor;
    const bool increment = remainder > factor - remainder || (remainder == factor - remainder && quotient % 2 != 0);
    return std::max(factor, MediaMultiplyBytes(quotient + increment, factor));
  };
  size_t resized_height = rounded(height), resized_width = rounded(width);
  const size_t source_pixels = MediaMultiplyBytes(width, height);
  if (MediaMultiplyBytes(resized_height, resized_width) > static_cast<size_t>(max_pixels)) {
    const double scale = std::sqrt(static_cast<double>(source_pixels) / max_pixels);
    resized_height = static_cast<size_t>(std::floor(static_cast<size_t>(height / scale) / static_cast<double>(factor))) * factor;
    resized_width = static_cast<size_t>(std::floor(static_cast<size_t>(width / scale) / static_cast<double>(factor))) * factor;
  } else if (MediaMultiplyBytes(resized_height, resized_width) < static_cast<size_t>(min_pixels)) {
    const double scale = std::sqrt(static_cast<double>(min_pixels) / source_pixels);
    resized_height = static_cast<size_t>(std::ceil(height * scale / factor)) * factor;
    resized_width = static_cast<size_t>(std::ceil(width * scale / factor)) * factor;
  }
  if (resized_height == 0 || resized_width == 0)
    throw std::invalid_argument("Image geometry cannot form complete patches under the resize limits.");
  return {1, static_cast<int64_t>(resized_height / patch), static_cast<int64_t>(resized_width / patch)};
}

std::unique_ptr<MediaCodec> CreateQwenMediaCodec(DecoderOnly_Model& model) {
  return std::make_unique<QwenMediaCodec>(model);
}

void ValidateQwenPackedVision(const DecoderOnly_Model& model) {
  const auto& inputs = model.config_->model.decoder.inputs;
  if (!model.session_info_.HasInput(inputs.position_ids) ||
      model.session_info_.GetInputShape(inputs.position_ids) != std::vector<int64_t>{3, -1} ||
      model.session_info_.GetInputDataType(inputs.position_ids) != Ort::TypeToTensorType<int64_t>)
    throw std::runtime_error("Packed vision requires three-axis int64 decoder position IDs.");
  const auto& vision = *model.vision_;
  const auto& vision_config = model.config_->model.vision;
  const auto pixels = vision.session_info.GetInputShape(vision_config.inputs.pixel_values);
  const auto features = vision.session_info.GetOutputShape(vision_config.outputs.image_features);
  if (vision.session->GetInputNames().size() != 2 || vision.session->GetOutputNames().size() != 1 ||
      pixels.size() != 2 || pixels[0] >= 0 || pixels[1] <= 0 ||
      vision.session_info.GetInputDataType(vision_config.inputs.pixel_values) != model.cpu_embedding_->type_ ||
      vision.session_info.GetInputShape(vision_config.inputs.image_grid_thw) != std::vector<int64_t>{1, 3} ||
      vision.session_info.GetInputDataType(vision_config.inputs.image_grid_thw) != Ort::TypeToTensorType<int64_t> ||
      features != std::vector<int64_t>{-1, model.cpu_embedding_->hidden_size_} ||
      vision.session_info.GetOutputDataType(vision_config.outputs.image_features) != model.cpu_embedding_->type_ ||
      vision_config.patch_size <= 0 || vision_config.spatial_merge_size <= 0)
    throw std::runtime_error("Packed vision encoder does not match the patch/grid/projected-feature contract.");
}

}  // namespace Generators
