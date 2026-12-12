// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "media_codec.h"
#include "models/decoder_only.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/preprocessing/processor.h"

#include <algorithm>

namespace Generators {
namespace {

// Gemma4: each image is a variable-length run of image tokens between begin/end-of-image markers that the
// prompt formatter has already placed. The processor returns per-image patches plus patch coordinates, the
// encoder runs once per image, and the image rows take ordinary consecutive text positions.
class Gemma4MediaCodec final : public MediaCodec {
 public:
  explicit Gemma4MediaCodec(DecoderOnly_Model& model) : model_{model} {
    const auto& tokenizer = *model_.vision_->processor->tokenizer_;
    boi_token_ = tokenizer.TokenToTokenId("<|image>");
    eoi_token_ = tokenizer.TokenToTokenId("<image|>");
  }

  void ValidateTextTokens(std::span<const int32_t> tokens) const override {
    const auto& config = model_.config_->model;
    if (std::any_of(tokens.begin(), tokens.end(), [&](int32_t token) {
          return token == config.image_token_id || token == boi_token_ || token == eoi_token_;
        }))
      throw std::invalid_argument("Image markers require the formatted prompt and images overload.");
  }

  PreparedMediaTurn Prepare(MediaStore& store, const std::string& prompt, std::span<const int32_t> raw_tokens,
                            const Images* images, size_t first_row, size_t remaining_rows) override {
    const auto& config = model_.config_->model;
    const size_t count = images ? images->num_images_ : 0;
    size_t markers = 0;
    for (const int32_t token : raw_tokens) {
      if (token == boi_token_ || token == config.image_token_id) {
        ++markers;
      } else if (token == eoi_token_) {
        throw std::invalid_argument("Image markers must form complete ordered image items.");
      }
    }
    if (raw_tokens.empty() || (count == 0 && raw_tokens.size() > remaining_rows))
      throw std::invalid_argument("The formatted turn does not fit the remaining session rows.");
    if (count == 0) {
      if (markers != 0) throw std::invalid_argument("Image marker count does not match the ordered image inputs.");
      return {std::vector<int32_t>{raw_tokens.begin(), raw_tokens.end()}, {}};
    }
    if (markers != count) throw std::invalid_argument("Image marker count does not match the ordered image inputs.");

    auto processed = model_.vision_->processor->Process(prompt, images, nullptr);
    const auto ids = processed->at(std::string{Config::Defaults::InputIdsName});
    PreparedMediaTurn result;
    result.tokens.assign(ids->GetData<int32_t>(), ids->GetData<int32_t>() + ids->GetElementCount());
    if (result.tokens.size() > remaining_rows)
      throw std::invalid_argument("Expanded image rows exceed the remaining session capacity.");

    const auto pixels = processed->at(std::string{Config::Defaults::PixelValuesName});
    const auto positions = processed->at(std::string{Config::Defaults::PixelPositionIdsName});
    const auto soft_tokens = processed->at(std::string{Config::Defaults::NumImageTokens});
    const auto pixel_shape = pixels->GetShape();
    const auto position_shape = positions->GetShape();
    if (soft_tokens->GetType() != Ort::TypeToTensorType<int64_t> || soft_tokens->GetElementCount() != count ||
        pixels->GetType() != model_.cpu_embedding_->type_ || (pixel_shape.size() != 2 && pixel_shape.size() != 3) ||
        position_shape.size() != pixel_shape.size() || positions->GetElementCount() == 0)
      throw std::runtime_error("Image preprocessing returned an unsupported patch layout.");
    const int64_t patches = pixel_shape[pixel_shape.size() - 2];
    const int64_t patch_dim = pixel_shape.back();
    const int64_t position_dim = position_shape.back();
    if (patches <= 0 || patch_dim <= 0 || position_dim <= 0 || position_shape[position_shape.size() - 2] != patches ||
        (pixel_shape.size() == 3 && (pixel_shape[0] != static_cast<int64_t>(count) || position_shape[0] != pixel_shape[0])) ||
        (pixel_shape.size() == 2 && count != 1))
      throw std::runtime_error("Image preprocessing returned inconsistent pixel and position shapes.");
    const size_t pixel_bytes = MediaMultiplyBytes(MediaMultiplyBytes(static_cast<size_t>(patches), static_cast<size_t>(patch_dim)),
                                                  Ort::SizeOf(pixels->GetType()));
    const size_t position_bytes = MediaMultiplyBytes(MediaMultiplyBytes(static_cast<size_t>(patches), static_cast<size_t>(position_dim)),
                                                     Ort::SizeOf(positions->GetType()));
    const size_t feature_row_bytes = MediaMultiplyBytes(static_cast<size_t>(model_.cpu_embedding_->hidden_size_),
                                                        Ort::SizeOf(model_.cpu_embedding_->type_));
    const int64_t* soft = soft_tokens->GetData<int64_t>();

    size_t estimate = 0;
    for (size_t image = 0; image < count; ++image) {
      if (soft[image] <= 0) throw std::runtime_error("Gemma4 image token counts must be positive.");
      if (MediaMultiplyBytes(static_cast<size_t>(soft[image]), feature_row_bytes) > store.device_limit())
        throw std::invalid_argument("An image cannot fit the configured device media budget.");
      estimate = MediaAddBytes(estimate, MediaAddBytes(pixel_bytes, MediaAddBytes(position_bytes, sizeof(MediaItem) + sizeof(std::shared_ptr<MediaItem>))));
    }
    auto reservation = store.Reserve(estimate);

    size_t image_index = 0;
    for (size_t index = 0; index < result.tokens.size(); ++index) {
      if (result.tokens[index] != config.image_token_id) continue;
      if (image_index >= count) throw std::runtime_error("Expanded image rows have no corresponding image.");
      const size_t rows = static_cast<size_t>(soft[image_index]);
      if (rows > result.tokens.size() - index ||
          !std::all_of(result.tokens.begin() + index, result.tokens.begin() + index + rows,
                       [&](int32_t token) { return token == config.image_token_id; }))
        throw std::runtime_error("Expanded image span does not match its processed token count.");
      MediaCandidate candidate;
      candidate.grid = {patches, static_cast<int64_t>(rows), 1};
      candidate.positions.width = 1;
      // Must equal rows: the position delta of later text is extent - rows.
      candidate.positions.extent = static_cast<int64_t>(rows);
      candidate.sequential = true;
      candidate.rows = rows;
      candidate.feature_bytes = MediaMultiplyBytes(rows, feature_row_bytes);
      candidate.pixels = {static_cast<const uint8_t*>(pixels->GetRawData()) + image_index * pixel_bytes, pixel_bytes,
                          {patches, patch_dim}, pixels->GetType()};
      candidate.aux = {static_cast<const uint8_t*>(positions->GetRawData()) + image_index * position_bytes, position_bytes,
                       {patches, position_dim}, positions->GetType()};
      result.media.push_back({first_row + index, store.Intern(candidate, reservation, result.media)});
      index += rows - 1;
      ++image_index;
    }
    if (image_index != count) throw std::runtime_error("Image preprocessing omitted an image.");
    return result;
  }

  void BuildVisionInputs(MediaItem& item, VisionInputs& inputs) const override {
    const auto& config = model_.config_->model.vision;
    const auto& memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
    // The encoder takes a batch of one image.
    const auto batched = [&](Tensor& tensor) {
      const auto shape = tensor.GetShape();
      const std::array<int64_t, 3> batched_shape{1, shape[0], shape[1]};
      return OrtValue::CreateTensor(memory, tensor.GetMutableRawData(), tensor.GetElementCount() * Ort::SizeOf(tensor.GetType()),
                                    batched_shape, tensor.GetType());
    };
    inputs.owned.push_back(batched(*item.pixels));
    inputs.owned.push_back(batched(*item.aux));
    inputs.names = {config.inputs.pixel_values.c_str(), config.inputs.pixel_position_ids.c_str()};
    inputs.values = {inputs.owned[0].get(), inputs.owned[1].get()};
  }

 private:
  DecoderOnly_Model& model_;
  int32_t boi_token_{};
  int32_t eoi_token_{};
};

}  // namespace

std::unique_ptr<MediaCodec> CreateGemma4MediaCodec(DecoderOnly_Model& model) {
  return std::make_unique<Gemma4MediaCodec>(model);
}

void ValidateGemma4PackedVision(const DecoderOnly_Model& model) {
  const auto& inputs = model.config_->model.decoder.inputs;
  if (!model.session_info_.HasInput(inputs.position_ids) ||
      model.session_info_.GetInputShape(inputs.position_ids) != std::vector<int64_t>{-1} ||
      model.session_info_.GetInputDataType(inputs.position_ids) != Ort::TypeToTensorType<int64_t>)
    throw std::runtime_error("Gemma4 packed vision requires one-axis int64 decoder position IDs.");
  if (!inputs.per_layer_inputs.empty() || model.session_info_.HasInput(inputs.input_ids))
    throw std::runtime_error("Gemma4 packed vision does not support decoders with per-layer inputs or input_ids.");
  const auto& vision = *model.vision_;
  const auto& vision_config = model.config_->model.vision;
  const auto pixels = vision.session_info.GetInputShape(vision_config.inputs.pixel_values);
  const auto features = vision.session_info.GetOutputShape(vision_config.outputs.image_features);
  // Encoder inputs are [batch, patches, patch_dim] pixels and [batch, patches, 2] int64 patch coordinates.
  const auto coordinates = vision.session_info.GetInputShape(vision_config.inputs.pixel_position_ids);
  if (vision.session->GetInputNames().size() != 2 || vision.session->GetOutputNames().size() != 1 ||
      pixels.size() != 3 || pixels[2] <= 0 || coordinates.size() != 3 || coordinates[2] != 2 ||
      vision.session_info.GetInputDataType(vision_config.inputs.pixel_values) != model.cpu_embedding_->type_ ||
      vision.session_info.GetInputDataType(vision_config.inputs.pixel_position_ids) != Ort::TypeToTensorType<int64_t> ||
      features.size() != 2 || features[1] != model.cpu_embedding_->hidden_size_ ||
      vision.session_info.GetOutputDataType(vision_config.outputs.image_features) != model.cpu_embedding_->type_ ||
      model.config_->model.image_token_id <= 0)
    throw std::runtime_error("Gemma4 packed vision encoder does not match the pixel/coordinate/projected-feature contract.");
}

}  // namespace Generators
