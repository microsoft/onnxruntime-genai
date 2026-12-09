// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "media.h"
#include "media_codec.h"
#include "models/decoder_only.h"
#include "models/preprocessing/multi_modal_processor.h"
#include "models/preprocessing/processor.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace Generators {

MediaItem::~MediaItem() {
  if (accounting) {
    accounting->host_bytes -= host_bytes;
    if (features) accounting->device_bytes -= feature_bytes;
  }
}

void MediaItem::ReleaseFeatures() {
  if (!features) return;
  features->p_device_->Synchronize();
  features.reset();
  accounting->device_bytes -= feature_bytes;
}

std::array<int64_t, 3> MediaPosition(std::span<const MediaSpan> media, size_t row) {
  std::array<int64_t, 3> result;
  MediaPositions(media, row, {std::span<int64_t>{&result[0], 1}, std::span<int64_t>{&result[1], 1}, std::span<int64_t>{&result[2], 1}});
  return result;
}

void MediaPositions(std::span<const MediaSpan> media, size_t first_row,
                    const std::array<std::span<int64_t>, 3>& positions) {
  const size_t count = positions[0].size();
  if (positions[1].size() != count || positions[2].size() != count)
    throw std::invalid_argument("Media position planes must have equal lengths.");
  int64_t delta = 0;
  size_t span_index = 0;
  size_t index = 0;
  while (index < count) {
    const size_t row = first_row + index;
    while (span_index < media.size() && row >= media[span_index].start + media[span_index].item->rows) {
      const auto& span = media[span_index++];
      delta += span.item->positions.extent - static_cast<int64_t>(span.item->rows);
    }
    if (span_index == media.size() || row < media[span_index].start) {
      const size_t end = span_index == media.size() ? count : std::min(count, media[span_index].start - first_row);
      for (auto plane : positions)
        std::iota(plane.begin() + index, plane.begin() + end, static_cast<int64_t>(row) + delta);
      index = end;
      continue;
    }
    const auto& span = media[span_index];
    const auto& layout = span.item->positions;
    const auto width = layout.width;
    const auto base = static_cast<int64_t>(span.start) + delta;
    const size_t end = index + std::min(count - index, span.item->rows - (row - span.start));
    if (span.item->sequential) {
      for (; index < end; ++index)
        for (auto plane : positions) plane[index] = static_cast<int64_t>(first_row + index) + delta;
      continue;
    }
    for (; index < end; ++index) {
      const auto offset = static_cast<int64_t>(first_row + index - span.start);
      positions[0][index] = base + layout.origin[0];
      positions[1][index] = base + layout.origin[1] + offset / width;
      positions[2][index] = base + layout.origin[2] + offset % width;
    }
  }
}

MediaStore::MediaStore(std::shared_ptr<DecoderOnly_Model> model, size_t host_limit, size_t device_limit)
    : model_{std::move(model)}, host_limit_{host_limit}, device_limit_{device_limit}, codec_{CreateMediaCodec(*model_)} {}

MediaStore::~MediaStore() = default;

std::unique_ptr<MediaCodec> CreateMediaCodec(DecoderOnly_Model& model) {
  if (model.config_->model.type == "gemma4") return CreateGemma4MediaCodec(model);
  return CreateQwenMediaCodec(model);
}

void ValidatePackedVisionContract(const DecoderOnly_Model& model) {
  if (model.config_->model.type == "gemma4") {
    ValidateGemma4PackedVision(model);
  } else {
    ValidateQwenPackedVision(model);
  }
}

void MediaStore::MakeHostRoom(size_t bytes) {
  if (bytes > host_limit_) throw std::runtime_error("Media input exceeds engine.dynamic_batching.media_host_bytes.");
  for (auto item = items_.begin(); accounting_->host_bytes > host_limit_ - bytes && item != items_.end();) {
    if (item->use_count() == 1) {
      item = items_.erase(item);
    } else {
      ++item;
    }
  }
  if (accounting_->host_bytes > host_limit_ - bytes)
    throw std::runtime_error("Retained media leaves insufficient host capacity for this turn.");
}

MediaStore::HostReservation MediaStore::Reserve(size_t bytes) {
  MakeHostRoom(bytes);
  accounting_->host_bytes += bytes;
  return HostReservation{accounting_, bytes};
}

namespace {

bool SamePayload(const std::shared_ptr<Tensor>& cached, const MediaBytes& candidate) {
  if (!cached) return candidate.bytes == 0;
  return cached->GetElementCount() * Ort::SizeOf(cached->GetType()) == candidate.bytes &&
         std::memcmp(cached->GetRawData(), candidate.data, candidate.bytes) == 0;
}

std::shared_ptr<Tensor> CopyPayload(const MediaBytes& payload) {
  if (payload.bytes == 0) return nullptr;
  auto tensor = std::make_shared<Tensor>(GetDeviceInterface(DeviceType::CPU), payload.type);
  tensor->CreateTensor(payload.shape);
  std::memcpy(tensor->GetMutableRawData(), payload.data, payload.bytes);
  return tensor;
}

}  // namespace

std::shared_ptr<MediaItem> MediaStore::Intern(const MediaCandidate& candidate, HostReservation& reservation,
                                              std::span<const MediaSpan> turn_media) {
  const auto matches = [&](const std::shared_ptr<MediaItem>& cached) {
    return cached->grid == candidate.grid && cached->rows == candidate.rows &&
           cached->sequential == candidate.sequential && SamePayload(cached->pixels, candidate.pixels) &&
           SamePayload(cached->aux, candidate.aux);
  };
  for (const auto& cached : items_) {
    if (matches(cached)) return cached;
  }
  for (const auto& span : turn_media) {
    if (matches(span.item)) return span.item;
  }

  const size_t rows = candidate.rows;
  if (static_cast<int64_t>(rows) > std::numeric_limits<int32_t>::max() - next_prefix_row_)
    throw std::overflow_error("Engine media prefix identity space is exhausted.");
  const size_t retained_bytes = MediaAddBytes(MediaAddBytes(candidate.pixels.bytes, candidate.aux.bytes),
                                              sizeof(MediaItem) + sizeof(std::shared_ptr<MediaItem>));
  if (retained_bytes > reservation.bytes) throw std::logic_error("Canonical media exceeded its host reservation.");

  auto item = std::make_shared<MediaItem>();
  item->grid = candidate.grid;
  item->positions = candidate.positions;
  item->sequential = candidate.sequential;
  item->rows = rows;
  item->prefix_base = static_cast<int32_t>(next_prefix_row_);
  next_prefix_row_ += rows;
  item->pixels = CopyPayload(candidate.pixels);
  item->aux = CopyPayload(candidate.aux);
  item->feature_bytes = candidate.feature_bytes;
  item->accounting = accounting_;
  item->host_bytes = retained_bytes;
  reservation.bytes -= retained_bytes;
  return item;
}

void MediaStore::ValidateTextTokens(std::span<const int32_t> tokens) const {
  codec_->ValidateTextTokens(tokens);
}

PreparedMediaTurn MediaStore::Prepare(const std::string& prompt, std::span<const int32_t> raw_tokens,
                                      const Images* images, size_t first_row, size_t remaining_rows) {
  return codec_->Prepare(*this, prompt, raw_tokens, images, first_row, remaining_rows);
}

void MediaStore::ReserveItems(size_t count) {
  items_.reserve(MediaAddBytes(items_.size(), count));
}

void MediaStore::Retain(std::span<const MediaSpan> media) noexcept {
  for (const auto& span : media) {
    if (std::find(items_.begin(), items_.end(), span.item) == items_.end()) items_.push_back(span.item);
  }
}

void MediaStore::Encode(const std::shared_ptr<MediaItem>& item) {
  if (item->features) return;
  if (item->feature_bytes > device_limit_) throw std::runtime_error("An image cannot fit the device media budget.");
  for (auto& cached : items_) {
    if (accounting_->device_bytes <= device_limit_ - item->feature_bytes) break;
    cached->ReleaseFeatures();
  }
  const auto& config = model_->config_->model.vision;
  VisionInputs inputs;
  codec_->BuildVisionInputs(*item, inputs);
  auto features = std::make_shared<Tensor>(model_->vision_->device, model_->cpu_embedding_->type_);
  const std::array<int64_t, 2> feature_shape{static_cast<int64_t>(item->rows), model_->cpu_embedding_->hidden_size_};
  features->CreateTensor(feature_shape);
  const char* output_name = config.outputs.image_features.c_str();
  OrtValue* output = features->GetOrtTensor();
  auto options = OrtRunOptions::Create();
  if (config.run_options) {
    for (const auto& [key, value] : *config.run_options) options->AddConfigEntry(key.c_str(), value.c_str());
  }
  // Component sessions can inherit CUDA graph settings from the decoder. Image shapes and
  // output addresses vary per item, so encoding must never capture or replay the default graph.
  options->AddConfigEntry("gpu_graph_id", "-1");
  model_->vision_->session->Run(options.get(), inputs.names.data(), inputs.values.data(), inputs.names.size(),
                                &output_name, &output, 1);
  model_->vision_->device->Synchronize();
  item->features = std::move(features);
  accounting_->device_bytes += item->feature_bytes;
}

void MediaStore::ReleaseFeatures() {
  for (auto& item : items_) item->ReleaseFeatures();
}

}  // namespace Generators
