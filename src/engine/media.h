// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "generator/generators.h"
#include "models/preprocessing/processor.h"

namespace Generators {

struct DecoderOnly_Model;
struct Images;
class MediaCodec;

struct MediaAccounting {
  size_t host_bytes{};
  size_t device_bytes{};
};

struct MediaItem {
  ~MediaItem();

  std::array<int64_t, 3> grid;
  ImagePositionLayout positions;
  std::shared_ptr<Tensor> pixels;
  std::shared_ptr<Tensor> aux;  // Optional second encoder input retained with the pixels (for example patch coordinates).
  std::shared_ptr<Tensor> features;
  std::shared_ptr<MediaAccounting> accounting;
  size_t host_bytes{};
  size_t feature_bytes{};
  size_t rows{};
  int32_t prefix_base{};
  // Image rows take the next text coordinates (one-axis decoder positions) instead of a 3-axis layout.
  bool sequential{};
  void ReleaseFeatures();
};

struct MediaSpan {
  size_t start{};
  std::shared_ptr<MediaItem> item;
};

struct PreparedMediaTurn {
  std::vector<int32_t> tokens;
  std::vector<MediaSpan> media;
};

// A borrowed 2-D tensor payload that the store copies when it keeps a new image.
struct MediaBytes {
  const void* data{};
  size_t bytes{};
  std::array<int64_t, 2> shape{};
  ONNXTensorElementDataType type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
};

// One image as a codec describes it. Identical candidates share one MediaItem.
struct MediaCandidate {
  std::array<int64_t, 3> grid{};
  ImagePositionLayout positions;
  bool sequential{};
  size_t rows{};
  size_t feature_bytes{};
  MediaBytes pixels;
  MediaBytes aux;
};

std::array<int64_t, 3> MediaPosition(std::span<const MediaSpan> media, size_t row);
void MediaPositions(std::span<const MediaSpan> media, size_t first_row,
                    const std::array<std::span<int64_t>, 3>& positions);
std::array<int64_t, 3> MediaImageGrid(uint32_t width, uint32_t height, size_t patch, size_t merge,
                                      int64_t min_pixels, int64_t max_pixels);

// Model-independent media bookkeeping: host/device budgets, de-duplication and feature eviction. Everything that
// depends on the model's preprocessing or vision encoder contract lives in the MediaCodec.
class MediaStore {
 public:
  // Host bytes charged up front for one turn. Interned items take their share; the rest is returned on destruction.
  struct HostReservation {
    HostReservation(std::shared_ptr<MediaAccounting> accounting, size_t bytes)
        : accounting{std::move(accounting)}, bytes{bytes} {}
    HostReservation(const HostReservation&) = delete;
    HostReservation& operator=(const HostReservation&) = delete;
    ~HostReservation() { accounting->host_bytes -= bytes; }
    std::shared_ptr<MediaAccounting> accounting;
    size_t bytes{};
  };

  MediaStore(std::shared_ptr<DecoderOnly_Model> model, size_t host_limit, size_t device_limit);
  ~MediaStore();
  PreparedMediaTurn Prepare(const std::string& prompt, std::span<const int32_t> raw_tokens,
                            const Images* images, size_t first_row, size_t remaining_rows);
  void ValidateTextTokens(std::span<const int32_t> tokens) const;
  void ReserveItems(size_t count);
  void Retain(std::span<const MediaSpan> media) noexcept;
  void Encode(const std::shared_ptr<MediaItem>& item);
  void ReleaseFeatures();

  // Services for codecs.
  size_t host_limit() const { return host_limit_; }
  size_t device_limit() const { return device_limit_; }
  HostReservation Reserve(size_t bytes);
  std::shared_ptr<MediaItem> Intern(const MediaCandidate& candidate, HostReservation& reservation,
                                    std::span<const MediaSpan> turn_media);

 private:
  void MakeHostRoom(size_t bytes);
  std::shared_ptr<DecoderOnly_Model> model_;
  std::shared_ptr<MediaAccounting> accounting_{std::make_shared<MediaAccounting>()};
  std::vector<std::shared_ptr<MediaItem>> items_;
  size_t host_limit_;
  size_t device_limit_;
  int64_t next_prefix_row_{1};
  std::unique_ptr<MediaCodec> codec_;
};

}  // namespace Generators
