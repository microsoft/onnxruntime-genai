// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "../model.h"
#include <type_traits>

namespace Generators {

namespace KeyValueCacheDetail {
// KV cache tensors are copied/reordered as fixed-width elements. FLOAT8E4M3FN shares the
// 1-byte width of uint8_t and is moved as raw bytes, but WrapTensor<uint8_t> asserts on the
// tensor's element type, so wrap float8 tensors via ByteWrapTensor instead.
template <typename T>
DeviceSpan<T> WrapKvCacheTensor(DeviceInterface& device, OrtValue& value, ONNXTensorElementDataType type) {
  if constexpr (std::is_same_v<T, uint8_t>) {
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) {
      return ByteWrapTensor(device, value);
    }
  }
  return WrapTensor<T>(device, value);
}

template <typename T>
void CopyReorderedBlocks(DeviceSpan<T>& destination, DeviceSpan<T>& source,
                         std::span<const int32_t> indices, size_t block_size) {
  for (size_t destination_index = 0; destination_index < indices.size(); ++destination_index) {
    const size_t source_index = static_cast<size_t>(indices[destination_index]);
    auto source_block = source.subspan(source_index * block_size, block_size);
    auto destination_block = destination.subspan(destination_index * block_size, block_size);
    destination_block.CopyFrom(source_block);
  }
}

template <typename T>
void CopyRows(DeviceSpan<T>& destination, DeviceSpan<T>& source, size_t row_count,
              size_t source_stride, size_t copy_count) {
  for (size_t row = 0; row < row_count; ++row) {
    auto source_row = source.subspan(row * source_stride, copy_count);
    auto destination_row = destination.subspan(row * copy_count, copy_count);
    destination_row.CopyFrom(source_row);
  }
}
}  // namespace KeyValueCacheDetail

struct KeyValueCache {
  virtual ~KeyValueCache() = default;

  virtual void Add() = 0;

  virtual void Update(DeviceSpan<int32_t> beam_indices, int total_length) = 0;

  virtual void RewindTo(size_t index) = 0;

  // Note: PartialUpdate() is mainly for supporting DecoderOnlyPipelineState usage where we update
  // part of the KV cache after running part of the pipeline.
  // An alternative may be to have a dedicated KV cache per IntermediatePipelineState.

  virtual bool IsPartialUpdateSupported() const { return false; }

  virtual bool IsModelManaged() const { return false; }

  virtual void Prepare(DeviceSpan<int32_t> beam_indices, int total_length, size_t next_kv_width) {
    (void)next_kv_width;
    Update(beam_indices, total_length);
  }

  virtual void OnRunComplete() {}

  virtual void CommitLayers(std::span<const size_t> layer_indices, size_t next_kv_width) {
    (void)layer_indices;
    (void)next_kv_width;
    throw std::runtime_error("CommitLayers is not supported.");
  }

  virtual void PartialUpdate(DeviceSpan<int32_t> beam_indices, int total_length,
                             std::span<const size_t> layer_indices_to_update) {
    throw std::runtime_error("PartialUpdate is not supported.");
  }

  // KV handoff buffer support (models/kv_mirror.h): the cache tensors, and the positions
  // [first, second) the run after the most recent Update() writes.
  virtual void CollectKvMirrorSources(std::vector<KvMirrorSource>& /*sources*/) {
    throw std::runtime_error("KV handoff buffers are not supported by this KV cache.");
  }
  virtual std::pair<size_t, size_t> KvMirrorWindow() const {
    throw std::runtime_error("KV handoff buffers are not supported by this KV cache.");
  }
};

std::string ComposeKeyValueName(const std::string& template_string, int index);

// Pipeline stages may use different EPs, so their KV policy cannot come from the top-level device.
bool CanUseTopLevelDeviceKeyValueCachePolicy(const Model& model);

// Returns true when the runtime uses a non-rewindable windowed KV cache.
bool UsesNonRewindableWindowedKeyValueCache(
    const Model& model, const Config::Model::Decoder& decoder);

// Returns true when CreateStandardKeyValueCache selects WindowedKeyValueCache for `model`.
bool SelectsWindowedKeyValueCache(const Model& model);

// Resolves the KV-cache output slot width for a step from the step's input token width.
// Models with slide_key_value_cache produce window_size KV slots on prefill even when
// slide_inputs is false and next_input_width is shorter than window_size.
size_t ResolveKeyValueCacheSlotWidth(const Config::Model::Decoder& decoder,
                                     bool is_prefill,
                                     size_t next_input_width);

// Standard exposed past/present cache policy shared by EPs that do not provide a custom design.
std::unique_ptr<KeyValueCache> CreateStandardKeyValueCache(State& state);

// No-op binding policy for EP-managed stateful models.
std::unique_ptr<KeyValueCache> CreateModelManagedKeyValueCache(State& state);

// Rounds seq_len up to the nearest multiple of block_size. block_size <= 0 is a no-op.
inline int64_t RoundUpToKvCacheBlock(int64_t seq_len, int64_t block_size) {
  if (block_size <= 0 || seq_len <= 0)
    return seq_len;
  return ((seq_len + block_size - 1) / block_size) * block_size;
}

// Rounds a shared KV buffer's sequence capacity up to the device's block size. Returns seq_len
// unchanged for pipelines (whose stages may bind KV under other names), devices without a block
// size, and graphs where any bound past or present tensor has a fixed sequence dimension.
int64_t AlignKeyValueCacheCapacity(const Model& model, int64_t seq_len,
                                   const std::vector<std::string>& input_names,
                                   const std::vector<std::string>& output_names);

}  // namespace Generators
