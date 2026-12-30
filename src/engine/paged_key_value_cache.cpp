// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "cache_manager.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <set>
#include <string_view>
#include <unordered_set>

#include "../block_drafter.h"
#include "../models/env_utils.h"
#include "../models/model_state_manifest.h"
#include "logging.h"
#include "prefix_snapshot_cache.h"
#include "sequence_positions.h"
#include "window_ring.h"

namespace Generators {

PagedSideBinding ResolvePagedKeyValueSideBinding(const Config::Model::Decoder& decoder,
                                                 const ModelStateMetadata& metadata, int layer_id, bool is_key) {
  // A runtime KV format with a side plane binds "<cache>_side" to the attention scale slot, leaving any original scale
  // input unused; so an auto side plane wins over the template.
  const auto cache_in = ComposeKeyValueName(is_key ? decoder.inputs.past_key_names : decoder.inputs.past_value_names, layer_id);
  const auto cache_out = ComposeKeyValueName(is_key ? decoder.outputs.present_key_names : decoder.outputs.present_value_names, layer_id);
  const std::string auto_in = cache_in + "_side";
  const std::string auto_out = cache_out + "_side";
  const bool has_auto_in = metadata.HasInput(auto_in);
  const bool has_auto_out = metadata.HasOutput(auto_out);
  if (has_auto_in && has_auto_out) {
    return {auto_in, auto_out, true, true};
  }
  // The pair shares one Engine-owned buffer, so half of it would leave ORT to allocate (or never read) the other half.
  if (has_auto_in || has_auto_out) {
    throw std::runtime_error("Paged KV side plane must be declared as both a past input and a present output: '" +
                             (has_auto_in ? auto_in : auto_out) + "' has no '" + (has_auto_in ? auto_out : auto_in) +
                             "' counterpart");
  }
  const std::string& in_tmpl = is_key ? decoder.inputs.past_key_scale_names : decoder.inputs.past_value_scale_names;
  const std::string& out_tmpl = is_key ? decoder.outputs.present_key_scale_names : decoder.outputs.present_value_scale_names;
  if (in_tmpl.empty()) {
    return {};
  }
  const auto in_name = ComposeKeyValueName(in_tmpl, layer_id);
  const auto out_name = ComposeKeyValueName(out_tmpl, layer_id);
  // A configured scale cache the session does not declare would otherwise surface only at the first Run.
  if (!metadata.HasInput(in_name)) {
    throw std::runtime_error("Paged scale cache input was not found: " + in_name);
  }
  if (!out_tmpl.empty() && !metadata.HasOutput(out_name)) {
    throw std::runtime_error("Paged scale cache output was not found: " + out_name);
  }
  return {in_name, out_name, true, false};
}

int64_t PagedSideExtent(const std::vector<int64_t>& shape, const std::string& name) {
  if (shape.size() == 3) return 1;
  if (shape.size() != 4) {
    throw std::runtime_error(
        "Paged scale/side cache must have rank 3 or 4 [num_blocks, block_size, kv_heads(, side_extent)], got rank " +
        std::to_string(shape.size()) + ": " + name);
  }
  if (shape[3] <= 0) {
    throw std::runtime_error("Paged rank-4 side cache requires positive static trailing extent: " + name);
  }
  return shape[3];
}

namespace {

using StateGroup = Config::Model::Decoder::StateGroup;

size_t CheckedMultiply(size_t left, size_t right, std::string_view description) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    throw std::overflow_error(std::string{description} + " overflows size_t");
  }
  return left * right;
}

// Per-side element types for one layer: key and value caches may have independent dtypes
// (e.g. BF16 K / FP16 V, or FP8 E4M3 K / NVFP4 uint8 V), while each side's past input and
// present output must match so BindCache aliases them safely.
struct LayerSideTypes {
  ONNXTensorElementDataType key_dtype{};
  ONNXTensorElementDataType value_dtype{};
};

LayerSideTypes LayerCacheTypes(const std::shared_ptr<Model>& model, int layer_id) {
  const auto& decoder = model->config_->model.decoder;
  const auto& metadata = model->session_info_;
  const auto past_k = ComposeKeyValueName(decoder.inputs.past_key_names, layer_id);
  const auto past_v = ComposeKeyValueName(decoder.inputs.past_value_names, layer_id);
  const auto present_k = ComposeKeyValueName(decoder.outputs.present_key_names, layer_id);
  const auto present_v = ComposeKeyValueName(decoder.outputs.present_value_names, layer_id);

  if (!metadata.HasOutput(present_k)) {
    throw std::runtime_error("Paged cache present binding was not found: " + present_k);
  }
  if (!metadata.HasOutput(present_v)) {
    throw std::runtime_error("Paged cache present binding was not found: " + present_v);
  }
  const auto key_dtype = metadata.GetInputDataType(past_k);
  const auto value_dtype = metadata.GetInputDataType(past_v);
  if (metadata.GetOutputDataType(present_k) != key_dtype) {
    throw std::runtime_error("Paged cache key bindings must share one element type: '" + past_k +
                             "' and '" + present_k + "' disagree");
  }
  if (metadata.GetOutputDataType(present_v) != value_dtype) {
    throw std::runtime_error("Paged cache value bindings must share one element type: '" + past_v +
                             "' and '" + present_v + "' disagree");
  }
  return {key_dtype, value_dtype};
}

bool SupportsTargetMappedPrefix(const Config& config, const BlockDrafter::CacheDescription& drafter) {
  return drafter.prefix_reuse == BlockDrafter::CacheDescription::PrefixReuse::TargetBlocks &&
         !config.model.mtp.IsEnabled() &&
         !ModelStateManifest{config.model.decoder}.HasFixedStateGroups();
}

// Layers whose KV cache is a ring sized to the sliding window instead of to the context length.
// A model qualifies only if it was built with a second block table for them; without it every
// layer reads the same table and the ring would be indexed as if it were a linear cache.
std::set<int> WindowedLayers(const std::shared_ptr<Model>& model,
                             const StateGroup& paged_group) {
  const auto& decoder = model->config_->model.decoder;
  if (!decoder.sliding_window.has_value() ||
      decoder.inputs.block_table_windowed.empty() ||
      !model->session_info_.HasInput(decoder.inputs.block_table_windowed)) {
    return {};
  }

  const std::set<int> paged_layers{
      paged_group.layer_ids.begin(), paged_group.layer_ids.end()};
  std::set<int> layers;
  for (int layer : decoder.sliding_window->layers) {
    if (layer < 0 || static_cast<size_t>(layer) >= decoder.num_hidden_layers) {
      throw std::runtime_error("Sliding-window layer index is outside the decoder layer range.");
    }
    if (paged_layers.count(layer) == 0) {
      throw std::runtime_error(
          "Every sliding-window layer must belong to the paged_kv decoder state group.");
    }
    layers.insert(layer);
  }
  if (!layers.empty() && decoder.sliding_window->window_size <= 0) {
    throw std::runtime_error("Sliding-window size must be greater than zero.");
  }
  const auto drafter = BlockDrafter::DescribeCache(*model->config_);
  // A mapped drafter checkpoint restores the rings; legacy prefix retention keeps every layer.
  if (model->config_->engine.dynamic_batching->prefix_caching.value_or(false) &&
      !SupportsTargetMappedPrefix(*model->config_, drafter)) {
    return {};
  }
  return layers;
}

// Bytes one block of one layer occupies across the key and the value cache.
size_t CacheHeadSize(const std::shared_ptr<Model>& model, const std::string& name) {
  const auto shape = model->session_info_.GetInputShape(name);
  if (shape.size() != 4 || shape.back() <= 0) {
    throw std::runtime_error("Paged cache input must have rank four and a static physical head width: " + name);
  }
  return static_cast<size_t>(shape.back());
}

// Scale caches are Engine-owned persistent buffers. The model reads the block's existing scales
// through the past binding and writes the scales for the tokens this step produced back through the
// present binding, both aliased to the same allocation. Declaring only the past binding would leave
// ORT free to hand the graph a fresh buffer for the writes, so every scale the step produced would
// be dropped and the next step would dequantize against stale data. Declare both or neither.
void ValidateScalePairing(const std::string& input_template, const std::string& output_template,
                          std::string_view side) {
  if (input_template.empty() == output_template.empty()) {
    return;
  }
  throw std::runtime_error(
      "A paged " + std::string{side} +
      " scale cache needs both a past and a present name template, or neither. Got past='" +
      input_template + "' present='" + output_template + "'");
}

constexpr std::string_view kScaleSideLabels[] = {"key", "value"};

void ValidateScaleBindings(const Config::Model::Decoder& decoder, const StateGroup& group) {
  ValidateScalePairing(decoder.inputs.past_key_scale_names, decoder.outputs.present_key_scale_names,
                       kScaleSideLabels[0]);
  ValidateScalePairing(decoder.inputs.past_value_scale_names,
                       decoder.outputs.present_value_scale_names, kScaleSideLabels[1]);
  std::set<std::string> names;
  for (const int layer : group.layer_ids) {
    names.insert(ComposeKeyValueName(decoder.inputs.past_key_names, layer));
    names.insert(ComposeKeyValueName(decoder.inputs.past_value_names, layer));
    names.insert(ComposeKeyValueName(decoder.outputs.present_key_names, layer));
    names.insert(ComposeKeyValueName(decoder.outputs.present_value_names, layer));
  }
  for (const auto& name_template : {decoder.inputs.past_key_scale_names, decoder.inputs.past_value_scale_names,
                                    decoder.outputs.present_key_scale_names, decoder.outputs.present_value_scale_names}) {
    if (name_template.empty()) continue;
    const auto marker = name_template.find('%');
    if (marker == std::string::npos || name_template.substr(marker, 2) != "%d" ||
        name_template.find('%', marker + 2) != std::string::npos) {
      throw std::runtime_error("Paged scale cache name template must contain exactly one %d: " + name_template);
    }
    for (const int layer : group.layer_ids) {
      if (!names.insert(ComposeKeyValueName(name_template, layer)).second) {
        throw std::runtime_error("Paged scale cache names must be unique: " + name_template);
      }
    }
  }
}

struct ScaleSideInfo {
  ONNXTensorElementDataType dtype{};
  int64_t trailing_extent = 1;  // 1 for rank-3 [B, bs, kvh]; shape[3] for rank-4 [B, bs, kvh, extent]
  bool rank4 = false;
};

ScaleSideInfo ScaleCacheInfo(const std::shared_ptr<Model>& model,
                             const std::string& input_name,
                             const std::string& output_name,
                             bool allow_rank4_side) {
  const auto& metadata = model->session_info_;
  const auto shape = metadata.GetInputShape(input_name);
  const auto dtype = metadata.GetInputDataType(input_name);
  const auto block_size = model->config_->engine.dynamic_batching->block_size;
  const auto kv_heads = static_cast<int64_t>(model->config_->model.decoder.num_key_value_heads);
  if (!allow_rank4_side && shape.size() != 3) {
    throw std::runtime_error(
        "Paged scale cache must have rank three [num_blocks, block_size, kv_heads], got rank " +
        std::to_string(shape.size()) + ": " + input_name);
  }
  const int64_t trailing_extent = PagedSideExtent(shape, input_name);
  if (shape[1] >= 0 && shape[1] != static_cast<int64_t>(block_size)) {
    throw std::runtime_error(
        "Paged scale cache block-size dimension must be " + std::to_string(block_size) + ", got " +
        std::to_string(shape[1]) + ": " + input_name);
  }
  if (shape[2] >= 0 && shape[2] != kv_heads) {
    throw std::runtime_error(
        "Paged scale cache head dimension must be " + std::to_string(kv_heads) + ", got " +
        std::to_string(shape[2]) + ": " + input_name);
  }
  if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
      dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 &&
      dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) {
    throw std::runtime_error("Paged scale/side cache must be float32, float16, uint8, or float8e4m3fn: " + input_name);
  }
  if (output_name.empty()) {
    throw std::runtime_error(
        "Paged scale cache requires a present binding aliased to its past buffer: " + input_name);
  }
  if (!metadata.HasOutput(output_name)) {
    throw std::runtime_error("Paged scale cache output was not found: " + output_name);
  }
  if (metadata.GetOutputDataType(output_name) != dtype) {
    throw std::runtime_error(
        "Paged scale cache output type must match its input: " + output_name);
  }
  if (!StateShapesCompatible(metadata.GetOutputShape(output_name), shape)) {
    throw std::runtime_error(
        "Paged scale cache output shape must match its input: " + output_name);
  }
  return {dtype, trailing_extent, shape.size() == 4};
}

size_t BytesPerBlock(const std::shared_ptr<Model>& model, int layer_id) {
  const auto& decoder = model->config_->model.decoder;
  const auto key_name = ComposeKeyValueName(decoder.inputs.past_key_names, layer_id);
  const auto value_name = ComposeKeyValueName(decoder.inputs.past_value_names, layer_id);
  const auto side_types = LayerCacheTypes(model, layer_id);
  const size_t key_width = CacheHeadSize(model, key_name);
  const size_t value_width = CacheHeadSize(model, value_name);
  const size_t block_heads = CheckedMultiply(
      static_cast<size_t>(model->config_->engine.dynamic_batching->block_size),
      static_cast<size_t>(decoder.num_key_value_heads), "Paged cache block heads");
  const size_t key_bytes = CheckedMultiply(
      CheckedMultiply(block_heads, key_width, "Paged key cache bytes"),
      Ort::SizeOf(side_types.key_dtype), "Paged key cache bytes");
  const size_t value_bytes = CheckedMultiply(
      CheckedMultiply(block_heads, value_width, "Paged value cache bytes"),
      Ort::SizeOf(side_types.value_dtype), "Paged value cache bytes");
  if (value_bytes > std::numeric_limits<size_t>::max() - key_bytes) {
    throw std::overflow_error("Paged cache bytes per block overflow size_t");
  }
  size_t bytes = key_bytes + value_bytes;

  ValidateScalePairing(decoder.inputs.past_key_scale_names, decoder.outputs.present_key_scale_names, kScaleSideLabels[0]);
  ValidateScalePairing(decoder.inputs.past_value_scale_names, decoder.outputs.present_value_scale_names, kScaleSideLabels[1]);
  for (bool is_key : {true, false}) {
    const auto binding = ResolvePagedKeyValueSideBinding(decoder, model->session_info_, layer_id, is_key);
    if (!binding.present) continue;
    const auto info = ScaleCacheInfo(model, binding.input_name, binding.output_name,
                                     binding.is_auto_side || decoder.kv_cache.has_value());
    const auto scale_bytes = CheckedMultiply(
        CheckedMultiply(block_heads, static_cast<size_t>(info.trailing_extent), "Paged side bytes"),
        Ort::SizeOf(info.dtype), "Paged side bytes");
    if (scale_bytes > std::numeric_limits<size_t>::max() - bytes) {
      throw std::overflow_error("Paged cache and side bytes overflow size_t");
    }
    bytes += scale_bytes;
  }
  return bytes;
}

// Blocks per layer for the layers that keep the whole sequence. The windowed layers are budgeted
// separately and their (small, fixed) cost is taken off the top, so freeing them up is what lets
// the full-attention layers hold more of the sequence in the same memory.
size_t ComputeNumBlocks(std::shared_ptr<Model> model,
                        size_t full_bytes_per_block,
                        size_t windowed_bytes,
                        size_t auxiliary_bytes_per_block,
                        size_t auxiliary_reserved_memory_bytes) {
  if (model->config_->engine.dynamic_batching->num_blocks.has_value()) {
    return ResolveConfiguredPagedBlockCount(
        *model->config_->engine.dynamic_batching->num_blocks,
        full_bytes_per_block,
        auxiliary_bytes_per_block,
        auxiliary_reserved_memory_bytes);
  }

  size_t free_bytes, total_bytes;
  model->p_device_kvcache_->GetAvailableMemory(free_bytes, total_bytes);
  const size_t physical_free_bytes = free_bytes;
  const auto& batching = *model->config_->engine.dynamic_batching;
  if (batching.device_memory_budget_bytes) {
    if (!model->device_memory_budget_initial_free_bytes_) {
      throw std::runtime_error("device_memory_budget_bytes must be configured before loading the model.");
    }
    free_bytes = DeviceMemoryBudgetAvailableBytes(
        *batching.device_memory_budget_bytes,
        *model->device_memory_budget_initial_free_bytes_, free_bytes,
        batching.device_memory_headroom_bytes);
  }

  if (auxiliary_reserved_memory_bytes > std::numeric_limits<size_t>::max() - windowed_bytes) {
    throw std::overflow_error("Combined paged cache reserved memory overflows size_t");
  }

  const size_t cache_budget = batching.device_memory_budget_bytes
                                  ? free_bytes
                                  : PagedCacheMemoryBudget(free_bytes, *batching.gpu_utilization_factor);
  const size_t blocks = ComputePagedBlockCapacityFromBudget(
      cache_budget,
      windowed_bytes + auxiliary_reserved_memory_bytes,
      full_bytes_per_block,
      auxiliary_bytes_per_block);
  if (batching.device_memory_budget_bytes && g_log.enabled) {
    Log("engine_cache",
        "Device memory budget: bytes=%llu, initial_free=%zu, physical_free=%zu, "
        "headroom=%llu, sizing_available=%zu, reserved=%zu, target_blocks=%zu",
        static_cast<unsigned long long>(*batching.device_memory_budget_bytes),
        *model->device_memory_budget_initial_free_bytes_, physical_free_bytes,
        static_cast<unsigned long long>(*batching.device_memory_headroom_bytes), free_bytes,
        windowed_bytes + auxiliary_reserved_memory_bytes, blocks);
  }
  return blocks;
}

size_t UsedSlots(const std::vector<std::shared_ptr<Block>>& blocks) {
  return std::accumulate(blocks.begin(), blocks.end(), size_t{0},
                         [](size_t sum, const std::shared_ptr<Block>& block) {
                           return sum + block->Size();
                         });
}

// Once the pending step completes, every token currently in the sequence has a KV slot.
size_t RequiredSlots(const std::shared_ptr<Request>& request) {
  return static_cast<size_t>(request->CurrentSequenceLength());
}

}  // namespace

size_t PagedCacheMemoryBudget(size_t available_memory_bytes, float gpu_utilization_factor) {
  constexpr float memory_fragmentation_factor = 0.9f;
  return static_cast<size_t>(
      available_memory_bytes * memory_fragmentation_factor * gpu_utilization_factor);
}

size_t DeviceMemoryBudgetAvailableBytes(uint64_t budget_bytes,
                                        size_t initial_free_bytes,
                                        size_t available_memory_bytes,
                                        std::optional<uint64_t> headroom_bytes) {
  if (!headroom_bytes) {
    throw std::runtime_error("device_memory_budget_bytes requires an explicit device_memory_headroom_bytes allowance.");
  }
  const size_t startup_bytes = initial_free_bytes > available_memory_bytes
                                   ? initial_free_bytes - available_memory_bytes
                                   : 0;
  if (startup_bytes >= budget_bytes) {
    throw std::runtime_error(
        "engine.dynamic_batching.device_memory_budget_bytes is too small "
        "for the model and allocated Engine state.");
  }
  const auto remaining = std::min<uint64_t>(budget_bytes - startup_bytes, available_memory_bytes);
  if (*headroom_bytes >= remaining) {
    throw std::runtime_error("device_memory_budget_bytes is too small after reserving device_memory_headroom_bytes.");
  }
  return static_cast<size_t>(remaining - *headroom_bytes);
}

size_t ComputePagedBlockCapacityFromBytes(size_t available_memory_bytes,
                                          float gpu_utilization_factor,
                                          size_t reserved_memory_bytes,
                                          size_t primary_bytes_per_block,
                                          size_t auxiliary_bytes_per_block) {
  return ComputePagedBlockCapacityFromBudget(
      PagedCacheMemoryBudget(available_memory_bytes, gpu_utilization_factor),
      reserved_memory_bytes, primary_bytes_per_block, auxiliary_bytes_per_block);
}

size_t ComputePagedBlockCapacityFromBudget(size_t budget_bytes,
                                           size_t reserved_memory_bytes,
                                           size_t primary_bytes_per_block,
                                           size_t auxiliary_bytes_per_block) {
  if (primary_bytes_per_block == 0) {
    throw std::invalid_argument("Paged cache bytes per block must be greater than zero");
  }
  if (budget_bytes <= reserved_memory_bytes) {
    throw std::runtime_error("The key-value cache budget is too small to hold the reserved decoder state.");
  }
  if (auxiliary_bytes_per_block >
      std::numeric_limits<size_t>::max() - primary_bytes_per_block) {
    throw std::overflow_error("Combined paged cache bytes per block overflow size_t");
  }
  return (budget_bytes - reserved_memory_bytes) /
         (primary_bytes_per_block + auxiliary_bytes_per_block);
}

size_t ResolveConfiguredPagedBlockCount(size_t configured_num_blocks,
                                        size_t primary_bytes_per_block,
                                        size_t auxiliary_bytes_per_block,
                                        size_t auxiliary_reserved_memory_bytes) {
  if (primary_bytes_per_block == 0) {
    throw std::invalid_argument(
        "Paged cache primary bytes per block must be greater than zero");
  }
  if (auxiliary_bytes_per_block == 0 && auxiliary_reserved_memory_bytes == 0) {
    return configured_num_blocks;
  }
  if (configured_num_blocks >
      std::numeric_limits<size_t>::max() / primary_bytes_per_block) {
    throw std::runtime_error(
        "engine.dynamic_batching.num_blocks is too large for the paged key-value cache.");
  }
  const size_t budget = configured_num_blocks * primary_bytes_per_block;
  if (budget <= auxiliary_reserved_memory_bytes) {
    throw std::runtime_error(
        "engine.dynamic_batching.num_blocks is too small to hold the reserved auxiliary cache.");
  }
  if (auxiliary_bytes_per_block >
      std::numeric_limits<size_t>::max() - primary_bytes_per_block) {
    throw std::runtime_error("Combined paged cache bytes per block overflow size_t.");
  }
  const size_t blocks =
      (budget - auxiliary_reserved_memory_bytes) /
      (primary_bytes_per_block + auxiliary_bytes_per_block);
  if (blocks == 0) {
    throw std::runtime_error(
        "engine.dynamic_batching.num_blocks is too small to hold both the target and the "
        "auxiliary key-value caches.");
  }
  return blocks;
}

size_t PagedKeyValueCacheBytesPerBlock(const std::shared_ptr<Model>& model) {
  const auto paged_group = ResolvePagedKeyValueGroup(model->config_->model.decoder);
  ValidateScaleBindings(model->config_->model.decoder, paged_group);
  const auto windowed = WindowedLayers(model, paged_group);
  size_t bytes = 0;
  for (const int layer_id : paged_group.layer_ids) {
    if (windowed.count(layer_id) != 0) {
      continue;
    }
    const auto layer_bytes = BytesPerBlock(model, layer_id);
    if (layer_bytes > std::numeric_limits<size_t>::max() - bytes) {
      throw std::overflow_error("Full-attention paged cache bytes overflow size_t");
    }
    bytes += layer_bytes;
  }
  return bytes;
}

size_t PagedWindowPrefixCheckpointBytes(const std::shared_ptr<Model>& model) {
  const auto& decoder = model->config_->model.decoder;
  const auto windowed = WindowedLayers(model, ResolvePagedKeyValueGroup(decoder));
  if (windowed.empty()) return 0;
  const auto chunk_size = model->config_->search.chunk_size.value_or(0);
  if (chunk_size == 0) {
    throw std::runtime_error("Window prefix snapshots require chunked prefill.");
  }
  const size_t ring_blocks = WindowRingBlocks(
      chunk_size, static_cast<size_t>(decoder.sliding_window->window_size),
      model->config_->engine.dynamic_batching->block_size);
  size_t bytes = 0;
  for (const int layer : windowed) {
    const size_t layer_bytes = CheckedMultiply(
        ring_blocks, BytesPerBlock(model, layer), "Window prefix snapshot");
    if (layer_bytes > std::numeric_limits<size_t>::max() - bytes) {
      throw std::overflow_error("Window prefix snapshot overflows size_t");
    }
    bytes += layer_bytes;
  }
  return bytes;
}

size_t PagedCacheCaptureBlockTableBytes(const std::shared_ptr<Model>& model) {
  const auto& batching = *model->config_->engine.dynamic_batching;
  const auto& decoder = model->config_->model.decoder;
  if (!batching.device_memory_budget_bytes || !IsGraphCaptureEnabled(decoder.session_options)) {
    return 0;
  }
  const size_t context_length = static_cast<size_t>(model->config_->model.context_length);
  const size_t columns = std::max(size_t{1}, context_length / batching.block_size +
                                                 (context_length % batching.block_size != 0));
  size_t table_bytes = CheckedMultiply(batching.max_batch_size, columns, "Capture block-table allocation");
  table_bytes = CheckedMultiply(table_bytes, sizeof(int32_t), "Capture block-table allocation");
  if (!WindowedLayers(model, ResolvePagedKeyValueGroup(decoder)).empty()) {
    table_bytes = CheckedMultiply(table_bytes, 2, "Capture block-table allocation");
  }
  return table_bytes;
}

bool ResolvePrefixCachingEnabled(const std::shared_ptr<Model>& model,
                                 size_t auxiliary_bytes_per_block) {
  const auto& batching = *model->config_->engine.dynamic_batching;
  if (!IsPrefixCachingRequested(*model->config_)) {
    return false;
  }
  if (auxiliary_bytes_per_block != 0 &&
      (batching.dflash2_max_snapshots == 0 ||
       (batching.max_snapshots && *batching.max_snapshots == 0) ||
       (batching.snapshot_cache.Configured() && !batching.snapshot_cache.Enabled()))) return false;

  const auto paged_group =
      ResolvePagedKeyValueGroup(model->config_->model.decoder);
  const auto windowed = WindowedLayers(model, paged_group);
  const auto drafter = BlockDrafter::DescribeCache(*model->config_);
  const char* unsupported_layout = drafter.unsupported_prefix_reason;
  if (!unsupported_layout && auxiliary_bytes_per_block != 0 &&
      !SupportsTargetMappedPrefix(*model->config_, drafter)) {
    unsupported_layout =
        "Prefix caching does not yet support an auxiliary cache that mirrors target blocks.";
  }
  if (!unsupported_layout && !windowed.empty()) {
    if (auxiliary_bytes_per_block == 0) return false;
    if (!batching.snapshot_cache.Configured() || !batching.snapshot_cache.Enabled()) {
      throw std::runtime_error(
          "Sliding-window DFlash prefix caching requires an explicit snapshot_cache byte budget.");
    }
  }
  if (!unsupported_layout) {
    return true;
  }
  if (batching.prefix_caching.has_value()) {
    throw std::runtime_error(unsupported_layout);
  }
  return false;
}

PagedKeyValueCache::PagedKeyValueCache(std::shared_ptr<Model> model,
                                       size_t auxiliary_bytes_per_block,
                                       size_t auxiliary_reserved_memory_bytes,
                                       bool requires_prefix_checkpoint,
                                       size_t max_prefix_checkpoints)
    : model_(model) {
  const auto& decoder = model->config_->model.decoder;
  window_block_table_required_ =
      !decoder.inputs.block_table_windowed.empty() &&
      model->session_info_.HasInput(decoder.inputs.block_table_windowed);
  const size_t block_size = model->config_->engine.dynamic_batching->block_size;
  const size_t max_batch_size = model->config_->engine.dynamic_batching->max_batch_size;
  const auto paged_group = ResolvePagedKeyValueGroup(decoder);
  ValidateScaleBindings(decoder, paged_group);
  for (const int layer_id : paged_group.layer_ids) {
    (void)LayerCacheTypes(model_, layer_id);
  }
  const bool prefix_caching_enabled =
      ResolvePrefixCachingEnabled(model, auxiliary_bytes_per_block);

  const auto windowed = WindowedLayers(model, paged_group);
  size_t num_window_blocks = 0;
  if (!windowed.empty()) {
    window_size_ = static_cast<size_t>(decoder.sliding_window->window_size);

    // A step covers positions [past, past + scheduled) and each of those queries reaches back
    // window_size positions, so the ring has to hold scheduled + window_size - 1 positions at
    // once. `scheduled` is bounded by the prefill chunk size, which therefore has to be set: an
    // unchunked prefill would need a ring as long as the prompt and there would be nothing to save.
    const auto& chunk_size = model->config_->search.chunk_size;
    if (!chunk_size.has_value() || *chunk_size == 0) {
      throw std::runtime_error(
          "This model holds its sliding-window layers in a ring of blocks, which only works if the "
          "prefill is chunked. Set search.chunk_size in genai_config.json.");
    }

    window_live_span_ = WindowLiveSpan(*chunk_size, window_size_);
    window_ring_blocks_ = WindowRingBlocks(*chunk_size, window_size_, block_size);
    num_window_blocks = CheckedMultiply(window_ring_blocks_, max_batch_size,
                                        "Windowed paged cache block count");
  }

  const size_t num_full_layers = paged_group.layer_ids.size() - windowed.size();
  if (num_full_layers == 0) {
    throw std::runtime_error("A paged model needs at least one layer that keeps the whole sequence.");
  }
  size_t windowed_bytes = 0;
  for (const int layer_id : windowed) {
    const auto layer_bytes = CheckedMultiply(num_window_blocks, BytesPerBlock(model, layer_id),
                                             "Windowed paged cache allocation");
    if (layer_bytes > std::numeric_limits<size_t>::max() - windowed_bytes) {
      throw std::overflow_error("Windowed paged cache allocation overflows size_t");
    }
    windowed_bytes += layer_bytes;
  }
  const size_t table_bytes = PagedCacheCaptureBlockTableBytes(model);
  if (table_bytes > std::numeric_limits<size_t>::max() - windowed_bytes) {
    throw std::overflow_error("Paged cache reserved memory overflows size_t");
  }
  const size_t reserved_bytes = windowed_bytes + table_bytes;
  const auto num_blocks = ComputeNumBlocks(model_, PagedKeyValueCacheBytesPerBlock(model),
                                           reserved_bytes,
                                           auxiliary_bytes_per_block,
                                           auxiliary_reserved_memory_bytes);
  if (model->config_->engine.dynamic_batching->device_memory_budget_bytes && num_blocks == 0) {
    throw std::runtime_error(
        "engine.dynamic_batching.device_memory_budget_bytes is too small "
        "to hold a cache block after Engine reservations.");
  }

  auto& allocator = model->p_device_kvcache_->GetAllocator();
  const auto elastic_policy =
      ElasticKvMoeCoordinator::ResolveConfigPolicy(model->config_->model.decoder.session_options.config_entries);
  if (elastic_policy.reclaim_required &&
      model->p_device_kvcache_->GetType() == DeviceType::CUDA &&
      !model->p_device_kvcache_->HasElasticMoeReclaimApi()) {
    throw std::runtime_error(
        "Elastic MoE offload is required (session.moe.offload.elastic_reclaim_bytes > 0), "
        "but OrtCudaMoeSetDeviceElasticReclaimBytes is unavailable in the loaded CUDA execution provider.");
  }
  const size_t vmm_gran = model->p_device_kvcache_->GetVmmGranularity();
  initial_vmm_blocks_ = ElasticKvMoeCoordinator::InitialBlocksFromEnv(num_blocks);
  vmm_enabled_ =
      elastic_policy.vmm_enabled &&
      !model->config_->engine.dynamic_batching->device_memory_budget_bytes &&
      model->p_device_kvcache_->GetType() == DeviceType::CUDA &&
      vmm_gran > 0 &&
      num_blocks > initial_vmm_blocks_;
  const bool session_needs_drafter =
      !model->config_->model.dflash2.filename.empty() &&
      model->config_->model.dflash2.num_draft_tokens > 0 &&
      model->config_->speculative.max_draft_tokens > 0;
  if (vmm_enabled_) {
    mapped_vmm_blocks_ = initial_vmm_blocks_;
    vmm_tensors_.reserve(num_full_layers * 2);
  }
  const auto create_payload = [&](const std::vector<int64_t>& shape,
                                  ONNXTensorElementDataType elem_dtype,
                                  bool use_vmm,
                                  std::unique_ptr<void, Ort::AllocatorDeleter>& storage) {
    if (use_vmm && vmm_enabled_) {
      size_t bytes = Ort::SizeOf(elem_dtype);
      for (const auto dimension : shape) {
        bytes = CheckedMultiply(bytes, static_cast<size_t>(dimension), "VMM paged cache allocation");
      }
      const size_t blocks_dim = static_cast<size_t>(shape.front());
      const size_t per_block = bytes / blocks_dim;
      vmm_tensors_.emplace_back(model->p_device_kvcache_, blocks_dim, per_block, initial_vmm_blocks_);
      return OrtValue::CreateTensor(allocator.GetInfo(), vmm_tensors_.back().Ptr(), bytes, shape, elem_dtype);
    }
    if (!allocator.Reserve) {
      if (model->config_->engine.dynamic_batching->device_memory_budget_bytes) {
        throw std::runtime_error("device_memory_budget_bytes requires allocator Reserve support.");
      }
      return OrtValue::CreateTensor(allocator, shape, elem_dtype);
    }
    size_t bytes = Ort::SizeOf(elem_dtype);
    for (const auto dimension : shape) {
      bytes = CheckedMultiply(bytes, static_cast<size_t>(dimension), "Paged cache allocation");
    }
    if (bytes == 0) {
      return OrtValue::CreateTensor(allocator, shape, elem_dtype);
    }
    storage.reset(allocator.Reserve(&allocator, bytes));
    if (!storage) throw std::bad_alloc();
    return OrtValue::CreateTensor(allocator.GetInfo(), storage.get(), bytes, shape, elem_dtype);
  };
  for (const int layer_id : paged_group.layer_ids) {
    const bool is_windowed_layer = windowed.count(layer_id) != 0;
    const auto blocks = is_windowed_layer ? num_window_blocks : num_blocks;
    const auto key_name = ComposeKeyValueName(decoder.inputs.past_key_names, layer_id);
    const auto value_name = ComposeKeyValueName(decoder.inputs.past_value_names, layer_id);
    const auto side_types = LayerCacheTypes(model_, layer_id);
    const std::vector<int64_t> key_shape_per_layer{static_cast<int64_t>(blocks),
                                                   static_cast<int64_t>(block_size),
                                                   static_cast<int64_t>(decoder.num_key_value_heads),
                                                   static_cast<int64_t>(CacheHeadSize(model, key_name))};
    auto value_shape_per_layer = key_shape_per_layer;
    value_shape_per_layer.back() = static_cast<int64_t>(CacheHeadSize(model, value_name));
    std::unique_ptr<void, Ort::AllocatorDeleter> key_storage(nullptr, Ort::AllocatorDeleter(&allocator));
    std::unique_ptr<void, Ort::AllocatorDeleter> value_storage(nullptr, Ort::AllocatorDeleter(&allocator));
    auto key_cache = create_payload(key_shape_per_layer, side_types.key_dtype, !is_windowed_layer, key_storage);
    auto value_cache = create_payload(value_shape_per_layer, side_types.value_dtype, !is_windowed_layer, value_storage);
    if (windowed.count(layer_id) != 0) window_cache_indices_.push_back(cache_.size());
    cache_.push_back(LayerCache{
        std::move(key_storage),
        std::move(value_storage),
        std::move(key_cache),
        std::move(value_cache),
        key_name,
        value_name,
        ComposeKeyValueName(decoder.outputs.present_key_names, layer_id),
        ComposeKeyValueName(decoder.outputs.present_value_names, layer_id)});
    for (bool is_key : {true, false}) {
      const auto binding = ResolvePagedKeyValueSideBinding(decoder, model_->session_info_, layer_id, is_key);
      if (!binding.present) {
        continue;
      }
      const auto& input_name = binding.input_name;
      const auto& output_name = binding.output_name;
      const auto scale_info = ScaleCacheInfo(model, input_name, output_name,
                                             binding.is_auto_side || decoder.kv_cache.has_value());
      std::vector<int64_t> scale_shape{static_cast<int64_t>(blocks),
                                       static_cast<int64_t>(block_size),
                                       static_cast<int64_t>(decoder.num_key_value_heads)};
      if (scale_info.rank4) {
        scale_shape.push_back(scale_info.trailing_extent);
      }
      const auto declared_shape = model->session_info_.GetInputShape(input_name);
      if (declared_shape[0] >= 0 && declared_shape[0] != static_cast<int64_t>(blocks)) {
        throw std::runtime_error("Paged scale cache block count does not match allocation: " + input_name);
      }
      size_t scale_bytes = Ort::SizeOf(scale_info.dtype);
      for (const auto dimension : scale_shape) {
        scale_bytes = CheckedMultiply(scale_bytes, static_cast<size_t>(dimension), "Paged scale cache allocation");
      }
      std::unique_ptr<void, Ort::AllocatorDeleter> storage(
          allocator.Reserve ? allocator.Reserve(&allocator, scale_bytes) : allocator.Alloc(scale_bytes),
          Ort::AllocatorDeleter(&allocator));
      if (!storage && scale_bytes != 0) {
        throw std::bad_alloc();
      }
      auto scale_value = OrtValue::CreateTensor(allocator.GetInfo(), storage.get(), scale_bytes, scale_shape, scale_info.dtype);
      ByteWrapTensor(*model->p_device_kvcache_, *scale_value).Zero();
      if (windowed.count(layer_id) != 0) window_scale_indices_.push_back(scale_cache_.size());
      scale_cache_.push_back({std::move(storage), std::move(scale_value), input_name, output_name});
    }
  }
  block_pool_ = std::make_unique<BlockPool>(block_size, num_blocks);
  PrefixCacheOptions prefix_options;
  prefix_options.enabled = prefix_caching_enabled;
  prefix_options.max_blocks = num_blocks;
  prefix_options.requires_checkpoint = requires_prefix_checkpoint;
  prefix_options.max_checkpoints = max_prefix_checkpoints;
  prefix_options.requires_draft_checkpoint = prefix_caching_enabled && auxiliary_bytes_per_block != 0;
  prefix_options.requires_window_checkpoint = prefix_options.requires_draft_checkpoint && Windowed();
  prefix_cache_ =
      std::make_unique<PrefixCache>(*block_pool_, prefix_options);
  if (Windowed()) {
    window_block_pool_ = std::make_unique<BlockPool>(block_size, num_window_blocks);
  }

  max_batch_size_ = max_batch_size;
  block_table_index_ = std::make_unique<RequestIndex>(max_batch_size_);
  graph_capture_ = IsGraphCaptureEnabled(decoder.session_options);
  if (model->RequestedPagedHostViews()) {
    const auto dynamic_cache_axis = [&](const std::string& input, const std::string& output) {
      const auto input_shape = model->session_info_.GetInputShape(input);
      const auto output_shape = model->session_info_.GetOutputShape(output);
      return input_shape.size() == 4 && input_shape[0] < 0 &&
             input_shape == output_shape &&
             model->session_info_.GetInputDataType(input) == model->session_info_.GetOutputDataType(output);
    };
    std::string fallback_reason;
    if (model->p_device_kvcache_->GetType() != DeviceType::CPU) {
      fallback_reason = "KV cache is not allocated on CPU";
    } else if (!model->HasCertifiedPagedHostViews()) {
      fallback_reason = !model->PagedHostViewFallbackReason().empty()
                            ? model->PagedHostViewFallbackReason()
                            : "decoder graph was not certified for isolated paged KV bindings";
    } else if (graph_capture_) {
      fallback_reason = "graph capture is enabled";
    } else if (window_block_table_required_ || Windowed()) {
      fallback_reason = "windowed KV cache is enabled";
    } else if (prefix_caching_enabled) {
      fallback_reason = "prefix caching is enabled";
    } else if (!scale_cache_.empty()) {
      fallback_reason = "dynamic scale cache bindings are present";
    } else if (!std::all_of(cache_.begin(), cache_.end(), [&](const LayerCache& layer) {
                 return dynamic_cache_axis(layer.key_cache_name, layer.key_cache_output_name) &&
                        dynamic_cache_axis(layer.value_cache_name, layer.value_cache_output_name);
               })) {
      fallback_reason = "KV cache tensors do not have matching 4D shapes with a dynamic block axis and matching dtype";
    }
    use_host_payload_views_ = fallback_reason.empty();
    if (use_host_payload_views_) {
      host_view_mode_ = model->RequestedPagedHostViewMode();
    } else if (g_log.enabled && g_log.warning) {
      Log("warning", "ORTGENAI_MLX_PAGED_HOST_VIEWS is not supported by this engine (" +
                         fallback_reason + "); using full paged KV bindings.");
    }
  }
  if (graph_capture_) {
    max_block_table_rows_ = max_batch_size_;
    // A sequence can never need more blocks than the model's context window, and it can never use
    // more than the pool holds. The buffer is allocated once at that ceiling; individual steps view
    // a smaller [rows, columns] window of it.
    max_block_table_columns_ = std::min<size_t>(
        (static_cast<size_t>(model->config_->model.context_length) + block_size - 1) / block_size,
        num_blocks);
    max_block_table_columns_ = std::max<size_t>(max_block_table_columns_, 1);
    block_tables_tensor_ = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
    block_tables_tensor_->CreateTensor(
        std::vector<int64_t>{static_cast<int64_t>(max_block_table_rows_),
                             static_cast<int64_t>(max_block_table_columns_)},
        /*make_static=*/true);
    if (Windowed()) {
      // Same shape as the full table: the operator indexes both with the token's true position,
      // only the ids repeat, so the two tables also share a capture bucket.
      window_block_tables_tensor_ = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
      window_block_tables_tensor_->CreateTensor(
          std::vector<int64_t>{static_cast<int64_t>(max_block_table_rows_),
                               static_cast<int64_t>(max_block_table_columns_)},
          /*make_static=*/true);
    }
  }
  if (vmm_enabled_) {
    elastic_coordinator_ = ElasticKvMoeCoordinator::ForDevice(model->p_device_kvcache_);
    elastic_coordinator_->RegisterPool(this, elastic_policy.reclaim_required, model.get(), session_needs_drafter);
    block_pool_->SetHighWaterObserver([this](size_t high_water) {
      OnHighWaterBlocksChanged(high_water);
    });
  }
}

PagedKeyValueCache::~PagedKeyValueCache() {
  if (block_pool_) {
    block_pool_->SetHighWaterObserver({});
  }
  // Release mapped physical VMM pages before notifying the coordinator so reclaimed MoE slabs
  // see the freed VRAM immediately when re-expanding. Pages the driver refuses to unmap stay counted.
  uint64_t abandoned_bytes = 0;
  for (auto& tensor : vmm_tensors_) {
    abandoned_bytes += tensor.ReleaseOrAbandon();
  }
  vmm_tensors_.clear();
  if (elastic_coordinator_) {
    elastic_coordinator_->UnregisterPool(this, abandoned_bytes);
  }
}

void PagedKeyValueCache::EnsureVmmBlocksMapped(size_t end_block) {
  if (!vmm_enabled_ || vmm_tensors_.empty()) return;
  end_block = std::min(end_block, block_pool_->Capacity());
  if (vmm_unhealthy_) {
    throw std::runtime_error(
        "The VMM paged KV cache could not restore its page accounting after an earlier failure and cannot grow.");
  }
  if (end_block <= mapped_vmm_blocks_) return;
  constexpr size_t kStep = ElasticKvMoeCoordinator::kGrowStepBlocks;
  const size_t rounded_blocks = std::min(
      block_pool_->Capacity(),
      std::max(initial_vmm_blocks_, ((end_block + kStep - 1) / kStep) * kStep));
  // Hold the device-wide lease across reclaim, mapping, and rollback so no other pool on this device
  // can consume the VRAM this growth reclaimed or observe a partially mapped tail.
  std::unique_lock<std::recursive_mutex> lease;
  if (elastic_coordinator_) {
    lease = elastic_coordinator_->AcquireReclaimLease();
  }
  if (TryMapVmmBlocks(rounded_blocks)) return;
  // Rounding only amortizes future growth; retry with exactly the pages this step touches.
  if (end_block < rounded_blocks && TryMapVmmBlocks(end_block)) return;
  throw StepCapacityDeferredError(
      "Not enough device memory to map the paged KV cache pages this step needs; the step was deferred.");
}

bool PagedKeyValueCache::TryMapVmmBlocks(size_t target_blocks) {
  if (target_blocks <= mapped_vmm_blocks_) return true;
  size_t delta_bytes = 0;
  for (const auto& vt : vmm_tensors_) {
    delta_bytes += vt.BytesNeededToMapBlocks(target_blocks);
  }
  if (elastic_coordinator_ && delta_bytes > 0) {
    elastic_coordinator_->BeforeMapBytes(delta_bytes, target_blocks, /*pinned=*/false, this);
  }
  const size_t prev_mapped = mapped_vmm_blocks_;
  try {
    for (auto& vt : vmm_tensors_) {
      vt.EnsureBlocksMapped(target_blocks);
    }
  } catch (const std::bad_alloc&) {
    RollbackVmmMapping(prev_mapped);
    return false;
  } catch (...) {
    RollbackVmmMapping(prev_mapped);
    throw;
  }
  mapped_vmm_blocks_ = target_blocks;
  if (mapped_vmm_blocks_ > initial_vmm_blocks_) {
    vmm_grown_since_empty_ = true;
  }
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, mapped_vmm_blocks_ > initial_vmm_blocks_);
  }
  return true;
}

void PagedKeyValueCache::RollbackVmmMapping(size_t keep_blocks) {
  bool synced = false;
  try {
    model_->p_device_kvcache_->Synchronize();
    synced = true;
  } catch (...) {
  }
  if (synced) {
    for (auto& vt : vmm_tensors_) {
      vt.ShrinkAboveBlocks(keep_blocks);
    }
  }
  const bool consistent =
      synced && std::all_of(vmm_tensors_.begin(), vmm_tensors_.end(),
                            [](const VmmPagedTensor& vt) { return vt.Healthy(); });
  if (!consistent) {
    // Pages above `keep_blocks` may still be mapped (and must not be freed while in-flight zeroing
    // can touch them), so keep reporting the pool as expanded and refuse to grow it again.
    vmm_unhealthy_ = true;
    if (elastic_coordinator_) {
      elastic_coordinator_->UpdatePoolExpanded(this, true);
    }
    throw std::runtime_error(
        synced ? "The driver refused to unmap paged KV cache pages while rolling back a failed growth."
               : "Device synchronization failed while rolling back a failed paged KV cache growth.");
  }
  if (elastic_coordinator_) {
    elastic_coordinator_->UpdatePoolExpanded(this, keep_blocks > initial_vmm_blocks_);
  }
}

void PagedKeyValueCache::OnHighWaterBlocksChanged(size_t high_water_blocks) noexcept {
  if (!vmm_enabled_ || vmm_tensors_.empty() || vmm_unhealthy_) return;
  // `high_water_blocks` is one past the highest block the pool still holds, including retained
  // prefix blocks, while mapped_vmm_blocks_ is how far pages were ever grown. Release only the tail
  // between them, rounded to the growth step so steady allocation does not remap page by page.
  constexpr size_t kStep = ElasticKvMoeCoordinator::kGrowStepBlocks;
  const size_t keep_blocks =
      high_water_blocks == 0
          ? initial_vmm_blocks_
          : std::max(initial_vmm_blocks_, ((high_water_blocks + kStep - 1) / kStep) * kStep);
  if (keep_blocks < mapped_vmm_blocks_) {
    bool synced = false;
    try {
      model_->p_device_kvcache_->Synchronize();
      synced = true;
    } catch (...) {
    }
    if (!synced) return;
    for (auto& vt : vmm_tensors_) {
      vt.ShrinkAboveBlocks(keep_blocks);
    }
    if (!std::all_of(vmm_tensors_.begin(), vmm_tensors_.end(),
                     [](const VmmPagedTensor& vt) { return vt.Healthy(); })) {
      // Pages the driver kept stay counted by their tensors; the next growth surfaces the failure.
      vmm_unhealthy_ = true;
      return;
    }
    mapped_vmm_blocks_ = keep_blocks;
    if (elastic_coordinator_) {
      elastic_coordinator_->UpdatePoolExpanded(this, mapped_vmm_blocks_ > initial_vmm_blocks_);
    }
  }
  if (high_water_blocks == 0 && vmm_grown_since_empty_) {
    vmm_grown_since_empty_ = false;
    if (elastic_coordinator_) {
      elastic_coordinator_->NotifyTargetPoolEmpty(this);
    }
  }
}

bool PagedKeyValueCache::CanAdd(std::shared_ptr<Request> request) const {
  if (block_pool_->AvailableBlocks() < block_pool_->BlocksNeeded(RequiredSlots(request))) {
    return false;
  }
  // The ring is a fixed cost per request, so admission is the only place it can fail.
  return !Windowed() || window_block_pool_->AvailableBlocks() >= window_ring_blocks_;
}

void PagedKeyValueCache::Add(std::shared_ptr<Request> request) {
  if (!CanAdd(request)) {
    throw std::runtime_error("Not enough free blocks available to serve the request.");
  }
  if (block_table_index_->Find(request.get()) ||
      block_table_index_->Size() >= block_table_index_->Capacity()) {
    throw std::logic_error(
        "Paged cache request index cannot admit this request.");
  }

  // Reserve the blocks the prompt will need, but leave their slots empty. The slots are marked
  // used in AppendTokens() once the tokens are actually written to the cache. Marking them here
  // too would count the prompt twice and force the pool to be sized at roughly twice the
  // capacity it can actually use.
  auto reserved_blocks = block_pool_->ReserveBlocks(RequiredSlots(request));

  // The ring, in contrast, is claimed in full up front. Its slots are written over and over as the
  // window slides, so there is nothing to grow later and no meaningful notion of a used slot.
  std::vector<std::shared_ptr<Block>> window_blocks;
  if (Windowed()) {
    window_blocks = window_block_pool_->AllocateBlocks(window_ring_blocks_ * window_block_pool_->BlockSize());
  }

  block_tables_.emplace_back(
      PagedCacheBlockTable{request.get(), 0, std::move(reserved_blocks), std::move(window_blocks)});
  if (!block_table_index_->Insert(
          request.get(), block_tables_.size() - 1)) {
    std::terminate();
  }
}

bool PagedKeyValueCache::CanAppendTokens(std::shared_ptr<Request> request) const {
  const auto block_table_it = std::find_if(block_tables_.begin(), block_tables_.end(),
                                           [&request](const PagedCacheBlockTable& block_table) {
                                             return block_table.request_id_ == request.get();
                                           });
  if (block_table_it == block_tables_.end()) {
    throw std::runtime_error("Given request is not found in the cache.");
  }

  const size_t required_slots = RequiredSlots(request);
  const size_t used_slots = block_table_it->committed_slots_;
  if (required_slots <= used_slots) {
    return true;
  }

  const size_t num_slots_available =
      block_table_it->blocks_.size() * block_pool_->BlockSize() - used_slots +
      block_pool_->AvailableBlocks() * block_pool_->BlockSize();

  return num_slots_available >= required_slots - used_slots;
}

void PagedKeyValueCache::AppendTokens(std::shared_ptr<Request> request) {
  if (!CanAppendTokens(request)) {
    throw std::runtime_error("Not enough free slots available to append tokens to the request.");
  }

  if (Windowed() && WindowLiveSpan(request->UnprocessedTokens().size(), window_size_) > window_live_span_) {
    // More tokens in one step than the ring was sized for, so the oldest positions this step still
    // has to attend to would be overwritten by the newest ones before they are read.
    throw std::runtime_error(
        "A step carries more tokens than the sliding-window ring can hold together with the window. "
        "Lower search.chunk_size, or rebuild the model with a larger one.");
  }

  const auto block_table_it = std::find_if(block_tables_.begin(), block_tables_.end(),
                                           [&request](const PagedCacheBlockTable& block_table) {
                                             return block_table.request_id_ == request.get();
                                           });
  assert(block_table_it != block_tables_.end());

  const size_t required_slots = RequiredSlots(request);
  const size_t used_slots = block_table_it->committed_slots_;
  assert(UsedSlots(block_table_it->blocks_) == used_slots);
  assert(used_slots == static_cast<size_t>(request->ProcessedSequenceLength()));
  if (required_slots <= used_slots) {
    return;
  }
  const size_t growth = required_slots - used_slots;
  const size_t committed_capacity =
      block_table_it->blocks_.size() * block_pool_->BlockSize();
  const size_t tail_capacity = committed_capacity - used_slots;
  const size_t new_slots = growth > tail_capacity ? growth - tail_capacity : 0;
  const size_t new_block_count = block_pool_->BlocksNeeded(new_slots);

  // Complete every fallible allocation before changing existing block occupancy.
  block_table_it->blocks_.reserve(
      block_table_it->blocks_.size() + new_block_count);
  auto allocated_blocks = block_pool_->AllocateBlocks(new_slots);
  if (vmm_enabled_) {
    // Back every block this step writes with physical pages before publishing any occupancy, so a
    // mapping failure leaves the request's block table exactly as it was.
    const size_t existing_count = block_table_it->blocks_.size();
    const size_t touched_count =
        std::min(existing_count + allocated_blocks.size(), block_pool_->BlocksNeeded(required_slots));
    size_t max_end = 0;
    for (size_t i = 0; i < touched_count; ++i) {
      const auto& block = i < existing_count ? block_table_it->blocks_[i] : allocated_blocks[i - existing_count];
      max_end = std::max(max_end, block->Id() + 1);
    }
    try {
      EnsureVmmBlocksMapped(max_end);
    } catch (...) {
      block_pool_->RollbackReservedBlocks(allocated_blocks);
      throw;
    }
  }

  size_t num_slots = growth - new_slots;
  size_t block_index = used_slots / block_pool_->BlockSize();
  while (num_slots > 0 && block_index < block_table_it->blocks_.size()) {
    auto& block = block_table_it->blocks_[block_index++];
    const size_t slots = std::min(num_slots, block->EmptySlots());
    block->AddSlots(slots);
    num_slots -= slots;
  }
  std::move(allocated_blocks.begin(), allocated_blocks.end(),
            std::back_inserter(block_table_it->blocks_));
  block_table_it->committed_slots_ = required_slots;
  ++block_table_it->mutation_generation_;
  block_pool_->RecordOccupancyMutation();
}

void PagedKeyValueCache::Remove(std::shared_ptr<Request> request) {
  ValidateRemove(request.get());
  RemoveValidated(request.get());
}

void PagedKeyValueCache::ValidateRemove(const void* request_id) const {
  const auto table = std::find_if(
      block_tables_.begin(), block_tables_.end(),
      [request_id](const PagedCacheBlockTable& candidate) {
        return candidate.RequestId() == request_id;
      });
  if (table == block_tables_.end()) {
    return;
  }

  block_pool_->ValidateFree(table->Blocks());
  if (window_block_pool_) {
    window_block_pool_->ValidateFree(table->WindowBlocks());
  }
}

void PagedKeyValueCache::RemoveValidated(const void* request_id) noexcept {
  const auto table = std::find_if(
      block_tables_.begin(), block_tables_.end(),
      [request_id](const PagedCacheBlockTable& candidate) {
        return candidate.RequestId() == request_id;
      });
  if (table == block_tables_.end()) {
    return;
  }

  if (!block_pool_->CanFreeValidated(table->Blocks()) ||
      (window_block_pool_ &&
       !window_block_pool_->CanFreeValidated(table->WindowBlocks()))) {
    std::terminate();
  }
  block_pool_->FreeValidated(table->Blocks());
  if (window_block_pool_) {
    window_block_pool_->FreeValidated(table->WindowBlocks());
  }
  table->blocks_.clear();
  table->window_blocks_.clear();
  if (table != block_tables_.end() - 1) {
    *table = std::move(block_tables_.back());
  }
  block_tables_.pop_back();
  RebuildBlockTableIndex();
}

bool PagedKeyValueCache::OwnsRequest(
    const void* request_id) const noexcept {
  const auto index = block_table_index_->Find(request_id);
  return index && *index < block_tables_.size() &&
         block_tables_[*index].request_id_ == request_id;
}

size_t PagedKeyValueCache::CommittedSlots(
    const void* request_id) const {
  const auto index = block_table_index_->Find(request_id);
  if (!index || *index >= block_tables_.size() ||
      block_tables_[*index].request_id_ != request_id) {
    throw StepPlanningConsistencyError(
        "A cache resident has no committed paged cache table.");
  }
  return block_tables_[*index].committed_slots_;
}

PagedCacheReservation PagedKeyValueCache::Reserve(std::span<const PagedCacheReservationRequest> requests) {
  RetainedBlockReclaimer reclaimer{*prefix_cache_};
  return PagedCacheReservation{*block_pool_, block_tables_, requests,
                               window_block_pool_.get(), window_ring_blocks_,
                               block_table_index_.get(), &reclaimer};
}

PrefixCacheMatch PagedKeyValueCache::MatchPrefix(
    std::span<const int32_t> tokens, size_t max_adoptable_tokens) {
  return prefix_cache_->Match(tokens, max_adoptable_tokens);
}

void PagedKeyValueCache::RecordPrefixAdoptions(
    const PagedCacheReservation& reservation) noexcept {
  for (const auto& delta : reservation.Deltas()) {
    if (delta.adopted_block_count == 0) {
      continue;
    }
    prefix_cache_->RecordAdoption(
        std::span<const std::shared_ptr<Block>>{
            reservation.AdoptedBlocks().data() +
                delta.adopted_block_offset,
            delta.adopted_block_count});
  }
}

void PagedKeyValueCache::RecordDeferredPrefixMatches(size_t count) noexcept {
  prefix_cache_->RecordDeferredMatches(count);
}

void PagedKeyValueCache::RecordPrefixPublicationRefusal() noexcept {
  prefix_cache_->RecordPublicationRefusal();
}

bool PagedKeyValueCache::PrefixCachingEnabled() const {
  return prefix_cache_->Enabled();
}

const PrefixCacheMetrics& PagedKeyValueCache::PrefixMetrics() const {
  return prefix_cache_->Metrics();
}

bool PagedKeyValueCache::CanSealCommittedBlocks(const void* request_id) const {
  if (!prefix_cache_->Enabled()) {
    return false;
  }
  const auto table_index = block_table_index_->Find(request_id);
  if (!table_index || *table_index >= block_tables_.size()) {
    return false;
  }
  const auto& table = block_tables_[*table_index];
  const auto block_size = block_pool_->BlockSize();
  return !table.sealing_stopped_ &&
         table.committed_slots_ / block_size > table.sealed_blocks_ &&
         (!RequiresPrefixCheckpoint() || table.committed_slots_ % block_size == 0);
}

void PagedKeyValueCache::SealCommittedBlocks(
    const void* request_id, std::span<const int32_t> tokens,
    std::shared_ptr<const FixedStatePrefixCheckpoint> checkpoint) {
  if (!prefix_cache_->Enabled()) {
    return;
  }
  if (RequiresPrefixCheckpoint()) {
    if (checkpoint) {
      const size_t token_count = checkpoint->TokenCount();
      SealCheckpointedPrefix(
          request_id, tokens, token_count, [checkpoint = std::move(checkpoint)] { return checkpoint; });
    }
    return;
  }
  const auto table_index = block_table_index_->Find(request_id);
  if (!table_index || *table_index >= block_tables_.size()) {
    return;
  }
  auto& table = block_tables_[*table_index];
  if (table.sealing_stopped_) {
    return;
  }
  const size_t block_size = block_pool_->BlockSize();
  const size_t full_blocks = table.committed_slots_ / block_size;
  if (full_blocks <= table.sealed_blocks_) {
    return;
  }
  if (tokens.size() < full_blocks * block_size) {
    throw std::runtime_error(
        "The request token mirror is shorter than its committed paged cache.");
  }

  auto parent = table.sealed_identity_;
  for (size_t index = table.sealed_blocks_; index < full_blocks; ++index) {
    auto registration = prefix_cache_->Register(
        table.blocks_[index],
        tokens.subspan(index * block_size, block_size),
        parent);
    if (!registration.identity) {
      table.sealing_stopped_ = registration.StopsSealing();
      break;
    }
    parent = std::move(registration.identity);
    table.sealed_blocks_ = index + 1;
    table.sealed_identity_ = parent;
  }
}

void PagedKeyValueCache::SealCheckpointedPrefix(
    const void* request_id, std::span<const int32_t> tokens, size_t token_count,
    const std::function<std::shared_ptr<const FixedStatePrefixCheckpoint>()>& capture_checkpoint) {
  if (!prefix_cache_->Enabled() || !RequiresPrefixCheckpoint() ||
      !CanSealPrefixCheckpoint(request_id, token_count, tokens)) {
    return;
  }
  auto& table = block_tables_[*block_table_index_->Find(request_id)];
  const size_t block_size = block_pool_->BlockSize();
  const size_t full_blocks = token_count / block_size;
  auto registration = prefix_cache_->RegisterCheckpointedPrefix(
      std::span<const std::shared_ptr<Block>>{table.blocks_}.subspan(
          table.sealed_blocks_, full_blocks - table.sealed_blocks_),
      tokens.subspan(table.sealed_blocks_ * block_size,
                     (full_blocks - table.sealed_blocks_) * block_size),
      table.sealed_identity_, capture_checkpoint);
  if (registration.identity) {
    table.sealed_blocks_ = full_blocks;
    table.sealed_identity_ = std::move(registration.identity);
  } else {
    // A duplicate checkpoint at this boundary is usable by a future request, but this request has
    // already computed a private physical history and may diverge before its next checkpoint. Keep
    // the whole private suffix retryable so the later endpoint can publish as its own exact
    // physical variant. True hash collisions remain permanently unreachable.
    table.sealing_stopped_ =
        registration.status == PrefixCacheRegistrationStatus::HashCollision;
  }
}

bool PagedKeyValueCache::CanSealPrefixCheckpoint(
    const void* request_id, size_t token_count,
    std::span<const int32_t> tokens) {
  const auto table_index = block_table_index_->Find(request_id);
  if (!table_index || *table_index >= block_tables_.size()) {
    return false;
  }
  auto& table = block_tables_[*table_index];
  const size_t block_size = block_pool_->BlockSize();
  if (table.sealing_stopped_ || token_count == 0 ||
      token_count != table.committed_slots_ || token_count % block_size != 0 ||
      table.sealed_blocks_ >= token_count / block_size) {
    return false;
  }
  if (tokens.size() < token_count) {
    throw std::runtime_error(
        "The request token mirror is shorter than its committed paged cache.");
  }
  const auto status = prefix_cache_->CheckCheckpointedPrefix(
      std::span<const std::shared_ptr<Block>>{table.blocks_}.subspan(
          table.sealed_blocks_, token_count / block_size - table.sealed_blocks_),
      tokens.subspan(table.sealed_blocks_ * block_size,
                     token_count - table.sealed_blocks_ * block_size),
      table.sealed_identity_);
  // A concurrent request may duplicate this checkpoint and then diverge before its next one.
  // Retain its private blocks and retry the entire suffix at that later boundary.
  table.sealing_stopped_ =
      status == PrefixCacheRegistrationStatus::HashCollision;
  return status == PrefixCacheRegistrationStatus::Indexed;
}

bool PagedKeyValueCache::CanAttachPrefixCheckpoint(
    const void* request_id, size_t token_count) const {
  const auto table_index = block_table_index_->Find(request_id);
  if (!table_index || *table_index >= block_tables_.size()) {
    return false;
  }
  const auto& table = block_tables_[*table_index];
  const size_t block_size = block_pool_->BlockSize();
  return token_count != 0 &&
         token_count == table.committed_slots_ &&
         token_count % block_size == 0 &&
         table.sealed_blocks_ == token_count / block_size &&
         prefix_cache_->CanAttachCheckpoint(table.sealed_identity_);
}

bool PagedKeyValueCache::AttachPrefixCheckpoint(
    const void* request_id,
    std::shared_ptr<const FixedStatePrefixCheckpoint> checkpoint) {
  if (!checkpoint ||
      !CanAttachPrefixCheckpoint(request_id, checkpoint->TokenCount())) {
    return false;
  }
  const auto table_index = block_table_index_->Find(request_id);
  return prefix_cache_->AttachCheckpoint(
      block_tables_[*table_index].sealed_identity_, std::move(checkpoint));
}

std::optional<DraftPrefixBoundary> PagedKeyValueCache::DraftBoundary(
    const void* request_id, size_t token_count) const {
  if (!prefix_cache_->Enabled() ||
      (!prefix_cache_->Options().requires_checkpoint &&
       !prefix_cache_->Options().requires_draft_checkpoint)) {
    return std::nullopt;
  }
  const auto table_index = block_table_index_->Find(request_id);
  if (!table_index || *table_index >= block_tables_.size()) {
    return std::nullopt;
  }
  const auto& table = block_tables_[*table_index];
  if (token_count == 0 || token_count != table.committed_slots_ ||
      token_count % block_pool_->BlockSize() != 0 ||
      table.sealed_blocks_ != token_count / block_pool_->BlockSize()) {
    return std::nullopt;
  }
  auto checkpoint = prefix_cache_->DraftBoundary(table.sealed_identity_, token_count);
  if (!checkpoint &&
      !prefix_cache_->CanAttachDraftCheckpoint(table.sealed_identity_, token_count)) {
    return std::nullopt;
  }
  return DraftPrefixBoundary{table.sealed_identity_, std::move(checkpoint)};
}

bool PagedKeyValueCache::AttachDraftCheckpoint(
    const DraftPrefixBoundary& boundary,
    std::shared_ptr<const Dflash2PrefixCheckpoint> checkpoint) {
  return prefix_cache_->AttachDraftCheckpoint(boundary.first, boundary.second, std::move(checkpoint));
}

void PagedKeyValueCache::DropUnleasedDraftCheckpoints() {
  prefix_cache_->DropUnleasedDraftCheckpoints();
}

std::span<const std::shared_ptr<Block>> PagedKeyValueCache::RequestBlocks(
    const void* request_id) const {
  const auto index = block_table_index_->Find(request_id);
  if (!index || *index >= block_tables_.size()) {
    throw std::logic_error("DFlash 2 target request has no committed block table.");
  }
  return block_tables_[*index].Blocks();
}

std::vector<std::unique_ptr<Tensor>> PagedKeyValueCache::WindowCacheViews() const {
  std::vector<std::unique_ptr<Tensor>> views;
  views.reserve(window_cache_indices_.size() * 2 + window_scale_indices_.size());
  const auto add = [&](OrtValue& value) {
    const size_t bytes = ByteWrapTensor(*model_->p_device_kvcache_, value).size();
    if (bytes > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::overflow_error("Window prefix tensor exceeds the snapshot shape range.");
    }
    auto view = std::make_unique<Tensor>(
        model_->p_device_kvcache_, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    view->ort_tensor_ = OrtValue::CreateTensor(
        model_->p_device_kvcache_->GetAllocator().GetInfo(),
        value.GetTensorMutableData<uint8_t>(), bytes,
        std::vector<int64_t>{static_cast<int64_t>(bytes)},
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    views.push_back(std::move(view));
  };
  for (const size_t index : window_cache_indices_) {
    add(*cache_[index].key_cache);
    add(*cache_[index].value_cache);
  }
  for (const size_t index : window_scale_indices_) add(*scale_cache_[index].value);
  return views;
}

std::shared_ptr<const PagedWindowPrefixCheckpoint> PagedKeyValueCache::CaptureWindowPrefix(
    const void* request_id, size_t token_count, bool preserve_existing) {
  if (!WindowPrefixSnapshotEnabled() || !prefix_snapshot_cache_) return nullptr;
  const auto index = block_table_index_->Find(request_id);
  if (!index || token_count == 0 || token_count % BlockSize() != 0 ||
      block_tables_[*index].CommittedSlots() != token_count) return nullptr;
  const auto& blocks = block_tables_[*index].WindowBlocks();
  if (blocks.size() != window_ring_blocks_) {
    throw std::logic_error("Window prefix capture has an invalid ring.");
  }
  auto views = WindowCacheViews();
  auto checkpoint = std::make_shared<PagedWindowPrefixCheckpoint>();
  checkpoint->token_count = token_count;
  checkpoint->ring_blocks = window_ring_blocks_;
  checkpoint->type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  for (const auto& view : views) {
    const size_t block_bytes = view->GetByteSpan().size() / window_block_pool_->Capacity();
    checkpoint->shapes.push_back(
        {static_cast<int64_t>(window_ring_blocks_ * block_bytes)});
  }
  const auto& batching = *model_->config_->engine.dynamic_batching;
  try {
    if (!prefix_snapshot_cache_->Allocate(
            checkpoint, model_->p_device_kvcache_, "paged-window",
            std::min(batching.dflash2_max_snapshots, batching.max_batch_size),
            preserve_existing)) return nullptr;
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(window_ring_blocks_);
    for (size_t layer = 0; layer < views.size(); ++layer) {
      const size_t block_bytes = views[layer]->GetByteSpan().size() / window_block_pool_->Capacity();
      for (size_t block = 0; block < blocks.size(); ++block) {
        ranges[block] = {block * block_bytes, blocks[block]->Id() * block_bytes, block_bytes};
      }
      checkpoint->Write(layer, *views[layer], ranges);
    }
    checkpoint->Flush();
    model_->p_device_kvcache_->Synchronize();
    return checkpoint;
  } catch (const std::system_error&) {
    model_->p_device_kvcache_->Synchronize();
    prefix_snapshot_cache_->Discard(*checkpoint);
    return nullptr;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
}

void PagedKeyValueCache::RestoreWindowPrefix(
    const void* request_id, const PrefixCacheMatch& match,
    const PagedCacheReservation& reservation) {
  if (!WindowPrefixSnapshotEnabled()) return;
  const auto& checkpoint = match.target_window_checkpoint;
  const auto& deltas = reservation.Deltas();
  const auto delta = std::find_if(deltas.begin(), deltas.end(),
                                  [request_id](const auto& item) { return item.request_id == request_id; });
  if (!checkpoint || checkpoint->state != PrefixSnapshotCache::State::Resident ||
      checkpoint->token_count != match.token_count ||
      checkpoint->ring_blocks != window_ring_blocks_ ||
      delta == deltas.end() || !delta->newly_admitted ||
      delta->reserved_window_block_count != window_ring_blocks_ ||
      checkpoint->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
    throw std::logic_error("Window prefix adoption has an incompatible checkpoint or reservation.");
  }
  auto views = WindowCacheViews();
  if (checkpoint->shapes.size() != views.size()) {
    throw std::logic_error("Window prefix checkpoint has incompatible cache tensors.");
  }
  for (size_t layer = 0; layer < views.size(); ++layer) {
    const size_t block_bytes = views[layer]->GetByteSpan().size() / window_block_pool_->Capacity();
    if (checkpoint->shapes[layer] !=
        std::vector<int64_t>{static_cast<int64_t>(window_ring_blocks_ * block_bytes)}) {
      throw std::logic_error("Window prefix checkpoint has incompatible cache geometry.");
    }
  }
  try {
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(window_ring_blocks_);
    for (size_t layer = 0; layer < views.size(); ++layer) {
      const size_t block_bytes = views[layer]->GetByteSpan().size() / window_block_pool_->Capacity();
      for (size_t block = 0; block < window_ring_blocks_; ++block) {
        const auto& destination =
            reservation.ReservedWindowBlocks()[delta->reserved_window_block_offset + block];
        ranges[block] = {block * block_bytes, destination->Id() * block_bytes, block_bytes};
      }
      checkpoint->Read(layer, *views[layer], ranges);
    }
    model_->p_device_kvcache_->Synchronize();
    prefix_snapshot_cache_->Touch(*checkpoint);
  } catch (const PrefixSnapshotReadError&) {
    // Fence partial transfers before the reservation releases its private window blocks.
    model_->p_device_kvcache_->Synchronize();
    prefix_snapshot_cache_->Discard(*checkpoint);
    throw;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
}

size_t PagedKeyValueCache::ReclaimPrefixCheckpoints(
    size_t checkpoints_needed) {
  return prefix_cache_->ReclaimCheckpoints(checkpoints_needed);
}

bool PagedKeyValueCache::ReclaimPrefixCheckpoint(
    const FixedStatePrefixCheckpoint* checkpoint) {
  return prefix_cache_->ReclaimCheckpoint(checkpoint);
}

size_t PagedKeyValueCache::ReclaimablePrefixCheckpoints() const {
  return prefix_cache_->ReclaimableCheckpoints();
}

const FixedStatePrefixCheckpoint* PagedKeyValueCache::ReclaimablePrefixCheckpoint(
    const void* request_id) const {
  std::shared_ptr<const BlockIdentity> current_path;
  if (request_id) {
    const auto table_index = block_table_index_->Find(request_id);
    if (table_index && *table_index < block_tables_.size()) {
      current_path = block_tables_[*table_index].sealed_identity_;
    }
  }
  return prefix_cache_->ReclaimableCheckpoint(current_path);
}

bool PagedKeyValueCache::RequiresPrefixCheckpoint() const {
  return prefix_cache_->Options().requires_checkpoint;
}

void PagedKeyValueCache::RebuildBlockTableIndex() noexcept {
  block_table_index_->Clear();
  for (size_t index = 0; index < block_tables_.size(); ++index) {
    if (!block_table_index_->Insert(
            block_tables_[index].request_id_, index)) {
      std::terminate();
    }
  }
}

StepPlanningResult PagedKeyValueCache::PlanStepResources(
    StepPlan& plan, std::span<const void* const> released_requests) const {
  if (!released_requests.empty() &&
      (Windowed() || prefix_cache_->Options().requires_checkpoint)) {
    throw StepPlanningConsistencyError(
        "Preemption planning does not support windowed or fixed-state caches.");
  }
  const auto find_table = [this](const void* request_id) {
    const auto index = block_table_index_->Find(request_id);
    return index ? &block_tables_[*index] : nullptr;
  };
  std::optional<RequestIndex> released_ids;
  std::optional<std::unordered_map<size_t, size_t>> released_references;
  if (!released_requests.empty()) {
    released_ids.emplace(released_requests.size());
    released_references.emplace();
  }
  for (size_t index = 0; index < released_requests.size(); ++index) {
    const void* request_id = released_requests[index];
    const auto* table = find_table(request_id);
    if (!table || !released_ids->Insert(request_id, index)) {
      throw StepPlanningConsistencyError("Preemption release set has an unknown or duplicate request.");
    }
    ValidateRemove(request_id);
    for (const auto& block : table->Blocks()) {
      ++(*released_references)[block->Id()];
    }
  }
  const auto remaining_references = [&released_references](const Block& block) {
    if (!released_references) {
      return block.RefCount();
    }
    const auto released = released_references->find(block.Id());
    const size_t count = released == released_references->end() ? 0 : released->second;
    if (count > block.RefCount()) {
      throw StepPlanningConsistencyError("Preemption releases more references than a block owns.");
    }
    return block.RefCount() - count;
  };
  const size_t committed_request_count = block_tables_.size() - released_requests.size();
  if (committed_request_count > max_batch_size_) {
    throw StepPlanningConsistencyError(
        "Committed paged cache requests exceed the configured batch size.");
  }
  const size_t scheduled_request_limit =
      plan.scheduled_request_limit == 0
          ? max_batch_size_
          : plan.scheduled_request_limit;
  if (scheduled_request_limit > max_batch_size_) {
    throw StepPlanningConsistencyError(
        "Step plan request limit exceeds the configured batch size.");
  }

  size_t available_blocks =
      block_pool_->AvailableBlocks() + prefix_cache_->ReclaimableBlocks();
  // A shared prefix is not freed merely because one resident relinquishes it. Count a physical
  // block only when all request references disappear, leaving it free or retained-only.
  if (!released_requests.empty()) {
    for (const auto& block : block_pool_->OwnedBlocks()) {
      if (released_references->count(block->Id()) == 0) {
        continue;
      }
      const size_t remaining = remaining_references(*block);
      if (remaining == 0 || (block->HasIdentity() && remaining == 1)) {
        ++available_blocks;
      }
    }
  }
  const size_t available_window_blocks =
      Windowed() ? window_block_pool_->AvailableBlocks() : 0;
  size_t planned_blocks = 0;
  size_t selected_requests = 0;
  size_t selected_new_requests = 0;
  size_t max_blocks_per_request = 0;
  bool capacity_deferred = false;
  const void* unserviceable_request_id = nullptr;

  struct CacheGrowth {
    size_t proposed_blocks{};
    size_t new_blocks{};
    std::vector<size_t> claimed_retained_blocks;
  };
  std::unordered_set<size_t> charged_retained_blocks;
  // Blocks the request has to own for this step. A chunked prefill is planned one chunk at a time,
  // but the blocks are taken for the whole sequence: admitting a prompt on the strength of its
  // first chunk and then losing the rest of the pool to another request would stall it part way
  // through, holding the blocks it already took. PagedCacheReservation reserves the same blocks.
  const auto calculate_growth = [&](const RequestStepPlan& entry,
                                    const PagedCacheBlockTable* table) {
    const size_t adopted_blocks =
        entry.prefix_match ? entry.prefix_match->blocks.size() : 0;
    const size_t committed_slots =
        table ? table->committed_slots_
              : (entry.prefix_match ? entry.prefix_match->token_count : 0);
    if (entry.target_cache_slots < committed_slots) {
      throw StepPlanningConsistencyError(
          "Step plan target precedes the committed cache boundary.");
    }

    const size_t reserved_slots =
        std::max(entry.whole_sequence_cache_slots, entry.target_cache_slots);
    std::vector<size_t> claimed_retained_blocks;
    if (entry.prefix_match &&
        !entry.prefix_match->fixed_state_checkpoint) {
      // A hybrid Match returns one complete physical history together with a shared fixed-state
      // checkpoint. That shared checkpoint leases its endpoint, and prefix-cache reclamation
      // protects the endpoint's complete physical ancestry. None of the adopted blocks can
      // contribute to available_blocks, so avoid rebuilding the pool-sized leased-ancestry bitmap
      // for every queued candidate. An optional draft checkpoint is attached only at the same
      // endpoint; this fast path relies on the fixed checkpoint, not on draft coverage.
      if (released_references) {
        // Hypothetical releases have not yet updated the prefix cache's reclaimable entries.
        for (const auto& block : entry.prefix_match->blocks) {
          if (remaining_references(*block) == 1 &&
              charged_retained_blocks.count(block->Id()) == 0) {
            claimed_retained_blocks.push_back(block->Id());
          }
        }
      } else {
        for (const size_t block_id :
             prefix_cache_->ReclaimableBlockIds(entry.prefix_match->blocks)) {
          // Charge only paged-only retained blocks that contribute to available_blocks. Claiming a
          // shared block once prevents later candidates from planning against capacity that the
          // first selected adoption protects.
          if (charged_retained_blocks.count(block_id) == 0) {
            claimed_retained_blocks.push_back(block_id);
          }
        }
      }
    }
    const size_t committed_blocks =
        table ? table->blocks_.size() : adopted_blocks;
    const size_t committed_capacity = committed_blocks * block_pool_->BlockSize();
    const size_t additional_slots =
        reserved_slots > committed_capacity ? reserved_slots - committed_capacity : 0;
    const size_t new_blocks = block_pool_->BlocksNeeded(additional_slots);
    return CacheGrowth{committed_blocks + new_blocks, new_blocks,
                       std::move(claimed_retained_blocks)};
  };
  const auto permanently_unserviceable = [&](const CacheGrowth& growth) {
    return growth.proposed_blocks > block_pool_->Capacity() ||
           (graph_capture_ &&
            growth.proposed_blocks > max_block_table_columns_);
  };
  const auto select = [&](size_t request_index,
                          const CacheGrowth& growth) {
    // Compact selected entries in place. Requests skipped for temporary capacity pressure remain
    // pending with their committed block tables untouched and can be reconsidered next Run().
    planned_blocks +=
        growth.new_blocks + growth.claimed_retained_blocks.size();
    charged_retained_blocks.insert(
        growth.claimed_retained_blocks.begin(),
        growth.claimed_retained_blocks.end());
    max_blocks_per_request =
        std::max(max_blocks_per_request, growth.proposed_blocks);
    if (selected_requests != request_index) {
      plan.requests[selected_requests] =
          std::move(plan.requests[request_index]);
    }
    ++selected_requests;
  };
  RequestIndex request_ids{plan.requests.size()};
  for (size_t i = 0; i < plan.requests.size(); ++i) {
    const auto& candidate = plan.requests[i];
    if (!request_ids.Insert(candidate.request_id, i)) {
      throw StepPlanningConsistencyError(
          "Step plan contains a duplicate request.");
    }
    if (released_ids && released_ids->Find(candidate.request_id)) {
      throw StepPlanningConsistencyError("Preemption plan still selects a released resident.");
    }

    const auto* table = find_table(candidate.request_id);
    if (candidate.newly_admitted && table) {
      throw StepPlanningConsistencyError(
          "New step plan request already belongs to the paged cache.");
    }
    if (!candidate.newly_admitted && !table) {
      throw StepPlanningConsistencyError(
          "Step plan resident membership does not match the committed cache.");
    }

    const auto growth = calculate_growth(candidate, table);
    if (permanently_unserviceable(growth)) {
      if (!unserviceable_request_id) {
        unserviceable_request_id = candidate.request_id;
      }
      continue;
    }

    if (selected_requests >= scheduled_request_limit ||
        (candidate.newly_admitted &&
         (committed_request_count + selected_new_requests >= max_batch_size_ ||
          (Windowed() &&
           (selected_new_requests + 1) * window_ring_blocks_ > available_window_blocks))) ||
        planned_blocks + growth.new_blocks +
                growth.claimed_retained_blocks.size() >
            available_blocks) {
      capacity_deferred = true;
      continue;
    }

    const bool newly_admitted = candidate.newly_admitted;
    select(i, growth);
    if (newly_admitted) {
      ++selected_new_requests;
    }
  }
  plan.requests.resize(selected_requests);

  size_t block_table_columns = max_blocks_per_request;
  if (graph_capture_) {
    block_table_columns =
        GetGraphBlockTableColumns(max_blocks_per_request, max_block_table_columns_);
  }

  plan.proposed_block_table_columns = block_table_columns;

  if (!plan.requests.empty()) {
    return StepPlanningResult{
        true,
        capacity_deferred,
        unserviceable_request_id,
        {StepOutcomeKind::Committed, plan.transaction_id, nullptr},
    };
  }
  if (unserviceable_request_id) {
    return StepPlanningResult{
        false,
        capacity_deferred,
        unserviceable_request_id,
        {StepOutcomeKind::UnserviceableRequest, plan.transaction_id, unserviceable_request_id},
    };
  }
  if (capacity_deferred) {
    return StepPlanningResult{
        false,
        true,
        nullptr,
        {StepOutcomeKind::CapacityDeferred, plan.transaction_id, nullptr},
    };
  }
  return StepPlanningResult{
      false,
      false,
      nullptr,
      {StepOutcomeKind::NoWork, plan.transaction_id, nullptr},
  };
}

PagedCacheSnapshot PagedKeyValueCache::Snapshot() const {
  PagedCacheSnapshot snapshot;
  snapshot.block_size = block_pool_->BlockSize();
  snapshot.total_blocks = block_pool_->Capacity();
  snapshot.free_blocks = block_pool_->AvailableBlocks();
  snapshot.block_table_columns = block_table_columns_;
  const auto owned_blocks = block_pool_->OwnedBlocks();
  snapshot.blocks.reserve(owned_blocks.size());
  for (const auto& block : owned_blocks) {
    snapshot.blocks.push_back(CachedBlockSnapshot{
        block->Id(), block->RefCount(), block->Size(),
        block->IsFull(), block->HasIdentity()});
  }
  snapshot.requests.reserve(block_tables_.size());
  for (const auto& block_table : block_tables_) {
    RequestBlockSnapshot request_snapshot;
    request_snapshot.request_id = block_table.request_id_;
    request_snapshot.block_ids.reserve(block_table.blocks_.size());
    for (const auto& block : block_table.blocks_) {
      request_snapshot.block_ids.push_back(block->Id());
      request_snapshot.used_slots += block->Size();
      request_snapshot.empty_slots += block->EmptySlots();
    }
    snapshot.requests.push_back(std::move(request_snapshot));
  }
  if (Windowed()) {
    snapshot.window_blocks.total_blocks = window_block_pool_->Capacity();
    snapshot.window_blocks.free_blocks = window_block_pool_->AvailableBlocks();
    snapshot.window_blocks.blocks_per_request = window_ring_blocks_;
    snapshot.window_blocks.requests.reserve(block_tables_.size());
    for (const auto& block_table : block_tables_) {
      RequestBlockSnapshot request_snapshot;
      request_snapshot.request_id = block_table.request_id_;
      request_snapshot.block_ids.reserve(block_table.window_blocks_.size());
      for (const auto& block : block_table.window_blocks_) {
        request_snapshot.block_ids.push_back(block->Id());
      }
      snapshot.window_blocks.requests.push_back(std::move(request_snapshot));
    }
  }
  return snapshot;
}

PagedCacheSnapshot PagedKeyValueCache::Snapshot(
    const PagedCacheReservation& reservation) const {
  auto snapshot = Snapshot();
  snapshot.transaction_reserved_block_ids.reserve(
      reservation.ReservedBlocks().size());
  for (const auto& block : reservation.ReservedBlocks()) {
    snapshot.transaction_reserved_block_ids.push_back(block->Id());
  }
  snapshot.transaction_adopted_block_ids.reserve(
      reservation.AdoptedBlocks().size());
  for (const auto& block : reservation.AdoptedBlocks()) {
    snapshot.transaction_adopted_block_ids.push_back(block->Id());
  }
  snapshot.window_blocks.transaction_reserved_block_ids.reserve(
      reservation.ReservedWindowBlocks().size());
  for (const auto& block : reservation.ReservedWindowBlocks()) {
    snapshot.window_blocks.transaction_reserved_block_ids.push_back(block->Id());
  }
  snapshot.reservations.reserve(reservation.Deltas().size());
  for (const auto& delta : reservation.Deltas()) {
    RequestReservationSnapshot request_reservation;
    request_reservation.request_id = delta.request_id;
    request_reservation.committed_slots = delta.committed_slots;
    request_reservation.target_slots = delta.target_slots;
    request_reservation.reserved_block_ids.reserve(
        delta.reserved_block_count);
    for (size_t i = 0; i < delta.reserved_block_count; ++i) {
      request_reservation.reserved_block_ids.push_back(
          reservation.ReservedBlocks()[delta.reserved_block_offset + i]->Id());
    }
    request_reservation.adopted_block_ids.reserve(
        delta.adopted_block_count);
    for (size_t i = 0; i < delta.adopted_block_count; ++i) {
      request_reservation.adopted_block_ids.push_back(
          reservation.AdoptedBlocks()[delta.adopted_block_offset + i]->Id());
    }
    snapshot.reservations.push_back(std::move(request_reservation));
  }
  return snapshot;
}

std::vector<std::pair<OrtValue*, OrtValue*>> PagedKeyValueCache::Cache() {
  std::vector<std::pair<OrtValue*, OrtValue*>> cache;
  for (auto& layer_cache : cache_) {
    cache.emplace_back(layer_cache.key_cache.get(), layer_cache.value_cache.get());
  }
  return cache;
}

void PagedKeyValueCache::AppendTreeCompactionDescs(
    const void* request_id,
    size_t past_slots,
    std::span<const int32_t> accepted_nodes,
    const PagedCacheReservation& reservation,
    std::vector<TableRowCompactionDesc>& out) const {
  if (accepted_nodes.size() <= 1) {
    return;
  }
  bool any_move = false;
  for (size_t j = 1; j < accepted_nodes.size(); ++j) {
    if (static_cast<size_t>(accepted_nodes[j]) != j) {
      any_move = true;
      break;
    }
  }
  if (!any_move) {
    return;
  }
  const size_t block_size = BlockSize();
  const size_t cols = std::max<size_t>(1, reservation.RequiredBlockTableColumns());
  std::vector<int32_t> block_ids(cols, -1);
  reservation.FillBlockTable(std::span<const void* const>{&request_id, 1}, cols, block_ids);

  const auto build_flat_pairs = [&](const std::vector<int32_t>& table_ids,
                                    std::array<uint32_t, kMaxTableRowCompactionPairs>& dst_rows,
                                    std::array<uint32_t, kMaxTableRowCompactionPairs>& src_rows) -> uint32_t {
    uint32_t count = 0;
    for (size_t j = 1; j < accepted_nodes.size() && count < kMaxTableRowCompactionPairs; ++j) {
      const size_t src_node = static_cast<size_t>(accepted_nodes[j]);
      if (src_node == j) continue;
      const size_t dst_pos = past_slots + j;
      const size_t src_pos = past_slots + src_node;
      const int32_t dst_blk = table_ids.at(dst_pos / block_size);
      const int32_t src_blk = table_ids.at(src_pos / block_size);
      if (dst_blk < 0 || src_blk < 0) {
        throw std::runtime_error("PagedKeyValueCache tree compaction encountered an unmapped block.");
      }
      dst_rows[count] = static_cast<uint32_t>(static_cast<size_t>(dst_blk) * block_size + (dst_pos % block_size));
      src_rows[count] = static_cast<uint32_t>(static_cast<size_t>(src_blk) * block_size + (src_pos % block_size));
      ++count;
    }
    return count;
  };

  std::array<uint32_t, kMaxTableRowCompactionPairs> full_dst_flat{};
  std::array<uint32_t, kMaxTableRowCompactionPairs> full_src_flat{};
  const uint32_t pair_count = build_flat_pairs(block_ids, full_dst_flat, full_src_flat);
  if (pair_count == 0) {
    return;
  }

  std::array<uint32_t, kMaxTableRowCompactionPairs> win_dst_flat{};
  std::array<uint32_t, kMaxTableRowCompactionPairs> win_src_flat{};
  const bool has_window_pool = Windowed();
  if (has_window_pool) {
    std::vector<int32_t> window_block_ids(cols, -1);
    reservation.FillWindowBlockTable(std::span<const void* const>{&request_id, 1}, cols, window_block_ids);
    const uint32_t win_pairs = build_flat_pairs(window_block_ids, win_dst_flat, win_src_flat);
    if (win_pairs != pair_count) {
      throw std::logic_error("PagedKeyValueCache window tree compaction pair count mismatch.");
    }
  }

  auto append_tensor = [&](OrtValue* val,
                           const std::array<uint32_t, kMaxTableRowCompactionPairs>& dst_rows,
                           const std::array<uint32_t, kMaxTableRowCompactionPairs>& src_rows) {
    if (!val) return;
    auto info = val->GetTensorTypeAndShapeInfo();
    const auto shape = info->GetShape();
    if (shape.size() < 2 || shape[0] <= 0 || shape[1] <= 0) return;
    size_t row_elems = 1;
    for (size_t ax = 2; ax < shape.size(); ++ax) {
      row_elems *= static_cast<size_t>(shape[ax]);
    }
    const uint64_t row_bytes = static_cast<uint64_t>(row_elems * Ort::SizeOf(info->GetElementType()));
    TableRowCompactionDesc d{};
    d.base = val->GetTensorMutableData<void>();
    d.row_bytes = row_bytes;
    d.pair_count = pair_count;
    d.dst_rows = dst_rows;
    d.src_rows = src_rows;
    out.push_back(d);
  };

  for (size_t i = 0; i < cache_.size(); ++i) {
    const bool use_win =
        has_window_pool && std::binary_search(window_cache_indices_.begin(), window_cache_indices_.end(), i);
    const auto& dst_rows = use_win ? win_dst_flat : full_dst_flat;
    const auto& src_rows = use_win ? win_src_flat : full_src_flat;
    append_tensor(cache_[i].key_cache.get(), dst_rows, src_rows);
    append_tensor(cache_[i].value_cache.get(), dst_rows, src_rows);
  }
  for (size_t i = 0; i < scale_cache_.size(); ++i) {
    const bool use_win =
        has_window_pool && std::binary_search(window_scale_indices_.begin(), window_scale_indices_.end(), i);
    const auto& dst_rows = use_win ? win_dst_flat : full_dst_flat;
    const auto& src_rows = use_win ? win_src_flat : full_src_flat;
    append_tensor(scale_cache_[i].value.get(), dst_rows, src_rows);
  }
}

std::vector<std::pair<const char*, const char*>> PagedKeyValueCache::Names() {
  std::vector<std::pair<const char*, const char*>> names;
  for (const auto& layer_cache : cache_) {
    names.emplace_back(layer_cache.key_cache_name.c_str(), layer_cache.value_cache_name.c_str());
  }
  return names;
}

std::vector<std::pair<const char*, const char*>> PagedKeyValueCache::OutputNames() {
  std::vector<std::pair<const char*, const char*>> output_names;
  for (const auto& layer_cache : cache_) {
    output_names.emplace_back(layer_cache.key_cache_output_name.c_str(), layer_cache.value_cache_output_name.c_str());
  }
  return output_names;
}

void PagedKeyValueCache::FillBlockTables(const std::vector<std::shared_ptr<Request>>& requests,
                                         bool windowed, int32_t* data, size_t columns) {
  constexpr int32_t block_tables_pad_value = -1;

  for (auto& block_table : block_tables_) {
    auto it = std::find_if(requests.begin(), requests.end(),
                           [&block_table](const std::shared_ptr<Request>& request) {
                             return request.get() == block_table.request_id_;
                           });
    if (it == requests.end()) {
      throw std::runtime_error("Given request is not found in the cache. Please add it before requesting block tables.");
    }
    size_t index = std::distance(requests.begin(), it);

    if (windowed) {
      // Repeat the ring across every column. There is nothing to pad: whichever column the
      // operator reaches for, the ring block it names is the one holding that position.
      for (size_t j = 0; j < columns; ++j) {
        const auto& block = block_table.window_blocks_[WindowRingColumn(j, window_ring_blocks_)];
        data[index * columns + j] = static_cast<int32_t>(block->Id());
      }
      continue;
    }

    for (size_t j = 0; j < block_table.blocks_.size(); ++j) {
      data[index * columns + j] = static_cast<int32_t>(block_table.blocks_[j]->Id());
    }
    for (size_t j = block_table.blocks_.size(); j < columns; ++j) {
      data[index * columns + j] = block_tables_pad_value;
    }
  }
}

std::pair<OrtValue*, const char*> PagedKeyValueCache::BlockTables(const std::vector<std::shared_ptr<Request>>& requests) {
  size_t max_blocks = 0;
  size_t max_touched_end = 0;
  for (auto& block_table : block_tables_) {
    if (std::find_if(requests.begin(), requests.end(),
                     [&block_table](const std::shared_ptr<Request>& request) {
                       return request.get() == block_table.request_id_;
                     }) != requests.end()) {
      max_blocks = std::max(max_blocks, block_table.blocks_.size());
      if (vmm_enabled_) {
        const size_t touched_count =
            std::min(block_table.blocks_.size(), block_pool_->BlocksNeeded(block_table.committed_slots_));
        for (size_t j = 0; j < touched_count; ++j) {
          max_touched_end = std::max(max_touched_end, block_table.blocks_[j]->Id() + 1);
        }
      }
    } else {
      throw std::runtime_error("Given request is not found in the cache. Please add it before requesting block tables.");
    }
  }
  if (vmm_enabled_ && max_touched_end > 0) {
    EnsureVmmBlocksMapped(max_touched_end);
  }

  std::vector<int64_t> shape = {static_cast<int64_t>(requests.size()), static_cast<int64_t>(max_blocks)};
  int32_t* block_table_data = nullptr;
  DeviceSpan<int32_t> device_span;
  if (graph_capture_) {
    // Round the column count up to a power of two so that a run producing steadily longer sequences
    // settles on a handful of distinct shapes instead of a new one every time a block is appended.
    // Each distinct shape is captured under its own annotation id.
    block_table_columns_ =
        GetGraphBlockTableColumns(max_blocks, max_block_table_columns_);
    if (max_blocks > block_table_columns_ || requests.size() > max_block_table_rows_) {
      throw std::runtime_error("Block table exceeds the capacity reserved for graph capture.");
    }
    max_blocks = block_table_columns_;
    shape[1] = static_cast<int64_t>(max_blocks);
    // Re-creating the view keeps the same underlying buffer, so the address baked into a captured
    // graph stays valid while the shape tracks the current bucket.
    block_tables_tensor_->CreateTensor(shape, /*make_static=*/true);
    device_span = block_tables_tensor_->GetDeviceSpan<int32_t>();
    block_table_data = device_span.CpuSpan().data();
  } else {
    block_table_columns_ = max_blocks;
    block_tables_value_ = OrtValue::CreateTensor(model_->allocator_cpu_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    block_table_data = block_tables_value_->GetTensorMutableData<int32_t>();
  }

  FillBlockTables(requests, /*windowed=*/false, block_table_data, max_blocks);

  if (graph_capture_) {
    device_span.CopyCpuToDevice();
    return {block_tables_tensor_->GetOrtTensor(), model_->config_->model.decoder.inputs.block_table.c_str()};
  }

  return {block_tables_value_.get(), model_->config_->model.decoder.inputs.block_table.c_str()};
}

std::pair<OrtValue*, const char*> PagedKeyValueCache::BlockTables(
    const std::vector<std::shared_ptr<Request>>& requests,
    const PagedCacheReservation& reservation,
    size_t columns) {
  if (columns < reservation.RequiredBlockTableColumns()) {
    throw std::runtime_error("Proposed block table is narrower than the cache reservation.");
  }

  std::vector<const void*> request_ids;
  request_ids.reserve(requests.size());
  for (const auto& request : requests) {
    request_ids.push_back(request.get());
  }
  // Map before touching any block-table buffer so a deferred mapping leaves this step's tables as
  // they were.
  if (vmm_enabled_) {
    EnsureVmmBlocksMapped(reservation.MaxStepTouchedBlockEnd(request_ids));
  }

  std::vector<int64_t> shape{
      static_cast<int64_t>(requests.size()),
      static_cast<int64_t>(columns),
  };
  int32_t* block_table_data = nullptr;
  DeviceSpan<int32_t> device_span;
  if (graph_capture_) {
    if (columns > max_block_table_columns_ ||
        requests.size() > max_block_table_rows_) {
      throw std::runtime_error("Proposed block table exceeds the graph capture buffer.");
    }
    block_tables_tensor_->CreateTensor(shape, /*make_static=*/true);
    device_span = block_tables_tensor_->GetDeviceSpan<int32_t>();
    block_table_data = device_span.CpuSpan().data();
  } else {
    block_tables_value_ =
        OrtValue::CreateTensor(model_->allocator_cpu_, shape,
                               ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    block_table_data = block_tables_value_->GetTensorMutableData<int32_t>();
  }

  reservation.FillBlockTable(
      request_ids,
      columns,
      std::span<int32_t>{block_table_data, requests.size() * columns});
  block_table_columns_ = columns;

  if (graph_capture_) {
    device_span.CopyCpuToDevice();
    return {block_tables_tensor_->GetOrtTensor(),
            model_->config_->model.decoder.inputs.block_table.c_str()};
  }
  return {block_tables_value_.get(),
          model_->config_->model.decoder.inputs.block_table.c_str()};
}

std::pair<OrtValue*, const char*> PagedKeyValueCache::WindowBlockTables(const std::vector<std::shared_ptr<Request>>& requests) {
  if (!Windowed()) {
    return {graph_capture_ ? block_tables_tensor_->GetOrtTensor() : block_tables_value_.get(),
            model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
  }
  // Must run after BlockTables(), which is what settles the column count for this step. Both
  // tables carry the same columns so that a position resolves through the same index in each.
  const size_t columns = block_table_columns_;
  const std::vector<int64_t> shape = {static_cast<int64_t>(requests.size()), static_cast<int64_t>(columns)};

  int32_t* data = nullptr;
  DeviceSpan<int32_t> device_span;
  if (graph_capture_) {
    window_block_tables_tensor_->CreateTensor(shape, /*make_static=*/true);
    device_span = window_block_tables_tensor_->GetDeviceSpan<int32_t>();
    data = device_span.CpuSpan().data();
  } else {
    window_block_tables_value_ = OrtValue::CreateTensor(model_->allocator_cpu_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    data = window_block_tables_value_->GetTensorMutableData<int32_t>();
  }

  FillBlockTables(requests, /*windowed=*/true, data, columns);

  if (graph_capture_) {
    device_span.CopyCpuToDevice();
    return {window_block_tables_tensor_->GetOrtTensor(), model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
  }

  return {window_block_tables_value_.get(), model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
}

std::pair<OrtValue*, const char*> PagedKeyValueCache::WindowBlockTables(
    const std::vector<std::shared_ptr<Request>>& requests,
    const PagedCacheReservation& reservation,
    size_t columns) {
  if (!Windowed()) {
    return {graph_capture_ ? block_tables_tensor_->GetOrtTensor() : block_tables_value_.get(),
            model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
  }
  const std::vector<int64_t> shape = {static_cast<int64_t>(requests.size()),
                                      static_cast<int64_t>(columns)};
  int32_t* data = nullptr;
  DeviceSpan<int32_t> device_span;
  if (graph_capture_) {
    window_block_tables_tensor_->CreateTensor(shape, /*make_static=*/true);
    device_span = window_block_tables_tensor_->GetDeviceSpan<int32_t>();
    data = device_span.CpuSpan().data();
  } else {
    window_block_tables_value_ = OrtValue::CreateTensor(
        model_->allocator_cpu_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    data = window_block_tables_value_->GetTensorMutableData<int32_t>();
  }

  std::vector<const void*> request_ids;
  request_ids.reserve(requests.size());
  for (const auto& request : requests) {
    request_ids.push_back(request.get());
  }
  reservation.FillWindowBlockTable(
      request_ids, columns,
      std::span<int32_t>{data, requests.size() * columns});

  if (graph_capture_) {
    device_span.CopyCpuToDevice();
    return {window_block_tables_tensor_->GetOrtTensor(),
            model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
  }
  return {window_block_tables_value_.get(),
          model_->config_->model.decoder.inputs.block_table_windowed.c_str()};
}

namespace {

size_t NextPowerOfTwo(size_t value, size_t capacity) {
  size_t bucket = 1;
  while (bucket < value && bucket < capacity) {
    if (bucket > capacity / 2) return capacity;
    bucket <<= 1;
  }
  return std::min(capacity, bucket);
}

}  // namespace

void PagedHostPayloadViews::Bind(std::span<std::pair<OrtValue*, OrtValue*>> cache,
                                 const OrtValue& block_table, size_t capacity,
                                 PagedHostViewMode mode) {
  const auto count = block_table.GetTensorTypeAndShapeInfo()->GetElementCount();
  const auto* ids = count == 0 ? nullptr : block_table.GetTensorData<int32_t>();
  size_t blocks = 1;
  for (size_t i = 0; i < count; ++i) {
    if (ids[i] >= 0)
      blocks = std::max(blocks, static_cast<size_t>(ids[i]) + 1);
  }
  if (blocks > capacity) return;

  // Keep physical IDs unchanged and avoid rebinding until the required bucket changes.
  constexpr size_t kTightStep = 32;
  if (mode == PagedHostViewMode::Tight32 && blocks > kTightStep) {
    const auto padding = (kTightStep - blocks % kTightStep) % kTightStep;
    blocks += std::min(padding, capacity - blocks);
  } else if (mode != PagedHostViewMode::Exact) {
    blocks = NextPowerOfTwo(blocks, capacity);
  }
  if (blocks != blocks_) {
    std::vector<std::unique_ptr<OrtValue>> views;
    if (blocks != capacity) {
      const auto view = [blocks](OrtValue& backing) {
        const auto info = backing.GetTensorTypeAndShapeInfo();
        auto shape = info->GetShape();
        shape[0] = static_cast<int64_t>(blocks);
        const auto dtype = info->GetElementType();
        size_t bytes = Ort::SizeOf(dtype);
        for (const auto dimension : shape)
          bytes = CheckedMultiply(bytes, static_cast<size_t>(dimension), "Paged host view");
        return OrtValue::CreateTensor(backing.GetTensorMemoryInfo(),
                                      backing.GetTensorMutableData<void>(), bytes, shape, dtype);
      };
      views.reserve(cache.size() * 2);
      for (const auto& [key, value] : cache) {
        views.push_back(view(*key));
        views.push_back(view(*value));
      }
    }
    views_ = std::move(views);
    blocks_ = blocks;
  }
  if (!views_.empty()) {
    for (size_t i = 0; i < cache.size(); ++i)
      cache[i] = {views_[2 * i].get(), views_[2 * i + 1].get()};
  }
}

void PagedKeyValueCache::BindCache(State& state, const OrtValue& block_table) {
  auto cache = Cache();
  auto cache_names = Names();
  auto cache_output_names = OutputNames();

  if (use_host_payload_views_) host_payload_views_.Bind(cache, block_table, block_pool_->Capacity(), host_view_mode_);

  const size_t num_block_tables = window_block_table_required_ ? 2 : 1;
  // Every scale cache is bound on both sides, so the output layout mirrors the input layout minus
  // the block tables. Sizing both up front keeps the indices below stable across steps.
  const size_t num_state_outputs = cache.size() * 2 + scale_cache_.size();
  if (state.inputs_.empty()) {
    // Number of layers * 2 for key and value caches + one entry per scale cache + one entry per
    // block table
    state.inputs_.resize(num_state_outputs + num_block_tables);
    state.input_names_.resize(state.inputs_.size());
    state.outputs_.resize(num_state_outputs);
    state.output_names_.resize(num_state_outputs);
  }

  for (size_t layer_idx = 0; layer_idx < cache.size(); ++layer_idx) {
    // Key cache
    state.inputs_[layer_idx * 2] = cache[layer_idx].first;
    state.outputs_[layer_idx * 2] = cache[layer_idx].first;

    // Key cache name
    state.input_names_[layer_idx * 2] = cache_names[layer_idx].first;
    state.output_names_[layer_idx * 2] = cache_output_names[layer_idx].first;

    // Value cache
    state.inputs_[layer_idx * 2 + 1] = cache[layer_idx].second;
    state.outputs_[layer_idx * 2 + 1] = cache[layer_idx].second;

    // Value cache name
    state.input_names_[layer_idx * 2 + 1] = cache_names[layer_idx].second;
    state.output_names_[layer_idx * 2 + 1] = cache_output_names[layer_idx].second;
  }
  state.outputs_.resize(num_state_outputs);
  state.output_names_.resize(num_state_outputs);
  for (size_t scale_index = 0; scale_index < scale_cache_.size(); ++scale_index) {
    auto& scale = scale_cache_[scale_index];
    const size_t slot = cache.size() * 2 + scale_index;
    // The same OrtValue on both sides: the model updates the scales of the tokens this step
    // produced in place, exactly as it does for the key and value caches.
    state.inputs_[slot] = scale.value.get();
    state.input_names_[slot] = scale.input_name.c_str();
    state.outputs_[slot] = scale.value.get();
    state.output_names_[slot] = scale.output_name.c_str();
  }
}

void PagedKeyValueCache::UpdateState(State& state, const std::vector<std::shared_ptr<Request>>& requests) {
  auto block_tables = BlockTables(requests);
  BindCache(state, *block_tables.first);
  const size_t block_table_index = cache_.size() * 2 + scale_cache_.size();
  state.inputs_[block_table_index] = block_tables.first;
  state.input_names_[block_table_index] = block_tables.second;

  if (window_block_table_required_) {
    // Depends on the column count BlockTables() just settled, so it has to follow it.
    auto window_block_tables = WindowBlockTables(requests);
    state.inputs_[block_table_index + 1] = window_block_tables.first;
    state.input_names_[block_table_index + 1] = window_block_tables.second;
  }
}

void PagedKeyValueCache::UpdateState(
    State& state,
    const std::vector<std::shared_ptr<Request>>& requests,
    const PagedCacheReservation& reservation,
    size_t columns) {
  auto block_tables = BlockTables(requests, reservation, columns);
  BindCache(state, *block_tables.first);
  const size_t block_table_index = cache_.size() * 2 + scale_cache_.size();
  state.inputs_[block_table_index] = block_tables.first;
  state.input_names_[block_table_index] = block_tables.second;
  if (window_block_table_required_) {
    auto window_block_tables = WindowBlockTables(requests, reservation, columns);
    state.inputs_[block_table_index + 1] = window_block_tables.first;
    state.input_names_[block_table_index + 1] = window_block_tables.second;
  }
}

}  // namespace Generators
