// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "block_drafter.h"
#include "engine/block.h"
#include "engine/request.h"
#include "engine/decoders/varlen_decoder_io.h"
#include "engine/paged_key_value_cache.h"
#include "models/env_utils.h"
#include "models/io/kv_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>

namespace Generators {

namespace {

void WarnSnapshotFailure(const char* operation, const std::system_error& error) noexcept {
  if (!g_log.enabled || !g_log.warning) return;
  try {
    Log("warning", "DFlash prefix snapshot %s failed; continuing without that snapshot: %s",
        operation, error.what());
  } catch (...) {
    // Diagnostics must not turn optional storage failures into drafter failures.
  }
}

void LogSnapshotTransfer(const char* operation, const PrefixSnapshotCache::Entry& entry,
                         std::chrono::steady_clock::time_point start) noexcept {
  if (!g_log.enabled) return;
  const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  try {
    Log("engine_snapshot_cache", "action=%s tier=%zu bytes=%zu elapsed_us=%lld",
        operation, static_cast<size_t>(entry.tier), entry.bytes, static_cast<long long>(elapsed));
  } catch (...) {
    // Diagnostics must not turn successful optional transfers into request failures.
  }
}

// The drafter's packed stream is [context rows of request 0, its block rows, context rows of
// request 1, ...]. PagedAttention derives each row's position from past_sequence_lengths plus its
// offset within the request, so the block rows land at the anchor's position and the ones after it.
struct PackedLayout {
  std::vector<int32_t> q_row_map;
  std::vector<int32_t> qkv_row_map;
  std::vector<int32_t> block_row_index;
  std::vector<int32_t> cumulative_sequence_lengths{0};
  std::vector<int32_t> past_sequence_lengths;
  int32_t max_query_len{};
  int32_t max_kv_len{};
  int32_t min_kv_len{std::numeric_limits<int32_t>::max()};
};

size_t CheckedAdd(size_t left, size_t right, std::string_view description) {
  if (right > std::numeric_limits<size_t>::max() - left) {
    throw std::runtime_error(std::string{description} + " exceeds the supported size range.");
  }
  return left + right;
}

size_t CheckedMultiply(size_t left, size_t right, std::string_view description) {
  if (left != 0 && right > std::numeric_limits<size_t>::max() / left) {
    throw std::runtime_error(std::string{description} + " exceeds the supported size range.");
  }
  return left * right;
}

int32_t CheckedMetadataValue(size_t value, std::string_view description) {
  if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error(
        std::string{description} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

TargetTokenSelection BuildIndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p) {
  TargetTokenSelection distribution;
  if (top_k == 0) {
    return distribution;
  }
  std::vector<size_t> sorted_indices(top_k);
  std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
  std::stable_sort(sorted_indices.begin(), sorted_indices.end(),
                   [logits](size_t left, size_t right) {
                     return logits[left] > logits[right];
                   });
  const float max_logit = logits[sorted_indices.front()];
  std::vector<float> probabilities(top_k);
  float sum = 0.0f;
  for (size_t i = 0; i < top_k; ++i) {
    const float probability =
        std::exp((logits[sorted_indices[i]] - max_logit) / temperature);
    probabilities[i] = probability;
    sum += probability;
  }

  float cumulative = 0.0f;
  for (size_t i = 0; i < top_k; ++i) {
    const float probability = probabilities[i] / sum;
    const bool keep_min_p = probabilities[i] >= min_p * probabilities[0];
    const bool keep_top_p = cumulative < top_p;
    cumulative += probability;
    if (keep_min_p && keep_top_p) {
      distribution.indices.push_back(candidate_ids[sorted_indices[i]]);
      distribution.probs.push_back(probabilities[i]);
    }
  }
  const float kept_sum = std::accumulate(
      distribution.probs.begin(), distribution.probs.end(), 0.0f);
  for (float& probability : distribution.probs) {
    probability /= kept_sum;
  }
  return distribution;
}

void InheritProviderOptions(const Config::SessionOptions& parent,
                            Config::SessionOptions& child) {
  if (child.providers.empty()) {
    child.providers = parent.providers;
  }
  for (const auto& parent_provider : parent.provider_options) {
    auto child_provider = std::find_if(
        child.provider_options.begin(), child.provider_options.end(),
        [&parent_provider](const Config::ProviderOptions& provider) {
          return provider.name == parent_provider.name;
        });
    if (child_provider == child.provider_options.end()) {
      child.provider_options.push_back(parent_provider);
      continue;
    }
    if (!child_provider->device_filtering_options) {
      child_provider->device_filtering_options = parent_provider.device_filtering_options;
    }
    for (const auto& parent_option : parent_provider.options) {
      const bool overridden = std::any_of(
          child_provider->options.begin(), child_provider->options.end(),
          [&parent_option](const Config::NamedString& option) {
            return option.first == parent_option.first;
          });
      if (!overridden) {
        child_provider->options.push_back(parent_option);
      }
    }
  }
}

void RequireTensor(const ModelStateMetadata& metadata, const std::string& name,
                   bool input, ONNXTensorElementDataType type, size_t rank) {
  const bool present = input ? metadata.HasInput(name) : metadata.HasOutput(name);
  if (name.empty() || !present) {
    throw std::runtime_error(
        "model.dflash2 " + std::string{input ? "input '" : "output '"} + name + "' is missing.");
  }
  const auto actual_type = input ? metadata.GetInputDataType(name) : metadata.GetOutputDataType(name);
  const auto shape = input ? metadata.GetInputShape(name) : metadata.GetOutputShape(name);
  if (actual_type != type || shape.size() != rank) {
    throw std::runtime_error(
        "model.dflash2 " + std::string{input ? "input '" : "output '"} + name +
        "' has an incompatible type or rank.");
  }
}

}  // namespace

TargetTokenSelection Dflash2IndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p) {
  return BuildIndependentDraftDistribution(
      candidate_ids, logits, top_k, temperature, top_p, min_p);
}

void Dflash2SampleLatticePath(const Dflash2Lattice& lattice, size_t steps, float temperature,
                              int top_k, float top_p, std::mt19937& rng,
                              std::vector<int32_t>& tokens,
                              std::vector<TargetTokenSelection>& distributions) {
  const size_t width = lattice.top_k;
  if (width == 0 || lattice.scores.size() != lattice.candidate_ids.size() * width ||
      !(temperature > 0.0f)) {
    throw std::invalid_argument("A DFlash 2 lattice walk needs a well-formed lattice and temperature.");
  }
  steps = std::min(steps, lattice.Steps());
  const size_t keep_limit =
      top_k > 0 ? std::min(width, static_cast<size_t>(top_k)) : width;
  const bool truncate_top_p = top_p > 0.0f && top_p < 1.0f;
  tokens.clear();
  distributions.clear();
  tokens.reserve(steps);
  distributions.reserve(steps);
  std::vector<size_t> order(width);
  std::vector<float> probabilities(width);
  std::vector<float> weights;
  weights.reserve(width);
  size_t previous = 0;
  for (size_t step = 0; step < steps; ++step) {
    const float* row = lattice.scores.data() + (step * width + previous) * width;
    const int32_t* candidates = lattice.candidate_ids.data() + step * width;
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [row](size_t left, size_t right) { return row[left] > row[right]; });
    const float max_score = row[order.front()];
    float sum = 0.0f;
    for (size_t i = 0; i < keep_limit; ++i) {
      probabilities[i] = std::exp((row[order[i]] - max_score) / temperature);
      sum += probabilities[i];
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
      throw std::runtime_error("A DFlash 2 lattice row has non-finite scores.");
    }
    // Same retention rule as the target selection (normalize over top-k, then top-p), so q is
    // nonzero only where p can be.
    weights.clear();
    float cumulative = 0.0f;
    for (size_t i = 0; i < keep_limit; ++i) {
      if (truncate_top_p && !(cumulative < top_p)) break;
      const float probability = probabilities[i] / sum;
      cumulative += probability;
      weights.push_back(probability);
    }
    const float kept = std::accumulate(weights.begin(), weights.end(), 0.0f);
    std::discrete_distribution<size_t> draw(weights.begin(), weights.end());
    const size_t chosen = draw(rng);

    TargetTokenSelection distribution;
    distribution.indices.reserve(weights.size());
    distribution.probs.reserve(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
      distribution.indices.push_back(candidates[order[i]]);
      distribution.probs.push_back(weights[i] / kept);
    }
    tokens.push_back(candidates[order[chosen]]);
    distributions.push_back(std::move(distribution));
    previous = order[chosen];
  }
}

size_t Dflash2DraftWidth(size_t capability_limit, size_t configured_limit,
                         size_t sequence_length_after_step, size_t sequence_limit,
                         size_t remaining_turn_tokens_after_step) {
  const size_t sequence_capacity =
      sequence_length_after_step < sequence_limit &&
              sequence_limit - sequence_length_after_step > 1
          ? sequence_limit - sequence_length_after_step - 1
          : 0;
  const size_t turn_capacity =
      remaining_turn_tokens_after_step > 1 ? remaining_turn_tokens_after_step - 1 : 0;
  return std::min({capability_limit, configured_limit, sequence_capacity, turn_capacity});
}

size_t Dflash2GraphBlockTableColumnLimit(size_t context_length, size_t paged_block_size,
                                         size_t query_block_size) {
  if (context_length == 0 || paged_block_size == 0 || query_block_size == 0) {
    throw std::runtime_error("DFlash 2 graph block-table geometry must be positive.");
  }
  const size_t context_blocks = (context_length - 1) / paged_block_size + 1;
  const size_t query_spill_blocks = (query_block_size - 1) / paged_block_size + 1;
  return CheckedAdd(context_blocks, query_spill_blocks,
                    "DFlash 2 captured block-table columns");
}

std::unique_ptr<Config> CreateBlockDrafterConfig(const Config& config) {
  const auto& dflash2 = config.model.dflash2;
  if (config.model.mtp.IsEnabled()) {
    throw std::runtime_error(
        "An Engine model cannot configure both model.mtp and model.dflash2.");
  }
  if (dflash2.filename.empty()) {
    throw std::runtime_error("model.dflash2.filename is required to create a DFlash 2 drafter.");
  }
  if (dflash2.num_hidden_layers <= 0 || dflash2.num_key_value_heads <= 0 || dflash2.head_size <= 0 ||
      dflash2.block_size <= 1 || dflash2.num_draft_tokens <= 0 || dflash2.selector_top_k <= 0) {
    throw std::runtime_error("model.dflash2 geometry must be positive and describe a block of >1 token.");
  }
  const int expected_draft_tokens = dflash2.block_size - (dflash2.IsDSpark() ? 0 : 1);
  if (dflash2.num_draft_tokens != expected_draft_tokens) {
    throw std::runtime_error(dflash2.IsDSpark()
                                 ? "model.dspark.num_draft_tokens must be block_size."
                                 : "model.dflash2.num_draft_tokens must be block_size - 1.");
  }
  if (dflash2.IsDflash2() && dflash2.sliding_window < 0) {
    throw std::runtime_error("model.dflash2.sliding_window must be non-negative.");
  }
  // Every non-anchor query row feeds this id straight into the drafter's embedding lookup, so an
  // out-of-range value is either a crash or silently meaningless drafts.
  if (config.model.vocab_size <= 0) {
    throw std::runtime_error(
        "model.vocab_size must be positive to validate model.dflash2.mask_token_id.");
  }
  if (dflash2.mask_token_id < 0 || dflash2.mask_token_id >= config.model.vocab_size) {
    throw std::runtime_error(
        "model.dflash2.mask_token_id must be a valid token id in [0, model.vocab_size).");
  }
  if (dflash2.run_options) {
    for (const auto& [name, value] : *dflash2.run_options) {
      if (name == "disable_synchronize_execution_providers" && value == "1") {
        throw std::runtime_error(
            "model.dflash2.run_options cannot disable execution-provider synchronization.");
      }
    }
  }

  auto projected = std::make_unique<Config>(config);
  auto& decoder = projected->model.decoder;
  decoder.filename = dflash2.filename;
  if (dflash2.session_options) {
    decoder.session_options = *dflash2.session_options;
    InheritProviderOptions(config.model.decoder.session_options,
                           decoder.session_options);
  }
  decoder.run_options = dflash2.run_options;
  decoder.shared_initializers = dflash2.shared_initializers;
  decoder.gguf_initializers = dflash2.gguf_initializers;
  decoder.num_hidden_layers = dflash2.num_hidden_layers;
  decoder.num_key_value_heads = dflash2.num_key_value_heads;
  decoder.head_size = dflash2.head_size;
  // The drafter owns its own K/V pool and never builds a PagedKeyValueCache, so the target's paged
  // scale templates must not survive into the projected decoder config.
  decoder.inputs.past_key_scale_names.clear();
  decoder.inputs.past_value_scale_names.clear();
  decoder.outputs.present_key_scale_names.clear();
  decoder.outputs.present_value_scale_names.clear();
  decoder.state_groups.reset();
  decoder.sliding_window.reset();
  return projected;
}

ONNXTensorElementDataType ValidateBlockDrafterModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size) {
  const auto& dflash2 = config.model.dflash2;
  // Dflash2Drafter::AllocateCache() builds one unquantized K/V tensor pair per layer and binds only
  // past_key_names/past_value_names, so a configured scale template would silently leave a drafter
  // graph input unbound. Reject it here rather than at session run time.
  for (const auto* scale_template : {&dflash2.inputs.past_key_scale_names,
                                     &dflash2.inputs.past_value_scale_names,
                                     &dflash2.outputs.present_key_scale_names,
                                     &dflash2.outputs.present_value_scale_names}) {
    if (!scale_template->empty()) {
      throw std::runtime_error(
          "A per-token quantized block-drafter cache is not supported: remove the "
          "model.dflash2 scale name templates.");
    }
  }
  const auto& target_aux_output = dflash2.main_aux_hidden_states;
  if (target_aux_output.empty() || !target_metadata.HasOutput(target_aux_output)) {
    throw std::runtime_error(
        "model.dflash2.main_aux_hidden_states must name a main-model output.");
  }

  const auto& drafter_aux_input = dflash2.inputs.aux_hidden_states;
  if (drafter_aux_input.empty() || !drafter_metadata.HasInput(drafter_aux_input)) {
    throw std::runtime_error(
        "model.dflash2.inputs.aux_hidden_states must name a drafter-model input.");
  }

  const auto target_aux_shape = target_metadata.GetOutputShape(target_aux_output);
  const auto drafter_aux_shape = drafter_metadata.GetInputShape(drafter_aux_input);
  if (target_aux_shape.size() != 2 || target_aux_shape[0] >= 0 || target_aux_shape[1] <= 0 ||
      drafter_aux_shape.size() != 2 || drafter_aux_shape[0] >= 0 || drafter_aux_shape[1] <= 0 ||
      target_aux_shape[1] != drafter_aux_shape[1]) {
    throw std::runtime_error(
        "DFlash 2 requires matching 2-D auxiliary hidden-state tensors with dynamic rows and a "
        "static width.");
  }
  if (target_metadata.GetOutputDataType(target_aux_output) !=
      drafter_metadata.GetInputDataType(drafter_aux_input)) {
    throw std::runtime_error(
        "DFlash 2 requires matching auxiliary hidden-state tensor types.");
  }

  const auto& inputs = dflash2.inputs;
  std::unordered_set<std::string> input_names;
  for (const auto* name : {&inputs.q_row_map, &inputs.qkv_row_map,
                           &inputs.block_row_index, &inputs.cumulative_sequence_lengths,
                           &inputs.past_sequence_lengths}) {
    // A drafter that projects Q from the same packed rows as K/V has no use for `q_row_map`.
    if (name == &inputs.q_row_map && !drafter_metadata.HasInput(*name)) continue;
    RequireTensor(drafter_metadata, *name, true, Ort::TypeToTensorType<int32_t>, 1);
    if (drafter_metadata.GetInputShape(*name)[0] >= 0 || !input_names.insert(*name).second) {
      throw std::runtime_error(
          "model.dflash2 packed vector inputs must have dynamic lengths and unique names.");
    }
  }
  if (!inputs.anchor_row_index.empty()) {
    RequireTensor(drafter_metadata, inputs.anchor_row_index, true, Ort::TypeToTensorType<int32_t>, 1);
    if (drafter_metadata.GetInputShape(inputs.anchor_row_index)[0] >= 0 ||
        !input_names.insert(inputs.anchor_row_index).second) {
      throw std::runtime_error(
          "model.dflash2 anchor_row_index must have a dynamic length and a unique name.");
    }
  }
  RequireTensor(drafter_metadata, inputs.input_ids, true,
                Ort::TypeToTensorType<int64_t>, 1);
  if (drafter_metadata.GetInputShape(inputs.input_ids)[0] >= 0 ||
      !input_names.insert(inputs.input_ids).second) {
    throw std::runtime_error(
        "model.dflash2 input_ids must have a dynamic length and a unique name.");
  }
  RequireTensor(drafter_metadata, inputs.block_table, true,
                Ort::TypeToTensorType<int32_t>, 2);
  const auto block_table_shape = drafter_metadata.GetInputShape(inputs.block_table);
  if (block_table_shape[0] >= 0 || block_table_shape[1] >= 0 ||
      !input_names.insert(inputs.block_table).second) {
    throw std::runtime_error(
        "model.dflash2 block_table must have two dynamic dimensions and a unique name.");
  }
  if (!inputs.attention_metadata.empty()) {
    RequireTensor(drafter_metadata, inputs.attention_metadata, true,
                  Ort::TypeToTensorType<int32_t>, 1);
    const auto metadata_shape = drafter_metadata.GetInputShape(inputs.attention_metadata);
    if (metadata_shape[0] != 3 || !input_names.insert(inputs.attention_metadata).second) {
      throw std::runtime_error(
          "model.dflash2 attention_metadata must contain three values and have a unique name.");
    }
  }
  if (!input_names.insert(inputs.aux_hidden_states).second) {
    throw std::runtime_error("model.dflash2 input names must be unique.");
  }
  if (!config.model.embedding.filename.empty() &&
      (inputs.embeddings.empty() || !input_names.insert(inputs.embeddings).second)) {
    throw std::runtime_error("model.dflash2 embedding input must have a unique non-empty name.");
  }

  ONNXTensorElementDataType cache_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  std::unordered_set<std::string> cache_output_names;
  for (int layer = 0; layer < dflash2.num_hidden_layers; ++layer) {
    const std::array<std::pair<std::string, std::string>, 2> cache_names{
        std::pair{ComposeKeyValueName(dflash2.inputs.past_key_names, layer),
                  ComposeKeyValueName(dflash2.outputs.present_key_names, layer)},
        std::pair{ComposeKeyValueName(dflash2.inputs.past_value_names, layer),
                  ComposeKeyValueName(dflash2.outputs.present_value_names, layer)}};
    for (const auto& [input_name, output_name] : cache_names) {
      if (!input_names.insert(input_name).second ||
          !cache_output_names.insert(output_name).second) {
        throw std::runtime_error("DFlash 2 cache input and output names must be unique.");
      }
      if (!drafter_metadata.HasInput(input_name) || !drafter_metadata.HasOutput(output_name)) {
        throw std::runtime_error("DFlash 2 requires every configured cache input and output.");
      }
      const auto input_shape = drafter_metadata.GetInputShape(input_name);
      const auto output_shape = drafter_metadata.GetOutputShape(output_name);
      const auto valid_shape = [&](const std::vector<int64_t>& shape) {
        return shape.size() == 4 && shape[0] < 0 &&
               shape[1] == static_cast<int64_t>(paged_block_size) &&
               shape[2] == dflash2.num_key_value_heads && shape[3] == dflash2.head_size;
      };
      if (!valid_shape(input_shape) || !valid_shape(output_shape) || input_shape != output_shape) {
        throw std::runtime_error(
            "DFlash 2 cache tensors must have matching 4-D paged-cache geometry.");
      }
      const auto input_type = drafter_metadata.GetInputDataType(input_name);
      const auto output_type = drafter_metadata.GetOutputDataType(output_name);
      const bool supported_type = input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ||
                                  input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
      if (input_type != output_type ||
          (cache_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED && input_type != cache_type) ||
          !supported_type) {
        throw std::runtime_error(
            "DFlash 2 cache tensors must have one supported floating-point element type.");
      }
      cache_type = input_type;
    }
  }

  const auto& candidate_ids = dflash2.outputs.candidate_ids;
  const auto& scores = dflash2.outputs.scores;
  if (!cache_output_names.insert(candidate_ids).second ||
      !cache_output_names.insert(scores).second ||
      !drafter_metadata.HasOutput(candidate_ids) || !drafter_metadata.HasOutput(scores)) {
    throw std::runtime_error(
        "DFlash 2 requires unique configured candidate, score, and cache outputs.");
  }
  const auto candidate_shape = drafter_metadata.GetOutputShape(candidate_ids);
  const auto score_shape = drafter_metadata.GetOutputShape(scores);
  if (drafter_metadata.GetOutputDataType(candidate_ids) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
      candidate_shape.size() != 3 || candidate_shape[0] >= 0 ||
      candidate_shape[1] != dflash2.num_draft_tokens ||
      candidate_shape[2] != dflash2.selector_top_k ||
      drafter_metadata.GetOutputDataType(scores) != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      score_shape.size() != 4 || score_shape[0] >= 0 ||
      candidate_shape[0] != score_shape[0] ||
      score_shape[1] != dflash2.num_draft_tokens ||
      score_shape[2] != dflash2.selector_top_k || score_shape[3] != dflash2.selector_top_k) {
    throw std::runtime_error(
        "DFlash 2 candidate and score outputs do not match the configured lattice geometry.");
  }
  return cache_type;
}

BlockDrafterModel::BlockDrafterModel(
    std::unique_ptr<Config> config, OrtEnv& ort_env,
    std::shared_ptr<CpuEmbedding> cpu_embedding,
    const std::function<void(OrtSessionOptions&)>& configure_session_options,
    bool is_session_recreation)
    : Model{std::move(config)}, cpu_embedding_{std::move(cpu_embedding)} {
  if (configure_session_options && session_options_) {
    configure_session_options(*session_options_);
  }
  session_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get(), is_session_recreation);
  session_info_.Add(*session_);
  if (cpu_embedding_) {
    cpu_embedding_->ValidateConsumer(session_info_, config_->model.dflash2.inputs.embeddings);
  } else if (!config_->model.embedding.filename.empty()) {
    throw std::runtime_error("DFlash CPU embedding requires the target's shared embedding session.");
  }
}

std::unique_ptr<State> BlockDrafterModel::CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const {
  throw std::logic_error("The block drafter is driven by the Engine and has no State.");
}

BlockDrafter::CacheDescription BlockDrafter::DescribeCache(const Config& config) {
  const auto& drafter = config.model.dflash2;
  if (drafter.filename.empty()) return {};
  CacheDescription description;
  description.layout = drafter.sliding_window > 0 ? CacheDescription::Layout::Ring
                                                  : CacheDescription::Layout::TargetSized;
  if (drafter.IsDSpark()) {
    description.unsupported_prefix_reason =
        "Prefix caching does not yet support an Engine-hosted DSpark drafter.";
  } else if (drafter.sliding_window < 0) {
    description.unsupported_prefix_reason = "Block-drafter prefix caching requires a non-negative sliding window.";
  } else {
    description.prefix_reuse = description.layout == CacheDescription::Layout::Ring
                                   ? CacheDescription::PrefixReuse::Snapshot
                                   : CacheDescription::PrefixReuse::TargetBlocks;
  }
  return description;
}

size_t BlockDrafter::BytesPerBlock(const Config& config, size_t paged_block_size,
                                   ONNXTensorElementDataType cache_type) {
  const auto& dflash2 = config.model.dflash2;
  if (dflash2.filename.empty()) {
    return 0;
  }
  size_t elements = CheckedMultiply(size_t{2}, static_cast<size_t>(dflash2.num_hidden_layers),
                                    "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, paged_block_size, "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, static_cast<size_t>(dflash2.num_key_value_heads),
                             "DFlash 2 cache elements");
  elements = CheckedMultiply(elements, static_cast<size_t>(dflash2.head_size),
                             "DFlash 2 cache elements");
  return CheckedMultiply(elements, Ort::SizeOf(cache_type), "DFlash 2 cache bytes");
}

size_t BlockDrafter::PoolBlocks(const Config& config, size_t paged_block_size,
                                size_t max_batch_size) {
  const auto& dflash2 = config.model.dflash2;
  if (DescribeCache(config).layout != CacheDescription::Layout::Ring) {
    // Full attention is sized against the target's block count through BytesPerBlock().
    return 0;
  }
  if (paged_block_size == 0) {
    throw std::runtime_error("The DFlash 2 paged cache block size must be positive.");
  }
  // The window bounds what a query block can ever read, so a request only needs a ring long enough
  // to hold that window plus the block itself, whatever its context length.
  const size_t positions = CheckedAdd(
      static_cast<size_t>(dflash2.sliding_window),
      CheckedMultiply(size_t{2}, static_cast<size_t>(dflash2.block_size),
                      "DFlash 2 cache ring positions"),
      "DFlash 2 cache ring positions");
  const size_t rounded_blocks = positions / paged_block_size +
                                static_cast<size_t>(positions % paged_block_size != 0);
  const size_t ring = CheckedAdd(rounded_blocks, size_t{1}, "DFlash 2 cache ring blocks");
  return CheckedMultiply(std::max(max_batch_size, size_t{1}), ring,
                         "DFlash 2 cache block count");
}

size_t BlockDrafter::PoolBytes(const Config& config, size_t paged_block_size,
                               size_t pool_blocks, ONNXTensorElementDataType cache_type) {
  return CheckedMultiply(pool_blocks, BytesPerBlock(config, paged_block_size, cache_type),
                         "Block-drafter cache bytes");
}

size_t BlockDrafter::PrefixCheckpointBytes(const Config& config, size_t paged_block_size,
                                           ONNXTensorElementDataType cache_type) {
  return PoolBytes(config, paged_block_size, PoolBlocks(config, paged_block_size, 1), cache_type);
}

size_t BlockDrafter::FullAttentionPoolBlocks(size_t target_blocks, size_t paged_block_size,
                                             size_t query_block_size,
                                             size_t max_batch_size) {
  if (paged_block_size == 0 || query_block_size == 0) {
    throw std::runtime_error("DFlash 2 block sizes must be positive.");
  }
  const size_t spill_blocks = (query_block_size - 1) / paged_block_size + 1;
  return CheckedAdd(
      target_blocks,
      CheckedMultiply(max_batch_size, spill_blocks, "DFlash 2 query spill blocks"),
      "DFlash 2 full-attention cache pool blocks");
}

size_t BlockDrafter::FullAttentionReservedBytes(size_t paged_block_size,
                                                size_t query_block_size,
                                                size_t max_batch_size,
                                                size_t bytes_per_block) {
  const size_t spill_blocks = FullAttentionPoolBlocks(
      0, paged_block_size, query_block_size, max_batch_size);
  return CheckedMultiply(spill_blocks, bytes_per_block,
                         "DFlash 2 query spill bytes");
}

size_t BlockDrafter::EmbeddingReservedBytes(size_t max_batch_size, size_t query_block_size,
                                            size_t hidden_size, ONNXTensorElementDataType type) {
  const size_t rows = CheckedMultiply(max_batch_size, query_block_size, "DFlash 2 embedding rows");
  const size_t elements = CheckedMultiply(rows, hidden_size, "DFlash 2 embedding elements");
  const size_t bytes = CheckedMultiply(elements, Ort::SizeOf(type), "DFlash 2 embedding bytes");
  return CheckedMultiply(bytes, 3, "DFlash 2 embedding growth reservation");
}

BlockDrafter::BlockDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                           size_t num_blocks, size_t max_requests, bool fixed_single_request)
    : fixed_single_request_{fixed_single_request},
      model_{std::move(model)},
      config_{model_->config_->model.dflash2},
      paged_block_size_{paged_block_size},
      num_blocks_{num_blocks},
      max_requests_{max_requests} {
  if (paged_block_size_ == 0 || num_blocks_ == 0 || max_requests_ == 0) {
    throw std::runtime_error("The DFlash 2 drafter needs a non-empty paged cache pool.");
  }
  if (num_blocks_ > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error("The DFlash 2 drafter cache exceeds the int32 block-id range.");
  }
  query_spill_blocks_ = (static_cast<size_t>(config_.block_size) - 1) / paged_block_size_ + 1;
  // Widths are bucketed up to the longest sequence the model can hold, so the bucket ladder is
  // logarithmic in the context length rather than one width per block boundary. The proposal's
  // full query block can extend beyond the committed context near the session limit.
  const size_t context_length =
      static_cast<size_t>(std::max(model_->config_->model.context_length, 1));
  max_block_table_columns_ = Dflash2GraphBlockTableColumnLimit(
      context_length, paged_block_size_, static_cast<size_t>(config_.block_size));
  graph_capture_enabled_ =
      IsGraphCaptureEnabled(model_->config_->model.decoder.session_options);
  if (config_.sliding_window > 0) {
    // Positions older than this are masked out of every query row, so they are never ingested and
    // the ring may alias them.
    context_window_ = static_cast<size_t>(config_.sliding_window) +
                      static_cast<size_t>(config_.block_size);
    ring_blocks_ =
        (context_window_ + static_cast<size_t>(config_.block_size) + paged_block_size_ - 1) /
            paged_block_size_ +
        1;
  }
  if (fixed_single_request_ && context_window_ == 0) {
    throw std::runtime_error("Fixed DFlash2 requests require a windowed drafter.");
  }
  if (Ort::runtime_api_version >= 32) {
    for (const auto& entry : model_->config_->model.decoder.session_options.config_entries) {
      if (entry.first == "session.paged_attention.skip_input_sanitizer") {
        fixed_padding_enabled_ = entry.second == "1";
      }
    }
  }

  const auto& inputs = config_.inputs;
  has_q_row_map_ = model_->session_info_.HasInput(inputs.q_row_map);
  aux_type_ = model_->session_info_.GetInputDataType(inputs.aux_hidden_states);
  const auto aux_shape = model_->session_info_.GetInputShape(inputs.aux_hidden_states);
  if (aux_shape.size() != 2 || aux_shape[1] <= 0) {
    throw std::runtime_error("model.dflash2 expects a 2-D aux_hidden_states input with a static width.");
  }
  aux_hidden_size_ = static_cast<size_t>(aux_shape[1]);

  AllocateCache();

  free_blocks_.resize(num_blocks_);
  std::iota(free_blocks_.rbegin(), free_blocks_.rend(), int32_t{0});

  run_options_ = OrtRunOptions::Create();
  if (model_->config_->model.decoder.run_options) {
    for (const auto& entry : *model_->config_->model.decoder.run_options) {
      if (entry.first != "gpu_graph_id") {
        run_options_->AddConfigEntry(entry.first.c_str(), entry.second.c_str());
      }
    }
  }
  if (fixed_single_request_) {
    const size_t block_size = static_cast<size_t>(config_.block_size);
    const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens);
    const size_t top_k = static_cast<size_t>(config_.selector_top_k);
    const size_t max_ctx_rows =
        ((std::max(context_window_, block_size) + block_size - 1) / block_size + 1) * block_size;
    constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
    auto device = model_->p_device_inputs_;
    StepTensor(step_tensors_.packed_aux, device, aux_type_,
               {static_cast<int64_t>(max_ctx_rows), static_cast<int64_t>(aux_hidden_size_)});
    StepTensor(step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
               {static_cast<int64_t>(block_size)});
    if (has_q_row_map_) {
      StepTensor(step_tensors_.q_row_map, device, int32_type,
                 {static_cast<int64_t>(max_ctx_rows + block_size)});
    }
    StepTensor(step_tensors_.qkv_row_map, device, int32_type,
               {static_cast<int64_t>(max_ctx_rows + block_size)});
    StepTensor(step_tensors_.block_row_index, device, int32_type,
               {static_cast<int64_t>(block_size)});
    if (!config_.inputs.anchor_row_index.empty()) {
      StepTensor(step_tensors_.anchor_row_index, device, int32_type, {1});
    }
    StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type, {2});
    StepTensor(step_tensors_.past_sequence_lengths, device, int32_type, {1});
    StepTensor(step_tensors_.block_table, device, int32_type,
               {1, static_cast<int64_t>(max_block_table_columns_)});
    StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU), int32_type, {3});

    // Pack the 7 per-step metadata inputs for the fixed 8-row decode graph into one 16B-aligned buffer:
    // [0..15]: input_ids (int64[8]), [16..23]: block_row_index (int32[8]), [24..27]: anchor_row_index (int32[1], padded),
    // [28..31]: cumulative_sequence_lengths (int32[2], padded), [32..35]: past_sequence_lengths (int32[1], padded),
    // [36..51]: q_row_map (int32[16]), [52..67]: qkv_row_map (int32[16]).
    const size_t fixed_tokens = 2 * block_size;
    const size_t total_int32 = 2 * block_size + block_size + 4 + 4 + 4 + 2 * fixed_tokens;
    step_tensors_.fixed_inputs_span = device->Allocate<int32_t>(total_int32);
    step_tensors_.fixed_inputs_span.CpuSpan();
    int32_t* base = step_tensors_.fixed_inputs_span.Span().data();
    const auto& mem_info = device->GetAllocator().GetInfo();
    auto make_view = [&](void* ptr, size_t bytes, std::span<const int64_t> shape, ONNXTensorElementDataType dtype) {
      auto t = std::make_unique<Tensor>(OrtValue::CreateTensor(mem_info, ptr, bytes, shape, dtype));
      t->p_device_ = device;
      return t;
    };
    const std::array<int64_t, 1> block_shape{static_cast<int64_t>(block_size)};
    const std::array<int64_t, 1> one_shape{1};
    const std::array<int64_t, 1> two_shape{2};
    const std::array<int64_t, 1> tok_shape{static_cast<int64_t>(fixed_tokens)};
    step_tensors_.fixed_input_ids = make_view(
        base, block_size * sizeof(int64_t), block_shape, Ort::TypeToTensorType<int64_t>);
    step_tensors_.fixed_block_row_index = make_view(
        base + 2 * block_size, block_size * sizeof(int32_t), block_shape, int32_type);
    step_tensors_.fixed_anchor_row_index = make_view(
        base + 3 * block_size, sizeof(int32_t), one_shape, int32_type);
    step_tensors_.fixed_cumulative_sequence_lengths = make_view(
        base + 3 * block_size + 4, 2 * sizeof(int32_t), two_shape, int32_type);
    step_tensors_.fixed_past_sequence_lengths = make_view(
        base + 3 * block_size + 8, sizeof(int32_t), one_shape, int32_type);
    step_tensors_.fixed_q_row_map = make_view(
        base + 3 * block_size + 12, fixed_tokens * sizeof(int32_t), tok_shape, int32_type);
    step_tensors_.fixed_qkv_row_map = make_view(
        base + 3 * block_size + 12 + fixed_tokens, fixed_tokens * sizeof(int32_t), tok_shape, int32_type);

    const size_t cand_words = num_spec * top_k;
    const size_t cand_stride = (cand_words + 3) & ~size_t{3};
    const size_t score_words = num_spec * top_k * top_k;
    step_tensors_.fixed_outputs_span = device->Allocate<uint32_t>(cand_stride + score_words);
    step_tensors_.fixed_outputs_span.CpuSpan();
    uint32_t* out_base = step_tensors_.fixed_outputs_span.Span().data();
    const std::array<int64_t, 3> cand_shape{1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k)};
    const std::array<int64_t, 4> score_shape{1, static_cast<int64_t>(num_spec), static_cast<int64_t>(top_k),
                                             static_cast<int64_t>(top_k)};
    step_tensors_.candidate_ids = make_view(
        out_base, cand_words * sizeof(int32_t), cand_shape, int32_type);
    step_tensors_.scores = make_view(
        out_base + cand_stride, score_words * sizeof(float), score_shape, Ort::TypeToTensorType<float>);
  }
  // The annotation id is chosen per step: proposal tensors keep stable addresses between growth
  // events, but their shapes track the accepted-token count and the context length.
}

BlockDrafter::~BlockDrafter() {
  ReleaseCapturedGraphs();
}

void BlockDrafter::InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> snapshot_cache) {
  if (!snapshot_cache) {
    throw std::invalid_argument("DFlash prefix snapshots require a non-null snapshot cache.");
  }
  if (prefix_snapshot_cache_ || !requests_.empty()) {
    throw std::logic_error("The DFlash snapshot cache must be initialized once before tracking requests.");
  }
  prefix_snapshot_cache_ = std::move(snapshot_cache);
}

Tensor& Dflash2StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                          ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                          bool* reallocated, std::unique_ptr<Tensor>* displaced) {
  size_t elements = 1;
  for (const int64_t dimension : shape) {
    elements = CheckedMultiply(elements, static_cast<size_t>(dimension), "DFlash 2 proposal tensor");
  }
  const size_t bytes = CheckedMultiply(elements, Ort::SizeOf(type), "DFlash 2 proposal tensor");
  // A static Tensor rejects a shape larger than the buffer it already owns, and it keeps the element
  // type it was constructed with, so either one changing has to start a new buffer. Every other step
  // reshapes a view over the buffer it kept.
  size_t capacity = bytes;
  if (!slot || slot->type_ != type || slot->bytes_ < bytes) {
    // A full-attention drafter's block table gains a column every `paged_block_size` committed
    // tokens, so sizing a new buffer to exactly this step's shape would allocate again a few steps
    // later, forever. Doubling amortizes that to O(log positions) allocations per request.
    const size_t previous_bytes = slot ? slot->bytes_ : 0;
    if (previous_bytes <= std::numeric_limits<size_t>::max() / 2) {
      capacity = std::max(bytes, previous_bytes * 2);
    }
    auto replacement = std::make_unique<Tensor>(device, type);
    replacement->CreateTensor(shape, /*make_static=*/true, std::max<size_t>(capacity, 1));
    if (displaced) {
      *displaced = std::move(slot);
    }
    slot = std::move(replacement);
    if (reallocated) {
      *reallocated = true;
    }
    return *slot;
  }
  slot->CreateTensor(shape, /*make_static=*/true, std::max<size_t>(capacity, 1));
  return *slot;
}

Tensor& BlockDrafter::StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                                 ONNXTensorElementDataType type,
                                 const std::vector<int64_t>& shape) {
  bool reallocated = false;
  std::unique_ptr<Tensor> displaced;
  Tensor& tensor = Dflash2StepTensor(slot, device, type, shape, &reallocated, &displaced);
  if (reallocated) {
    ReleaseCapturedGraphs();
    if (displaced) {
      model_->p_device_->Synchronize();
      staging_.Forget(displaced.get());
    }
    ++buffer_generation_;
  }
  return tensor;
}

DeviceSpan<uint8_t> BlockDrafter::Staging(Tensor& tensor) {
  return staging_.Acquire(*tensor.p_device_, &tensor, tensor.GetMutableRawData(), tensor.bytes_,
                          tensor.GetElementCount() * Ort::SizeOf(tensor.type_));
}

void BlockDrafter::ReleaseCapturedGraphs() noexcept {
#if ORT_API_VERSION >= 27
  if (model_ && model_->session_) {
    graph_ids_.ForEachAssignedId([this](int annotation_id) {
      try {
        model_->session_->ReleaseCapturedGraph(annotation_id);
      } catch (...) {
        if (g_log.enabled && g_log.graph_capture) {
          Log("graph_capture") << "ReleaseCapturedGraph(id=" << annotation_id << ") failed"
                               << std::endl;
        }
      }
    });
  }
#endif
  graph_ids_.Clear();
}

bool Dflash2CanJoin(bool draft_eligible, size_t first_position, size_t context_window) noexcept {
  return draft_eligible && (first_position == 0 || context_window != 0);
}

bool Dflash2GraphCaptureAllowed(bool enabled, bool uniform_ingest,
                                size_t max_blocks, size_t max_columns) noexcept {
  return enabled && uniform_ingest && max_blocks <= max_columns;
}

bool Dflash2PinsBlockTableWidth(bool capture_enabled, bool windowed, bool pinned_policy,
                                bool device_selection) noexcept {
  return capture_enabled && windowed && (pinned_policy || device_selection);
}

bool Dflash2CapturesPinnedStep(bool drafts_wanted, size_t num_ctx_rows, size_t block_size,
                               size_t served, bool device_selection) noexcept {
  return drafts_wanted && num_ctx_rows <= block_size * served && (!device_selection || served == 1);
}

void BlockDrafter::AllocateCache() {
  const size_t layers = static_cast<size_t>(config_.num_hidden_layers);
  const std::vector<int64_t> shape{static_cast<int64_t>(num_blocks_),
                                   static_cast<int64_t>(paged_block_size_),
                                   config_.num_key_value_heads,
                                   config_.head_size};
  cache_type_ = model_->session_info_.GetInputDataType(
      ComposeKeyValueName(config_.inputs.past_key_names, 0));
  for (size_t layer = 0; layer < layers; ++layer) {
    for (const auto* pattern : {&config_.inputs.past_key_names, &config_.inputs.past_value_names}) {
      cache_input_names_.push_back(ComposeKeyValueName(*pattern, static_cast<int>(layer)));
      auto cache = std::make_unique<Tensor>(model_->p_device_kvcache_, cache_type_);
      cache->CreateTensor(shape);
      cache->GetByteSpan().Zero();
      caches_.push_back(std::move(cache));
    }
    cache_output_names_.push_back(ComposeKeyValueName(config_.outputs.present_key_names, static_cast<int>(layer)));
    cache_output_names_.push_back(ComposeKeyValueName(config_.outputs.present_value_names, static_cast<int>(layer)));
  }
}

void BlockDrafter::UseTargetBlockTables(size_t target_pool_blocks) {
  if (ring_blocks_ != 0 || target_pool_blocks == 0 || !requests_.empty() ||
      target_pool_blocks >= num_blocks_ ||
      num_blocks_ - target_pool_blocks != max_requests_ * query_spill_blocks_) {
    throw std::invalid_argument("DFlash 2 target-mapped cache has incompatible geometry.");
  }
  target_pool_blocks_ = target_pool_blocks;
  target_generation_ = std::make_shared<int>(0);
  // Only query spills are private; target block ownership protects both pools' prefix rows.
  free_blocks_.resize(num_blocks_ - target_pool_blocks_);
  std::iota(free_blocks_.begin(), free_blocks_.end(), static_cast<int32_t>(target_pool_blocks_));
}

bool BlockDrafter::Admit(const Feed& feed) {
  if (requests_.find(feed.request) != requests_.end()) {
    return true;
  }
  if (UsesTargetBlockTables()) {
    if (feed.first_position != 0 &&
        (!feed.prefix_checkpoint || !feed.prefix_checkpoint->target_mapped ||
         !feed.prefix_checkpoint->IsResident() ||
         feed.prefix_checkpoint->token_count != feed.first_position ||
         feed.prefix_checkpoint->target_generation.lock() != target_generation_)) {
      ++admission_misses_;
      return false;
    }
    if (requests_.size() >= max_requests_ || free_blocks_.size() < query_spill_blocks_) {
      throw std::logic_error("DFlash 2 target-mapped admission exceeds the target batch capacity.");
    }
    RequestState state;
    state.cached_positions = feed.first_position;
    state.spill_blocks.assign(free_blocks_.end() - query_spill_blocks_, free_blocks_.end());
    requests_.emplace(feed.request, std::move(state));
    free_blocks_.resize(free_blocks_.size() - query_spill_blocks_);
    return true;
  }
  if (feed.draft_eligible && feed.first_position != 0 && RestorePrefix(feed)) {
    return true;
  }
  if (feed.first_position != 0 && feed.prefix_checkpoint &&
      feed.prefix_checkpoint->state != PrefixSnapshotCache::State::Evicted) {
    return false;
  }
  if (!Dflash2CanJoin(feed.draft_eligible, feed.first_position,
                      UsesContextWindowForJoin() ? context_window_ : 0)) {
    return false;
  }
  // Requests that arrive when the ring pool is full decode without DFlash 2 drafts instead of
  // taking the whole drafter down.
  if (ring_blocks_ != 0) {
    if (free_blocks_.size() < ring_blocks_) {
      ++admission_misses_;
      return false;
    }
    // Claim the whole ring now so a second new request in the same step sees the smaller pool.
    auto& state = requests_[feed.request];
    state.cached_positions = feed.first_position;
    state.context_start = feed.first_position;
    EnsureBlocks(state, 0);
    return true;
  }
  // A full-attention pool only mirrors the target's blocks plus one query-block spill per sized
  // request, and requests that are resident but idle keep both. Admitting past that bound would
  // let a later step exhaust the pool mid-proposal, which fails the whole drafter rather than one
  // request, so refuse here the way the windowed drafter refuses a ring.
  if (requests_.size() >= max_requests_ || free_blocks_.size() < query_spill_blocks_) {
    ++admission_misses_;
    return false;
  }
  requests_.emplace(feed.request, RequestState{});
  return true;
}

bool BlockDrafter::HasContext(const RequestState& state, size_t end_position) const noexcept {
  return state.context_start == 0 ||
         (context_window_ != 0 && end_position >= state.context_start &&
          end_position - state.context_start >= context_window_);
}

bool BlockDrafter::CanCapturePrefix(const Request* request, size_t token_count) const {
  const auto it = requests_.find(request);
  if (UsesTargetBlockTables()) {
    return token_count != 0 && token_count % paged_block_size_ == 0 &&
           it != requests_.end() && it->second.cached_positions == token_count;
  }
  return ring_blocks_ != 0 && it != requests_.end() &&
         it->second.cached_positions == token_count &&
         HasContext(it->second, token_count) &&
         it->second.blocks.size() == ring_blocks_;
}

std::shared_ptr<const Dflash2PrefixCheckpoint> BlockDrafter::CapturePrefix(
    const Request* request, size_t token_count,
    std::shared_ptr<const PagedWindowPrefixCheckpoint> target_window) {
  if (UsesTargetBlockTables()) {
    if (!CanCapturePrefix(request, token_count)) return nullptr;
    auto checkpoint = std::make_shared<Dflash2PrefixCheckpoint>();
    checkpoint->token_count = token_count;
    checkpoint->target_mapped = true;
    checkpoint->target_generation = target_generation_;
    checkpoint->target_window = std::move(target_window);
    return checkpoint;
  }
  const auto& batching = model_->config_->engine.dynamic_batching;
  if (!CanCapturePrefix(request, token_count) || !batching ||
      !batching->prefix_caching.value_or(true) || batching->dflash2_max_snapshots == 0 ||
      !prefix_snapshot_cache_) {
    return nullptr;
  }
  const auto it = requests_.find(request);
  auto checkpoint = std::make_shared<Dflash2PrefixCheckpoint>();
  checkpoint->token_count = token_count;
  checkpoint->ring_blocks = ring_blocks_;
  checkpoint->type = cache_type_;
  for (const auto& cache : caches_) {
    auto shape = cache->GetShape();
    shape.front() = static_cast<int64_t>(ring_blocks_);
    checkpoint->shapes.push_back(std::move(shape));
  }
  const size_t component_limit =
      std::min(batching->dflash2_max_snapshots, batching->max_batch_size);
  const auto start = std::chrono::steady_clock::now();
  try {
    const std::string snapshot_component{ConfigSection()};
    if (!prefix_snapshot_cache_->Allocate(
            checkpoint, model_->p_device_kvcache_, snapshot_component, component_limit)) {
      return nullptr;
    }
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(ring_blocks_);
    for (size_t layer = 0; layer < caches_.size(); ++layer) {
      const size_t block_bytes = caches_[layer]->GetByteSpan().size() / num_blocks_;
      for (size_t block = 0; block < ring_blocks_; ++block) {
        ranges[block] = {block * block_bytes,
                         static_cast<size_t>(it->second.blocks[block]) * block_bytes, block_bytes};
      }
      checkpoint->Write(layer, *caches_[layer], ranges);
    }
    checkpoint->Flush();
  } catch (const std::system_error& error) {
    model_->p_device_kvcache_->Synchronize();
    WarnSnapshotFailure("capture", error);
    return nullptr;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
  model_->p_device_kvcache_->Synchronize();
  LogSnapshotTransfer("capture", *checkpoint, start);
  return checkpoint;
}

bool BlockDrafter::RestorePrefix(const Feed& feed) {
  const auto& checkpoint = feed.prefix_checkpoint;
  if (!checkpoint || checkpoint->state != PrefixSnapshotCache::State::Resident ||
      checkpoint->token_count != feed.first_position ||
      checkpoint->ring_blocks != ring_blocks_ ||
      checkpoint->shapes.size() != caches_.size() ||
      free_blocks_.size() < ring_blocks_) {
    if (checkpoint && free_blocks_.size() < ring_blocks_) {
      ++admission_misses_;
    }
    return false;
  }
  for (size_t layer = 0; layer < caches_.size(); ++layer) {
    auto shape = caches_[layer]->GetShape();
    shape.front() = static_cast<int64_t>(ring_blocks_);
    if (checkpoint->type != cache_type_ || checkpoint->shapes[layer] != shape) {
      throw std::logic_error("DFlash 2 prefix checkpoint has incompatible cache geometry.");
    }
    if (checkpoint->tier != PrefixSnapshotCache::Tier::Disk &&
        (checkpoint->caches.size() != caches_.size() || !checkpoint->caches[layer] ||
         checkpoint->caches[layer]->GetShape().empty())) {
      throw std::logic_error("DFlash 2 prefix checkpoint has an invalid cache tensor.");
    }
  }
  const auto start = std::chrono::steady_clock::now();
  try {
    RequestState state;
    state.blocks.reserve(ring_blocks_);
    for (size_t i = 0; i < ring_blocks_; ++i) {
      state.blocks.push_back(free_blocks_[free_blocks_.size() - ring_blocks_ + i]);
    }
    std::vector<PrefixSnapshotCache::Entry::Range> ranges(ring_blocks_);
    for (size_t layer = 0; layer < caches_.size(); ++layer) {
      const size_t block_bytes = caches_[layer]->GetByteSpan().size() / num_blocks_;
      for (size_t block = 0; block < ring_blocks_; ++block) {
        ranges[block] = {block * block_bytes,
                         static_cast<size_t>(state.blocks[block]) * block_bytes, block_bytes};
      }
      checkpoint->Read(layer, *caches_[layer], ranges);
    }
    model_->p_device_kvcache_->Synchronize();
    if (prefix_snapshot_cache_) prefix_snapshot_cache_->Touch(*checkpoint);
    state.cached_positions = feed.first_position;
    requests_.emplace(feed.request, std::move(state));
    free_blocks_.resize(free_blocks_.size() - ring_blocks_);
    LogSnapshotTransfer("restore", *checkpoint, start);
    return true;
  } catch (const std::system_error& error) {
    model_->p_device_kvcache_->Synchronize();
    if (prefix_snapshot_cache_) prefix_snapshot_cache_->Discard(*checkpoint);
    WarnSnapshotFailure("restore", error);
    ++admission_misses_;
    return false;
  } catch (const std::bad_alloc&) {
    model_->p_device_kvcache_->Synchronize();
    ++admission_misses_;
    return false;
  } catch (...) {
    model_->p_device_kvcache_->Synchronize();
    throw;
  }
}

void BlockDrafter::EnsureBlocks(
    RequestState& state, size_t positions,
    std::span<const std::shared_ptr<Block>> target_blocks) {
  const size_t needed =
      ring_blocks_ != 0 ? ring_blocks_ : (positions + paged_block_size_ - 1) / paged_block_size_;
  if (UsesTargetBlockTables()) {
    const size_t primary = std::min(needed, target_blocks.size());
    if (needed - primary > state.spill_blocks.size()) {
      throw std::logic_error("DFlash 2 target block table does not cover its context.");
    }
    state.blocks.resize(needed);
    for (size_t i = 0; i < primary; ++i) {
      if (!target_blocks[i] || target_blocks[i]->Id() >= target_pool_blocks_) {
        throw std::logic_error("DFlash 2 received an invalid target cache block.");
      }
      state.blocks[i] = static_cast<int32_t>(target_blocks[i]->Id());
    }
    std::copy_n(state.spill_blocks.begin(), needed - primary, state.blocks.begin() + primary);
    return;
  }
  while (state.blocks.size() < needed) {
    if (free_blocks_.empty()) {
      throw std::runtime_error("The DFlash 2 drafter's paged cache pool is exhausted.");
    }
    state.blocks.push_back(free_blocks_.back());
    free_blocks_.pop_back();
  }
}

void BlockDrafter::Release(const Request* request) {
  auto entry = requests_.find(request);
  if (entry == requests_.end()) {
    return;
  }
  const auto& blocks = UsesTargetBlockTables() ? entry->second.spill_blocks : entry->second.blocks;
  free_blocks_.insert(free_blocks_.end(), blocks.begin(), blocks.end());
  requests_.erase(entry);
}

void BlockDrafter::ReleaseAll() {
  requests_.clear();
  target_generation_.reset();
  step_tensors_.last_block_table_rings.clear();
  step_tensors_.last_block_table_columns = 0;
  free_blocks_.resize(num_blocks_ - target_pool_blocks_);
  if (UsesTargetBlockTables()) {
    std::iota(free_blocks_.begin(), free_blocks_.end(), static_cast<int32_t>(target_pool_blocks_));
    target_generation_ = std::make_shared<int>(0);
  } else {
    std::iota(free_blocks_.rbegin(), free_blocks_.rend(), int32_t{0});
  }
  for (auto& cache : caches_) {
    if (cache) cache->GetByteSpan().Zero();
  }
}

bool BlockDrafter::Propose(Tensor& aux_hidden_states, std::span<const Feed> feeds,
                           std::vector<std::vector<int32_t>>& drafts,
                           std::vector<std::vector<TargetTokenSelection>>* draft_distributions,
                           std::vector<BlockDrafterLattice>* lattices,
                           bool device_selection) {
  drafts.assign(feeds.size(), {});
  if (draft_distributions) {
    draft_distributions->assign(feeds.size(), {});
  }
  if (lattices) {
    lattices->resize(feeds.size());
    for (auto& lattice : *lattices) {
      lattice.top_k = 0;
      lattice.candidate_ids.clear();
      lattice.scores.clear();
    }
  }
  if (feeds.empty()) {
    return false;
  }

  const size_t block_size = static_cast<size_t>(config_.block_size);
  const size_t num_spec = static_cast<size_t>(config_.num_draft_tokens);
  const size_t top_k = static_cast<size_t>(config_.selector_top_k);

  // Only requests the ring pool can hold take part; the rest keep decoding without drafts.
  std::vector<size_t> served;
  served.reserve(feeds.size());
  for (size_t i = 0; i < feeds.size(); ++i) {
    if (Admit(feeds[i])) {
      served.push_back(i);
    }
  }
  if (served.empty()) {
    return false;
  }

  // Batch layout. Every served feed contributes its context rows so the drafter cache never
  // develops a hole; only the feeds that asked also contribute a query block.
  std::vector<size_t> block_feed_indices;
  for (const size_t i : served) {
    if (feeds[i].wants_drafts &&
        HasContext(requests_.at(feeds[i].request),
                   CheckedAdd(feeds[i].first_position, feeds[i].aux_row_count,
                              "DFlash 2 context end"))) {
      block_feed_indices.push_back(i);
    }
  }
  // The graph reshapes the query rows to [batch, block_size, hidden], so it needs at least one
  // block. When nothing is eligible, borrow the first served feed's slot and drop its lattice: the
  // block rows only write scratch K/V at positions a later step overwrites.
  const bool drafts_wanted = !block_feed_indices.empty();
  if (!drafts_wanted) {
    block_feed_indices.push_back(served.front());
  }
  std::vector<size_t> block_slot_of_feed(feeds.size(), block_feed_indices.size());
  for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
    block_slot_of_feed[block_feed_indices[slot]] = slot;
  }

  const size_t num_block_rows =
      CheckedMultiply(block_feed_indices.size(), block_size, "DFlash 2 block rows");
  CheckedMetadataValue(num_block_rows, "DFlash 2 block rows");
  size_t num_ctx_rows = 0;
  for (const size_t i : served) {
    num_ctx_rows = CheckedAdd(num_ctx_rows, feeds[i].aux_row_count, "DFlash 2 context rows");
  }

  PackedLayout layout;
  const size_t reserved_rows =
      CheckedAdd(num_ctx_rows, num_block_rows, "DFlash 2 packed rows");
  CheckedMetadataValue(reserved_rows, "DFlash 2 packed rows");
  layout.q_row_map.reserve(reserved_rows);
  layout.qkv_row_map.reserve(reserved_rows);
  layout.block_row_index.reserve(num_block_rows);
  layout.cumulative_sequence_lengths.reserve(served.size() + 1);
  layout.past_sequence_lengths.reserve(served.size());

  // Rows this step actually ingests, after a windowed drafter drops the ones its query block can
  // never read.
  std::vector<size_t> ingest_begin(feeds.size());
  std::vector<size_t> ingest_count(feeds.size());
  size_t ctx_row = 0;
  size_t max_blocks = 0;
  num_ctx_rows = 0;
  for (const size_t i : served) {
    const auto& feed = feeds[i];
    auto& state = requests_[feed.request];
    if (state.cached_positions != feed.first_position) {
      throw std::logic_error(
          "The DFlash 2 drafter's cached context is not contiguous with the target's step.");
    }

    size_t dropped = 0;
    if (context_window_ != 0 && feed.aux_row_count > context_window_) {
      dropped = feed.aux_row_count - context_window_;
    }
    ingest_begin[i] = CheckedAdd(feed.aux_row_begin, dropped, "DFlash 2 auxiliary row offset");
    ingest_count[i] = feed.aux_row_count - dropped;
    num_ctx_rows = CheckedAdd(num_ctx_rows, ingest_count[i], "DFlash 2 context rows");
  }
  // Only the total row count reaches the captured shape, so a step whose requests ingest differing
  // counts shares a shape with every other split that sums the same way. Under concurrency those
  // sums walk over a range far wider than the graph budget and almost none of them recur, so each
  // capture costs more than it ever returns. Restricting capture to uniform steps keeps the shape
  // ladder proportional to the per-request row count instead of the sum over requests.
  bool uniform_ingest = true;
  for (const size_t i : served) {
    if (ingest_count[i] != ingest_count[served.front()]) {
      uniform_ingest = false;
      break;
    }
  }
  CheckedMetadataValue(
      CheckedAdd(num_ctx_rows, num_block_rows, "DFlash 2 packed rows"),
      "DFlash 2 packed rows");

  for (const size_t i : served) {
    const auto& feed = feeds[i];
    auto& state = requests_[feed.request];
    const size_t first_position = CheckedAdd(
        feed.first_position, feed.aux_row_count - ingest_count[i],
        "DFlash 2 first position");

    const size_t slot = block_slot_of_feed[i];
    const bool has_block = slot < block_feed_indices.size();
    const size_t block_rows = has_block ? block_size : 0;
    const size_t query_len =
        CheckedAdd(ingest_count[i], block_rows, "DFlash 2 query length");
    if (query_len == 0) {
      throw std::logic_error("A DFlash 2 feed carries neither context nor a query block.");
    }
    const size_t total_positions =
        CheckedAdd(first_position, query_len, "DFlash 2 KV length");
    if (UsesTargetBlockTables() &&
        (CheckedAdd(feed.first_position, feed.aux_row_count, "DFlash 2 context length") +
         paged_block_size_ - 1) /
                paged_block_size_ >
            feed.target_blocks.size()) {
      throw std::logic_error("DFlash 2 target block table does not cover committed context.");
    }
    EnsureBlocks(state, total_positions, feed.target_blocks);
    max_blocks = std::max(
        max_blocks, (total_positions - 1) / paged_block_size_ + 1);

    // Context rows borrow the block's first query row; their attention output is discarded.
    const size_t first_block_row =
        CheckedMultiply(slot, block_size, "DFlash 2 block row index");
    const int32_t borrowed_q_row = has_block
                                       ? CheckedMetadataValue(first_block_row, "DFlash 2 query row")
                                       : 0;
    for (size_t row = 0; row < ingest_count[i]; ++row) {
      layout.q_row_map.push_back(borrowed_q_row);
      layout.qkv_row_map.push_back(CheckedMetadataValue(
          CheckedAdd(num_block_rows, CheckedAdd(ctx_row, row, "DFlash 2 context row"),
                     "DFlash 2 QKV row"),
          "DFlash 2 QKV row"));
    }
    for (size_t row = 0; row < block_rows; ++row) {
      layout.block_row_index.push_back(
          CheckedMetadataValue(layout.q_row_map.size(), "DFlash 2 packed row"));
      const int32_t block_row = CheckedMetadataValue(
          CheckedAdd(first_block_row, row, "DFlash 2 block row"), "DFlash 2 block row");
      layout.q_row_map.push_back(block_row);
      layout.qkv_row_map.push_back(block_row);
    }
    ctx_row = CheckedAdd(ctx_row, ingest_count[i], "DFlash 2 context row");

    layout.cumulative_sequence_lengths.push_back(
        CheckedMetadataValue(layout.q_row_map.size(), "DFlash 2 cumulative sequence length"));
    layout.past_sequence_lengths.push_back(
        CheckedMetadataValue(first_position, "DFlash 2 past sequence length"));
    const int32_t query_length = CheckedMetadataValue(query_len, "DFlash 2 query length");
    const int32_t kv_length = CheckedMetadataValue(total_positions, "DFlash 2 KV length");
    layout.max_query_len = std::max(layout.max_query_len, query_length);
    layout.max_kv_len = std::max(layout.max_kv_len, kv_length);
    layout.min_kv_len = std::min(layout.min_kv_len, kv_length);
  }

  bool all_decode_ingest =
      drafts_wanted && block_feed_indices.size() == served.size() && num_ctx_rows > 0;
  if (all_decode_ingest) {
    for (const size_t i : served) {
      if (ingest_count[i] > block_size) {
        all_decode_ingest = false;
        break;
      }
    }
  }
  const size_t max_ctx_rows =
      ((std::max(context_window_, block_size) + block_size - 1) / block_size + 1) * block_size;
  const bool fixed_graph_step =
      fixed_single_request_ &&
      (num_ctx_rows == block_size || (fixed_padding_enabled_ && num_ctx_rows < block_size));
  const bool padded_decode_step =
      fixed_graph_step || (!fixed_single_request_ && fixed_padding_enabled_ && all_decode_ingest);
  if (fixed_single_request_) {
    if (served.size() != 1 || block_feed_indices.size() != 1 || num_ctx_rows == 0 ||
        num_ctx_rows > max_ctx_rows) {
      throw std::runtime_error("Fixed DFlash2 proposals require one request with 1..context_window context rows.");
    }
    if (fixed_graph_step) {
      // The default PagedAttention sanitizer extends the final length to the physical row count.
      // Padding is safe only when the session explicitly preserves our logical lengths.
      // Keep the real block-row and anchor-row maps: the last context row need not be row seven.
      layout.q_row_map.resize(2 * block_size, 0);
      layout.qkv_row_map.resize(2 * block_size, static_cast<int32_t>(block_size));
      num_ctx_rows = block_size;
    }
  } else if (padded_decode_step) {
    // When PagedAttention preserves logical cumulative_sequence_lengths (skip_input_sanitizer=1),
    // pad packed_aux and qkv_row_map to fixed [B * block_size] / [B * 2 * block_size] shapes so
    // every single- or multi-request speculative decode step replays one captured CUDA Graph even
    // when concurrent requests accept differing numbers of draft tokens.
    const size_t padded_ctx_rows =
        CheckedMultiply(served.size(), block_size, "DFlash 2 padded context rows");
    const size_t padded_tokens =
        CheckedMultiply(served.size(), 2 * block_size, "DFlash 2 padded tokens");
    layout.q_row_map.resize(padded_tokens, 0);
    layout.qkv_row_map.resize(padded_tokens, static_cast<int32_t>(num_block_rows));
    num_ctx_rows = padded_ctx_rows;
  }
  const size_t num_tokens = layout.q_row_map.size();
  auto device = model_->p_device_inputs_;
  // Bucketing the width lets a growing context keep replaying one captured graph instead of
  // retiring one at every block boundary; columns past the live KV length are never read. Steps
  // that cannot be captured keep the exact width so their bound inputs are unchanged. A pinned
  // drafter instead uses the full width for every step and captures decode steps only.
  const bool pinned_width = Dflash2PinsBlockTableWidth(
      graph_capture_enabled_, ring_blocks_ != 0, pin_block_table_width_, device_selection);
  const bool graph_eligible =
      (!fixed_single_request_ || fixed_graph_step) &&
      Dflash2GraphCaptureAllowed(graph_capture_enabled_, uniform_ingest || padded_decode_step,
                                 max_blocks, max_block_table_columns_) &&
      (!pinned_width ||
       Dflash2CapturesPinnedStep(drafts_wanted, num_ctx_rows, block_size, served.size(),
                                 device_selection));
  auto drafter_graph_columns = [](size_t needed_blocks, size_t max_columns) -> size_t {
    if (max_columns == 0) {
      throw std::runtime_error("Graph block-table capacity must be non-zero.");
    }
    size_t columns = std::min<size_t>(2, max_columns);
    while (columns < needed_blocks) {
      if (columns >= max_columns / 2) {
        return max_columns;
      }
      columns *= 2;
    }
    return columns;
  };
  const size_t block_table_columns =
      (fixed_single_request_ || pinned_width)
          ? std::max(max_blocks, max_block_table_columns_)
          : (graph_eligible ? drafter_graph_columns(max_blocks, max_block_table_columns_)
                            : max_blocks);
  auto fill_int32 = [this](Tensor& tensor, const std::vector<int32_t>& values) {
    auto span = Staging(tensor);
    std::memcpy(span.CpuSpan().data(), values.data(), values.size() * sizeof(int32_t));
    span.CopyCpuRangeToDevice();
  };

  const size_t prev_aux_gen = buffer_generation_;
  auto& packed_aux = StepTensor(step_tensors_.packed_aux, device, aux_type_,
                                {static_cast<int64_t>(num_ctx_rows),
                                 static_cast<int64_t>(aux_hidden_size_)});
  if (padded_decode_step && buffer_generation_ != prev_aux_gen) {
    packed_aux.GetByteSpan().Zero();
  }
  const size_t aux_row_bytes =
      CheckedMultiply(aux_hidden_size_, Ort::SizeOf(aux_type_), "DFlash 2 auxiliary row bytes");
  auto source_bytes = aux_hidden_states.GetByteSpan();
  auto destination_bytes = packed_aux.GetByteSpan();
  size_t destination_row = 0;
  // Packed row of each feed's last ingested context row (-1: none), for drafters that score from it.
  std::vector<int32_t> last_context_row(feeds.size(), -1);
  for (const size_t i : served) {
    if (ingest_count[i] == 0) {
      continue;
    }
    auto dst_sub = destination_bytes.subspan(destination_row * aux_row_bytes, ingest_count[i] * aux_row_bytes);
    auto src_sub = source_bytes.subspan(ingest_begin[i] * aux_row_bytes, ingest_count[i] * aux_row_bytes);
    dst_sub.CopyFrom(src_sub);
    last_context_row[i] = CheckedMetadataValue(destination_row + ingest_count[i] - 1,
                                               "DFlash 2 anchor context row");
    destination_row += ingest_count[i];
  }

  constexpr auto int32_type = Ort::TypeToTensorType<int32_t>;
  Tensor* input_ids_ptr = nullptr;
  Tensor* embeddings = nullptr;
  Tensor* q_row_map = nullptr;
  Tensor* qkv_row_map_ptr = nullptr;
  Tensor* block_row_index_ptr = nullptr;
  Tensor* anchor_row_index = nullptr;
  Tensor* cumulative_ptr = nullptr;
  Tensor* past_lengths_ptr = nullptr;

  if (fixed_graph_step && !model_->cpu_embedding_) {
    auto cpu = step_tensors_.fixed_inputs_span.CpuSpan();
    auto* ids_cpu = reinterpret_cast<int64_t*>(cpu.data());
    const auto& feed = feeds[block_feed_indices[0]];
    ids_cpu[0] = feed.wants_drafts ? feed.anchor_token : config_.mask_token_id;
    for (size_t row = 1; row < block_size; ++row) {
      ids_cpu[row] = config_.mask_token_id;
    }
    std::copy(layout.block_row_index.begin(), layout.block_row_index.end(), cpu.begin() + 2 * block_size);
    int32_t anchor_row = last_context_row[block_feed_indices[0]];
    if (anchor_row < 0) {
      if (drafts_wanted || num_ctx_rows == 0) {
        throw std::logic_error("A DFlash 2 query block with an anchor_row_index input needs a context row.");
      }
      anchor_row = 0;
    }
    cpu[3 * block_size] = anchor_row;
    cpu[3 * block_size + 4] = layout.cumulative_sequence_lengths[0];
    cpu[3 * block_size + 5] = layout.cumulative_sequence_lengths[1];
    cpu[3 * block_size + 8] = layout.past_sequence_lengths[0];
    std::copy(layout.q_row_map.begin(), layout.q_row_map.end(), cpu.begin() + 3 * block_size + 12);
    std::copy(layout.qkv_row_map.begin(), layout.qkv_row_map.end(),
              cpu.begin() + 3 * block_size + 12 + 2 * block_size);
    step_tensors_.fixed_inputs_span.CopyCpuToDevice();

    input_ids_ptr = step_tensors_.fixed_input_ids.get();
    if (has_q_row_map_) q_row_map = step_tensors_.fixed_q_row_map.get();
    qkv_row_map_ptr = step_tensors_.fixed_qkv_row_map.get();
    block_row_index_ptr = step_tensors_.fixed_block_row_index.get();
    if (!config_.inputs.anchor_row_index.empty()) anchor_row_index = step_tensors_.fixed_anchor_row_index.get();
    cumulative_ptr = step_tensors_.fixed_cumulative_sequence_lengths.get();
    past_lengths_ptr = step_tensors_.fixed_past_sequence_lengths.get();
  } else {
    auto& input_ids = StepTensor(step_tensors_.input_ids, device, Ort::TypeToTensorType<int64_t>,
                                 {static_cast<int64_t>(num_block_rows)});
    if (model_->cpu_embedding_) {
      embeddings = &StepTensor(step_tensors_.embeddings, device, model_->cpu_embedding_->type_,
                               {static_cast<int64_t>(num_block_rows), model_->cpu_embedding_->hidden_size_});
    }
    {
      auto span = Staging(input_ids);
      auto cpu = std::span<int64_t>{reinterpret_cast<int64_t*>(span.CpuSpan().data()), input_ids.GetElementCount()};
      step_tensors_.anchor_id_scratch.resize(block_feed_indices.size());
      for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
        const auto& feed = feeds[block_feed_indices[slot]];
        const int64_t anchor_id = feed.wants_drafts ? feed.anchor_token : config_.mask_token_id;
        step_tensors_.anchor_id_scratch[slot] = anchor_id;
        cpu[slot * block_size] = anchor_id;
        for (size_t row = 1; row < block_size; ++row) {
          cpu[slot * block_size + row] = config_.mask_token_id;
        }
      }
      span.CopyCpuRangeToDevice();
      if (embeddings) {
        const size_t row_bytes =
            static_cast<size_t>(model_->cpu_embedding_->hidden_size_) * Ort::SizeOf(model_->cpu_embedding_->type_);
        if (step_tensors_.cached_mask_embedding.size() != row_bytes) {
          step_tensors_.cached_mask_embedding.resize(row_bytes);
          const int64_t mask_id = config_.mask_token_id;
          model_->cpu_embedding_->LookupCpu({&mask_id, 1}, step_tensors_.cached_mask_embedding);
        }
        const size_t n_slots = block_feed_indices.size();
        step_tensors_.anchor_embedding_scratch.resize(n_slots * row_bytes);
        model_->cpu_embedding_->LookupCpu(step_tensors_.anchor_id_scratch, step_tensors_.anchor_embedding_scratch);
        auto emb_bytes = step_tensors_.embedding_workspace.Prepare(*embeddings);
        auto host_emb = emb_bytes.CpuSpan();
        for (size_t slot = 0; slot < n_slots; ++slot) {
          uint8_t* slot_dst = host_emb.data() + slot * block_size * row_bytes;
          std::memcpy(slot_dst, step_tensors_.anchor_embedding_scratch.data() + slot * row_bytes, row_bytes);
          for (size_t row = 1; row < block_size; ++row) {
            std::memcpy(slot_dst + row * row_bytes, step_tensors_.cached_mask_embedding.data(), row_bytes);
          }
        }
        step_tensors_.embedding_workspace.Upload();
      }
    }
    input_ids_ptr = &input_ids;
    if (has_q_row_map_) {
      q_row_map = &StepTensor(step_tensors_.q_row_map, device, int32_type,
                              {static_cast<int64_t>(num_tokens)});
      fill_int32(*q_row_map, layout.q_row_map);
    }
    qkv_row_map_ptr = &StepTensor(step_tensors_.qkv_row_map, device, int32_type,
                                  {static_cast<int64_t>(num_tokens)});
    fill_int32(*qkv_row_map_ptr, layout.qkv_row_map);
    block_row_index_ptr = &StepTensor(step_tensors_.block_row_index, device, int32_type,
                                      {static_cast<int64_t>(num_block_rows)});
    fill_int32(*block_row_index_ptr, layout.block_row_index);
    if (!config_.inputs.anchor_row_index.empty()) {
      anchor_row_index = &StepTensor(step_tensors_.anchor_row_index, device, int32_type,
                                     {static_cast<int64_t>(block_feed_indices.size())});
      std::vector<int32_t> anchor_rows;
      anchor_rows.reserve(block_feed_indices.size());
      for (const size_t feed_index : block_feed_indices) {
        int32_t row = last_context_row[feed_index];
        if (row < 0) {
          if (drafts_wanted || num_ctx_rows == 0) {
            throw std::logic_error("A DFlash 2 query block with an anchor_row_index input needs a context row.");
          }
          row = 0;
        }
        anchor_rows.push_back(row);
      }
      fill_int32(*anchor_row_index, anchor_rows);
    }
    cumulative_ptr = &StepTensor(step_tensors_.cumulative_sequence_lengths, device, int32_type,
                                 {static_cast<int64_t>(served.size() + 1)});
    fill_int32(*cumulative_ptr, layout.cumulative_sequence_lengths);
    past_lengths_ptr = &StepTensor(step_tensors_.past_sequence_lengths, device, int32_type,
                                   {static_cast<int64_t>(served.size())});
    fill_int32(*past_lengths_ptr, layout.past_sequence_lengths);
  }

  const size_t prev_gen = buffer_generation_;
  auto& block_table = StepTensor(
      step_tensors_.block_table, device, int32_type,
      {static_cast<int64_t>(served.size()), static_cast<int64_t>(block_table_columns)});
  bool skip_block_table_upload =
      ring_blocks_ != 0 && buffer_generation_ == prev_gen &&
      step_tensors_.last_block_table_columns == block_table_columns &&
      step_tensors_.last_block_table_rings.size() == served.size();
  if (skip_block_table_upload) {
    for (size_t row = 0; row < served.size(); ++row) {
      if (step_tensors_.last_block_table_rings[row] != requests_[feeds[served[row]].request].blocks) {
        skip_block_table_upload = false;
        break;
      }
    }
  }
  if (!skip_block_table_upload) {
    auto span = Staging(block_table);
    auto cpu = std::span<int32_t>{reinterpret_cast<int32_t*>(span.CpuSpan().data()), block_table.GetElementCount()};
    for (size_t row = 0; row < served.size(); ++row) {
      const auto& blocks = requests_[feeds[served[row]].request].blocks;
      auto columns = cpu.subspan(row * block_table_columns, block_table_columns);
      if (ring_blocks_ == 0) {
        const size_t used = std::min(blocks.size(), block_table_columns);
        std::copy_n(blocks.begin(), used, columns.begin());
        std::fill(columns.begin() + used, columns.end(), int32_t{-1});
        continue;
      }
      // A windowed drafter repeats its ring across every column: column j holds the block that
      // owns position j * block_size, which is ring[j % ring_blocks]. Every column is written, so
      // the reused buffer never exposes a stale id.
      for (size_t column = 0; column < block_table_columns; ++column) {
        columns[column] = blocks[column % blocks.size()];
      }
    }
    span.CopyCpuRangeToDevice();
    if (ring_blocks_ != 0) {
      step_tensors_.last_block_table_rings.resize(served.size());
      for (size_t row = 0; row < served.size(); ++row) {
        step_tensors_.last_block_table_rings[row] = requests_[feeds[served[row]].request].blocks;
      }
      step_tensors_.last_block_table_columns = block_table_columns;
    } else {
      step_tensors_.last_block_table_rings.clear();
      step_tensors_.last_block_table_columns = 0;
    }
  }

  auto& metadata = StepTensor(step_tensors_.attention_metadata, GetDeviceInterface(DeviceType::CPU),
                              int32_type, {3});

  const size_t batch = block_feed_indices.size();
  Tensor& candidate_ids = fixed_single_request_
                              ? *step_tensors_.candidate_ids
                              : StepTensor(step_tensors_.candidate_ids, device, int32_type,
                                           {static_cast<int64_t>(batch), static_cast<int64_t>(num_spec),
                                            static_cast<int64_t>(top_k)});
  Tensor& scores = fixed_single_request_
                       ? *step_tensors_.scores
                       : StepTensor(step_tensors_.scores, device, Ort::TypeToTensorType<float>,
                                    {static_cast<int64_t>(batch), static_cast<int64_t>(num_spec),
                                     static_cast<int64_t>(top_k), static_cast<int64_t>(top_k)});
  // Everything the captured launches bake in: the packed row counts, the block-table width, and the
  // generation of the buffers those launches recorded addresses for.
  const size_t known_graph_shapes = graph_ids_.size();
  const int annotation_id =
      graph_eligible
          ? graph_ids_.Id(GraphAnnotationIds::Key{
                served.size(), batch, num_ctx_rows, block_table_columns,
                padded_decode_step ? 2 * block_size : static_cast<size_t>(layout.max_query_len), buffer_generation_})
          : -1;
  const bool capture = annotation_id > 0;
  if (capture && graph_ids_.size() != known_graph_shapes && g_log.enabled && g_log.graph_capture) {
    Log("graph_capture") << "dflash2 batch=" << batch << " context_rows=" << num_ctx_rows
                         << " -> graph id " << annotation_id << std::endl;
  }
  if (graph_capture_enabled_) {
    run_options_->AddConfigEntry("gpu_graph_id", std::to_string(annotation_id).c_str());
    // A replayed step that proposes drafts reads its outputs back below with a synchronizing copy,
    // so the run itself need not wait for the device; the copy also drains the uploads from the
    // step tensors' host mirrors before the next step rewrites them. A step that selects its drafts on
    // the device has no such copy: a caller that proposes again without waiting for the device takes
    // fresh mirrors (SetFreshStagingMirrors).
    const bool async_run = device_selection ||
                           (capture && drafts_wanted && device->GetType() == DeviceType::CUDA);
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", async_run ? "1" : "0");
  }

  {
    // A captured step bakes these bounds into its launch dimensions and never re-runs the host code
    // that read them, so they must bound the whole bucket rather than this step. The kernel re-reads
    // the exact per-sequence lengths from device memory, which is what keeps replay correct as the
    // sequences grow.
    const AttentionMetadataValues exact_values{
        padded_decode_step ? static_cast<int32_t>(2 * block_size) : layout.max_query_len,
        layout.max_kv_len, layout.min_kv_len};
    AttentionMetadataValues values =
        capture ? GetAttentionMetadataForGraphStep(
                      exact_values, block_table_columns, paged_block_size_)
                : exact_values;
    if (capture && !(fixed_single_request_ || pinned_width) && block_table_columns > 2) {
      size_t preceding_bucket = 1;
      while (preceding_bucket <= (block_table_columns - 1) / 2) {
        preceding_bucket *= 2;
      }
      const size_t bucket_lower = preceding_bucket * paged_block_size_ + 1;
      if (bucket_lower <= static_cast<size_t>(std::numeric_limits<int32_t>::max()) &&
          static_cast<int32_t>(bucket_lower) <= exact_values.max_kv_len_lower_bound) {
        values.max_kv_len_lower_bound = static_cast<int32_t>(bucket_lower);
      }
    }
    auto span = metadata.GetDeviceSpan<int32_t>();
    auto cpu = span.CpuSpan();
    cpu[0] = values.max_query_len_bound;
    cpu[1] = values.max_kv_len_bound;
    cpu[2] = values.max_kv_len_lower_bound;
  }

  std::vector<const char*> input_names{
      config_.inputs.aux_hidden_states.c_str(), config_.inputs.input_ids.c_str(),
      config_.inputs.qkv_row_map.c_str(),
      config_.inputs.block_row_index.c_str(), config_.inputs.cumulative_sequence_lengths.c_str(),
      config_.inputs.past_sequence_lengths.c_str(), config_.inputs.block_table.c_str()};
  std::vector<OrtValue*> inputs{packed_aux.GetOrtTensor(), input_ids_ptr->GetOrtTensor(),
                                qkv_row_map_ptr->GetOrtTensor(),
                                block_row_index_ptr->GetOrtTensor(), cumulative_ptr->GetOrtTensor(),
                                past_lengths_ptr->GetOrtTensor(), block_table.GetOrtTensor()};
  if (!config_.inputs.attention_metadata.empty()) {
    input_names.push_back(config_.inputs.attention_metadata.c_str());
    inputs.push_back(metadata.GetOrtTensor());
  }
  if (q_row_map) {
    input_names.push_back(config_.inputs.q_row_map.c_str());
    inputs.push_back(q_row_map->GetOrtTensor());
  }
  if (embeddings) {
    input_names.push_back(config_.inputs.embeddings.c_str());
    inputs.push_back(embeddings->GetOrtTensor());
  }
  if (anchor_row_index) {
    input_names.push_back(config_.inputs.anchor_row_index.c_str());
    inputs.push_back(anchor_row_index->GetOrtTensor());
  }
  std::vector<const char*> output_names{config_.outputs.candidate_ids.c_str(),
                                        config_.outputs.scores.c_str()};
  std::vector<OrtValue*> outputs{candidate_ids.GetOrtTensor(), scores.GetOrtTensor()};
  for (size_t i = 0; i < caches_.size(); ++i) {
    input_names.push_back(cache_input_names_[i].c_str());
    inputs.push_back(caches_[i]->GetOrtTensor());
    output_names.push_back(cache_output_names_[i].c_str());
    outputs.push_back(caches_[i]->GetOrtTensor());
  }

  if (device_selection) {
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  model_->session_->Run(run_options_.get(), input_names.data(), inputs.data(), input_names.size(),
                        output_names.data(), outputs.data(), output_names.size());

  for (const size_t i : served) {
    const auto& feed = feeds[i];
    requests_[feed.request].cached_positions = CheckedAdd(
        feed.first_position, feed.aux_row_count, "DFlash 2 cached positions");
  }

  const auto trace = GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
  const bool trace_greedy = !trace.empty() && trace.front() == '1';
  if (!drafts_wanted || (device_selection && !trace_greedy)) {
    return true;
  }

  // The spans own the host mirrors these point into, so they must outlive the reads below.
  DeviceSpan<int32_t> candidate_span;
  DeviceSpan<float> scores_span;
  std::span<const int32_t> candidate_cpu;
  std::span<const float> scores_cpu;
  if (fixed_single_request_) {
    auto combined_cpu = step_tensors_.fixed_outputs_span.CopyDeviceToCpu();
    const size_t cand_words = num_spec * top_k;
    const size_t cand_stride = (cand_words + 3) & ~size_t{3};
    const size_t score_words = num_spec * top_k * top_k;
    candidate_cpu = std::span<const int32_t>{reinterpret_cast<const int32_t*>(combined_cpu.data()), cand_words};
    scores_cpu = std::span<const float>{reinterpret_cast<const float*>(combined_cpu.data() + cand_stride), score_words};
  } else {
    candidate_span = candidate_ids.GetDeviceSpan<int32_t>();
    scores_span = scores.GetDeviceSpan<float>();
    candidate_cpu = candidate_span.CopyDeviceToCpu();
    scores_cpu = scores_span.CopyDeviceToCpu();
  }
  if (trace_greedy) {
    for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
      const auto& feed = feeds[block_feed_indices[slot]];
      if (feed.wants_independent_sampling || feed.wants_lattice) continue;
      std::ostringstream record;
      record << std::setprecision(9)
             << "{\"event\":\"draft\",\"request\":" << reinterpret_cast<uintptr_t>(feed.request)
             << ",\"base\":" << feed.first_position + feed.aux_row_count + 1
             << ",\"context_first\":" << feed.first_position << ",\"context_rows\":" << feed.aux_row_count
             << ",\"anchor\":" << feed.anchor_token << ",\"device_selection\":" << (device_selection ? 1 : 0)
             << ",\"top_k\":" << top_k << ",\"steps\":[";
      size_t previous = 0;
      for (size_t step = 0; step < num_spec; ++step) {
        const size_t candidate_offset = (slot * num_spec + step) * top_k;
        const float* values = scores_cpu.data() + (candidate_offset + previous) * top_k;
        const size_t best = static_cast<size_t>(std::max_element(values, values + top_k) - values);
        record << (step == 0 ? "" : ",") << "{\"offset\":" << step << ",\"previous_index\":" << previous
               << ",\"chosen_index\":" << best << ",\"chosen\":" << candidate_cpu[candidate_offset + best]
               << ",\"candidates\":[";
        for (size_t candidate = 0; candidate < top_k; ++candidate) {
          record << (candidate == 0 ? "" : ",") << "[" << candidate_cpu[candidate_offset + candidate] << ",";
          if (std::isfinite(values[candidate]))
            record << values[candidate];
          else
            record << "null";
          record << "]";
        }
        record << "]}";
        previous = best;
      }
      record << "]}";
      std::cout << "SpeculativeTrace " << record.str() << std::endl;
    }
  }
  if (device_selection) return true;
  for (size_t slot = 0; slot < block_feed_indices.size(); ++slot) {
    const size_t feed_index = block_feed_indices[slot];
    if (feeds[feed_index].wants_independent_sampling && draft_distributions) {
      auto& out = (*draft_distributions)[feed_index];
      out.reserve(num_spec);
      for (size_t step = 0; step < num_spec; ++step) {
        const size_t candidate_offset = (slot * num_spec + step) * top_k;
        const size_t score_offset = candidate_offset * top_k;
        out.push_back(BuildIndependentDraftDistribution(
            candidate_cpu.data() + candidate_offset,
            scores_cpu.data() + score_offset,
            top_k, config_.sampling_temperature,
            config_.sampling_top_p, config_.sampling_min_p));
      }
      continue;
    }
    if (feeds[feed_index].wants_lattice && lattices) {
      auto& lattice = (*lattices)[feed_index];
      const size_t candidate_offset = slot * num_spec * top_k;
      lattice.top_k = top_k;
      lattice.candidate_ids.assign(candidate_cpu.begin() + candidate_offset,
                                   candidate_cpu.begin() + candidate_offset + num_spec * top_k);
      lattice.scores.assign(scores_cpu.begin() + candidate_offset * top_k,
                            scores_cpu.begin() + (candidate_offset + num_spec * top_k) * top_k);
      continue;
    }
    // Greedy walk of the lattice: slot l's chosen candidate index selects the row of slot l+1's
    // score matrix, so the drafted block is one coherent path rather than seven independent argmaxes.
    auto& out = drafts[feed_index];
    out.reserve(num_spec);
    size_t previous = 0;
    for (size_t step = 0; step < num_spec; ++step) {
      const float* row = scores_cpu.data() + ((slot * num_spec + step) * top_k + previous) * top_k;
      const size_t best = static_cast<size_t>(std::max_element(row, row + top_k) - row);
      out.push_back(candidate_cpu[(slot * num_spec + step) * top_k + best]);
      previous = best;
    }
  }
  return true;
}

Dflash2Drafter::Dflash2Drafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                               size_t num_blocks, size_t max_requests, bool fixed_single_request)
    : BlockDrafter(std::move(model), paged_block_size, num_blocks, max_requests,
                   fixed_single_request) {}

DSparkDrafter::DSparkDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                             size_t num_blocks, size_t max_requests, bool fixed_single_request)
    : BlockDrafter(std::move(model), paged_block_size, num_blocks, max_requests,
                   fixed_single_request) {}

std::unique_ptr<BlockDrafter> CreateBlockDrafter(
    std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size, size_t num_blocks,
    size_t max_requests, bool fixed_single_request) {
  if (!model || !model->config_) {
    throw std::invalid_argument("CreateBlockDrafter requires a valid BlockDrafterModel.");
  }
  switch (model->config_->model.dflash2.kind) {
    case Config::Model::BlockDrafterKind::DSpark:
      return std::make_unique<DSparkDrafter>(
          std::move(model), paged_block_size, num_blocks, max_requests, fixed_single_request);
    case Config::Model::BlockDrafterKind::Dflash2:
      return std::make_unique<Dflash2Drafter>(
          std::move(model), paged_block_size, num_blocks, max_requests, fixed_single_request);
  }
  throw std::logic_error("Unknown BlockDrafterKind.");
}

}  // namespace Generators
