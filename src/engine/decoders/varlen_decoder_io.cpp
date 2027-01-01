// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "varlen_decoder_io.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../models/cpu_engram.h"
#include "../../models/decoder_only.h"
#include "../../models/utils.h"
#include "../paged_key_value_cache.h"
#include "../sequence_positions.h"

namespace Generators {

void ValidatePackedPositionIdsInput(
    ONNXTensorElementDataType data_type,
    std::span<const int64_t> shape,
    std::span<const char* const> symbolic_shape) {
  const bool packed_vector = shape.size() == 1 && shape[0] < 0;
  const bool packed_mrope =
      shape.size() == 2 && shape[0] == 3 && shape[1] < 0;
  const char* token_dimension =
      symbolic_shape.size() == shape.size() ? symbolic_shape.back() : nullptr;
  if (data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
      (!packed_vector && !packed_mrope) ||
      (token_dimension &&
       std::string_view{token_dimension} == "batch_size")) {
    throw std::runtime_error(
        "Packed hybrid execution requires position_ids with dynamic int64 "
        "[num_tokens] or [3, num_tokens] geometry");
  }
}

void ValidatePackedHiddenStatesInputShape(
    std::span<const int64_t> shape,
    size_t scheduled_token_rows,
    std::span<const int64_t> model_shape) {
  if (model_shape.size() != 2 || model_shape[1] <= 0) {
    throw std::runtime_error(
        "The decoder hidden_states input must have a positive static width.");
  }
  const std::array<int64_t, 2> expected_shape{
      static_cast<int64_t>(scheduled_token_rows), model_shape[1]};
  if (!std::equal(shape.begin(), shape.end(),
                  expected_shape.begin(), expected_shape.end())) {
    throw std::runtime_error(
        "The packed hidden_states input shape does not match the scheduled token rows.");
  }
}

namespace {

int32_t CheckedMetadataLength(size_t value, const char* name) {
  if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error(std::string{name} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

int32_t CheckedMetadataLength(int64_t value, const char* name) {
  if (value < 0 || value > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error(std::string{name} + " is outside the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

int32_t CheckedMetadataLength(size_t count, size_t block_size, const char* name) {
  const size_t int32_max = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  if (count > int32_max / block_size) {
    throw std::runtime_error(std::string{name} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(count * block_size);
}

}  // namespace

AttentionMetadataValues GetAttentionMetadataForPlan(const StepPlan& plan) {
  AttentionMetadataValues metadata;
  for (const auto& entry : plan.requests) {
    metadata.max_query_len_bound =
        std::max(metadata.max_query_len_bound,
                 CheckedMetadataLength(entry.unprocessed_token_count, "Query length"));
    metadata.max_kv_len_bound =
        std::max(metadata.max_kv_len_bound,
                 CheckedMetadataLength(entry.target_cache_slots, "KV length"));
  }
  metadata.max_kv_len_lower_bound = metadata.max_kv_len_bound;
  return metadata;
}

AttentionMetadataValues GetAttentionMetadataForGraph(size_t max_query_len, size_t block_table_columns,
                                                     size_t block_size) {
  if (block_table_columns == 0 || block_size == 0) {
    throw std::runtime_error("Captured attention metadata requires non-zero block-table columns and block size.");
  }
  if (max_query_len == 0) {
    throw std::runtime_error("Captured attention metadata requires a non-zero query length.");
  }

  size_t max_kv_len_lower_bound = 1;
  if (block_table_columns > kMinGraphBlockTableColumns) {
    // Graph shapes use 8, 16, 32, ... columns, with the configured maximum possibly truncating the
    // final bucket. Reaching a bucket wider than eight proves that the longest live table exceeded
    // the preceding power-of-two boundary because capturable decode steps reserve exactly the blocks
    // needed by their current KV length. This remains true when the graph is reused for different
    // requests, unlike the exact length observed during capture.
    size_t preceding_bucket = 1;
    while (preceding_bucket <= (block_table_columns - 1) / 2) {
      preceding_bucket *= 2;
    }
    max_kv_len_lower_bound =
        static_cast<size_t>(CheckedMetadataLength(preceding_bucket, block_size, "KV lower bound")) + 1;
  }

  return {
      CheckedMetadataLength(max_query_len, "Query length"),
      CheckedMetadataLength(block_table_columns, block_size, "KV length"),
      CheckedMetadataLength(max_kv_len_lower_bound, "KV lower bound"),
  };
}

AttentionMetadataValues GetAttentionMetadataForGraphStep(
    const AttentionMetadataValues& exact_metadata, size_t block_table_columns, size_t block_size) {
  // Every request in a capturable step carries the same token count, so the step's own query bound
  // is exactly the bound for every step this graph will serve.
  auto metadata = GetAttentionMetadataForGraph(
      static_cast<size_t>(exact_metadata.max_query_len_bound), block_table_columns, block_size);
  if (exact_metadata.max_query_len_bound > metadata.max_query_len_bound ||
      exact_metadata.max_kv_len_bound > metadata.max_kv_len_bound) {
    throw std::runtime_error("Captured attention metadata upper bounds do not cover the current step.");
  }
  if (exact_metadata.max_kv_len_lower_bound < metadata.max_kv_len_lower_bound) {
    // The lower bound is only a backend-selection hint. If reservation policy ever gets ahead of
    // the live KV length, keep the graph correct and conservatively disable lower-bound optimizations.
    metadata.max_kv_len_lower_bound = 1;
  }
  return metadata;
}

AttentionMetadataValues GetAttentionMetadataForGraphStep(
    const StepPlan& plan, size_t block_table_columns, size_t block_size) {
  return GetAttentionMetadataForGraphStep(
      GetAttentionMetadataForPlan(plan), block_table_columns, block_size);
}

std::array<int32_t, kAttentionMetadataElementCount> PackAttentionMetadata(
    const AttentionMetadataValues& metadata) {
  return {
      metadata.max_query_len_bound,
      metadata.max_kv_len_bound,
      metadata.max_kv_len_lower_bound,
  };
}

std::array<int32_t, kSparseAttentionMetadataElementCount> PackSparseAttentionMetadata(
    const AttentionMetadataValues& metadata) {
  return {
      metadata.max_query_len_bound,
      0,
      metadata.max_kv_len_bound,
      0,
      metadata.max_kv_len_bound,
  };
}

std::vector<size_t> GetSelectedLogitsIndices(const StepPlan& plan) {
  size_t row_count = plan.requests.size();
  for (const auto& entry : plan.requests) {
    row_count += entry.draft_token_count;
  }
  std::vector<size_t> indices;
  indices.reserve(row_count);
  for (const auto& entry : plan.requests) {
    if (entry.logits_row_index < entry.packed_token_offset + entry.draft_token_count) {
      throw std::runtime_error("Draft verification logits precede the request's packed token range.");
    }
    // CUDA Gather writes zeros for an out-of-range index instead of failing.
    if (entry.logits_row_index >= plan.token_count) {
      throw std::runtime_error("A selected logits row lies past the step's packed token range.");
    }
    for (size_t draft = entry.draft_token_count; draft > 0; --draft) {
      indices.push_back(entry.logits_row_index - draft);
    }
    indices.push_back(entry.logits_row_index);
  }
  return indices;
}

bool DecoderLogitsArePerToken(const Model& model) {
  // Logits with a symbolic batch_size first dimension hold one row per request. Other first
  // dimensions either hold every packed row or the rows selected through logits_indices.
  const auto logits_symbolic_shape =
      model.session_info_.GetOutputSymbolicShape(model.config_->model.decoder.outputs.logits);
  return logits_symbolic_shape.empty() ||
         logits_symbolic_shape[0] == nullptr ||
         std::string_view(logits_symbolic_shape[0]) != "batch_size";
}

bool DecoderLogitsAreSelected(const Model& model) {
  const auto& name = model.config_->model.decoder.inputs.logits_indices;
  if (name.empty() || !model.session_info_.HasInput(name)) {
    return false;
  }
  if (!DecoderLogitsArePerToken(model)) {
    throw std::runtime_error(
        "A decoder with a logits_indices input must emit the selected rows, not batch_size logits rows.");
  }
  return true;
}

size_t PackedPositionIdPlanes(const Model& model) {
  const auto& position_ids = model.config_->model.decoder.inputs.position_ids;
  if (!model.session_info_.HasInput(position_ids)) {
    return 0;
  }
  return model.session_info_.GetInputShape(position_ids).size() == 2 ? 3 : 1;
}

namespace {

// Every persistent buffer a capturable decode step needs, as a type and a shape. The constructor
// allocates from this list and the engine's memory budget prices it, so the two cannot disagree.
// A buffer the model does not use carries an empty shape.
struct GraphBufferPlan {
  enum Slot {
    kInputIds,
    kEmbeddings,
    kEngramEmbeddings,
    kEngramPresentTokens,
    kCumulativeSequenceLengths,
    kPastSequenceLengths,
    kPositionIds,
    kRotaryPositionIds,
    kLogitsIndices,
    kLogits,
    kHiddenStatesInput,
    kHiddenStates,
    kAuxHiddenStates,
    kTreeParentIds,
    kSlotCount,
  };

  struct Buffer {
    ONNXTensorElementDataType type{};
    std::vector<int64_t> shape;
  };

  size_t max_batch_size{};
  size_t max_query_tokens{};
  size_t max_token_rows{};
  std::array<Buffer, kSlotCount> buffers;
};

GraphBufferPlan PlanGraphBuffers(const Model& model, size_t position_planes,
                                 size_t max_query_tokens_per_request) {
  GraphBufferPlan plan;
  plan.max_batch_size = model.config_->engine.dynamic_batching->max_batch_size;
  const bool logits_are_per_token = DecoderLogitsArePerToken(model);
  // A speculative step submits the drafted tokens plus the token the target always advances, so the
  // packed row count is a multiple of the batch rather than equal to it. A model whose logits carry
  // one row per request cannot verify drafts at all, so its steps are always one token wide.
  plan.max_query_tokens =
      logits_are_per_token ? std::max<size_t>(max_query_tokens_per_request, 1) : 1;
  const auto max_dimension = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  if (plan.max_batch_size == 0 || plan.max_batch_size >= max_dimension ||
      plan.max_batch_size > max_dimension / plan.max_query_tokens) {
    throw std::runtime_error("CUDA graph packed row count is invalid or exceeds int64_t.");
  }
  plan.max_token_rows = plan.max_batch_size * plan.max_query_tokens;
  const size_t scheduled_token_cap = model.config_->engine.dynamic_batching->max_scheduled_tokens;
  if (scheduled_token_cap != 0) {
    plan.max_token_rows =
        std::max(plan.max_batch_size, std::min(plan.max_token_rows, scheduled_token_cap));
  }
  if (position_planes > max_dimension / plan.max_token_rows) {
    throw std::runtime_error("CUDA graph position row count exceeds int64_t.");
  }

  const auto rows = static_cast<int64_t>(plan.max_token_rows);
  const auto batch = static_cast<int64_t>(plan.max_batch_size);
  const int64_t hidden_size = model.config_->model.decoder.hidden_size;

  plan.buffers[GraphBufferPlan::kInputIds] = {Ort::TypeToTensorType<int64_t>, {rows}};
  if (!model.config_->model.embedding.filename.empty()) {
    const auto& name = model.config_->model.decoder.inputs.embeddings;
    plan.buffers[GraphBufferPlan::kEmbeddings] = {
        model.session_info_.GetInputDataType(name),
        {rows, hidden_size}};
  }
  if (!model.config_->model.engram.filename.empty()) {
    const auto& name = model.config_->model.decoder.inputs.engram_embeddings;
    plan.buffers[GraphBufferPlan::kEngramEmbeddings] = {
        model.session_info_.GetInputDataType(name), {rows, model.session_info_.GetInputShape(name).back()}};
  }
  plan.buffers[GraphBufferPlan::kCumulativeSequenceLengths] = {Ort::TypeToTensorType<int32_t>,
                                                               {batch + 1}};
  const auto& engram_tokens_name = model.config_->model.engram.outputs.present_tokens;
  if (!model.config_->model.engram.filename.empty() && model.session_info_.HasInput(engram_tokens_name)) {
    plan.buffers[GraphBufferPlan::kEngramPresentTokens] = {
        Ort::TypeToTensorType<int64_t>, {batch, model.session_info_.GetInputShape(engram_tokens_name)[1]}};
  }
  plan.buffers[GraphBufferPlan::kPastSequenceLengths] = {Ort::TypeToTensorType<int32_t>, {batch}};
  if (position_planes != 0) {
    plan.buffers[GraphBufferPlan::kPositionIds] = {
        Ort::TypeToTensorType<int64_t>, {static_cast<int64_t>(position_planes) * rows}};
  }
  if (!model.config_->model.decoder.inputs.rotary_position_ids.empty()) {
    plan.buffers[GraphBufferPlan::kRotaryPositionIds] = {
        Ort::TypeToTensorType<int64_t>, {3, batch, model.config_->model.context_length}};
  }
  if (DecoderLogitsAreSelected(model)) {
    plan.buffers[GraphBufferPlan::kLogitsIndices] = {
        Ort::TypeToTensorType<int32_t>, {rows}};
  }
  plan.buffers[GraphBufferPlan::kLogits] = {
      model.session_info_.GetOutputDataType(model.config_->model.decoder.outputs.logits),
      {logits_are_per_token ? rows : batch, static_cast<int64_t>(model.config_->model.vocab_size)}};

  const auto& hidden_states_input_name = model.config_->model.decoder.inputs.hidden_states;
  if (!hidden_states_input_name.empty() && model.session_info_.HasInput(hidden_states_input_name)) {
    const auto shape = model.session_info_.GetInputShape(hidden_states_input_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("hidden_states input must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kHiddenStatesInput] = {
        model.session_info_.GetInputDataType(hidden_states_input_name), {rows, shape[1]}};
  }

  const auto& hidden_states_name = model.config_->model.decoder.outputs.hidden_states;
  if (model.config_->engine.hidden_states_output_required &&
      !hidden_states_name.empty() && model.session_info_.HasOutput(hidden_states_name)) {
    const auto shape = model.session_info_.GetOutputShape(hidden_states_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("hidden_states output must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kHiddenStates] = {
        model.session_info_.GetOutputDataType(hidden_states_name), {rows, shape[1]}};
  }

  const auto& aux_hidden_states_name = model.config_->model.decoder.outputs.aux_hidden_states;
  if (model.config_->engine.aux_hidden_states_output_required &&
      !aux_hidden_states_name.empty() && model.session_info_.HasOutput(aux_hidden_states_name)) {
    const auto shape = model.session_info_.GetOutputShape(aux_hidden_states_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("aux_hidden_states must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kAuxHiddenStates] = {
        model.session_info_.GetOutputDataType(aux_hidden_states_name), {rows, shape[1]}};
  }
  const auto& tree_parent_ids_name = model.config_->model.decoder.inputs.tree_parent_ids;
  if (!tree_parent_ids_name.empty() && model.session_info_.HasInput(tree_parent_ids_name)) {
    plan.buffers[GraphBufferPlan::kTreeParentIds] = {Ort::TypeToTensorType<int32_t>, {rows}};
  }
  return plan;
}

}  // namespace

size_t VarlenGraphBufferBytes(const Model& model, size_t position_planes,
                              size_t max_query_tokens_per_request) {
  const auto plan = PlanGraphBuffers(model, position_planes, max_query_tokens_per_request);
  size_t bytes = 0;
  for (const auto& buffer : plan.buffers) {
    if (buffer.shape.empty()) {
      continue;
    }
    const auto elements = static_cast<size_t>(ElementCountFromShape(buffer.shape));
    const size_t element_size = Ort::SizeOf(buffer.type);
    if (element_size != 0 && elements > (std::numeric_limits<size_t>::max() - bytes) / element_size) {
      throw std::runtime_error("CUDA graph buffer bytes overflow size_t.");
    }
    bytes += elements * element_size;
  }
  return bytes;
}

VarlenGraphBuffers::VarlenGraphBuffers(DecoderOnly_Model& model, size_t position_planes,
                                       size_t max_query_tokens_per_request) {
  const auto plan = PlanGraphBuffers(model, position_planes, max_query_tokens_per_request);
  max_batch_size = plan.max_batch_size;
  max_query_tokens = plan.max_query_tokens;
  max_token_rows = plan.max_token_rows;

  auto make = [&](GraphBufferPlan::Slot slot) -> std::unique_ptr<Tensor> {
    const auto& buffer = plan.buffers[slot];
    if (buffer.shape.empty()) {
      return nullptr;
    }
    auto* device = slot == GraphBufferPlan::kLogits
                       ? model.p_device_logits_
                       : model.p_device_inputs_;
    auto tensor = std::make_unique<Tensor>(device, buffer.type);
    tensor->CreateTensor(buffer.shape, /*make_static=*/true);
    return tensor;
  };

  input_ids = make(GraphBufferPlan::kInputIds);
  embeddings = make(GraphBufferPlan::kEmbeddings);
  engram_embeddings = make(GraphBufferPlan::kEngramEmbeddings);
  engram_present_tokens = make(GraphBufferPlan::kEngramPresentTokens);
  cumulative_sequence_lengths = make(GraphBufferPlan::kCumulativeSequenceLengths);
  past_sequence_lengths = make(GraphBufferPlan::kPastSequenceLengths);
  position_ids = make(GraphBufferPlan::kPositionIds);
  rotary_position_ids = make(GraphBufferPlan::kRotaryPositionIds);
  logits_indices = make(GraphBufferPlan::kLogitsIndices);
  logits = make(GraphBufferPlan::kLogits);
  hidden_states_input = make(GraphBufferPlan::kHiddenStatesInput);
  hidden_states = make(GraphBufferPlan::kHiddenStates);
  aux_hidden_states = make(GraphBufferPlan::kAuxHiddenStates);
  tree_parent_ids = make(GraphBufferPlan::kTreeParentIds);
}

std::optional<GraphAnnotationIds::Key> DecodeGraphKey(size_t batch_size, size_t tokens_per_request,
                                                      size_t block_table_columns,
                                                      size_t state_binding_key,
                                                      size_t state_binding_domain,
                                                      const OrtSession* decoder_session,
                                                      bool indexshare_decode,
                                                      size_t extra_binding_layout_key) {
  if (batch_size == 0 || tokens_per_request == 0 || block_table_columns == 0) {
    return std::nullopt;
  }
  // Block table columns are bucketed to powers of two by the cache, so the exponent identifies the
  // bucket. This is only injective because GetGraphBlockTableColumns can hand out nothing but
  // {8, 16, 32, ...} below the configured maximum plus the maximum itself; two genuinely different
  // widths sharing an id would replay launches recorded against the wrong block-table shape.
  size_t columns_bucket = 0;
  while ((size_t{1} << columns_bucket) < block_table_columns) {
    ++columns_bucket;
  }
  return GraphAnnotationIds::Key{batch_size, tokens_per_request, columns_bucket, state_binding_key,
                                 state_binding_domain, reinterpret_cast<size_t>(decoder_session),
                                 static_cast<size_t>(indexshare_decode), extra_binding_layout_key};
}

Tensor* VarlenDecodeWorkspace::AcquireSlot(std::unique_ptr<Tensor>& slot,
                                           size_t& capacity_bytes,
                                           DeviceInterface* device,
                                           ONNXTensorElementDataType type,
                                           std::span<const int64_t> shape,
                                           size_t max_reusable_bytes) {
  if (!device || device->GetType() != DeviceType::CPU) {
    return nullptr;
  }
  const size_t elem_size = Ort::SizeOf(type);
  const size_t elem_count = ElementCountFromShape(shape);
  if (elem_size == 0 || elem_count == 0 || elem_count > max_reusable_bytes / elem_size) {
    return nullptr;
  }
  const size_t needed = elem_size * elem_count;
  if (!slot || slot->GetType() != type || needed > capacity_bytes) {
    auto replacement = std::make_unique<Tensor>(device, type);
    replacement->CreateTensor(shape, /*make_static=*/true, needed);
    slot = std::move(replacement);
    capacity_bytes = needed;
  } else {
    slot->CreateTensor(shape, /*make_static=*/true);
  }
  return slot.get();
}

Tensor* VarlenDecodeWorkspace::AcquireLogits(DeviceInterface* device,
                                             ONNXTensorElementDataType type,
                                             std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableLogitsBytes = 32u * 1024u * 1024u;
  return AcquireSlot(logits_, logits_capacity_bytes_, device, type, shape, kMaxReusableLogitsBytes);
}

Tensor* VarlenDecodeWorkspace::AcquireHiddenStates(DeviceInterface* device,
                                                   ONNXTensorElementDataType type,
                                                   std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableHiddenBytes = 8u * 1024u * 1024u;
  return AcquireSlot(hidden_states_, hidden_capacity_bytes_, device, type, shape,
                     kMaxReusableHiddenBytes);
}

Tensor* VarlenDecodeWorkspace::AcquireAuxHiddenStates(DeviceInterface* device,
                                                      ONNXTensorElementDataType type,
                                                      std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableAuxBytes = 8u * 1024u * 1024u;
  return AcquireSlot(aux_hidden_states_, aux_capacity_bytes_, device, type, shape,
                     kMaxReusableAuxBytes);
}

VarlenDecoderIO::VarlenDecoderIO(std::shared_ptr<DecoderOnly_Model> model,
                                 ScheduledRequests& scheduled_requests,
                                 std::shared_ptr<CacheManager> cache_manager,
                                 const ExecutionContext* execution_context,
                                 VarlenGraphBuffers* graph_buffers,
                                 size_t position_planes,
                                 CpuEmbedding::Workspace* embedding_workspace,
                                 VarlenDecodeWorkspace* decode_workspace)
    : DecoderIO(model, scheduled_requests, cache_manager),
      graph_buffers_{graph_buffers},
      plan_{execution_context ? execution_context->plan : nullptr},
      gate_{execution_context && execution_context->deferred_tree && execution_context->deferred_tree->gated
                ? execution_context->deferred_tree
                : nullptr},
      block_table_columns_{
          execution_context ? execution_context->block_table_columns : 0},
      input_ids_{execution_context ? execution_context->input_ids : DeviceSpan<int32_t>{}},
      hidden_states_input_{
          execution_context ? execution_context->hidden_states_input : nullptr},
      position_planes_{position_planes},
      embedding_workspace_{embedding_workspace ? embedding_workspace : &local_embedding_workspace_},
      decode_workspace_{decode_workspace} {
  logits_are_per_token_ = DecoderLogitsArePerToken(*model);
  logits_are_selected_ = DecoderLogitsAreSelected(*model);

  PrepareInputIds(model, scheduled_requests);
  PreparePositionIds(model, scheduled_requests);
  PrepareTreeParentIds(model, scheduled_requests);
  PrepareRotaryPositionIds(model, scheduled_requests);
  PrepareAttentionMetadata(model, scheduled_requests);
  PrepareHiddenStatesInput(model, scheduled_requests);
  PrepareLogitsIndices(model, scheduled_requests);
  PrepareLogits(model, scheduled_requests);
  PrepareHiddenStates(model, scheduled_requests);
  PrepareAuxHiddenStates(model, scheduled_requests);

  auto cache = cache_manager->Cache();
  for (size_t i = 0; i < cache->input_names_.size(); ++i) {
    input_names_.push_back(cache->input_names_[i]);
    inputs_.push_back(cache->inputs_[i]);
  }

  for (size_t i = 0; i < cache->output_names_.size(); ++i) {
    output_names_.push_back(cache->output_names_[i]);
    outputs_.push_back(cache->outputs_[i]);
  }
}

void VarlenDecoderIO::WriteDeferredInputs(const Request& request, const DeferredDraftTree& deferred) {
  const auto tokens = request.UnprocessedTokensCpu();
  const auto parents = request.DraftTreeParentIds();
  if (parents.size() != tokens.size()) {
    throw std::logic_error("A gated step needs a draft tree over all of its tokens.");
  }
  auto host = deferred.exchange->Host();
  std::copy(tokens.begin(), tokens.end(), reinterpret_cast<int64_t*>(host.data() + deferred.input_ids_offset));
  std::copy(parents.begin(), parents.end(), reinterpret_cast<int32_t*>(host.data() + deferred.parent_ids_offset));
}

void VarlenDecoderIO::QueueGate(const ScheduledRequests& scheduled_requests, void* device_ids, size_t num_tokens) {
  auto& parents = *graph_buffers_->tree_parent_ids;
  const std::array<int64_t, 1> shape{static_cast<int64_t>(num_tokens)};
  parents.CreateTensor(shape, /*make_static=*/true);
  // Until the tree is known, the placeholder: valid input should the host fail before it.
  WriteDeferredInputs(*scheduled_requests[0], *gate_);
  const std::array<HostExchange::Copy, 2> copies{
      HostExchange::Copy{device_ids, gate_->input_ids_offset, num_tokens * sizeof(int64_t)},
      HostExchange::Copy{parents.GetMutableRawData(), gate_->parent_ids_offset, num_tokens * sizeof(int32_t)}};
  gate_->exchange->QueueGate(copies, gate_->ticket);
}

void VarlenDecoderIO::PrepareHiddenStatesInput(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  const auto& hidden_states_name = model->config_->model.decoder.inputs.hidden_states;
  if (hidden_states_name.empty() || !model->session_info_.HasInput(hidden_states_name)) {
    return;
  }
  if (!hidden_states_input_) {
    throw std::runtime_error(
        "The decoder requires a packed hidden_states input, but the execution context did not provide one.");
  }

  const auto info = hidden_states_input_->GetTensorTypeAndShapeInfo();
  const auto shape = info->GetShape();
  const auto model_shape = model->session_info_.GetInputShape(hidden_states_name);
  ValidatePackedHiddenStatesInputShape(
      shape, TokenCount(scheduled_requests), model_shape);
  if (info->GetElementType() != model->session_info_.GetInputDataType(hidden_states_name)) {
    throw std::runtime_error(
        "The packed hidden_states input type does not match the decoder input type.");
  }

  OrtValue* active_hidden_states_input = hidden_states_input_;
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->hidden_states_input) {
      throw std::runtime_error(
          "Captured decoder step has no persistent hidden_states input buffer.");
    }
    graph_buffers_->hidden_states_input->CreateTensor(shape, /*make_static=*/true);
    graph_buffers_->hidden_states_input->GetByteSpan().CopyFrom(
        ByteWrapTensor(*model->p_device_inputs_, *hidden_states_input_));
    active_hidden_states_input = graph_buffers_->hidden_states_input->GetOrtTensor();
  }

  input_names_.push_back(hidden_states_name.c_str());
  inputs_.push_back(active_hidden_states_input);
}

void VarlenDecoderIO::PrepareInputIds(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const StepPlan* plan = plan_;
  if (plan && plan->requests.size() != scheduled_requests.size()) {
    throw std::runtime_error("Step plan size does not match the scheduled batch.");
  }
  const size_t num_tokens =
      plan ? plan->token_count
           : std::accumulate(scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                             [](size_t sum, const std::shared_ptr<Request>& request) {
                               return sum + request->ScheduledTokenCount();
                             });
  // On a capturable step the tensors are views onto buffers that were allocated once, so their
  // device addresses match the ones recorded in the graph. Otherwise each step allocates its own.
  auto reshape = [&](std::unique_ptr<Tensor>& owned, Tensor* borrowed, ONNXTensorElementDataType type,
                     std::vector<int64_t> shape) -> Tensor* {
    if (borrowed != nullptr) {
      borrowed->CreateTensor(shape, /*make_static=*/true);
      return borrowed;
    }
    owned = std::make_unique<Tensor>(model->p_device_inputs_, type);
    owned->CreateTensor(shape);
    return owned.get();
  };

  std::unique_ptr<Tensor> owned_input_ids, owned_cumulative, owned_sequence_lengths;
  Tensor* input_ids_tensor =
      reshape(owned_input_ids, graph_buffers_ ? graph_buffers_->input_ids.get() : nullptr,
              Ort::TypeToTensorType<int64_t>, {static_cast<int64_t>(num_tokens)});
  Tensor* cumulative_sequence_lengths_tensor =
      reshape(owned_cumulative, graph_buffers_ ? graph_buffers_->cumulative_sequence_lengths.get() : nullptr,
              Ort::TypeToTensorType<int32_t>, {static_cast<int64_t>(scheduled_requests.size() + 1)});
  Tensor* sequence_lengths_tensor =
      reshape(owned_sequence_lengths, graph_buffers_ ? graph_buffers_->past_sequence_lengths.get() : nullptr,
              Ort::TypeToTensorType<int32_t>, {static_cast<int64_t>(scheduled_requests.size())});

  auto device_span = input_ids_tensor->GetDeviceSpan<int64_t>();
  auto cpu_span = device_span.CpuSpan();

  auto cumulative_sequence_lengths_span = cumulative_sequence_lengths_tensor->GetDeviceSpan<int32_t>();
  auto cumulative_sequence_lengths_cpu_span = cumulative_sequence_lengths_span.CpuSpan();
  cumulative_sequence_lengths_cpu_span[0] = 0;

  auto sequence_lengths_span = sequence_lengths_tensor->GetDeviceSpan<int32_t>();
  auto sequence_lengths_cpu_span = sequence_lengths_span.CpuSpan();

  DeviceSpan<int32_t> device_input_ids = input_ids_;
  if (!device_input_ids.empty()) {
    if (device_input_ids.size() != num_tokens) {
      throw std::runtime_error("Packed device input IDs do not match the step token count.");
    }
    CastOrThrow(*model->p_device_inputs_, device_input_ids.Span().data(), device_span.Span().data(),
                Ort::TypeToTensorType<int32_t>, Ort::TypeToTensorType<int64_t>, num_tokens);
  }

  for (size_t i = 0, running_length = 0; i < scheduled_requests.size(); ++i) {
    auto request = scheduled_requests[i];
    const size_t input_id_count = request->ScheduledTokenCount();
    const RequestStepPlan* entry = plan ? &plan->requests[i] : nullptr;
    if (entry && (entry->request != request ||
                  entry->unprocessed_token_count != input_id_count ||
                  entry->packed_token_offset != running_length)) {
      throw std::runtime_error("Step plan token layout does not match the scheduled request.");
    }
    if (device_input_ids.empty()) {
      auto input_ids = request->UnprocessedTokensCpu();
      std::copy(input_ids.begin(), input_ids.end(), cpu_span.begin() + running_length);
    }

    // The batch is represented as three coordinated arrays:
    //   input_ids                  = all pending tokens concatenated
    //   cumulative_sequence_lengths = boundaries of each request in that flat token array
    //   past_sequence_lengths       = the absolute KV-cache write position for each request
    // The operator writes token j at past_sequence_lengths[i] + j. The processed cursor is the
    // number of tokens already in the cache and therefore the base position for this step.
    const int64_t processed_sequence_length = request->ProcessedSequenceLength();
    if (entry && (request->CurrentSequenceLength() !=
                      entry->sequence_length_before +
                          static_cast<int64_t>(entry->draft_token_count) ||
                  SlotsAfterStep(processed_sequence_length, entry->unprocessed_token_count) !=
                      entry->target_cache_slots)) {
      throw std::runtime_error("Step plan processed sequence length does not match the request.");
    }
    sequence_lengths_cpu_span[i] = static_cast<int32_t>(processed_sequence_length);

    running_length += input_id_count;
    cumulative_sequence_lengths_cpu_span[i + 1] = static_cast<int32_t>(running_length);
  }

  if (gate_) {
    if (!model->cpu_embedding_) QueueGate(scheduled_requests, input_ids_tensor->GetMutableRawData(), num_tokens);
  } else if (device_input_ids.empty()) {
    device_span.CopyCpuToDevice();
  }
  cumulative_sequence_lengths_span.CopyCpuToDevice();
  sequence_lengths_span.CopyCpuToDevice();

  const bool has_engram = !model->config_->model.engram.filename.empty();
  if (model->cpu_embedding_ || has_engram) {
    if (!device_input_ids.empty()) {
      device_span.CopyDeviceToCpu();
    }
    if (has_engram) {
      std::call_once(model->cpu_engram_init_, [&] {
        if (!model->cpu_engram_) {
          model->cpu_engram_ = std::make_shared<CpuEngram>(*model);
        }
      });
    }
    const auto* engram = model->cpu_engram_.get();
    if (model->cpu_embedding_) {
      std::unique_ptr<Tensor> owned_embeddings;
      auto* embeddings = reshape(owned_embeddings, graph_buffers_ ? graph_buffers_->embeddings.get() : nullptr,
                                 model->cpu_embedding_->type_,
                                 {static_cast<int64_t>(num_tokens), model->cpu_embedding_->hidden_size_});
      std::function<void(void*)> write_ids;
      if (gate_) write_ids = [&](void* device_ids) { QueueGate(scheduled_requests, device_ids, num_tokens); };
      model->cpu_embedding_->Run(cpu_span, *embeddings, *embedding_workspace_, write_ids);
      const size_t row_bytes = static_cast<size_t>(model->cpu_embedding_->hidden_size_) *
                               Ort::SizeOf(model->cpu_embedding_->type_);
      size_t packed_row = 0;
      for (const auto& request : scheduled_requests) {
        const auto first_row = static_cast<size_t>(request->ProcessedSequenceLength());
        const auto end_row = first_row + request->ScheduledTokenCount();
        for (const auto& span : request->Media()) {
          const auto begin = std::max(first_row, span.start);
          const auto end = std::min(end_row, span.start + span.item->rows);
          if (begin >= end) continue;
          if (!span.item->features) throw std::logic_error("Decoder plan references unprepared image features.");
          embeddings->GetByteSpan().subspan((packed_row + begin - first_row) * row_bytes, (end - begin) * row_bytes).CopyFrom(span.item->features->GetByteSpan().subspan((begin - span.start) * row_bytes, (end - begin) * row_bytes));
        }
        packed_row += request->ScheduledTokenCount();
      }
      input_names_.push_back(model->config_->model.decoder.inputs.embeddings.c_str());
      inputs_.push_back(embeddings->GetOrtTensor());
      if (owned_embeddings) owned_inputs_.push_back(std::move(owned_embeddings));
    }
    if (engram) {
      std::unique_ptr<Tensor> owned_embeddings;
      auto* embeddings = reshape(owned_embeddings, graph_buffers_ ? graph_buffers_->engram_embeddings.get() : nullptr,
                                 engram->type, {static_cast<int64_t>(num_tokens), engram->width});
      std::unique_ptr<Tensor> owned_present_tokens;
      Tensor* present_tokens = nullptr;
      const auto& name = model->config_->model.engram.outputs.present_tokens;
      if (model->session_info_.HasInput(name)) {
        present_tokens = reshape(owned_present_tokens,
                                 graph_buffers_ ? graph_buffers_->engram_present_tokens.get() : nullptr,
                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                 {static_cast<int64_t>(scheduled_requests.size()), engram->history_length});
      }
      std::vector<EngramRequestView> engram_requests;
      engram_requests.reserve(scheduled_requests.size());
      for (const auto& request : scheduled_requests) {
        engram_requests.push_back({request->UnprocessedTokensCpu(),
                                   request->TokensCpu(),
                                   static_cast<int64_t>(request->ProcessedSequenceLength())});
      }
      engram->Run(engram_requests, *embeddings, *embedding_workspace_, present_tokens);
      if (present_tokens) {
        input_names_.push_back(name.c_str());
        inputs_.push_back(present_tokens->GetOrtTensor());
        if (owned_present_tokens) owned_inputs_.push_back(std::move(owned_present_tokens));
      }
      input_names_.push_back(model->config_->model.decoder.inputs.engram_embeddings.c_str());
      inputs_.push_back(embeddings->GetOrtTensor());
      if (owned_embeddings) owned_inputs_.push_back(std::move(owned_embeddings));
    }
  }
  if (model->session_info_.HasInput(model->config_->model.decoder.inputs.input_ids)) {
    input_names_.push_back(model->config_->model.decoder.inputs.input_ids.c_str());
    inputs_.push_back(input_ids_tensor->GetOrtTensor());
  }

  input_names_.push_back(model->config_->model.decoder.inputs.cumulative_sequence_lengths.c_str());
  inputs_.push_back(cumulative_sequence_lengths_tensor->GetOrtTensor());

  input_names_.push_back(model->config_->model.decoder.inputs.past_sequence_lengths.c_str());
  inputs_.push_back(sequence_lengths_tensor->GetOrtTensor());

  if (owned_input_ids) owned_inputs_.push_back(std::move(owned_input_ids));
  if (owned_cumulative) owned_inputs_.push_back(std::move(owned_cumulative));
  if (owned_sequence_lengths) owned_inputs_.push_back(std::move(owned_sequence_lengths));
}

void VarlenDecoderIO::PreparePositionIds(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  if (position_planes_ == 0) {
    return;
  }
  const std::string& position_ids_name =
      model->config_->model.decoder.inputs.position_ids;

  const StepPlan* plan = plan_;
  if (plan && plan->requests.size() != scheduled_requests.size()) {
    throw std::logic_error(
        "Step plan size does not match packed position_ids batch.");
  }
  const size_t num_tokens =
      plan ? plan->token_count
           : std::accumulate(
                 scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                 [](size_t sum, const std::shared_ptr<Request>& request) {
                   return sum + request->ScheduledTokenCount();
                 });
  const std::vector<int64_t> position_shape =
      position_planes_ == 1
          ? std::vector<int64_t>{static_cast<int64_t>(num_tokens)}
          : std::vector<int64_t>{3, static_cast<int64_t>(num_tokens)};
  std::unique_ptr<Tensor> owned_position_ids;
  Tensor* position_ids_tensor{};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->position_ids) {
      throw std::runtime_error(
          "Captured decoder step has no persistent position_ids buffer.");
    }
    graph_buffers_->position_ids->CreateTensor(position_shape, /*make_static=*/true);
    position_ids_tensor = graph_buffers_->position_ids.get();
  } else {
    owned_position_ids = std::make_unique<Tensor>(
        model->p_device_inputs_, Ort::TypeToTensorType<int64_t>);
    owned_position_ids->CreateTensor(position_shape);
    position_ids_tensor = owned_position_ids.get();
  }
  auto position_span = position_ids_tensor->GetDeviceSpan<int64_t>();
  auto position_cpu = position_span.CpuSpan();

  size_t packed_offset = 0;
  for (size_t row = 0; row < scheduled_requests.size(); ++row) {
    const auto& request = scheduled_requests[row];
    const size_t token_count = request->ScheduledTokenCount();
    if (plan) {
      const auto& entry = plan->requests[row];
      if (entry.request != request ||
          entry.packed_token_offset != packed_offset ||
          entry.unprocessed_token_count != token_count) {
        throw std::logic_error(
            "Step plan token layout does not match packed position_ids.");
      }
    }
    const int64_t first_position = request->ProcessedSequenceLength();
    if (token_count > 1 && request->HasDraftTree()) {
      const auto depths = request->DraftTreeDepths();
      if (depths.size() < token_count) {
        throw std::logic_error("Draft tree depths do not cover scheduled token count.");
      }
      // Each node sits at logical index first_position + depth; map it like the linear path so a
      // request with media keeps its rotary position offset.
      for (size_t token = 0; token < token_count; ++token) {
        const int64_t logical = first_position + depths[token];
        if (request->Media().empty()) {
          for (size_t plane = 0; plane < position_planes_; ++plane) {
            position_cpu[plane * num_tokens + packed_offset + token] = logical;
          }
        } else {
          const auto positions = request->Position(static_cast<size_t>(logical));
          for (size_t plane = 0; plane < position_planes_; ++plane) {
            position_cpu[plane * num_tokens + packed_offset + token] = positions[plane];
          }
        }
      }
    } else if (request->Media().empty()) {
      for (size_t plane = 0; plane < position_planes_; ++plane) {
        std::iota(position_cpu.begin() + plane * num_tokens + packed_offset,
                  position_cpu.begin() + plane * num_tokens + packed_offset + token_count, first_position);
      }
    } else {
      for (size_t token = 0; token < token_count; ++token) {
        const auto positions = request->Position(static_cast<size_t>(first_position) + token);
        for (size_t plane = 0; plane < position_planes_; ++plane) {
          position_cpu[plane * num_tokens + packed_offset + token] = positions[plane];
        }
      }
    }
    packed_offset += token_count;
  }
  position_span.CopyCpuToDevice();

  input_names_.push_back(position_ids_name.c_str());
  inputs_.push_back(position_ids_tensor->GetOrtTensor());
  if (owned_position_ids) owned_inputs_.push_back(std::move(owned_position_ids));
}

void VarlenDecoderIO::PrepareTreeParentIds(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  bool any_tree = false;
  for (const auto& request : scheduled_requests) {
    if (request->ScheduledTokenCount() > 1 && request->HasDraftTree()) {
      any_tree = true;
      break;
    }
  }
  const std::string& tree_parent_ids_name = model->config_->model.decoder.inputs.tree_parent_ids;
  if (tree_parent_ids_name.empty() || !model->session_info_.HasInput(tree_parent_ids_name)) {
    if (any_tree) {
      throw std::runtime_error(
          "Scheduled draft tree requires a target model with a configured tree_parent_ids input.");
    }
    return;
  }
  const size_t num_tokens = TokenCount(scheduled_requests);
  const std::vector<int64_t> shape{static_cast<int64_t>(num_tokens)};
  std::unique_ptr<Tensor> owned_parents;
  Tensor* parents_tensor{};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->tree_parent_ids) {
      throw std::runtime_error("Captured decoder step has no persistent tree_parent_ids buffer.");
    }
    graph_buffers_->tree_parent_ids->CreateTensor(shape, /*make_static=*/true);
    parents_tensor = graph_buffers_->tree_parent_ids.get();
  } else {
    owned_parents = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
    owned_parents->CreateTensor(shape);
    parents_tensor = owned_parents.get();
  }
  auto span = parents_tensor->GetDeviceSpan<int32_t>();
  auto cpu = span.CpuSpan();
  size_t offset = 0;
  for (const auto& request : scheduled_requests) {
    const size_t count = request->ScheduledTokenCount();
    if (count > 1 && request->HasDraftTree()) {
      const auto parents = request->DraftTreeParentIds();
      if (parents.size() < count) {
        throw std::logic_error("Draft tree parent_ids do not cover scheduled token count.");
      }
      std::copy_n(parents.begin(), count, cpu.begin() + offset);
    } else {
      std::fill_n(cpu.begin() + offset, count, int32_t{-2});
    }
    offset += count;
  }
  if (!gate_) span.CopyCpuToDevice();
  input_names_.push_back(tree_parent_ids_name.c_str());
  inputs_.push_back(parents_tensor->GetOrtTensor());
  if (owned_parents) owned_inputs_.push_back(std::move(owned_parents));
}

void VarlenDecoderIO::PrepareRotaryPositionIds(
    std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const auto& name = model->config_->model.decoder.inputs.rotary_position_ids;
  if (name.empty()) return;
  const auto declared = model->session_info_.GetInputShape(name);
  if (model->session_info_.GetInputDataType(name) != Ort::TypeToTensorType<int64_t> ||
      declared.size() != 3 || declared[0] != 3 || model->config_->model.context_length <= 0) {
    throw std::runtime_error("Packed rotary history requires int64 [3, batch, history] geometry");
  }
  const size_t capacity = static_cast<size_t>(model->config_->model.context_length);
  for (const auto& request : scheduled_requests) {
    if (request->ProcessedSequenceLength() < 0 ||
        static_cast<size_t>(request->ProcessedSequenceLength()) + request->ScheduledTokenCount() > capacity) {
      throw std::runtime_error("Packed request exceeds the rotary history capacity");
    }
  }
  const std::array<int64_t, 3> shape{3, static_cast<int64_t>(scheduled_requests.size()),
                                     static_cast<int64_t>(capacity)};
  std::unique_ptr<Tensor> owned;
  auto* tensor = graph_buffers_ ? graph_buffers_->rotary_position_ids.get() : nullptr;
  if (!tensor) {
    owned = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int64_t>);
    tensor = owned.get();
  }
  tensor->CreateTensor(shape, graph_buffers_ != nullptr);
  auto positions = tensor->GetDeviceSpan<int64_t>();
  auto cpu = positions.CpuSpan();
  for (size_t row = 0; row < scheduled_requests.size(); ++row) {
    if (scheduled_requests[row]->Media().empty()) {
      for (size_t plane = 0; plane < 3; ++plane)
        std::iota(cpu.begin() + (plane * scheduled_requests.size() + row) * capacity,
                  cpu.begin() + (plane * scheduled_requests.size() + row + 1) * capacity, int64_t{0});
      continue;
    }
    const auto& request = scheduled_requests[row];
    const size_t history = static_cast<size_t>(request->ProcessedSequenceLength()) + request->ScheduledTokenCount();
    std::array<std::span<int64_t>, 3> planes;
    for (size_t plane = 0; plane < 3; ++plane) {
      const auto start = (plane * scheduled_requests.size() + row) * capacity;
      planes[plane] = cpu.subspan(start, history);
      // Keep fixed capture geometry, but never forecast unprocessed image coordinates into its tail.
      std::iota(cpu.begin() + start + history, cpu.begin() + start + capacity, static_cast<int64_t>(history));
    }
    MediaPositions(request->Media(), 0, planes);
  }
  positions.CopyCpuToDevice();
  input_names_.push_back(name.c_str());
  inputs_.push_back(tensor->GetOrtTensor());
  if (owned) owned_inputs_.push_back(std::move(owned));
}

// PagedAttention accepts an optional three-value `attention_metadata` CPU input. Qwen's selected-only
// SparsePagedAttention uses five values, with local-main and auxiliary bounds set to zero because it
// selects entries exclusively from the main cache. These values select backends and size launch
// dimensions and workspaces; they never form a mask boundary.
//
// The engine already has both quantities on the host while it builds the sequence length inputs, so
// this costs nothing. Eager bounds are exact. Captured bounds describe the entire graph bucket so
// they remain valid when the graph is replayed for different requests.
void VarlenDecoderIO::PrepareAttentionMetadata(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const std::string& metadata_name = model->config_->model.decoder.inputs.attention_metadata;
  if (!model->session_info_.HasInput(metadata_name)) {
    // Model was built before `attention_metadata` existed. The operator falls back to the readback.
    return;
  }

  AttentionMetadataValues metadata;
  if (graph_buffers_ != nullptr) {
    if (plan_ == nullptr) {
      throw std::runtime_error("Captured attention metadata requires a step plan.");
    }
    metadata = GetAttentionMetadataForGraphStep(
        *plan_,
        block_table_columns_,
        model->config_->engine.dynamic_batching->block_size);
  } else if (plan_) {
    metadata = GetAttentionMetadataForPlan(*plan_);
  } else {
    for (auto& request : scheduled_requests) {
      const int32_t query_len =
          CheckedMetadataLength(request->ScheduledTokenCount(), "Query length");
      const int32_t kv_len =
          CheckedMetadataLength(request->ProcessedSequenceLength() + query_len, "KV length");
      metadata.max_query_len_bound = std::max(metadata.max_query_len_bound, query_len);
      metadata.max_kv_len_bound = std::max(metadata.max_kv_len_bound, kv_len);
    }
    metadata.max_kv_len_lower_bound = metadata.max_kv_len_bound;
  }

  const auto metadata_shape = model->session_info_.GetInputShape(metadata_name);
  if (metadata_shape.size() != 1) {
    throw std::runtime_error("attention_metadata must be a one-dimensional input.");
  }

  std::vector<int32_t> packed_metadata;
  if (metadata_shape[0] == static_cast<int64_t>(kAttentionMetadataElementCount)) {
    const auto values = PackAttentionMetadata(metadata);
    packed_metadata.assign(values.begin(), values.end());
  } else if (metadata_shape[0] == static_cast<int64_t>(kSparseAttentionMetadataElementCount)) {
    const auto values = PackSparseAttentionMetadata(metadata);
    packed_metadata.assign(values.begin(), values.end());
  } else {
    throw std::runtime_error("attention_metadata must contain three or five values.");
  }

  auto metadata_tensor = std::make_unique<Tensor>(GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<int32_t>);
  metadata_tensor->CreateTensor(std::vector<int64_t>{static_cast<int64_t>(packed_metadata.size())});
  auto metadata_span = metadata_tensor->GetDeviceSpan<int32_t>().CpuSpan();
  std::copy(packed_metadata.begin(), packed_metadata.end(), metadata_span.begin());

  input_names_.push_back(metadata_name.c_str());
  inputs_.push_back(metadata_tensor->GetOrtTensor());
  owned_inputs_.push_back(std::move(metadata_tensor));
}

size_t VarlenDecoderIO::TokenCount(ScheduledRequests& scheduled_requests) const {
  const StepPlan* plan = plan_;
  if (plan) {
    return plan->token_count;
  }
  return std::accumulate(scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                         [](size_t sum, const std::shared_ptr<Request>& request) {
                           return sum + request->ScheduledTokenCount();
                         });
}

void VarlenDecoderIO::PrepareLogitsIndices(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  if (logits_are_per_token_) {
    if (plan_) {
      if (plan_->requests.size() != scheduled_requests.size()) {
        throw std::runtime_error("Step plan size does not match logits batch size.");
      }
      for (size_t i = 0; i < plan_->requests.size(); ++i) {
        const auto& entry = plan_->requests[i];
        if (entry.request != scheduled_requests[i]) {
          throw std::runtime_error("Step plan order does not match logits batch order.");
        }
      }
      if (logits_are_selected_ && graph_buffers_ == nullptr &&
          model->p_device_inputs_->GetType() == DeviceType::CPU &&
          plan_->requests.size() == 1 && plan_->requests.front().is_prefill &&
          plan_->requests.front().draft_token_count == 0 &&
          !scheduled_requests[0]->IsChunkComplete()) {
        const auto& decoder = model->config_->model.decoder;
        if (decoder.allow_zero_selected_logits) {
          const auto indices_shape = model->session_info_.GetInputShape(decoder.inputs.logits_indices);
          const auto logits_shape = model->session_info_.GetOutputShape(decoder.outputs.logits);
          skip_prefill_logits_ = indices_shape.size() == 1 && indices_shape[0] < 0 &&
                                 logits_shape.size() == 2 && logits_shape[0] < 0;
        }
      }
      if (!skip_prefill_logits_) {
        valid_token_indices_ = GetSelectedLogitsIndices(*plan_);
      }
    } else {
      valid_token_indices_.reserve(scheduled_requests.size());
      size_t running_length = 0;
      for (const auto& request : scheduled_requests) {
        valid_token_indices_.push_back(running_length + request->ScheduledTokenCount() - 1);
        running_length += request->ScheduledTokenCount();
      }
    }
  } else {
    if (plan_ && std::any_of(plan_->requests.begin(), plan_->requests.end(),
                             [](const RequestStepPlan& entry) {
                               return entry.draft_token_count != 0;
                             })) {
      throw std::runtime_error(
          "Verifying draft tokens requires a model whose logits have one row per packed token; "
          "this model returned only one logits row per request.");
    }
    valid_token_indices_.reserve(scheduled_requests.size());
    for (size_t i = 0; i < scheduled_requests.size(); ++i) {
      valid_token_indices_.push_back(i);
    }
  }

  if (!logits_are_selected_) {
    return;
  }

  const auto& name = model->config_->model.decoder.inputs.logits_indices;
  std::unique_ptr<Tensor> owned_indices;
  Tensor* indices{};
  const std::vector<int64_t> shape{static_cast<int64_t>(valid_token_indices_.size())};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->logits_indices) {
      throw std::runtime_error("Captured decoder step has no persistent logits_indices buffer.");
    }
    if (valid_token_indices_.size() > graph_buffers_->max_token_rows) {
      throw std::runtime_error("Selected logits rows exceed the persistent graph buffer capacity.");
    }
    graph_buffers_->logits_indices->CreateTensor(shape, /*make_static=*/true);
    indices = graph_buffers_->logits_indices.get();
  } else {
    owned_indices = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
    owned_indices->CreateTensor(shape);
    indices = owned_indices.get();
  }

  if (!valid_token_indices_.empty()) {
    auto device_span = indices->GetDeviceSpan<int32_t>();
    auto cpu_span = device_span.CpuSpan();
    for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
      if (valid_token_indices_[i] > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("A selected logits row exceeds the int32 graph-input range.");
      }
      cpu_span[i] = static_cast<int32_t>(valid_token_indices_[i]);
    }
    device_span.CopyCpuToDevice();
  }
  input_names_.push_back(name.c_str());
  inputs_.push_back(indices->GetOrtTensor());
  if (owned_indices) {
    owned_inputs_.push_back(std::move(owned_indices));
  }
}

void VarlenDecoderIO::PrepareLogits(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const size_t logits_rows = logits_are_selected_
                                 ? valid_token_indices_.size()
                                 : (logits_are_per_token_ ? TokenCount(scheduled_requests)
                                                          : scheduled_requests.size());
  const std::vector<int64_t> logits_shape = {
      static_cast<int64_t>(logits_rows),
      static_cast<int64_t>(model->config_->model.vocab_size)};
  const auto logits_type =
      model->session_info_.GetOutputDataType(model->config_->model.decoder.outputs.logits);
  if (graph_buffers_ != nullptr) {
    graph_buffers_->logits->CreateTensor(logits_shape, /*make_static=*/true);
    active_logits_ = graph_buffers_->logits.get();
  } else if (decode_workspace_ != nullptr &&
             (active_logits_ = decode_workspace_->AcquireLogits(
                  model->p_device_logits_, logits_type, logits_shape)) != nullptr) {
  } else {
    logits_ = std::make_unique<Tensor>(model->p_device_logits_, logits_type);
    logits_->CreateTensor(logits_shape);
    active_logits_ = logits_.get();
  }

  output_names_.push_back(model->config_->model.decoder.outputs.logits.c_str());
  outputs_.push_back(active_logits_->GetOrtTensor());
}

void VarlenDecoderIO::PrepareHiddenStates(std::shared_ptr<DecoderOnly_Model> model,
                                          ScheduledRequests& scheduled_requests) {
  // Bind this optional output only when the Engine declared that it consumes these hidden states.
  // A model may expose hidden states for other clients without requiring the Engine to produce them
  // each step.
  const auto& hidden_states_name = model->config_->model.decoder.outputs.hidden_states;
  if (!model->config_->engine.hidden_states_output_required ||
      hidden_states_name.empty() || !model->session_info_.HasOutput(hidden_states_name)) {
    return;
  }

  // Always one row per packed token, matching the packed input order, so a draft head can be fed
  // the hidden state of whichever tokens the verify step accepted. Note this is not necessarily
  // the logits row count: a pruned LM head emits only one logits row per request.
  const auto shape = model->session_info_.GetOutputShape(hidden_states_name);
  if (shape.size() != 2 || shape[1] <= 0) {
    throw std::runtime_error("hidden_states output must be 2-D with a static width.");
  }
  const std::vector<int64_t> hidden_states_shape = {
      static_cast<int64_t>(TokenCount(scheduled_requests)),
      shape[1]};
  const auto hidden_type = model->session_info_.GetOutputDataType(hidden_states_name);
  if (graph_buffers_ != nullptr && graph_buffers_->hidden_states != nullptr) {
    graph_buffers_->hidden_states->CreateTensor(hidden_states_shape, /*make_static=*/true);
    active_hidden_states_ = graph_buffers_->hidden_states.get();
  } else if (decode_workspace_ != nullptr &&
             (active_hidden_states_ = decode_workspace_->AcquireHiddenStates(
                  model->p_device_inputs_, hidden_type, hidden_states_shape)) != nullptr) {
  } else {
    hidden_states_ = std::make_unique<Tensor>(model->p_device_inputs_, hidden_type);
    hidden_states_->CreateTensor(hidden_states_shape);
    active_hidden_states_ = hidden_states_.get();
  }

  output_names_.push_back(hidden_states_name.c_str());
  outputs_.push_back(active_hidden_states_->GetOrtTensor());
}

void VarlenDecoderIO::PrepareAuxHiddenStates(std::shared_ptr<DecoderOnly_Model> model,
                                             ScheduledRequests& scheduled_requests) {
  // Only models exported with aux_hidden_state_layers expose this; it is what a DFlash 2 drafter
  // turns into its own per-layer K/V. Engine construction points this at
  // model.dflash2.main_aux_hidden_states when a drafter is configured.
  const auto& name = model->config_->model.decoder.outputs.aux_hidden_states;
  if (!model->config_->engine.aux_hidden_states_output_required ||
      name.empty() || !model->session_info_.HasOutput(name)) {
    return;
  }
  const auto shape = model->session_info_.GetOutputShape(name);
  if (shape.size() != 2 || shape[1] <= 0) {
    throw std::runtime_error("aux_hidden_states must be 2-D with a static width.");
  }
  const std::vector<int64_t> output_shape{
      static_cast<int64_t>(TokenCount(scheduled_requests)), shape[1]};
  const auto aux_type = model->session_info_.GetOutputDataType(name);
  if (graph_buffers_ != nullptr && graph_buffers_->aux_hidden_states != nullptr) {
    graph_buffers_->aux_hidden_states->CreateTensor(output_shape, /*make_static=*/true);
    active_aux_hidden_states_ = graph_buffers_->aux_hidden_states.get();
  } else if (decode_workspace_ != nullptr &&
             (active_aux_hidden_states_ = decode_workspace_->AcquireAuxHiddenStates(
                  model->p_device_inputs_, aux_type, output_shape)) != nullptr) {
  } else {
    aux_hidden_states_ = std::make_unique<Tensor>(model->p_device_inputs_, aux_type);
    aux_hidden_states_->CreateTensor(output_shape);
    active_aux_hidden_states_ = aux_hidden_states_.get();
  }

  output_names_.push_back(name.c_str());
  outputs_.push_back(active_aux_hidden_states_->GetOrtTensor());
}

bool VarlenDecoderIO::TryGetCpuFp16LogitsRows(
    std::vector<std::span<const uint16_t>>& rows) const {
  if (skip_prefill_logits_ || active_logits_ == nullptr ||
      model_.p_device_logits_->GetType() != DeviceType::CPU ||
      active_logits_->GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    return false;
  }
  const auto shape = active_logits_->GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return false;
  }
  const size_t vocab_size = static_cast<size_t>(shape[1]);
  const size_t total_rows = static_cast<size_t>(shape[0]);
  const auto* base = static_cast<const uint16_t*>(active_logits_->GetRawData());
  rows.clear();
  rows.reserve(valid_token_indices_.size());
  for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
    const size_t output_row = logits_are_selected_ ? i : valid_token_indices_[i];
    if (output_row >= total_rows) {
      rows.clear();
      return false;
    }
    rows.emplace_back(base + output_row * vocab_size, vocab_size);
  }
  return true;
}

std::vector<DeviceSpan<float>> VarlenDecoderIO::ProcessLogits() {
  if (skip_prefill_logits_) {
    // Keep the request-indexed slot; an incomplete prefill never samples it.
    return {DeviceSpan<float>{}};
  }
  // The output shape is either [batch_size, vocab_size] or [num_tokens, vocab_size].
  const auto active_logits_shape = active_logits_->GetShape();
  const int64_t vocab_size = active_logits_shape[1];
  const int64_t element_size = static_cast<int64_t>(Ort::SizeOf(active_logits_->GetType()));

  auto logits_bytes = active_logits_->GetByteSpan();
  std::vector<decltype(logits_bytes)> logits_bytes_vector;
  for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
    const size_t output_row = logits_are_selected_ ? i : valid_token_indices_[i];
    auto logits_of_last_token = logits_bytes.subspan(output_row * vocab_size * element_size, vocab_size * element_size);
    logits_bytes_vector.push_back(logits_of_last_token);
  }

  std::vector<DeviceSpan<float>> logits_vector;
  const std::vector<int64_t> logits_shape{static_cast<int64_t>(valid_token_indices_.size()),
                                          vocab_size};

  const bool requires_cast = active_logits_->GetType() != Ort::TypeToTensorType<float>;
  DeviceSpan<float> logits_fp32_span;
  if (requires_cast) {
    logits_fp32_ = std::make_unique<Tensor>(model_.p_device_logits_, Ort::TypeToTensorType<float>);
    logits_fp32_->CreateTensor(logits_shape);
    // Wrapped once so that every row below is a subspan of the same allocation: GetDeviceSpan()
    // wraps the tensor memory afresh on each call, which would leave the rows unrelated.
    logits_fp32_span = logits_fp32_->GetDeviceSpan<float>();
  }

  // Per-request logits occupy contiguous rows. Per-token logits do too on pure decode steps because
  // every request contributes exactly one token. Convert the whole batch in one launch in either case.
  bool rows_are_contiguous = !valid_token_indices_.empty();
  for (size_t i = 0; i < valid_token_indices_.size() && rows_are_contiguous; ++i) {
    rows_are_contiguous = logits_are_selected_ || valid_token_indices_[i] == i;
  }

  if (requires_cast && rows_are_contiguous) {
    CastOrThrow(*model_.p_device_logits_, logits_bytes.Span().data(), logits_fp32_span.Span().data(),
                active_logits_->GetType(), Ort::TypeToTensorType<float>,
                valid_token_indices_.size() * static_cast<size_t>(vocab_size));
    for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
      logits_vector.push_back(logits_fp32_span.subspan(i * vocab_size, vocab_size));
    }
    return logits_vector;
  }

  for (size_t i = 0; i < logits_bytes_vector.size(); ++i) {
    if (requires_cast) {
      auto logits_of_last_token_fp32 = logits_fp32_span.subspan(i * vocab_size, vocab_size);
      void* src_data = logits_bytes_vector[i].Span().data();
      void* dst_data = logits_of_last_token_fp32.Span().data();
      CastOrThrow(*model_.p_device_logits_, src_data, dst_data, active_logits_->GetType(),
                  Ort::TypeToTensorType<float>, vocab_size);
      logits_vector.push_back(logits_of_last_token_fp32);
    } else {
      auto logits_of_last_token_fp32 = model_.p_device_logits_->WrapMemory<float>(
          std::span(reinterpret_cast<float*>(logits_bytes_vector[i].Span().data()), vocab_size));
      logits_vector.push_back(logits_of_last_token_fp32);
    }
  }

  return logits_vector;
}

}  // namespace Generators
