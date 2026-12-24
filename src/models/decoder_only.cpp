#include "generator/generators.h"
#include "decoder_only.h"
#include "engram.h"
#include "io/conv_kv_cache.h"
#include "io/qwen_vl_position_inputs.h"
#include "io/windowed_kv_cache.h"
#include "io/windowed_position_inputs.h"
#include <charconv>
#include <limits>
#include "preprocessing/multi_modal_processor.h"

namespace Generators {
DecoderOnly_Model::DecoderOnly_Model(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{std::move(config)} {
  session_decoder_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());
  session_info_.Add(*session_decoder_);
  auto metadata = session_decoder_->GetModelMetadata();
  const auto keys = metadata->GetCustomMetadataMapKeysAllocated();
  if (std::find(keys.begin(), keys.end(), "com.microsoft.genai.rope_context_length_input") != keys.end()) {
    if (std::find(keys.begin(), keys.end(), "com.microsoft.genai.original_context_length") == keys.end())
      throw std::runtime_error("LongRoPE metadata requires an original context length");
    rope_context_input_ = metadata->LookupCustomMetadataMap("com.microsoft.genai.rope_context_length_input");
    auto original_context = metadata->LookupCustomMetadataMap("com.microsoft.genai.original_context_length");
    auto [end, error] = std::from_chars(original_context.data(), original_context.data() + original_context.size(),
                                        original_context_length_);
    if (rope_context_input_.empty() || error != std::errc{} ||
        end != original_context.data() + original_context.size() ||
        original_context_length_ <= 0 || original_context_length_ == std::numeric_limits<int>::max()) {
      throw std::runtime_error("LongRoPE metadata requires an input name and a valid original context length");
    }

    if (session_info_.GetInputDataType(rope_context_input_) != Ort::TypeToTensorType<int64_t> ||
        !session_info_.GetInputShape(rope_context_input_).empty()) {
      throw std::runtime_error("LongRoPE context input must be an int64 scalar");
    }
  }

  if (!config_->model.engram.filename.empty()) {
    engram_session_options_ = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(
        config_->model.engram.session_options.value_or(config_->model.decoder.session_options),
        *engram_session_options_, true, /*disable_graph_capture=*/true);
    session_engram_ = CreateSession(ort_env, config_->model.engram.filename, engram_session_options_.get());
    session_info_.Add(*session_engram_);
  }
  if (!config_->model.embedding.filename.empty()) {
    if (!config_->engine.dynamic_batching) {
      throw std::runtime_error("Decoder-only CPU embedding requires the dynamic-batching Engine.");
    }
    cpu_embedding_ = std::make_shared<CpuEmbedding>(*this, ort_env);
    cpu_embedding_->ValidateConsumer(session_info_, config_->model.decoder.inputs.embeddings);
  }
  if (!config_->model.vision.filename.empty()) {
    if (!cpu_embedding_ || !config_->engine.dynamic_batching || !config_->model.vision.pipeline.empty() ||
        !config_->model.speech.filename.empty()) {
      throw std::runtime_error(
          "Packed vision requires a dynamic-batching decoder with pure CPU embeddings.");
    }
    const auto& inputs = config_->model.decoder.inputs;
    if (!session_info_.HasInput(inputs.position_ids) ||
        session_info_.GetInputShape(inputs.position_ids) != std::vector<int64_t>{3, -1} ||
        session_info_.GetInputDataType(inputs.position_ids) != Ort::TypeToTensorType<int64_t>) {
      throw std::runtime_error("Packed vision requires three-axis int64 decoder position IDs.");
    }
    if (!inputs.rotary_position_ids.empty() &&
        (!session_info_.HasInput(inputs.rotary_position_ids) ||
         session_info_.GetInputShape(inputs.rotary_position_ids) != std::vector<int64_t>{3, -1, -1} ||
         session_info_.GetInputDataType(inputs.rotary_position_ids) != Ort::TypeToTensorType<int64_t>)) {
      throw std::runtime_error("Packed vision rotary history must use three-axis int64 positions.");
    }
    vision_ = std::make_unique<PackedVision>();
    vision_->session_options = OrtSessionOptions::Create();
    vision_->device = CreateSessionOptionsFromConfig(
        config_->model.vision.session_options.value_or(config_->model.decoder.session_options),
        *vision_->session_options, true, /*disable_graph_capture=*/true);
    vision_->session = CreateSession(ort_env, config_->model.vision.filename, vision_->session_options.get());
    vision_->session_info.Add(*vision_->session);
    const auto& vision_config = config_->model.vision;
    const auto pixels = vision_->session_info.GetInputShape(vision_config.inputs.pixel_values);
    const auto features = vision_->session_info.GetOutputShape(vision_config.outputs.image_features);
    if (vision_->session->GetInputNames().size() != 2 || vision_->session->GetOutputNames().size() != 1 ||
        pixels.size() != 2 || pixels[0] >= 0 || pixels[1] <= 0 ||
        vision_->session_info.GetInputDataType(vision_config.inputs.pixel_values) != cpu_embedding_->type_ ||
        vision_->session_info.GetInputShape(vision_config.inputs.image_grid_thw) != std::vector<int64_t>{1, 3} ||
        vision_->session_info.GetInputDataType(vision_config.inputs.image_grid_thw) != Ort::TypeToTensorType<int64_t> ||
        features != std::vector<int64_t>{-1, cpu_embedding_->hidden_size_} ||
        vision_->session_info.GetOutputDataType(vision_config.outputs.image_features) != cpu_embedding_->type_ ||
        vision_config.patch_size <= 0 || vision_config.spatial_merge_size <= 0) {
      throw std::runtime_error("Packed vision encoder does not match the patch/grid/projected-feature contract.");
    }
    vision_->processor = std::make_shared<MultiModalProcessor>(
        *config_, vision_->session_info, GetOrCreatePreprocessingThreadPool(), vision_->session.get());
  }
}

std::unique_ptr<State> DecoderOnly_Model::CreateState(DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params) const {
  if (cpu_embedding_) {
    throw std::runtime_error("Decoder-only CPU embedding requires Engine rather than Generator.");
  }
  if (config_->model.type == "inkling2_loop_text" || config_->model.type == "inkling2_text") {
    throw std::runtime_error("Inkling2 models require Engine rather than Generator.");
  }
  return std::make_unique<DecoderOnly_State>(*this, sequence_lengths_unk, params);
}

void DecoderOnly_Model::InitializeIndexShare(const Config::Model::Mtp::IndexShare& config, OrtEnv&) {
  if (config.base_capacity == 0) return;
  SessionInfo extend_info;
  extend_info.Add(*session_decoder_);
  SessionInfo decode_info;
  decode_info.Add(*session_decoder_);
  const auto indices_shape = extend_info.GetOutputShape(config.indices_output);
  const auto counts_shape = extend_info.GetOutputShape(config.counts_output);
  const int64_t output_capacity = indices_shape.size() == 2 ? indices_shape[1] : 0;
  if (indices_shape.size() != 2 || output_capacity < config.base_capacity ||
      output_capacity > static_cast<int64_t>(config.base_capacity) + config.max_draft_tokens - 1 || counts_shape.size() != 1 ||
      extend_info.GetOutputDataType(config.indices_output) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
      extend_info.GetOutputDataType(config.counts_output) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
      decode_info.GetOutputDataType(config.status_output) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
      decode_info.GetOutputShape(config.status_output).size() != 1) {
    throw std::runtime_error("IndexShare graph outputs do not match their configured int32 selection contract.");
  }
  const std::vector<const char*> selection_inputs{
      config.indices_input.c_str(), config.counts_input.c_str(), "base_row_indices",
      "range_starts", "range_ends"};
  for (const char* name : selection_inputs) {
    if (!decode_info.HasInput(name) || decode_info.GetInputDataType(name) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
      throw std::runtime_error("IndexShare decode graph is missing a configured int32 input.");
    }
    const auto shape = decode_info.GetInputShape(name);
    const bool indices = std::string_view{name} == config.indices_input;
    if (shape.size() != (indices ? 2u : 1u) || (indices && shape[1] != config.base_capacity)) {
      throw std::runtime_error("IndexShare decode input shape does not match the configured selection contract.");
    }
  }
  {
    if (!decode_info.HasInput("mode") || !decode_info.HasInput("projection_rows") ||
        decode_info.GetInputDataType("mode") != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
        decode_info.GetInputShape("mode") != std::vector<int64_t>{1} ||
        decode_info.GetInputDataType("projection_rows") != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        decode_info.GetInputShape("projection_rows").size() != 1) {
      throw std::runtime_error("IndexShare requires an int32[1] mode and int64 projection rows.");
    }
  }
  index_share_config_ = config;
  index_share_config_.max_draft_tokens = static_cast<int>(output_capacity - config.base_capacity + 1);
}

DecoderOnly_State::DecoderOnly_State(const DecoderOnly_Model& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      kv_cache_(model_.p_device_kvcache_->CreateKeyValueCache(*this)),
      recurrent_state_(CreateRecurrentState(*this, /*graph_capture_variants_supported=*/true)),
      ple_state_(CreatePleState(*this)),
      indexer_cache_(CreateIndexerCache(*this)),
      position_inputs_{model_.p_device_inputs_->CreatePositionInputs(*this, sequence_lengths_unk, model_.config_->model.decoder.inputs.attention_mask)} {
  if (model_.config_->model.decoder.sliding_window.has_value() &&
      model_.config_->model.decoder.sliding_window->slide_inputs) {
    if (model_.config_->model.decoder.sliding_window->window_size <= 0) {
      throw std::runtime_error("Window size must be greater than 0");
    }
    if (params.BatchBeamSize() != 1) {
      throw std::runtime_error("Batch beam size must be 1 for sliding a window over input_ids.");
    }
  }
  input_ids_.Add();
  position_inputs_->Add();
  const auto& rope_context_name = model_.rope_context_input_;
  if (!rope_context_name.empty()) {
    const std::array<int64_t, 0> shape{};
    rope_context_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, shape, Ort::TypeToTensorType<int64_t>);
    inputs_.push_back(rope_context_length_.get());
    input_names_.push_back(rope_context_name.c_str());
  }

  logits_.Add();
  if (kv_cache_)
    kv_cache_->Add();
  if (recurrent_state_)
    recurrent_state_->Add();
  if (ple_state_)
    ple_state_->Add();
  if (indexer_cache_)
    indexer_cache_->Add();
  if (model_.session_engram_) {
    engram_state_ = std::make_unique<EngramState>(model_, *model_.session_engram_, params);
    const auto& name = model_.config_->model.decoder.inputs.engram_embeddings;
    const auto shape = model_.session_info_.GetInputShape(name);
    if (shape.size() != 3 || shape.back() <= 0)
      throw std::runtime_error("Generator Engram embeddings require [batch, sequence, static_width]");
    engram_embeddings_ = std::make_unique<Embeddings>(*this, Embeddings::Mode::Input, name, shape.back());
    engram_embeddings_->Add();
  }
  // Models with a hidden_states input (e.g. the MTP self-speculative head) feed the main
  // model's last hidden state. Only created when the config declares the input.
  if (!model_.config_->model.decoder.inputs.hidden_states.empty()) {
    hidden_states_ = std::make_unique<HiddenStatesInputs>(*this);
    hidden_states_->Add();
  }
  // Models that emit a hidden_states output (exported with include_hidden_states, e.g. to feed
  // the MTP head) register it as a managed output so it survives CUDA-graph capture.
  if (!model_.config_->model.decoder.outputs.hidden_states.empty()) {
    hidden_states_output_ = std::make_unique<HiddenStatesOutputs>(*this);
    hidden_states_output_->Add();
  }
}

DecoderOnly_State::~DecoderOnly_State() = default;

bool DecoderOnly_State::SupportsRewind() const {
  return dynamic_cast<const WindowedPositionInputs*>(position_inputs_.get()) == nullptr &&
         dynamic_cast<const WindowedKeyValueCache*>(kv_cache_.get()) == nullptr;
}

bool DecoderOnly_State::SupportsExplicitPrefillLengths() const {
  return dynamic_cast<const Qwen2VLPositionInputs*>(position_inputs_.get()) == nullptr;
}

void DecoderOnly_State::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  extra_inputs_.Add(extra_inputs, model_.session_decoder_->GetInputNames());
}

void DecoderOnly_State::SetHiddenStates(OrtValue* hidden_states) {
  if (hidden_states_)
    hidden_states_->SetValue(hidden_states);
}

DeviceSpan<float> DecoderOnly_State::Run(int total_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  return Run(total_length, next_tokens, next_indices, false);
}

DeviceSpan<float> DecoderOnly_State::Run(int total_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices,
                                         bool all_tokens_valid) {
  const size_t num_tokens = next_tokens.size();
  const auto& chunk_size_opt = params_->search.chunk_size;
  const auto explicit_valid_range = std::exchange(prefill_valid_range_, std::nullopt);
  auto row_valid_lengths = std::exchange(prefill_row_valid_lengths_, {});
  const bool replaying_rope_cache = all_tokens_valid && rope_context_length_ &&
                                    num_tokens == static_cast<size_t>(total_length);
  const bool is_prefill = std::exchange(prefill_pending_, false) || replaying_rope_cache;

  if (rope_context_length_)
    *rope_context_length_->GetTensorMutableData<int64_t>() = total_length;

  std::optional<ValidTokenRange> valid_range;
  if (params_->BatchBeamSize() == 1) {
    if (!is_prefill || all_tokens_valid) {
      valid_range = ValidTokenRange{0, num_tokens};
    } else if (explicit_valid_range.has_value()) {
      explicit_valid_range->ValidateForInputSize(num_tokens);
      valid_range = *explicit_valid_range;
    } else {
      valid_range = InferPrefillValidTokenRangeFromPadId(model_, next_tokens);
    }
  } else if (!row_valid_lengths.empty()) {
    position_inputs_->PreparePrefillBatch(row_valid_lengths);
  }

  const auto& sliding_window = model_.config_->model.decoder.sliding_window;
  if (is_prefill && sliding_window.has_value() && sliding_window->slide_inputs) {
    return RunWithChunking(total_length, next_tokens, next_indices,
                           static_cast<size_t>(sliding_window->window_size),
                           valid_range, all_tokens_valid);
  }

  const bool from_sequence_start = (num_tokens == static_cast<size_t>(total_length));
  if (is_prefill && (first_run_ || from_sequence_start) && chunk_size_opt.has_value() &&
      chunk_size_opt.value() > 0 && num_tokens > chunk_size_opt.value()) {
    return RunWithChunking(total_length, next_tokens, next_indices,
                           chunk_size_opt.value(), valid_range, all_tokens_valid);
  }

  UpdateInputsOutputs(next_tokens, next_indices, total_length, valid_range,
                      /*is_sliding_prefill=*/false, row_valid_lengths, is_prefill);
  if (engram_state_) {
    engram_state_->UpdateInputsOutputs(next_tokens);
    engram_state_->Run(total_length, next_tokens, next_indices);
    engram_embeddings_->UpdateSequenceLength(num_tokens / params_->BatchBeamSize());
    engram_state_->CopyEmbeddingsTo(*engram_embeddings_);
  }
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }

  // Graph capture enabled for token generation case, allowing it to repeat the same graph for each token.
  // MTP speculative decoding also captures the 2-token verify shape (max_graph_capture_length == 2),
  // each captured length getting its own annotation id / static buffers.
  const int seq_len = static_cast<int>(input_ids_.GetShape()[1]);
  const bool graph_capture_this_run =
      params_->use_graph_capture && seq_len >= 1 && seq_len <= params_->max_graph_capture_length &&
      (!indexer_cache_ || !indexer_cache_->UsesHostSequenceLength());
  int graph_capture_variant = recurrent_state_ ? recurrent_state_->GraphCaptureVariant() : 0;
  if (ple_state_) {
    const int ple_graph_capture_variant = ple_state_->GraphCaptureVariant();
    if (recurrent_state_ && recurrent_state_->UsesGraphCaptureDoubleBuffer() &&
        graph_capture_variant != ple_graph_capture_variant)
      throw std::runtime_error("PLE and recurrent state graph-capture buffer variants are out of sync");
    graph_capture_variant = ple_graph_capture_variant;
  }

  // ORT captures by re-running the model inside this one Run(), which over-applies an
  // in-place recurrent state. Let the capture happen, then undo it and replay.
  if (recurrent_state_ && recurrent_state_->StateUpdateCaptureEnabled())
    graph_capture_variant += 2;
  const int graph_id = graph_capture_this_run && recurrent_state_ ? GraphIdForLength(seq_len, graph_capture_variant) : -1;
  if (graph_id > 0 && recurrent_state_ && recurrent_state_->ShouldFixUpGraphCapture(graph_id)) {
    recurrent_state_->SaveForGraphCapture();
    State::Run(*model_.session_decoder_, true, seq_len, graph_capture_variant);
    recurrent_state_->RestoreAfterGraphCapture(graph_id);
  }
  State::Run(*model_.session_decoder_, graph_capture_this_run, seq_len, graph_capture_variant);
  if (kv_cache_) kv_cache_->OnRunComplete();
  if (recurrent_state_) recurrent_state_->SetForwardLength(seq_len);
  if (ple_state_) ple_state_->SetForwardLength(seq_len);

  return logits_.Get(all_tokens_valid);
}

DeviceSpan<float> DecoderOnly_State::RunWithChunking(int total_length, DeviceSpan<int32_t>& next_tokens,
                                                     DeviceSpan<int32_t> next_indices, size_t chunk_size,
                                                     std::optional<ValidTokenRange> valid_range,
                                                     bool all_tokens_valid) {
  // Chunking logic for context phase - process in chunks based on configured chunk_size
  const size_t num_tokens = next_tokens.size();
  size_t processed_tokens = 0;
  int length = total_length - static_cast<int>(num_tokens);

  const auto& sliding_window = model_.config_->model.decoder.sliding_window;
  const bool slide_inputs = sliding_window.has_value() && sliding_window->slide_inputs;
  if (slide_inputs && valid_range.has_value()) {
    input_ids_.PreparePrefill(num_tokens, *valid_range);
    position_inputs_->PreparePrefill(num_tokens, *valid_range);
  }

  size_t logits_chunk_start = ((num_tokens - 1) / chunk_size) * chunk_size;
  if (valid_range.has_value()) {
    if (!valid_range->empty()) {
      logits_chunk_start = ((valid_range->end - 1) / chunk_size) * chunk_size;
    } else if (slide_inputs && sliding_window->alignment == "left") {
      logits_chunk_start = 0;
    }
  }

  DeviceSpan<float> saved_logits{};
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }
  while (processed_tokens < num_tokens) {
    size_t current_chunk_size = std::min(chunk_size, num_tokens - processed_tokens);

    // Create subspans for current chunk
    auto chunk_tokens = next_tokens.subspan(processed_tokens, current_chunk_size);
    const std::optional<ValidTokenRange> chunk_valid =
        valid_range.has_value()
            ? std::optional<ValidTokenRange>{valid_range->Slice(processed_tokens, current_chunk_size)}
            : std::nullopt;
    length = length + static_cast<int>(current_chunk_size);

    // Process this chunk - fills KV cache progressively
    UpdateInputsOutputs(chunk_tokens, next_indices, length, chunk_valid, slide_inputs, {},
                        /*is_prefill=*/true);
    if (engram_state_) {
      engram_state_->UpdateInputsOutputs(chunk_tokens);
      engram_state_->Run(length, chunk_tokens, next_indices);
      engram_embeddings_->UpdateSequenceLength(current_chunk_size / params_->BatchBeamSize());
      engram_state_->CopyEmbeddingsTo(*engram_embeddings_);
    }

    // Graph capture is typically disabled during context phase chunking
    bool graph_capture_this_run = false;  // Disable graph capture during chunking
    State::Run(*model_.session_decoder_, graph_capture_this_run);
    if (kv_cache_) kv_cache_->OnRunComplete();

    if (processed_tokens == logits_chunk_start && processed_tokens + current_chunk_size < num_tokens) {
      auto chunk_logits = logits_.Get(all_tokens_valid);
      saved_logits = model_.p_device_logits_->Allocate<float>(chunk_logits.size());
      saved_logits.CopyFrom(chunk_logits);
    }

    processed_tokens += current_chunk_size;
  }

  // Return logits from the target chunk for potential sampling
  return saved_logits.empty() ? logits_.Get(all_tokens_valid) : saved_logits;
}

void DecoderOnly_State::ValidateRewindTo(size_t index) const {
  if (indexer_cache_) indexer_cache_->ValidateRewindTo(index);
  if (recurrent_state_) recurrent_state_->ValidateRewindTo(index);
  if (ple_state_) ple_state_->ValidateRewindTo(index);
  if (engram_state_) engram_state_->ValidateRewindTo(index);
}

void DecoderOnly_State::RewindTo(size_t index) {
  ValidateRewindTo(index);
  prefill_pending_ = false;
  prefill_valid_range_.reset();
  prefill_row_valid_lengths_.clear();
  if (engram_state_) engram_state_->RewindTo(index);
  position_inputs_->RewindTo(index);
  if (kv_cache_)
    kv_cache_->RewindTo(index);
  if (recurrent_state_)
    recurrent_state_->RewindTo(index);
  if (ple_state_)
    ple_state_->RewindTo(index);
  if (indexer_cache_)
    indexer_cache_->RewindTo(index);
}

bool DecoderOnly_State::SupportsGreedyBlock() const {
  const auto& decoder = model_.config_->model.decoder;
  const auto& inputs = decoder.inputs;
  const auto logits_type = logits_.GetType();
  const auto input_ids_type = model_.session_info_.GetInputDataType(inputs.input_ids);
  return params_->use_graph_capture && params_->IsPastPresentShareBufferEnabled(model_.config_->model.type) &&
         SupportsRewind() && !HasConvKeyValueCache(model_) &&
         model_.IsPruned() && !decoder.sliding_window &&
         (logits_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || logits_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) &&
         (input_ids_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || input_ids_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) &&
         !recurrent_state_ && !ple_state_ && !indexer_cache_ && !engram_state_ &&
         !rope_context_length_ && !hidden_states_ && !hidden_states_output_ &&
         p_session_device_inputs_->GetType() == DeviceType::WEBGPU &&
         !model_.session_info_.HasInput(inputs.current_sequence_length) &&
         !model_.session_info_.HasInput(inputs.past_sequence_length);
}

OrtValue* DecoderOnly_State::GetRawLogitsTensor(ONNXTensorElementDataType& out_type) const {
  out_type = logits_.GetType();
  return logits_.GetRawOrtTensor();
}

OrtValue* DecoderOnly_State::PrepareGreedyBlockInputIds(ONNXTensorElementDataType& out_type) {
  return input_ids_.PrepareSingleTokenInput(out_type);
}

OrtValue* DecoderOnly_State::RunGreedyBlockFirstStep(int total_length, DeviceSpan<int32_t>& next_tokens,
                                                     ONNXTensorElementDataType& out_logits_type) {
  UpdateInputsOutputs(next_tokens, {}, total_length);
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }
  const bool graph_capture_this_run = params_->use_graph_capture && params_->max_graph_capture_length >= 1;
  State::Run(*model_.session_decoder_, graph_capture_this_run, 1, 0);
  if (kv_cache_) kv_cache_->OnRunComplete();
  out_logits_type = logits_.GetType();
  return logits_.GetRawOrtTensor();
}

OrtValue* DecoderOnly_State::RunGreedyBlockStep(int total_length, ONNXTensorElementDataType& out_logits_type) {
  // Caller has already written the single next token directly into the prepared input_ids_ buffer.
  position_inputs_->Update({}, total_length, 1);
  if (kv_cache_)
    kv_cache_->Update({}, total_length);
  logits_.Update({}, 1);
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }
  const bool graph_capture_this_run = params_->use_graph_capture && params_->max_graph_capture_length >= 1;
  State::Run(*model_.session_decoder_, graph_capture_this_run, 1, 0);
  if (kv_cache_) kv_cache_->OnRunComplete();
  out_logits_type = logits_.GetType();
  return logits_.GetRawOrtTensor();
}

void DecoderOnly_State::SnapshotState(size_t position) {
  if (engram_state_) engram_state_->SnapshotState(position);
  if (recurrent_state_)
    recurrent_state_->Snapshot(position);
  if (ple_state_)
    ple_state_->Snapshot(position);
  if (indexer_cache_)
    indexer_cache_->Snapshot(position);
}

bool DecoderOnly_State::HasCroppableRecurrentState() const {
  return recurrent_state_ && recurrent_state_->IsWindowed() && !ple_state_ && !engram_state_ &&
         (!indexer_cache_ || indexer_cache_->HasStateUpdates());
}

int64_t DecoderOnly_State::RecurrentStateWindow() const {
  return recurrent_state_ ? recurrent_state_->StateWindow() : 1;
}

void DecoderOnly_State::ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
  (void)new_length;
  if (recurrent_state_) recurrent_state_->ValidateCropPosition(recurrent_position);
  if (ple_state_) ple_state_->ValidateCropPosition(recurrent_position);
  if (engram_state_) engram_state_->ValidateAcceptedPrefix(recurrent_position + 1);
  if (indexer_cache_) indexer_cache_->ValidateAcceptedPrefix(recurrent_position + 1);
}

void DecoderOnly_State::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ValidateCropToAccepted(new_length, recurrent_position);
  // Roll the attention KV cache + position back to the committed length, and crop the recurrent
  // state to the state AFTER verify token `recurrent_position` (no replay forward). Used by
  // lossless multi-token MTP partial accept.
  position_inputs_->RewindTo(new_length);
  if (kv_cache_)
    kv_cache_->RewindTo(new_length);
  if (recurrent_state_)
    recurrent_state_->CropToPosition(recurrent_position);
  if (ple_state_)
    ple_state_->CropToPosition(recurrent_position);
  if (indexer_cache_)
    indexer_cache_->CommitAcceptedPrefix(recurrent_position + 1);
}

void DecoderOnly_State::UpdateInputsOutputs(DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> beam_indices,
                                            int total_length, std::optional<ValidTokenRange> valid_range,
                                            bool is_sliding_prefill,
                                            std::span<const size_t> row_valid_lengths,
                                            bool is_prefill) {
  input_ids_.Update(next_tokens, valid_range);
  size_t new_length = static_cast<size_t>(input_ids_.GetShape()[1]);

  // Determine effective lengths for position_ids and KV cache based on sliding window config
  int position_length = total_length;
  int kv_cache_length = total_length;

  const auto& sliding_window = model_.config_->model.decoder.sliding_window;
  if (sliding_window.has_value() && sliding_window->window_size > 0) {
    const int window_size = sliding_window->window_size;

    // Position IDs are clamped when slide_inputs is true
    if (sliding_window->slide_inputs) {
      position_length = std::min(total_length, window_size);
    }

    // KV cache is clamped when slide_key_value_cache is true on EP-managed sliding caches
    if (sliding_window->slide_key_value_cache &&
        !UsesNonRewindableWindowedKeyValueCache(model_, model_.config_->model.decoder)) {
      kv_cache_length = std::min(total_length, window_size);
    }
  }

  if (is_sliding_prefill && valid_range.has_value()) {
    position_inputs_->UpdatePrefillWindow(next_tokens, *valid_range, position_length, static_cast<int>(new_length));
  } else {
    position_inputs_->Update(next_tokens, position_length, static_cast<int>(new_length));
  }
  if (kv_cache_) {
    const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
        model_.config_->model.decoder, is_prefill || is_sliding_prefill, new_length);
    kv_cache_->Prepare(beam_indices, kv_cache_length, next_kv_width);
  }
  if (recurrent_state_)
    recurrent_state_->Update();
  if (ple_state_)
    ple_state_->Update();
  if (indexer_cache_)
    indexer_cache_->Update(beam_indices, total_length, static_cast<int>(new_length));
  if (hidden_states_)
    hidden_states_->Update(static_cast<int>(new_length));
  if (hidden_states_output_)
    hidden_states_output_->Update(static_cast<int>(new_length));
  if (recurrent_state_)
    recurrent_state_->SetForwardLength(static_cast<int>(new_length));
  logits_.Update(next_tokens, new_length, valid_range, row_valid_lengths);
}

}  // namespace Generators
