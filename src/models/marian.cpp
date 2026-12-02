// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "generator/generators.h"
#include "marian.h"
#include "utils.h"

namespace Generators {

namespace {
constexpr std::string_view kCachedSourceProjectionPrefix{"cached_source_projection_"};

bool HasDynamicDim(const std::vector<int64_t>& shape, size_t axis) {
  return axis < shape.size() && shape[axis] < 0;
}

bool IsEosToken(const std::vector<int>& eos_token_ids, int32_t token) {
  return std::find(eos_token_ids.begin(), eos_token_ids.end(), token) != eos_token_ids.end();
}

std::unique_ptr<OrtValue> GatherBatchAxis0Cpu(const OrtValue& src,
                                              std::span<const size_t> keep_positions,
                                              Ort::Allocator& allocator) {
  const auto info = src.GetTensorTypeAndShapeInfo();
  const auto elem_type = info->GetElementType();
  auto shape = info->GetShape();
  const size_t new_batch = keep_positions.size();
  shape[0] = static_cast<int64_t>(new_batch);

  size_t row_elems = 1;
  for (size_t d = 1; d < shape.size(); ++d) {
    row_elems *= static_cast<size_t>(shape[d]);
  }
  const size_t row_bytes = row_elems * Ort::SizeOf(elem_type);

  auto dst = OrtValue::CreateTensor(allocator, shape, elem_type);
  const auto* src_bytes = static_cast<const uint8_t*>(src.GetTensorRawData());
  auto* dst_bytes = static_cast<uint8_t*>(dst->GetTensorMutableRawData());
  for (size_t j = 0; j < new_batch; ++j) {
    std::memcpy(dst_bytes + j * row_bytes, src_bytes + keep_positions[j] * row_bytes, row_bytes);
  }
  return dst;
}

std::string ShapeString(std::span<const int64_t> shape, std::span<const char* const> symbols = {}) {
  std::string result{"["};
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0)
      result += ", ";
    result += shape[i] < 0 && !symbols.empty() && symbols[i][0] != '\0'
                  ? symbols[i]
                  : std::to_string(shape[i]);
  }
  return result + "]";
}

bool SameDimensions(const std::vector<int64_t>& left, const std::vector<const char*>& left_symbols,
                    const std::vector<int64_t>& right, const std::vector<const char*>& right_symbols, size_t count) {
  if (left.size() < count || right.size() < count)
    return false;
  for (size_t i = 0; i < count; ++i) {
    if (left[i] != right[i] ||
        (left[i] < 0 && std::strcmp(left_symbols[i], right_symbols[i]) != 0))
      return false;
  }
  return true;
}
}  // namespace

MarianModel::MarianModel(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{std::move(config)} {
  encoder_session_options_ = OrtSessionOptions::Create();
  // Some EPs defensively force encoder graph capture off by default (e.g. AMDGPU, where captured
  // replay of this control-flow graph is unproven); ask the device rather than hard-coding its type.
  // DML's default-on capture behavior is intentionally unchanged.
  const bool disable_encoder_graph_capture = p_device_ && p_device_->DisablesEncoderGraphCapture();
  CreateSessionOptionsFromConfig(config_->model.encoder.session_options.has_value() ? config_->model.encoder.session_options.value() : config_->model.decoder.session_options, *encoder_session_options_, true, /*disable_graph_capture=*/disable_encoder_graph_capture);

  session_encoder_ = CreateSession(ort_env, config_->model.encoder.filename, encoder_session_options_.get());
  session_decoder_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());

  SessionInfo encoder_info, decoder_info;
  encoder_info.Add(*session_encoder_);
  decoder_info.Add(*session_decoder_);
  std::set<std::string> cache_names;
  for (const auto& name : session_encoder_->GetInputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      throw std::runtime_error("Marian cache '" + name + "' must not be an encoder input");
  }
  for (const auto& name : session_decoder_->GetOutputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      throw std::runtime_error("Marian cache '" + name + "' must not be a decoder output");
  }
  for (const auto& name : session_encoder_->GetOutputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      cache_names.insert(name);
  }
  for (const auto& name : session_decoder_->GetInputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      cache_names.insert(name);
  }
  for (const auto& name : cache_names) {
    if (!encoder_info.HasOutput(name) || !decoder_info.HasInput(name)) {
      throw std::runtime_error("Marian cache '" + name + "' requires an encoder output and a matching decoder input");
    }
    const auto input_shape = decoder_info.GetInputShape(name);
    const auto output_shape = encoder_info.GetOutputShape(name);
    const auto input_symbols = decoder_info.GetInputSymbolicShape(name);
    const auto output_symbols = encoder_info.GetOutputSymbolicShape(name);
    const auto input_type = decoder_info.GetInputDataType(name);
    const auto output_type = encoder_info.GetOutputDataType(name);
    const auto source_shape = encoder_info.GetOutputShape(config_->model.encoder.outputs.encoder_outputs);
    const auto source_symbols = encoder_info.GetOutputSymbolicShape(config_->model.encoder.outputs.encoder_outputs);
    if (input_shape.size() != 3 || output_shape.size() != 3 ||
        !SameDimensions(input_shape, input_symbols, output_shape, output_symbols, 3) ||
        !SameDimensions(output_shape, output_symbols, source_shape, source_symbols, 2) ||
        output_shape[0] == 0 || output_shape[1] == 0 || output_shape[2] <= 0 ||
        input_type != output_type ||
        (output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)) {
      throw std::runtime_error(
          "Marian cache '" + name +
          "' requires matching float32 or float16 [batch, source, projection] tensors "
          "with a fixed projection width and the encoder's batch/source dimensions: encoder output " +
          ShapeString(output_shape, output_symbols) + " (type " + std::to_string(output_type) +
          "), decoder input " + ShapeString(input_shape, input_symbols) + " (type " + std::to_string(input_type) +
          "), encoder source " + ShapeString(source_shape, source_symbols));
    }
    cached_source_projections_.push_back({name, {output_shape[0], output_shape[1], output_shape[2]}, output_type});
  }
  session_info_.Add(*session_decoder_);
  session_info_.Add(*session_encoder_);

  // Active-row EOS compaction requires dynamic batch dims on all decoder IOs.
  decoder_supports_dynamic_batch_ =
      HasDynamicDim(decoder_info.GetInputShape(config_->model.decoder.inputs.input_ids), 0) &&
      HasDynamicDim(decoder_info.GetInputShape(config_->model.decoder.inputs.encoder_hidden_states), 0) &&
      HasDynamicDim(decoder_info.GetInputShape(config_->model.decoder.inputs.encoder_attention_mask), 0) &&
      HasDynamicDim(decoder_info.GetInputShape(config_->model.decoder.inputs.rnn_prev_states), 1) &&
      HasDynamicDim(decoder_info.GetOutputShape(config_->model.decoder.outputs.rnn_states), 1) &&
      HasDynamicDim(decoder_info.GetOutputShape(config_->model.decoder.outputs.logits), 0);
  if (decoder_supports_dynamic_batch_) {
    for (const auto& projection : cached_source_projections_) {
      if (projection.shape[0] >= 0) {
        decoder_supports_dynamic_batch_ = false;
        break;
      }
    }
  }
}

MarianLogits::MarianLogits(State& state)
    : state_{state},
      shape_{static_cast<int64_t>(state_.params_->BatchBeamSize()), model_.config_->model.vocab_size},
      type_{model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.logits)} {
  output_raw_ = std::make_unique<Tensor>(model_.p_device_inputs_, type_);
}

std::unique_ptr<State> MarianModel::CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const {
  if (!cached_source_projections_.empty() &&
      (p_device_->GetType() != DeviceType::CPU || params.search.num_beams != 1 || !params.IsGreedySampling())) {
    throw std::runtime_error("Marian cached projections support CPU greedy generation with one beam only");
  }
  return std::make_unique<MarianState>(*this, sequence_lengths, params);
}

MarianState::MarianState(const MarianModel& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      encoder_attention_mask_{model, *this, sequence_lengths_unk, model_.config_->model.encoder.inputs.attention_mask},
      cached_source_projections_(model.cached_source_projections_.size()),
      attention_mask_{model, *this, sequence_lengths_unk, model_.config_->model.decoder.inputs.encoder_attention_mask},
      can_compact_batch_{model.decoder_supports_dynamic_batch_ &&
                         params.search.num_beams == 1 &&
                         params.search.batch_size > 1 &&
                         !params.use_graph_capture &&
                         model.p_device_inputs_->GetType() == DeviceType::CPU &&
                         model.p_device_kvcache_->GetType() == DeviceType::CPU},
      cached_source_projection_input_indices_(model.cached_source_projections_.size(), ~0U) {
  const size_t batch_size = static_cast<size_t>(params.search.batch_size);
  active_batch_indices_.resize(batch_size);
  for (size_t i = 0; i < batch_size; ++i) {
    active_batch_indices_[i] = i;
  }
}

DeviceSpan<float> MarianLogits::Get() {
  // The model's output logits are {batch_size*num_beams, vocab_size}

  // TODO(apsonawane): Fix the issue with output_raw not getting updated properly
  // OrtValue* logits_of_last_token = output_raw_->GetOrtTensor();
  OrtValue* logits_of_last_token = state_.outputs_[output_index_];

  // Convert from float16 to float32 if necessary
  if (type_ == Ort::TypeToTensorType<Ort::Float16_t>) {
    Cast(*logits_of_last_token, logits_of_last_token_fp32_, *model_.p_device_inputs_, Ort::TypeToTensorType<float>);
    logits_of_last_token = logits_of_last_token_fp32_.get();
  }

  if (logits_.empty() || logits_of_last_token->GetTensorMutableRawData() != logits_.Span().data())
    logits_ = WrapTensor<float>(*model_.p_device_inputs_, *logits_of_last_token);

  return logits_;
}

void MarianLogits::Update(const DeviceSpan<int32_t>& next_tokens, size_t new_kv_length) {
  if (output_raw_->ort_tensor_ && static_cast<size_t>(output_raw_->GetShape()[1]) == new_kv_length && new_kv_length == 1) {
    return;
  }

  output_raw_->CreateTensor(shape_, state_.params_->use_graph_capture);
  state_.outputs_[output_index_] = output_raw_->GetOrtTensor();
}

void MarianLogits::Add() {
  output_index_ = state_.outputs_.size();

  state_.output_names_.push_back(model_.config_->model.decoder.outputs.logits.c_str());
  state_.outputs_.push_back(output_raw_->GetOrtTensor());
}

MarianInputIDs::MarianInputIDs(State& state)
    : state_{state} {
  name_ = model_.config_->model.decoder.inputs.input_ids.c_str();
  shape_ = {state_.params_->BatchBeamSize()};
  type_ = model_.session_info_.GetInputDataType(name_);

  value_ = std::make_unique<Tensor>(model_.p_device_inputs_, Ort::TypeToTensorType<int32_t>);
  cast_value_ = std::make_unique<Tensor>(model_.p_device_inputs_, Ort::TypeToTensorType<int64_t>);
}

void MarianInputIDs::Add() {
  input_index_ = state_.inputs_.size();

  state_.inputs_.push_back(value_->GetOrtTensor());
  state_.input_names_.push_back(name_);
}

void MarianInputIDs::Update(DeviceSpan<int32_t> new_tokens) {
  // The tensor holds one token per batch*beam entry. The copy below is
  // unchecked in release builds (DeviceSpan::CopyFrom only asserts) and always
  // copies the destination's length, so a shorter source is read past its end
  // and the tail fills with unrelated memory. That is then consumed as token
  // ids by the decoder's embedding gather, which reads out of bounds.
  // Validate explicitly so the caller gets a diagnosable error instead.
  if (new_tokens.size() != static_cast<size_t>(shape_[0])) {
    throw std::runtime_error(
        "MarianInputIDs::Update: got " + std::to_string(new_tokens.size()) +
        " token(s) but the input tensor holds " + std::to_string(shape_[0]) +
        " (batch_size * num_beams). Every batch entry needs exactly one token.");
  }

  if (model_.p_device_inputs_->GetType() == DeviceType::CPU) {
    UpdateCpu(new_tokens.CpuSpan());
    return;
  }

  if (!value_->GetOrtTensor() || value_->GetShape()[0] != shape_[0]) {
    value_->CreateTensor(shape_, state_.params_->use_graph_capture);
  }
  state_.inputs_[input_index_] = value_->GetOrtTensor();

  // Update input_ids with next tokens
  auto data_span = value_->GetDeviceSpan<int32_t>();
  data_span.CopyFrom(new_tokens);

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    if (!cast_value_->GetOrtTensor() || cast_value_->GetShape()[0] != shape_[0]) {
      cast_value_->CreateTensor(shape_, state_.params_->use_graph_capture);
    }
    Cast(*value_->GetOrtTensor(), cast_value_->ort_tensor_, *model_.p_device_inputs_, type_);
    state_.inputs_[input_index_] = cast_value_->GetOrtTensor();
  }
}

void MarianInputIDs::UpdateCpu(std::span<const int32_t> new_tokens) {
  const int64_t new_batch = static_cast<int64_t>(new_tokens.size());
  shape_[0] = new_batch;

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    if (!cast_value_->GetOrtTensor() || cast_value_->GetShape()[0] != shape_[0]) {
      cast_value_->CreateTensor(shape_, state_.params_->use_graph_capture);
    }
    auto dst = cast_value_->GetDeviceSpan<int64_t>().CpuSpan();
    for (size_t i = 0; i < new_tokens.size(); ++i) {
      dst[i] = static_cast<int64_t>(new_tokens[i]);
    }
    state_.inputs_[input_index_] = cast_value_->GetOrtTensor();
    return;
  }

  if (!value_->GetOrtTensor() || value_->GetShape()[0] != shape_[0]) {
    value_->CreateTensor(shape_, state_.params_->use_graph_capture);
  }
  auto dst = value_->GetDeviceSpan<int32_t>().CpuSpan();
  std::copy(new_tokens.begin(), new_tokens.end(), dst.begin());
  state_.inputs_[input_index_] = value_->GetOrtTensor();
}

DeviceSpan<float> MarianState::Run(int current_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices) {
  const int64_t encoder_hidden_size = model_.config_->model.encoder.hidden_size;
  if (first_run_) {
    // Initialize the encoder and run it once
    encoder_input_ids_.name_ = model_.config_->model.encoder.inputs.input_ids.c_str();
    encoder_input_ids_.Add();

    encoder_attention_mask_.Add();

    // Append eos per sequence at its own unpadded length. PadInputs right-pads,
    // so appending once at the end of the flattened buffer would leave eos
    // behind the padding for every row but the last.
    //
    // The prompt buffer is [batch_size, seq_len]: DefaultInputIDs and
    // DefaultPositionInputs expand it over beams themselves, so only
    // decoder-side tensors are sized batch*beam.
    const size_t batch_size = static_cast<size_t>(params_->search.batch_size);
    const int32_t pad_token_id = model_.config_->model.pad_token_id;
    const int32_t eos_token_id = model_.config_->model.eos_token_id[0];

    auto original_cpu_span = next_tokens.CpuSpan();
    if (batch_size == 0 || original_cpu_span.size() % batch_size != 0) {
      throw std::runtime_error(
          "MarianState::Run: prompt buffer holds " +
          std::to_string(original_cpu_span.size()) +
          " token(s), which is not a positive multiple of batch_size " +
          std::to_string(batch_size) +
          ". The buffer must be a padded [batch_size, sequence_length] block.");
    }
    const size_t src_width = original_cpu_span.size() / batch_size;
    const size_t dst_width = src_width + 1;

    auto extended_tokens = model_.p_device_inputs_->Allocate<int32_t>(batch_size * dst_width);
    auto extended_cpu_span = extended_tokens.CpuSpan();
    for (size_t b = 0; b < batch_size; b++) {
      auto src = original_cpu_span.subspan(b * src_width, src_width);
      auto dst = extended_cpu_span.subspan(b * dst_width, dst_width);

      size_t length = src_width;
      for (size_t i = 0; i < src_width; i++) {
        if (src[i] == pad_token_id) {
          length = i;
          break;
        }
      }

      std::copy(src.begin(), src.begin() + length, dst.begin());
      dst[length] = eos_token_id;
      std::fill(dst.begin() + length + 1, dst.end(), pad_token_id);
    }
    extended_tokens.CopyCpuToDevice();

    encoder_input_ids_.Update(extended_tokens);
    const size_t new_length = static_cast<size_t>(encoder_input_ids_.GetShape()[1]);
    // The mask is built by scanning the token buffer over batch*seq_len, so it
    // must see the extended buffer rather than the original padded one.
    encoder_attention_mask_.Update(extended_tokens, current_length, static_cast<int>(new_length));

    const auto encoder_outputs_type = model_.session_info_.GetOutputDataType(model_.config_->model.encoder.outputs.encoder_outputs.c_str());
    const std::array<int64_t, 3> encoder_outputs_shape{encoder_input_ids_.GetShape()[0], encoder_input_ids_.GetShape()[1], encoder_hidden_size};
    encoder_outputs_ = OrtValue::CreateTensor(model_.p_device_inputs_->GetAllocator(), encoder_outputs_shape, encoder_outputs_type);

    output_names_.push_back(model_.config_->model.encoder.outputs.encoder_outputs.c_str());
    outputs_.push_back(encoder_outputs_.get());
    for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
      const auto& projection = model_.cached_source_projections_[i];
      const std::array<int64_t, 3> shape{encoder_outputs_shape[0], encoder_outputs_shape[1], projection.shape[2]};
      for (size_t dim = 0; dim < 2; ++dim) {
        if (projection.shape[dim] >= 0 && projection.shape[dim] != shape[dim]) {
          throw std::runtime_error("Marian cache '" + projection.name + "' declares " + ShapeString(projection.shape) +
                                   " but the request requires " + ShapeString(shape));
        }
      }
      cached_source_projections_[i] = OrtValue::CreateTensor(model_.p_device_inputs_->GetAllocator(), shape, projection.type);
      output_names_.push_back(projection.name.c_str());
      outputs_.push_back(cached_source_projections_[i].get());
    }

    if (model_.config_->model.encoder.run_options.has_value()) {
      State::SetRunOptions(model_.config_->model.encoder.run_options.value());
    }
    State::Run(*model_.session_encoder_);

    // Clear inputs and outputs for the decoder
    ClearIO();
    for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
      cached_source_projection_input_indices_[i] = inputs_.size();
      input_names_.push_back(model_.cached_source_projections_[i].name.c_str());
      inputs_.push_back(cached_source_projections_[i].get());
    }

    // Initialize the decoder inputs and outputs
    decoder_input_ids_.name_ = model_.config_->model.decoder.inputs.input_ids.c_str();
    decoder_input_ids_.Add();

    // Every sequence in the batch starts decoding from bos. Decoder tensors are
    // sized batch*beam because beam expansion has already happened by here.
    auto decoder_start_tokens = model_.p_device_inputs_->Allocate<int32_t>(params_->BatchBeamSize());
    std::fill(decoder_start_tokens.CpuSpan().begin(), decoder_start_tokens.CpuSpan().end(),
              model_.config_->model.bos_token_id);
    decoder_start_tokens.CopyCpuToDevice();

    decoder_input_ids_.Update(decoder_start_tokens);

    const std::array<int64_t, 1> past_key_values_length_shape{1};
    past_key_values_length_ = OrtValue::CreateTensor(model_.allocator_cpu_, past_key_values_length_shape, model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.past_key_values_length));
    input_names_.push_back(model_.config_->model.decoder.inputs.past_key_values_length.c_str());
    inputs_.push_back(past_key_values_length_.get());

    *past_key_values_length_->GetTensorMutableData<int64_t>() = -1;

    // attention_mask_.attention_mask_name_ = model_.config_->model.decoder.inputs.encoder_attention_mask;
    const size_t attention_mask_search_start = input_names_.size();
    attention_mask_.Add();
    attention_mask_.Update(extended_tokens, current_length, static_cast<int>(new_length));
    for (size_t i = attention_mask_search_start; i < input_names_.size(); ++i) {
      if (model_.config_->model.decoder.inputs.encoder_attention_mask == input_names_[i]) {
        attention_mask_input_index_ = i;
        break;
      }
    }

    const auto hidden_states_type = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.encoder_hidden_states.c_str());
    const std::array<int64_t, 3> encoder_hidden_states_shape{decoder_input_ids_.GetMarianInputsShape()[0], encoder_input_ids_.GetShape()[1], encoder_hidden_size};
    encoder_hidden_states_ = OrtValue::CreateTensor(model_.p_device_inputs_->GetAllocator(), encoder_hidden_states_shape, hidden_states_type);

    encoder_hidden_states_input_index_ = inputs_.size();
    input_names_.push_back(model_.config_->model.decoder.inputs.encoder_hidden_states.c_str());
    inputs_.push_back(encoder_outputs_.get());

    const auto rnn_states_prev_type = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.rnn_prev_states.c_str());
    const std::array<int64_t, 3> rnn_states_prev_shape{3, decoder_input_ids_.GetMarianInputsShape()[0], encoder_hidden_size};
    rnn_states_prev_ = std::make_unique<Tensor>(model_.p_device_inputs_, rnn_states_prev_type);
    rnn_states_prev_->CreateTensor(rnn_states_prev_shape);

    rnn_states_prev_input_index_ = inputs_.size();
    input_names_.push_back(model_.config_->model.decoder.inputs.rnn_prev_states.c_str());

    auto device_span = rnn_states_prev_->GetByteSpan();
    device_span.Zero();
    inputs_.push_back(rnn_states_prev_->GetOrtTensor());

    const auto rnn_states_type = model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.rnn_states.c_str());
    const std::array<int64_t, 3> rnn_states_shape{3, decoder_input_ids_.GetMarianInputsShape()[0], encoder_hidden_size};
    rnn_states_ = std::make_unique<Tensor>(model_.p_device_inputs_, rnn_states_type);
    rnn_states_->CreateTensor(rnn_states_shape);

    rnn_states_output_index_ = outputs_.size();
    output_names_.push_back(model_.config_->model.decoder.outputs.rnn_states.c_str());
    outputs_.push_back(rnn_states_->GetOrtTensor());
    *past_key_values_length_->GetTensorMutableData<int64_t>() += 1;

    logits_.Add();

    logits_.Update(next_tokens.subspan(next_tokens.size() - 1, 1), 1);

    if (model_.config_->model.decoder.run_options.has_value()) {
      State::SetRunOptions(model_.config_->model.decoder.run_options.value());
    }
    State::Run(*model_.session_decoder_);
    first_run_ = false;
    return logits_.Get();
  }

  const size_t full_batch_size = static_cast<size_t>(params_->search.batch_size);
  if (can_compact_batch_ && next_indices.empty() && attention_mask_input_index_ != ~0U) {
    auto next_tokens_cpu = next_tokens.CpuSpan();
    if (next_tokens_cpu.size() != full_batch_size) {
      throw std::runtime_error(
          "MarianState::Run: got " + std::to_string(next_tokens_cpu.size()) +
          " token(s) but batch_size is " + std::to_string(full_batch_size) + ".");
    }

    const bool compacted_this_step = CompactActiveBatch(next_tokens_cpu);
    if (active_batch_indices_.empty()) {
      EnsureScatteredLogitsInitialized();
      return scattered_logits_;
    }

    if (active_batch_indices_.size() < full_batch_size) {
      active_tokens_.resize(active_batch_indices_.size());
      for (size_t j = 0; j < active_batch_indices_.size(); ++j) {
        active_tokens_[j] = next_tokens_cpu[active_batch_indices_[j]];
      }
      decoder_input_ids_.UpdateCpu(active_tokens_);
      if (!compacted_this_step) {
        UpdateRnnStates(next_indices);
      }

      auto data = past_key_values_length_->GetTensorMutableData<int64_t>();
      *data += 1;

      if (model_.config_->model.decoder.run_options.has_value()) {
        State::SetRunOptions(model_.config_->model.decoder.run_options.value());
      }
      outputs_[logits_.GetOutputIndex()] = compacted_logits_.get();
      State::Run(*model_.session_decoder_);
      return ScatterCompactedLogits();
    }
  }

  // Update the decoder inputs with the next tokens
  decoder_input_ids_.Update(next_tokens);
  UpdateRnnStates(next_indices);

  auto data = past_key_values_length_->GetTensorMutableData<int64_t>();
  *data += 1;

  logits_.Update(next_tokens, 1);

  // Run the decoder
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }
  State::Run(*model_.session_decoder_);
  return logits_.Get();
}

void MarianState::EnsureScatteredLogitsInitialized() {
  if (!scattered_logits_.empty()) {
    return;
  }
  const size_t full_batch_size = static_cast<size_t>(params_->search.batch_size);
  const size_t vocab_size = static_cast<size_t>(model_.config_->model.vocab_size);
  scattered_logits_ = model_.p_device_inputs_->Allocate<float>(full_batch_size * vocab_size);
  auto span = scattered_logits_.CpuSpan();
  std::fill(span.begin(), span.end(), 0.0f);
}

void MarianState::MarkRowFinishedInScatteredLogits(size_t orig_row) {
  EnsureScatteredLogitsInitialized();
  const size_t vocab_size = static_cast<size_t>(model_.config_->model.vocab_size);
  auto row_span = scattered_logits_.CpuSpan().subspan(orig_row * vocab_size, vocab_size);
  std::fill(row_span.begin(), row_span.end(), 0.0f);
  const int32_t eos_token_id = model_.config_->model.eos_token_id[0];
  if (eos_token_id >= 0 && static_cast<size_t>(eos_token_id) < vocab_size) {
    row_span[static_cast<size_t>(eos_token_id)] = 1.0f;
  }
}

bool MarianState::CompactActiveBatch(std::span<const int32_t> next_tokens_cpu) {
  const auto& eos_ids = model_.config_->model.eos_token_id;
  std::vector<size_t> new_active;
  std::vector<size_t> keep_positions;
  new_active.reserve(active_batch_indices_.size());
  keep_positions.reserve(active_batch_indices_.size());

  std::vector<size_t> newly_finished;
  for (size_t pos = 0; pos < active_batch_indices_.size(); ++pos) {
    const size_t orig_row = active_batch_indices_[pos];
    if (IsEosToken(eos_ids, next_tokens_cpu[orig_row])) {
      newly_finished.push_back(orig_row);
    } else {
      new_active.push_back(orig_row);
      keep_positions.push_back(pos);
    }
  }

  if (newly_finished.empty()) {
    return false;
  }

  for (size_t orig_row : newly_finished) {
    MarkRowFinishedInScatteredLogits(orig_row);
  }

  const size_t old_batch = active_batch_indices_.size();
  const size_t new_batch = new_active.size();
  active_batch_indices_ = std::move(new_active);

  if (new_batch == 0) {
    return true;
  }

  auto& allocator = model_.p_device_inputs_->GetAllocator();

  // Compact encoder_outputs_: [old_batch, enc_seq_len, hidden] -> [new_batch, enc_seq_len, hidden]
  encoder_outputs_ = GatherBatchAxis0Cpu(*encoder_outputs_, keep_positions, allocator);
  inputs_[encoder_hidden_states_input_index_] = encoder_outputs_.get();

  // Compact encoder_attention_mask: [old_batch, enc_seq_len] -> [new_batch, enc_seq_len]
  compacted_attention_mask_ = GatherBatchAxis0Cpu(*inputs_[attention_mask_input_index_], keep_positions, allocator);
  inputs_[attention_mask_input_index_] = compacted_attention_mask_.get();

  // Compact cached_source_projections_: [old_batch, enc_seq_len, width] -> [new_batch, enc_seq_len, width]
  for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
    cached_source_projections_[i] = GatherBatchAxis0Cpu(*cached_source_projections_[i], keep_positions, allocator);
    inputs_[cached_source_projection_input_indices_[i]] = cached_source_projections_[i].get();
  }

  // Compact rnn_states_ (previous step output, shape {3, old_batch, hidden}) -> rnn_states_prev_ ({3, new_batch, hidden})
  const int64_t encoder_hidden_size = model_.config_->model.encoder.hidden_size;
  const std::array<int64_t, 3> new_rnn_shape{3, static_cast<int64_t>(new_batch), encoder_hidden_size};
  const auto rnn_prev_type = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.rnn_prev_states.c_str());
  const auto rnn_out_type = model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.rnn_states.c_str());

  auto new_rnn_prev = std::make_unique<Tensor>(model_.p_device_inputs_, rnn_prev_type);
  new_rnn_prev->CreateTensor(new_rnn_shape);

  auto src_bytes = rnn_states_->GetByteSpan().CpuSpan();
  auto dst_bytes = new_rnn_prev->GetByteSpan().CpuSpan();
  constexpr size_t kRnnSlots = 3;
  const size_t row_bytes = src_bytes.size() / (kRnnSlots * old_batch);
  for (size_t slot = 0; slot < kRnnSlots; ++slot) {
    for (size_t j = 0; j < new_batch; ++j) {
      std::memcpy(dst_bytes.data() + (slot * new_batch + j) * row_bytes,
                  src_bytes.data() + (slot * old_batch + keep_positions[j]) * row_bytes,
                  row_bytes);
    }
  }
  rnn_states_prev_ = std::move(new_rnn_prev);
  inputs_[rnn_states_prev_input_index_] = rnn_states_prev_->GetOrtTensor();

  rnn_states_ = std::make_unique<Tensor>(model_.p_device_inputs_, rnn_out_type);
  rnn_states_->CreateTensor(new_rnn_shape);
  outputs_[rnn_states_output_index_] = rnn_states_->GetOrtTensor();

  // Allocate compacted logits output tensor: [new_batch, vocab_size]
  const std::array<int64_t, 2> compacted_logits_shape{static_cast<int64_t>(new_batch), model_.config_->model.vocab_size};
  compacted_logits_ = OrtValue::CreateTensor(allocator, compacted_logits_shape, logits_.GetType());
  outputs_[logits_.GetOutputIndex()] = compacted_logits_.get();

  return true;
}

DeviceSpan<float> MarianState::ScatterCompactedLogits() {
  EnsureScatteredLogitsInitialized();
  const size_t vocab_size = static_cast<size_t>(model_.config_->model.vocab_size);
  auto dst_all = scattered_logits_.CpuSpan();
  // Read from outputs_[output_index_] rather than compacted_logits_ directly,
  // since ExtraOutputs::Update() can reset outputs_[i] to nullptr when the
  // encoder has fewer outputs than the decoder (e.g. uncached Marian models).
  const OrtValue* logits_ort = outputs_[logits_.GetOutputIndex()];

  if (logits_.GetType() == Ort::TypeToTensorType<Ort::Float16_t>) {
    const auto* src = logits_ort->GetTensorData<Ort::Float16_t>();
    for (size_t j = 0; j < active_batch_indices_.size(); ++j) {
      const size_t orig_row = active_batch_indices_[j];
      const Ort::Float16_t* src_row = src + j * vocab_size;
      float* dst_row = dst_all.data() + orig_row * vocab_size;
      for (size_t v = 0; v < vocab_size; ++v) {
        dst_row[v] = ToFloat32(src_row[v]);
      }
    }
  } else {
    const auto* src = logits_ort->GetTensorData<float>();
    for (size_t j = 0; j < active_batch_indices_.size(); ++j) {
      const size_t orig_row = active_batch_indices_[j];
      std::memcpy(dst_all.data() + orig_row * vocab_size, src + j * vocab_size, vocab_size * sizeof(float));
    }
  }
  return scattered_logits_;
}

void MarianState::UpdateRnnStates(DeviceSpan<int32_t> next_indices) {
  if (next_indices.empty()) {
    std::swap(rnn_states_prev_, rnn_states_);
    inputs_[rnn_states_prev_input_index_] = rnn_states_prev_->GetOrtTensor();
    outputs_[rnn_states_output_index_] = rnn_states_->GetOrtTensor();
    return;
  }

  const size_t batch_beam_size = params_->BatchBeamSize();
  auto indices = next_indices.CopyDeviceToCpu();
  if (indices.size() != batch_beam_size) {
    throw std::runtime_error("MarianState::UpdateRnnStates: beam index count does not match batch_size * num_beams");
  }

  auto source = rnn_states_->GetByteSpan();
  auto destination = rnn_states_prev_->GetByteSpan();
  constexpr size_t rnn_state_slots = 3;
  if (source.size() != destination.size() || source.size() % (rnn_state_slots * batch_beam_size) != 0) {
    throw std::runtime_error("MarianState::UpdateRnnStates: recurrent state buffers have incompatible sizes");
  }
  const size_t bytes_per_beam = source.size() / (rnn_state_slots * batch_beam_size);

  for (size_t slot = 0; slot < rnn_state_slots; ++slot) {
    for (size_t destination_beam = 0; destination_beam < batch_beam_size; ++destination_beam) {
      const int32_t source_beam = indices[destination_beam];
      if (source_beam < 0 || static_cast<size_t>(source_beam) >= batch_beam_size) {
        throw std::runtime_error("MarianState::UpdateRnnStates: beam index is out of range");
      }

      auto source_state = source.subspan(
          (slot * batch_beam_size + static_cast<size_t>(source_beam)) * bytes_per_beam,
          bytes_per_beam);
      auto destination_state = destination.subspan(
          (slot * batch_beam_size + destination_beam) * bytes_per_beam,
          bytes_per_beam);
      destination_state.CopyFrom(source_state);
    }
  }
}

}  // namespace Generators
