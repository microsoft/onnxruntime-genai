// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "generator/generators.h"
#include "marian.h"
#include "session_options.h"

#include <algorithm>
#include <cfloat>
#include <fstream>

namespace Generators {

namespace {
constexpr std::string_view kCachedSourceProjectionPrefix{"cached_source_projection_"};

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
    : Model{std::move(config)}, ort_env_{ort_env} {
  encoder_session_options_ = OrtSessionOptions::Create();
  // Some EPs defensively force encoder graph capture off by default (e.g. AMDGPU, where captured
  // replay of this control-flow graph is unproven); ask the resolved encoder device rather than
  // hard-coding its type. DML's default-on capture behavior is intentionally unchanged.
  if (config_->model.encoder.session_options.has_value()) {
    Config::SessionOptions encoder_session_config = config_->model.encoder.session_options.value();
    NormalizeSessionOptionsProviderNames(encoder_session_config);
    p_encoder_device_ = ResolveSessionDevice(encoder_session_config,
                                             /*is_primary_session_options=*/false);
    const DeviceType encoder_device_type = p_encoder_device_->GetType();
    const DeviceType decoder_device_type = p_device_->GetType();
    if (encoder_device_type != decoder_device_type &&
        !(encoder_device_type == DeviceType::WEBGPU && decoder_device_type == DeviceType::CPU)) {
      throw std::runtime_error(
          "Marian only supports mismatched encoder/decoder devices for WebGPU encoder with CPU decoder (got " +
          to_string(encoder_device_type) + " encoder and " + to_string(decoder_device_type) + " decoder)");
    }
    const bool disable_encoder_graph_capture =
        p_encoder_device_ && p_encoder_device_->DisablesEncoderGraphCapture();
    CreateSessionOptionsFromConfig(encoder_session_config, *encoder_session_options_,
                                   /*is_primary_session_options=*/false,
                                   /*disable_graph_capture=*/disable_encoder_graph_capture);
  } else {
    p_encoder_device_ = p_device_;
    const bool disable_encoder_graph_capture =
        p_encoder_device_ && p_encoder_device_->DisablesEncoderGraphCapture();
    // Preserve primary-provider filtering when inheriting decoder options so providers cleared via
    // ClearProviders() are not re-enabled from retained provider_options entries.
    CreateSessionOptionsFromConfig(config_->model.decoder.session_options, *encoder_session_options_,
                                   /*is_primary_session_options=*/true,
                                   /*disable_graph_capture=*/disable_encoder_graph_capture);
  }
  if (p_encoder_device_ && p_encoder_device_->GetType() != p_device_->GetType()) {
    EnsureDeviceOrtInit(*p_encoder_device_, *config_);
  }

  session_encoder_ = CreateSession(ort_env, config_->model.encoder.filename, encoder_session_options_.get());

  // Check for optional `vocab_shortlist.json` on CPU models. Any schema or bounds error in an existing
  // `vocab_shortlist.json` throws so malformed packaging is caught deterministically.
  OrtSession* prewarm_session = nullptr;
  if (p_device_ && p_device_->GetType() == DeviceType::CPU) {
    vocab_shortlist_ = TryLoadMarianVocabShortlist(*config_);
    if (vocab_shortlist_.has_value()) {
      std::vector<uint8_t> disk_decoder_bytes;
      std::span<const uint8_t> dec_bytes;
      if (auto it = config_->model_data_spans_.find(config_->model.decoder.filename);
          it != config_->model_data_spans_.end() && !it->second.empty()) {
        dec_bytes = std::span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(it->second.data()), it->second.size());
      } else if (!config_->memory_assets_only_) {
        const fs::path dec_path = config_->ResolvePath(config_->model.decoder.filename);
        std::ifstream dec_in = dec_path.open(std::ios::binary);
        if (dec_in) {
          disk_decoder_bytes.assign(std::istreambuf_iterator<char>(dec_in), std::istreambuf_iterator<char>());
          dec_bytes = disk_decoder_bytes;
        }
      }
      extracted_lm_head_ = TryExtractMarianShortlistLmHead(*config_, dec_bytes);
      if (extracted_lm_head_.has_value()) {
        if (const MarianShortlistEntry* prewarm_entry = ResolveMarianShortlistPrewarmEntry(
                *vocab_shortlist_, config_->model.decoder.session_options.config_entries)) {
          prewarm_session = &EnsureMarianShortlistEntrySession(
              *prewarm_entry, *extracted_lm_head_, *config_, ort_env_, *session_options_);
        }
      }
    }
  }

  // When a shortlist session is pre-warmed (and external data does not depend on non-owning memory spans),
  // defer creating the full-vocabulary decoder session until a fallback request actually needs it.
  const bool can_defer_full_decoder =
      prewarm_session != nullptr &&
      !(config_->memory_assets_only_ && !config_->external_data_spans_.empty());
  if (!can_defer_full_decoder) {
    session_decoder_ = CreateSession(ort_env, config_->model.decoder.filename, session_options_.get());
  }
  OrtSession& metadata_decoder_session = session_decoder_ ? *session_decoder_ : *prewarm_session;

  SessionInfo encoder_info, decoder_info;
  encoder_info.Add(*session_encoder_);
  decoder_info.Add(metadata_decoder_session);
  std::set<std::string> cache_names;
  for (const auto& name : session_encoder_->GetInputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      throw std::runtime_error("Marian cache '" + name + "' must not be an encoder input");
  }
  for (const auto& name : metadata_decoder_session.GetOutputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      throw std::runtime_error("Marian cache '" + name + "' must not be a decoder output");
  }
  for (const auto& name : session_encoder_->GetOutputNames()) {
    if (name.compare(0, kCachedSourceProjectionPrefix.size(), kCachedSourceProjectionPrefix) == 0)
      cache_names.insert(name);
  }
  for (const auto& name : metadata_decoder_session.GetInputNames()) {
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
  session_info_.Add(metadata_decoder_session);
  session_info_.Add(*session_encoder_);
}

OrtSession& MarianModel::GetFullDecoderSession() const {
  std::lock_guard<std::mutex> lock(full_decoder_mutex_);
  if (!session_decoder_) {
    session_decoder_ = CreateMarianFullDecoderSessionFromLmHead(
        *extracted_lm_head_, *config_, ort_env_, *session_options_);
  }
  return *session_decoder_;
}

bool MarianModel::ShouldUseShortlistInt8Activations() const {
  if (!extracted_lm_head_.has_value() || extracted_lm_head_->accuracy_level < 4) {
    return false;
  }
  std::call_once(shortlist_int8_probe_once_, [this]() {
    shortlist_use_int8_activations_ =
        DetectMarianMatMulNBitsInt8Support(ort_env_, *session_options_);
  });
  return shortlist_use_int8_activations_;
}

MarianLogits::MarianLogits(State& state)
    : state_{state},
      shape_{static_cast<int64_t>(state_.params_->BatchBeamSize()), model_.config_->model.vocab_size},
      type_{model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.logits)} {
  output_raw_ = std::make_unique<Tensor>(model_.p_device_inputs_, type_);
}

std::unique_ptr<State> MarianModel::CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const {
  if (!cached_source_projections_.empty() &&
      ((p_device_->GetType() != DeviceType::CPU && p_device_->GetType() != DeviceType::WEBGPU) ||
       params.search.num_beams != 1 || !params.IsGreedySampling())) {
    throw std::runtime_error("Marian cached projections support CPU or WebGPU greedy generation with one beam only");
  }
  return std::make_unique<MarianState>(*this, sequence_lengths, params);
}

MarianState::MarianState(const MarianModel& model, DeviceSpan<int32_t> sequence_lengths_unk, const GeneratorParams& params)
    : State{params, model},
      model_{model},
      encoder_attention_mask_{model, *this, sequence_lengths_unk, model_.config_->model.encoder.inputs.attention_mask},
      cached_source_projections_(model.cached_source_projections_.size()),
      attention_mask_{model, *this, sequence_lengths_unk, model_.config_->model.decoder.inputs.encoder_attention_mask} {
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
  (void)next_tokens;
  (void)new_kv_length;
  if (output_raw_->ort_tensor_) {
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

  value_->CreateTensor(shape_, state_.params_->use_graph_capture);
  state_.inputs_[input_index_] = value_->GetOrtTensor();

  // Update input_ids with next tokens
  auto data_span = value_->GetDeviceSpan<int32_t>();
  data_span.CopyFrom(new_tokens);

  if (type_ == Ort::TypeToTensorType<int64_t>) {
    if (!cast_value_->GetOrtTensor())
      cast_value_->CreateTensor(shape_, state_.params_->use_graph_capture);
    Cast(*value_->GetOrtTensor(), cast_value_->ort_tensor_, *model_.p_device_inputs_, type_);
    state_.inputs_[input_index_] = cast_value_->GetOrtTensor();
  }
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
    DeviceInterface* encoder_device = model_.p_encoder_device_ ? model_.p_encoder_device_ : model_.p_device_kvcache_;
    auto& enc_alloc = encoder_device->GetAllocator();
    encoder_outputs_ = OrtValue::CreateTensor(enc_alloc, encoder_outputs_shape, encoder_outputs_type);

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
      cached_source_projections_[i] = OrtValue::CreateTensor(enc_alloc, shape, projection.type);
      output_names_.push_back(projection.name.c_str());
      outputs_.push_back(cached_source_projections_[i].get());
    }

    if (model_.config_->model.encoder.run_options.has_value()) {
      State::SetRunOptions(model_.config_->model.encoder.run_options.value());
    }
    State::Run(*model_.session_encoder_);

    // When encoder and decoder run on different devices (e.g. WebGPU encoder + CPU decoder),
    // transfer encoder_outputs and cached_source_projections once per batch onto the decoder's device.
    if (encoder_device != model_.p_device_kvcache_) {
      auto& dec_alloc = model_.p_device_kvcache_->GetAllocator();
      auto dec_enc_out = OrtValue::CreateTensor(dec_alloc, encoder_outputs_shape, encoder_outputs_type);
      std::vector<const OrtValue*> srcs = {encoder_outputs_.get()};
      std::vector<OrtValue*> dsts = {dec_enc_out.get()};
      std::vector<std::unique_ptr<OrtValue>> dec_projs(cached_source_projections_.size());
      for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
        const auto& projection = model_.cached_source_projections_[i];
        const std::array<int64_t, 3> shape{encoder_outputs_shape[0], encoder_outputs_shape[1], projection.shape[2]};
        dec_projs[i] = OrtValue::CreateTensor(dec_alloc, shape, projection.type);
        srcs.push_back(cached_source_projections_[i].get());
        dsts.push_back(dec_projs[i].get());
      }
      GetOrtEnv().CopyTensors(srcs, dsts, nullptr);
      encoder_outputs_ = std::move(dec_enc_out);
      for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
        cached_source_projections_[i] = std::move(dec_projs[i]);
      }
    }

    // Clear inputs and outputs for the decoder
    ClearIO();
    for (size_t i = 0; i < cached_source_projections_.size(); ++i) {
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
    attention_mask_.Add();
    attention_mask_.Update(extended_tokens, current_length, static_cast<int>(new_length));

    input_names_.push_back(model_.config_->model.decoder.inputs.encoder_hidden_states.c_str());
    inputs_.push_back(encoder_outputs_.get());

    const auto rnn_states_prev_type = model_.session_info_.GetInputDataType(model_.config_->model.decoder.inputs.rnn_prev_states.c_str());
    const std::array<int64_t, 3> rnn_states_prev_shape{3, decoder_input_ids_.GetMarianInputsShape()[0], encoder_hidden_size};
    rnn_states_prev_ = std::make_unique<Tensor>(model_.p_device_kvcache_, rnn_states_prev_type);
    rnn_states_prev_->CreateTensor(rnn_states_prev_shape);

    rnn_states_prev_input_index_ = inputs_.size();
    input_names_.push_back(model_.config_->model.decoder.inputs.rnn_prev_states.c_str());

    auto device_span = rnn_states_prev_->GetByteSpan();
    device_span.Zero();
    inputs_.push_back(rnn_states_prev_->GetOrtTensor());

    const auto rnn_states_type = model_.session_info_.GetOutputDataType(model_.config_->model.decoder.outputs.rnn_states.c_str());
    const std::array<int64_t, 3> rnn_states_shape{3, decoder_input_ids_.GetMarianInputsShape()[0], encoder_hidden_size};
    rnn_states_ = std::make_unique<Tensor>(model_.p_device_kvcache_, rnn_states_type);
    rnn_states_->CreateTensor(rnn_states_shape);

    rnn_states_output_index_ = outputs_.size();
    output_names_.push_back(model_.config_->model.decoder.outputs.rnn_states.c_str());
    outputs_.push_back(rnn_states_->GetOrtTensor());
    *past_key_values_length_->GetTensorMutableData<int64_t>() += 1;

    // Resolve optional per-request vocabulary shortlist when running CPU greedy generation with one beam.
    if (model_.vocab_shortlist_.has_value() &&
        model_.extracted_lm_head_.has_value() &&
        model_.p_device_->GetType() == DeviceType::CPU &&
        params_->search.num_beams == 1 && params_->IsGreedySampling()) {
      const auto& sl = *model_.vocab_shortlist_;
      const MarianShortlistEntry* resolved = nullptr;
      bool uniform_prefix = true;
      for (size_t b = 0; b < batch_size; ++b) {
        const auto row_src = extended_cpu_span.subspan(b * dst_width, dst_width);
        const MarianShortlistEntry* row_entry = nullptr;
        if (!row_src.empty()) {
          auto it = sl.by_prefix_token.find(row_src[0]);
          if (it != sl.by_prefix_token.end()) {
            row_entry = &it->second;
          }
        }
        if (!row_entry && sl.default_entry.has_value()) {
          row_entry = &*sl.default_entry;
        }
        if (!row_entry) {
          uniform_prefix = false;
          break;
        }
        if (b == 0) {
          resolved = row_entry;
        } else if (row_entry != resolved) {
          uniform_prefix = false;
          break;
        }
      }

      if (uniform_prefix && resolved != nullptr) {
        active_shortlist_ = resolved;
        extra_source_token_ids_.clear();
        extra_source_row_offsets_.clear();

        if (sl.include_source_input_ids) {
          extra_source_row_offsets_.reserve(batch_size + 1);
          extra_source_row_offsets_.push_back(0);
          for (size_t b = 0; b < batch_size; ++b) {
            const size_t row_start = extra_source_token_ids_.size();
            const auto row_src = extended_cpu_span.subspan(b * dst_width, dst_width);
            for (int32_t tok : row_src) {
              if (tok < 0 || tok == pad_token_id || static_cast<int64_t>(tok) >= sl.vocab_size) continue;
              const size_t byte_i = static_cast<size_t>(tok) >> 3u;
              const uint8_t bit_m = static_cast<uint8_t>(1u << (static_cast<uint32_t>(tok) & 7u));
              if ((active_shortlist_->bitset[byte_i] & bit_m) == 0) {
                extra_source_token_ids_.push_back(tok);
              }
            }
            auto begin_it = extra_source_token_ids_.begin() + static_cast<std::ptrdiff_t>(row_start);
            std::sort(begin_it, extra_source_token_ids_.end());
            extra_source_token_ids_.erase(
                std::unique(begin_it, extra_source_token_ids_.end()),
                extra_source_token_ids_.end());
            extra_source_row_offsets_.push_back(extra_source_token_ids_.size());
          }
        }

        const bool need_hidden_out = !extra_source_token_ids_.empty();
        active_shortlist_session_ = &EnsureMarianShortlistEntrySession(
            *active_shortlist_, *model_.extracted_lm_head_, *model_.config_,
            model_.ort_env_, *model_.session_options_);

        const int64_t bsz_i64 = decoder_input_ids_.GetMarianInputsShape()[0];
        shortlist_logits_raw_ = std::make_unique<Tensor>(model_.p_device_inputs_, Ort::TypeToTensorType<float>);
        shortlist_logits_raw_->CreateTensor(
            std::array<int64_t, 2>{bsz_i64, static_cast<int64_t>(active_shortlist_->sorted_token_ids.size())});

        output_names_.push_back(model_.config_->model.decoder.outputs.logits.c_str());
        outputs_.push_back(shortlist_logits_raw_->GetOrtTensor());

        if (need_hidden_out) {
          decoder_hidden_out_ = std::make_unique<Tensor>(model_.p_device_inputs_, Ort::TypeToTensorType<float>);
          decoder_hidden_out_->CreateTensor(std::array<int64_t, 2>{bsz_i64, encoder_hidden_size});
          output_names_.push_back(model_.extracted_lm_head_->hidden_state_name.c_str());
          outputs_.push_back(decoder_hidden_out_->GetOrtTensor());
        }

        full_logits_buffer_ = std::make_unique<Tensor>(model_.p_device_inputs_, Ort::TypeToTensorType<float>);
        full_logits_buffer_->CreateTensor(std::array<int64_t, 2>{bsz_i64, model_.config_->model.vocab_size});
        full_logits_span_ = full_logits_buffer_->GetDeviceSpan<float>();

        if (model_.config_->model.decoder.run_options.has_value()) {
          State::SetRunOptions(model_.config_->model.decoder.run_options.value());
        }
        // Reset first_run_ after encoder ClearIO() so ExtraOutputs::Add() re-anchors
        // extra_outputs_start_ after the shortlisted decoder's bound outputs.
        first_run_ = true;
        State::Run(*active_shortlist_session_);
        return ComputeShortlistedLogits();
      }
    }

    logits_.Add();

    logits_.Update(next_tokens.subspan(next_tokens.size() - 1, 1), 1);

    if (model_.config_->model.decoder.run_options.has_value()) {
      State::SetRunOptions(model_.config_->model.decoder.run_options.value());
    }
    State::Run(model_.GetFullDecoderSession());
    first_run_ = false;
    return logits_.Get();
  }

  // Update the decoder inputs with the next tokens
  decoder_input_ids_.Update(next_tokens);
  UpdateRnnStates(next_indices);

  auto data = past_key_values_length_->GetTensorMutableData<int64_t>();
  *data += 1;

  if (active_shortlist_ != nullptr) {
    if (model_.config_->model.decoder.run_options.has_value()) {
      State::SetRunOptions(model_.config_->model.decoder.run_options.value());
    }
    State::Run(*active_shortlist_session_);
    return ComputeShortlistedLogits();
  }

  logits_.Update(next_tokens, 1);

  // Run the decoder
  if (model_.config_->model.decoder.run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.run_options.value());
  }
  State::Run(model_.GetFullDecoderSession());
  return logits_.Get();
}

OrtValue* MarianState::GetOutput(const char* name) {
  if (active_shortlist_ != nullptr && full_logits_buffer_ != nullptr && name != nullptr &&
      model_.config_->model.decoder.outputs.logits == name) {
    ThrowErrorIfSessionTerminated(session_terminated_);
    return full_logits_buffer_->GetOrtTensor();
  }
  return State::GetOutput(name);
}

DeviceSpan<float> MarianState::ComputeShortlistedLogits() {
  const size_t batch_size = static_cast<size_t>(decoder_input_ids_.GetMarianInputsShape()[0]);
  const size_t vocab = static_cast<size_t>(model_.config_->model.vocab_size);
  const size_t active_n = active_shortlist_->sorted_token_ids.size();
  const int32_t* ids = active_shortlist_->sorted_token_ids.data();
  const float* src_logits = shortlist_logits_raw_->GetData<float>();
  float* dst_logits = full_logits_buffer_->GetMutableData<float>();

  // Reset the full buffer each step so caller-injected scores (e.g. via SetLogits) on excluded tokens
  // cannot leak across steps, then scatter real model scores for all shortlisted and source-copy tokens.
  std::fill_n(dst_logits, batch_size * vocab, -FLT_MAX);

  for (size_t b = 0; b < batch_size; ++b) {
    const float* srow = src_logits + b * active_n;
    float* drow = dst_logits + b * vocab;
    for (size_t j = 0; j < active_n; ++j) {
      drow[ids[j]] = srow[j];
    }
  }

  if (!extra_source_token_ids_.empty() && decoder_hidden_out_ != nullptr) {
    EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
        decoder_hidden_out_->GetData<float>(),
        batch_size,
        *model_.extracted_lm_head_,
        extra_source_token_ids_,
        extra_source_row_offsets_,
        dst_logits,
        shortlist_eval_scratch_,
        model_.ShouldUseShortlistInt8Activations());
  }

  return full_logits_span_;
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
