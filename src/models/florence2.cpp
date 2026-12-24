// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/florence2.h"
#include "models/io/cross_kv_cache.h"
#include "models/io/input_ids.h"
#include "models/io/kv_cache.h"
#include "models/io/logits.h"

#include <atomic>
#include <limits>

namespace Generators {
namespace {

std::unique_ptr<Config> ValidateFlorence2Config(std::unique_ptr<Config> config) {
  if (IsGraphCaptureEnabled(config->model.decoder.session_options))
    throw std::runtime_error("Florence-2 does not support graph capture");
  return config;
}

const Tensor& RequireInput(const std::vector<ExtraInput>& inputs, std::string_view name) {
  const auto it = std::find_if(inputs.begin(), inputs.end(),
                               [name](const ExtraInput& input) { return input.name == name; });
  if (it == inputs.end())
    throw std::runtime_error("Florence-2 requires " + std::string{name});
  return *it->tensor;
}

struct Florence2EncoderState : State {
  Florence2EncoderState(const Florence2Model& model, const GeneratorParams& params)
      : State{params, model}, model_{model} {
    if (const auto& options = model_.config_->model.encoder.run_options)
      SetRunOptions(*options);
  }

  DeviceSpan<float> Run(int, DeviceSpan<int32_t>&, DeviceSpan<int32_t>) override {
    State::Run(*model_.encoder_);
    return {};
  }

  const Florence2Model& model_;
};

struct Florence2State : State {
  Florence2State(const Florence2Model& model, const GeneratorParams& params)
      : State{params, model},
        model_{model},
        encoder_{model, params},
        input_ids_{*this},
        self_cache_{CreateStandardKeyValueCache(*this)},
        logits_{*this} {
    if (const auto& options = model_.config_->model.decoder.run_options) {
      for (const auto& [key, value] : *options)
        State::SetRunOption(key.c_str(), value.c_str());
    }
    if (!self_cache_)
      throw std::runtime_error("Florence-2 decoder requires a self-attention cache");
    input_ids_.Add();
    self_cache_->Add();
    logits_.Add();
  }

  bool BindNamedInputs(const Tensor* seed, const std::vector<ExtraInput>& extras) override {
    ThrowErrorIfSessionTerminated(session_terminated_);
    ThrowErrorIfSessionTerminated(encoder_.session_terminated_);
    if (cross_cache_)
      throw std::runtime_error("Florence-2 generator already received inputs; create a new generator for each task");
    const auto& config = model_.config_->model;
    const auto shape = seed ? seed->GetShape() : std::vector<int64_t>{};
    const std::array<int32_t, 2> seed_ids{config.decoder_start_token_id, config.bos_token_id};
    if (shape.size() != 2 || shape[0] != 1 || shape[1] != 2 ||
        !std::equal(seed_ids.begin(), seed_ids.end(), seed->ort_tensor_->GetTensorData<int32_t>()))
      throw std::runtime_error("Florence-2 requires the two-token input_ids seed from its multimodal processor");

    const auto& pixel_name = config.vision.inputs.pixel_values;
    const auto& source = RequireInput(extras, Florence2Model::SourceIds);
    const auto& source_mask = RequireInput(extras, Florence2Model::SourceMask);
    const auto& pixels = RequireInput(extras, pixel_name);
    const auto source_shape = source.GetShape();
    if (source.GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
        source_shape.size() != 2 || source_shape[0] != 1 || source_shape[1] < 1 ||
        source_shape[1] > config.context_length - config.vision.num_visual_tokens)
      throw std::runtime_error("Florence-2 source token shape exceeds the encoder input limit");
    if (source_mask.GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 || source_mask.GetShape() != source_shape)
      throw std::runtime_error("Florence-2 source mask must match encoder_input_ids");
    const auto pixel_shape = pixels.GetShape();
    const auto expected_pixel_shape = model_.session_info_.GetInputShape(pixel_name);
    if (pixels.GetType() != model_.session_info_.GetInputDataType(pixel_name) ||
        !std::equal(pixel_shape.begin(), pixel_shape.end(), expected_pixel_shape.begin(), expected_pixel_shape.end()))
      throw std::runtime_error("Florence-2 pixel_values must match the encoder input shape and type");

    const int source_length = static_cast<int>(source_shape[1]) + config.vision.num_visual_tokens;
    const std::array<int64_t, 2> cross_mask_shape{1, source_length};
    auto cache = std::make_unique<CrossCache>(*this, source_length);
    auto mask = OrtValue::CreateTensor<int32_t>(model_.p_device_kvcache_->GetAllocator(), cross_mask_shape);
    std::vector<const char*> names{Florence2Model::SourceIds, Florence2Model::SourceMask, pixel_name.c_str()};
    std::vector<OrtValue*> values{source.ort_tensor_.get(), source_mask.ort_tensor_.get(), pixels.ort_tensor_.get()};

    // Reserve all bindings before publishing any pointers so a failed allocation leaves inputs retryable.
    const auto binding_count = cache->GetValues().size() + 1;
    encoder_.output_names_.reserve(binding_count);
    encoder_.outputs_.reserve(binding_count);
    input_names_.reserve(input_names_.size() + binding_count);
    inputs_.reserve(inputs_.size() + binding_count);
    encoder_.input_names_ = std::move(names);
    encoder_.inputs_ = std::move(values);
    cross_cache_ = std::move(cache);
    cross_mask_ = std::move(mask);
    cross_cache_->AddOutputs(encoder_);
    cross_cache_->AddInputs(*this);
    encoder_.output_names_.push_back(Florence2Model::CrossMask);
    encoder_.outputs_.push_back(cross_mask_.get());
    input_names_.push_back(Florence2Model::CrossMask);
    inputs_.push_back(cross_mask_.get());
    return true;
  }

  void StartTurn() override {
    if (encoder_ran_)
      throw std::runtime_error("Florence-2 needs a new generator for each image and task");
  }

  bool SupportsRewind() const override { return false; }

  OrtValue* GetInput(const char* name) override {
    auto* value = State::GetInput(name);
    return value ? value : encoder_.GetInput(name);
  }

  OrtValue* GetOutput(const char* name) override {
    auto* value = State::GetOutput(name);
    return value ? value : encoder_.GetOutput(name);
  }

  void SetRunOption(const char* key, const char* value) override {
    ThrowIfFailed();
    State::SetRunOption(key, value);
    encoder_.SetRunOption(key, value);
  }

  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices) override {
    ThrowIfFailed();
    if (!cross_cache_)
      throw std::runtime_error("Florence-2 requires inputs from its multimodal processor");
    try {
      if (!encoder_ran_) {
        encoder_.Run(total_length, next_tokens, next_indices);
        encoder_ran_ = true;
      } else if (next_tokens.size() != 1) {
        throw std::runtime_error("Florence-2 decoding requires one token per step");
      }

      input_ids_.Update(next_tokens);
      self_cache_->Update(next_indices, total_length);
      logits_.Update(next_tokens, next_tokens.size());
      State::Run(*model_.decoder_);
      auto logits = logits_.Get(/*all_tokens_valid=*/true);
      // Hugging Face forces EOS in the last slot of the decoder's length budget.
      if (total_length == params_->search.max_length - 1) {
        auto cpu = logits.CpuSpan();
        std::fill(cpu.begin(), cpu.end(), std::numeric_limits<float>::lowest());
        cpu[model_.config_->model.eos_token_id.front()] = 0.0f;
        logits.CopyCpuToDevice();
      }
      return logits;
    } catch (...) {
      failed_ = true;
      session_terminated_ = true;
      throw;
    }
  }

 private:
  void ThrowIfFailed() const {
    if (failed_)
      throw std::runtime_error("Florence-2 inference failed; create a new generator");
  }

  const Florence2Model& model_;
  Florence2EncoderState encoder_;
  DefaultInputIDs input_ids_;
  std::unique_ptr<KeyValueCache> self_cache_;
  Logits logits_;
  std::unique_ptr<CrossCache> cross_cache_;
  std::unique_ptr<OrtValue> cross_mask_;
  bool encoder_ran_{};
  std::atomic<bool> failed_{false};
};

}  // namespace

Florence2Model::Florence2Model(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{ValidateFlorence2Config(std::move(config))} {
  const auto& m = config_->model;
  if (p_device_->GetType() != DeviceType::CPU && p_device_->GetType() != DeviceType::CUDA &&
      p_device_->GetType() != DeviceType::WEBGPU)
    throw std::runtime_error("Florence-2 requires the CPU, CUDA, or WebGPU execution provider");
  if (config_->engine.dynamic_batching || m.encoder.session_options || config_->model.draft ||
      !m.decoder.pipeline.empty() || m.decoder.num_hidden_layers <= 0 ||
      m.vision.num_visual_tokens <= 0 || m.vision.num_visual_tokens >= m.context_length ||
      m.eos_token_id.size() != 1 || m.eos_token_id.front() < 0 || m.eos_token_id.front() >= m.vocab_size)
    throw std::runtime_error("Invalid Florence-2 encoder-decoder configuration");
  encoder_ = CreateSession(ort_env, m.encoder.filename, session_options_.get());
  decoder_ = CreateSession(ort_env, m.decoder.filename, session_options_.get());
  session_info_.Add(*encoder_);
  session_info_.Add(*decoder_);
}

std::unique_ptr<State> Florence2Model::CreateState(DeviceSpan<int32_t>, const GeneratorParams& params) const {
  const auto& search = params.search;
  if (search.batch_size != 1 || search.num_beams != 1 || search.do_sample ||
      search.no_repeat_ngram_size != 0 || params.use_graph_capture || search.past_present_share_buffer)
    throw std::runtime_error("Florence-2 supports single-image greedy decoding without graph capture");
  if (!params.guidance_type.empty() || params.guidance_ff_tokens_enabled)
    throw std::runtime_error("Florence-2 does not support guidance");
  if (search.max_length <= 2 || search.min_length >= search.max_length)
    throw std::runtime_error("Florence-2 decoder length must leave room for output after its two-token seed");
  return std::make_unique<Florence2State>(*this, params);
}

}  // namespace Generators
