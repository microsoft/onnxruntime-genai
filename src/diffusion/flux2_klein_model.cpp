// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "diffusion_model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <mutex>
#include <random>

#include "models/preprocessing/genai_tokenizer.h"
#include "models/utils.h"

namespace Generators::Diffusion {
namespace {

constexpr auto kBf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
constexpr auto kInt64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
constexpr auto kFloat32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
constexpr int kSteps = 4;
constexpr int64_t kStride = 16;
constexpr int64_t kChannels = 128;
constexpr int64_t kContext = 512;
constexpr std::array<int64_t, 1> kScalarShape{1};
constexpr std::array<int64_t, 2> kTextShape{1, kContext};

struct Grid {
  int64_t height;
  int64_t width;
  int64_t Tokens() const { return height * width; }
};

Ort::BFloat16_t RoundBf16(float value) {
  return {Float32ToBFloat16RoundNearestEven(value)};
}

std::vector<Ort::BFloat16_t> EulerParameters(int64_t tokens, int steps) {
  const double mu_at_10 = 8.73809524e-05 * tokens + 1.89833333;
  const double mu_at_200 = 0.00016927 * tokens + 0.45666666;
  const double mu = mu_at_10 + (mu_at_200 - mu_at_10) * (steps - 10) / 190.0;
  const auto shift = static_cast<float>(std::exp(mu));
  std::vector<float> sigmas(steps + 1);
  for (int i = 0; i < steps; ++i) {
    const auto sigma = static_cast<float>(1.0 - static_cast<double>(i) / steps);
    sigmas[i] = shift / (shift + (1.0f / sigma - 1.0f));
  }
  std::vector<Ort::BFloat16_t> parameters(2 * steps);
  for (int i = 0; i < steps; ++i) {
    // The reference casts the training timestep to BF16 before dividing by 1000.
    parameters[2 * i] = RoundBf16(ToFloat32(RoundBf16(sigmas[i] * 1000.0f)) / 1000.0f);
    parameters[2 * i + 1] = RoundBf16(sigmas[i + 1] - sigmas[i]);
  }
  return parameters;
}

void RequireTensor(const OrtSession& session, const char* component, const char* port, bool input,
                   ONNXTensorElementDataType type, std::initializer_list<int64_t> shape) {
  const auto names = input ? session.GetInputNames() : session.GetOutputNames();
  const auto pos = std::find(names.begin(), names.end(), port);
  if (pos == names.end())
    throw std::invalid_argument(std::string(component) + " is missing tensor " + port);
  const auto index = static_cast<size_t>(pos - names.begin());
  const auto info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
  const auto fail = [&] {
    throw std::invalid_argument(std::string(component) + " has an incompatible tensor " + port);
  };
  if (info->GetONNXType() != ONNX_TYPE_TENSOR)
    fail();
  const auto& tensor = info->GetTensorTypeAndShapeInfo();
  const auto dims = tensor.GetShape();
  if (tensor.GetElementType() != type || !std::equal(dims.begin(), dims.end(), shape.begin(), shape.end()))
    fail();
}

void ValidateComponents(const OrtSession& text, const OrtSession& denoiser, const OrtSession& vae,
                        const OrtSession& euler, int64_t conditioning_width, bool dev) {
  for (const char* port : {"input_ids", "attention_mask"})
    RequireTensor(text, "FLUX.2 text encoder", port, true, kInt64, {1, kContext});
  RequireTensor(text, "FLUX.2 text encoder", "encoder_hidden_states", false, kBf16, {1, kContext, conditioning_width});
  RequireTensor(denoiser, "FLUX.2 denoiser", "hidden_states", true, kBf16, {1, -1, kChannels});
  RequireTensor(denoiser, "FLUX.2 denoiser", "timestep", true, kBf16, {1});
  if (dev)
    RequireTensor(denoiser, "FLUX.2 denoiser", "guidance", true, kFloat32, {1});
  RequireTensor(denoiser, "FLUX.2 denoiser", "encoder_hidden_states", true, kBf16, {1, kContext, conditioning_width});
  RequireTensor(denoiser, "FLUX.2 denoiser", "txt_ids", true, kInt64, {1, kContext, 4});
  RequireTensor(denoiser, "FLUX.2 denoiser", "img_ids", true, kInt64, {1, -1, 4});
  RequireTensor(denoiser, "FLUX.2 denoiser", "noise_prediction", false, kBf16, {1, -1, kChannels});
  RequireTensor(vae, "FLUX.2 VAE", "latent_sample", true, kBf16, {1, -1, -1, kChannels});
  RequireTensor(vae, "FLUX.2 VAE", "decoded", false, kFloat32, {1, 3, -1, -1});
  for (const char* port : {"sample", "prediction"})
    RequireTensor(euler, "FLUX.2 Euler update", port, true, kBf16, {1, -1, kChannels});
  RequireTensor(euler, "FLUX.2 Euler update", "sigma_delta", true, kBf16, {1});
  RequireTensor(euler, "FLUX.2 Euler update", "next_sample", false, kBf16, {1, -1, kChannels});
}

ImageRequest ResolveRequest(ImageRequest request, bool dev) {
  if (!request.width) request.width = 512;
  if (!request.height) request.height = 512;
  const auto valid_size = [](int side) { return side >= 256 && side <= 1024 && side % kStride == 0; };
  if (!valid_size(request.width) || !valid_size(request.height))
    throw std::invalid_argument("FLUX.2 dimensions must be between 256 and 1024 and divisible by 16.");
  if (dev) {
    if (!request.steps) request.steps = 50;
    request.guidance = request.guidance.value_or(4.0f);
    if (request.steps < 1 || request.steps > 1000 || !std::isfinite(*request.guidance) ||
        *request.guidance < 0.0f || !request.negative_prompt.empty())
      throw std::invalid_argument(
          "FLUX.2 dev requires 1 to 1000 steps, finite nonnegative guidance, and no negative prompt.");
    // The exported denoiser casts guidance to BF16 and scales it by 1000 before the embedding.
    const auto scaled_guidance = RoundBf16(ToFloat32(RoundBf16(*request.guidance)) * 1000.0f);
    if (!std::isfinite(ToFloat32(scaled_guidance)))
      throw std::invalid_argument("FLUX.2 dev guidance is too large for the BF16 guidance embedding.");
  } else if ((request.steps != 0 && request.steps != kSteps) ||
             request.guidance.value_or(1.0f) != 1.0f || !request.negative_prompt.empty()) {
    throw std::invalid_argument("Distilled FLUX.2 Klein requires four steps, guidance 1.0, and no negative prompt.");
  } else {
    request.steps = kSteps;
  }
  if (request.prompt.find('\0') != std::string::npos)
    throw std::invalid_argument("Image prompts must not contain embedded nulls.");
  return request;
}

class Flux2State;

class Flux2Model final : public DiffusionModel {
 public:
  Flux2Model(std::unique_ptr<Config> config, OrtEnv& env)
      : DiffusionModel{std::move(config)},
        env_{env},
        dev_{config_->diffusion->architecture == "flux2-dev"},
        tokenizer_{config_->ResolvePath("tokenizer"), false} {
    if (dev_) {
      auto file = config_->ResolvePath("prompt_template.txt").open(std::ios::binary);
      prompt_template_.assign(std::istreambuf_iterator<char>{file}, {});
      prompt_offset_ = prompt_template_.find(kPromptPlaceholder);
      if (prompt_offset_ == std::string::npos ||
          prompt_template_.find(kPromptPlaceholder, prompt_offset_ + kPromptPlaceholder.size()) != std::string::npos ||
          prompt_template_.find('\0') != std::string::npos)
        throw std::invalid_argument("Invalid FLUX.2 dev prompt template.");
    }
    ConfigureCudaSessions(config_->diffusion->session_options);
    text_ = LoadComponent(env_, "text_encoder.onnx");
    denoiser_ = LoadComponent(env_, "denoiser.onnx");
    vae_ = LoadComponent(env_, "vae_decoder.onnx");
    // Keep the checkpoint's BF16 rounding boundary between the multiply and add.
    euler_ = LoadComponent(env_, "scheduler_step.onnx", true);
    const int64_t width = dev_ ? 15360 : config_->diffusion->architecture == "flux2-klein-9b" ? 12288
                                                                                              : 7680;
    ValidateComponents(*text_, *denoiser_, *vae_, *euler_, width, dev_);
    allocator_ = Ort::Allocator::Create(*denoiser_, *p_device_->GetMemoryInfo());

    constexpr std::array<int64_t, 3> shape{1, kContext, 4};
    auto ids = OrtValue::CreateTensor<int64_t>(Ort::Allocator::GetWithDefaultOptions(), shape);
    auto* positions = ids->GetTensorMutableData<int64_t>();
    std::fill_n(positions, kContext * 4, 0);
    for (int64_t i = 0; i < kContext; ++i)
      positions[4 * i + 3] = i;
    text_positions_ = Upload(*ids);
  }

  std::unique_ptr<DiffusionState> CreateDiffusionState(const ImageRequest&, const ImageCallbacks&,
                                                       std::span<const float>) const override;
  std::optional<bool> Check(const ImageResult&) const override { return std::nullopt; }

 private:
  friend class Flux2State;
  static constexpr std::string_view kPromptPlaceholder{"{prompt}"};

  std::unique_ptr<OrtValue> Upload(const OrtValue& host) const {
    const auto info = host.GetTensorTypeAndShapeInfo();
    auto tensor = OrtValue::CreateTensor(*allocator_, info->GetShape(), info->GetElementType());
    env_.CopyTensors({&host}, {tensor.get()});
    return tensor;
  }

  std::unique_ptr<OrtValue> Encode(std::string_view prompt, Ort::Allocator& cpu) const {
    std::string text;
    if (dev_) {
      std::string sanitized;
      auto pos = prompt.find("[IMG]");
      while (pos != std::string_view::npos) {
        sanitized.append(prompt.substr(0, pos));
        prompt.remove_prefix(pos + 5);
        pos = prompt.find("[IMG]");
      }
      sanitized.append(prompt);
      text = prompt_template_;
      text.replace(prompt_offset_, kPromptPlaceholder.size(), sanitized);
    } else {
      text = "<|im_start|>user\n";
      text.append(prompt);
      text += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    const auto tokens = [&] {
      std::scoped_lock lock{tokenizer_mutex_};
      return tokenizer_.Encode(text.c_str());
    }();
    if (dev_ && (tokens.size() < 2 || tokens[0] != 1 || tokens[1] != 17))
      throw std::invalid_argument("FLUX.2 dev requires its Pixtral tokenizer.");
    if (!dev_ && (tokens.size() < 3 || tokens[0] != 151644 || tokens[1] != 872 || tokens[2] != 198))
      throw std::invalid_argument("FLUX.2 Klein requires its Qwen tokenizer.");
    auto ids = OrtValue::CreateTensor<int64_t>(cpu, kTextShape);
    auto mask = OrtValue::CreateTensor<int64_t>(cpu, kTextShape);
    const auto count = std::min(tokens.size(), static_cast<size_t>(kContext));
    auto* ids_data = ids->GetTensorMutableData<int64_t>();
    auto* mask_data = mask->GetTensorMutableData<int64_t>();
    const auto offset = dev_ ? kContext - count : 0;
    std::fill_n(ids_data, kContext, dev_ ? 11 : 151643);
    std::fill_n(mask_data, kContext, 0);
    std::copy_n(tokens.begin(), count, ids_data + offset);
    std::fill_n(mask_data + offset, count, 1);
    auto binding = OrtIoBinding::Create(*text_);
    binding->BindInput("input_ids", *ids);
    binding->BindInput("attention_mask", *mask);
    binding->BindOutput("encoder_hidden_states", allocator_->GetInfo());
    text_->Run(nullptr, *binding);
    return std::move(binding->GetOutputValues().front());
  }

  OrtEnv& env_;
  const bool dev_;
  Tokenizer tokenizer_;
  std::string prompt_template_;
  size_t prompt_offset_{};
  mutable std::mutex tokenizer_mutex_;
  std::unique_ptr<OrtSession> text_, denoiser_, vae_, euler_;
  std::unique_ptr<Ort::Allocator> allocator_;
  std::unique_ptr<OrtValue> text_positions_;
};

class Flux2State final : public DiffusionState {
 public:
  Flux2State(const Flux2Model& model, ImageRequest request, ImageCallbacks callbacks,
             std::span<const float> initial_latents)
      : model_{model},
        request_{std::move(request)},
        callbacks_{std::move(callbacks)},
        initial_latents_{initial_latents} {}

  ImageResult Run() override;

 private:
  std::unique_ptr<OrtValue> InitialLatents(Ort::Allocator& cpu, Grid grid) const;
  std::unique_ptr<OrtValue> ImagePositions(Ort::Allocator& cpu, Grid grid) const;
  ImageResult Decode(Ort::Allocator& cpu, OrtValue& sample, Grid grid) const;

  const Flux2Model& model_;
  const ImageRequest request_;
  const ImageCallbacks callbacks_;
  const std::span<const float> initial_latents_;
};

std::unique_ptr<DiffusionState> Flux2Model::CreateDiffusionState(
    const ImageRequest& request, const ImageCallbacks& callbacks, std::span<const float> initial_latents) const {
  return std::make_unique<Flux2State>(*this, ResolveRequest(request, dev_), callbacks, initial_latents);
}

std::unique_ptr<OrtValue> Flux2State::InitialLatents(Ort::Allocator& cpu, Grid grid) const {
  const auto tokens = grid.Tokens();
  const auto elements = static_cast<size_t>(tokens * kChannels);
  if (!initial_latents_.empty() && initial_latents_.size() != elements)
    throw std::invalid_argument("Initial latent shape does not match the requested image dimensions.");
  const std::array<int64_t, 3> shape{1, tokens, kChannels};
  auto latents = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, shape);
  auto* dst = latents->GetTensorMutableData<Ort::BFloat16_t>();
  std::mt19937_64 rng(request_.seed);
  std::normal_distribution<float> normal;
  for (int64_t channel = 0; channel < kChannels; ++channel) {
    for (int64_t token = 0; token < tokens; ++token) {
      const auto value = initial_latents_.empty() ? normal(rng) : initial_latents_[channel * tokens + token];
      dst[token * kChannels + channel] = RoundBf16(value);
    }
  }
  return model_.Upload(*latents);
}

std::unique_ptr<OrtValue> Flux2State::ImagePositions(Ort::Allocator& cpu, Grid grid) const {
  const std::array<int64_t, 3> shape{1, grid.Tokens(), 4};
  auto positions = OrtValue::CreateTensor<int64_t>(cpu, shape);
  auto* id = positions->GetTensorMutableData<int64_t>();
  for (int64_t row = 0; row < grid.height; ++row) {
    for (int64_t col = 0; col < grid.width; ++col) {
      *id++ = 0;
      *id++ = row;
      *id++ = col;
      *id++ = 0;
    }
  }
  return model_.Upload(*positions);
}

ImageResult Flux2State::Decode(Ort::Allocator& cpu, OrtValue& sample, Grid grid) const {
  const std::array<int64_t, 4> shape{1, grid.height, grid.width, kChannels};
  const auto bytes = static_cast<size_t>(grid.Tokens() * kChannels) * sizeof(Ort::BFloat16_t);
  auto input = sample.CreateTensorView(0, bytes, shape, kBf16);
  auto binding = OrtIoBinding::Create(*model_.vae_);
  binding->BindInput("latent_sample", *input);
  binding->BindOutput("decoded", cpu.GetInfo());
  model_.vae_->Run(nullptr, *binding);
  const auto pixels = binding->GetOutputValues();
  return {request_.width, request_.height, request_.seed, PackRgb(*pixels.front(), request_.width, request_.height)};
}

ImageResult Flux2State::Run() {
  CheckCancellation(callbacks_.is_cancelled);
  auto& cpu = Ort::Allocator::GetWithDefaultOptions();
  auto& device = *model_.allocator_;
  const Grid grid{request_.height / kStride, request_.width / kStride};
  const std::array<int64_t, 3> shape{1, grid.Tokens(), kChannels};
  auto current = InitialLatents(cpu, grid);
  auto next = OrtValue::CreateTensor<Ort::BFloat16_t>(device, shape);
  auto prediction = OrtValue::CreateTensor<Ort::BFloat16_t>(device, shape);
  auto image_positions = ImagePositions(cpu, grid);
  const std::array<int64_t, 1> parameter_shape{2 * request_.steps};
  auto host_parameters = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, parameter_shape);
  const auto values = EulerParameters(grid.Tokens(), request_.steps);
  std::copy(values.begin(), values.end(), host_parameters->GetTensorMutableData<Ort::BFloat16_t>());
  auto parameters = model_.Upload(*host_parameters);
  auto conditioning = model_.Encode(request_.prompt, cpu);
  auto denoise = OrtIoBinding::Create(*model_.denoiser_);
  auto update = OrtIoBinding::Create(*model_.euler_);
  std::unique_ptr<OrtValue> guidance;
  if (model_.dev_) {
    auto host = OrtValue::CreateTensor<float>(cpu, kScalarShape);
    *host->GetTensorMutableData<float>() = *request_.guidance;
    guidance = model_.Upload(*host);
    denoise->BindInput("guidance", *guidance);
  }
  denoise->BindInput("encoder_hidden_states", *conditioning);
  denoise->BindInput("txt_ids", *model_.text_positions_);
  denoise->BindInput("img_ids", *image_positions);
  denoise->BindOutput("noise_prediction", *prediction);
  constexpr size_t parameter_bytes = sizeof(Ort::BFloat16_t);
  for (int i = 0; i < request_.steps; ++i) {
    CheckCancellation(callbacks_.is_cancelled);
    auto timestep = parameters->CreateTensorView(2 * i * parameter_bytes, parameter_bytes, kScalarShape, kBf16);
    auto delta = parameters->CreateTensorView((2 * i + 1) * parameter_bytes, parameter_bytes, kScalarShape, kBf16);
    denoise->BindInput("hidden_states", *current);
    denoise->BindInput("timestep", *timestep);
    model_.denoiser_->Run(nullptr, *denoise);
    RunBound(*model_.euler_, *update,
             {{"sample", current.get()}, {"prediction", prediction.get()}, {"sigma_delta", delta.get()}},
             {{"next_sample", next.get()}});
    std::swap(current, next);
    if (callbacks_.progress) {
      const int completed = i + 1;
      std::optional<ImageResult> preview;
      if (completed < request_.steps && callbacks_.preview_interval > 0 &&
          completed % callbacks_.preview_interval == 0) {
        CheckCancellation(callbacks_.is_cancelled);
        preview = Decode(cpu, *current, grid);
      }
      if (!callbacks_.progress(completed, request_.steps, preview ? &*preview : nullptr))
        throw Cancelled{};
    }
  }
  CheckCancellation(callbacks_.is_cancelled);
  auto result = Decode(cpu, *current, grid);
  CheckCancellation(callbacks_.is_cancelled);
  return result;
}

}  // namespace

std::shared_ptr<DiffusionModel> CreateFlux2Model(std::unique_ptr<Config> config, OrtEnv& env) {
  return std::make_shared<Flux2Model>(std::move(config), env);
}

}  // namespace Generators::Diffusion
