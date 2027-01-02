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
constexpr int64_t kFlux3Context = 8192;
constexpr int64_t kFlux3PadMultiple = 80;
constexpr std::array<int64_t, 1> kScalarShape{1};

enum class FluxVariant { Klein4B,
                         Klein9B,
                         Dev,
                         ImageKlein };

FluxVariant GetVariant(std::string_view architecture) {
  if (architecture == "flux3-image-klein") return FluxVariant::ImageKlein;
  if (architecture == "flux2-dev") return FluxVariant::Dev;
  if (architecture == "flux2-klein-9b") return FluxVariant::Klein9B;
  return FluxVariant::Klein4B;
}

int64_t ConditioningWidth(FluxVariant variant) {
  switch (variant) {
    case FluxVariant::Klein4B:
      return 7680;
    case FluxVariant::Klein9B:
      return 12288;
    case FluxVariant::Dev:
      return 15360;
    case FluxVariant::ImageKlein:
      return 20480;
  }
  throw std::logic_error("Unknown FLUX variant.");
}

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

std::vector<Ort::BFloat16_t> Flux3EulerParameters(int steps) {
  constexpr float shift = 6.93f;
  std::vector<float> sigmas(steps + 1);
  for (int i = 0; i < steps; ++i) {
    const auto sigma = static_cast<float>(1.0 - static_cast<double>(i) / steps);
    sigmas[i] = shift * sigma / (1.0f + (shift - 1.0f) * sigma);
  }
  // The final target timestep is zero, with no corresponding Euler delta.
  std::vector<Ort::BFloat16_t> parameters(2 * steps + 1);
  for (int i = 0; i < steps; ++i) {
    parameters[2 * i] = RoundBf16((sigmas[i] * 1000.0f) / 1000.0f);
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
                        const OrtSession& euler, FluxVariant variant) {
  const bool flux3 = variant == FluxVariant::ImageKlein;
  const int64_t context = flux3 ? -1 : kContext;
  const auto conditioning_width = ConditioningWidth(variant);
  for (const char* port : {"input_ids", "attention_mask"})
    RequireTensor(text, "FLUX text encoder", port, true, kInt64, {1, context});
  RequireTensor(text, "FLUX text encoder", "encoder_hidden_states", false, kBf16, {1, context, conditioning_width});
  RequireTensor(denoiser, "FLUX denoiser", "hidden_states", true, kBf16, {1, -1, kChannels});
  RequireTensor(denoiser, "FLUX denoiser", "timestep", true, kBf16, {1});
  if (variant == FluxVariant::Dev)
    RequireTensor(denoiser, "FLUX.2 denoiser", "guidance", true, kFloat32, {1});
  RequireTensor(denoiser, "FLUX denoiser", "encoder_hidden_states", true, kBf16, {1, context, conditioning_width});
  if (flux3) {
    RequireTensor(denoiser, "FLUX.3 denoiser", "target_timestep", true, kBf16, {1});
    for (const char* port : {"txt_ids", "img_ids"})
      RequireTensor(denoiser, "FLUX.3 denoiser", port, true, kFloat32, {-1, 4});
  } else {
    RequireTensor(denoiser, "FLUX.2 denoiser", "txt_ids", true, kInt64, {1, kContext, 4});
    RequireTensor(denoiser, "FLUX.2 denoiser", "img_ids", true, kInt64, {1, -1, 4});
  }
  RequireTensor(denoiser, "FLUX denoiser", "noise_prediction", false, kBf16, {1, -1, kChannels});
  RequireTensor(vae, "FLUX VAE", "latent_sample", true, kBf16, {1, -1, -1, kChannels});
  RequireTensor(vae, "FLUX VAE", "decoded", false, kFloat32, {1, 3, -1, -1});
  for (const char* port : {"sample", "prediction"})
    RequireTensor(euler, "FLUX Euler update", port, true, kBf16, {1, -1, kChannels});
  RequireTensor(euler, "FLUX Euler update", "sigma_delta", true, kBf16, {1});
  RequireTensor(euler, "FLUX Euler update", "next_sample", false, kBf16, {1, -1, kChannels});
}

ImageRequest ResolveRequest(ImageRequest request, FluxVariant variant, bool supports_editing) {
  const bool flux3 = variant == FluxVariant::ImageKlein;
  const auto valid_size = [](int side) { return side >= 256 && side <= 1024 && side % kStride == 0; };
  if (request.reference_image) {
    if (!supports_editing)
      throw std::invalid_argument("This diffusion package does not support reference images.");
    const auto& input = *request.reference_image;
    if (!valid_size(input.width) || !valid_size(input.height))
      throw std::invalid_argument("Reference image dimensions must be between 256 and 1024 and divisible by 16.");
    const auto row_bytes = static_cast<size_t>(input.width) * 3;
    if (input.row_stride < row_bytes || input.pixels.size() < row_bytes ||
        static_cast<size_t>(input.height - 1) > (input.pixels.size() - row_bytes) / input.row_stride)
      throw std::invalid_argument("Reference RGB8 pixels do not cover the image dimensions and row stride.");
    if (!request.width) request.width = input.width;
    if (!request.height) request.height = input.height;
  }
  if (!request.width) request.width = flux3 ? 1024 : 512;
  if (!request.height) request.height = flux3 ? 1024 : 512;
  if (!valid_size(request.width) || !valid_size(request.height))
    throw std::invalid_argument("FLUX dimensions must be between 256 and 1024 and divisible by 16.");
  if (flux3) {
    if (!request.steps) request.steps = 16;
    if (request.steps < 1 || request.steps > 1000 ||
        request.guidance.value_or(1.0f) != 1.0f || !request.negative_prompt.empty())
      throw std::invalid_argument(
          "Distilled FLUX.3 Image Klein requires 1 to 1000 steps and no classifier-free guidance.");
  } else if (variant == FluxVariant::Dev) {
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

class FluxState;

class FluxModel final : public DiffusionModel {
 public:
  FluxModel(std::unique_ptr<Config> config, OrtEnv& env)
      : DiffusionModel{std::move(config)},
        env_{env},
        variant_{GetVariant(config_->diffusion->architecture)},
        tokenizer_{config_->ResolvePath("tokenizer"), false} {
    if (IsDev()) {
      auto file = config_->ResolvePath("prompt_template.txt").open(std::ios::binary);
      prompt_template_.assign(std::istreambuf_iterator<char>{file}, {});
      prompt_offset_ = prompt_template_.find(kPromptPlaceholder);
      if (prompt_offset_ == std::string::npos ||
          prompt_template_.find(kPromptPlaceholder, prompt_offset_ + kPromptPlaceholder.size()) != std::string::npos ||
          prompt_template_.find('\0') != std::string::npos)
        throw std::invalid_argument("Invalid FLUX.2 dev prompt template.");
    }
    if (IsFlux3()) {
      // A caption's leading whitespace can merge with the template newline.
      const auto probe = tokenizer_.Encode("<|im_start|>user\nA cabin");
      if (probe.size() < 3 || probe[0] != 151644 || probe[1] != 872 || probe[2] != 198)
        throw std::invalid_argument("FLUX.3 Image Klein requires its Qwen tokenizer.");
    }
    ConfigureCudaSessions(config_->diffusion->session_options);
    text_ = LoadComponent(env_, "text_encoder.onnx");
    denoiser_ = LoadComponent(env_, "denoiser.onnx");
    vae_ = LoadComponent(env_, "vae_decoder.onnx");
    // Keep the checkpoint's BF16 rounding boundary between the multiply and add.
    euler_ = LoadComponent(env_, "scheduler_step.onnx", true);
    ValidateComponents(*text_, *denoiser_, *vae_, *euler_, variant_);
    if (variant_ == FluxVariant::Klein4B && fs::exists(config_->ResolvePath("vae_encoder.onnx"))) {
      image_encoder_ = LoadComponent(env_, "vae_encoder.onnx");
      RequireTensor(*image_encoder_, "FLUX VAE encoder", "pixels", true, kBf16, {1, 3, -1, -1});
      RequireTensor(*image_encoder_, "FLUX VAE encoder", "reference_latents", false, kBf16, {1, -1, kChannels});
    }
    allocator_ = Ort::Allocator::Create(*denoiser_, *p_device_->GetMemoryInfo());

    if (!IsFlux3())
      text_positions_ = TextPositions<int64_t>(std::array<int64_t, 3>{1, kContext, 4}, kContext);
  }

  std::unique_ptr<DiffusionState> CreateDiffusionState(const ImageRequest&, const ImageCallbacks&,
                                                       std::span<const float>) const override;
  std::optional<bool> Check(const ImageResult&) const override { return std::nullopt; }

 private:
  friend class FluxState;
  static constexpr std::string_view kPromptPlaceholder{"{prompt}"};

  bool IsFlux3() const { return variant_ == FluxVariant::ImageKlein; }
  bool IsDev() const { return variant_ == FluxVariant::Dev; }

  template <typename T, size_t N>
  std::unique_ptr<OrtValue> TextPositions(const std::array<int64_t, N>& shape, int64_t context) const {
    std::unique_ptr<OrtValue> ids = OrtValue::CreateTensor<T>(Ort::Allocator::GetWithDefaultOptions(), shape);
    auto* positions = ids->GetTensorMutableData<T>();
    std::fill_n(positions, context * 4, T{});
    for (int64_t i = 0; i < context; ++i)
      positions[4 * i + 3] = static_cast<T>(i);
    return Upload(*ids);
  }

  std::unique_ptr<OrtValue> Upload(const OrtValue& host) const {
    const auto info = host.GetTensorTypeAndShapeInfo();
    auto tensor = OrtValue::CreateTensor(*allocator_, info->GetShape(), info->GetElementType());
    env_.CopyTensors({&host}, {tensor.get()});
    return tensor;
  }

  std::unique_ptr<OrtValue> Encode(std::string_view prompt, Ort::Allocator& cpu) const {
    std::string text;
    if (IsDev()) {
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
      text += "<|im_end|>\n<|im_start|>assistant\n";
      if (!IsFlux3())
        text += "<think>\n\n</think>\n\n";
    }
    const auto tokens = [&] {
      std::scoped_lock lock{tokenizer_mutex_};
      return tokenizer_.Encode(text.c_str());
    }();
    if (IsDev() && (tokens.size() < 2 || tokens[0] != 1 || tokens[1] != 17))
      throw std::invalid_argument("FLUX.2 dev requires its Pixtral tokenizer.");
    if (!IsDev() && !IsFlux3() &&
        (tokens.size() < 3 || tokens[0] != 151644 || tokens[1] != 872 || tokens[2] != 198))
      throw std::invalid_argument("FLUX Klein requires its Qwen tokenizer.");
    const auto count = std::min(tokens.size(), static_cast<size_t>(IsFlux3() ? kFlux3Context : kContext));
    const auto context = IsFlux3()
                             ? std::min(kFlux3Context, (static_cast<int64_t>(count) + kFlux3PadMultiple - 1) /
                                                           kFlux3PadMultiple * kFlux3PadMultiple)
                             : kContext;
    const std::array<int64_t, 2> shape{1, context};
    auto ids = OrtValue::CreateTensor<int64_t>(cpu, shape);
    auto mask = OrtValue::CreateTensor<int64_t>(cpu, shape);
    auto* ids_data = ids->GetTensorMutableData<int64_t>();
    auto* mask_data = mask->GetTensorMutableData<int64_t>();
    const auto offset = IsDev() ? context - count : 0;
    std::fill_n(ids_data, context, IsDev() ? 11 : 151643);
    std::fill_n(mask_data, context, 0);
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
  const FluxVariant variant_;
  Tokenizer tokenizer_;
  std::string prompt_template_;
  size_t prompt_offset_{};
  mutable std::mutex tokenizer_mutex_;
  std::unique_ptr<OrtSession> text_, denoiser_, vae_, euler_, image_encoder_;
  std::unique_ptr<Ort::Allocator> allocator_;
  std::unique_ptr<OrtValue> text_positions_;
};

class FluxState final : public DiffusionState {
 public:
  FluxState(const FluxModel& model, ImageRequest request, ImageCallbacks callbacks,
            std::span<const float> initial_latents)
      : model_{model},
        request_{std::move(request)},
        callbacks_{std::move(callbacks)},
        initial_latents_{initial_latents} {}

  ImageResult Run() override;

 private:
  std::unique_ptr<OrtValue> InitialLatents(Ort::Allocator& cpu, Grid grid) const;
  std::unique_ptr<OrtValue> ImagePositions(Ort::Allocator& cpu, Grid grid, Grid reference_grid) const;
  void EncodeReference(Ort::Allocator& cpu, const ImageInput& image, OrtValue& latents) const;
  ImageResult Decode(Ort::Allocator& cpu, OrtValue& sample, Grid grid) const;

  const FluxModel& model_;
  const ImageRequest request_;
  const ImageCallbacks callbacks_;
  const std::span<const float> initial_latents_;
};

std::unique_ptr<DiffusionState> FluxModel::CreateDiffusionState(
    const ImageRequest& request, const ImageCallbacks& callbacks, std::span<const float> initial_latents) const {
  return std::make_unique<FluxState>(*this, ResolveRequest(request, variant_, image_encoder_ != nullptr),
                                     callbacks, initial_latents);
}

std::unique_ptr<OrtValue> FluxState::InitialLatents(Ort::Allocator& cpu, Grid grid) const {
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
  return latents;
}

std::unique_ptr<OrtValue> FluxState::ImagePositions(Ort::Allocator& cpu, Grid grid, Grid reference_grid) const {
  if (model_.IsFlux3()) {
    const std::array<int64_t, 2> shape{grid.Tokens(), 4};
    auto positions = OrtValue::CreateTensor<float>(cpu, shape);
    auto* id = positions->GetTensorMutableData<float>();
    for (int64_t row = 0; row < grid.height; ++row) {
      for (int64_t col = 0; col < grid.width; ++col) {
        *id++ = 0.0f;
        *id++ = static_cast<float>(row) * 0.5f;
        *id++ = static_cast<float>(col) * 0.5f;
        *id++ = 0.0f;
      }
    }
    return model_.Upload(*positions);
  }
  const std::array<int64_t, 3> shape{1, grid.Tokens() + reference_grid.Tokens(), 4};
  auto positions = OrtValue::CreateTensor<int64_t>(cpu, shape);
  auto* id = positions->GetTensorMutableData<int64_t>();
  const auto append = [&](Grid image_grid, int64_t time) {
    for (int64_t row = 0; row < image_grid.height; ++row) {
      for (int64_t col = 0; col < image_grid.width; ++col) {
        *id++ = time;
        *id++ = row;
        *id++ = col;
        *id++ = 0;
      }
    }
  };
  append(grid, 0);
  append(reference_grid, 10);  // The checkpoint places the first reference on temporal coordinate 10.
  return model_.Upload(*positions);
}

void FluxState::EncodeReference(Ort::Allocator& cpu, const ImageInput& image, OrtValue& latents) const {
  const std::array<int64_t, 4> shape{1, 3, image.height, image.width};
  auto pixels = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, shape);
  auto* dst = pixels->GetTensorMutableData<Ort::BFloat16_t>();
  for (size_t channel = 0; channel < 3; ++channel) {
    for (int row = 0; row < image.height; ++row) {
      const auto* src = image.pixels.data() + row * image.row_stride + channel;
      for (int col = 0; col < image.width; ++col)
        *dst++ = RoundBf16(static_cast<float>(src[3 * col]) / 255.0f * 2.0f - 1.0f);
    }
  }
  auto binding = OrtIoBinding::Create(*model_.image_encoder_);
  RunBound(*model_.image_encoder_, *binding, {{"pixels", pixels.get()}}, {{"reference_latents", &latents}});
}

ImageResult FluxState::Decode(Ort::Allocator& cpu, OrtValue& sample, Grid grid) const {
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

ImageResult FluxState::Run() {
  CheckCancellation(callbacks_.is_cancelled);
  auto& cpu = Ort::Allocator::GetWithDefaultOptions();
  auto& device = *model_.allocator_;
  const Grid grid{request_.height / kStride, request_.width / kStride};
  const auto& reference = request_.reference_image;
  const Grid reference_grid = reference ? Grid{reference->height / kStride, reference->width / kStride} : Grid{};
  const std::array<int64_t, 3> denoiser_shape{1, grid.Tokens() + reference_grid.Tokens(), kChannels};
  const std::array<int64_t, 3> shape{1, grid.Tokens(), kChannels};
  auto current = OrtValue::CreateTensor<Ort::BFloat16_t>(device, denoiser_shape);
  auto next = OrtValue::CreateTensor<Ort::BFloat16_t>(device, denoiser_shape);
  auto prediction = OrtValue::CreateTensor<Ort::BFloat16_t>(device, denoiser_shape);
  const auto sample_bytes = static_cast<size_t>(grid.Tokens() * kChannels) * sizeof(Ort::BFloat16_t);
  const auto output_view = [&](OrtValue& buffer) {
    return reference ? buffer.CreateTensorView(0, sample_bytes, shape, kBf16) : nullptr;
  };
  auto current_view = output_view(*current);
  auto next_view = output_view(*next);
  auto prediction_view = output_view(*prediction);
  {
    auto initial = InitialLatents(cpu, grid);
    model_.env_.CopyTensors({initial.get()}, {reference ? current_view.get() : current.get()});
  }
  if (reference) {
    const std::array<int64_t, 3> ref_shape{1, reference_grid.Tokens(), kChannels};
    const auto ref_bytes = static_cast<size_t>(reference_grid.Tokens() * kChannels) * sizeof(Ort::BFloat16_t);
    auto current_ref = current->CreateTensorView(sample_bytes, ref_bytes, ref_shape, kBf16);
    auto next_ref = next->CreateTensorView(sample_bytes, ref_bytes, ref_shape, kBf16);
    CheckCancellation(callbacks_.is_cancelled);
    EncodeReference(cpu, *reference, *current_ref);
    // Both denoiser inputs carry the same immutable reference suffix; Euler only updates their prefixes.
    model_.env_.CopyTensors({current_ref.get()}, {next_ref.get()});
    CheckCancellation(callbacks_.is_cancelled);
  }
  auto image_positions = ImagePositions(cpu, grid, reference_grid);
  const auto values = model_.IsFlux3() ? Flux3EulerParameters(request_.steps)
                                       : EulerParameters(grid.Tokens(), request_.steps);
  const std::array<int64_t, 1> parameter_shape{static_cast<int64_t>(values.size())};
  auto host_parameters = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, parameter_shape);
  std::copy(values.begin(), values.end(), host_parameters->GetTensorMutableData<Ort::BFloat16_t>());
  auto parameters = model_.Upload(*host_parameters);
  auto conditioning = model_.Encode(request_.prompt, cpu);
  auto denoise = OrtIoBinding::Create(*model_.denoiser_);
  auto update = OrtIoBinding::Create(*model_.euler_);
  std::unique_ptr<OrtValue> guidance;
  if (model_.IsDev()) {
    auto host = OrtValue::CreateTensor<float>(cpu, kScalarShape);
    *host->GetTensorMutableData<float>() = *request_.guidance;
    guidance = model_.Upload(*host);
    denoise->BindInput("guidance", *guidance);
  }
  denoise->BindInput("encoder_hidden_states", *conditioning);
  std::unique_ptr<OrtValue> flux3_text_positions;
  if (model_.IsFlux3()) {
    const auto context = conditioning->GetTensorTypeAndShapeInfo()->GetShape()[1];
    flux3_text_positions = model_.TextPositions<float>(std::array<int64_t, 2>{context, 4}, context);
  }
  denoise->BindInput("txt_ids", flux3_text_positions ? *flux3_text_positions : *model_.text_positions_);
  denoise->BindInput("img_ids", *image_positions);
  denoise->BindOutput("noise_prediction", *prediction);
  constexpr size_t parameter_bytes = sizeof(Ort::BFloat16_t);
  for (int i = 0; i < request_.steps; ++i) {
    CheckCancellation(callbacks_.is_cancelled);
    auto timestep = parameters->CreateTensorView(2 * i * parameter_bytes, parameter_bytes, kScalarShape, kBf16);
    auto delta = parameters->CreateTensorView((2 * i + 1) * parameter_bytes, parameter_bytes, kScalarShape, kBf16);
    denoise->BindInput("hidden_states", *current);
    denoise->BindInput("timestep", *timestep);
    std::unique_ptr<OrtValue> target_timestep;
    if (model_.IsFlux3()) {
      target_timestep = parameters->CreateTensorView(
          2 * (i + 1) * parameter_bytes, parameter_bytes, kScalarShape, kBf16);
      denoise->BindInput("target_timestep", *target_timestep);
    }
    model_.denoiser_->Run(nullptr, *denoise);
    RunBound(*model_.euler_, *update,
             {{"sample", reference ? current_view.get() : current.get()},
              {"prediction", reference ? prediction_view.get() : prediction.get()},
              {"sigma_delta", delta.get()}},
             {{"next_sample", reference ? next_view.get() : next.get()}});
    std::swap(current, next);
    std::swap(current_view, next_view);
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

std::shared_ptr<DiffusionModel> CreateFluxModel(std::unique_ptr<Config> config, OrtEnv& env) {
  return std::make_shared<FluxModel>(std::move(config), env);
}

}  // namespace Generators::Diffusion
