// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "image_generation.h"
#include "diffusion_model.h"
#include "generator/generators.h"
#include "image_safety_checker.h"
#include "models/session_options.h"
#include "models/utils.h"
#include "pndm_schedule.h"
#include "sd15_text_input.h"

namespace Generators::Diffusion {
namespace {

constexpr auto kFloat32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
constexpr auto kFloat16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

bool IsCudaGraphOption(std::string_view name) {
  return name == "enable_cuda_graph" || name == "ep.cuda.enable_cuda_graph";
}

void CheckCancellation(const std::function<bool()>& is_cancelled) {
  if (is_cancelled && is_cancelled())
    throw Cancelled{};
}

using Binding = std::pair<const char*, OrtValue*>;

void RunBound(OrtSession& session, OrtIoBinding& binding, std::initializer_list<Binding> inputs,
              std::initializer_list<Binding> outputs) {
  binding.ClearBoundInputs();
  binding.ClearBoundOutputs();
  for (const auto& [name, value] : inputs)
    binding.BindInput(name, *value);
  for (const auto& [name, value] : outputs)
    binding.BindOutput(name, *value);
  session.Run(nullptr, binding);
}

void Copy(const OrtEnv& env, const OrtValue& src, OrtValue& dst) {
  if (src.GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU &&
      dst.GetTensorMemoryInfo().GetDeviceType() == OrtMemoryInfoDeviceType_CPU) {
    const auto type_info = src.GetTensorTypeAndShapeInfo();
    const size_t width = Ort::SizeOf(type_info->GetElementType());
    std::memcpy(dst.GetTensorMutableData<uint8_t>(), src.GetTensorRawData(), type_info->GetElementCount() * width);
  } else {
    env.CopyTensors({&src}, {&dst});
  }
}

std::vector<uint8_t> PackRgb(const OrtValue& pixels, int width, int height) {
  const auto info = pixels.GetTensorTypeAndShapeInfo();
  if (info->GetShape() != std::vector<int64_t>{1, 3, height, width})
    throw std::runtime_error("Image decoder did not produce the requested RGB dimensions.");
  const auto area = static_cast<size_t>(width) * height;
  std::vector<uint8_t> rgb(area * 3);
  const auto convert = [&](const auto* data) {
    for (size_t channel = 0; channel < 3; ++channel) {
      for (size_t i = 0; i < area; ++i) {
        const auto value = data[channel * area + i];
        const float fp32 = [&] {
          if constexpr (std::is_same_v<std::decay_t<decltype(value)>, Ort::Float16_t>)
            return ToFloat32(value);
          else
            return value;
        }();
        if (!std::isfinite(fp32))
          throw std::runtime_error("Image decoder produced a non-finite pixel.");
        rgb[i * 3 + channel] = static_cast<uint8_t>(std::lround(255 * std::clamp(fp32 * 0.5f + 0.5f, 0.0f, 1.0f)));
      }
    }
  };
  if (info->GetElementType() == kFloat32)
    convert(pixels.GetTensorData<float>());
  else if (info->GetElementType() == kFloat16)
    convert(pixels.GetTensorData<Ort::Float16_t>());
  else
    throw std::runtime_error("Image decoder returned an unsupported pixel type.");
  return rgb;
}

ONNXTensorElementDataType ComponentType(const OrtSession& session, const char* name, bool is_input) {
  const auto names = is_input ? session.GetInputNames() : session.GetOutputNames();
  const auto pos = std::find(names.begin(), names.end(), name);
  if (pos == names.end())
    throw std::invalid_argument(std::string("Image component is missing tensor ") + name);
  const auto index = static_cast<size_t>(pos - names.begin());
  const auto info = is_input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
  if (info->GetONNXType() != ONNX_TYPE_TENSOR)
    throw std::invalid_argument(std::string("Image component port must be a tensor: ") + name);
  return info->GetTensorTypeAndShapeInfo().GetElementType();
}

std::unique_ptr<OrtValue> FloatTensor(Ort::Allocator& allocator, std::span<const int64_t> shape,
                                      std::span<const float> data, ONNXTensorElementDataType dtype) {
  auto tensor = OrtValue::CreateTensor(allocator, shape, dtype);
  if (dtype == kFloat32)
    std::copy(data.begin(), data.end(), tensor->GetTensorMutableData<float>());
  else if (dtype == kFloat16)
    ConvertFloat32ToFloat16(data.data(), tensor->GetTensorMutableData<uint16_t>(), data.size());
  else
    throw std::invalid_argument("Diffusion sample requires a float32 or float16 tensor.");
  return tensor;
}

class Sd15Model final : public DiffusionModel {
 public:
  Sd15Model(std::unique_ptr<Config> config, OrtEnv& env)
      : DiffusionModel{std::move(config)}, env_{env}, text_input_(config_->ResolvePath("tokenizer")) {
    if (Ort::api_version < 28)
      throw std::runtime_error("Image generation requires ONNX Runtime 1.28 or later.");
    auto options = config_->diffusion->session_options;
    NormalizeSessionOptionsProviderNames(options);
    if (options.providers.size() != 1 || options.providers.front() != "cuda")
      throw std::invalid_argument("Diffusion models currently require CUDA as the only configured provider.");
    if (FindRegisteredEpDevices("CUDAExecutionProvider").empty())
      throw std::runtime_error("Image generation requires a registered standalone CUDA plugin.");
    for (auto& provider : options.provider_options) {
      auto& entries = provider.options;
      entries.erase(std::remove_if(entries.begin(), entries.end(), [](const auto& entry) {
                      return IsCudaGraphOption(entry.first);
                    }),
                    entries.end());
    }
    auto& entries = options.config_entries;
    entries.erase(std::remove_if(entries.begin(), entries.end(), [](const auto& entry) {
                    return IsCudaGraphOption(entry.first);
                  }),
                  entries.end());
    entries.emplace_back("ep.cuda.enable_cuda_graph", "0");
    if (!options.intra_op_num_threads)
      options.intra_op_num_threads = 1;
    profile_prefix_ = std::move(options.enable_profiling);
    options.enable_profiling.reset();
    session_options_ = OrtSessionOptions::Create();
    p_device_ = CreateSessionOptionsFromConfig(options, *session_options_, true, true);
    if (p_device_->GetType() != DeviceType::CUDA)
      throw std::runtime_error("Diffusion sessions must use CUDA.");

    text_ = LoadComponent("text_encoder.onnx");
    unet_ = LoadComponent("unet.onnx");
    update_ = LoadComponent("scheduler_step.onnx");
    vae_ = LoadComponent("vae_decoder.onnx");
    unet_type_ = ComponentType(*unet_, "sample", true);
    timestep_type_ = ComponentType(*unet_, "timestep", true);
    vae_type_ = ComponentType(*vae_, "latent_sample", true);
    const auto is_float = [](auto type) { return type == kFloat32 || type == kFloat16; };
    if (!is_float(unet_type_) || !is_float(vae_type_) ||
        (!is_float(timestep_type_) && timestep_type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) ||
        ComponentType(*text_, "input_ids", true) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        ComponentType(*text_, "last_hidden_state", false) != ComponentType(*unet_, "encoder_hidden_states", true) ||
        ComponentType(*unet_, "out_sample", false) != unet_type_ ||
        ComponentType(*update_, "predictions", true) != unet_type_ ||
        ComponentType(*update_, "unet_input", false) != unet_type_ ||
        ComponentType(*update_, "vae_input", false) != vae_type_ ||
        !is_float(ComponentType(*vae_, "sample", false)))
      throw std::invalid_argument("Image package has incompatible component tensor types.");
    allocator_ = Ort::Allocator::Create(*unet_, *p_device_->GetMemoryInfo());
  }

  std::unique_ptr<DiffusionState> CreateDiffusionState(const ImageRequest& request, const ImageCallbacks& callbacks,
                                                       std::span<const float> initial_latents) const override;
  std::optional<bool> Check(const ImageResult& image) const override {
    const auto path = config_->ResolvePath("safety_checker.onnx");
    if (!std::filesystem::exists(path.c_str()))
      return std::nullopt;
    std::call_once(checker_once_, [&] {
      checker_ = ImageSafetyChecker::Create(LoadComponent("safety_checker.onnx"));
    });
    return checker_->IsFlagged(image);
  }

 private:
  friend class Sd15State;

  std::unique_ptr<OrtSession> LoadComponent(const char* filename) const {
    const auto path = config_->ResolvePath(filename);
    if (!profile_prefix_)
      return OrtSession::Create(env_, path.c_str(), session_options_.get());
    auto options = session_options_->Clone();
    const fs::path prefix{*profile_prefix_ + "_" + filename};
    options->EnableProfiling(prefix.c_str());
    return OrtSession::Create(env_, path.c_str(), options.get());
  }

  std::unique_ptr<OrtValue> Encode(const ImageRequest& request, Ort::Allocator& cpu) const {
    const auto prompt_ids = [&] {
      std::scoped_lock lock{text_input_mutex_};
      return text_input_.Encode(request.negative_prompt, request.prompt);
    }();
    const std::array<int64_t, 2> shape{2, Sd15TextInput::kSequenceLength};
    auto ids = OrtValue::CreateTensor<int64_t>(cpu, shape);
    std::copy(prompt_ids.begin(), prompt_ids.end(), ids->GetTensorMutableData<int64_t>());
    auto binding = OrtIoBinding::Create(*text_);
    binding->BindInput("input_ids", *ids);
    binding->BindOutput("last_hidden_state", allocator_->GetInfo());
    text_->Run(nullptr, *binding);
    return std::move(binding->GetOutputValues().front());
  }

  OrtEnv& env_;
  std::optional<std::string> profile_prefix_;
  std::unique_ptr<OrtSession> text_;
  std::unique_ptr<OrtSession> unet_;
  std::unique_ptr<OrtSession> update_;
  std::unique_ptr<OrtSession> vae_;
  ONNXTensorElementDataType unet_type_{};
  ONNXTensorElementDataType timestep_type_{};
  ONNXTensorElementDataType vae_type_{};
  std::unique_ptr<Ort::Allocator> allocator_;
  Sd15TextInput text_input_;
  mutable std::mutex text_input_mutex_;
  mutable std::once_flag checker_once_;
  mutable std::unique_ptr<ImageSafetyChecker> checker_;
};

void ValidateRequest(const ImageRequest& request) {
  const auto valid_size = [](int side) { return side >= 256 && side <= 1024 && side % 64 == 0; };
  if (!valid_size(request.width) || !valid_size(request.height))
    throw std::invalid_argument("Image dimensions must be between 256 and 1024 and divisible by 64.");
  if (!request.guidance || !std::isfinite(*request.guidance) || *request.guidance < 1.0f || *request.guidance > 30.0f)
    throw std::invalid_argument("Stable Diffusion 1.5 guidance must be in [1, 30].");
  ValidateSd15Steps(request.steps);
}

class Sd15State final : public DiffusionState {
 public:
  Sd15State(const Sd15Model& model, const ImageRequest& options, const ImageCallbacks& callbacks,
            std::span<const float> initial_latents)
      : model_{model}, request_{options}, callbacks_{callbacks}, initial_latents_{initial_latents} {}

  ImageResult Run() override;

 private:
  const Sd15Model& model_;
  ImageRequest request_;
  ImageCallbacks callbacks_;
  std::span<const float> initial_latents_;
};

std::unique_ptr<DiffusionState> Sd15Model::CreateDiffusionState(const ImageRequest& request,
                                                                const ImageCallbacks& callbacks,
                                                                std::span<const float> initial_latents) const {
  return std::make_unique<Sd15State>(*this, request, callbacks, initial_latents);
}

ImageResult Sd15State::Run() {
  auto& request = request_;
  const auto& callbacks = callbacks_;
  const auto& initial_latents = initial_latents_;
  if (request.width == 0) request.width = 512;
  if (request.height == 0) request.height = 512;
  if (request.steps == 0) request.steps = 20;
  if (!request.guidance) request.guidance = 7.5f;
  ValidateRequest(request);
  CheckCancellation(callbacks.is_cancelled);
  const auto schedule = MakeSd15Schedule(request.steps);
  auto& cpu = Ort::Allocator::GetWithDefaultOptions();
  auto& device = *model_.allocator_;
  auto& env = model_.env_;
  const auto unet_type = model_.unet_type_;
  const auto vae_type = model_.vae_type_;
  const auto timestep_type = model_.timestep_type_;
  const std::array<int64_t, 4> shape{1, 4, request.height / 8, request.width / 8};
  const std::array<int64_t, 4> batch{2, shape[1], shape[2], shape[3]};
  const size_t elements = static_cast<size_t>(shape[1] * shape[2] * shape[3]);
  std::vector<float> noise(elements);
  if (initial_latents.empty()) {
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal;
    std::generate(noise.begin(), noise.end(), [&] { return normal(rng); });
  } else {
    if (initial_latents.size() != elements)
      throw std::invalid_argument("Initial latent shape does not match the requested image dimensions.");
    std::copy(initial_latents.begin(), initial_latents.end(), noise.begin());
  }
  auto initial = OrtValue::CreateTensor(device, shape, kFloat32);
  Copy(env, *FloatTensor(cpu, shape, noise, kFloat32), *initial);
  std::vector<float> batch_noise(2 * elements);
  std::copy(noise.begin(), noise.end(), batch_noise.begin());
  std::copy(noise.begin(), noise.end(), batch_noise.begin() + elements);
  auto unet_input = OrtValue::CreateTensor(device, batch, unet_type);
  Copy(env, *FloatTensor(cpu, batch, batch_noise, unet_type), *unet_input);
  auto next_unet_input = OrtValue::CreateTensor(device, batch, unet_type);
  auto prediction = OrtValue::CreateTensor(device, batch, unet_type);
  auto vae_input = OrtValue::CreateTensor(device, shape, vae_type);
  auto timestep = OrtValue::CreateTensor(cpu, {}, timestep_type);
  auto current = OrtValue::CreateTensor(device, shape, kFloat32);
  auto next = OrtValue::CreateTensor(device, shape, kFloat32);
  auto guided = OrtValue::CreateTensor(device, shape, kFloat32);
  std::fill(noise.begin(), noise.end(), 0.0f);
  auto zero = FloatTensor(cpu, shape, noise, kFloat32);
  std::array<std::unique_ptr<OrtValue>, 3> history;
  for (auto& item : history) {
    item = OrtValue::CreateTensor(device, shape, kFloat32);
    Copy(env, *zero, *item);
  }

  const std::array<int64_t, 2> schedule_shape{static_cast<int64_t>(schedule.size()), 6};
  auto cpu_weights = OrtValue::CreateTensor<float>(cpu, schedule_shape);
  auto* weights = cpu_weights->GetTensorMutableData<float>();
  for (const auto& step : schedule) {
    *weights++ = step.sample_scale;
    for (float weight : step.prediction_weights)
      *weights++ = step.prediction_scale * weight;
    *weights++ = *request.guidance;
  }
  auto device_weights = OrtValue::CreateTensor(device, schedule_shape, kFloat32);
  Copy(env, *cpu_weights, *device_weights);

  auto conditioning = model_.Encode(request, cpu);
  auto unet_binding = OrtIoBinding::Create(*model_.unet_);
  auto update_binding = OrtIoBinding::Create(*model_.update_);
  const auto decode = [&] {
    auto binding = OrtIoBinding::Create(*model_.vae_);
    binding->BindInput("latent_sample", *vae_input);
    binding->BindOutput("sample", cpu.GetInfo());
    model_.vae_->Run(nullptr, *binding);
    const auto pixels = binding->GetOutputValues();
    auto rgb = PackRgb(*pixels.front(), request.width, request.height);
    return ImageResult{request.width, request.height, request.seed, std::move(rgb)};
  };
  for (size_t i = 0; i < schedule.size(); ++i) {
    CheckCancellation(callbacks.is_cancelled);
    const auto& step = schedule[i];
    if (timestep_type == kFloat32)
      *timestep->GetTensorMutableData<float>() = static_cast<float>(step.timestep);
    else if (timestep_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
      *timestep->GetTensorMutableData<int64_t>() = step.timestep;
    else {
      const auto step_value = static_cast<float>(step.timestep);
      ConvertFloat32ToFloat16(&step_value, timestep->GetTensorMutableData<uint16_t>(), 1);
    }
    RunBound(*model_.unet_, *unet_binding,
             {{"sample", unet_input.get()},
              {"timestep", timestep.get()},
              {"encoder_hidden_states", conditioning.get()}},
             {{"out_sample", prediction.get()}});
    constexpr std::array<int64_t, 1> parameter_shape{6};
    constexpr size_t parameter_bytes = sizeof(float) * parameter_shape[0];
    auto parameters = device_weights->CreateTensorView(i * parameter_bytes, parameter_bytes, parameter_shape, kFloat32);
    RunBound(*model_.update_, *update_binding,
             {{"sample", i == 0 || step.use_initial_sample ? initial.get() : current.get()},
              {"predictions", prediction.get()},
              {"history_0", history[0].get()},
              {"history_1", history[1].get()},
              {"history_2", history[2].get()},
              {"parameters", parameters.get()}},
             {{"next_sample", next.get()},
              {"guided_prediction", guided.get()},
              {"unet_input", next_unet_input.get()},
              {"vae_input", vae_input.get()}});
    if (step.save_prediction) {
      std::swap(history[2], guided);
      std::swap(history[1], history[2]);
      std::swap(history[0], history[1]);
    }
    std::swap(current, next);
    std::swap(unet_input, next_unet_input);
    if (callbacks.progress) {
      const auto completed = static_cast<int>(i + 1);
      const auto total = static_cast<int>(schedule.size());
      std::optional<ImageResult> preview;
      if (completed < total && callbacks.preview_interval > 0 && completed % callbacks.preview_interval == 0) {
        CheckCancellation(callbacks.is_cancelled);
        preview = decode();
      }
      if (!callbacks.progress(completed, total, preview ? &*preview : nullptr))
        throw Cancelled{};
    }
  }
  CheckCancellation(callbacks.is_cancelled);
  auto result = decode();
  CheckCancellation(callbacks.is_cancelled);
  return result;
}

}  // namespace

std::shared_ptr<DiffusionModel> CreateSd15Model(std::unique_ptr<Config> config, OrtEnv& env) {
  return std::make_shared<Sd15Model>(std::move(config), env);
}

}  // namespace Generators::Diffusion
