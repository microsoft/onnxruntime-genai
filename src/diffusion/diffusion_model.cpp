// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "diffusion_model.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "models/session_options.h"
#include "models/utils.h"

namespace Generators::Diffusion {
namespace {

class ActiveOperation {
 public:
  explicit ActiveOperation(std::atomic_bool& busy) : busy_{busy} {
    if (busy_.exchange(true, std::memory_order_acquire))
      throw Busy{};
  }
  ~ActiveOperation() { busy_.store(false, std::memory_order_release); }

 private:
  std::atomic_bool& busy_;
};

}  // namespace

DiffusionModel::DiffusionModel(std::unique_ptr<Config> config) : Model{std::move(config), WithoutDecoder{}} {
  if (config_->memory_assets_only_ || !config_->model_data_spans_.empty())
    throw std::invalid_argument("Diffusion models require on-disk package assets.");
  config_->model.type = config_->diffusion->architecture;
}

std::unique_ptr<State> DiffusionModel::CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const {
  throw std::invalid_argument("Diffusion models do not support token generation. Create a diffuser instead.");
}

std::shared_ptr<Model> CreateModel(std::unique_ptr<Config> config, OrtEnv& env) {
  if (config->diffusion->architecture == "stable-diffusion-v1-5")
    return CreateSd15Model(std::move(config), env);
  if (config->diffusion->architecture == "flux2-klein-4b" || config->diffusion->architecture == "flux2-klein-9b" ||
      config->diffusion->architecture == "flux2-dev" || config->diffusion->architecture == "flux3-image-klein")
    return CreateFluxModel(std::move(config), env);
  throw std::invalid_argument("Unsupported diffusion architecture: " + config->diffusion->architecture);
}

void DiffusionModel::ConfigureCudaSessions(Config::SessionOptions options) {
  if (Ort::api_version < 28)
    throw std::runtime_error("Image generation requires ONNX Runtime 1.28 or later.");
  NormalizeSessionOptionsProviderNames(options);
  if (options.providers.size() != 1 || options.providers.front() != "cuda")
    throw std::invalid_argument("Diffusion models currently require CUDA as the only configured provider.");
  if (FindRegisteredEpDevices("CUDAExecutionProvider").empty())
    throw std::runtime_error("Image generation requires a registered standalone CUDA plugin.");
  const auto is_graph_option = [](const auto& entry) {
    return entry.first == "enable_cuda_graph" || entry.first == "ep.cuda.enable_cuda_graph";
  };
  for (auto& provider : options.provider_options)
    provider.options.erase(std::remove_if(provider.options.begin(), provider.options.end(), is_graph_option),
                           provider.options.end());
  auto& entries = options.config_entries;
  entries.erase(std::remove_if(entries.begin(), entries.end(), is_graph_option), entries.end());
  entries.emplace_back("ep.cuda.enable_cuda_graph", "0");
  if (!options.intra_op_num_threads)
    options.intra_op_num_threads = 1;
  profile_prefix_ = std::move(options.enable_profiling);
  options.enable_profiling.reset();
  session_options_ = OrtSessionOptions::Create();
  p_device_ = CreateSessionOptionsFromConfig(options, *session_options_, true, true);
  if (p_device_->GetType() != DeviceType::CUDA)
    throw std::runtime_error("Diffusion sessions must use CUDA.");
}

std::unique_ptr<OrtSession> DiffusionModel::LoadComponent(
    OrtEnv& env, const char* filename, bool unoptimized_cuda) const {
  const auto path = config_->ResolvePath(filename);
  if (!profile_prefix_ && !unoptimized_cuda)
    return OrtSession::Create(env, path.c_str(), session_options_.get());
  auto options = session_options_->Clone();
  if (profile_prefix_) {
    const fs::path prefix{*profile_prefix_ + "_" + filename};
    options->EnableProfiling(prefix.c_str());
  }
  if (unoptimized_cuda) {
    options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options->SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  }
  return OrtSession::Create(env, path.c_str(), options.get());
}

void CheckCancellation(const std::function<bool()>& is_cancelled) {
  if (is_cancelled && is_cancelled())
    throw Cancelled{};
}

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
  if (info->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    convert(pixels.GetTensorData<float>());
  else if (info->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
    convert(pixels.GetTensorData<Ort::Float16_t>());
  else
    throw std::runtime_error("Image decoder returned an unsupported pixel type.");
  return rgb;
}

Diffuser::Diffuser(const Model& model)
    : model_{std::dynamic_pointer_cast<const DiffusionModel>(model.shared_from_this())} {
  if (!model_)
    throw std::invalid_argument("A diffuser requires a diffusion model.");
}

ImageResult Diffuser::Generate(const ImageRequest& request, const ImageCallbacks& callbacks) {
  ActiveOperation operation{busy_};
  return model_->CreateDiffusionState(request, callbacks)->Run();
}

std::optional<bool> Diffuser::Check(const ImageResult& image) {
  ActiveOperation operation{busy_};
  return model_->Check(image);
}

}  // namespace Generators::Diffusion
