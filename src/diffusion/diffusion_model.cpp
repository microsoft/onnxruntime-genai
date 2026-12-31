// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "diffusion_model.h"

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
  throw std::invalid_argument("Unsupported diffusion architecture: " + config->diffusion->architecture);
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
