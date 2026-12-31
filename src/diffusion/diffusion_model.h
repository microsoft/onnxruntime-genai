// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "image_generation.h"
#include "models/model.h"

#include <atomic>

namespace Generators::Diffusion {

class DiffusionState {
 public:
  virtual ~DiffusionState() = default;
  virtual ImageResult Run() = 0;
};

class DiffusionModel : public Model {
 public:
  virtual std::unique_ptr<DiffusionState> CreateDiffusionState(const ImageRequest& request,
                                                               const ImageCallbacks& callbacks,
                                                               std::span<const float> initial_latents = {}) const = 0;
  virtual std::optional<bool> Check(const ImageResult& image) const = 0;

 protected:
  explicit DiffusionModel(std::unique_ptr<Config> config);

 private:
  std::unique_ptr<State> CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const final;
};

std::shared_ptr<Model> CreateModel(std::unique_ptr<Config> config, OrtEnv& env);
std::shared_ptr<DiffusionModel> CreateSd15Model(std::unique_ptr<Config> config, OrtEnv& env);

class Diffuser {
 public:
  explicit Diffuser(const Model& model);
  ImageResult Generate(const ImageRequest& request, const ImageCallbacks& callbacks);
  std::optional<bool> Check(const ImageResult& image);

 private:
  const std::shared_ptr<const DiffusionModel> model_;
  std::atomic_bool busy_{false};
};

}  // namespace Generators::Diffusion
