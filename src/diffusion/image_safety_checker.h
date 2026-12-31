// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "image_generation.h"
#include <memory>

struct OrtSession;

namespace Generators::Diffusion {

class ImageSafetyChecker {
 public:
  static std::unique_ptr<ImageSafetyChecker> Create(std::unique_ptr<OrtSession> session);
  ~ImageSafetyChecker();

  bool IsFlagged(const ImageResult& image) const;

 private:
  explicit ImageSafetyChecker(std::unique_ptr<OrtSession> session);
  std::unique_ptr<OrtSession> session_;
};

}  // namespace Generators::Diffusion
