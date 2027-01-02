// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

#include "models/onnxruntime_api.h"

namespace Generators::AMDGPU {

// Tiny ORT graphs on the selected HIP EP. Only the reduction outputs cross to
// CPU memory. k == 0 identifies ArgMax, and positive k identifies TopK.
class LogitReductions {
 public:
  void Clear();
  bool Prepare(const OrtValue& row, int vocab_size, int k);
  bool Run(const OrtValue& row, int vocab_size, int k, int32_t* ids, float* scores);

 private:
  using Key = std::tuple<ONNXTensorElementDataType, int, int>;
  struct Reduction {
    std::unique_ptr<OrtSession> session;
    std::array<std::unique_ptr<OrtValue>, 3> outputs;
  };
  const OrtEpDevice* GetDevice(const OrtMemoryInfo& memory);
  const OrtEpDevice* device_{};
  std::mutex mutex_;
  std::map<Key, Reduction> sessions_;
};

}  // namespace Generators::AMDGPU
