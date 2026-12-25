// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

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
  void SetDevice(const OrtEpDevice* device);
  bool Prepare(ONNXTensorElementDataType type, int vocab_size, int k);
  bool Run(const OrtMemoryInfo& logits_memory, const void* logits, ONNXTensorElementDataType type,
           int num_rows, int vocab_size, int k, int32_t* ids, float* scores);

 private:
  using Key = std::tuple<ONNXTensorElementDataType, int, int>;
  const OrtEpDevice* device_{};
  std::mutex mutex_;
  std::map<Key, std::unique_ptr<OrtSession>> sessions_;
};

}  // namespace Generators::AMDGPU
