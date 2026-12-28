// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <tuple>

#include "models/onnxruntime_api.h"
#include "ep/amdgpu/native_sampling_abi.h"

namespace Generators {
struct Config;
struct DeviceInterface;
}

namespace Generators::AMDGPU {

inline constexpr char kArgMaxMaskInput[] = "__oga_argmax_mask_eos";
inline constexpr char kArgMaxTokenOutput[] = "__oga_argmax_token";
inline constexpr char kArgMaxScoreOutput[] = "__oga_argmax_score";
inline constexpr char kArgMaxDeviceTokenOutput[] = "__oga_argmax_device_token";

// Sampled selection is automatic for eligible HIP decoders and search options.
bool IsTokenSelectionEnabled(bool sampled);
using ExchangeNativeSampling = HipEpNativeSamplingV1* (*)(HipEpNativeSamplingV1*);
ExchangeNativeSampling GetNativeSamplingExchange();

// Prepare the model's configured sampler while loading the decoder so
// compiling its small reduction session does not interrupt token streaming.
void PrepareDefaultSampling(DeviceInterface& device, const Config& config, const OrtSession& session);

// Adds a greedy selection tail to a decoder that already returns its last logits row.
std::unique_ptr<OrtSession> CreateDecoderWithArgMax(OrtEnv& env, const ORTCHAR_T* path,
                                                    const OrtSessionOptions& options, const char* logits_name,
                                                    int vocab_size, std::span<const int32_t> eos_ids);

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
