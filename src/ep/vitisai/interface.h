// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Generators {

// Vitis AI EP in RyzenAI mode (provider option enable_rmm=1). Memory is the EP's NPU memory, which the EP backs with
// RMM for such sessions; it is host/cpu accessible.
struct VitisAIInterface : DeviceInterface {
  using ProviderOptions = std::vector<std::pair<std::string, std::string>>;

  // Must match the memory info the Vitis AI EP registers for its NPU device; ORT finds the allocator by device.
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    OrtMemoryInfo* p = nullptr;
    Ort::ThrowOnError(Ort::api->CreateMemoryInfo_V2("VitisAINpuAllocator", OrtMemoryInfoDeviceType_NPU,
                                                    /*vendor_id*/ 0x1022, /*device_id*/ 0,
                                                    OrtDeviceMemoryType_HOST_ACCESSIBLE, /*alignment*/ 4096,
                                                    OrtDeviceAllocator, &p));
    return std::unique_ptr<OrtMemoryInfo>{p};
  }

  std::string GetExecutionProviderName() const override { return "VitisAI"; }

  virtual void SetupProvider(OrtSessionOptions&, const ProviderOptions&) = 0;
};

// Creates a fresh Vitis AI DeviceInterface instance. Ownership is taken by OrtGlobals.
// `env` is the OrtGlobals env this interface belongs to (created before the interface and
// destroyed after it, per the reverse-order teardown).
std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env);

}  // namespace Generators
