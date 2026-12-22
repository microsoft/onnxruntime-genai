// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Generators {

// Vitis AI EP in RyzenAI mode (provider option enable_rmm=1). Memory is the EP's NPU memory, which the EP backs with
// RMM for such sessions; it is host/cpu accessible.
struct VitisAIInterface : DeviceInterface {
  std::string GetExecutionProviderName() const override { return "VitisAI"; }

  // True if a Vitis AI NPU device is registered, after registering the EP library if genai finds it.
  virtual bool HasNpuDevices() = 0;

  // Appends the Vitis AI EP in RyzenAI mode on the NPUs these provider options select; the first such session makes
  // the RMM allocator. Returns false, appending nothing, if no Vitis AI NPU device is registered.
  virtual bool SetupProvider(OrtSessionOptions&, const Config::ProviderOptions&) = 0;

  // Counts the models on this device. Model's constructor adds one as its last step, so a failed load adds none, and
  // its destructor removes it.
  virtual void AddModel() = 0;
  virtual void RemoveModel() = 0;

  // Called before the EP library registered under this name is unregistered. If the RMM allocator and its session come
  // from that library, releases them: ONNX Runtime requires every session on a library to be gone first, and the next
  // RyzenAI-mode session makes them again. Throws, releasing nothing, while a model on this device or a tensor in their
  // memory is alive.
  virtual void PrepareToUnregister(std::string_view registration_name) = 0;
};

// Creates a fresh Vitis AI DeviceInterface instance. Ownership is taken by OrtGlobals.
// `env` is the OrtGlobals env this interface belongs to (created before the interface and
// destroyed after it, per the reverse-order teardown).
std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env);

}  // namespace Generators
