// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <functional>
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

  // Counts the owners of sessions in RyzenAI mode, including sessions still being created (VitisAIDeviceUse).
  virtual void AddUser() = 0;
  virtual void RemoveUser() = 0;

  // Unregisters the EP library registered under this name by calling unregister. For the Vitis AI EP's library, first
  // releases the RMM allocator and its session, as ONNX Runtime requires every session on a library to be gone (the
  // next RyzenAI-mode session makes them again), or throws, leaving the library registered, while a session in RyzenAI
  // mode or a tensor in their memory is alive. All under the lock that setting up a RyzenAI-mode session takes, so none
  // is set up while the library goes.
  virtual void UnregisterLibrary(std::string_view registration_name, const std::function<void()>& unregister) = 0;
};

// Creates a fresh Vitis AI DeviceInterface instance. Ownership is taken by OrtGlobals.
// `env` is the OrtGlobals env this interface belongs to (created before the interface and
// destroyed after it, per the reverse-order teardown).
std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env);

}  // namespace Generators
