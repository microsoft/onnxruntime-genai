// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <functional>
#include <memory>
#include <string>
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
  // the RMM allocator. Returns a handle that keeps the EP library in use (UnregisterLibrary refuses) until it is
  // released: the owner of these options keeps it until they and their sessions are destroyed. Returns null, appending
  // nothing, if no Vitis AI NPU device is registered.
  virtual std::shared_ptr<void> SetupProvider(OrtSessionOptions&, const Config::ProviderOptions&) = 0;

  // Unregisters the Vitis AI EP's library, registered as "VitisAIExecutionProvider", by calling unregister. First
  // releases the RMM allocator and its session, as ONNX Runtime requires every session on a library to be gone (the
  // next RyzenAI-mode session makes them again), or throws, leaving the library registered, while a handle from
  // SetupProvider or a tensor in the RMM memory is alive. All under the lock SetupProvider takes, so no session is set
  // up while the library goes.
  virtual void UnregisterLibrary(const std::function<void()>& unregister) = 0;
};

// Creates a fresh Vitis AI DeviceInterface instance. Ownership is taken by OrtGlobals.
// `env` is the OrtGlobals env this interface belongs to (created before the interface and
// destroyed after it, per the reverse-order teardown).
std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env);

}  // namespace Generators
