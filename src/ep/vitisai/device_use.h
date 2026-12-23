// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "generator/generators.h"

namespace Generators {

// Counts its owner (a Model or a ComponentSession) on the VitisAI device while the owner has, or is creating, a session
// that runs the Vitis AI EP in RyzenAI mode, so the device keeps its RMM allocator and refuses to unregister the EP
// library meanwhile (VitisAIInterface::UnregisterLibrary). Declare it before the owner's sessions, so it is released
// after them, including when the owner's construction fails.
struct VitisAIDeviceUse {
  VitisAIDeviceUse() = default;
  VitisAIDeviceUse(const VitisAIDeviceUse&) = delete;
  VitisAIDeviceUse& operator=(const VitisAIDeviceUse&) = delete;
  ~VitisAIDeviceUse();

  // Counts the owner once if these session options run the Vitis AI EP in RyzenAI mode. Call it before their providers
  // are set up, so a session still being created is counted.
  void AddIfRyzenAIMode(const Config::SessionOptions& session_options);

 private:
  DeviceInterface* device_{};  // The VitisAI device, once counted.
};

}  // namespace Generators
