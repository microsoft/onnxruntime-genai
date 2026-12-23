// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "generator/generators.h"

#include <functional>
#include <memory>
#include <vector>

namespace Generators::VitisAIExecutionProvider {

// In RyzenAI mode on a registered Vitis AI NPU, adds to provider_lifetimes a handle that keeps the EP library in use
// until the sessions these options create are destroyed (see VitisAIInterface::SetupProvider), and returns the VitisAI
// device, except for a decoder pipeline, which keeps the CPU device.
DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool disable_graph_capture,
                                         std::vector<std::shared_ptr<void>>& provider_lifetimes);

// The unregister hook for the Vitis AI EP's library ("VitisAIExecutionProvider"): releases what the VitisAI device keeps
// from it, then calls unregister, or throws while RyzenAI-mode sessions or their tensors use it (see
// VitisAIInterface::UnregisterLibrary).
void UnregisterExecutionProviderLibrary(const std::function<void()>& unregister);

// RyzenAI mode: the first enable_rmm provider option, which is the value the EP gets, is "1" or "true". Only these
// sessions, outside a decoder pipeline, use the VitisAI device; other Vitis AI sessions use the CPU device.
bool IsRyzenAIMode(const Config::ProviderOptions& provider_options);
// The same check on the session's first VitisAI provider options, the ones its EP is appended with (false if none).
bool IsRyzenAIMode(const Config::SessionOptions& session_options);
// The device AppendExecutionProvider gives a session with these options in a model that is not a decoder pipeline: the
// VitisAI device in RyzenAI mode on a registered Vitis AI NPU, otherwise nullptr (the CPU device). Like a load, it first
// registers the EP library if no Vitis AI NPU is registered and genai finds the library
// (VitisAIInterface::HasNpuDevices).
DeviceInterface* ResolveDevice(const Config::SessionOptions& session_options);

}  // namespace Generators::VitisAIExecutionProvider
