// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "generator/generators.h"

namespace Generators::VitisAIExecutionProvider {

DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool disable_graph_capture = false);

// RyzenAI mode: the provider option enable_rmm is "1" or "true". Only these sessions use the VitisAI device;
// other Vitis AI sessions use the CPU device.
bool IsRyzenAIMode(const Config::ProviderOptions& provider_options);
// The same check on a session's VitisAI provider options (false if it has none).
bool IsRyzenAIMode(const Config::SessionOptions& session_options);

}  // namespace Generators::VitisAIExecutionProvider
