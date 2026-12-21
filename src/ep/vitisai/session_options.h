// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "generator/generators.h"

namespace Generators::VitisAIExecutionProvider {

DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool disable_graph_capture = false);

// RyzenAI mode: the first enable_rmm provider option, which is the value the EP gets, is "1" or "true". Only these
// sessions use the VitisAI device; other Vitis AI sessions use the CPU device.
bool IsRyzenAIMode(const Config::ProviderOptions& provider_options);
// The same check on the session's first VitisAI provider options, the ones its EP is appended with (false if none).
bool IsRyzenAIMode(const Config::SessionOptions& session_options);
// The device AppendExecutionProvider gives a session with these options: the VitisAI device in RyzenAI mode on a
// registered Vitis AI NPU, otherwise nullptr (the CPU device).
DeviceInterface* ResolveDevice(const Config::SessionOptions& session_options);

}  // namespace Generators::VitisAIExecutionProvider
