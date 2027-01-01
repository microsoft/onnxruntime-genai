// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "generator/generators.h"

namespace Generators::WebGPUExecutionProvider {

// The initialization session and its helper graphs must target the same device.
void EnsureAllocator(DeviceInterface& device, const Config& config);
void AppendHelperProvider(OrtSessionOptions& options);

DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool disable_graph_capture = false);

}  // namespace Generators::WebGPUExecutionProvider
