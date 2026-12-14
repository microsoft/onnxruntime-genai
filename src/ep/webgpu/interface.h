// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "models/onnxruntime_api.h"
#include "span.h"

namespace Generators {

struct DeviceInterface;
struct Search;

struct WebGPUGreedyBlockRawStep {
  OrtValue* logits{};
  ONNXTensorElementDataType logits_type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  OrtValue* next_input_ids{};
  ONNXTensorElementDataType input_ids_type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
};

// Creates a fresh WebGPU DeviceInterface instance. Ownership is taken by OrtGlobals.
std::unique_ptr<DeviceInterface> CreateWebGPUInterface();

bool IsWebGPUGreedySelectionEnabled(const DeviceInterface& device);
bool TrySetWebGPUGreedyLogits(Search& search, DeviceSpan<float> logits);
bool SupportsWebGPUGreedyBlock(const Search& search);
DeviceSpan<float> GetWebGPUGreedyLogits(const Search& search);
std::span<const int32_t> SelectWebGPUGreedyBlock(
    Search& search, int count, const std::function<WebGPUGreedyBlockRawStep(int)>& run_step);

}  // namespace Generators