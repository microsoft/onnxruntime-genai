// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#include "ep/amdgpu/logit_reductions.h"
#include "generator/generators.h"
#include "models/utils.h"

namespace Generators::AMDGPU {
namespace {

constexpr int kMaxCandidates = 81;  // top-64, 16 masked EOS IDs, and one cutoff candidate

std::unique_ptr<OrtValueInfo> MakeValueInfo(const char* name, ONNXTensorElementDataType type,
                                            const std::array<int64_t, 2>& shape) {
  auto info = OrtTensorTypeAndShapeInfo::Create();
  info->SetElementType(type);
  info->SetDimensions(shape.data(), shape.size());
  return OrtValueInfo::Create(name, info.get());
}

void AddNode(OrtGraph& graph, const char* op, const char* name,
             std::initializer_list<const char*> inputs, std::initializer_list<const char*> outputs,
             std::initializer_list<std::pair<const char*, int64_t>> attributes = {}) {
  std::vector<std::unique_ptr<OrtOpAttr>> owned_attributes;
  std::vector<OrtOpAttr*> attribute_ptrs;
  for (const auto& [key, value] : attributes) {
    owned_attributes.push_back(OrtOpAttr::Create(key, &value, 1, ORT_OP_ATTR_INT));
    attribute_ptrs.push_back(owned_attributes.back().get());
  }
  std::vector<const char*> input_names(inputs), output_names(outputs);
  auto node = OrtNode::Create(op, "", name, input_names.data(), input_names.size(), output_names.data(), output_names.size(),
                              attribute_ptrs.data(), attribute_ptrs.size());
  graph.AddNode(node.get());
  node.release();
  for (auto& attr : owned_attributes)
    attr.release();
}

std::unique_ptr<OrtSession> CreateReductionSession(const OrtEpDevice& device,
                                                   ONNXTensorElementDataType type, int vocab_size, int k) {
  auto graph = OrtGraph::Create();
  auto input = MakeValueInfo("logits", type, {1, vocab_size});
  auto* input_ptr = input.get();
  graph->SetInputs(&input_ptr, 1);
  input.release();

  const std::array<int64_t, 2> shape{1, k > 0 ? k : 1};
  auto ids = MakeValueInfo("ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, shape);
  auto scores = MakeValueInfo("scores", type, shape);
  auto has_nan = k > 0 ? MakeValueInfo("has_nan", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1, 1}) : nullptr;
  OrtValueInfo* outputs[]{ids.get(), scores.get(), has_nan.get()};
  graph->SetOutputs(outputs, k > 0 ? 3 : 2);
  ids.release();
  scores.release();
  has_nan.release();

  if (k > 0) {
    auto count = OrtValue::CreateTensor<int64_t>(Ort::Allocator::GetWithDefaultOptions(), std::array<int64_t, 1>{1});
    count->GetTensorMutableData<int64_t>()[0] = k;
    Ort::ThrowOnError(Ort::GetModelEditorApi().AddInitializerToGraph(graph.get(), "count", count.get(), false));
    count.release();
    AddNode(*graph, "TopK", "top_k", {"logits", "count"}, {"scores", "ids"}, {{"axis", 1}, {"largest", 1}, {"sorted", 1}});
    // A NaN outside the returned candidates can also change CPU partial_sort.
    AddNode(*graph, "IsNaN", "is_nan", {"logits"}, {"nan_mask"});
    AddNode(*graph, "Cast", "cast_nan_mask", {"nan_mask"}, {"nan_int"}, {{"to", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32}});
    AddNode(*graph, "ReduceMax", "any_nan", {"nan_int"}, {"has_nan"}, {{"keepdims", 1}});
  } else {
    AddNode(*graph, "ArgMax", "arg_max", {"logits"}, {"ids"}, {{"axis", 1}, {"keepdims", 1}, {"select_last_index", 0}});
    // HIP ArgMax orders NaNs before numbers. Check the winning logit so GenAI
    // can defer to its CPU semantics for non-finite rows.
    AddNode(*graph, "GatherElements", "gather_score", {"logits", "ids"}, {"scores"}, {{"axis", 1}});
  }

  const char* domain = "";
  const int opset = 21;
  auto model = OrtModel::Create(&domain, &opset, 1);
  model->AddGraph(graph.get());
  graph.release();

  auto options = OrtSessionOptions::Create();
  options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  options->AddConfigEntry("ep.directml.enable_graph_capture", "0");
  options->AddConfigEntry("ep.migraphx.hip_graph_enable", "0");
  options->AppendExecutionProvider_V2(GetOrtEnv(), std::vector<const OrtEpDevice*>{&device},
                                      {{"profile", "hip"}});
  OrtSession* raw = nullptr;
  Ort::ThrowOnError(Ort::GetModelEditorApi().CreateSessionFromModel(&GetOrtEnv(), model.get(), options.get(), &raw));
  std::unique_ptr<OrtSession> session(raw);
  const OrtEpDevice* input_device = nullptr;
  Ort::ThrowOnError(Ort::api->SessionGetEpDeviceForInputs(session.get(), &input_device, 1));
  if (input_device != &device)
    return nullptr;
  return session;
}

bool SupportsReduction(ONNXTensorElementDataType type, int vocab_size, int k) {
  return (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 || type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) &&
         vocab_size > 0 && k >= 0 && k <= vocab_size && k <= kMaxCandidates;
}

}  // namespace

void LogitReductions::SetDevice(const OrtEpDevice* device) {
  std::lock_guard lock(mutex_);
  if (device_ != device) {
    sessions_.clear();
    device_ = device;
  }
}

bool LogitReductions::Prepare(ONNXTensorElementDataType type, int vocab_size, int k) {
  std::lock_guard lock(mutex_);
  if (!device_ || !SupportsReduction(type, vocab_size, k))
    return false;
  auto [entry, inserted] = sessions_.try_emplace(Key{type, vocab_size, k});
  if (inserted) {
    try {
      entry->second = CreateReductionSession(*device_, type, vocab_size, k);
    } catch (const Ort::Exception& error) {
      // Older HIP EP packages can reject individual ONNX ops. Cache that
      // result for this shape and leave selection to GenAI.
      const char* diagnostics = std::getenv("ORTGENAI_AMDGPU_TOKEN_SELECTION_DIAGNOSTICS");
      if (diagnostics && std::string_view(diagnostics) == "1")
        std::fprintf(stderr, "AMDGPU logit reduction session unavailable: %s\n", error.what());
      return false;
    }
  }
  return entry->second != nullptr;
}

bool LogitReductions::Run(const OrtMemoryInfo& logits_memory, const void* logits,
                          ONNXTensorElementDataType type, int num_rows, int vocab_size, int k,
                          int32_t* ids, float* scores) {
  if (num_rows != 1 || !logits || !ids || (k > 0 && !scores) || !SupportsReduction(type, vocab_size, k))
    return false;
  std::lock_guard lock(mutex_);
  auto entry = sessions_.find(Key{type, vocab_size, k});
  if (entry == sessions_.end() || !entry->second)
    return false;

  const size_t count = k > 0 ? static_cast<size_t>(k) : 1;
  const std::array<int64_t, 2> shape{1, static_cast<int64_t>(count)};
  const bool half = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  std::array<int64_t, kMaxCandidates> indices{};
  std::array<uint16_t, kMaxCandidates> scores16{};
  std::array<float, kMaxCandidates> scores32{};
  int32_t has_nan = 0;
  auto cpu = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto input = OrtValue::CreateTensor(logits_memory, const_cast<void*>(logits),
                                      static_cast<size_t>(vocab_size) * Ort::SizeOf(type), std::array<int64_t, 2>{1, vocab_size}, type);
  auto output_ids = OrtValue::CreateTensor<int64_t>(*cpu, {indices.data(), count}, shape);
  auto output_scores = OrtValue::CreateTensor(*cpu, half ? static_cast<void*>(scores16.data()) : static_cast<void*>(scores32.data()),
                                              count * Ort::SizeOf(type), shape, type);
  auto output_has_nan = OrtValue::CreateTensor<int32_t>(*cpu, {&has_nan, 1}, std::array<int64_t, 2>{1, 1});
  const char* input_names[]{"logits"};
  const OrtValue* inputs[]{input.get()};
  const char* output_names[]{"ids", "scores", "has_nan"};
  OrtValue* outputs[]{output_ids.get(), output_scores.get(), output_has_nan.get()};
  entry->second->Run(nullptr, input_names, inputs, 1, output_names, outputs, k > 0 ? 3 : 2);
  if (has_nan)
    return false;
  if (half)
    ConvertFloat16ToFloat32(scores16.data(), scores32.data(), count);
  for (size_t i = 0; i < count; ++i) {
    if (!std::isfinite(scores32[i]) || indices[i] < 0 || indices[i] >= vocab_size)
      return false;
    ids[i] = static_cast<int32_t>(indices[i]);
    if (scores)
      scores[i] = scores32[i];
  }
  return true;
}

}  // namespace Generators::AMDGPU
