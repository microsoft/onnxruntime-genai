// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

#include "ep/amdgpu/logit_reductions.h"
#include "generator/generators.h"
#include "ep/amdgpu/interface.h"
#include "models/env_utils.h"
#include "models/session_options.h"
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
  OrtNode* raw_node = nullptr;
  auto* status = Ort::GetModelEditorApi().CreateNode(op, "", name,
                                                     input_names.data(), input_names.size(),
                                                     output_names.data(), output_names.size(),
                                                     attribute_ptrs.data(), attribute_ptrs.size(), &raw_node);
  // CreateNode clears each attribute slot as it consumes ownership, including
  // when it fails after consuming some attributes.
  for (size_t i = 0; i < attribute_ptrs.size(); ++i) {
    if (!attribute_ptrs[i])
      owned_attributes[i].release();
  }
  Ort::ThrowOnError(status);
  std::unique_ptr<OrtNode> node(raw_node);
  graph.AddNode(node.get());
  node.release();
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

ONNXTensorElementDataType GetRowType(const OrtValue& row, int vocab_size) {
  if (!row.IsTensor() || row.GetTensorMemoryInfo().GetDeviceType() != OrtMemoryInfoDeviceType_GPU)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  const auto info = row.GetTensorTypeAndShapeInfo();
  const auto shape = info->GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[1] != 1 || shape[2] != vocab_size)
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  return info->GetElementType();
}

bool MatchesMemory(const OrtEpDevice& device, const OrtMemoryInfo& memory) {
  const auto* info = device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  return info && info->GetDeviceType() == memory.GetDeviceType() &&
         info->GetDeviceId() == memory.GetDeviceId() &&
         info->GetMemoryType() == memory.GetMemoryType() &&
         info->GetAllocatorName() == memory.GetAllocatorName();
}

void LogReductionError(const char* action, const Ort::Exception& error) {
  if (GetEnv("ORTGENAI_AMDGPU_TOKEN_SELECTION_DIAGNOSTICS", 1) == "1")
    std::fprintf(stderr, "AMDGPU logit reduction %s: %s\n", action, error.what());
}

}  // namespace

bool IsTokenSelectionEnabled(bool sampled) {
  const auto option = GetEnv("ORTGENAI_ENABLE_AMDGPU_TOKEN_SELECTION", 1);
  return option && (*option == "1" || (option->empty() && sampled));
}

ExchangeNativeSampling GetNativeSamplingExchange() {
#if defined(_WIN32) && defined(_MSC_VER)
  if (const auto module = GetModuleHandleW(L"hipgpu.dll")) {
    using GetSamplingExchange = ExchangeNativeSampling (*)();
    const auto get_exchange = reinterpret_cast<GetSamplingExchange>(
        GetProcAddress(module, "HipEpGetNativeSamplingV1"));
    return get_exchange ? get_exchange() : nullptr;
  }
#endif
  return nullptr;
}

void PrepareDefaultSampling(DeviceInterface& device, const Config& config, const OrtSession& session) {
  const auto& search = config.search;
  const auto& model = config.model;
  if (!search.do_sample || !IsTokenSelectionEnabled(true) || search.top_k < 2 || search.top_k > 64 ||
      model.eos_token_id.size() > 16 || search.batch_size != 1 || search.num_beams != 1 ||
      search.repetition_penalty != 1.0f || search.no_repeat_ngram_size != 0)
    return;
  const auto& providers = model.decoder.session_options.provider_options;
  const bool hip_profile = std::ranges::any_of(providers, [](const auto& provider) {
    return provider.name == "AMDGPU" &&
           std::ranges::find(provider.options, std::pair<std::string, std::string>{"profile", "hip"}) != provider.options.end();
  });
  if (!hip_profile)
    return;

  try {
    const auto outputs = session.GetOutputNames();
    const auto logits = std::ranges::find(outputs, model.decoder.outputs.logits);
    if (logits == outputs.end())
      return;
    const auto info = session.GetOutputTypeInfo(static_cast<size_t>(logits - outputs.begin()));
    const auto type = info->GetTensorTypeAndShapeInfo().GetElementType();
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 &&
        GetEnv("ORTGENAI_ENABLE_AMDGPU_TOKEN_SELECTION", 1) == "" && GetNativeSamplingExchange())
      return;
    const int candidates = search.top_k + static_cast<int>(model.eos_token_id.size()) + 1;
    if (!SupportsReduction(type, model.vocab_size, candidates))
      return;
    auto row = OrtValue::CreateTensor(device.GetAllocator(), std::array<int64_t, 3>{1, 1, model.vocab_size}, type);
    PrepareAMDGPUFullRowReduction(device, *row, model.vocab_size, candidates);
  } catch (const Ort::Exception& error) {
    LogReductionError("preparation failed", error);
  }
}

std::unique_ptr<OrtSession> CreateDecoderWithArgMax(OrtEnv& env, const ORTCHAR_T* path,
                                                    const OrtSessionOptions& options, const char* logits_name,
                                                    int vocab_size, std::span<const int32_t> eos_ids) {
  const auto& editor = Ort::GetModelEditorApi();
  const bool enable_handoff = GetEnv("ORTGENAI_ENABLE_AMDGPU_TOKEN_HANDOFF", 1) == "1";
  auto gpu_options = options.Clone();
  gpu_options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  const bool report = GetEnv("ORTGENAI_AMDGPU_TOKEN_SELECTION_DIAGNOSTICS", 1) == "1";
  if (report)
    gpu_options->AddConfigEntry("session.record_ep_graph_assignment_info", "1");
  OrtSession* raw = nullptr;
  Ort::ThrowOnError(editor.CreateModelEditorSession(&env, path, gpu_options.get(), &raw));
  std::unique_ptr<OrtSession> session(raw);
  int opset = 0;
  Ort::ThrowOnError(editor.SessionGetOpsetForDomain(session.get(), "", &opset));
  if (opset < 13 || vocab_size <= 0)
    throw std::runtime_error("in-graph ArgMax requires opset 13 and a nonempty vocabulary");

  const auto input_names = session->GetInputNames();
  const auto output_names = session->GetOutputNames();
  const auto logits = std::find(output_names.begin(), output_names.end(), logits_name);
  if (logits == output_names.end())
    throw std::runtime_error("decoder logits output was not found");
  const auto index = static_cast<size_t>(logits - output_names.begin());
  const auto logits_info = session->GetOutputTypeInfo(index);
  const auto& logits_tensor = logits_info->GetTensorTypeAndShapeInfo();
  const auto shape = logits_tensor.GetShape();
  const auto type = logits_tensor.GetElementType();
  if (shape.size() != 3 || shape[1] != 1 || shape[2] != vocab_size || !SupportsReduction(type, vocab_size, 0))
    throw std::runtime_error("in-graph ArgMax requires FP16 or FP32 logits with an exported last-token row");

  auto graph = OrtGraph::Create();
  std::vector<std::unique_ptr<OrtValueInfo>> inputs, outputs;
  auto append = [&](auto& list, const char* name, const OrtTypeInfo& info) {
    OrtValueInfo* value = nullptr;
    Ort::ThrowOnError(editor.CreateValueInfo(name, &info, &value));
    list.emplace_back(value);
  };
  auto append_tensor = [](auto& list, const char* name, auto element_type, std::span<const int64_t> dims) {
    auto info = OrtTensorTypeAndShapeInfo::Create();
    info->SetElementType(element_type);
    info->SetDimensions(dims.data(), dims.size());
    list.push_back(OrtValueInfo::Create(name, info.get()));
  };
  for (size_t i = 0; i < input_names.size(); ++i)
    append(inputs, input_names[i].c_str(), *session->GetInputTypeInfo(i));
  for (size_t i = 0; i < output_names.size(); ++i)
    append(outputs, output_names[i].c_str(), *session->GetOutputTypeInfo(i));
  const std::array<int64_t, 1> flag_shape{1};
  const std::array<int64_t, 3> result_shape{shape[0], 1, 1};
  append_tensor(inputs, kArgMaxMaskInput, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, flag_shape);
  append_tensor(outputs, kArgMaxTokenOutput, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, result_shape);
  append_tensor(outputs, kArgMaxScoreOutput, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, result_shape);
  if (enable_handoff)
    append_tensor(outputs, kArgMaxDeviceTokenOutput, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::array<int64_t, 2>{shape[0], 1});
  auto set_values = [&](auto setter, auto& owned_values) {
    std::vector<OrtValueInfo*> values;
    for (auto& value : owned_values)
      values.push_back(value.get());
    (graph.get()->*setter)(values.data(), values.size());
    for (auto& value : owned_values)
      value.release();
  };
  set_values(&OrtGraph::SetInputs, inputs);
  set_values(&OrtGraph::SetOutputs, outputs);

  auto& allocator = Ort::Allocator::GetWithDefaultOptions();
  auto eos = OrtValue::CreateTensor<bool>(allocator, std::array<int64_t, 1>{vocab_size});
  auto* eos_vec = eos->GetTensorMutableData<bool>();
  std::fill_n(eos_vec, vocab_size, false);
  for (int32_t id : eos_ids) {
    if (id >= 0 && id < vocab_size)
      eos_vec[id] = true;
  }
  auto lowest = OrtValue::CreateTensor<float>(allocator, flag_shape);
  *lowest->GetTensorMutableData<float>() = std::numeric_limits<float>::lowest();
  Ort::ThrowOnError(editor.AddInitializerToGraph(graph.get(), "__oga_argmax_eos", eos.get(), false));
  eos.release();
  Ort::ThrowOnError(editor.AddInitializerToGraph(graph.get(), "__oga_argmax_lowest", lowest.get(), false));
  lowest.release();

  // Match CPU search: FP32 scores, lowest float for masked EOS and first index on ties.
  const char* scores = logits_name;
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    scores = "__oga_argmax_logits_fp32";
    AddNode(*graph, "Cast", "__oga_argmax_promote", {logits_name}, {scores}, {{"to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}});
  }
  AddNode(*graph, "And", "__oga_argmax_check_eos", {kArgMaxMaskInput, "__oga_argmax_eos"}, {"__oga_argmax_mask"});
  AddNode(*graph, "Where", "__oga_argmax_apply_mask", {"__oga_argmax_mask", "__oga_argmax_lowest", scores}, {"__oga_argmax_scores"});
  AddNode(*graph, "ArgMax", "__oga_argmax_reduce", {"__oga_argmax_scores"}, {kArgMaxTokenOutput},
          {{"axis", 2}, {"keepdims", 1}, {"select_last_index", 0}});
  // HIP ArgMax's NaN ordering differs from CPU search. Read the winning score
  // so GenAI can fall back on non-finite rows without another full scan.
  AddNode(*graph, "GatherElements", "__oga_argmax_winner", {"__oga_argmax_scores", kArgMaxTokenOutput}, {kArgMaxScoreOutput}, {{"axis", 2}});
  if (enable_handoff) {
    // Expose the same token in the rank-2 input_ids shape. Bind this output
    // to GPU memory and retain the existing scalar for host search accounting.
    auto axis = OrtValue::CreateTensor<int64_t>(allocator, flag_shape);
    *axis->GetTensorMutableData<int64_t>() = 2;
    Ort::ThrowOnError(editor.AddInitializerToGraph(graph.get(), "__oga_argmax_handoff_axis", axis.get(), false));
    axis.release();
    AddNode(*graph, "Squeeze", "__oga_argmax_handoff", {kArgMaxTokenOutput, "__oga_argmax_handoff_axis"}, {kArgMaxDeviceTokenOutput});
  }
  const char* domain = "";
  auto model = OrtModel::Create(&domain, &opset, 1);
  model->AddGraph(graph.get());
  graph.release();
  Ort::ThrowOnError(editor.ApplyModelToModelEditorSession(session.get(), model.get()));
  Ort::ThrowOnError(editor.FinalizeModelEditorSession(session.get(), gpu_options.get(), nullptr));

  const auto names = session->GetOutputNames();
  if (std::find(names.begin(), names.end(), kArgMaxTokenOutput) == names.end() ||
      std::find(names.begin(), names.end(), kArgMaxScoreOutput) == names.end() ||
      (enable_handoff && std::find(names.begin(), names.end(), kArgMaxDeviceTokenOutput) == names.end()))
    throw std::runtime_error("the model editor did not expose the in-graph ArgMax outputs");
  if (report) {
    // Inspect the operators themselves. The output-device API can describe a
    // host-visible decoder output independently of the operator's placement.
    const OrtEpAssignedSubgraph* const* groups = nullptr;
    size_t group_count = 0;
    Ort::ThrowOnError(Ort::api->Session_GetEpGraphAssignmentInfo(session.get(), &groups, &group_count));
    for (size_t i = 0; i < group_count; ++i) {
      const OrtEpAssignedNode* const* nodes = nullptr;
      size_t node_count = 0;
      Ort::ThrowOnError(Ort::api->EpAssignedSubgraph_GetNodes(groups[i], &nodes, &node_count));
      for (size_t j = 0; j < node_count; ++j) {
        const char* name = nullptr;
        Ort::ThrowOnError(Ort::api->EpAssignedNode_GetName(nodes[j], &name));
        if (std::string_view(name).starts_with("__oga_argmax_")) {
          const char* ep = nullptr;
          Ort::ThrowOnError(Ort::api->EpAssignedSubgraph_GetEpName(groups[i], &ep));
          std::fprintf(stderr, "AMDGPU decoder ArgMax operator %s assigned to %s\n", name, ep);
        }
      }
    }
  }
  return session;
}

void LogitReductions::Clear() {
  std::lock_guard lock(mutex_);
  sessions_.clear();
  device_ = nullptr;
}

const OrtEpDevice* LogitReductions::GetDevice(const OrtMemoryInfo& memory) {
  if (device_)
    return MatchesMemory(*device_, memory) ? device_ : nullptr;

  const OrtEpDevice* candidate = nullptr;
  for (const auto* device : FindRegisteredEpDevices(kAMDGPUExecutionProviderName)) {
    if (!MatchesMemory(*device, memory))
      continue;
    if (candidate)
      return nullptr;
    candidate = device;
  }
  return device_ = candidate;
}

bool LogitReductions::Prepare(const OrtValue& row, int vocab_size, int k) {
  std::lock_guard lock(mutex_);
  const auto type = GetRowType(row, vocab_size);
  if (!SupportsReduction(type, vocab_size, k))
    return false;
  const auto* device = GetDevice(row.GetTensorMemoryInfo());
  if (!device)
    return false;
  auto [entry, inserted] = sessions_.try_emplace(Key{type, vocab_size, k});
  if (inserted) {
    try {
      auto session = CreateReductionSession(*device, type, vocab_size, k);
      if (!session)
        return false;
      // Host-accessible fetches let HIP write results to mapped memory and
      // avoid the per-output staging for ordinary CPU memory.
      Ort::Allocator* allocator = nullptr;
      if (const auto* pinned = device->GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE)) {
        try {
          allocator = GetOrtEnv().GetSharedAllocator(*pinned);
        } catch (const Ort::Exception& error) {
          LogReductionError("pinned allocator unavailable", error);
        }
      }
      if (!allocator)
        allocator = &Ort::Allocator::GetWithDefaultOptions();
      const std::array<int64_t, 2> shape{1, k > 0 ? k : 1};
      auto& outputs = entry->second.outputs;
      outputs[0] = OrtValue::CreateTensor<int64_t>(*allocator, shape);
      outputs[1] = OrtValue::CreateTensor(*allocator, shape, type);
      if (k > 0)
        outputs[2] = OrtValue::CreateTensor<int32_t>(*allocator, std::array<int64_t, 2>{1, 1});
      entry->second.session = std::move(session);
    } catch (const Ort::Exception& error) {
      // Cache unsupported sessions and leave selection to GenAI.
      entry->second = {};
      LogReductionError("session unavailable", error);
      return false;
    }
  }
  return entry->second.session != nullptr;
}

bool LogitReductions::Run(const OrtValue& row, int vocab_size, int k, int32_t* ids, float* scores) {
  if (!ids || (k > 0 && !scores))
    return false;
  std::lock_guard lock(mutex_);
  const auto type = GetRowType(row, vocab_size);
  if (!SupportsReduction(type, vocab_size, k))
    return false;
  const auto& memory = row.GetTensorMemoryInfo();
  if (!device_ || !MatchesMemory(*device_, memory))
    return false;
  auto entry = sessions_.find(Key{type, vocab_size, k});
  if (entry == sessions_.end() || !entry->second.session)
    return false;

  const size_t count = k > 0 ? static_cast<size_t>(k) : 1;
  const bool half = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  auto input = OrtValue::CreateTensor(memory, const_cast<void*>(row.GetTensorRawData()),
                                      static_cast<size_t>(vocab_size) * Ort::SizeOf(type), std::array<int64_t, 2>{1, vocab_size}, type);
  const char* input_names[]{"logits"};
  const OrtValue* inputs[]{input.get()};
  const char* output_names[]{"ids", "scores", "has_nan"};
  auto& reduction = entry->second;
  OrtValue* outputs[]{reduction.outputs[0].get(), reduction.outputs[1].get(), reduction.outputs[2].get()};
  try {
    reduction.session->Run(nullptr, input_names, inputs, 1, output_names, outputs, k > 0 ? 3 : 2);
  } catch (const Ort::Exception& error) {
    // The decoder already produced this row. Let GenAI select from it on the
    // CPU and prevent this failing reduction session from running again.
    reduction = {};
    LogReductionError("execution failed", error);
    return false;
  }
  if (k > 0 && *outputs[2]->GetTensorData<int32_t>())
    return false;
  const auto* indices = outputs[0]->GetTensorData<int64_t>();
  std::array<float, kMaxCandidates> converted{};
  const float* scores32;
  if (half) {
    ConvertFloat16ToFloat32(outputs[1]->GetTensorData<uint16_t>(), converted.data(), count);
    scores32 = converted.data();
  } else {
    scores32 = outputs[1]->GetTensorData<float>();
  }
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
