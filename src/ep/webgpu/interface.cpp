// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "config_utils.h"
#include "logging.h"
#include "models/env_utils.h"
#include "search.h"
#include "interface.h"
#include "models/graph_builder.h"
#include "models/graph_executor.h"
#include "models/io/kv_cache.h"
#include "state_update_replay.h"
#include "tracing.h"

#include <charconv>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace Generators {
namespace WebGPU {

namespace {
const char* device_label = "WebGPU";
const char* label_cpu = "cpu";
}  // namespace

struct WebGPUMemory final : DeviceBuffer {
  WebGPUMemory(size_t size, Ort::Allocator* allocator, const OrtMemoryInfo* memory_info)
      : owned_{true}, ort_allocator_{allocator}, ort_memory_info_{memory_info} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(ort_allocator_->Alloc(size_in_bytes_));
  }

  WebGPUMemory(void* p, size_t size, Ort::Allocator* allocator, const OrtMemoryInfo* memory_info)
      : owned_{false}, ort_allocator_{allocator}, ort_memory_info_{memory_info} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(p);
  }

  ~WebGPUMemory() override {
    if (owned_)
      ort_allocator_->Free(p_device_);
    if (p_cpu_)
      free(p_cpu_);
  }

  const char* GetType() const override { return device_label; }

  void AllocateCpu() override {
    if (!p_cpu_)
      p_cpu_ = static_cast<uint8_t*>(malloc(size_in_bytes_));
  }

  void CopyDeviceToCpu() override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }

    AllocateCpu();

    // Create source tensor (WebGPU device memory) - treat as 1D uint8 array
    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto src_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Create CPU memory info and destination tensor
    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto dst_tensor = OrtValue::CreateTensor(*cpu_mem_info, p_cpu_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Use ORT C++ wrapper for CopyTensors (synchronous copy, stream = nullptr)
    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  void CopyCpuToDevice() override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }
    assert(p_cpu_);
    UploadFromHost(p_cpu_);
  }

  // Uploads straight from `source`, so no host mirror is allocated or retained (unlike the base implementation).
  void CopyFromCpu(const void* source, size_t size_in_bytes) override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }
    assert(size_in_bytes == size_in_bytes_);
    UploadFromHost(source);
  }

  // CopyTensors without a stream is synchronous, so `source` may be released once this returns.
  void UploadFromHost(const void* source) {
    // Create source tensor (CPU memory) - treat as 1D uint8 array
    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, const_cast<void*>(source), size_in_bytes_, shape,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Create destination tensor (WebGPU device memory)
    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Use ORT C++ wrapper for CopyTensors (synchronous copy, stream = nullptr)
    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }

    // Fast path: WebGPU-to-WebGPU copy with zero offsets
    // NOTE: p_device_ is a WGPUBuffer handle (cast to uint8_t*), not a memory pointer.
    // We cannot use pointer arithmetic (p_device_ + offset) to create sub-buffer views.
    // OrtValue::CreateTensor expects the actual buffer handle, not an offset pointer.
    if (source.GetType() == device_label && begin_source == 0 && begin_dest == 0) {
      // Full buffer copy using CopyTensors (no offsets)
      int64_t shape_val = static_cast<int64_t>(size_in_bytes);
      std::span<const int64_t> shape{&shape_val, 1};
      auto src_tensor = OrtValue::CreateTensor(*ort_memory_info_, source.p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

      // Use ORT C++ wrapper for CopyTensors for GPU-to-GPU copy
      const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
      const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
      GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
    } else if (strcmp(source.GetType(), label_cpu) == 0 && begin_source == 0 && begin_dest == 0) {
      // Fast path: CPU-to-WebGPU copy with zero offsets
      // IMPORTANT: Only use this path for actual CPU buffers. For other device types
      // (CUDA/DML/QNN), source.p_device_ is a device handle, not a CPU pointer.
      // Full buffer copy using CopyTensors (no offsets)
      int64_t shape_val = static_cast<int64_t>(size_in_bytes);
      std::span<const int64_t> shape{&shape_val, 1};
      auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, source.p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

      // Use ORT C++ wrapper for CopyTensors for CPU-to-GPU copy
      const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
      const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
      GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
    } else {
      // Fallback: Copy through CPU for:
      // - WebGPU-to-WebGPU copies with non-zero offsets (buffer handles don't support offset arithmetic)
      // - Cross-device copies with non-zero offsets
      CopyThroughCpu(*this, begin_dest, source, begin_source, size_in_bytes);
    }
  }

  void Zero() override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }

    // Allocate zeroed CPU memory
    std::vector<uint8_t> zero_buffer(size_in_bytes_, 0);

    // Create source tensor (CPU memory with zeros) - treat as 1D uint8 array
    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, zero_buffer.data(), size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Create destination tensor (WebGPU device memory)
    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    // Use ORT C++ wrapper for CopyTensors to copy zeros to GPU (synchronous copy, stream = nullptr)
    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  bool owned_;
  Ort::Allocator* ort_allocator_;
  const OrtMemoryInfo* ort_memory_info_;
};

struct InterfaceImpl;

using GreedyBlockStepFn = std::function<WebGPUGreedyBlockRawStep(int)>;

class GreedySearch_WebGPU final : public GreedySearch_Cpu {
 public:
  GreedySearch_WebGPU(const GeneratorParams& params, InterfaceImpl& device)
      : GreedySearch_Cpu(params), device_(device) {}

  void SetLogits(DeviceSpan<float> logits) override {
    logits_on_device_ = false;
    GreedySearch_Cpu::SetLogits(logits);
  }

  bool TrySetGreedyLogits(DeviceSpan<float> logits) {
    if (logits.size() >= 4096 && logits.size() == params_->config.model.vocab_size && logits.ByteOffset() == 0 &&
        logits.GetBuffer().GetType() == device_label) {
      next_token_scores_ = logits;
      logits_on_device_ = true;
      return true;
    }
    return false;
  }

  void SelectTop() override;
  bool SupportsGreedyBlock() const { return params_->config.model.vocab_size >= 4096; }
  DeviceSpan<float> GetDeviceGreedyLogits() const {
    return logits_on_device_ ? next_token_scores_ : DeviceSpan<float>{};
  }
  std::span<const int32_t> SelectGreedyBlock(int count, const GreedyBlockStepFn& run_step);

 private:
  static constexpr size_t kMaxGreedyBlockCapacity = 64;

  InterfaceImpl& device_;
  bool logits_on_device_{};
  DeviceSpan<int32_t> block_history_;
  DeviceSpan<int32_t> block_previous_;
  DeviceSpan<int32_t> block_selected_;
  DeviceSpan<int32_t> block_index_;
};

struct InterfaceImpl : DeviceInterface {
  DeviceType GetType() const override { return DeviceType::WEBGPU; }

  void InitOrt(const OrtApi& /*api*/, Ort::Allocator& allocator) override {
    assert(!ort_allocator_);
    ort_allocator_ = &allocator;
    // Cache the memory info to avoid repeated GetInfo calls
    ort_memory_info_ = &ort_allocator_->GetInfo();
  }

  bool IsGreedySelectionEnabled() const { return enable_gpu_argmax_; }

 private:
  struct GreedyBlockKey {
    std::vector<int32_t> eos_ids;
    ONNXTensorElementDataType logits_type;
    ONNXTensorElementDataType input_ids_type;
    bool operator<(const GreedyBlockKey& other) const {
      return std::tie(eos_ids, logits_type, input_ids_type) <
             std::tie(other.eos_ids, other.logits_type, other.input_ids_type);
    }
  };

  struct GreedyBlockRunner {
    std::unique_ptr<OrtSession> session;
    std::unique_ptr<OrtRunOptions> run_options[2];
    const void* captured_logits_device{};
    size_t captured_logits_size{};
    const void* captured_history_device{};
    const void* captured_previous_device[2]{};
    const void* captured_selected_device[2]{};
    const void* captured_index_device{};
    const void* captured_input_ids_device{};
    bool graph_captured[2]{};
  };

  Ort::Allocator* ort_allocator_{};
  const OrtMemoryInfo* ort_memory_info_{};
  std::mutex replay_mutex_;
  std::unique_ptr<OrtSession> replay_session_;
  std::mutex argmax_mutex_;
  std::unique_ptr<OrtSession> argmax_session_;
  std::map<GreedyBlockKey, std::unique_ptr<GreedyBlockRunner>> greedy_block_runners_;
  bool argmax_unavailable_{};
  const bool enable_gpu_argmax_ = GetEnv("ORTGENAI_ENABLE_WEBGPU_GREEDY_SELECTION", 8) == "1";
  // Reusable CPU staging buffers for UpdateAttentionMask, pre-filled with 1s.
  // Content is always all 1s so sharing across generators is safe; only upload_bytes
  // worth of data is copied each call, regardless of buffer capacity.
  std::mutex mask_staging_mutex_;
  std::vector<int32_t> mask_staging_buffer_i32_;
  std::vector<int64_t> mask_staging_buffer_i64_;

 public:
  Ort::Allocator& GetAllocator() override {
    return *ort_allocator_;
  }

  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    try {
      return OrtMemoryInfo::Create("WebGPU_Buf", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
    } catch (const Ort::Exception& e) {
      // WebGPU memory type name changed from "WebGPU_Buffer" to "WebGPU_Buf" in ORT 1.24.3.
      // Try the old name before giving up.
      try {
        return OrtMemoryInfo::Create("WebGPU_Buffer", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemType::OrtMemTypeDefault);
      } catch (const Ort::Exception& fallback_e) {
        throw std::runtime_error(
            "Failed to create memory info for WebGPU. "
            "Primary name 'WebGPU_Buf' error: " +
            std::string(e.what()) +
            "; fallback 'WebGPU_Buffer' error: " + std::string(fallback_e.what()));
      }
    }
  }

  std::string GetExecutionProviderName() const override { return "WebGPU"; }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<WebGPUMemory>(size, ort_allocator_, ort_memory_info_);
  }

  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
    return std::make_shared<WebGPUMemory>(p, size, ort_allocator_, ort_memory_info_);
  }

  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    if (enable_gpu_argmax_ && params.search.batch_size == 1) {
      return std::make_unique<GreedySearch_WebGPU>(params, *this);
    }
    return std::make_unique<GreedySearch_Cpu>(params);
  }

  bool TryArgMax(DeviceSpan<float> logits, int32_t& token) {
    DurationTrace trace{"GreedySearch_WebGPU::ArgMax"};
    std::lock_guard<std::mutex> lock(argmax_mutex_);
    if (!argmax_session_ && !argmax_unavailable_) {
      const auto& init_options =
          GetOrtGlobals()->device_allocators_[static_cast<int>(DeviceType::WEBGPU)].session_options_;
      if (!init_options) {
        return false;
      }
      try {
        ModelConfig config("ArgMax");
        config.inputs.emplace_back("logits", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{-1});
        config.outputs.emplace_back("token", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{1});
        config.attributes.emplace_back(AttributeValue::Int("axis", 0));
        auto model = GraphBuilder::Build(config);
        auto options = init_options->Clone();
        options->SetIntraOpNumThreads(1);
        options->AddConfigEntry("ep.webgpuexecutionprovider.enableGraphCapture", "0");
        options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        OrtSession* session = nullptr;
        Ort::ThrowOnError(Ort::GetModelEditorApi().CreateSessionFromModel(
            &GetOrtEnv(), model.get(), options.get(), &session));
        argmax_session_.reset(session);
      } catch (const Ort::Exception&) {
        argmax_unavailable_ = true;
      }
    }
    if (!argmax_session_) {
      return false;
    }

    const std::array<int64_t, 1> input_shape{static_cast<int64_t>(logits.size())};
    auto input = OrtValue::CreateTensor(*ort_memory_info_, logits.GetBuffer().p_device_, logits.size() * sizeof(float),
                                        input_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    static constexpr std::array<int64_t, 1> output_shape{1};
    static const auto cpu_memory_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    int64_t selected_index = -1;
    auto output = OrtValue::CreateTensor(*cpu_memory_info, &selected_index, sizeof(selected_index),
                                         output_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    const char* input_name = "logits";
    const char* output_name = "token";
    const OrtValue* input_value = input.get();
    OrtValue* output_value = output.get();
    argmax_session_->Run(nullptr, &input_name, &input_value, 1, &output_name, &output_value, 1);
    if (selected_index < 0 || static_cast<size_t>(selected_index) >= logits.size()) {
      throw std::runtime_error("WebGPU ArgMax returned an invalid token index");
    }
    token = static_cast<int32_t>(selected_index);
    if (g_log.enabled && g_log.generate_next_token) {
      Log("generate_next_token") << "WebGPU ArgMax selected token " << token << std::endl;
    }
    return true;
  }

  GreedyBlockRunner& GetGreedyBlockRunnerLocked(const GreedyBlockKey& key, bool recreate = false) {
    if (!recreate) {
      if (const auto it = greedy_block_runners_.find(key); it != greedy_block_runners_.end())
        return *it->second;
    }

    const auto& eos_ids = key.eos_ids;
    const bool write_int64_input_ids = key.input_ids_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    auto graph = OrtGraph::Create();
    const auto value_info = [](const char* name, ONNXTensorElementDataType type, int64_t length) {
      auto info = OrtTensorTypeAndShapeInfo::Create();
      info->SetElementType(type);
      info->SetDimensions(&length, 1);
      return OrtValueInfo::Create(name, info.get());
    };
    auto logits_info = value_info("logits", key.logits_type, -1);
    auto previous_info = value_info("previous", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 1);
    auto index_info = value_info("index", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 1);
    auto history_info = value_info("history", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, -1);
    auto token_info = value_info("token", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 1);
    auto updated_info = value_info("updated_history", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, -1);
    auto next_input_info = value_info("next_input_ids", key.input_ids_type, 1);
    OrtValueInfo* inputs[]{logits_info.get(), previous_info.get(), index_info.get(), history_info.get()};
    std::vector<OrtValueInfo*> outputs{token_info.get(), updated_info.get()};
    if (write_int64_input_ids) {
      outputs.push_back(next_input_info.get());
    }
    graph->SetInputs(inputs, std::size(inputs));
    logits_info.release();
    previous_info.release();
    index_info.release();
    history_info.release();
    graph->SetOutputs(outputs.data(), outputs.size());
    token_info.release();
    updated_info.release();
    if (write_int64_input_ids) {
      next_input_info.release();
    }

    const auto add_node = [&](const char* op, std::initializer_list<const char*> names, const char* output,
                              std::unique_ptr<OrtOpAttr> attr = {}) {
      std::vector<const char*> input_names(names);
      auto* attr_ptr = attr.get();
      auto node = OrtNode::Create(op, "", output, input_names.data(), input_names.size(), &output, 1, &attr_ptr, attr ? 1 : 0);
      attr.release();
      graph->AddNode(node.get());
      node.release();
    };
    const int64_t axis = 0;
    add_node("ArgMax", {"logits"}, "selected", OrtOpAttr::Create("axis", &axis, 1, ORT_OP_ATTR_INT));
    const int64_t int32_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    add_node("Cast", {"selected"}, eos_ids.empty() ? "token" : "candidate",
             OrtOpAttr::Create("to", &int32_type, 1, ORT_OP_ATTR_INT));
    std::string finished;
    for (size_t index = 0; index < eos_ids.size(); ++index) {
      const auto suffix = std::to_string(index);
      const auto eos_name = "eos_" + suffix;
      const auto matches = "matches_" + suffix;
      const std::array<int64_t, 1> shape{1};
      auto eos = OrtValue::CreateTensor<int32_t>(GetDeviceInterface(DeviceType::CPU)->GetAllocator(), shape);
      *eos->GetTensorMutableData<int32_t>() = eos_ids[index];
      Ort::ThrowOnError(Ort::GetModelEditorApi().AddInitializerToGraph(graph.get(), eos_name.c_str(), eos.get(), false));
      eos.release();
      add_node("Equal", {"previous", eos_name.c_str()}, matches.c_str());
      if (finished.empty()) {
        finished = matches;
      } else {
        const auto either = "finished_" + suffix;
        add_node("Or", {finished.c_str(), matches.c_str()}, either.c_str());
        finished = either;
      }
    }
    if (!finished.empty())
      add_node("Where", {finished.c_str(), "previous", "candidate"}, "token");
    add_node("ScatterElements", {"history", "index", "token"}, "updated_history");
    if (write_int64_input_ids) {
      // Cast the selected token directly into the decoder's int64 input_ids buffer in the same captured pass.
      const int64_t int64_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
      add_node("Cast", {"token"}, "next_input_ids", OrtOpAttr::Create("to", &int64_type, 1, ORT_OP_ATTR_INT));
    }

    const char* domain = "";
    const int opset = 21;
    auto model = OrtModel::Create(&domain, &opset, 1);
    model->AddGraph(graph.get());
    graph.release();
    const auto& allocator = GetOrtGlobals()->device_allocators_[static_cast<int>(DeviceType::WEBGPU)];
    const auto& helper_options = allocator.graph_capture_session_options_ ? allocator.graph_capture_session_options_
                                                                          : allocator.session_options_;
    if (!helper_options) {
      throw std::runtime_error("WebGPU allocator session options are not initialized");
    }
    auto options = helper_options->Clone();
    options->SetIntraOpNumThreads(1);
    options->AddConfigEntry("ep.webgpuexecutionprovider.enableGraphCapture", "1");
    options->AddConfigEntry("ep.webgpuexecutionprovider.graphReplayDispatches", "256");
    options->AddConfigEntry("ep.webgpuexecutionprovider.enableInt64", "1");
    options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    OrtSession* session = nullptr;
    Ort::ThrowOnError(Ort::GetModelEditorApi().CreateSessionFromModel(
        &GetOrtEnv(), model.get(), options.get(), &session));
    auto runner = std::make_unique<GreedyBlockRunner>();
    runner->session.reset(session);
    for (int slot = 0; slot < 2; ++slot) {
      runner->run_options[slot] = OrtRunOptions::Create();
      runner->run_options[slot]->AddConfigEntry("gpu_graph_id", slot == 0 ? "1" : "2");
    }
    auto& entry = greedy_block_runners_[key];
    entry = std::move(runner);
    return *entry;
  }

  void RunGreedyBlockStep(const std::vector<int32_t>& eos_ids,
                          int32_t step,
                          void* logits_device_ptr,
                          size_t vocab_size,
                          ONNXTensorElementDataType logits_type,
                          OrtValue* next_input_ids,
                          ONNXTensorElementDataType input_ids_type,
                          DeviceSpan<int32_t> previous,
                          DeviceSpan<int32_t> selected,
                          DeviceSpan<int32_t> index,
                          DeviceSpan<int32_t> history,
                          OrtValue& previous_tensor,
                          OrtValue& selected_tensor,
                          OrtValue& index_tensor,
                          OrtValue& history_tensor) {
    std::lock_guard<std::mutex> lock(argmax_mutex_);
    const int slot = step & 1;
    const bool write_int64 = input_ids_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    const GreedyBlockKey key{eos_ids, logits_type, input_ids_type};
    GreedyBlockRunner* runner = &GetGreedyBlockRunnerLocked(key);
    void* input_ids_dev = next_input_ids ? next_input_ids->GetTensorMutableRawData() : nullptr;
    const void* history_dev = history.GetBuffer().p_device_;
    const void* prev_dev = previous.GetBuffer().p_device_;
    const void* sel_dev = selected.GetBuffer().p_device_;
    const void* idx_dev = index.GetBuffer().p_device_;
    const bool shared_changed =
        (runner->graph_captured[0] || runner->graph_captured[1]) &&
        (logits_device_ptr != runner->captured_logits_device || vocab_size != runner->captured_logits_size ||
         history_dev != runner->captured_history_device || idx_dev != runner->captured_index_device ||
         (write_int64 && input_ids_dev != runner->captured_input_ids_device));
    const bool slot_changed =
        runner->graph_captured[slot] &&
        (prev_dev != runner->captured_previous_device[slot] || sel_dev != runner->captured_selected_device[slot]);
    if (shared_changed || slot_changed) {
      bool released = false;
#if ORT_API_VERSION >= 27
      try {
        for (int id : {1, 2}) {
          runner->session->ReleaseCapturedGraph(id);
        }
        released = true;
      } catch (const std::exception&) {
        // Older runtime without SessionReleaseCapturedGraph: recreate the helper session below.
      }
#endif
      if (!released) {
        runner = &GetGreedyBlockRunnerLocked(key, /*recreate=*/true);
      } else {
        runner->graph_captured[0] = false;
        runner->graph_captured[1] = false;
      }
    }
    runner->captured_logits_device = logits_device_ptr;
    runner->captured_logits_size = vocab_size;
    runner->captured_history_device = history_dev;
    runner->captured_previous_device[slot] = prev_dev;
    runner->captured_selected_device[slot] = sel_dev;
    runner->captured_index_device = idx_dev;
    runner->captured_input_ids_device = write_int64 ? input_ids_dev : nullptr;

    const std::array<int64_t, 1> logits_shape{static_cast<int64_t>(vocab_size)};
    auto logits_tensor = OrtValue::CreateTensor(*ort_memory_info_, logits_device_ptr,
                                                vocab_size * Ort::SizeOf(logits_type), logits_shape, logits_type);
    const char* input_names[]{"logits", "previous", "index", "history"};
    const OrtValue* inputs[]{logits_tensor.get(), &previous_tensor, &index_tensor, &history_tensor};
    if (write_int64) {
      if (!next_input_ids) {
        throw std::invalid_argument("Greedy block requires next_input_ids tensor for int64 input_ids");
      }
      const std::array<int64_t, 1> id_shape{1};
      auto next_id_1d = OrtValue::CreateTensor(*ort_memory_info_, input_ids_dev, sizeof(int64_t), id_shape,
                                               ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      const char* output_names[]{"token", "updated_history", "next_input_ids"};
      OrtValue* outputs[]{&selected_tensor, &history_tensor, next_id_1d.get()};
      runner->session->Run(runner->run_options[slot].get(), input_names, inputs, std::size(inputs),
                           output_names, outputs, std::size(outputs));
    } else {
      const char* output_names[]{"token", "updated_history"};
      OrtValue* outputs[]{&selected_tensor, &history_tensor};
      runner->session->Run(runner->run_options[slot].get(), input_names, inputs, std::size(inputs),
                           output_names, outputs, std::size(outputs));
      if (next_input_ids && input_ids_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        const std::array<int64_t, 1> copy_shape{sizeof(int32_t)};
        auto src_bytes = OrtValue::CreateTensor(*ort_memory_info_, selected.GetBuffer().p_device_, sizeof(int32_t),
                                                copy_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
        auto dst_bytes = OrtValue::CreateTensor(*ort_memory_info_, input_ids_dev, sizeof(int32_t),
                                                copy_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
        const std::vector<const OrtValue*> src_ptrs{src_bytes.get()};
        const std::vector<OrtValue*> dst_ptrs{dst_bytes.get()};
        GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
      }
    }
    runner->graph_captured[slot] = true;
  }

  template <typename T>
  std::unique_ptr<OrtValue> AsTensor(DeviceSpan<T> span) {
    if (span.empty() || span.ByteOffset() != 0 || span.GetBuffer().GetType() != device_label)
      throw std::invalid_argument("Greedy block tensors must reside on WebGPU");
    const std::array<int64_t, 1> shape{static_cast<int64_t>(span.size())};
    return OrtValue::CreateTensor(*ort_memory_info_, span.GetBuffer().p_device_, span.size() * sizeof(T), shape,
                                  Ort::TypeToTensorType<T>);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override { return std::make_unique<BeamSearch_Cpu>(params); }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return CreateStandardKeyValueCache(state);
  }

  bool ShouldZeroKeyValueCacheTensors() const override { return false; }
  bool SupportsOffsetTensorViews() const override { return false; }
  bool SupportsTransactionalFixedState() const override { return true; }
  bool SupportsCompactStateReplay() const override { return true; }

  int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& session_options) const override {
    return GetKvCacheQuantizationBits(session_options, to_string(GetType()));
  }

  void Synchronize() override {}  // Nothing to do?

  void ReplayStateUpdates(const StateUpdateReplayDesc* descriptors, size_t count) override {
    const auto use_gpu = [](const StateUpdateReplayDesc& descriptor) {
      if (descriptor.kind == StateUpdateReplayKind::GatedDeltaNet) {
        if (descriptor.element_size != sizeof(float)) {
          throw std::invalid_argument("WebGPU GatedDeltaNet state replay requires FP32 state.");
        }
        // Separate capsule allocations are supported by the CPU reference, not the one-buffer operator.
        return descriptor.decay.SameBufferAs(descriptor.key) &&
               descriptor.decay.SameBufferAs(descriptor.delta);
      }
      if (descriptor.kind != StateUpdateReplayKind::CausalConv &&
          descriptor.kind != StateUpdateReplayKind::Snapshot &&
          descriptor.kind != StateUpdateReplayKind::Indexer) {
        throw std::invalid_argument("Unsupported WebGPU state replay kind.");
      }
      return false;
    };
    size_t index = 0;
    while (index < count) {
      if (use_gpu(descriptors[index])) {
        RunStateReplay(descriptors[index++]);
      } else {
        const size_t first = index++;
        while (index < count && !use_gpu(descriptors[index])) ++index;
        // Upload CPU mirrors before GPU replay; never reuse stale mirrors across a GPU write.
        ReplayStateUpdatesOnCpuStaged(descriptors + first, index - first);
      }
    }
  }

  void GetAvailableMemory(size_t& /*free_bytes*/, size_t& /*total_bytes*/) override {
    throw std::runtime_error(
        "WebGPU does not expose available device memory. Set "
        "engine.dynamic_batching.num_blocks explicitly for PagedAttention models.");
  }

  bool UpdateAttentionMask([[maybe_unused]] void* next_mask_data, void* mask_data, int batch_beam_size, [[maybe_unused]] int new_kv_length, int total_length, [[maybe_unused]] int max_length, bool update_only, ONNXTensorElementDataType type) override {
    if (batch_beam_size != 1 || !update_only) {
      return false;  // Fall back to CPU for multi-beam or non-static mask
    }
    if (type != Ort::TypeToTensorType<int32_t> && type != Ort::TypeToTensorType<int64_t>) {
      return false;  // Unsupported mask type; fall back to CPU handling.
    }
    // For batch_beam_size == 1 with static mask (update_only=true, no padding),
    // the mask is always all 1s for attended positions.
    std::lock_guard<std::mutex> lock(mask_staging_mutex_);
    size_t num_elements = static_cast<size_t>(total_length);
    size_t upload_bytes;
    void* staging_data;

    // Use the correctly typed staging buffer. Each grows monotonically and
    // only newly extended positions need to be filled with 1.
    if (type == Ort::TypeToTensorType<int32_t>) {
      if (mask_staging_buffer_i32_.size() < num_elements) {
        mask_staging_buffer_i32_.resize(num_elements, static_cast<int32_t>(1));
      }
      staging_data = mask_staging_buffer_i32_.data();
      upload_bytes = num_elements * sizeof(int32_t);
    } else {
      if (mask_staging_buffer_i64_.size() < num_elements) {
        mask_staging_buffer_i64_.resize(num_elements, static_cast<int64_t>(1));
      }
      staging_data = mask_staging_buffer_i64_.data();
      upload_bytes = num_elements * sizeof(int64_t);
    }

    int64_t shape_val = static_cast<int64_t>(upload_bytes);
    std::span<const int64_t> shape{&shape_val, 1};
    static const auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, staging_data, upload_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, mask_data, upload_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);

    return true;
  }

  bool Cast(void* input, void* output, ONNXTensorElementDataType input_type, ONNXTensorElementDataType output_type, size_t element_count) override {
    if (!ort_allocator_) {
      throw std::runtime_error("WebGPU allocator not initialized");
    }

    // WebGPU-specific session configuration
    static const char* webgpu_config_key = "ep.webgpuexecutionprovider.enableInt64";
    static const char* webgpu_config_value = "1";
    std::vector<const char*> session_config_keys = {webgpu_config_key};
    std::vector<const char*> session_config_values = {webgpu_config_value};

    // Use the generalized ExecuteCastOp helper with WebGPU session config
    ExecuteCastOp(
        input,
        output,
        input_type,
        output_type,
        element_count,
        GetType(),
        "WebGpuExecutionProvider",
        ort_memory_info_,
        session_config_keys,
        session_config_values);

    return true;
  }

  bool UpdatePositionIds(void* position_ids, int batch_beam_size, int total_length, int new_kv_length, ONNXTensorElementDataType type) override {
    if (batch_beam_size != 1) {
      return false;
    }
    if (new_kv_length <= 0 || total_length < new_kv_length) {
      return false;
    }
    if (type != Ort::TypeToTensorType<int32_t> && type != Ort::TypeToTensorType<int64_t>) {
      return false;
    }

    int start = total_length - new_kv_length;
    if (type == Ort::TypeToTensorType<int32_t>) {
      UploadPositionIds<int32_t>(position_ids, start, new_kv_length);
    } else {
      UploadPositionIds<int64_t>(position_ids, start, new_kv_length);
    }

    return true;
  }

  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    if (!user_options) return;

    // Forward only global/singleton WebGPU options to the init session so that the
    // process-wide WebGpuContext singleton is initialized with the correct settings.
    // Per-session options (preferredLayout, enableGraphCapture, sessionBufferPoolGenerations,
    // enableInt64, multiRotaryCacheConcatOffset, forceCpuNodeNames, enablePIXCapture) are
    // excluded because they are meaningless for the trivial initialization model.
    // Keep this list in sync with ParseWebGpuContextConfig in
    // onnxruntime/core/providers/webgpu/webgpu_provider_factory.cc.
    constexpr std::array<std::string_view, 17> kWebGpuGlobalOptions = {
        "deviceId",
        "adapterIndex",
        "webgpuInstance",
        "webgpuDevice",
        "dawnProcTable",
        "dawnCacheInterface",
        "dawnBackendType",
        "powerPreference",
        "validationMode",
        "preserveDevice",
        "maxStorageBufferBindingSize",
        "maxNumPendingDispatches",
        "storageBufferCacheMode",
        "uniformBufferCacheMode",
        "queryResolveBufferCacheMode",
        "defaultBufferCacheMode",
        "weightLoadAcceleration",
    };
    for (const auto& opt : user_options->options) {
      if (std::find(kWebGpuGlobalOptions.begin(), kWebGpuGlobalOptions.end(), opt.first) != kWebGpuGlobalOptions.end()) {
        init_options.options.emplace_back(opt);
      }
    }
  }

 private:
  void ReplayStateUpdatesOnCpuStaged(const StateUpdateReplayDesc* descriptors, size_t count) {
    auto* cpu = GetDeviceInterface(DeviceType::CPU);
    struct StagedBacking {
      DeviceSpan<uint8_t> bytes;
      bool modified{};
    };
    std::unordered_map<DeviceBuffer*, StagedBacking> backings;
    std::vector<DeviceBuffer*> uploads;
    std::vector<StateUpdateReplayDesc> staged;
    staged.reserve(count);
    const auto stage_view = [&](DeviceSpan<const uint8_t> view, bool modified = false) {
      if (view.empty()) {
        return DeviceSpan<uint8_t>{};
      }
      auto& buffer = view.GetBuffer();
      const size_t offset = view.ByteOffset();
      if (offset > buffer.size_in_bytes_ ||
          view.size() > buffer.size_in_bytes_ - offset) {
        throw std::out_of_range("WebGPU replay view exceeds its backing buffer.");
      }
      auto entry = backings.find(&buffer);
      if (entry == backings.end()) {
        // CopyTensors cannot address subranges. Keep one full mirror per owner, including
        // destination banks so bytes outside the replayed rows survive the final upload.
        buffer.CopyDeviceToCpu();
        auto bytes = cpu->WrapMemory<uint8_t>({buffer.p_cpu_, buffer.size_in_bytes_});
        entry = backings.emplace(&buffer, StagedBacking{bytes}).first;
      }
      if (modified && !entry->second.modified) {
        uploads.push_back(&buffer);
        entry->second.modified = true;
      }
      return entry->second.bytes.subspan(offset, view.size());
    };

    for (size_t index = 0; index < count; ++index) {
      const auto& source = descriptors[index];
      staged.push_back(StateUpdateReplayDesc{
          stage_view(source.source_state),
          stage_view(source.destination_state, true),
          stage_view(source.value),
          stage_view(source.decay),
          stage_view(source.key),
          stage_view(source.delta),
          source.channel_count,
          source.state_width,
          source.key_width,
          source.key_head_count,
          source.capacity,
          source.kept_count,
          source.element_size,
          source.kind,
          stage_view(source.source_aux_state),
          stage_view(source.destination_aux_state, true),
          stage_view(source.source_lengths),
          stage_view(source.destination_lengths, true),
          source.state_capacity,
          source.aux_capacity,
          source.compress_ratio,
      });
    }
    ReplayStateUpdatesOnCpu(staged.data(), staged.size());
    for (auto* buffer : uploads) {
      buffer->CopyCpuToDevice();
    }
    Synchronize();
  }

  void EnsureReplaySession() {
    if (replay_session_) return;
    const auto& init_options =
        GetOrtGlobals()->device_allocators_[static_cast<int>(DeviceType::WEBGPU)].session_options_;
    if (!init_options || !ort_memory_info_ || ort_memory_info_->GetDeviceId() != 0) {
      throw std::runtime_error("WebGPU state replay requires an initialized context-0 allocator.");
    }
    constexpr const char* context_key = "ep.webgpuexecutionprovider.deviceId";
    if (init_options->HasConfigEntry(context_key)) {
      size_t length = 0;
      Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(init_options.get(), context_key, nullptr, &length));
      std::string value(length, '\0');
      Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(init_options.get(), context_key, value.data(), &length));
      value.resize(length - 1);
      int context_id = -1;
      const auto result = std::from_chars(value.data(), value.data() + value.size(), context_id);
      if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || context_id != 0) {
        throw std::runtime_error("WebGPU state replay supports only context 0.");
      }
    }

    ModelConfig config("GatedDeltaNetStateReplay");
    for (const char* name : {"source_state", "capsule", "destination_state"}) {
      config.inputs.emplace_back(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{-1});
    }
    config.inputs.emplace_back("metadata", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, std::vector<int64_t>{11});
    config.outputs.emplace_back("replayed_state", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::vector<int64_t>{-1});
    auto model = GraphBuilder::Build(config, "com.microsoft", 1);
    auto options = init_options->Clone();
    options->AddConfigEntry("ep.webgpuexecutionprovider.enableGraphCapture", "0");
    OrtSession* session = nullptr;
    Ort::ThrowOnError(Ort::GetModelEditorApi().CreateSessionFromModel(
        &GetOrtEnv(), model.get(), options.get(), &session));
    replay_session_.reset(session);
  }

  void RunStateReplay(const StateUpdateReplayDesc& descriptor) {
    std::lock_guard<std::mutex> lock(replay_mutex_);
    if (descriptor.kind != StateUpdateReplayKind::GatedDeltaNet ||
        descriptor.element_size != sizeof(float)) {
      throw std::invalid_argument("WebGPU state replay requires an FP32 GatedDeltaNet descriptor.");
    }
    const auto extent_bytes = [](std::initializer_list<uint64_t> dimensions) {
      uint64_t elements = 1;
      for (const auto dimension : dimensions) {
        if (!dimension || dimension > std::numeric_limits<uint32_t>::max() / elements) {
          throw std::invalid_argument("WebGPU state replay geometry exceeds the supported indexing range.");
        }
        elements *= dimension;
      }
      if (elements > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("WebGPU state replay extent exceeds the supported byte range.");
      }
      return static_cast<size_t>(elements) * sizeof(float);
    };
    const auto backing = [&](const auto& view, size_t required_bytes) {
      auto buffer = std::dynamic_pointer_cast<WebGPUMemory>(view.BackingBuffer());
      if (!buffer || !ort_allocator_ || buffer->ort_allocator_ != ort_allocator_ ||
          !buffer->p_device_ || buffer->size_in_bytes_ % sizeof(float) ||
          buffer->size_in_bytes_ / sizeof(float) > std::numeric_limits<uint32_t>::max() ||
          view.ByteOffset() % sizeof(float) ||
          view.ByteOffset() > buffer->size_in_bytes_ ||
          view.size() > buffer->size_in_bytes_ - view.ByteOffset() ||
          view.size() < required_bytes) {
        throw std::invalid_argument("WebGPU state replay requires valid FP32 views of this device's full backings.");
      }
      return buffer;
    };
    const auto state_bytes = extent_bytes(
        {descriptor.channel_count, descriptor.state_width, descriptor.key_width});
    auto source = backing(descriptor.source_state, state_bytes);
    auto destination = backing(descriptor.destination_state, state_bytes);
    auto capsule = backing(descriptor.decay, extent_bytes({descriptor.capacity, descriptor.channel_count}));
    auto key_backing = backing(descriptor.key, extent_bytes(
                                                   {descriptor.capacity, descriptor.key_head_count, descriptor.key_width}));
    auto delta_backing = backing(descriptor.delta, extent_bytes(
                                                       {descriptor.capacity, descriptor.channel_count, descriptor.state_width}));
    if (capsule != key_backing || capsule != delta_backing) {
      throw std::invalid_argument("WebGPU state replay capsule sections must share one backing owner.");
    }

    EnsureReplaySession();
    const auto tensor = [&](const WebGPUMemory& buffer) {
      const std::array<int64_t, 1> shape{static_cast<int64_t>(buffer.size_in_bytes_ / sizeof(float))};
      return OrtValue::CreateTensor(*ort_memory_info_, buffer.p_device_, buffer.size_in_bytes_,
                                    shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    };
    auto source_tensor = tensor(*source);
    // Preserve Tensor-owner identity when logical source/capsule views share a backing.
    auto capsule_tensor = source == capsule ? nullptr : tensor(*capsule);
    auto destination_tensor = tensor(*destination);
    std::array<int64_t, 11> metadata{
        static_cast<int64_t>(descriptor.source_state.ByteOffset() / sizeof(float)),
        static_cast<int64_t>(descriptor.destination_state.ByteOffset() / sizeof(float)),
        static_cast<int64_t>(descriptor.decay.ByteOffset() / sizeof(float)),
        static_cast<int64_t>(descriptor.key.ByteOffset() / sizeof(float)),
        static_cast<int64_t>(descriptor.delta.ByteOffset() / sizeof(float)),
        static_cast<int64_t>(descriptor.channel_count),
        static_cast<int64_t>(descriptor.state_width),
        static_cast<int64_t>(descriptor.key_width),
        static_cast<int64_t>(descriptor.key_head_count),
        descriptor.capacity, descriptor.kept_count};
    const std::array<int64_t, 1> metadata_shape{11};
    auto cpu_memory_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto metadata_tensor = OrtValue::CreateTensor(*cpu_memory_info, metadata.data(), sizeof(metadata),
                                                  metadata_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    auto binding = OrtIoBinding::Create(*replay_session_);
    binding->BindInput("source_state", *source_tensor);
    binding->BindInput("capsule", capsule_tensor ? *capsule_tensor : *source_tensor);
    binding->BindInput("destination_state", *destination_tensor);
    binding->BindInput("metadata", *metadata_tensor);
    binding->BindOutput("replayed_state", *destination_tensor);
    // The operator performs checked queue completion before Run returns.
    replay_session_->Run(nullptr, *binding);
  }

  template <typename T>
  void UploadPositionIds(void* position_ids, int start, int new_kv_length) {
    // For the common single-token decode, use a stack variable to avoid heap allocation
    T stack_val;
    std::vector<T> heap_buf;
    T* cpu_data;
    if (new_kv_length == 1) {
      stack_val = static_cast<T>(start);
      cpu_data = &stack_val;
    } else {
      heap_buf.resize(new_kv_length);
      for (int i = 0; i < new_kv_length; i++) {
        heap_buf[i] = static_cast<T>(start + i);
      }
      cpu_data = heap_buf.data();
    }

    size_t byte_size = static_cast<size_t>(new_kv_length) * sizeof(T);
    int64_t shape_val = static_cast<int64_t>(byte_size);
    std::span<const int64_t> shape{&shape_val, 1};
    static const auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, cpu_data, byte_size, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, position_ids, byte_size, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }
};

void GreedySearch_WebGPU::SelectTop() {
  if (logits_on_device_) {
    logits_on_device_ = false;
    if (PadIfAlreadyEOS(0)) {
      if (!done_) {
        AppendNextTokensToSequences();
      }
      return;
    }
    int32_t token;
    if (device_.TryArgMax(next_token_scores_, token)) {
      CommitToken(token);
      return;
    }
    next_token_scores_.CopyDeviceToCpu();
  }
  GreedySearch_Cpu::SelectTop();
}

std::span<const int32_t> GreedySearch_WebGPU::SelectGreedyBlock(int count, const GreedyBlockStepFn& run_step) {
  DurationTrace trace{"GreedySearch_WebGPU::SelectGreedyBlock"};
  if (block_history_.empty()) {
    block_history_ = device_.Allocate<int32_t>(kMaxGreedyBlockCapacity);
    block_history_.Zero();
    block_previous_ = device_.Allocate<int32_t>(1);
    block_selected_ = device_.Allocate<int32_t>(1);
    block_index_ = device_.Allocate<int32_t>(1);
  }
  auto history = device_.AsTensor(block_history_);
  auto previous = block_previous_;
  auto selected = block_selected_;
  const int32_t not_eos = -1;
  previous.CopyFromCpu({&not_eos, 1});
  auto previous_tensor = device_.AsTensor(previous);
  auto selected_tensor = device_.AsTensor(selected);
  auto index_tensor = device_.AsTensor(block_index_);
  const size_t vocab_size = static_cast<size_t>(params_->config.model.vocab_size);
  for (int32_t index = 0; index < count; ++index) {
    auto step_io = run_step(index);
    void* logits_ptr = nullptr;
    ONNXTensorElementDataType logits_type = step_io.logits_type;
    if (step_io.logits) {
      const auto elem_count = step_io.logits->GetTensorTypeAndShapeInfo()->GetElementCount();
      if (elem_count != vocab_size)
        throw std::runtime_error("Greedy block requires one logits row per step");
      logits_ptr = step_io.logits->GetTensorMutableRawData();
    } else if (logits_on_device_ && next_token_scores_.size() == vocab_size) {
      logits_ptr = next_token_scores_.GetBuffer().p_device_;
      logits_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    } else {
      throw std::runtime_error("Greedy block requires WebGPU logits tensor");
    }
    block_index_.CopyFromCpu({&index, 1});
    device_.RunGreedyBlockStep(params_->config.model.eos_token_id, index, logits_ptr, vocab_size, logits_type,
                               step_io.next_input_ids, step_io.input_ids_type,
                               previous, selected, block_index_, block_history_,
                               *previous_tensor, *selected_tensor, *index_tensor, *history);
    std::swap(previous, selected);
    std::swap(previous_tensor, selected_tensor);
  }
  auto tokens = block_history_.CopyDeviceToCpu().subspan(0, static_cast<size_t>(count));
  logits_on_device_ = false;
  return tokens;
}

}  // namespace WebGPU

std::unique_ptr<DeviceInterface> CreateWebGPUInterface() {
  return std::make_unique<WebGPU::InterfaceImpl>();
}

bool IsWebGPUGreedySelectionEnabled(const DeviceInterface& device) {
  const auto* webgpu = dynamic_cast<const WebGPU::InterfaceImpl*>(&device);
  return webgpu && webgpu->IsGreedySelectionEnabled();
}

bool TrySetWebGPUGreedyLogits(Search& search, DeviceSpan<float> logits) {
  auto* webgpu = dynamic_cast<WebGPU::GreedySearch_WebGPU*>(&search);
  return webgpu && webgpu->TrySetGreedyLogits(logits);
}

bool SupportsWebGPUGreedyBlock(const Search& search) {
  const auto* webgpu = dynamic_cast<const WebGPU::GreedySearch_WebGPU*>(&search);
  return webgpu && webgpu->SupportsGreedyBlock();
}

DeviceSpan<float> GetWebGPUGreedyLogits(const Search& search) {
  const auto* webgpu = dynamic_cast<const WebGPU::GreedySearch_WebGPU*>(&search);
  return webgpu ? webgpu->GetDeviceGreedyLogits() : DeviceSpan<float>{};
}

std::span<const int32_t> SelectWebGPUGreedyBlock(
    Search& search, int count, const std::function<WebGPUGreedyBlockRawStep(int)>& run_step) {
  auto* webgpu = dynamic_cast<WebGPU::GreedySearch_WebGPU*>(&search);
  if (!webgpu) {
    throw std::logic_error("Greedy block selection is not supported");
  }
  return webgpu->SelectGreedyBlock(count, run_step);
}

}  // namespace Generators
