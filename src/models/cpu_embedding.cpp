// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "generator/generators.h"
#include "cpu_embedding.h"
#include "ep/cuda/cuda_kernel_constants.h"
#include "env_utils.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <optional>

namespace Generators {

bool HasGpuEmbeddingHeadroom(size_t free_bytes, bool device_budgeted, size_t table_bytes) {
  constexpr size_t kGiB = size_t{1} << 30;
  constexpr size_t kMinFreeBytes = 3 * kGiB, kWorkspaceBytes = 9 * kGiB / 4;
  return !device_budgeted && free_bytes >= std::max(kMinFreeBytes, table_bytes + kWorkspaceBytes);
}

namespace {
std::optional<bool> ReadGpuEmbeddingOverride() {
  const std::string raw = GetEnv("ORTGENAI_GPU_EMBEDDING");
  if (raw.empty()) return std::nullopt;
  bool enabled = false;
  GetEnv("ORTGENAI_GPU_EMBEDDING", enabled);
  return enabled;
}

// The graph file and its external data, 0 if they cannot be read.
size_t TableBytes(const Model& model) {
  const fs::path graph = model.config_->config_path / fs::path(model.config_->model.embedding.filename);
  size_t bytes = 0;
  for (const fs::path& path : {graph, fs::path(graph.string() + ".data")}) {
    std::ifstream file = path.open(std::ios::binary | std::ios::ate);
    if (file.is_open()) bytes += static_cast<size_t>(file.tellg());
  }
  return bytes;
}

bool ShouldUseGpuEmbedding(Model& model) {
  if (!model.p_device_ || model.p_device_->GetType() != DeviceType::CUDA) return false;
  if (const auto override_val = ReadGpuEmbeddingOverride()) {
    return *override_val;
  }
  size_t free_bytes = 0, total_bytes = 0;
  try {
    model.p_device_->GetAvailableMemory(free_bytes, total_bytes);
  } catch (const std::exception& e) {
    if (g_log.enabled && g_log.warning)
      Log("warning") << "Embedding memory query failed, keeping embedding on CPU: " << e.what() << std::endl;
    return false;
  }
  const bool budgeted = model.config_->engine.dynamic_batching &&
                        model.config_->engine.dynamic_batching->device_memory_budget_bytes.has_value();
  const size_t table_bytes = TableBytes(model);
  const bool use_gpu = HasGpuEmbeddingHeadroom(free_bytes, budgeted, table_bytes);
  if (g_log.enabled) {
    Log("cpu_embedding", "Automatic placement after Engine cache allocation: device=%s, free_bytes=%zu, table_bytes=%zu, budgeted=%d",
        use_gpu ? "CUDA" : "CPU", free_bytes, table_bytes, budgeted);
  }
  return use_gpu;
}
}  // namespace

CpuEmbedding::CpuEmbedding(Model& model, OrtEnv& env)
    : config_{model.config_->model.embedding},
      graph_in_memory_{model.config_->memory_assets_only_ ||
                       model.config_->model_data_spans_.count(config_.filename) != 0} {
  if (!config_.shared_initializers.empty()) {
    throw std::runtime_error("Engine CPU model.embedding does not support shared_initializers.");
  }
  auto options = OrtSessionOptions::Create();
  Config::SessionOptions cpu_options = config_.session_options.value_or(Config::SessionOptions{});
  if (!cpu_options.provider_options.empty() || !cpu_options.providers.empty()) {
    throw std::runtime_error("Engine model.embedding must use CPU (no provider_options).");
  }
  // Preserve the explicit override; automatic placement waits for actual Engine allocations.
  if (const auto override_val = ReadGpuEmbeddingOverride();
      override_val.value_or(false) &&
      model.p_device_ && model.p_device_->GetType() == DeviceType::CUDA) {
    TryCreateGpuSession(model, env, false);
  }
  if (!session_) {
    // Tiny decode lookups do not benefit from a thread pool. Explicit config can override this.
    if (!cpu_options.intra_op_num_threads) cpu_options.intra_op_num_threads = 1;
    model.CreateSessionOptionsFromConfig(cpu_options, *options, false, true, false, false);
    session_ = model.CreateSession(env, config_.filename, options.get());
  }
  SessionInfo info;
  info.Add(*session_);
  if (session_->GetInputNames().size() != 1 || session_->GetOutputNames().size() != 1 ||
      !info.HasInput(config_.inputs.input_ids) || !info.HasOutput(config_.outputs.embeddings) ||
      info.GetInputDataType(config_.inputs.input_ids) != Ort::TypeToTensorType<int64_t> ||
      info.GetInputShape(config_.inputs.input_ids) != std::vector<int64_t>{-1}) {
    throw std::runtime_error("Engine CPU embedding requires one dynamic int64[num_tokens] input and one output.");
  }
  const auto shape = info.GetOutputShape(config_.outputs.embeddings);
  type_ = info.GetOutputDataType(config_.outputs.embeddings);
  if (shape.size() != 2 || shape[0] >= 0 || shape[1] <= 0 ||
      (type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 &&
       type_ != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)) {
    throw std::runtime_error("Engine CPU embedding output must be floating point [num_tokens, hidden_size].");
  }
  hidden_size_ = shape[1];
  if (hidden_size_ != model.config_->model.decoder.hidden_size) {
    throw std::runtime_error("CPU embedding width must match model.decoder.hidden_size.");
  }
  run_options_ = OrtRunOptions::Create();
  if (config_.run_options) {
    for (const auto& [key, value] : *config_.run_options) {
      run_options_->AddConfigEntry(key.c_str(), value.c_str());
    }
  }
  if (gpu_device_) {
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
}

bool CpuEmbedding::TryCreateGpuSession(Model& model, OrtEnv& env, bool is_session_recreation) {
  try {
    Config::SessionOptions gpu_options = model.config_->model.decoder.session_options;
    for (auto& po : gpu_options.provider_options) {
      po.options.erase(
          std::remove_if(po.options.begin(), po.options.end(),
                         [](const auto& kv) { return kv.first == "enable_cuda_graph"; }),
          po.options.end());
    }
    gpu_options.config_entries.erase(
        std::remove_if(gpu_options.config_entries.begin(), gpu_options.config_entries.end(),
                       [](const auto& kv) { return kv.first == "ep.cuda.enable_cuda_graph"; }),
        gpu_options.config_entries.end());
    auto gpu_sess_opts = OrtSessionOptions::Create();
    model.CreateSessionOptionsFromConfig(gpu_options, *gpu_sess_opts, false, true, false, true);
    auto gpu_session = model.CreateSession(env, config_.filename, gpu_sess_opts.get(), is_session_recreation);
    if (run_options_) {
      run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
    session_ = std::move(gpu_session);
    gpu_device_ = model.p_device_;
    if (g_log.enabled) Log("cpu_embedding") << "Embedding session placed on CUDA." << std::endl;
    return true;
  } catch (const std::exception& e) {
    if (g_log.enabled && g_log.warning)
      Log("warning") << "GPU embedding load failed, keeping embedding on CPU: " << e.what() << std::endl;
    return false;
  }
}

void CpuEmbedding::InitializeGpuPlacement(Model& model, OrtEnv& env) {
  std::call_once(gpu_placement_once_, [&] {
    if (!gpu_device_ && graph_in_memory_) {
      // Promotion recreates the session after construction, when caller-supplied graph bytes may be
      // gone; reloading the package file instead could silently swap in a different graph.
      if (g_log.enabled) {
        Log("cpu_embedding") << "Embedding graph was supplied in memory; keeping the embedding session on CPU."
                             << std::endl;
      }
    } else if (!gpu_device_ && ShouldUseGpuEmbedding(model)) {
      TryCreateGpuSession(model, env, true);
    }
    if (config_.prefault && !gpu_device_) {
      if (g_log.enabled) Log("cpu_embedding") << "Prefaulting CPU embedding after placement." << std::endl;
      Prefault(model.config_->model.vocab_size);
    }
  });
}

void CpuEmbedding::Prefault(int vocab_size) const {
  // ORT maps a CPU initializer stored as external data straight from its file, so the first lookup
  // of each token row takes page faults: hundreds of microseconds per decode step for a large
  // vocabulary. Looking every row up once at load leaves decode reading resident memory only.
  if (vocab_size <= 0) return;
  constexpr int64_t kChunk = 1024;
  std::vector<int64_t> ids(static_cast<size_t>(kChunk));
  std::vector<uint8_t> output(static_cast<size_t>(kChunk * hidden_size_) * Ort::SizeOf(type_));
  const auto& cpu_memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
  const char* input_name = config_.inputs.input_ids.c_str();
  const char* output_name = config_.outputs.embeddings.c_str();
  try {
    for (int64_t begin = 0; begin < vocab_size; begin += kChunk) {
      const int64_t count = std::min<int64_t>(kChunk, vocab_size - begin);
      std::iota(ids.begin(), ids.begin() + count, begin);
      const std::array<int64_t, 1> id_shape{count};
      const std::array<int64_t, 2> shape{count, hidden_size_};
      auto input = OrtValue::CreateTensor(cpu_memory, ids.data(), static_cast<size_t>(count) * sizeof(int64_t),
                                          id_shape, Ort::TypeToTensorType<int64_t>);
      auto result = OrtValue::CreateTensor(cpu_memory, output.data(),
                                           static_cast<size_t>(count * hidden_size_) * Ort::SizeOf(type_),
                                           shape, type_);
      OrtValue* input_value = input.get();
      OrtValue* output_value = result.get();
      session_->Run(run_options_.get(), &input_name, &input_value, 1, &output_name, &output_value, 1);
    }
  } catch (const std::exception& e) {
    // Only a warm-up: a table smaller than the configured vocabulary just stops it early.
    if (g_log.enabled && g_log.warning) Log("warning") << "CPU embedding prefault stopped early: " << e.what() << std::endl;
  }
}

void CpuEmbedding::ValidateConsumer(const SessionInfo& info, const std::string& name) const {
  if (!info.HasInput(name) || info.GetInputDataType(name) != type_ ||
      info.GetInputShape(name) != std::vector<int64_t>{-1, hidden_size_}) {
    throw std::runtime_error("CPU embedding output does not match consumer input '" + name + "'.");
  }
}

CpuEmbedding::Workspace::~Workspace() {
  try {
    Wait();
  } catch (...) {
    if (g_log.enabled) Log("cpu_embedding") << "Failed to synchronize embedding upload during teardown." << std::endl;
  }
}

void CpuEmbedding::Workspace::Wait() {
  if (pending_) {
    device_->Synchronize();
    pending_ = false;
  }
}

DeviceSpan<uint8_t> CpuEmbedding::Workspace::Prepare(Tensor& output) {
  const size_t bytes = output.GetByteSpan().size();
  if (output.p_device_->RecyclesHostMirrorsAfterUpload(bytes)) {
    // Dropping the previous mirror hands it back to a pool that reuses it only once its upload has
    // completed, so taking a fresh one never waits for the device. Reusing one mirror instead has to
    // drain the whole stream, including any work queued after that upload.
    pending_ = false;
    buffer_ = output.p_device_->WrapMemoryBase(output.GetMutableRawData(), bytes);
    buffer_->AllocateCpu();
    capacity_ = 0;  // Never reused: the next lookup takes a fresh mirror again.
    device_ = output.p_device_;
    return DeviceSpan<uint8_t>{std::shared_ptr<DeviceBuffer>{buffer_}};
  }
  Wait();
  if (device_ != output.p_device_ || capacity_ < bytes || !buffer_ ||
      device_->GetType() != DeviceType::CUDA) {
    auto replacement = output.p_device_->WrapMemoryBase(output.GetMutableRawData(), bytes);
    replacement->AllocateCpu();
    buffer_ = std::move(replacement);
    capacity_ = bytes;
    device_ = output.p_device_;
  }
  buffer_->p_device_ = static_cast<uint8_t*>(output.GetMutableRawData());
  buffer_->size_in_bytes_ = bytes;
  return DeviceSpan<uint8_t>{std::shared_ptr<DeviceBuffer>{buffer_}};
}

void CpuEmbedding::Workspace::Upload() {
  if (device_->GetType() == DeviceType::CUDA) {
    pending_ = true;
    buffer_->CopyCpuToDevice();
  } else if (device_->GetType() != DeviceType::CPU) {
    buffer_->CopyFromCpu(buffer_->p_cpu_, buffer_->size_in_bytes_);
  }
}

DeviceBuffer* CpuEmbedding::Workspace::PrepareGpuIds(std::span<const int64_t> ids, DeviceInterface* gpu_device) {
  const size_t bytes = ids.size_bytes();
  if (gpu_ids_pending_) {
    gpu_device->Synchronize();
    gpu_ids_pending_ = false;
  }
  if (!gpu_ids_buffer_ || gpu_ids_capacity_ < bytes) {
    const size_t alloc_bytes = std::max(bytes, size_t{256} * sizeof(int64_t));
    // Release any previous staging buffer before allocating its replacement so peak VRAM never
    // holds both buffers simultaneously.
    gpu_ids_buffer_.reset();
    gpu_ids_capacity_ = 0;
    gpu_ids_buffer_ = gpu_device->AllocateBase(alloc_bytes);
    gpu_ids_buffer_->AllocateCpu();
    gpu_ids_capacity_ = alloc_bytes;
  }
  std::memcpy(gpu_ids_buffer_->p_cpu_, ids.data(), bytes);
  gpu_ids_buffer_->CopyCpuRangeToDevice(0, bytes);
  if (bytes > cuda::kMaxStoreBytes) {
    gpu_ids_pending_ = true;
  }
  return gpu_ids_buffer_.get();
}

void CpuEmbedding::Run(std::span<const int64_t> ids, Tensor& output, Workspace& workspace) const {
  const std::array<int64_t, 1> id_shape{static_cast<int64_t>(ids.size())};
  const std::vector<int64_t> shape{static_cast<int64_t>(ids.size()), hidden_size_};
  if (output.GetType() != type_ || output.GetShape() != shape) {
    throw std::runtime_error("CPU embedding destination has an incompatible shape or type.");
  }
  if (gpu_device_ && output.p_device_->GetType() == DeviceType::CUDA) {
    auto* ids_buf = workspace.PrepareGpuIds(ids, gpu_device_);
    auto input = OrtValue::CreateTensor(*gpu_device_->GetMemoryInfo(), ids_buf->p_device_, ids.size_bytes(),
                                        id_shape, Ort::TypeToTensorType<int64_t>);
    const char* input_name = config_.inputs.input_ids.c_str();
    const char* output_name = config_.outputs.embeddings.c_str();
    OrtValue* input_value = input.get();
    OrtValue* output_value = output.GetOrtTensor();
    session_->Run(run_options_.get(), &input_name, &input_value, 1, &output_name, &output_value, 1);
    return;
  }
  const auto& cpu_memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
  auto input = OrtValue::CreateTensor(cpu_memory, const_cast<int64_t*>(ids.data()), ids.size_bytes(),
                                      id_shape, Ort::TypeToTensorType<int64_t>);
  auto bytes = workspace.Prepare(output);
  auto host = bytes.CpuSpan();
  auto output_memory = output.p_device_->GetType() == DeviceType::CUDA
                           ? OrtMemoryInfo::Create("CudaPinned", OrtDeviceAllocator,
                                                   output.p_device_->GetMemoryInfo()->GetDeviceId(), OrtMemTypeCPUOutput)
                           : OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto result = OrtValue::CreateTensor(*output_memory, host.data(), host.size_bytes(), shape, type_);
  const char* input_name = config_.inputs.input_ids.c_str();
  const char* output_name = config_.outputs.embeddings.c_str();
  OrtValue* input_value = input.get();
  OrtValue* output_value = result.get();
  session_->Run(run_options_.get(), &input_name, &input_value, 1, &output_name, &output_value, 1);
  workspace.Upload();
}

void CpuEmbedding::RunBlockWithCachedMask(int64_t anchor_id, int64_t mask_id, size_t block_size,
                                          Tensor& output, Workspace& workspace) const {
  if (block_size == 0) {
    return;
  }
  if (gpu_device_ && output.p_device_->GetType() == DeviceType::CUDA) {
    std::array<int64_t, 64> stack_ids;
    std::vector<int64_t> heap_ids;
    int64_t* dst = nullptr;
    if (block_size <= stack_ids.size()) {
      dst = stack_ids.data();
    } else {
      heap_ids.resize(block_size);
      dst = heap_ids.data();
    }
    dst[0] = anchor_id;
    for (size_t i = 1; i < block_size; ++i) dst[i] = mask_id;
    Run(std::span<const int64_t>{dst, block_size}, output, workspace);
    return;
  }
  const std::vector<int64_t> full_shape{static_cast<int64_t>(block_size), hidden_size_};
  if (output.GetType() != type_ || output.GetShape() != full_shape) {
    throw std::runtime_error("CPU embedding destination has an incompatible shape or type.");
  }
  const size_t row_bytes = static_cast<size_t>(hidden_size_) * Ort::SizeOf(type_);
  const auto& cpu_memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
  const char* input_name = config_.inputs.input_ids.c_str();
  const char* output_name = config_.outputs.embeddings.c_str();
  const std::array<int64_t, 1> one_id_shape{1};
  const std::array<int64_t, 2> one_out_shape{1, hidden_size_};

  if (block_size > 1 && (!workspace.has_cached_mask || workspace.cached_mask_id != mask_id ||
                         workspace.cached_mask_row.size() != row_bytes)) {
    workspace.cached_mask_row.resize(row_bytes);
    int64_t m_id = mask_id;
    auto m_in = OrtValue::CreateTensor(cpu_memory, &m_id, sizeof(int64_t), one_id_shape,
                                       Ort::TypeToTensorType<int64_t>);
    auto m_out = OrtValue::CreateTensor(cpu_memory, workspace.cached_mask_row.data(), row_bytes,
                                        one_out_shape, type_);
    OrtValue* in_val = m_in.get();
    OrtValue* out_val = m_out.get();
    session_->Run(run_options_.get(), &input_name, &in_val, 1, &output_name, &out_val, 1);
    workspace.cached_mask_id = mask_id;
    workspace.has_cached_mask = true;
  }

  auto bytes = workspace.Prepare(output);
  auto host = bytes.CpuSpan();
  if (block_size > 1 && anchor_id == mask_id) {
    std::memcpy(host.data(), workspace.cached_mask_row.data(), row_bytes);
  } else {
    int64_t a_id = anchor_id;
    auto a_in = OrtValue::CreateTensor(cpu_memory, &a_id, sizeof(int64_t), one_id_shape,
                                       Ort::TypeToTensorType<int64_t>);
    auto output_memory = output.p_device_->GetType() == DeviceType::CUDA
                             ? OrtMemoryInfo::Create("CudaPinned", OrtDeviceAllocator,
                                                     output.p_device_->GetMemoryInfo()->GetDeviceId(),
                                                     OrtMemTypeCPUOutput)
                             : OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto a_out = OrtValue::CreateTensor(*output_memory, host.data(), row_bytes, one_out_shape, type_);
    OrtValue* in_val = a_in.get();
    OrtValue* out_val = a_out.get();
    session_->Run(run_options_.get(), &input_name, &in_val, 1, &output_name, &out_val, 1);
  }
  for (size_t row = 1; row < block_size; ++row) {
    std::memcpy(host.data() + row * row_bytes, workspace.cached_mask_row.data(), row_bytes);
  }
  workspace.Upload();
}

}  // namespace Generators
