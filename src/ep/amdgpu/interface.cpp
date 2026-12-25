// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// GPU-resident KV cache for the AMDGPU device.
//
// p_device_ is the device address returned by the ORT allocator. The host never
// dereferences it; tensors may bind it at a byte offset. All copies go through
// ORT's CopyTensors. Offset copies fall back to CPU staging via CopyThroughCpu.

#include "generator/generators.h"
#include "config_utils.h"
#include "search.h"
#include "models/session_options.h"
#include "models/io/kv_cache.h"
#include "interface.h"
#include "logit_reductions.h"
#include "session_options.h"  // AMDGPUExecutionProvider::ReleaseOwnedUmbrellaEp (teardown ownership gate)
#include "state_update_replay.h"

#include <mutex>
#include <stdexcept>

namespace Generators {
namespace AMDGPU {

const char* device_label = "amdgpu";
const char* label_cpu = "cpu";

struct GpuMemory final : DeviceBuffer {
  GpuMemory(size_t size, Ort::Allocator* allocator, const OrtMemoryInfo* memory_info)
      : owned_{true}, ort_allocator_{allocator}, ort_memory_info_{memory_info} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(ort_allocator_->Alloc(size_in_bytes_));
  }

  GpuMemory(void* p, size_t size, Ort::Allocator* allocator, const OrtMemoryInfo* memory_info)
      : owned_{false}, ort_allocator_{allocator}, ort_memory_info_{memory_info} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(p);
  }

  ~GpuMemory() override {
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
    if (!ort_allocator_)
      throw std::runtime_error("AMDGPU allocator not initialized");

    AllocateCpu();

    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto src_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto dst_tensor = OrtValue::CreateTensor(*cpu_mem_info, p_cpu_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  void CopyCpuToDevice() override {
    if (!ort_allocator_)
      throw std::runtime_error("AMDGPU allocator not initialized");
    assert(p_cpu_);
    UploadFromHost(p_cpu_);
  }

  // Uploads straight from `source`, so no host mirror is allocated or retained (unlike the base implementation).
  void CopyFromCpu(const void* source, size_t size_in_bytes) override {
    if (!ort_allocator_)
      throw std::runtime_error("AMDGPU allocator not initialized");
    assert(size_in_bytes == size_in_bytes_);
    UploadFromHost(source);
  }

  // CopyTensors without a stream is synchronous, so `source` may be released once this returns.
  void UploadFromHost(const void* source) {
    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, const_cast<void*>(source), size_in_bytes_, shape,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    if (!ort_allocator_)
      throw std::runtime_error("AMDGPU allocator not initialized");

    // Whole-buffer copies map directly onto CopyTensors.
    if (strcmp(source.GetType(), device_label) == 0 && begin_source == 0 && begin_dest == 0) {
      // Full-buffer device-to-device copy.
      int64_t shape_val = static_cast<int64_t>(size_in_bytes);
      std::span<const int64_t> shape{&shape_val, 1};
      auto src_tensor = OrtValue::CreateTensor(*ort_memory_info_, source.p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

      const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
      const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
      GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
    } else if (strcmp(source.GetType(), label_cpu) == 0 && begin_source == 0 && begin_dest == 0) {
      // Full-buffer CPU-to-device copy.
      int64_t shape_val = static_cast<int64_t>(size_in_bytes);
      std::span<const int64_t> shape{&shape_val, 1};
      auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, source.p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

      const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
      const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
      GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
    } else {
      // Offset copies are staged through the CPU.
      CopyThroughCpu(*this, begin_dest, source, begin_source, size_in_bytes);
    }
  }

  void Zero() override {
    if (!ort_allocator_)
      throw std::runtime_error("AMDGPU allocator not initialized");

    // TODO: device-side zero to avoid the host staging buffer. Off the decode hot path for now.
    std::vector<uint8_t> zero_buffer(size_in_bytes_, 0);

    int64_t shape_val = static_cast<int64_t>(size_in_bytes_);
    std::span<const int64_t> shape{&shape_val, 1};
    auto cpu_mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto src_tensor = OrtValue::CreateTensor(*cpu_mem_info, zero_buffer.data(), size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    auto dst_tensor = OrtValue::CreateTensor(*ort_memory_info_, p_device_, size_in_bytes_, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    const std::vector<const OrtValue*> src_ptrs = {src_tensor.get()};
    const std::vector<OrtValue*> dst_ptrs = {dst_tensor.get()};
    GetOrtEnv().CopyTensors(src_ptrs, dst_ptrs, nullptr);
  }

  bool owned_;  // If we own the memory, we free it on destruction
  Ort::Allocator* ort_allocator_;
  const OrtMemoryInfo* ort_memory_info_;
};

const char* pinned_device_label = "amdgpu_pinned";

// DeviceBuffer over a host-accessible allocation: one mapped pointer is both CPU-writable
// and GPU-readable, so p_cpu_ aliases p_device_ and the copy methods are no-ops. Used for
// decode inputs so the CPU updates them in place with no roundtrip.
struct PinnedMemory final : DeviceBuffer {
  PinnedMemory(size_t size, Ort::Allocator* allocator) : owned_{true}, ort_allocator_{allocator} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(ort_allocator_->Alloc(size_in_bytes_));
    p_cpu_ = p_device_;  // mapped: one pointer for both
  }

  PinnedMemory(void* p, size_t size, Ort::Allocator* allocator) : owned_{false}, ort_allocator_{allocator} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(p);
    p_cpu_ = p_device_;
  }

  ~PinnedMemory() override {
    if (owned_)
      ort_allocator_->Free(p_device_);
    // p_cpu_ aliases p_device_, do not free it separately.
  }

  const char* GetType() const override { return pinned_device_label; }
  void AllocateCpu() override {}      // p_cpu_ already valid (== p_device_)
  void CopyDeviceToCpu() override {}  // same memory: nothing to copy
  void CopyCpuToDevice() override {}

  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    // Pinned memory is CPU-addressable; source may be on any device.
    CopyThroughCpu(*this, begin_dest, source, begin_source, size_in_bytes);
  }

  void Zero() override { memset(p_device_, 0, size_in_bytes_); }

  bool owned_;
  Ort::Allocator* ort_allocator_;
};

struct InterfaceImpl : DeviceInterface {
  DeviceType GetType() const override { return DeviceType::AMDGPU; }

  // Defensively force encoder capture off by default on AMDGPU: captured-graph replay of the
  // encoder's control-flow graph is unproven on this backend, so err on the safe side rather than
  // assume it works. Not a confirmed limitation. The decoder's default-on capture is unaffected.
  bool DisablesEncoderGraphCapture() const override { return true; }

  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    Ort::api = &api;
    assert(!ort_allocator_);
    ort_allocator_ = &allocator;
    // Cache the memory info so tensors wrapping p_device_ carry the allocator's device attributes.
    ort_memory_info_ = &ort_allocator_->GetInfo();
  }

  // Drop all allocator-derived state so a subsequent InitOrt can re-bind cleanly: nulling
  // ort_allocator_ satisfies InitOrt's assert(!ort_allocator_), and clearing ort_pinned_allocator_
  // makes InitDeviceAllocators re-fetch the host-accessible allocator.
  void ResetOrt() {
    reductions_.SetDevice(nullptr);
    ort_allocator_ = nullptr;
    ort_memory_info_ = nullptr;
    ort_pinned_allocator_ = nullptr;
    device_id_ = 0;
  }

  // Forward the caller's provider options to the trivial init session created by
  // EnsureDeviceOrtInit. That session is used only to construct the device allocator that is then
  // cached and reused for the model, so it must be configured the same way as the model session.
  // The init session otherwise starts from an empty option set, which can cause it to build a
  // different allocator than the one the model actually uses.
  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    if (user_options) {
      for (const auto& opt : user_options->options) {
        init_options.options.emplace_back(opt);
      }
    }
  }

  Ort::Allocator& GetAllocator() override {
    return *ort_allocator_;
  }

  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return OrtMemoryInfo::Create("Hip", OrtAllocatorType::OrtDeviceAllocator,
                                 device_id_, OrtMemType::OrtMemTypeDefault);
  }

  std::string GetExecutionProviderName() const override { return "AMDGPU"; }

  // Read the id of the EP device the model will run on, so the allocators bind to it rather than
  // assuming device 0. Resolves to 0 on a single-GPU machine.
  int GetDeviceId(const ProviderOptions* user_options) override {
    auto ep_devices = FindRegisteredEpDevices(kAMDGPUExecutionProviderName);
    if (user_options)
      ep_devices = ApplyDeviceFiltering(*user_options, ep_devices);
    if (!ep_devices.empty()) {
      if (const OrtMemoryInfo* mi = ep_devices.front()->GetMemoryInfo(OrtDeviceMemoryType_DEFAULT))
        device_id_ = mi->GetDeviceId();
    }
    return device_id_;
  }

  // Pick up the host-accessible allocator advertised on the same device as the compute allocator,
  // so the pinned decode inputs live on the device that runs the model. If the EP advertises none,
  // this leaves the allocator null and callers keep the default device-memory path.
  void InitDeviceAllocators(const ProviderOptions* user_options, int device_id) override {
    if (user_options && std::any_of(user_options->options.begin(), user_options->options.end(),
                                    [](const auto& option) { return option.first == "profile" && option.second == "hip"; })) {
      const auto devices = ApplyDeviceFiltering(*user_options, FindRegisteredEpDevices(kAMDGPUExecutionProviderName));
      if (devices.size() == 1) {
        const auto* memory = devices.front()->GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
        if (memory && memory->GetDeviceId() == device_id)
          reductions_.SetDevice(devices.front());
      }
    }
    if (ort_pinned_allocator_)
      return;
    try {
      for (const OrtEpDevice* ep_device : FindRegisteredEpDevices(kAMDGPUExecutionProviderName)) {
        const OrtMemoryInfo* mi = ep_device->GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
        if (!mi)
          continue;
        int host_device_id = mi->GetDeviceId();
        if (host_device_id == device_id) {
          ort_pinned_allocator_ = GetOrtEnv().GetSharedAllocator(*mi);
          break;
        }
      }
    } catch (const Ort::Exception&) {
      ort_pinned_allocator_ = nullptr;
    }
  }

  Ort::Allocator* GetHostAccessibleAllocator() override {
    return ort_pinned_allocator_;
  }

  // Defined below, once PinnedInputsImpl is complete.
  DeviceInterface* GetHostAccessibleDevice() override;

  Ort::Allocator* PinnedAllocator() const { return ort_pinned_allocator_; }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<GpuMemory>(size, ort_allocator_, ort_memory_info_);
  }

  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
    return std::make_shared<GpuMemory>(p, size, ort_allocator_, ort_memory_info_);
  }

  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return GetDeviceInterface(DeviceType::CPU)->CreateGreedy(params);
  }

  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return GetDeviceInterface(DeviceType::CPU)->CreateBeam(params);
  }

  bool PrepareReduction(ONNXTensorElementDataType type, int vocab_size, int k) {
    return reductions_.Prepare(type, vocab_size, k);
  }

  bool ArgMax(const void* logits, ONNXTensorElementDataType type, int rows, int vocab_size, int32_t* tokens) override {
    return ort_memory_info_ && reductions_.Run(*ort_memory_info_, logits, type, rows, vocab_size, 0, tokens, nullptr);
  }

  bool TopKScores(const void* logits, ONNXTensorElementDataType type, int rows, int vocab_size,
                  int k, int32_t* tokens, float* scores) override {
    return k > 0 && ort_memory_info_ && reductions_.Run(*ort_memory_info_, logits, type, rows, vocab_size, k, tokens, scores);
  }

  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return CreateStandardKeyValueCache(state);
  }

  // CopyTensors and ordinary Engine runs complete before returning.
  bool SupportsTransactionalFixedState() const override { return true; }
  bool SupportsCompactStateReplay() const override { return true; }

  void ReplayStateUpdates(OrtSession* session, const StateUpdateReplayDesc* descriptors, size_t count) {
    std::lock_guard<std::mutex> lock(replay_mutex_);
    for (size_t index = 0; index < count;) {
      if (descriptors[index].kind == StateUpdateReplayKind::GatedDeltaNet) {
        if (!session) {
          throw std::logic_error("AMDGPU GatedDeltaNet replay requires a model replay session.");
        }
        RunStateReplay(*session, descriptors[index++]);
      } else {
        const size_t first = index;
        while (index < count && descriptors[index].kind != StateUpdateReplayKind::GatedDeltaNet) {
          if (descriptors[index].kind != StateUpdateReplayKind::CausalConv &&
              descriptors[index].kind != StateUpdateReplayKind::Snapshot &&
              descriptors[index].kind != StateUpdateReplayKind::Indexer)
            throw std::invalid_argument("Unsupported AMDGPU state replay kind.");
          ++index;
        }
        ReplayStateUpdatesOnCpuStaged(*GetDeviceInterface(DeviceType::CPU),
                                      descriptors + first, index - first);
      }
    }
  }

  int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& session_options) const override {
    return GetKvCacheQuantizationBits(session_options, to_string(GetType()));
  }

  void Synchronize() override {}

  // Allocator pointers are raw device addresses, so a tensor can bind a row of a fixed-state bank
  // at a byte offset. This lets the pool bind banks in place instead of gathering and staging
  // every state tensor with a blocking copy on each step.
  bool SupportsOffsetTensorViews() const override { return true; }

 private:
  LogitReductions reductions_;

  void RunStateReplay(OrtSession& session, const StateUpdateReplayDesc& descriptor) {
    if (descriptor.element_size != sizeof(float) || descriptor.channel_count == 0 ||
        descriptor.channel_count > 65535 || descriptor.key_head_count == 0 ||
        descriptor.key_head_count > descriptor.channel_count ||
        descriptor.channel_count % descriptor.key_head_count ||
        descriptor.state_width != 128 || descriptor.key_width != 128 ||
        descriptor.capacity == 0 || descriptor.capacity > 7 ||
        descriptor.kept_count == 0 || descriptor.kept_count > descriptor.capacity)
      throw std::invalid_argument("AMDGPU replay requires a valid FP32 head-128 compact descriptor.");
    const auto backing = [&](const auto& view, uint64_t elements) {
      auto buffer = std::dynamic_pointer_cast<GpuMemory>(view.BackingBuffer());
      if (!buffer || buffer->ort_allocator_ != ort_allocator_ || !buffer->p_device_ ||
          buffer->size_in_bytes_ % sizeof(float) || view.ByteOffset() % sizeof(float) ||
          buffer->size_in_bytes_ / sizeof(float) > INT32_MAX ||
          view.ByteOffset() > buffer->size_in_bytes_ ||
          view.size() > buffer->size_in_bytes_ - view.ByteOffset() ||
          view.size() / sizeof(float) < elements)
        throw std::invalid_argument("AMDGPU replay requires valid views of this allocator's buffers.");
      return buffer;
    };
    const uint64_t state_elements = descriptor.channel_count * descriptor.state_width * descriptor.key_width;
    auto source = backing(descriptor.source_state, state_elements);
    auto destination = backing(descriptor.destination_state, state_elements);
    auto capsule = backing(descriptor.decay, descriptor.capacity * descriptor.channel_count);
    if (backing(descriptor.key, descriptor.capacity * descriptor.key_head_count * descriptor.key_width) != capsule ||
        backing(descriptor.delta, descriptor.capacity * descriptor.channel_count * descriptor.state_width) != capsule)
      throw std::invalid_argument("AMDGPU replay capsule sections must share a backing.");
    RunStateReplayGraph(session, descriptor, *source, *capsule, *destination);
  }

 public:
  static std::unique_ptr<OrtSession> CreateReplaySession(const OrtSessionOptions& model_options) {
    // ORT 1.31's Model Editor path does not load plugin custom-op schemas.
    // Like GetTrivialModel(), embed a single-node ONNX graph: com.amd replay,
    // three dynamic float vectors, int64 metadata[11], output shaped like destination.
    // clang-format off
      static constexpr uint8_t model[]{
        0x08, 0x0a, 0x3a, 0xb2, 0x02, 0x0a, 0x67, 0x0a, 0x0c, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x5f,
        0x73, 0x74, 0x61, 0x74, 0x65, 0x0a, 0x07, 0x63, 0x61, 0x70, 0x73, 0x75, 0x6c, 0x65, 0x0a, 0x11,
        0x64, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x73, 0x74, 0x61, 0x74,
        0x65, 0x0a, 0x08, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x12, 0x0e, 0x72, 0x65, 0x70,
        0x6c, 0x61, 0x79, 0x65, 0x64, 0x5f, 0x73, 0x74, 0x61, 0x74, 0x65, 0x22, 0x18, 0x47, 0x61, 0x74,
        0x65, 0x64, 0x44, 0x65, 0x6c, 0x74, 0x61, 0x4e, 0x65, 0x74, 0x53, 0x74, 0x61, 0x74, 0x65, 0x52,
        0x65, 0x70, 0x6c, 0x61, 0x79, 0x3a, 0x07, 0x63, 0x6f, 0x6d, 0x2e, 0x61, 0x6d, 0x64, 0x12, 0x06,
        0x72, 0x65, 0x70, 0x6c, 0x61, 0x79, 0x5a, 0x25, 0x0a, 0x0c, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65,
        0x5f, 0x73, 0x74, 0x61, 0x74, 0x65, 0x12, 0x15, 0x0a, 0x13, 0x08, 0x01, 0x12, 0x0f, 0x0a, 0x0d,
        0x12, 0x0b, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x5f, 0x73, 0x69, 0x7a, 0x65, 0x5a, 0x21, 0x0a,
        0x07, 0x63, 0x61, 0x70, 0x73, 0x75, 0x6c, 0x65, 0x12, 0x16, 0x0a, 0x14, 0x08, 0x01, 0x12, 0x10,
        0x0a, 0x0e, 0x12, 0x0c, 0x63, 0x61, 0x70, 0x73, 0x75, 0x6c, 0x65, 0x5f, 0x73, 0x69, 0x7a, 0x65,
        0x5a, 0x2f, 0x0a, 0x11, 0x64, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x5f,
        0x73, 0x74, 0x61, 0x74, 0x65, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a, 0x12, 0x12,
        0x10, 0x64, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x73, 0x69, 0x7a,
        0x65, 0x5a, 0x16, 0x0a, 0x08, 0x6d, 0x65, 0x74, 0x61, 0x64, 0x61, 0x74, 0x61, 0x12, 0x0a, 0x0a,
        0x08, 0x08, 0x07, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x0b, 0x62, 0x2c, 0x0a, 0x0e, 0x72, 0x65, 0x70,
        0x6c, 0x61, 0x79, 0x65, 0x64, 0x5f, 0x73, 0x74, 0x61, 0x74, 0x65, 0x12, 0x1a, 0x0a, 0x18, 0x08,
        0x01, 0x12, 0x14, 0x0a, 0x12, 0x12, 0x10, 0x64, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x61, 0x74, 0x69,
        0x6f, 0x6e, 0x5f, 0x73, 0x69, 0x7a, 0x65, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x15, 0x42, 0x0b, 0x0a,
        0x07, 0x63, 0x6f, 0x6d, 0x2e, 0x61, 0x6d, 0x64, 0x10, 0x01};
    // clang-format on
    auto options = model_options.Clone();
    return OrtSession::Create(GetOrtEnv(), model, sizeof(model), options.get());
  }

 private:
  void RunStateReplayGraph(OrtSession& session, const StateUpdateReplayDesc& descriptor,
                           const GpuMemory& source, const GpuMemory& capsule, const GpuMemory& destination) {
    const auto tensor = [&](const GpuMemory& buffer) {
      const std::array<int64_t, 1> shape{static_cast<int64_t>(buffer.size_in_bytes_ / sizeof(float))};
      return OrtValue::CreateTensor(*ort_memory_info_, buffer.p_device_, buffer.size_in_bytes_,
                                    shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    };
    auto source_tensor = tensor(source);
    auto capsule_tensor = tensor(capsule);
    auto destination_tensor = tensor(destination);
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
    auto cpu_memory = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto metadata_tensor =
        OrtValue::CreateTensor(*cpu_memory, metadata.data(), sizeof(metadata),
                               metadata_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    auto binding = OrtIoBinding::Create(session);
    binding->BindInput("source_state", *source_tensor);
    binding->BindInput("capsule", *capsule_tensor);
    binding->BindInput("destination_state", *destination_tensor);
    binding->BindInput("metadata", *metadata_tensor);
    binding->BindOutput("replayed_state", *destination_tensor);
    session.Run(nullptr, *binding);
  }

  std::mutex replay_mutex_;
  Ort::Allocator* ort_allocator_{};
  const OrtMemoryInfo* ort_memory_info_{};
  // Host-accessible allocator, set by InitDeviceAllocators when the EP advertises one.
  Ort::Allocator* ort_pinned_allocator_{};
  int device_id_{};
};

// Inputs-only interface: allocations come from the host-accessible allocator, everything else
// delegates to the base AMDGPU interface. Updates run on the CPU in place.
struct PinnedInputsImpl : DeviceInterface {
  explicit PinnedInputsImpl(InterfaceImpl& base) : base_{base} {}

  DeviceType GetType() const override { return DeviceType::AMDGPU; }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override { base_.InitOrt(api, allocator); }
  Ort::Allocator& GetAllocator() override { return *base_.PinnedAllocator(); }
  Ort::Allocator* GetHostAccessibleAllocator() override { return base_.PinnedAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return base_.GetMemoryInfo(); }
  std::string GetExecutionProviderName() const override { return base_.GetExecutionProviderName(); }
  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    base_.ShapeInitSessionProviderOptions(init_options, user_options);
  }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<PinnedMemory>(size, base_.PinnedAllocator());
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
    return std::make_shared<PinnedMemory>(p, size, base_.PinnedAllocator());
  }

  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override { return base_.CreateGreedy(params); }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override { return base_.CreateBeam(params); }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return base_.CreateKeyValueCache(state);
  }
  int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& session_options) const override {
    return base_.GetKeyValueCacheQuantizationBits(session_options);
  }
  void Synchronize() override { base_.Synchronize(); }

  // Use a device cast when the base interface provides one. Otherwise cast on the CPU: pinned
  // allocations are host-accessible, so the CPU converts in place at the same addresses.
  bool Cast(void* input, void* output, ONNXTensorElementDataType input_type,
            ONNXTensorElementDataType output_type, size_t element_count) override {
    if (base_.Cast(input, output, input_type, output_type, element_count)) {
      return true;
    }
    return GetDeviceInterface(DeviceType::CPU)->Cast(input, output, input_type, output_type, element_count);
  }

  // In-place CPU updates on the pinned buffer. Delegate to the CPU interface and report
  // success so the caller skips its copy-back path.
  bool UpdatePositionIds(void* position_ids, int batch_beam_size, int total_length,
                         int new_kv_length, ONNXTensorElementDataType type) override {
    return GetDeviceInterface(DeviceType::CPU)->UpdatePositionIds(position_ids, batch_beam_size, total_length, new_kv_length, type);
  }
  bool UpdateAttentionMask(void* next_mask_data, void* mask_data, int batch_beam_size, int new_kv_length,
                           int total_length, int max_length, bool update_only,
                           ONNXTensorElementDataType type) override {
    return GetDeviceInterface(DeviceType::CPU)->UpdateAttentionMask(next_mask_data, mask_data, batch_beam_size, new_kv_length, total_length, max_length, update_only, type);
  }

  InterfaceImpl& base_;
};

}  // namespace AMDGPU

static std::unique_ptr<AMDGPU::InterfaceImpl> g_amdgpu_device;
static std::unique_ptr<AMDGPU::PinnedInputsImpl> g_amdgpu_pinned_inputs;

// Live Models sharing the process-global AMDGPU interface singleton. Several can be alive at once
// (e.g. a target + draft decoder pair), so the full teardown must run only when the last one goes away.
//
// Unsynchronized, mirroring the DML interface (g_dml_device) and its assumption of a serialized Model
// lifecycle; it shares the same limitation, where overlapping lifetimes (e.g. the C# GC finalizer
// thread) can race this counter.
static int g_amdgpu_model_refcount = 0;

void AcquireAMDGPUInterface() {
  ++g_amdgpu_model_refcount;
}

bool HasLiveAMDGPUModel() {
  return g_amdgpu_model_refcount > 0;
}

DeviceInterface* GetAMDGPUInterface() {
  if (!g_amdgpu_device)
    g_amdgpu_device = std::make_unique<AMDGPU::InterfaceImpl>();
  return g_amdgpu_device.get();
}

void ResetAMDGPUInterfaceAllocatorState() {
  // Null the cached allocator pointers in place without destroying the singleton (it is p_device_ for
  // the model's lifetime). Called per session, in lockstep with the per-session device_allocators_
  // reset, so the next InitOrt (which asserts !ort_allocator_) and InitDeviceAllocators rebind cleanly.
  if (g_amdgpu_device)
    g_amdgpu_device->ResetOrt();
}

bool PrepareAMDGPUFullRowReduction(DeviceInterface& device, ONNXTensorElementDataType type, int vocab_size, int k) {
  return g_amdgpu_device.get() == &device && g_amdgpu_device->PrepareReduction(type, vocab_size, k);
}

std::unique_ptr<OrtSession> CreateAMDGPUReplaySession(const OrtSessionOptions& model_options) {
  return AMDGPU::InterfaceImpl::CreateReplaySession(model_options);
}

void ReplayAMDGPUStateUpdates(DeviceInterface& device, OrtSession* session,
                              std::span<const StateUpdateReplayDesc> descriptors) {
  static_cast<AMDGPU::InterfaceImpl&>(device).ReplayStateUpdates(session, descriptors.data(), descriptors.size());
}

void CloseAMDGPUInterface() {
  // Release this model's hold; only the last model standing runs the real teardown. Freeing the shared
  // singleton while another AMDGPU model is alive would dangle its p_device_.
  if (g_amdgpu_model_refcount > 0)
    --g_amdgpu_model_refcount;
  if (g_amdgpu_model_refcount > 0)
    return;

  // Full per-model teardown, mirroring the DML path's CloseDmlInterface(). The plugin caches a
  // process-global device + OrtEnv-shared allocators; leaving them alive after a GPU hang lets the
  // next model dereference a stale handle on a dead device.

  // Step 1: drop genai's references to the device allocator + init session.
  auto& allocator = GetOrtGlobals()->device_allocators_[static_cast<int>(DeviceType::AMDGPU)];
  allocator.allocator_.reset();
  allocator.session_.reset();
  allocator.session_options_.reset();
  allocator.host_accessible_allocator_ = nullptr;
  allocator.device_id_ = 0;

  // Step 2: destroy the interface singletons.
  g_amdgpu_pinned_inputs.reset();
  g_amdgpu_device.reset();

  // Step 3: release the OrtEnv-shared allocators and unregister the EP library, but only when genai
  // owns the registration (a host that pre-registered it keeps both). Both live behind one ownership
  // gate in ReleaseOwnedUmbrellaEp. Steps 1-2 are unconditional — they reset genai's own state.
  // Live context here (called from ~Model, not shutdown), so resolving env + flag via the global
  // accessors is safe.
  AMDGPUExecutionProvider::ReleaseOwnedUmbrellaEp(GetOrtEnv(), GetOrtGlobals()->amdgpu_owns_ep_registration_);
}

namespace AMDGPU {

DeviceInterface* InterfaceImpl::GetHostAccessibleDevice() {
  if (!ort_pinned_allocator_)
    return nullptr;
  if (!g_amdgpu_pinned_inputs)
    g_amdgpu_pinned_inputs = std::make_unique<PinnedInputsImpl>(*this);
  return g_amdgpu_pinned_inputs.get();
}

}  // namespace AMDGPU

}  // namespace Generators
