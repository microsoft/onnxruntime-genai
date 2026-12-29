// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include <algorithm>  // for std::copy
#include <assert.h>
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>  // for std::remove_const_t
#include <utility>
#include "config.h"
#include "span.h"
#include "models/onnxruntime_api.h"  // for ONNXTensorElementDataType
#include "provider_options.h"        // for ProviderOptions
#include "vmm_page.h"
namespace Ort {
struct Allocator;
}

namespace Generators {
struct Search;
struct Sequences;
struct GeneratorParams;
struct Config;
struct State;
struct KeyValueCache;
struct PositionInputs;
struct DeviceInterface;

// A DeviceBuffer is an abstract interface to a block of device memory (can be cuda/dml/cpu memory)
// Note: For a CPU DeviceBuffer, there's only one block of memory on CPU, the copy methods are no-ops
// Do not use DeviceBuffer directly, use a DeviceSpan (the Allocate/WrapMemory methods return DeviceSpans)
struct DeviceBuffer : std::enable_shared_from_this<DeviceBuffer> {
  virtual ~DeviceBuffer() {}
  virtual const char* GetType() const = 0;  // Returns "cuda" "cuda_cpu" "directml" etc

  virtual void AllocateCpu() = 0;      // Allocates p_cpu_ if necessary (using appropriate memory type for interop)
  virtual void CopyDeviceToCpu() = 0;  // Allocates p_cpu_ if necessary and copies p_device_ memory into it
  virtual void CopyCpuToDevice() = 0;
  // Uploads only [begin_bytes, begin_bytes + size_in_bytes) of the CPU memory. Backends without a ranged
  // upload fall back to uploading the whole buffer, which contains that range.
  virtual void CopyCpuRangeToDevice(size_t /*begin_bytes*/, size_t /*size_in_bytes*/) { CopyCpuToDevice(); }
  virtual void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) = 0;
  virtual void Zero() = 0;  // Zero out the device memory
  virtual void CopyFromCpu(const void* source, size_t size_in_bytes) {
    assert(size_in_bytes == size_in_bytes_);
    AllocateCpu();
    std::memcpy(p_cpu_, source, size_in_bytes);
    CopyCpuToDevice();
  }

  uint8_t* p_device_{};
  uint8_t* p_cpu_{};
  size_t size_in_bytes_{};
};

// A DeviceSpan is how a DeviceBuffer is used. It can be thought of as a std::span for device memory with
// utilities to interop with CPU memory. It is what Allocate<T> returns and what should be passed around by value.
template <typename T>
struct DeviceSpan {
  DeviceSpan() = default;
  DeviceSpan(std::shared_ptr<DeviceBuffer>&& memory)
      : p_device_memory_{std::move(memory)}, begin_{}, length_{p_device_memory_->size_in_bytes_ / sizeof(T)} {}

  bool empty() const { return length_ == 0; }
  size_t size() const { return length_; }

  operator DeviceSpan<const T>() const {
    return p_device_memory_ ? DeviceSpan<const T>(*p_device_memory_, begin_, length_) : DeviceSpan<const T>{};
  }

  DeviceSpan<T> subspan(size_t begin, size_t length) { return DeviceSpan<T>(*p_device_memory_, begin_ + begin, length); }

  // True if both spans are views of the same allocation, so that pointer arithmetic between them is meaningful
  bool SameBufferAs(const DeviceSpan<T>& other) const { return p_device_memory_ == other.p_device_memory_; }

  DeviceBuffer& GetBuffer() const { return *p_device_memory_; }
  std::shared_ptr<DeviceBuffer> BackingBuffer() const { return p_device_memory_; }
  size_t ByteOffset() const { return begin_ * sizeof(T); }

  // Return the device accessible memory. Should only be done in device specific code, as it's not CPU accessible
  std::span<T> Span() const { return std::span<T>{reinterpret_cast<T*>(p_device_memory_->p_device_) + begin_, length_}; }

  // Return the CPU accessible memory, allocating if necessary (note, to get the current device memory on CPU, use 'CopyDeviceToCpu' instead)
  std::span<T> CpuSpan() {
    p_device_memory_->AllocateCpu();
    return std::span<T>{reinterpret_cast<T*>(p_device_memory_->p_cpu_) + begin_, length_};
  }

  // Copy device memory to CPU memory and return the CPU accessible memory
  std::span<T> CopyDeviceToCpu() {
    p_device_memory_->CopyDeviceToCpu();
    return std::span<T>{reinterpret_cast<T*>(p_device_memory_->p_cpu_) + begin_, length_};
  }

  // Copy CPU memory to device memory, typically used after calling CpuSpan or CopyDeviceToCpu to update the device memory with the modifications made
  void CopyCpuToDevice() { p_device_memory_->CopyCpuToDevice(); }

  // Like CopyCpuToDevice, but uploads only this span's range of the buffer. Every CPU-side modification must lie
  // inside the span; use it for a small active subspan of a large reused buffer.
  void CopyCpuRangeToDevice() { p_device_memory_->CopyCpuRangeToDevice(begin_ * sizeof(T), length_ * sizeof(T)); }

  void CopyFromCpu(std::span<const T> source) {
    assert(source.size() == size());
    p_device_memory_->CopyFromCpu(source.data(), source.size_bytes());
  }

  // Zero out the device memory
  void Zero() { p_device_memory_->Zero(); }

  void CopyFrom(const DeviceSpan<const T>& source) {
    assert(source.size() == size());  // Spans must be the same size to copy
    p_device_memory_->CopyFrom(begin_ * sizeof(T), *source.p_device_memory_, source.begin_ * sizeof(T), length_ * sizeof(T));
  }

 private:
  DeviceSpan(DeviceBuffer& memory, size_t begin, size_t length)
      : p_device_memory_{memory.shared_from_this()}, begin_{begin}, length_{length} {}

  std::shared_ptr<DeviceBuffer> p_device_memory_;
  size_t begin_{}, length_{};  // Subspan of p_device_memory_, relative to original memory block
  template <typename U>
  friend struct DeviceSpan;  // All DeviceSpans are friends
};

struct ValidTokenRange {
  size_t begin{};
  size_t end{};

  constexpr size_t size() const noexcept { return begin < end ? end - begin : 0; }
  constexpr bool empty() const noexcept { return begin >= end; }

  constexpr void ValidateForInputSize(size_t num_tokens) const {
    if (begin > end || end > num_tokens) {
      throw std::runtime_error("valid_token_range is out of bounds for input_ids");
    }
  }

  constexpr ValidTokenRange Slice(size_t offset, size_t width) const noexcept {
    const size_t start = std::min(std::max(begin, offset), offset + width);
    const size_t stop = std::min(std::max(end, offset), offset + width);
    return {start - offset, stop - offset};
  }
};

struct PositionInputs {
  virtual ~PositionInputs() = default;
  virtual void Add() = 0;
  virtual void Update(DeviceSpan<int32_t> next_tokens, int total_length, int new_length) = 0;
  virtual void RewindTo(size_t index) = 0;
  virtual OrtValue* GetRotaryPositionIds() { return nullptr; }
  virtual void SetRotaryPositionIds(OrtValue* positions) { (void)positions; }
  virtual void PreparePrefill(size_t /*num_tokens*/, ValidTokenRange /*valid_range*/) {}
  virtual void PreparePrefillBatch(std::span<const size_t> /*row_valid_lengths*/) {}
  virtual void UpdatePrefillWindow(DeviceSpan<int32_t> window_tokens,
                                   ValidTokenRange /*window_valid*/,
                                   int total_length,
                                   int new_length) {
    Update(window_tokens, total_length, new_length);
  }
};

struct BatchedSamplerState {
  virtual ~BatchedSamplerState() = default;
};

struct BatchedSamplingParams {
  int k{};
  float p{};
  float temperature{};
};

// Owns the reusable workspace for sampling Engine requests as a batch. Each request keeps the
// state returned by CreateState so its random stream is independent of scheduler batch order.
struct BatchedSampler {
  virtual ~BatchedSampler() = default;

  virtual std::unique_ptr<BatchedSamplerState> CreateState(uint64_t random_seed) = 0;
  // Restarts an existing state's stream from `random_seed` without releasing or reacquiring any
  // pooled resource the state holds, so a per-turn reseed neither leaks nor churns sampler slots.
  virtual void ReseedState(BatchedSamplerState& state, uint64_t random_seed) = 0;
  virtual bool OwnsState(const BatchedSamplerState& state) const = 0;
  virtual bool SupportsTransactions() const { return false; }
  virtual void SaveStateForTransaction(std::span<BatchedSamplerState* const> /*states*/) {
    throw std::logic_error("Batched sampler does not support transactions.");
  }
  virtual void RestoreStateForTransaction() {
    throw std::logic_error("Batched sampler does not support transactions.");
  }
  virtual void CommitStateForTransaction() noexcept {}
  virtual DeviceSpan<int32_t> Sample(std::span<DeviceSpan<float>> scores,
                                     std::span<const BatchedSamplingParams> params,
                                     std::span<BatchedSamplerState* const> states,
                                     int vocab_size) = 0;
};

enum struct DeviceType {
  CPU,
  CUDA,
  DML,
  WEBGPU,
  QnnHtp,
  QnnGpu,
  OpenVINO,
  NvTensorRtRtx,
  RyzenAI,
  AMDGPU,
  VitisAI,
  MAX
};

DeviceInterface* GetDeviceInterface(DeviceType type);
std::unique_ptr<PositionInputs> CreateStandardPositionInputs(State& state,
                                                             DeviceSpan<int32_t> sequence_lengths,
                                                             const std::string& attention_mask_name);

// One windowed state tensor for DeviceInterface::CopyStateSlots: `base` is the start of the whole
// [W, ...] buffer and `slot_bytes` is the size of one window slot.
struct StateSlotDesc {
  uint8_t* base;
  uint64_t slot_bytes;

  bool operator==(const StateSlotDesc& other) const {
    return base == other.base && slot_bytes == other.slot_bytes;
  }

  bool operator!=(const StateSlotDesc& other) const {
    return !(*this == other);
  }
};

enum class StateUpdateReplayKind : uint32_t {
  CausalConv = 1,
  GatedDeltaNet = 2,
  Snapshot = 3,
  Indexer = 4,
};

inline constexpr size_t kMaxStateUpdateReplayIndices = 32;
inline constexpr size_t kMaxTableRowCompactionPairs = 32;

struct StateUpdateReplayDesc {
  // DeviceSpan preserves the backing-buffer identity, byte offset, byte length, and lifetime
  // without assuming that the device exposes an addressable pointer.
  DeviceSpan<const uint8_t> source_state;
  DeviceSpan<uint8_t> destination_state;
  DeviceSpan<const uint8_t> value;
  DeviceSpan<const uint8_t> decay;
  DeviceSpan<const uint8_t> key;
  DeviceSpan<const uint8_t> delta;
  uint64_t channel_count;
  uint64_t state_width;
  uint64_t key_width;
  uint64_t key_head_count;
  uint32_t capacity;
  uint32_t kept_count;
  uint32_t element_size;
  StateUpdateReplayKind kind;
  DeviceSpan<const uint8_t> source_aux_state;
  DeviceSpan<uint8_t> destination_aux_state;
  DeviceSpan<const uint8_t> source_lengths;
  DeviceSpan<uint8_t> destination_lengths;
  uint64_t state_capacity;
  uint64_t aux_capacity;
  uint32_t compress_ratio;
  uint8_t use_accepted_indices{};
  std::array<uint8_t, kMaxStateUpdateReplayIndices> accepted_indices{};
};

struct TableRowCompactionDesc {
  void* base{};
  uint64_t row_bytes{};
  uint32_t pair_count{};
  std::array<uint32_t, kMaxTableRowCompactionPairs> dst_rows{};
  std::array<uint32_t, kMaxTableRowCompactionPairs> src_rows{};
};

// Increment whenever a layout the add-on boundary depends on changes: DeviceInterface's virtual
// layout, or the virtual or data layout of any type constructed by, passed to, or returned across
// that boundary (DeviceBuffer, Search, BatchedSampler, BatchedSamplerState, GeneratorParams, Config,
// State, PositionInputs, or KeyValueCache). Dynamically loaded add-ons must report this exact version
// before the host can safely call through the C++ interface.
// Version 15: DeviceInterface gained AllocatePinnedHost, CopyDeviceToHost and CopyHostToDevice.
// Version 16: DeviceInterface gained SelectDevice.
// Version 17: Config::Model gained the qwen4_graph member, which changed the layouts of Config::Model and Config.
// Version 18: DeviceBuffer::CopyCpuRangeToDevice shifted the virtual slots that follow CopyCpuToDevice.
// Version 19: Config::Model::Qwen4Graph gained max_batch_size, which changed the layouts of Config::Model and Config.
// Version 20: Config gained memory budget/headroom settings; DeviceInterface gained sampler startup-byte sizing.
// Version 21: Config::Engine::DynamicBatching gained host/device media budgets, changing Config's layout.
// Version 22: Config's decoder/drafter layouts gained GGUF initializer mappings.
// Version 23: Config::Model::Embedding gained shared_initializers, changing the layouts of Config::Model and Config.
// Version 24: DeviceInterface gained CUDA VMM/elastic MoE/integrated-GPU hooks, Search gained CommitTokens, and Config layout expanded for DFlash2/embedding.
// Version 25: Config::Model::Qwen4Graph layout expanded for multi-GPU stage partitioning and active-row decode.
// Version 26: Config::Model::Qwen4Graph::Prefill gained max_chunk and Config::RuntimeProfile's model overlay gained
//             qwen4_graph_prefill, changing the layouts of Config::Model and Config.
// Version 27: DeviceInterface gained GetDedicatedMemoryInfo, shifting the virtual slots that follow GetAvailableMemory.
// Version 28: Config::Model::Decoder gained the kv_cache (runtime KV cache format) member, changing Config's layout.
// Version 29: State, PositionInputs, and KeyValueCache gained explicit prefill and windowed cache lifecycle methods.
// Version 30: Config::Model::Decoder gained allow_zero_selected_logits, changing Config's layout.
// Version 31: Config::Model::Decoder::Inputs gained deferred state-update input names.
// Version 32: Sequences gained encoder/decoder prompt boundary tracking, changing Search's layout.
// Version 33: UBTree speculative tree support (StateUpdateReplayDesc accepted_indices, CompactTableRows, Config).
// Version 34: State gained BindNamedInputs, changing its virtual layout.
// Version 35: DeviceInterface gained GetKeyValueCacheBlockSize.
// Version 36: DeviceInterface gained UsesInitSessionAllocator, shifting the virtual slots that follow
//             ShapeInitSessionProviderOptions.
// Version 37: Config::Model::Decoder::StateUpdate gained transitions_per_token and the runtime profile model overlay
//             gained mtp_enabled, changing Config's layout.
// Version 38: Config::Model::Dflash2 gained the multi-request draft limits and context_only_steps.
// Version 39: Config::Model::Qwen4Graph::Prefill and the runtime profile overlay gained min_chunk, changing Config's layout.
// Version 40: DeviceInterface gained CreateHostExchange.
// Version 41: Config::Model::Qwen4Graph and the runtime profile overlay gained host_embedding, changing Config's layout.
inline constexpr uint32_t kDeviceInterfaceVersion = 41;

// Dedicated (device-local) memory of a GPU whose combined memory also counts shared system memory, such as a WDDM GPU
// on Windows. available_bytes is unset when the device-local budget and usage could not be queried.
struct DedicatedDeviceMemory {
  size_t total_bytes{};
  std::optional<size_t> available_bytes;
};

// Throws unless a dynamically loaded add-on reports exactly kDeviceInterfaceVersion.
inline void CheckDeviceInterfaceVersion(uint32_t addon_version) {
  if (addon_version != kDeviceInterfaceVersion)
    throw std::runtime_error("CUDA add-on interface version mismatch: expected " +
                             std::to_string(kDeviceInterfaceVersion) + ", got " + std::to_string(addon_version) +
                             "; install a matching onnxruntime-genai-cuda package");
}

// Lets the host queue device work before it knows the work's input. The device passes data to the host in the middle of the
// queue (publish), and waits further back until the host has written what follows from it (gate). What the host does in
// between then runs next to the device, and a launch costs no idle time. One ticket, never zero, names one such exchange;
// tickets must differ from one exchange to the next. All offsets are into Host().
struct HostExchange {
  struct Copy {
    void* device;
    size_t host_offset;
    size_t bytes;  // a multiple of 4, as are the addresses
  };
  static constexpr size_t kMaxCopies = 4;

  virtual ~HostExchange() = default;
  virtual std::span<uint8_t> Host() = 0;
  // Queues copies to the host. AwaitPublish() returns when they are there, whatever is queued behind them.
  virtual void QueuePublish(std::span<const Copy> copies, uint32_t ticket) = 0;
  virtual void AwaitPublish(uint32_t ticket) = 0;
  // Queues a wait for OpenGate() and then copies to the device. Until the gate is open, the host must not synchronize with
  // the device. A gate that waits for half a second gives up and copies nothing, see GateTimedOut().
  virtual void QueueGate(std::span<const Copy> copies, uint32_t ticket) = 0;
  virtual void OpenGate(uint32_t ticket) noexcept = 0;
  // Once the device has passed the gate: whether what is queued behind it ran without the host's input.
  virtual bool GateTimedOut(uint32_t ticket) const noexcept = 0;
};

struct DeviceInterface {
  virtual ~DeviceInterface() {}

  virtual DeviceType GetType() const = 0;
  virtual void InitOrt(const OrtApi& api, Ort::Allocator& allocator) = 0;
  virtual Ort::Allocator& GetAllocator() = 0;
  virtual std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const = 0;

  // The execution provider name used when configuring session options for the trivial init
  // session (see 'SetProviderSessionOptions'), e.g. "cuda", "DML", "QNN".
  virtual std::string GetExecutionProviderName() const = 0;

  // Host-accessible (CPU-writable, GPU-readable) allocator for decode inputs, if the device
  // supports it. Null default -> callers keep the current device-memory path.
  virtual Ort::Allocator* GetHostAccessibleAllocator() { return nullptr; }

  // Inputs-only interface backed by that allocator, or the device itself when all its memory is host accessible, so
  // the decode inputs are updated in place. Null default -> callers keep the current device-memory path.
  virtual DeviceInterface* GetHostAccessibleDevice() { return nullptr; }

  // Called once after the device allocator is created, so a device that offers additional
  // allocators (e.g. host-accessible memory) can set them up. The default sets up nothing.
  // `device_id` is the id the device allocator was created on.
  virtual void InitDeviceAllocators(const ProviderOptions* /*user_options*/, int /*device_id*/) {}

  // Id of the EP device this interface's allocators should bind to. 0 unless the device resolves a
  // specific one from EP metadata.
  virtual int GetDeviceId(const ProviderOptions* /*user_options*/) { return 0; }

  template <typename T>
  DeviceSpan<T> Allocate(size_t count) { return DeviceSpan<T>(AllocateBase(sizeof(T) * count)); }
  virtual std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) = 0;

  // Wraps an existing memory block, useful for tensors. Use WrapTensor for OrtValue vs calling this directly
  template <typename T>
  DeviceSpan<T> WrapMemory(std::span<T> memory) { return DeviceSpan<T>(WrapMemoryBase(const_cast<std::remove_const_t<T>*>(memory.data()), memory.size_bytes())); }
  virtual std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) = 0;

  virtual std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) = 0;
  virtual std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) = 0;
  virtual std::unique_ptr<BatchedSampler> CreateBatchedSampler(size_t /*max_batch_size*/,
                                                               int /*vocab_size*/) { return {}; }
  virtual size_t GetBatchedSamplerInitialAllocationBytes(size_t /*max_batch_size*/) const { return 0; }

  virtual void Synchronize() = 0;  // Synchronize the device, typically used for timing or debugging

  virtual bool Cast(void* /*input*/, void* /*output*/, ONNXTensorElementDataType /*input_type*/, ONNXTensorElementDataType /*output_type*/, size_t /*element_count*/) { return false; }

  virtual bool UpdatePositionIds(void* /*position_ids*/, int /*batch_beam_size*/, int /*total_length*/, int /*new_kv_length*/, ONNXTensorElementDataType /*type*/) { return false; }
  virtual bool UpdateAttentionMask(void* /*next_mask_data*/, void* /*mask_data*/, int /*batch_beam_size*/, int /*new_kv_length*/, int /*total_length*/, int /*max_length*/, bool /*update_only*/, ONNXTensorElementDataType /*type*/) { return false; }
  virtual void LaunchAddLogitsMask(float* /*batch_logits*/, int /*batch_beam_size*/, int /*vocab_size*/, const uint32_t* /*logits_mask*/) { assert(false); }

  virtual void UpdateCacheIndirection(int32_t* /*tgt_indir_cache*/, const int32_t* /*src_indir_cache*/, const int32_t* /*beam_ids*/, int /*batch_size*/, int /*beam_width*/, int /*input_seq_length*/, int /*max_seq_length*/, int /*current_length*/) { assert(false); }
  virtual void ReorderPastStates(void* /*out_buffer*/, const void* /*in_buffer*/, int /*batch_size*/, int /*num_heads*/, int /*max_length*/, int /*head_size*/, int /*chunk_size*/) { assert(false); }
  virtual void CopyCrossQK(float* /*cross_qk_buffer_data*/, void** /*qk_layer_pointers*/, int /*token_index*/, int /*batch_beam_size*/, int /*num_layers*/, int /*num_heads*/, int /*num_alignment_heads*/, const int* /*alignment_heads*/, int /*frames*/, int /*max_length*/, int /*sequence_length*/) { assert(false); }
  virtual void CopyCrossQK(Ort::Float16_t* /*cross_qk_buffer_data*/, void** /*qk_layer_pointers*/, int /*token_index*/, int /*batch_beam_size*/, int /*num_layers*/, int /*num_heads*/, int /*num_alignment_heads*/, const int* /*alignment_heads*/, int /*frames*/, int /*max_length*/, int /*sequence_length*/) { assert(false); }
  virtual void FinalizeCrossQK(int /*iteration_number*/, int /*context_decoding_len*/, int /*batch_size*/, int /*num_beams*/, int /*max_length*/, int /*num_alignment_heads*/, int /*frames_of_k*/, const float* /*cross_qk_buffer_data*/, float* /*cross_qk_output*/, int /*num_return_sequences*/, const int* /*cache_indir_data*/) { assert(false); }
  virtual void FinalizeCrossQK(int /*iteration_number*/, int /*context_decoding_len*/, int /*batch_size*/, int /*num_beams*/, int /*max_length*/, int /*num_alignment_heads*/, int /*frames_of_k*/, const Ort::Float16_t* /*cross_qk_buffer_data*/, Ort::Float16_t* /*cross_qk_output*/, int /*num_return_sequences*/, const int* /*cache_indir_data*/) { assert(false); }
  virtual void GetAvailableMemory(size_t& /* free_bytes */, size_t& /* total_bytes */) { assert(false); }
  virtual std::optional<DedicatedDeviceMemory> GetDedicatedMemoryInfo() noexcept { return std::nullopt; }
  virtual size_t GetVmmGranularity() const noexcept { return 0; }
  virtual void* VmmReserve(size_t /* bytes */, size_t /* alignment */) { return nullptr; }
  virtual void VmmFree(void* /* va */, size_t /* bytes */) noexcept {}
  // On failure, retains any incompletely cleaned allocation in page. Only an empty page is retryable OOM.
  virtual bool VmmMapPage(void* /* page_va */, size_t /* page_bytes */, VmmPage& /* page */) { return false; }
  // Returns true only when unmapped and released, clearing page. On failure, updates each completed phase.
  virtual bool VmmUnmapPage(void* /* page_va */, size_t /* page_bytes */, VmmPage& /* page */) noexcept { return false; }
  virtual bool HasElasticMoeReclaimApi() const noexcept { return false; }
  virtual uint64_t SetElasticMoeReclaimBytes(uint64_t /* reclaim_bytes */) noexcept { return 0; }
  virtual std::optional<bool> GetIsIntegrated(std::string& error) {
    error = "CUDA integrated-device detection is unavailable";
    return std::nullopt;
  }

  // Allow each EP to shape the trivial init-session ProviderOptions used by EnsureDeviceOrtInit.
  // The default does nothing; EPs that need global singletons configured (e.g. WebGPU) or
  // allocator gating options (e.g. QNN) override this. `user_options` is the user-supplied entry
  // for this provider from config.model.decoder.session_options.provider_options, or nullptr if
  // the user did not provide one.
  virtual void ShapeInitSessionProviderOptions(ProviderOptions& /*init_options*/,
                                               const ProviderOptions* /*user_options*/) const {}

  // Whether EnsureDeviceOrtInit makes this device's allocator with the trivial init session and passes it to InitOrt.
  // A device that returns false gets none of EnsureDeviceOrtInit's calls (InitOrt, GetDeviceId, InitDeviceAllocators,
  // GetHostAccessibleAllocator) and makes the allocator GetAllocator returns itself, for example when its execution
  // provider is appended to a session.
  virtual bool UsesInitSessionAllocator() const { return true; }

  virtual bool SupportsPhi3RopeRewind(const Config& /*config*/) const { return true; }

  virtual void* GetCudaStream() {
    assert(false);
    return nullptr;
  }  // Temporary until we fully factor out providers

  // On-device greedy argmax (top-1) over each of `num_rows` consecutive `vocab_size`-element rows of
  // device `logits` (fp16 or fp32). Writes the resulting token ids to the host buffer `out_tokens`
  // (length `num_rows`). Uses the device's high-performance Top-K kernel so the full logits never
  // leave the GPU -- only the small token ids are copied back. Returns false on devices without an
  // implementation, in which case the caller falls back to a host-side argmax.
  // NOTE: keep this at the end of the struct to avoid shifting the vtable layout (ABI stability).
  virtual bool ArgMax(const void* /*logits*/, ONNXTensorElementDataType /*logits_type*/, int /*num_rows*/, int /*vocab_size*/, int32_t* /*out_tokens*/) { return false; }
  // Compute the per-row top-`k` token ids and their RAW fp32 logit scores (sorted descending),
  // copying only the small k*num_rows results to the host. Used by speculative sampling to build a
  // truncated categorical without a full-vocab device->host copy. Returns false on unsupported
  // devices (caller falls back to a host-side path). Keep last for vtable/ABI stability.
  virtual bool TopKScores(const void* /*logits*/, ONNXTensorElementDataType /*logits_type*/, int /*num_rows*/,
                          int /*vocab_size*/, int /*k*/, int32_t* /*out_tokens*/, float* /*out_scores*/) { return false; }
  // Device-output variant used when a greedy token feeds another device-resident forward before
  // the host needs to inspect it. Keep last for vtable/ABI stability.
  virtual bool ArgMaxDevice(const void* /*logits*/, ONNXTensorElementDataType /*logits_type*/, int /*num_rows*/,
                            int /*vocab_size*/, DeviceSpan<int32_t> /*out_tokens*/) { return false; }
  // Promote one window slot to another for every descriptor in `descs_device` (device memory,
  // `count` entries). A hybrid model has 2 state tensors per layer, so the per-tensor memcpy loop
  // this replaces issues 60+ cudaMemcpyAsync calls on every partial-accept MTP step; each costs a
  // few microseconds of *host* time, which shows up directly as GPU idle. One kernel launch does
  // the same work. Returns false on devices without an implementation.
  // Keep last for vtable/ABI stability.
  virtual bool CopyStateSlots(const void* /*descs_device*/, int /*count*/, int /*src_slot*/,
                              int /*dst_slot*/) { return false; }
  // Creates the conventional (non-paged) model state cache. The selected EP owns cache policy so
  // providers can replace the standard exposed past/present tensor implementation. Keep last for
  // vtable/ABI stability.
  virtual std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) = 0;
  virtual bool ShouldClampZeroLengthKeyValueCacheOutputPlaceholders() const { return false; }
  virtual bool ShouldZeroKeyValueCacheTensors() const { return true; }
  virtual int GetWindowedKeyValueCacheSize(const Config::Model::Decoder& /*decoder*/,
                                           const Config::Search& /*search*/,
                                           int /*max_length*/) const { return 0; }
  virtual bool UsesNonRewindableWindowedKeyValueCache(const Config::Model::Decoder& decoder) const {
    return decoder.sliding_window &&
           decoder.sliding_window->slide_key_value_cache;
  }
  virtual int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& /*session_options*/) const { return 0; }
  virtual size_t GetKeyValueCacheBlockSize(const Config::SessionOptions& /*session_options*/) const { return 0; }
  virtual bool ShouldUseStaticPositionInputsForSharedBuffers(const Config::Model& /*model*/) const { return false; }
#if defined(onnxruntime_genai_cuda_EXPORTS) || defined(ORTGENAI_CUDA_ADDON_COMPILATION)
  virtual DeviceInterface& GetCpuFallbackDevice() = 0;
  virtual std::unique_ptr<PositionInputs> CreatePositionInputs(State& state,
                                                               DeviceSpan<int32_t> sequence_lengths,
                                                               const std::string& attention_mask_name) = 0;
#else
  virtual DeviceInterface& GetCpuFallbackDevice() {
    return *GetDeviceInterface(DeviceType::CPU);
  }
  virtual std::unique_ptr<PositionInputs> CreatePositionInputs(State& state,
                                                               DeviceSpan<int32_t> sequence_lengths,
                                                               const std::string& attention_mask_name) {
    return CreateStandardPositionInputs(state, sequence_lengths, attention_mask_name);
  }
#endif
  // Enqueues the compact fixed-state replay. It must be ordered before any later device work that
  // reads the destination states, and `descs` may be released as soon as the call returns.
  virtual void ReplayStateUpdates(const StateUpdateReplayDesc* /*descs*/, size_t /*count*/) {
    throw std::logic_error("Device does not support compact fixed-state replay.");
  }
  // True for EPs where an OrtValue can bind a tensor view formed by adding a byte offset to the base
  // address returned for persistent device storage.
  virtual bool SupportsOffsetTensorViews() const { return false; }
  // True when allocation, zeroing, ranged copies, tensor binding, and synchronization are qualified
  // to complete fixed-state device work before FixedStatePool publishes a bank flip.
  virtual bool SupportsTransactionalFixedState() const { return false; }
  // True when a `bytes`-sized host mirror of this device's buffers returns to a pool that hands it
  // out again only after its pending host-to-device copy completes. Dropping such a mirror right
  // after an upload never waits for the device, so a caller can take a fresh mirror per upload
  // instead of synchronizing before it reuses one. Keep last for vtable ABI stability.
  virtual bool RecyclesHostMirrorsAfterUpload(size_t /*bytes*/) const { return false; }
  // Default false: no effect — encoder / control-flow graph capture follows the normal per-EP config
  // default. An EP overrides to true to defensively force encoder capture off (see the AMDGPU
  // override for rationale). Keep last for vtable ABI stability.
  virtual bool DisablesEncoderGraphCapture() const { return false; }
  // True when ReplayStateUpdates can reconstruct a partially accepted fixed-state transition.
  virtual bool SupportsCompactStateReplay() const { return false; }
  // True when a CPU session may be handed this interface's tensors directly (see SessionCanAccess):
  // the CPU reads and writes them through their own pointer, and their OrtMemoryInfo names a CPU
  // device. AMDGPU's pinned inputs fail the second test, since ORT tags them with the GPU.
  virtual bool IsHostAccessible() const { return false; }
  // Host storage must remain alive until all enqueued ranged transfers have completed.
  virtual std::shared_ptr<void> AllocatePinnedHost(size_t /*bytes*/) {
    throw std::logic_error("Device does not support pinned host allocation.");
  }
  virtual void CopyDeviceToHost(void* /*host*/, const void* /*device*/, size_t /*bytes*/) {
    throw std::logic_error("Device does not support ranged device-to-host copies.");
  }
  virtual void CopyHostToDevice(void* /*device*/, const void* /*host*/, size_t /*bytes*/) {
    throw std::logic_error("Device does not support ranged host-to-device copies.");
  }
  // Binds the interface to the device ordinal of the EP device the session was appended to, before
  // the device's stream is handed to the EP or its allocator is requested. The default does nothing,
  // for devices with no per-ordinal state. Keep last for vtable ABI stability.
  virtual void SelectDevice(int /*device_id*/) {}
  virtual void CompactTableRows(const TableRowCompactionDesc* descs, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      const auto& d = descs[i];
      auto* bytes = static_cast<uint8_t*>(d.base);
      for (uint32_t p = 0; p < d.pair_count; ++p) {
        if (d.dst_rows[p] == d.src_rows[p]) continue;
        std::memmove(bytes + static_cast<size_t>(d.dst_rows[p]) * d.row_bytes,
                     bytes + static_cast<size_t>(d.src_rows[p]) * d.row_bytes,
                     static_cast<size_t>(d.row_bytes));
      }
    }
  }
  // An exchange over `bytes` of host memory, or null where the device has none. Keep last for vtable ABI stability.
  virtual std::unique_ptr<HostExchange> CreateHostExchange(size_t /*bytes*/) { return nullptr; }
};

// A shared_ptr based type that we expose through our C API should inherit from this type.
// ExternalAddRef must be called when returning an object through the C API
template <typename T>
struct ExternalRefCounted {
  ExternalRefCounted() = default;
  explicit ExternalRefCounted(
      std::shared_ptr<std::atomic<bool>> final_release_pending) noexcept
      : final_release_pending_{std::move(final_release_pending)} {}

  void ExternalAddRef() {
    ExternalReferenceLock lock{*this};
    if (ref_count_ == 0) {
      // Acquire the self-owner before publishing the first reference. If shared_from_this throws,
      // the never-acquired/zero-reference state remains unchanged.
      auto owner = static_cast<T*>(this)->shared_from_this();
      external_owner_ = std::move(owner);
      ref_count_ = 1;
      external_lifecycle_started_ = true;
    } else {
      ++ref_count_;
    }
  }

  void ExternalRelease() noexcept {
    std::shared_ptr<T> released_owner;
    {
      ExternalReferenceLock lock{*this};
      assert(ref_count_ > 0);
      if (--ref_count_ == 0) {
        if (final_release_pending_) {
          final_release_pending_->store(true, std::memory_order_release);
        }
        released_owner = std::move(external_owner_);
      }
    }
    // The self-owner may be the last strong reference. Destroy it only after releasing the member
    // lock so object destruction never runs while code still accesses this object's synchronization.
  }

  // True only after an external lifecycle has started and its final handle has been released.
  // A never-exposed object therefore remains distinct from an abandoned external object.
  bool ExternalReferencesAbandoned() const noexcept {
    ExternalReferenceLock lock{*this};
    return external_lifecycle_started_ && ref_count_ == 0;
  }

 private:
  void LockExternalReferences() const noexcept {
    while (external_reference_lock_.test_and_set(std::memory_order_acquire)) {
#if defined(USE_CXX17) || defined(__APPLE__)
      std::this_thread::yield();
#else
      external_reference_lock_.wait(true, std::memory_order_relaxed);
#endif
    }
  }

  void UnlockExternalReferences() const noexcept {
    external_reference_lock_.clear(std::memory_order_release);
#if !defined(USE_CXX17) && !defined(__APPLE__)
    external_reference_lock_.notify_one();
#endif
  }

  struct ExternalReferenceLock {
    explicit ExternalReferenceLock(const ExternalRefCounted& owner) noexcept
        : owner_{owner} {
      owner_.LockExternalReferences();
    }
    ~ExternalReferenceLock() noexcept {
      owner_.UnlockExternalReferences();
    }

    const ExternalRefCounted& owner_;
  };

  std::shared_ptr<T> external_owner_;  // shared_ptr to ourselves to keep us alive
  std::shared_ptr<std::atomic<bool>> final_release_pending_;
  int ref_count_{};                    // Guarded with external_owner_ and lifecycle state.
  bool external_lifecycle_started_{};  // Distinguishes never exposed from finally released.
  mutable std::atomic_flag external_reference_lock_ = ATOMIC_FLAG_INIT;
};

namespace Location {
struct CPU {};
struct GPU {};
}  // namespace Location

template <typename T>
struct cpu_span : std::span<T> {
  using std::span<T>::span;
  explicit cpu_span(std::span<T> v) : std::span<T>(v) {}
};
template <typename T>
struct gpu_span : std::span<T> {
  using std::span<T>::span;
  explicit gpu_span(std::span<T> v) : std::span<T>(v) {}
};

template <typename T>
void copy(std::span<const T> source, std::span<T> dest) {
  assert(source.size() == dest.size());
  std::copy(source.begin(), source.end(), dest.begin());
}

template <typename T>
std::unique_ptr<T[]> AllocateArray(size_t count, std::span<T>* p_span = nullptr) {
  T* p = new T[count];
  if (p_span)
    *p_span = std::span<T>(p, count);
  return std::unique_ptr<T[]>{p};
}

}  // namespace Generators
