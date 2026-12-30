// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "config_utils.h"
#include "ort_genai_c.h"  // For OGA_EXPORT
#include "interface.h"
#include "dedicated_memory.h"
#include "search.h"
#include "search_cuda.h"
#include "kernels.h"
#include "cuda_topk.h"
#include "models/io/kv_cache.h"
#include <cuda.h>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#else
#include <dlfcn.h>
#if defined(__linux__)
#include <link.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif
#include <algorithm>
#include <atomic>
#include <cassert>
#include <charconv>
#include <cstddef>
#include <cstdarg>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#define strcasecmp _stricmp
#endif

namespace Generators {

static_assert(std::is_trivially_copyable_v<cuda::StateUpdateReplayDescGpu>);
// TreeCompactionReservedBytes sizes the lazily allocated device descriptor array from the host
// descriptor, so the device copy must not be larger.
static_assert(sizeof(cuda::TableRowCompactionDescGpu) <= sizeof(TableRowCompactionDesc));

GenaiInterface* gp_genai{};
Ort::Allocator* ort_allocator_{};
const char* device_label = "cuda";

// The process-wide stream and the device it belongs to (-1 while there is no stream). Every writer holds
// g_stream_mutex. The device id (g_stream_device_id, declared in cuda_common.h) is stored with release semantics only
// after the stream exists, so a reader that loads a non-negative id with acquire semantics can use g_stream without
// taking the mutex.
std::mutex g_stream_mutex;
cuda_stream_holder g_stream;

// Creates the stream on first use and returns the device it belongs to. A negative `requested_device_id` binds a new
// stream to the calling thread's current device. An explicit id also selects that device on the calling thread, and
// is rejected when the existing stream belongs to another device, because every session shares one stream.
int EnsureStream(int requested_device_id) {
  std::lock_guard<std::mutex> lock{g_stream_mutex};
  const int bound_device_id = g_stream_device_id.load(std::memory_order_relaxed);
  if (requested_device_id >= 0) {
    if (bound_device_id >= 0 && bound_device_id != requested_device_id) {
      throw std::runtime_error(
          "CUDA execution provider device_id=" + std::to_string(requested_device_id) +
          " conflicts with the active GenAI CUDA stream on device " + std::to_string(bound_device_id) + ".");
    }
    CUDA_CHECK(cudaSetDevice(requested_device_id));
  }
  if (bound_device_id >= 0) {
    return bound_device_id;
  }

  int device_id = requested_device_id;
  if (device_id < 0) {
    CUDA_CHECK(cudaGetDevice(&device_id));
  }
  g_stream.Create();
  g_stream_device_id.store(device_id, std::memory_order_release);
  return device_id;
}

cudaStream_t GetStream() {
  UseBoundDevice();
  if (g_stream_device_id.load(std::memory_order_acquire) < 0) {
    EnsureStream(-1);
  }
  return g_stream.get();
}

namespace {

// Every WrapMemory() view that touches its host mirror used to pin a fresh buffer with cudaHostAlloc
// and release it with cudaFreeHost, several times per decode step. Both calls are slow and
// cudaFreeHost also waits for the device, so small mirrors are recycled instead. A mirror released
// while a host-to-device copy from it may still be queued is only reused once an event recorded
// behind that copy has completed.
//
// Release never waits for the device. A mirror that does not fit under the retention limits is
// parked in an overflow list, where Acquire can still reuse it once its copy completes. Overflow
// mirrors are freed only while the stream is idle, because cudaFreeHost waits for queued work.
class PinnedHostPool {
 public:
  static constexpr size_t kMinBytes = 256;
  static constexpr size_t kMaxBytes = size_t{1} << 20;
  static constexpr size_t kClasses = 13;  // 256 B .. 1 MiB
  static constexpr size_t kMaxFreePerClass = 64;
  static constexpr size_t kMaxRetainedBytes = size_t{8} << 20;

  // Never destroyed: pinned memory is returned to the driver at process exit, and a static
  // destructor could otherwise run after the CUDA runtime has shut down.
  static PinnedHostPool& Instance() {
    static PinnedHostPool* pool = new PinnedHostPool();
    return *pool;
  }

  static bool Pooled(size_t bytes) { return bytes <= kMaxBytes; }

  uint8_t* Acquire(size_t bytes, size_t& capacity) {
    const size_t cls = ClassOf(bytes);
    capacity = kMinBytes << cls;
    {
      std::lock_guard<std::mutex> lock{mutex_};
      auto& entries = free_[cls];
      for (size_t i = entries.size(); i-- > 0;) {
        if (!CopyCompletedLocked(entries[i])) continue;
        uint8_t* p = entries[i].p;
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
        retained_bytes_ -= capacity;
        return p;
      }
      for (size_t i = overflow_.size(); i-- > 0;) {
        if (overflow_[i].capacity != capacity || !CopyCompletedLocked(overflow_[i])) continue;
        uint8_t* p = overflow_[i].p;
        overflow_.erase(overflow_.begin() + static_cast<std::ptrdiff_t>(i));
        return p;
      }
    }
    void* p{};
    UseBoundDevice();
    CUDA_CHECK(::cudaHostAlloc(&p, capacity, 0));
    return static_cast<uint8_t*>(p);
  }

  void Release(uint8_t* p, size_t capacity, bool copy_pending) noexcept {
    cudaEvent_t event{};
    if (copy_pending) {
      event = TakeEvent();
      if (!event || ::cudaEventRecord(event, GetStream()) != cudaSuccess) {
        ::cudaStreamSynchronize(GetStream());
        if (event) ReturnEvent(event);
        ::cudaFreeHost(p);
        return;
      }
    }
    bool has_overflow = false;
    {
      std::lock_guard<std::mutex> lock{mutex_};
      try {
        const Entry entry{p, capacity, event};
        if (FitsLocked(capacity)) {
          free_[ClassOf(capacity)].push_back(entry);
          retained_bytes_ += capacity;
        } else {
          overflow_.push_back(entry);
        }
        has_overflow = !overflow_.empty();
        p = nullptr;
      } catch (...) {
      }
    }
    if (p) {
      // No memory to track the mirror: wait for its copy and free it now.
      if (event) {
        ::cudaEventSynchronize(event);
        ReturnEvent(event);
      }
      ::cudaFreeHost(p);
      return;
    }
    if (has_overflow) TrimOverflow();
  }

  // Frees every pooled mirror and destroys the cached events. The events belong to the device that was current when they
  // were created, so they must not outlive the binding of the stream to that device: the add-on can stay mapped across
  // OgaShutdown() and be bound to another GPU by the next init. Called with the stream's device still bound, and only
  // once no mirror is in use any more.
  void Reset() noexcept {
    std::lock_guard<std::mutex> lock{mutex_};
    UseBoundDevice();
    auto drain = [](std::vector<Entry>& entries) {
      for (Entry& entry : entries) {
        if (entry.event) {
          ::cudaEventSynchronize(entry.event);
          ::cudaEventDestroy(entry.event);
        }
        ::cudaFreeHost(entry.p);
      }
      entries.clear();
    };
    for (auto& entries : free_) drain(entries);
    drain(overflow_);
    for (cudaEvent_t event : events_) ::cudaEventDestroy(event);
    events_.clear();
    retained_bytes_ = 0;
  }

 private:
  struct Entry {
    uint8_t* p;
    size_t capacity;
    cudaEvent_t event;  // null once no copy from the buffer can be outstanding
  };

  static size_t ClassOf(size_t bytes) {
    size_t cls = 0;
    while ((kMinBytes << cls) < bytes) ++cls;
    return cls;
  }

  bool FitsLocked(size_t capacity) const {
    return free_[ClassOf(capacity)].size() < kMaxFreePerClass &&
           retained_bytes_ + capacity <= kMaxRetainedBytes;
  }

  bool CopyCompletedLocked(Entry& entry) {
    if (!entry.event) return true;
    const cudaError_t status = ::cudaEventQuery(entry.event);
    if (status == cudaErrorNotReady) return false;
    CUDA_CHECK(status);
    events_.push_back(entry.event);
    entry.event = nullptr;
    return true;
  }

  // Moves overflow mirrors whose copies have completed under the retention limits, and frees the
  // rest only while the stream is idle so that cudaFreeHost has no queued work to wait for.
  void TrimOverflow() noexcept {
    cudaStream_t stream = GetStream();
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const bool idle = ::cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
                      capture == cudaStreamCaptureStatusNone && ::cudaStreamQuery(stream) == cudaSuccess;
    for (;;) {
      uint8_t* victim = nullptr;
      {
        std::lock_guard<std::mutex> lock{mutex_};
        for (size_t i = overflow_.size(); i-- > 0 && !victim;) {
          Entry& entry = overflow_[i];
          // A query error leaves the entry for Acquire, which reports it.
          if (entry.event) {
            if (::cudaEventQuery(entry.event) != cudaSuccess) continue;
            ReturnEventLocked(entry.event);
            entry.event = nullptr;
          }
          if (FitsLocked(entry.capacity)) {
            try {
              free_[ClassOf(entry.capacity)].push_back(entry);
              retained_bytes_ += entry.capacity;
              overflow_.erase(overflow_.begin() + static_cast<std::ptrdiff_t>(i));
              continue;
            } catch (...) {
            }
          }
          if (idle) {
            victim = entry.p;
            overflow_.erase(overflow_.begin() + static_cast<std::ptrdiff_t>(i));
          }
        }
      }
      if (!victim) return;
      ::cudaFreeHost(victim);
    }
  }

  cudaEvent_t TakeEvent() noexcept {
    {
      std::lock_guard<std::mutex> lock{mutex_};
      if (!events_.empty()) {
        const cudaEvent_t event = events_.back();
        events_.pop_back();
        return event;
      }
    }
    cudaEvent_t event{};
    UseBoundDevice();
    return ::cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess ? event : nullptr;
  }

  void ReturnEvent(cudaEvent_t event) noexcept {
    std::lock_guard<std::mutex> lock{mutex_};
    ReturnEventLocked(event);
  }

  void ReturnEventLocked(cudaEvent_t event) noexcept {
    try {
      events_.push_back(event);
    } catch (...) {
      ::cudaEventDestroy(event);
    }
  }

  std::mutex mutex_;
  std::vector<Entry> free_[kClasses];
  std::vector<Entry> overflow_;  // released past the retention limits; not counted in them
  std::vector<cudaEvent_t> events_;
  size_t retained_bytes_{};
};

}  // namespace

struct GpuMemory final : DeviceBuffer {
  GpuMemory(size_t size) : owned_{true} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(ort_allocator_->Alloc(size));
  }

  GpuMemory(void* p, size_t size) : owned_{false} {
    size_in_bytes_ = size;
    p_device_ = static_cast<uint8_t*>(p);
  }

  ~GpuMemory() override {
    if (owned_)
      ort_allocator_->Free(p_device_);
    if (p_cpu_) {
      if (cpu_capacity_ != 0)
        PinnedHostPool::Instance().Release(p_cpu_, cpu_capacity_, copy_to_device_pending_);
      else
        ::cudaFreeHost(p_cpu_);
    }
  }

  const char* GetType() const override { return device_label; }

  void AllocateCpu() override {
    if (p_cpu_)
      return;
    if (PinnedHostPool::Pooled(size_in_bytes_)) {
      p_cpu_ = PinnedHostPool::Instance().Acquire(size_in_bytes_, cpu_capacity_);
    } else {
      UseBoundDevice();
      CUDA_CHECK(::cudaHostAlloc(&p_cpu_, size_in_bytes_, 0));
    }
  }

  // Copies up to this size run as kernels that read or write the pinned mirror in place (see
  // cuda::LaunchCopyBytes); larger ones use the copy engine.
  static constexpr size_t kKernelCopyMaxBytes = size_t{256} << 10;

  void CopyDeviceToCpu() override {
    AllocateCpu();
    if (size_in_bytes_ <= kKernelCopyMaxBytes) {
      cuda::LaunchCopyBytes(p_cpu_, p_device_, size_in_bytes_, GetStream());
    } else {
      CUDA_CHECK(::cudaMemcpyAsync(p_cpu_, p_device_, size_in_bytes_, ::cudaMemcpyDeviceToHost, GetStream()));
    }
    CUDA_CHECK(::cudaStreamSynchronize(GetStream()));
    copy_to_device_pending_ = false;
  }

  void CopyCpuToDevice() override { CopyCpuRangeToDevice(0, size_in_bytes_); }

  void CopyCpuRangeToDevice(size_t begin_bytes, size_t bytes) override {
    assert(p_cpu_);
    assert(begin_bytes + bytes <= size_in_bytes_);
    if (bytes <= cuda::kMaxStoreBytes) {
      // The launch captures the bytes, so the mirror is free again as soon as this returns.
      cuda::LaunchStoreBytes(p_device_ + begin_bytes, p_cpu_ + begin_bytes, bytes, GetStream());
      return;
    }
    if (bytes <= kKernelCopyMaxBytes) {
      cuda::LaunchCopyBytes(p_device_ + begin_bytes, p_cpu_ + begin_bytes, bytes, GetStream());
    } else {
      CUDA_CHECK(::cudaMemcpyAsync(p_device_ + begin_bytes, p_cpu_ + begin_bytes, bytes,
                                   ::cudaMemcpyHostToDevice, GetStream()));
    }
    copy_to_device_pending_ = true;
  }

  void CopyFromCpu(const void* source, size_t size_in_bytes) override {
    assert(size_in_bytes == size_in_bytes_);
    UseBoundDevice();
    CUDA_CHECK(::cudaMemcpy(p_device_, source, size_in_bytes, ::cudaMemcpyHostToDevice));
  }

  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    if (source.GetType() == device_label) {
      if (size_in_bytes <= kKernelCopyMaxBytes) {
        cuda::LaunchCopyBytes(p_device_ + begin_dest, source.p_device_ + begin_source, size_in_bytes, GetStream());
      } else {
        CUDA_CHECK(::cudaMemcpyAsync(p_device_ + begin_dest, source.p_device_ + begin_source, size_in_bytes,
                                     ::cudaMemcpyDeviceToDevice, GetStream()));
      }
    } else {
      gp_genai->CopyThroughCpu(*this, begin_dest, source, begin_source, size_in_bytes);
    }
  }

  void Zero() override {
    if (size_in_bytes_ <= kKernelCopyMaxBytes) {
      cuda::LaunchZeroBytes(p_device_, size_in_bytes_, GetStream());
    } else {
      CUDA_CHECK(::cudaMemsetAsync(p_device_, 0, size_in_bytes_, GetStream()));
    }
  }

  bool owned_;             // If we own the memory, we delete it on destruction
  size_t cpu_capacity_{};  // Nonzero when p_cpu_ came from PinnedHostPool
  bool copy_to_device_pending_{};
};

template <typename T>
DeviceSpan<T> AllocateCudaSpan(size_t count) {
  return DeviceSpan<T>{std::make_shared<GpuMemory>(count * sizeof(T))};
}

namespace {

class SamplerStateIndexPool {
 public:
  template <typename Prepare, typename Create>
  auto AcquireOwned(Prepare&& prepare, Create&& create) {
    const bool reusing = !free_indices_.empty();
    const int index = reusing ? free_indices_.back() : size_;
    const int required_size = reusing ? size_ : size_ + 1;

    // Release must remain allocation-free, so reserve its future slot before any external
    // preparation can publish an acquired index.
    free_indices_.reserve(static_cast<size_t>(required_size));
    std::forward<Prepare>(prepare)(index, required_size);

    if (reusing) {
      free_indices_.pop_back();
    } else {
      size_ = required_size;
    }

    try {
      return std::forward<Create>(create)(index);
    } catch (...) {
      Release(index);
      throw;
    }
  }

  void Release(int index) noexcept {
    assert(index >= 0 && index < size_);
    assert(std::find(free_indices_.begin(), free_indices_.end(), index) ==
           free_indices_.end());
    assert(free_indices_.size() < free_indices_.capacity());
    free_indices_.push_back(index);
  }

  int Size() const noexcept { return size_; }

 private:
  std::vector<int> free_indices_;
  int size_{};
};

}  // namespace

struct CudaSamplerStatePool {
  explicit CudaSamplerStatePool(int initial_capacity) {
    if (initial_capacity > 0) {
      states_ = AllocateCudaSpan<curandState>(initial_capacity);
      capacity_ = initial_capacity;
    }
  }

  template <typename Create>
  auto AcquireOwned(uint64_t random_seed, Create&& create) {
    return indices_.AcquireOwned(
        [this, random_seed](int index, int required_size) {
          EnsureCapacity(required_size);
          cuda::LaunchInitCurandState(
              static_cast<unsigned long long>(random_seed),
              states_.Span().data() + index, GetStream());
        },
        std::forward<Create>(create));
  }

  // Restarts one already-acquired slot's stream in place, keeping its pooled index.
  void Reseed(int index, uint64_t random_seed) {
    cuda::LaunchInitCurandState(
        static_cast<unsigned long long>(random_seed),
        states_.Span().data() + index, GetStream());
  }

  void Release(int index) noexcept { indices_.Release(index); }

  curandState* Data() { return states_.Span().data(); }

 private:
  void EnsureCapacity(int required_capacity) {
    if (required_capacity <= capacity_)
      return;

    const int new_capacity = std::max(required_capacity, std::max(4, capacity_ * 2));
    auto new_states = AllocateCudaSpan<curandState>(new_capacity);
    if (indices_.Size() > 0) {
      CUDA_CHECK(cudaMemcpyAsync(new_states.Span().data(), states_.Span().data(),
                                 static_cast<size_t>(indices_.Size()) * sizeof(curandState),
                                 cudaMemcpyDeviceToDevice, GetStream()));
      CUDA_CHECK(cudaStreamSynchronize(GetStream()));
    }
    states_ = std::move(new_states);
    capacity_ = new_capacity;
  }

  DeviceSpan<curandState> states_;
  SamplerStateIndexPool indices_;
  int capacity_{};
};

struct CudaBatchedSamplerState final : BatchedSamplerState {
  CudaBatchedSamplerState(std::shared_ptr<CudaSamplerStatePool> pool, int index)
      : pool_{std::move(pool)}, index_{index} {}

  ~CudaBatchedSamplerState() noexcept override { pool_->Release(index_); }

  std::shared_ptr<CudaSamplerStatePool> pool_;
  int index_{};
};

struct CudaBatchedSampler final : BatchedSampler {
  CudaBatchedSampler(int max_batch_size, int /*vocab_size*/)
      : state_pool_{std::make_shared<CudaSamplerStatePool>(max_batch_size)},
        transaction_state_indices_{AllocateCudaSpan<int>(std::max(max_batch_size, 1))},
        transaction_states_{AllocateCudaSpan<curandState>(std::max(max_batch_size, 1))},
        max_batch_size_{std::max(max_batch_size, 1)} {
    // The GPU workspace scales with max_batch_size * vocab_size, so it is grown on demand from the
    // first observed batch rather than reserved at model load. Only the cheap host-side planning
    // vectors are sized up front.
    row_order_.reserve(max_batch_size_);
    bucket_offsets_.reserve(static_cast<size_t>(max_batch_size_) + 1);
    bucket_params_.reserve(max_batch_size_);
    transaction_state_indices_.CpuSpan();
  }

  std::unique_ptr<BatchedSamplerState> CreateState(uint64_t random_seed) override {
    auto pool = state_pool_;
    return state_pool_->AcquireOwned(
        random_seed,
        [pool = std::move(pool)](int index) {
          return std::make_unique<CudaBatchedSamplerState>(pool, index);
        });
  }

  void ReseedState(BatchedSamplerState& state, uint64_t random_seed) override {
    auto* cuda_state = dynamic_cast<CudaBatchedSamplerState*>(&state);
    if (!cuda_state || cuda_state->pool_.get() != state_pool_.get())
      throw std::runtime_error("BatchedSampler received an RNG state from a different sampler.");
    state_pool_->Reseed(cuda_state->index_, random_seed);
  }

  bool OwnsState(const BatchedSamplerState& state) const override {
    const auto* cuda_state = dynamic_cast<const CudaBatchedSamplerState*>(&state);
    return cuda_state && cuda_state->pool_.get() == state_pool_.get();
  }

  bool SupportsTransactions() const override { return true; }

  void SaveStateForTransaction(std::span<BatchedSamplerState* const> states) override {
    if (transaction_active_)
      throw std::logic_error("Batched sampler transaction checkpoint is already active.");
    if (states.size() > static_cast<size_t>(max_batch_size_))
      throw std::runtime_error("Batched sampler transaction exceeds the configured batch size.");

    auto indices = transaction_state_indices_.CpuSpan();
    for (size_t i = 0; i < states.size(); ++i) {
      auto* state = dynamic_cast<CudaBatchedSamplerState*>(states[i]);
      if (!state || state->pool_.get() != state_pool_.get())
        throw std::runtime_error("Batched sampler received an RNG state from a different sampler.");
      indices[i] = state->index_;
    }
    transaction_state_count_ = static_cast<int>(states.size());
    if (transaction_state_count_ > 0) {
      transaction_state_indices_.CopyCpuToDevice();
      cuda::LaunchGatherCurandStates(
          state_pool_->Data(), transaction_state_indices_.Span().data(),
          transaction_states_.Span().data(), transaction_state_count_, GetStream());
    }
    transaction_active_ = true;
  }

  void RestoreStateForTransaction() override {
    if (!transaction_active_)
      throw std::logic_error("Batched sampler transaction checkpoint is not active.");
    if (transaction_state_count_ > 0) {
      cuda::LaunchScatterCurandStates(
          transaction_states_.Span().data(), transaction_state_indices_.Span().data(),
          state_pool_->Data(), transaction_state_count_, GetStream());
    }
    transaction_active_ = false;
    transaction_state_count_ = 0;
  }

  void CommitStateForTransaction() noexcept override {
    transaction_active_ = false;
    transaction_state_count_ = 0;
  }

  DeviceSpan<int32_t> Sample(std::span<DeviceSpan<float>> scores,
                             std::span<const BatchedSamplingParams> params,
                             std::span<BatchedSamplerState* const> states,
                             int vocab_size) override {
    const int batch_size = static_cast<int>(scores.size());
    if (batch_size == 0 || params.size() != scores.size() || states.size() != scores.size())
      throw std::runtime_error("BatchedSampler requires one parameter set and RNG state per score row.");

    EnsureCapacity(batch_size, vocab_size);
    row_order_.clear();
    bucket_offsets_.clear();
    bucket_params_.clear();
    for (int row = 0; row < batch_size; ++row) {
      if (scores[row].size() != static_cast<size_t>(vocab_size))
        throw std::runtime_error("BatchedSampler score row has the wrong vocabulary size.");

      auto* state = dynamic_cast<CudaBatchedSamplerState*>(states[row]);
      if (!state || state->pool_.get() != state_pool_.get())
        throw std::runtime_error("BatchedSampler received an RNG state from a different sampler.");
      row_order_.push_back(row);
    }

    const auto params_less = [&](int lhs, int rhs) {
      if (params[lhs].k != params[rhs].k)
        return params[lhs].k < params[rhs].k;
      if (params[lhs].p != params[rhs].p)
        return params[lhs].p < params[rhs].p;
      return params[lhs].temperature < params[rhs].temperature;
    };
    // Stable so that rows with identical parameters keep their original relative order, which
    // keeps each request bound to its own RNG state regardless of batch composition.
    std::stable_sort(row_order_.begin(), row_order_.end(), params_less);

    for (int packed_row = 0; packed_row < batch_size; ++packed_row) {
      const int row = row_order_[packed_row];
      if (packed_row == 0 || params[row].k != bucket_params_.back().k ||
          params[row].p != bucket_params_.back().p ||
          params[row].temperature != bucket_params_.back().temperature) {
        bucket_offsets_.push_back(packed_row);
        bucket_params_.push_back(params[row]);
      }
    }
    bucket_offsets_.push_back(batch_size);

    auto score_ptrs_cpu = score_ptrs_.CpuSpan();
    auto output_indices_cpu = output_indices_.CpuSpan();
    auto state_indices_cpu = state_indices_.CpuSpan();
    for (int packed_row = 0; packed_row < batch_size; ++packed_row) {
      const int row = row_order_[packed_row];
      score_ptrs_cpu[packed_row] = scores[row].Span().data();
      output_indices_cpu[packed_row] = row;
      state_indices_cpu[packed_row] = static_cast<CudaBatchedSamplerState*>(states[row])->index_;
    }
    score_ptrs_.CopyCpuToDevice();
    output_indices_.CopyCpuToDevice();
    state_indices_.CopyCpuToDevice();

    // The fast path samples scores[0] in place, so the packed RNG state indices must line up with
    // the original rows. The stable sort guarantees that for a single bucket; check it explicitly so
    // a future ordering change falls back to gather/scatter instead of silently swapping RNG streams.
    bool rows_are_contiguous = bucket_params_.size() == 1;
    for (int row = 0; row < batch_size && rows_are_contiguous; ++row) {
      rows_are_contiguous = row_order_[row] == row &&
                            scores[row].SameBufferAs(scores[0]) &&
                            scores[row].Span().data() == scores[0].Span().data() +
                                                             static_cast<size_t>(row) * vocab_size;
    }

    if (rows_are_contiguous) {
      const auto& sample_params = bucket_params_.front();
      cuda::GetSample(sampling_data_.get(), GetStream(), next_tokens_.Span().data(),
                      scores[0].Span().data(), vocab_size, batch_size,
                      sample_params.k, sample_params.p, sample_params.temperature,
                      state_pool_->Data(), state_indices_.Span().data());
      return next_tokens_.subspan(0, batch_size);
    }

    cuda::LaunchGatherSamplingRows(score_ptrs_.Span().data(), packed_scores_.Span().data(),
                                   batch_size, vocab_size, GetStream());
    for (size_t bucket = 0; bucket < bucket_params_.size(); ++bucket) {
      const int bucket_offset = bucket_offsets_[bucket];
      const int bucket_size = bucket_offsets_[bucket + 1] - bucket_offset;
      const auto& sample_params = bucket_params_[bucket];
      cuda::GetSample(sampling_data_.get(), GetStream(),
                      packed_tokens_.Span().data() + bucket_offset,
                      packed_scores_.Span().data() + static_cast<size_t>(bucket_offset) * vocab_size,
                      vocab_size, bucket_size, sample_params.k, sample_params.p, sample_params.temperature,
                      state_pool_->Data(), state_indices_.Span().data() + bucket_offset);
    }
    cuda::LaunchScatterSamplingTokens(packed_tokens_.Span().data(), output_indices_.Span().data(),
                                      next_tokens_.Span().data(), batch_size, GetStream());
    return next_tokens_.subspan(0, batch_size);
  }

 private:
  void EnsureCapacity(int batch_size, int vocab_size) {
    if (batch_size <= batch_capacity_ && vocab_size == vocab_capacity_)
      return;

    batch_capacity_ = std::max(batch_size, std::min(max_batch_size_, std::max(4, batch_capacity_ * 2)));
    vocab_capacity_ = vocab_size;
    score_ptrs_ = AllocateCudaSpan<const float*>(batch_capacity_);
    output_indices_ = AllocateCudaSpan<int>(batch_capacity_);
    state_indices_ = AllocateCudaSpan<int>(batch_capacity_);
    packed_scores_ = AllocateCudaSpan<float>(static_cast<size_t>(batch_capacity_) * vocab_size);
    packed_tokens_ = AllocateCudaSpan<int32_t>(batch_capacity_);
    next_tokens_ = AllocateCudaSpan<int32_t>(batch_capacity_);
    score_ptrs_.CpuSpan();
    output_indices_.CpuSpan();
    state_indices_.CpuSpan();
    next_tokens_.CpuSpan();

    const size_t buffer_size = cuda::SamplingData::CalculateTotalSize(batch_capacity_, vocab_size, GetStream());
    sampling_buffer_ = AllocateCudaSpan<uint8_t>(buffer_size);
    sampling_data_ = std::make_unique<cuda::SamplingData>(std::random_device{}(), batch_capacity_, vocab_size,
                                                          GetStream(), sampling_buffer_.Span().data(), buffer_size);
  }

  std::shared_ptr<CudaSamplerStatePool> state_pool_;
  DeviceSpan<int> transaction_state_indices_;
  DeviceSpan<curandState> transaction_states_;
  DeviceSpan<const float*> score_ptrs_;
  DeviceSpan<int> output_indices_;
  DeviceSpan<int> state_indices_;
  DeviceSpan<float> packed_scores_;
  DeviceSpan<int32_t> packed_tokens_;
  DeviceSpan<int32_t> next_tokens_;
  DeviceSpan<uint8_t> sampling_buffer_;
  std::unique_ptr<cuda::SamplingData> sampling_data_;
  std::vector<int> row_order_;
  std::vector<int> bucket_offsets_;
  std::vector<BatchedSamplingParams> bucket_params_;
  int max_batch_size_{};
  int batch_capacity_{};
  int vocab_capacity_{};
  int transaction_state_count_{};
  bool transaction_active_{};
};

void SpinPause() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#endif
}

class CudaHostExchange final : public HostExchange {
 public:
  explicit CudaHostExchange(size_t bytes) : bytes_{bytes} {
    UseBoundDevice();
    CUDA_CHECK(::cudaHostAlloc(&memory_, kStateBytes + bytes, 0));
    std::memset(memory_, 0, kStateBytes + bytes);
  }
  ~CudaHostExchange() override {
    // Kernels that use the memory may still be queued.
    OpenGate(last_gate_);
    static_cast<void>(::cudaStreamSynchronize(GetStream()));
    static_cast<void>(::cudaFreeHost(memory_));
  }

  std::span<uint8_t> Host() override { return {memory_ + kStateBytes, bytes_}; }

  void QueuePublish(std::span<const Copy> copies, uint32_t ticket) override {
    cuda::LaunchHostPublish(MakeArgs(copies, ticket, /*to_host=*/true), GetStream());
    Submit();
  }

  void AwaitPublish(uint32_t ticket) override {
    // Submits what has been queued since, so that it does not wait for the host's next call.
    Submit();
    for (uint64_t spins = 1; Word(kPublished).load(std::memory_order_acquire) != ticket; ++spins) {
      SpinPause();
      if (spins % (uint64_t{1} << 20) == 0) {
        const auto status = ::cudaStreamQuery(GetStream());
        if (status == cudaErrorNotReady) continue;
        CUDA_CHECK(status);
        if (Word(kPublished).load(std::memory_order_acquire) != ticket)
          throw std::logic_error("The device finished without publishing the awaited data.");
      }
    }
  }

  void QueueGate(std::span<const Copy> copies, uint32_t ticket) override {
    cuda::LaunchHostGate(MakeArgs(copies, ticket, /*to_host=*/false), GetStream());
    last_gate_ = ticket;
  }

  void OpenGate(uint32_t ticket) noexcept override { Word(kOpened).store(ticket, std::memory_order_release); }

  bool GateTimedOut(uint32_t ticket) const noexcept override {
    return Word(kTimedOut).load(std::memory_order_acquire) == ticket;
  }

 private:
  // A cache line for each word: one side writes it while the other one polls.
  static constexpr size_t kPublished = 0, kOpened = 64, kTimedOut = 128, kStateBytes = 256;

  std::atomic<uint32_t>& Word(size_t offset) const noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && std::atomic<uint32_t>::is_always_lock_free);
    return *reinterpret_cast<std::atomic<uint32_t>*>(memory_ + offset);
  }

  // Windows collects launches and submits them together.
  static void Submit() {
    const auto status = ::cudaStreamQuery(GetStream());
    if (status != cudaErrorNotReady) CUDA_CHECK(status);
  }

  cuda::HostExchangeArgs MakeArgs(std::span<const Copy> copies, uint32_t ticket, bool to_host) const {
    static_assert(cuda::HostExchangeArgs::kMaxCopies == kMaxCopies);
    if (copies.size() > kMaxCopies || ticket == 0) throw std::invalid_argument("Invalid host exchange.");
    cuda::HostExchangeArgs args{};
    for (size_t i = 0; i < copies.size(); ++i) {
      const auto& copy = copies[i];
      if (copy.bytes % 4 != 0 || copy.host_offset % 4 != 0 || copy.host_offset + copy.bytes > bytes_)
        throw std::invalid_argument("Invalid host exchange copy.");
      auto* host = reinterpret_cast<uint32_t*>(memory_ + kStateBytes + copy.host_offset);
      auto* device = static_cast<uint32_t*>(copy.device);
      args.source[i] = to_host ? device : host;
      args.target[i] = to_host ? host : device;
      args.words[i] = static_cast<uint32_t>(copy.bytes / 4);
    }
    args.ticket = ticket;
    args.published = reinterpret_cast<uint32_t*>(memory_ + kPublished);
    args.opened = reinterpret_cast<const uint32_t*>(memory_ + kOpened);
    args.timed_out = reinterpret_cast<uint32_t*>(memory_ + kTimedOut);
    return args;
  }

  uint8_t* memory_{};
  size_t bytes_;
  uint32_t last_gate_{};
};

struct CudaInterfaceImplBase : DeviceInterface {
  CudaInterfaceImplBase() = default;

  // The stream and the allocator pointer belong to this interface. The library is not always unloaded when the interface is
  // destroyed (the qwen4 plane built into it keeps a reference on it, see Qwen4Plane), so it must not be entered again
  // with them still set.
  ~CudaInterfaceImplBase() {
    ort_allocator_ = nullptr;
    PinnedHostPool::Instance().Reset();
    std::lock_guard<std::mutex> lock{g_stream_mutex};
    g_stream_device_id.store(-1, std::memory_order_release);
    g_stream.Destroy();
    g_bound_device_id.store(-1, std::memory_order_release);
  }

  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    if (!user_options) return;
    // The arena of this session holds the Engine's caches and step buffers. It grows by the same rules as the model's arena.
    for (const auto& [name, value] : user_options->options) {
      if (name == "device_id" || name == "arena_extend_strategy" || name == "max_power_of_two_extend_bytes") {
        init_options.options.emplace_back(name, value);
      }
    }
  }

  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    assert(!ort_allocator_);
    ort_allocator_ = &allocator;
  }

  Ort::Allocator& GetAllocator() override {
    return *ort_allocator_;
  }

  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    int device_id = g_stream_device_id.load(std::memory_order_acquire);
    if (device_id < 0) {
      CUDA_CHECK(cudaGetDevice(&device_id));
    }
    return OrtMemoryInfo::Create("Cuda",
                                 OrtAllocatorType::OrtDeviceAllocator,
                                 device_id,
                                 OrtMemType::OrtMemTypeDefault);
  }

  std::string GetExecutionProviderName() const override { return "cuda"; }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<GpuMemory>(size);
  }

  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
    return std::make_shared<GpuMemory>(p, size);
  }

  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return std::make_unique<GreedySearch_Cuda>(params);
  }

  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return std::make_unique<BeamSearch_Cuda>(params);
  }

  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return gp_genai->CreateStandardKeyValueCache(state);
  }

  DeviceInterface& GetCpuFallbackDevice() override {
    return gp_genai->GetCpuFallbackDevice();
  }

  std::unique_ptr<PositionInputs> CreatePositionInputs(State& state,
                                                       DeviceSpan<int32_t> sequence_lengths,
                                                       const std::string& attention_mask_name) override {
    return gp_genai->CreateStandardPositionInputs(state, sequence_lengths, attention_mask_name);
  }

  int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& session_options) const override {
    return gp_genai->GetKvCacheQuantizationBits(session_options, GetExecutionProviderName());
  }

  std::unique_ptr<BatchedSampler> CreateBatchedSampler(size_t max_batch_size, int vocab_size) override {
    return std::make_unique<CudaBatchedSampler>(static_cast<int>(max_batch_size), vocab_size);
  }

  size_t GetBatchedSamplerInitialAllocationBytes(size_t max_batch_size) const override {
    const size_t capacity = std::max(max_batch_size, size_t{1});
    constexpr size_t bytes_per_slot = 2 * sizeof(curandState) + sizeof(int);
    if (capacity > std::numeric_limits<size_t>::max() / bytes_per_slot) {
      throw std::overflow_error("Batched sampler startup memory bytes overflow size_t.");
    }
    return capacity * bytes_per_slot;
  }

  void Synchronize() override {
    CUDA_CHECK(::cudaStreamSynchronize(GetStream()));
  }

  std::unique_ptr<HostExchange> CreateHostExchange(size_t bytes) override {
    return std::make_unique<CudaHostExchange>(bytes);
  }

  std::shared_ptr<void> AllocatePinnedHost(size_t bytes) override {
    void* memory = nullptr;
    UseBoundDevice();
    const auto status = ::cudaHostAlloc(&memory, bytes, cudaHostAllocPortable);
    if (status == cudaErrorMemoryAllocation) {
      throw std::bad_alloc{};
    }
    CUDA_CHECK(status);
    return std::shared_ptr<void>(memory, [](void* pointer) noexcept {
      const auto release_status = ::cudaFreeHost(pointer);
      if (release_status != cudaSuccess) {
        try {
          const auto& log = GetLogItems();
          if (log.enabled && log.warning) {
            Log("warning", "Failed to release pinned host storage: %s", ::cudaGetErrorString(release_status));
          }
        } catch (...) {
          // Cleanup diagnostics must not throw from the deleter.
        }
      }
    });
  }

  void CopyDeviceToHost(void* host, const void* device, size_t bytes) override {
    CUDA_CHECK(::cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, GetStream()));
  }

  void CopyHostToDevice(void* device, const void* host, size_t bytes) override {
    CUDA_CHECK(::cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, GetStream()));
  }

  void* GetCudaStream() override {
    return GetStream();
  }

  bool Cast(void* input_data, void* output_data, ONNXTensorElementDataType input_type, ONNXTensorElementDataType output_type, size_t element_count) override {
    if (input_type == output_type)
      throw std::runtime_error("Cast - input and output types are the same");

    if (input_type == Ort::TypeToTensorType<float> && output_type == Ort::TypeToTensorType<Ort::Float16_t>) {
      cuda::LaunchFp32ToFp16(reinterpret_cast<const float*>(input_data), reinterpret_cast<uint16_t*>(output_data), static_cast<int>(element_count), GetStream());
    } else if (input_type == Ort::TypeToTensorType<Ort::Float16_t> && output_type == Ort::TypeToTensorType<float>) {
      cuda::LaunchFp16ToFp32(reinterpret_cast<const uint16_t*>(input_data), reinterpret_cast<float*>(output_data), static_cast<int>(element_count), GetStream());
    } else if (input_type == Ort::TypeToTensorType<Ort::BFloat16_t> && output_type == Ort::TypeToTensorType<float>) {
      cuda::LaunchBf16ToFp32(reinterpret_cast<const uint16_t*>(input_data), reinterpret_cast<float*>(output_data), static_cast<int>(element_count), GetStream());
    } else if (input_type == Ort::TypeToTensorType<int32_t> && output_type == Ort::TypeToTensorType<int64_t>) {
      cuda::LaunchInt32ToInt64(reinterpret_cast<const int32_t*>(input_data), reinterpret_cast<int64_t*>(output_data), static_cast<int>(element_count), GetStream());
    } else
      return false;
    return true;
  }

  bool RunArgMax(const void* logits, ONNXTensorElementDataType logits_type, int num_rows, int vocab_size) {
    if (num_rows <= 0 || vocab_size <= 0)
      return false;

    cudaStream_t stream = GetStream();

    // The Top-K kernel consumes fp32 scores. Cast fp16 input into a cached fp32 scratch buffer;
    // fp32 input is used directly (no copy).
    const float* scores = nullptr;
    const size_t element_count = static_cast<size_t>(num_rows) * vocab_size;
    if (logits_type == Ort::TypeToTensorType<float>) {
      scores = reinterpret_cast<const float*>(logits);
    } else if (logits_type == Ort::TypeToTensorType<Ort::Float16_t>) {
      if (argmax_fp32_count_ < element_count) {
        argmax_fp32_ = CudaMallocArray<float>(element_count);
        argmax_fp32_count_ = element_count;
      }
      cuda::LaunchFp16ToFp32(reinterpret_cast<const uint16_t*>(logits), argmax_fp32_.get(), static_cast<int>(element_count), stream);
      scores = argmax_fp32_.get();
    } else {
      return false;  // Unsupported logits dtype -> caller falls back to host argmax.
    }

    // (Re)allocate the Top-K working set if the problem size grew.
    if (!topk_data_ || topk_batch_ < num_rows || topk_vocab_ != vocab_size) {
      topk_data_ = std::make_unique<cuda::TopkData>(num_rows, vocab_size, stream);
      topk_batch_ = num_rows;
      topk_vocab_ = vocab_size;
    }

    // k=1 dispatches to distributed_select_sort, the fastest path for argmax over a large vocab.
    cuda::RunTopK(topk_data_.get(), stream, scores, vocab_size, num_rows, /*k=*/1);
    return true;
  }

  bool ArgMax(const void* logits, ONNXTensorElementDataType logits_type, int num_rows, int vocab_size, int32_t* out_tokens) override {
    std::scoped_lock lock{topk_mutex_};
    if (!RunArgMax(logits, logits_type, num_rows, vocab_size))
      return false;

    cudaStream_t stream = GetStream();

    // Copy only the small per-row top-1 indices back to the host (strided -> contiguous), then sync.
    // A kernel writes the mapped pinned buffer directly, so the read-back stays on the compute engine.
    if (!argmax_host_ || argmax_host_count_ < static_cast<size_t>(num_rows)) {
      argmax_host_ = CudaMallocHostArray<int32_t>(num_rows);
      argmax_host_count_ = num_rows;
    }
    cuda::LaunchGatherStridedInt32(topk_data_->topk_indices, topk_data_->topk_stride, argmax_host_.get(),
                                   num_rows, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(out_tokens, argmax_host_.get(), static_cast<size_t>(num_rows) * sizeof(int32_t));
    return true;
  }

  bool ArgMaxDevice(const void* logits, ONNXTensorElementDataType logits_type, int num_rows, int vocab_size,
                    DeviceSpan<int32_t> out_tokens) override {
    std::scoped_lock lock{topk_mutex_};
    if (out_tokens.size() < static_cast<size_t>(num_rows) ||
        !RunArgMax(logits, logits_type, num_rows, vocab_size))
      return false;

    cuda::LaunchGatherStridedInt32(topk_data_->topk_indices, topk_data_->topk_stride,
                                   out_tokens.Span().data(), num_rows, GetStream());
    return true;
  }

  bool CopyStateSlots(const void* descs_device, int count, int src_slot, int dst_slot) override {
    cuda::LaunchCopyStateSlots(descs_device, count, src_slot, dst_slot, GetStream());
    return true;
  }

  void ReplayStateUpdates(const StateUpdateReplayDesc* descriptors, size_t count) override {
    if (count == 0) return;
    // One descriptor maps to one gridDim.y slice in LaunchReplayStateUpdates.
    constexpr size_t kMaxDescriptors = 65535;
    if (count > kMaxDescriptors) {
      throw std::runtime_error(
          "Compact state replay needs " + std::to_string(count) +
          " descriptors, which exceeds the CUDA grid limit of " + std::to_string(kMaxDescriptors) + ".");
    }
    std::scoped_lock lock{state_update_replay_mutex_};
    cudaStream_t stream = GetStream();
    ordered_replay_descriptors_.resize(count);
    for (size_t index = 0; index < count; ++index) {
      const auto& source = descriptors[index];
      auto& destination = ordered_replay_descriptors_[index];
      destination = cuda::StateUpdateReplayDescGpu{
          source.source_state.empty() ? nullptr : source.source_state.Span().data(),
          source.destination_state.Span().data(),
          source.value.empty() ? nullptr : source.value.Span().data(),
          source.decay.empty()
              ? nullptr
              : reinterpret_cast<const float*>(source.decay.Span().data()),
          source.key.empty()
              ? nullptr
              : reinterpret_cast<const float*>(source.key.Span().data()),
          source.delta.empty()
              ? nullptr
              : reinterpret_cast<const float*>(source.delta.Span().data()),
          source.source_aux_state.empty() ? nullptr : source.source_aux_state.Span().data(),
          source.destination_aux_state.empty() ? nullptr : source.destination_aux_state.Span().data(),
          source.source_lengths.empty()
              ? nullptr
              : reinterpret_cast<const int32_t*>(source.source_lengths.Span().data()),
          source.destination_lengths.empty()
              ? nullptr
              : reinterpret_cast<int32_t*>(source.destination_lengths.Span().data()),
          source.channel_count,
          source.state_width,
          source.key_width,
          source.key_head_count,
          source.state_capacity,
          source.aux_capacity,
          source.capacity,
          source.kept_count,
          source.element_size,
          source.compress_ratio,
          static_cast<uint32_t>(source.kind),
          static_cast<uint32_t>(source.use_accepted_indices),
          {},
      };
      std::copy(source.accepted_indices.begin(), source.accepted_indices.end(),
                destination.accepted_indices);
    }
    if (state_update_replay_capacity_ < count) {
      // An earlier replay launched without waiting may still read the buffer being replaced.
      if (state_update_replay_descriptors_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        state_update_replay_descriptors_.reset();
        state_update_replay_capacity_ = 0;
      }
      state_update_replay_descriptors_ = CudaMallocArray<cuda::StateUpdateReplayDescGpu>(count);
      state_update_replay_capacity_ = count;
    }
    // Gated-delta-net descriptors the fast kernel can take go first; the rest keep the generic one.
    const auto fast = [](const cuda::StateUpdateReplayDescGpu& d) {
      return d.kind == static_cast<uint32_t>(StateUpdateReplayKind::GatedDeltaNet) && d.element_size == sizeof(float) &&
             d.kept_count <= static_cast<uint32_t>(cuda::kMaxFastReplayTransitions) &&
             d.key_width % 4 == 0 && d.key_width <= static_cast<uint64_t>(cuda::kMaxFastReplayKeyWidth) &&
             d.channel_count * d.state_width <= static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
             (reinterpret_cast<uintptr_t>(d.source_state) & 0xF) == 0 &&
             (reinterpret_cast<uintptr_t>(d.destination_state) & 0xF) == 0;
    };
    const auto generic_begin = std::stable_partition(
        ordered_replay_descriptors_.begin(), ordered_replay_descriptors_.end(), fast);
    const int fast_count = static_cast<int>(generic_begin - ordered_replay_descriptors_.begin());
    int fast_blocks = 0;
    for (auto it = ordered_replay_descriptors_.begin(); it != generic_begin; ++it) {
      fast_blocks = std::max(fast_blocks, cuda::ReplayGatedDeltaNetBlocks(static_cast<int>(it->channel_count),
                                                                          static_cast<int>(it->state_width)));
    }
    // The descriptors travel as kernel arguments, so the caller's array may be released right away,
    // and the device buffer is only reused behind this launch on the same stream. Nothing here waits
    // for the device.
    const auto* bytes = reinterpret_cast<const uint8_t*>(ordered_replay_descriptors_.data());
    const size_t total = count * sizeof(cuda::StateUpdateReplayDescGpu);
    for (size_t offset = 0; offset < total; offset += cuda::kMaxStoreBytes) {
      cuda::LaunchStoreBytes(reinterpret_cast<uint8_t*>(state_update_replay_descriptors_.get()) + offset,
                             bytes + offset, std::min(cuda::kMaxStoreBytes, total - offset), stream);
    }
    cuda::LaunchReplayStateUpdates(state_update_replay_descriptors_.get(), fast_count,
                                   static_cast<int>(count) - fast_count, fast_blocks, stream);
  }

  // Packs the descriptors into one kernel argument. False when they do not fit or a table is not made of 16-byte vectors.
  static bool BuildCompactionBatch(std::span<const TableRowCompactionDesc> descs, cuda::TableRowCompactionBatchGpu& batch) {
    if (descs.size() > static_cast<size_t>(batch.kMaxTables)) return false;
    std::array<const TableRowCompactionDesc*, cuda::TableRowCompactionBatchGpu::kMaxLists> list_owner{};
    size_t list_count = 0;
    uint64_t vectors = 0;
    batch.table_count = 0;
    for (const auto& desc : descs) {
      if (desc.pair_count == 0 || desc.row_bytes == 0) continue;
      if (desc.pair_count > kMaxTableRowCompactionPairs || desc.row_bytes % 16 != 0 ||
          reinterpret_cast<uintptr_t>(desc.base) % 16 != 0) {
        return false;
      }
      size_t list = 0;
      for (; list < list_count; ++list) {
        const auto& owner = *list_owner[list];
        if (owner.pair_count == desc.pair_count &&
            std::equal(desc.dst_rows.begin(), desc.dst_rows.begin() + desc.pair_count, owner.dst_rows.begin()) &&
            std::equal(desc.src_rows.begin(), desc.src_rows.begin() + desc.pair_count, owner.src_rows.begin())) {
          break;
        }
      }
      if (list == list_count) {
        if (list_count == list_owner.size()) return false;
        // The pairs apply in order; the kernel loads several sources before it stores.
        for (uint32_t i = 0; i < desc.pair_count; ++i) {
          for (uint32_t j = i + 1; j < desc.pair_count; ++j) {
            if (desc.dst_rows[i] == desc.src_rows[j]) return false;
          }
        }
        auto& rows = batch.lists[list_count];
        rows.pair_count = desc.pair_count;
        std::copy(desc.dst_rows.begin(), desc.dst_rows.end(), rows.dst_rows);
        std::copy(desc.src_rows.begin(), desc.src_rows.end(), rows.src_rows);
        list_owner[list_count++] = &desc;
      }
      auto& table = batch.tables[batch.table_count++];
      table.base = static_cast<unsigned char*>(desc.base);
      table.first_vector = static_cast<uint32_t>(vectors);
      table.list = static_cast<uint32_t>(list);
      vectors += desc.row_bytes / 16;
      if (vectors > std::numeric_limits<uint32_t>::max() / 2) return false;
    }
    batch.total_vectors = static_cast<uint32_t>(vectors);
    return true;
  }

  void CompactTableRows(const TableRowCompactionDesc* descs, size_t count) override {
    if (count == 0) return;
    constexpr size_t kMaxDescriptors = 65535;
    if (count > kMaxDescriptors) {
      throw std::runtime_error("CompactTableRows exceeds CUDA grid limit.");
    }
    std::scoped_lock lock{state_update_replay_mutex_};
    cudaStream_t stream = GetStream();
    if (BuildCompactionBatch(std::span<const TableRowCompactionDesc>{descs, count}, compaction_batch_)) {
      cuda::LaunchCompactTableRowsBatch(compaction_batch_, stream);
      return;
    }
    compaction_host_scratch_.resize(count);
    uint64_t max_row_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
      const auto& src = descs[i];
      auto& dst = compaction_host_scratch_[i];
      dst.base = src.base;
      dst.row_bytes = src.row_bytes;
      dst.pair_count = std::min<uint32_t>(src.pair_count, static_cast<uint32_t>(kMaxTableRowCompactionPairs));
      std::copy(src.dst_rows.begin(), src.dst_rows.end(), dst.dst_rows);
      std::copy(src.src_rows.begin(), src.src_rows.end(), dst.src_rows);
      max_row_bytes = std::max(max_row_bytes, src.row_bytes);
    }
    if (max_row_bytes == 0) return;
    if (table_compaction_capacity_ < count) {
      if (table_compaction_descriptors_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        table_compaction_descriptors_.reset();
        table_compaction_capacity_ = 0;
      }
      table_compaction_descriptors_ = CudaMallocArray<cuda::TableRowCompactionDescGpu>(count);
      table_compaction_capacity_ = count;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(compaction_host_scratch_.data());
    const size_t total = count * sizeof(cuda::TableRowCompactionDescGpu);
    for (size_t offset = 0; offset < total; offset += cuda::kMaxStoreBytes) {
      cuda::LaunchStoreBytes(reinterpret_cast<uint8_t*>(table_compaction_descriptors_.get()) + offset,
                             bytes + offset, std::min(cuda::kMaxStoreBytes, total - offset), stream);
    }
    const int blocks_per_desc = static_cast<int>(
        std::min<uint64_t>(16, (max_row_bytes + 256 * 16 - 1) / (256 * 16)));
    cuda::LaunchCompactTableRows(table_compaction_descriptors_.get(), static_cast<int>(count),
                                 std::max(1, blocks_per_desc), stream);
  }

  bool TopKScores(const void* logits, ONNXTensorElementDataType logits_type, int num_rows, int vocab_size,
                  int k, int32_t* out_tokens, float* out_scores) override {
    std::scoped_lock lock{topk_mutex_};
    if (num_rows <= 0 || vocab_size <= 1 || k <= 0) return false;
    k = std::min(k, vocab_size);

    cudaStream_t stream = GetStream();
    const float* scores = nullptr;
    const size_t element_count = static_cast<size_t>(num_rows) * vocab_size;
    if (logits_type == Ort::TypeToTensorType<float>) {
      scores = reinterpret_cast<const float*>(logits);
    } else if (logits_type == Ort::TypeToTensorType<Ort::Float16_t>) {
      if (argmax_fp32_count_ < element_count) {
        argmax_fp32_ = CudaMallocArray<float>(element_count);
        argmax_fp32_count_ = element_count;
      }
      cuda::LaunchFp16ToFp32(reinterpret_cast<const uint16_t*>(logits), argmax_fp32_.get(), static_cast<int>(element_count), stream);
      scores = argmax_fp32_.get();
    } else {
      return false;
    }

    if (!topk_data_ || topk_batch_ < num_rows || topk_vocab_ != vocab_size) {
      topk_data_ = std::make_unique<cuda::TopkData>(num_rows, vocab_size, stream);
      topk_batch_ = num_rows;
      topk_vocab_ = vocab_size;
    }
    // Dispatch to the fastest available Top-K algorithm for this (batch, vocab, k). The dispatcher
    // benchmarks once per shape and caches the choice; select_sort (the previous hardcoded call) is
    // only efficient for very small k and is ~20x slower than the tuned algorithms at k~20, which
    // dominated speculative-sampling decode time. All algorithms return k sorted-descending
    // (index, score) pairs per row; results and their stride are read from topk_data_ below.
    cuda::RunTopK(topk_data_.get(), stream, scores, vocab_size, num_rows, k);

    const size_t result_count = static_cast<size_t>(num_rows) * k;
    if (!topk_indices_host_ || topk_host_count_ < result_count) {
      topk_indices_host_ = CudaMallocHostArray<int32_t>(result_count);
      topk_scores_host_ = CudaMallocHostArray<float>(result_count);
      topk_host_count_ = result_count;
    }
    const size_t source_pitch = static_cast<size_t>(topk_data_->topk_stride);
    CUDA_CHECK(cudaMemcpy2DAsync(topk_indices_host_.get(), static_cast<size_t>(k) * sizeof(int32_t),
                                 topk_data_->topk_indices, source_pitch * sizeof(int32_t),
                                 static_cast<size_t>(k) * sizeof(int32_t), num_rows, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(topk_scores_host_.get(), static_cast<size_t>(k) * sizeof(float),
                                 topk_data_->topk_scores, source_pitch * sizeof(float),
                                 static_cast<size_t>(k) * sizeof(float), num_rows, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(out_tokens, topk_indices_host_.get(), result_count * sizeof(int32_t));
    std::memcpy(out_scores, topk_scores_host_.get(), result_count * sizeof(float));
    return true;
  }

  bool UpdatePositionIds(void* position_ids, int batch_beam_size, int total_length, int new_kv_length, ONNXTensorElementDataType type) override {
    if (type == Ort::TypeToTensorType<int32_t>)
      cuda::Launch_UpdatePositionIds(static_cast<int32_t*>(position_ids), batch_beam_size, total_length, new_kv_length, GetStream());
    else
      cuda::Launch_UpdatePositionIds(static_cast<int64_t*>(position_ids), batch_beam_size, total_length, new_kv_length, GetStream());
    return true;
  }

  bool UpdateAttentionMask(void* next_mask_data, void* mask_data, int batch_beam_size, int new_kv_length, int total_length, int max_length, bool update_only, ONNXTensorElementDataType type) override {
    if (type == Ort::TypeToTensorType<int32_t>)
      cuda::Launch_UpdateAttentionMask(static_cast<int32_t*>(next_mask_data), static_cast<int32_t*>(mask_data), batch_beam_size, new_kv_length, total_length, max_length, update_only, GetStream());
    else
      cuda::Launch_UpdateAttentionMask(static_cast<int64_t*>(next_mask_data), static_cast<int64_t*>(mask_data), batch_beam_size, new_kv_length, total_length, max_length, update_only, GetStream());
    return true;
  }

  void UpdateCacheIndirection(int32_t* tgt_indir_cache, const int32_t* src_indir_cache, const int32_t* beam_ids, int batch_size, int beam_width, int input_seq_length, int max_seq_length, int current_length) override {
    cuda::UpdateCacheIndirectionKernelLauncher(tgt_indir_cache, src_indir_cache, beam_ids, batch_size, beam_width, input_seq_length, max_seq_length, current_length, GetStream());
  }

  void ReorderPastStates(void* out_buffer, const void* in_buffer, int batch_size, int num_heads, int max_length, int head_size, int chunk_size) override {
    cuda::ReorderPastStatesKernelLauncher(out_buffer, in_buffer, batch_size, num_heads, max_length, head_size, chunk_size, GetStream());
  }

  void CopyCrossQK(float* cross_qk_buffer_data, void** qk_layer_pointers, int token_index, int batch_beam_size, int num_layers, int num_heads, int num_alignment_heads, const int* alignment_heads, int frames, int max_length, int sequence_length) override {
    cuda::LaunchCopyCrossQKSingleDecodeStep(GetStream(), cross_qk_buffer_data, qk_layer_pointers, token_index, batch_beam_size, num_layers, num_heads, num_alignment_heads, alignment_heads, frames, max_length, sequence_length);
  }

  void CopyCrossQK(Ort::Float16_t* cross_qk_buffer_data, void** qk_layer_pointers, int token_index, int batch_beam_size, int num_layers, int num_heads, int num_alignment_heads, const int* alignment_heads, int frames, int max_length, int sequence_length) override {
    cuda::LaunchCopyCrossQKSingleDecodeStep(GetStream(), reinterpret_cast<uint16_t*>(cross_qk_buffer_data), qk_layer_pointers, token_index, batch_beam_size, num_layers, num_heads, num_alignment_heads, alignment_heads, frames, max_length, sequence_length);
  }

  void FinalizeCrossQK(int iteration_number, int context_decoding_len, int batch_size, int num_beams, int max_length, int num_alignment_heads, int frames_of_k, const float* cross_qk_buffer_data, float* cross_qk_output, int num_return_sequences, const int* cache_indir_data) override {
    cuda::LaunchFinalizeCrossQK(GetStream(), iteration_number, context_decoding_len, batch_size, num_beams, max_length, num_alignment_heads, frames_of_k, cross_qk_buffer_data, cross_qk_output, num_return_sequences, cache_indir_data);
  }

  void FinalizeCrossQK(int iteration_number, int context_decoding_len, int batch_size, int num_beams, int max_length, int num_alignment_heads, int frames_of_k, const Ort::Float16_t* cross_qk_buffer_data, Ort::Float16_t* cross_qk_output, int num_return_sequences, const int* cache_indir_data) override {
    cuda::LaunchFinalizeCrossQK(GetStream(), iteration_number, context_decoding_len, batch_size, num_beams, max_length, num_alignment_heads, frames_of_k, reinterpret_cast<const uint16_t*>(cross_qk_buffer_data), reinterpret_cast<uint16_t*>(cross_qk_output), num_return_sequences, cache_indir_data);
  }

  void LaunchAddLogitsMask(float* batch_logits, int batch_beam_size, int vocab_size, const uint32_t* logits_mask) override {
    cuda::LaunchAddLogitsMask(batch_logits, batch_beam_size, vocab_size, logits_mask, GetStream());
  }

  void GetAvailableMemory(size_t& free_bytes, size_t& total_bytes) override {
    UseBoundDevice();
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  }

  std::optional<DedicatedDeviceMemory> GetDedicatedMemoryInfo() noexcept override {
#if defined(_WIN32)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, EffectiveDeviceId()) != cudaSuccess || prop.luidDeviceNodeMask == 0) {
      static_cast<void>(cudaGetLastError());
      return std::nullopt;
    }
    LUID luid{};
    static_assert(sizeof(prop.luid) == sizeof(luid));
    std::memcpy(&luid, prop.luid, sizeof(luid));

    HMODULE dxgi_mod = LoadLibraryW(L"dxgi.dll");
    if (!dxgi_mod) return std::nullopt;
    struct ModuleGuard {
      HMODULE h;
      ~ModuleGuard() {
        if (h) FreeLibrary(h);
      }
    } mod_guard{dxgi_mod};

    using FnCreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID, void**);
    auto create_factory = reinterpret_cast<FnCreateDXGIFactory1>(GetProcAddress(dxgi_mod, "CreateDXGIFactory1"));
    if (!create_factory) return std::nullopt;

    IDXGIFactory4* factory = nullptr;
    if (FAILED(create_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
      return std::nullopt;
    }
    IDXGIAdapter1* adapter = nullptr;
    std::optional<DedicatedDeviceMemory> dedicated;
    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&adapter))) &&
        adapter) {
      DXGI_ADAPTER_DESC1 desc{};
      if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.DedicatedVideoMemory > 0) {
        dedicated = DedicatedDeviceMemory{static_cast<size_t>(desc.DedicatedVideoMemory), std::nullopt};
        // cudaMemGetInfo's usage spans local and shared memory, so the free dedicated memory is the OS budget of the
        // device-local segment minus its current usage, and stays unknown if that segment cannot be queried.
        IDXGIAdapter3* adapter3 = nullptr;
        if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3))) &&
            adapter3) {
          dedicated->available_bytes =
              QueryCudaNodeMemory(prop.luidDeviceNodeMask, [&](uint32_t node) -> std::optional<size_t> {
                DXGI_QUERY_VIDEO_MEMORY_INFO local{};
                if (FAILED(adapter3->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) {
                  return std::nullopt;
                }
                const uint64_t free_local = local.Budget > local.CurrentUsage ? local.Budget - local.CurrentUsage : 0;
                return static_cast<size_t>(std::min<uint64_t>(free_local, desc.DedicatedVideoMemory));
              });
          adapter3->Release();
        }
      }
      adapter->Release();
    }
    factory->Release();
    return dedicated;
#else
    return std::nullopt;
#endif
  }

  struct DriverVmmTable {
    using FnCuInit = CUresult(CUDAAPI*)(unsigned int);
    using FnGetGranularity = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnAddressReserve = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnAddressFree = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                                           unsigned long long);
    using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
    using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnMemSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

    FnCuInit cu_init{};
    FnGetGranularity get_granularity{};
    FnAddressReserve address_reserve{};
    FnAddressFree address_free{};
    FnMemCreate mem_create{};
    FnMemRelease mem_release{};
    FnMemMap mem_map{};
    FnMemUnmap mem_unmap{};
    FnMemSetAccess mem_set_access{};
    bool ok{false};

    static const DriverVmmTable& Get() noexcept {
      static const DriverVmmTable tbl = Load();
      return tbl;
    }

    static DriverVmmTable Load() noexcept {
      DriverVmmTable t{};
#if defined(_WIN32)
      HMODULE mod = GetModuleHandleA("nvcuda.dll");
      // The driver ships in the system directory; never resolve it through the DLL search path.
      if (!mod) mod = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
      if (!mod) return t;
      auto sym = [mod](const char* n) -> void* { return reinterpret_cast<void*>(GetProcAddress(mod, n)); };
#else
      void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (!mod) mod = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
      if (!mod) return t;
      auto sym = [mod](const char* n) -> void* { return dlsym(mod, n); };
#endif
      t.cu_init = reinterpret_cast<FnCuInit>(sym("cuInit"));
      t.get_granularity = reinterpret_cast<FnGetGranularity>(sym("cuMemGetAllocationGranularity"));
      t.address_reserve = reinterpret_cast<FnAddressReserve>(sym("cuMemAddressReserve"));
      t.address_free = reinterpret_cast<FnAddressFree>(sym("cuMemAddressFree"));
      t.mem_create = reinterpret_cast<FnMemCreate>(sym("cuMemCreate"));
      t.mem_release = reinterpret_cast<FnMemRelease>(sym("cuMemRelease"));
      t.mem_map = reinterpret_cast<FnMemMap>(sym("cuMemMap"));
      t.mem_unmap = reinterpret_cast<FnMemUnmap>(sym("cuMemUnmap"));
      t.mem_set_access = reinterpret_cast<FnMemSetAccess>(sym("cuMemSetAccess"));
      if (t.cu_init && t.get_granularity && t.address_reserve && t.address_free && t.mem_create && t.mem_release &&
          t.mem_map && t.mem_unmap && t.mem_set_access && t.cu_init(0) == CUDA_SUCCESS) {
        t.ok = true;
      }
      return t;
    }
  };

  virtual int EffectiveDeviceId() const noexcept {
    return device_id_;
  }

  size_t GetVmmGranularity() const noexcept override {
    const auto& vmm = DriverVmmTable::Get();
    const int dev = EffectiveDeviceId();
    if (!vmm.ok || dev < 0) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t min_gran = 0;
    if (vmm.get_granularity(&min_gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || min_gran == 0) {
      return 0;
    }
    size_t rec_gran = 0;
    if (vmm.get_granularity(&rec_gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || rec_gran == 0) {
      rec_gran = min_gran;
    }
    size_t gran = ((std::max(min_gran, rec_gran) + min_gran - 1) / min_gran) * min_gran;
    constexpr size_t kPreferredPageBytes = 2ULL << 20;  // 2 MiB
    if (gran < kPreferredPageBytes) {
      gran = ((kPreferredPageBytes + gran - 1) / gran) * gran;
    }
    return gran;
  }

  void* VmmReserve(size_t bytes, size_t alignment) override {
    const auto& vmm = DriverVmmTable::Get();
    if (!vmm.ok || bytes == 0) return nullptr;
    CUdeviceptr va = 0;
    if (vmm.address_reserve(&va, bytes, alignment, 0, 0) != CUDA_SUCCESS || va == 0) {
      return nullptr;
    }
    return reinterpret_cast<void*>(static_cast<uintptr_t>(va));
  }

  void VmmFree(void* va, size_t bytes) noexcept override {
    if (!va || bytes == 0) return;
    const auto& vmm = DriverVmmTable::Get();
    if (!vmm.ok) return;
    static_cast<void>(vmm.address_free(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(va)), bytes));
  }

  bool VmmMapPage(void* page_va, size_t page_bytes, VmmPage& page) override {
    page = {};
    const int dev = EffectiveDeviceId();
    if (!page_va || page_bytes == 0 || dev < 0) return false;
    const auto& vmm = DriverVmmTable::Get();
    if (!vmm.ok) return false;
    UseBoundDevice();
    if (cudaSetDevice(dev) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return false;
    }
    static_cast<void>(cudaFree(nullptr));

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;

    CUmemGenericAllocationHandle h = 0;
    const CUdeviceptr va = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(page_va));
    if (vmm.mem_create(&h, page_bytes, &prop, 0) != CUDA_SUCCESS || h == 0) {
      return false;
    }
    page.handle = static_cast<uint64_t>(h);
    if (vmm.mem_map(va, page_bytes, 0, h, 0) != CUDA_SUCCESS) {
      VmmUnmapPage(page_va, page_bytes, page);
      return false;
    }
    page.mapped = true;
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (vmm.mem_set_access(va, page_bytes, &acc, 1) != CUDA_SUCCESS) {
      VmmUnmapPage(page_va, page_bytes, page);
      return false;
    }
    cudaStream_t stream = GetStream();
    if (cudaMemsetAsync(page_va, 0, page_bytes, stream) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      VmmUnmapPage(page_va, page_bytes, page);
      return false;
    }
    return true;
  }

  bool VmmUnmapPage(void* page_va, size_t page_bytes, VmmPage& page) noexcept override {
    if (!page_va || page_bytes == 0) return false;
    const auto& vmm = DriverVmmTable::Get();
    if (!vmm.ok) return false;
    const CUdeviceptr va = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(page_va));
    return ReleaseVmmPage(
        page, [&] { return vmm.mem_unmap(va, page_bytes) == CUDA_SUCCESS; },
        [&](uint64_t handle) {
          return vmm.mem_release(static_cast<CUmemGenericAllocationHandle>(handle)) == CUDA_SUCCESS;
        });
  }

  using FnSetReclaim = uint64_t (*)(int, uint64_t);

  static FnSetReclaim ResolveElasticMoeReclaimFn() noexcept {
    FnSetReclaim fn = nullptr;
#if defined(_WIN32)
    for (const char* env_var : {"ORT_CUDA_PLUGIN_EP_PATH", "ORT_CUDA_PLUGIN_PATH"}) {
      if (const char* env_path = std::getenv(env_var); env_path && *env_path) {
        if (HMODULE mod = GetModuleHandleA(env_path)) {
          if (auto p = reinterpret_cast<FnSetReclaim>(GetProcAddress(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"))) {
            return p;
          }
        }
      }
    }
    for (const char* mod_name :
         {"onnxruntime_providers_cuda.dll", "onnxruntime_providers_cuda_plugin.dll", "onnxruntime.dll"}) {
      if (HMODULE mod = GetModuleHandleA(mod_name)) {
        if (auto p = reinterpret_cast<FnSetReclaim>(GetProcAddress(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"))) {
          return p;
        }
      }
    }
    // Scan all loaded modules in the process so custom `--plugin` DLL filenames are also resolved.
    DWORD needed = 0;
    HANDLE proc = GetCurrentProcess();
    if (K32EnumProcessModules(proc, nullptr, 0, &needed) && needed > 0) {
      std::vector<HMODULE> mods(needed / sizeof(HMODULE) + 16);
      DWORD actual = 0;
      if (K32EnumProcessModules(proc, mods.data(), static_cast<DWORD>(mods.size() * sizeof(HMODULE)), &actual)) {
        const size_t count = std::min(mods.size(), static_cast<size_t>(actual / sizeof(HMODULE)));
        for (size_t i = 0; i < count; ++i) {
          if (!mods[i]) continue;
          if (auto p = reinterpret_cast<FnSetReclaim>(
                  GetProcAddress(mods[i], "OrtCudaMoeSetDeviceElasticReclaimBytes"))) {
            return p;
          }
        }
      }
    }
#else
    for (const char* env_var : {"ORT_CUDA_PLUGIN_EP_PATH", "ORT_CUDA_PLUGIN_PATH"}) {
      if (const char* env_path = std::getenv(env_var); env_path && *env_path) {
        if (void* mod = dlopen(env_path, RTLD_LAZY | RTLD_NOLOAD)) {
          fn = reinterpret_cast<FnSetReclaim>(dlsym(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"));
          dlclose(mod);
          if (fn) return fn;
        }
      }
    }
    fn = reinterpret_cast<FnSetReclaim>(dlsym(RTLD_DEFAULT, "OrtCudaMoeSetDeviceElasticReclaimBytes"));
    if (fn) return fn;
    for (const char* soname :
         {"libonnxruntime_providers_cuda.so", "libonnxruntime_providers_cuda_plugin.so",
          "libonnxruntime_providers_cuda.dylib", "libonnxruntime_providers_cuda_plugin.dylib"}) {
      if (void* mod = dlopen(soname, RTLD_LAZY | RTLD_NOLOAD)) {
        fn = reinterpret_cast<FnSetReclaim>(dlsym(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"));
        dlclose(mod);
        if (fn) return fn;
      }
    }
#if defined(__linux__)
    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t /*size*/, void* data) -> int {
          if (!info || !info->dlpi_name || !*info->dlpi_name) return 0;
          if (void* mod = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD)) {
            auto sym = reinterpret_cast<FnSetReclaim>(dlsym(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"));
            dlclose(mod);
            if (sym) {
              *static_cast<FnSetReclaim*>(data) = sym;
              return 1;
            }
          }
          return 0;
        },
        &fn);
#elif defined(__APPLE__)
    const uint32_t img_count = _dyld_image_count();
    for (uint32_t i = 0; i < img_count && !fn; ++i) {
      if (const char* name = _dyld_get_image_name(i); name && *name) {
        if (void* mod = dlopen(name, RTLD_LAZY | RTLD_NOLOAD)) {
          fn = reinterpret_cast<FnSetReclaim>(dlsym(mod, "OrtCudaMoeSetDeviceElasticReclaimBytes"));
          dlclose(mod);
        }
      }
    }
#endif
#endif
    return fn;
  }

  bool HasElasticMoeReclaimApi() const noexcept override {
    return ResolveElasticMoeReclaimFn() != nullptr;
  }

  uint64_t SetElasticMoeReclaimBytes(uint64_t reclaim_bytes) noexcept override {
    const int dev = EffectiveDeviceId();
    if (dev < 0) return 0;
    const FnSetReclaim fn = ResolveElasticMoeReclaimFn();
    return fn ? fn(dev, reclaim_bytes) : 0;
  }

  // Cached working set for the on-device ArgMax (Top-K, k=1) path.
  std::mutex topk_mutex_;
  std::unique_ptr<cuda::TopkData> topk_data_;
  int topk_batch_{0};
  int topk_vocab_{0};
  cuda_unique_ptr<float> argmax_fp32_;  // fp16 -> fp32 scratch (device)
  size_t argmax_fp32_count_{0};
  cuda_host_unique_ptr<int32_t> argmax_host_;  // pinned host buffer for the small index copy
  size_t argmax_host_count_{0};
  cuda_host_unique_ptr<int32_t> topk_indices_host_;  // pinned host buffer for the top-k index copy
  cuda_host_unique_ptr<float> topk_scores_host_;     // pinned host buffer for the top-k score copy
  size_t topk_host_count_{0};
  std::mutex state_update_replay_mutex_;
  cuda_unique_ptr<cuda::StateUpdateReplayDescGpu> state_update_replay_descriptors_;
  size_t state_update_replay_capacity_{0};
  std::vector<cuda::StateUpdateReplayDescGpu> ordered_replay_descriptors_;  // host scratch, fast kernel first
  cuda_unique_ptr<cuda::TableRowCompactionDescGpu> table_compaction_descriptors_;
  size_t table_compaction_capacity_{0};
  std::vector<cuda::TableRowCompactionDescGpu> compaction_host_scratch_;
  cuda::TableRowCompactionBatchGpu compaction_batch_{};
  int device_id_{};  // device the allocator binds to; 0 unless a derived interface binds another
};

struct CudaInterfaceImpl final : CudaInterfaceImplBase {
  DeviceType GetType() const override { return DeviceType::CUDA; }
  int EffectiveDeviceId() const noexcept override {
    const int bound = g_stream_device_id.load(std::memory_order_acquire);
    if (bound >= 0) return bound;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return 0;
    }
    return dev;
  }
  std::optional<bool> GetIsIntegrated(std::string& error) override {
    int integrated{};
    // The selected primary device, the one GetAvailableMemory() reports on (not always ordinal 0 with multi-GPU).
    const auto result = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, EffectiveDeviceId());
    if (result != cudaSuccess) {
      error = cudaGetErrorString(result);
      return std::nullopt;
    }
    return integrated != 0;
  }
  int GetDeviceId(const ProviderOptions* user_options) override {
    int requested_id = -1;
    if (user_options) {
      for (const auto& [name, value] : user_options->options) {
        if (name == "device_id" && !value.empty()) {
          size_t consumed = 0;
          long long parsed = -1;
          try {
            parsed = std::stoll(value, &consumed);
          } catch (...) {
            parsed = -1;
          }
          if (consumed != value.size() || parsed < 0 || parsed > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("CUDA execution provider device_id must be a non-negative integer, got '" +
                                        value + "'.");
          }
          requested_id = static_cast<int>(parsed);
          break;
        }
      }
    }
    if (requested_id >= 0) {
      return EnsureStream(requested_id);
    }
    const int bound_device_id = g_stream_device_id.load(std::memory_order_acquire);
    if (bound_device_id >= 0) {
      return bound_device_id;
    }
    int device_id{};
    CUDA_CHECK(cudaGetDevice(&device_id));
    return device_id;
  }
  bool SupportsOffsetTensorViews() const override { return true; }
  bool SupportsTransactionalFixedState() const override { return true; }
  bool RecyclesHostMirrorsAfterUpload(size_t bytes) const override {
    return PinnedHostPool::Pooled(bytes);
  }
  bool SupportsCompactStateReplay() const override { return true; }
  int GetWindowedKeyValueCacheSize(const Config::Model::Decoder& decoder,
                                   const Config::Search& search,
                                   int max_length) const override {
    if (!decoder.sliding_window.has_value() ||
        decoder.sliding_window->window_size <= 0) {
      return 0;
    }

    const int window_size = decoder.sliding_window->window_size;
    const auto& chunk_size_opt = search.chunk_size;
    const size_t chunk_slack =
        (chunk_size_opt.has_value() && *chunk_size_opt > 0) ? *chunk_size_opt - 1 : 0;
    const int raw_config_slack = decoder.sliding_window->cache_slack;
    const size_t config_slack = static_cast<size_t>(
        std::max(0, raw_config_slack > 0 ? raw_config_slack : 0));
    const size_t desired = static_cast<size_t>(window_size) + std::max(chunk_slack, config_slack);
    // GQA requires a full window even when generation stops before the window fills.
    return desired >= static_cast<size_t>(max_length) ? std::max(window_size, max_length) : static_cast<int>(desired);
  }

  bool UsesNonRewindableWindowedKeyValueCache(const Config::Model::Decoder& decoder) const override {
    return decoder.sliding_window &&
           decoder.sliding_window->slide_key_value_cache;
  }
};

struct NvTensorRtRtxInterfaceImpl final : CudaInterfaceImplBase {
  NvTensorRtRtxInterfaceImpl() {
    // Create the stream now, on the device current at construction. SelectDevice moves it to another device if needed.
    stream_device_id_ = EnsureStream(-1);
  }

  DeviceType GetType() const override { return DeviceType::NvTensorRtRtx; }
  std::string GetExecutionProviderName() const override { return "NvTensorRtRtx"; }
  int GetDeviceId(const ProviderOptions*) override { return device_id_; }

  // The allocator binds to the device selected for this interface, which need not be the calling thread's current one.
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return OrtMemoryInfo::Create("Cuda",
                                 OrtAllocatorType::OrtDeviceAllocator,
                                 device_id_,
                                 OrtMemType::OrtMemTypeDefault);
  }

  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    if (!user_options) return;

    // The trivial init session is used to create the device allocator, so it must run on the same
    // device as the model session. For the plugin EP, the device is selected through device_filtering_options,
    // which EnsureDeviceOrtInit already copies. The built-in EP is selected only by its device_id option, so
    // forward that, otherwise the init session runs on device 0 and does not provide an allocator for the
    // device this interface is bound to.
    for (const auto& opt : user_options->options) {
      if (opt.first == "device_id") {
        init_options.options.emplace_back(opt);
        return;
      }
    }
  }

  // The interface, its stream and the global device allocator are shared by every model in the process,
  // so they can only be bound to one device. Recreate the stream on the selected device if it is not yet
  // bound, i.e. before it is first handed to an EP. Model inits may run concurrently, so binding is
  // serialized. Makes the selected device current on the calling thread.
  void SelectDevice(int device_id) override {
    std::scoped_lock lock{device_binding_mutex_};
    if (stream_bound_) {
      if (device_id != device_id_)
        throw std::runtime_error("NvTensorRtRtx device interface is already bound to CUDA device " +
                                 std::to_string(device_id_) + ", but this model requested device " +
                                 std::to_string(device_id) + ". Models in one process must target the same device.");
      CUDA_CHECK(cudaSetDevice(device_id));
      return;
    }
    CUDA_CHECK(cudaSetDevice(device_id));
    if (device_id != stream_device_id_) {
      {
        std::lock_guard<std::mutex> stream_lock{g_stream_mutex};
        g_stream.Recreate();
        g_stream_device_id.store(device_id, std::memory_order_release);
      }
      stream_device_id_ = device_id;
    }
    device_id_ = device_id;
    stream_bound_ = true;
    g_bound_device_id.store(device_id, std::memory_order_release);
  }

  // Handing the stream to an EP binds the interface to the stream's device: it can no longer be recreated
  // on another one without invalidating the stream that session holds.
  void* GetCudaStream() override {
    std::scoped_lock lock{device_binding_mutex_};
    if (!stream_bound_) {
      device_id_ = stream_device_id_;
      stream_bound_ = true;
      g_bound_device_id.store(device_id_, std::memory_order_release);
    }
    return GetStream();
  }

  int GetWindowedKeyValueCacheSize(const Config::Model::Decoder& decoder,
                                   const Config::Search& /*search*/,
                                   int max_length) const override {
    if (!decoder.sliding_window.has_value() ||
        decoder.sliding_window->window_size <= 0) {
      return 0;
    }
    return std::min(max_length, decoder.sliding_window->window_size);
  }

  bool ShouldUseStaticPositionInputsForSharedBuffers(const Config::Model& /*model*/) const override {
    return true;
  }

  bool UsesNonRewindableWindowedKeyValueCache(const Config::Model::Decoder& /*decoder*/) const override {
    return false;
  }

  bool SupportsPhi3RopeRewind(const Config& config) const override {
    for (const auto& provider_options : config.model.decoder.session_options.provider_options) {
      if (provider_options.name != "NvTensorRtRtx")
        continue;

      for (const auto& [name, value] : provider_options.options) {
        if (name != "multi_rotary_cache_concat_offset")
          continue;

        int offset{};
        const auto* const value_begin = value.data();
        const auto* const value_end = value_begin + value.size();
        const auto [parse_end, error_code] = std::from_chars(value_begin, value_end, offset);
        return error_code == std::errc{} && parse_end == value_end && offset > 0 &&
               offset <= config.model.context_length;
      }
    }

    return false;
  }

 private:
  std::mutex device_binding_mutex_;
  int stream_device_id_{};  // device g_stream was created on
  bool stream_bound_{};     // device_id_ and g_stream are fixed once set
};

std::unique_ptr<DeviceInterface> g_cuda_device;

// Set once this library's statics are being destroyed, which happens before ShutdownInterface() is called by a host that
// exits without OgaShutdown(). g_cuda_device is already destroyed then and must not be reset again. The marker is defined
// after g_cuda_device so that it is destroyed first. The flag is constant-initialized, so it stays valid during teardown.
bool g_statics_destroyed = false;
struct StaticsDestroyedMarker {
  ~StaticsDestroyedMarker() { g_statics_destroyed = true; }
} g_statics_destroyed_marker;

DeviceInterface& GetCudaDeviceInterface() { return *g_cuda_device; }

LogItems& GetLogItems() { return gp_genai->GetLogItems(); }
std::ostream& operator<<(std::ostream& stream, SGR sgr_code) { return gp_genai->operator_leftshift(stream, sgr_code); }
std::ostream& Log(std::string_view label, std::string_view text) { return gp_genai->Log(label, text); }

// Duplicate of logging.cpp function
std::ostream& Log(std::string_view label, const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  va_list args_copy;
  va_copy(args_copy, args);
  size_t len = vsnprintf(0, 0, fmt, args_copy);
  if (len <= 0) {
    throw std::runtime_error("Invalid format");
  }
  std::unique_ptr<char[]> buf(new char[len + 1]);
  vsnprintf(buf.get(), len + 1, fmt, args);
  va_end(args);
  return Log(label, std::string(buf.get(), buf.get() + len));
}

template <>
void DumpSpan<float>(std::ostream& stream, std::span<const float> values) { return gp_genai->DumpSpan(stream, values); }
template <>
void DumpSpan<int>(std::ostream& stream, std::span<const int> values) { return gp_genai->DumpSpan(stream, values); }

void Sequences::AfterAppendNextTokens(DeviceSpan<int32_t>& next_tokens, size_t batch_beam_size) { return gp_genai->Sequences_AfterAppendNextTokens(this, next_tokens, batch_beam_size); }
void Sequences::RewindTo(size_t new_length) { return gp_genai->Sequences_RewindTo(this, new_length); }
}  // namespace Generators

#ifdef _WIN32
// Override default new/delete so that we match the host's allocator
// Previous implementation calls Generators::gp_genai->HeapAllocate(n) or HeapFree(p).
// But memory allocation might be called before gp_genai created so gp_genai might be nullptr, which causes crash.
// Here we just copy the implementation of HeapAllocate and HeapFree to avoid initialization order issue.
_Ret_notnull_ _Post_writable_byte_size_(n) void* operator new(size_t n) {
  return std::malloc(n);
}
void operator delete(void* p) noexcept {
  return std::free(p);
}

void operator delete(void* p, size_t /*size*/) noexcept {
  return std::free(p);
}
#endif

extern "C" {
uint32_t GetInterfaceVersion() {
  return Generators::kDeviceInterfaceVersion;
}

void ShutdownInterface() {
  if (Generators::g_statics_destroyed) return;
  Generators::g_cuda_device.reset();
}

Generators::DeviceInterface* GetInterface(GenaiInterface* p_genai, const char* deviceType, const OrtApi* ort_api) {
  if (!deviceType) {
    Generators::g_cuda_device.reset();
    return nullptr;
  }
  Generators::gp_genai = p_genai;
  // Ensure Ort::api is initialized in this shared library (onnxruntime-genai-cuda add-on) immediately. Delaying the
  // initialization to CudaInterfaceImplBase::InitOrt would be inadequate, as GetMemoryInfo runs before InitOrt.
  Ort::api = ort_api;
  // A library that is still mapped from an earlier init (OgaShutdown() does not unload it while a qwen4 plane built into it
  // is loaded) still holds that init's interface. Destroy it first: it releases the stream and the allocator pointer that the
  // new interface takes over.
  Generators::g_cuda_device.reset();
  if (strcasecmp(deviceType, "NvTensorRtRtx") == 0) {
    Generators::g_cuda_device = std::make_unique<Generators::NvTensorRtRtxInterfaceImpl>();
  } else {
    Generators::g_cuda_device = std::make_unique<Generators::CudaInterfaceImpl>();
  }
  return Generators::g_cuda_device.get();
}
}
