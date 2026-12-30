// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
/* Qwen3.8-Flash CUDA data plane for GenAI (model.type "qwen4_graph"). The kernels are the research data plane of
 * CG/mtp_runner/dataplane/mtp_plane.cu (unchanged arithmetic and launch shapes); the device_* / host_* / memcpy_* functions at
 * the end are the CUDA runtime helpers the GenAI model code needs (allocation, host registration, copies, sync) so that the
 * core GenAI library does not link cudart. The exported C ABI is described in qwen4_plane_abi.h.
 *
 * Device data plane for the MTP(1) loop.  All kernels take device pointers only (no host scalars that change per cycle),
 * so every sequence below can be captured into a CUDA graph.
 *
 *  k_prep         : write graph-row inputs for one token: input_ids, position_ids, committed_length, the in-place
 *                   past_position_ids slot, the PLE embedding row (n-gram hash + gather from the host-registered FP8
 *                   table + dequantisation; bit-identical to Qwen4ExpCPUPLELookup) and the next PLE context.
 *  k_argmax_part  : stage 1 of a deterministic (smallest index on ties) argmax over bf16 logits.
 *  k_post_tok     : verify epilogue: accept test, token/state outputs, status OR, publish a result record to pinned
 *                   memory (the host spin-waits on result[0]).
 *  k_post1        : plain S=1 step epilogue (argmax merge, commit one token, publish).
 *  k_head_prep/post: MTP head launch preparation and draft publication.
 *  k_or_status    : accumulate validation status words (deferred check during prefill).
 *  k_prep_tree    : k_prep for all rows of a speculative tree, whose tokens are kernel arguments.
 *  k_prep_drafted_tree : k_prep_tree for a tree that the drafter left in device memory.
 *  k_publish_tree : k_or_status after the target graph of a tree, and the rows' next tokens for the host.
 *  k_start_draft, k_walk_tree : the inputs of the drafter for the rows that the verify step before it accepts.
 *  k_build_tree   : the speculative tree of a step from the scores of the drafter.
 *  k_sample_rows  : the sampled next tokens of the rows of a tree.
 */
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cfloat>
#include <cstring>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <memoryapi.h>
#endif

#include "qwen4_parallel_pool.h"
#include "qwen4_plane_abi.h"
#include "qwen4_sample_noise.h"

typedef long long i64;
typedef Qwen4PleParams PleParams;

// Every CUDA step of the staged PLE path (pinned allocation, device aliasing, device-to-host copy, synchronisation) goes
// through the helpers below, which report the cudaError_t and clear CUDA's last-error state on failure. Built with
// QWEN4_PLANE_TEST_HOOKS (see qwen4_plane_abi.h) they can also be made to fail on demand and are counted; otherwise they
// forward to CUDA. The hook state is guarded by g_staged_ple_mu like the staged state itself.
#ifdef QWEN4_PLANE_TEST_HOOKS
struct StagedTestHooks {
  std::mutex fault_mu;
  int fault_site = QWEN4_PLANE_FAULT_NONE;
  int fault_skip = 0;
  int fault_error = 0;
  std::atomic<long long> gather_rows{0};
  std::atomic<long long> staged_launches{0};
  std::atomic<long long> global_cleanups{0};
  std::atomic<long long> live_pinned{0};
  std::atomic<long long> unfenced_drains{0};
  std::atomic<long long> environment_reads{0};
};
static StagedTestHooks g_test_hooks;

static inline cudaError_t hook_fault(int site) {
  std::lock_guard<std::mutex> lock(g_test_hooks.fault_mu);
  if (g_test_hooks.fault_site != site) return cudaSuccess;
  if (g_test_hooks.fault_skip > 0) {
    --g_test_hooks.fault_skip;
    return cudaSuccess;
  }
  g_test_hooks.fault_site = QWEN4_PLANE_FAULT_NONE;
  return (cudaError_t)g_test_hooks.fault_error;
}
static inline void hook_gather(long long rows = 1) { g_test_hooks.gather_rows.fetch_add(rows, std::memory_order_relaxed); }
static inline void hook_launch() { g_test_hooks.staged_launches.fetch_add(1, std::memory_order_relaxed); }
static inline void hook_cleanup() { g_test_hooks.global_cleanups.fetch_add(1, std::memory_order_relaxed); }
static inline void hook_pinned(int delta) { g_test_hooks.live_pinned.fetch_add(delta, std::memory_order_relaxed); }
static inline void hook_unfenced_drain() { g_test_hooks.unfenced_drains.fetch_add(1, std::memory_order_relaxed); }
static inline void hook_environment_read() { g_test_hooks.environment_reads.fetch_add(1, std::memory_order_relaxed); }
#else
static inline cudaError_t hook_fault(int) { return cudaSuccess; }
static inline void hook_gather(long long = 1) {}
static inline void hook_launch() {}
static inline void hook_cleanup() {}
static inline void hook_pinned(int) {}
static inline void hook_unfenced_drain() {}
static inline void hook_environment_read() {}
#endif

template <typename T>
static inline cudaError_t staged_host_alloc(T** ptr, size_t bytes, unsigned int flags) {
  void* raw = nullptr;
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_HOST_ALLOC);
  if (err == cudaSuccess) err = cudaHostAlloc(&raw, bytes, flags);
  if (err != cudaSuccess) {
    cudaGetLastError();
    *ptr = nullptr;
    return err;
  }
  *ptr = static_cast<T*>(raw);
  hook_pinned(1);
  return cudaSuccess;
}

static inline void staged_host_free(void* ptr) {
  if (ptr == nullptr) return;
  if (cudaFreeHost(ptr) != cudaSuccess) cudaGetLastError();
  hook_pinned(-1);
}

static inline cudaError_t staged_malloc(unsigned char** ptr, size_t bytes) {
  *ptr = nullptr;
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_HOST_MALLOC);
  if (err == cudaSuccess) {
    *ptr = static_cast<unsigned char*>(malloc(bytes));
    if (*ptr == nullptr) err = cudaErrorMemoryAllocation;
  }
  return err;
}

// Device address of a mapped pinned buffer. The host pointer is never substituted for it: a failure, or a null result, is an
// error.
static inline cudaError_t staged_device_alias(unsigned char** device_ptr, void* host_ptr) {
  void* raw = nullptr;
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_DEVICE_ALIAS);
  if (err == cudaSuccess) err = cudaHostGetDevicePointer(&raw, host_ptr, 0);
  if (err == cudaSuccess && raw == nullptr) err = cudaErrorInvalidValue;
  if (err != cudaSuccess) {
    cudaGetLastError();
    return err;
  }
  *device_ptr = static_cast<unsigned char*>(raw);
  return cudaSuccess;
}

static inline cudaError_t staged_copy_to_host(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind,
                                              cudaStream_t stream) {
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_COPY);
  if (err == cudaSuccess) err = cudaMemcpyAsync(dst, src, bytes, kind, stream);
  if (err != cudaSuccess) cudaGetLastError();
  return err;
}

static inline cudaError_t staged_stream_sync(cudaStream_t stream) {
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_SYNC);
  if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) cudaGetLastError();
  return err;
}

static inline cudaError_t staged_device_sync() {
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_SYNC);
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  if (err != cudaSuccess) cudaGetLastError();
  return err;
}

// Whether `stream` is being captured into a CUDA graph. A failed query counts as not capturing: whatever the call does next on
// the stream then reports the same failure.
static inline bool staged_stream_is_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return status != cudaStreamCaptureStatusNone;
}

// Creates the completion event of a staged buffer once. A call that cannot get one fails before it touches anything: without
// the event a call on another stream would not know to wait for the kernel that reads the buffer.
static inline cudaError_t staged_ensure_done_event(cudaEvent_t* event) {
  if (*event != nullptr) return cudaSuccess;
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_EVENT_CREATE);
  if (err == cudaSuccess) err = cudaEventCreateWithFlags(event, cudaEventDisableTiming);
  if (err != cudaSuccess) {
    cudaGetLastError();
    *event = nullptr;
  }
  return err;
}

// Records the completion event after the kernel that reads a staged buffer was launched on `stream`, and marks the buffer in
// flight. When the event cannot be recorded the kernel cannot be waited for through it later, so the stream is drained here
// instead, which leaves nothing in flight, and the error is returned: the outputs are complete but the call has failed.
static inline cudaError_t staged_record_done(cudaEvent_t event, cudaStream_t stream, cudaStream_t* last_stream,
                                             bool* in_flight) {
  cudaError_t err = hook_fault(QWEN4_PLANE_FAULT_EVENT_RECORD);
  if (err == cudaSuccess) err = cudaEventRecord(event, stream);
  if (err == cudaSuccess) {
    *last_stream = stream;
    *in_flight = true;
    return cudaSuccess;
  }
  cudaGetLastError();
  *in_flight = false;
  hook_unfenced_drain();
  static_cast<void>(staged_stream_sync(stream));
  return err;
}

// Makes `device` the current device of the calling thread for as long as the object lives, then restores the previous one. A
// negative device, or one that is current already, changes nothing.
class ScopedCurrentDevice {
 public:
  explicit ScopedCurrentDevice(int device) {
    if (device < 0) return;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    if (current == device) return;
    if (cudaSetDevice(device) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    previous_ = current;
  }
  ~ScopedCurrentDevice() {
    if (previous_ >= 0 && cudaSetDevice(previous_) != cudaSuccess) cudaGetLastError();
  }
  ScopedCurrentDevice(const ScopedCurrentDevice&) = delete;
  ScopedCurrentDevice& operator=(const ScopedCurrentDevice&) = delete;

 private:
  int previous_ = -1;
};

// Row 0 of a fold keeps the whole state buffer (`ctl`) in StagedPleWorkspace::scalars, with its two context words behind it.
constexpr size_t kStateWords = QWEN4_PLANE_STATE_MIN_WORDS;
constexpr size_t kScalarWords = 256;
static_assert(kStateWords >= 14, "rows 1..7 of a fold read their draft tokens from words 2 and 8..13 of the state");
static_assert(kStateWords + 2 <= kScalarWords, "the state and the two context words have to fit in the scalars");

struct PleAsyncFoldJob;

// Tuning settings of the staged PLE gather, from the environment. A table's settings are read when it is registered, on the
// thread that registers it, and the prefetch and gather workers use these copies: the engine changes the environment around
// every ORT Run (Qwen4OrtEnvScope) while the workers run, and getenv must not run concurrently with setenv.
struct PleGatherSettings {
  int span = 64;        // ORT_QWEN4_PLE_GATHER_SPAN: rows that a thread of a prefill gather claims at a time
  bool timing = false;  // QWEN4_PLE_TIMING: report the time of the decode gathers
#ifdef _WIN32
  int decode_workers = 4;    // ORT_QWEN4_PLE_DECODE_WORKERS: the first table that needs the shared workers decides
  int decode_mt_min = 16;    // ORT_QWEN4_PLE_DECODE_MT_MIN: misses from which a decode gather uses the workers (0: never)
  int decode_mt_slices = 8;  // ORT_QWEN4_PLE_DECODE_SLICES
#endif
};

struct StagedPleWorkspace {
  std::mutex mu;
  std::atomic<bool> retired{false};
  PleParams params{};
  PleGatherSettings settings;
  // The device the workspace is bound to (see staged_bind_device): the one that was current when a call last found it without
  // CUDA resources and staged something in it. Meaningful only while has_cuda_allocations().
  int owner_device = -1;
  i64* scalars = nullptr;                  // pinned [kScalarWords]: tok/ctl words + ctx_in
  unsigned char* prep_ring = nullptr;      // pinned mapped [kPrepRingRows * kPrepRingRowBytes]
  unsigned char* prep_ring_dev = nullptr;  // device alias for prep_ring
  unsigned int ring_idx = 0;
  i64* prefill_tokens = nullptr;             // pinned [cap_rows]
  unsigned char* prefill_fp8 = nullptr;      // pinned mapped [cap_rows * max_total]
  unsigned char* prefill_fp8_dev = nullptr;  // device alias for prefill_fp8
  size_t prefill_cap_rows = 0;
  size_t prefill_cap_bytes = 0;
  const void* cached_state_ptr = nullptr;
  const void* cached_ctx_out_ptr = nullptr;
  i64 cached_c0 = 0;
  i64 cached_c1 = 0;
  cudaEvent_t prep_done_event = nullptr;
  cudaStream_t last_prep_stream = nullptr;
  bool prep_in_flight = false;
  cudaEvent_t prefill_done_event = nullptr;
  cudaStream_t last_prefill_stream = nullptr;
  bool prefill_in_flight = false;
  // Host PLE n-gram row cache budget per staged workspace: cache_slots rows of kMaxRowBytes (3,264 bytes) of ngram_cache_data,
  // kCacheSlots (131,072 rows = 408 MiB) with at least 48 GiB of host RAM, kMidCacheSlots (65,536 rows = 204 MiB) with at
  // least 28 GiB and kMinCacheSlots (16,384 rows = 51 MiB) below that; ORT_QWEN4_PLE_CACHE_SLOTS overrides it within
  // [kMinOverrideCacheSlots (1,024 rows), kCacheSlots]. The key and validity arrays (6.3 MiB) are sized for kCacheSlots.
  // The bigram and trigram halves are independently keyed but share the original cache data budget. Each half's
  // slot uses only its own span within the row-sized allocation.
  // A slot holds the widest encoded row that a table can have: the 3,072 values that one 1024-thread block gathers (see
  // Qwen4PleParams) as the 96 blocks of 34 bytes of GGUF Q8_0, which is 192 bytes more than the same values take as FP8 or
  // INT8 codes. A row that is wider than a slot is not cached.
  static constexpr size_t kCacheSlots = 131072;
  static constexpr size_t kMidCacheSlots = 65536;
  static constexpr size_t kMinCacheSlots = 16384;
  static constexpr size_t kMinOverrideCacheSlots = 1024;
  static constexpr size_t kMaxRowValues = 3072;
  static constexpr size_t kMaxRowBytes = kMaxRowValues / 32 * 34;
  static constexpr size_t kPrepRingRows = 64;        // rows of the prep ring (a power of two)
  static constexpr size_t kPrepRingRowBytes = 8192;  // bytes of one row of the prep ring
  static constexpr int kMaxBatchRows = QWEN4_PLANE_MAX_PREP_BATCH * QWEN4_PLANE_MAX_PREP_ROWS;
  static constexpr int kMaxBatchHeads = 32;  // ABI limit (see qwen4_plane_abi.h)
  static constexpr int kMaxBatchMisses = kMaxBatchRows * kMaxBatchHeads;
  size_t cache_slots = kCacheSlots;
  unsigned char* ngram_cache_data = nullptr;
  i64 ngram_cache_keys[2][kCacheSlots][3]{};
  unsigned char ngram_cache_valid[2][kCacheSlots]{};
  const unsigned char* batch_miss_srcs[kMaxBatchMisses]{};
  unsigned char* batch_miss_dsts[kMaxBatchMisses]{};
#ifdef _WIN32
  WIN32_MEMORY_RANGE_ENTRY batch_miss_ranges[kMaxBatchMisses]{};
#endif

  // Next-chunk async prefill PLE prefetch state (populated by qwen4_plane_prefetch_ple_rows while the current
  // chunk runs on GPU, consumed by qwen4_plane_ple_rows on exact token/context match).
  std::shared_ptr<PleAsyncFoldJob> prefetch_job;
  uint64_t prefetch_gen = 0;
  uint64_t gpu_submit_epoch = 0;
  std::vector<i64> prefetch_tokens;
  i64 prefetch_ctx0 = 0;
  i64 prefetch_ctx1 = 0;
  int prefetch_n = 0;
  size_t prefetch_row_bytes = 0;
  bool prefetch_valid = false;

  // `scalars` holds the `ctl` snapshot (kStateWords words) that rows 1..7 of a fold read instead of the device. Whatever else
  // writes `scalars` has to drop the snapshot first, or the next fold row would be prepared from words that are not its own.
  void invalidate_fold_snapshot() {
    cached_state_ptr = nullptr;
    cached_ctx_out_ptr = nullptr;
  }

  void invalidate_prefetch() {
    ++prefetch_gen;
    prefetch_valid = false;
    prefetch_n = 0;
    prefetch_row_bytes = 0;
    prefetch_tokens.clear();
  }

  void reset_cache() {
    invalidate_fold_snapshot();
    invalidate_prefetch();
    cached_c0 = 0;
    cached_c1 = 0;
    memset(ngram_cache_valid, 0, sizeof(ngram_cache_valid));
  }

  bool has_cuda_allocations() const {
    return scalars != nullptr || prep_ring != nullptr || prefill_tokens != nullptr || prefill_fp8 != nullptr ||
           prep_done_event != nullptr || prefill_done_event != nullptr;
  }

  void release(bool sync_device) {
    // The kernels that read the buffers run on the device that owns them, and the events and buffers are destroyed there; the
    // device that is current in the calling thread need not be that one. Never hold mu (or g_staged_ple_mu) across
    // cudaDeviceSynchronize(), which waits for all streams on the device including any other model's verify graph waiting on
    // its async PLE worker.
    int dev_to_sync = -1;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (sync_device && has_cuda_allocations()) {
        dev_to_sync = owner_device;
      }
    }
    if (dev_to_sync >= 0) {
      ScopedCurrentDevice on_owner{dev_to_sync};
      if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
      }
    }
    std::lock_guard<std::mutex> lock(mu);
    ScopedCurrentDevice on_owner{has_cuda_allocations() ? owner_device : -1};
    if (prep_done_event) {
      if (cudaEventDestroy(prep_done_event) != cudaSuccess) {
        cudaGetLastError();
      }
      prep_done_event = nullptr;
    }
    last_prep_stream = nullptr;
    prep_in_flight = false;
    if (prefill_done_event) {
      if (cudaEventDestroy(prefill_done_event) != cudaSuccess) {
        cudaGetLastError();
      }
      prefill_done_event = nullptr;
    }
    last_prefill_stream = nullptr;
    prefill_in_flight = false;
    if (scalars) {
      staged_host_free(scalars);
      scalars = nullptr;
    }
    if (prep_ring) {
      staged_host_free(prep_ring);
      prep_ring = nullptr;
      prep_ring_dev = nullptr;
    }
    if (prefill_tokens) {
      staged_host_free(prefill_tokens);
      prefill_tokens = nullptr;
    }
    if (prefill_fp8) {
      staged_host_free(prefill_fp8);
      prefill_fp8 = nullptr;
      prefill_fp8_dev = nullptr;
    }
    if (ngram_cache_data) {
      free(ngram_cache_data);
      ngram_cache_data = nullptr;
    }
    cache_slots = kCacheSlots;
    ring_idx = 0;
    prefill_cap_rows = 0;
    prefill_cap_bytes = 0;
    owner_device = -1;
    prefetch_job.reset();
    reset_cache();
  }

  ~StagedPleWorkspace() { release(false); }
};

// Binds the workspace to the device that is current in the calling thread, which it is not yet while it holds no CUDA
// resources, or checks that this is the device it is bound to. A call on any other device gets cudaErrorInvalidDevice, before
// it copies, gathers or launches anything: the completion events of the workspace can only be recorded on the streams of the
// device that created them, and they are what fences its buffers against a call on another stream.
static inline cudaError_t staged_bind_device(StagedPleWorkspace& ws) {
  int device = -1;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return err;
  }
  if (!ws.has_cuda_allocations()) {
    ws.owner_device = device;
    return cudaSuccess;
  }
  return ws.owner_device == device ? cudaSuccess : cudaErrorInvalidDevice;
}

static std::mutex g_staged_ple_mu;
static std::unordered_map<const void*, std::shared_ptr<StagedPleWorkspace>> g_host_ple_workspaces;
static std::unordered_map<const void*, const void*> g_dev_to_host_ple;
static const void* g_last_staged_host_key = nullptr;
// Loaders (Qwen4Plane objects, possibly several per process) that attach()-ed to this module and have not detached yet.
static int g_attached_loaders = 0;

// Pinned buffers that ensure_staged_buffers has allocated but the workspace does not own yet.
struct PendingStagedBuffers {
  i64* scalars = nullptr;
  unsigned char* prep_ring = nullptr;
  unsigned char* prep_ring_dev = nullptr;
  unsigned char* ngram_cache_data = nullptr;
  i64* prefill_tokens = nullptr;
  unsigned char* prefill_fp8 = nullptr;
  unsigned char* prefill_fp8_dev = nullptr;

  void discard() {
    staged_host_free(scalars);
    staged_host_free(prep_ring);
    free(ngram_cache_data);
    staged_host_free(prefill_tokens);
    staged_host_free(prefill_fp8);
    *this = PendingStagedBuffers{};
  }
};

// Never call this on a worker thread: see PleGatherSettings.
static std::string read_ple_env_single(const char* name) {
  hook_environment_read();
#ifdef _WIN32
  char buf[128]{};
  ::SetLastError(ERROR_SUCCESS);
  const DWORD n = ::GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
  if (n > 0 && n < sizeof(buf)) {
    return std::string(buf, n);
  }
  if (::GetLastError() == ERROR_SUCCESS && n == 0) {
    return {};
  }
#endif
  if (const char* val = std::getenv(name)) {
    return std::string(val);
  }
  return {};
}

static std::string read_ple_env(const char* name) {
  std::string val = read_ple_env_single(name);
  if (!val.empty()) return val;
  constexpr const char kPrimaryPrefix[] = "ORT_QWEN4_";
  constexpr size_t kPrimaryLen = sizeof(kPrimaryPrefix) - 1;
  if (std::strncmp(name, kPrimaryPrefix, kPrimaryLen) == 0) {
    const std::string legacy = std::string("ORT_QWEN38_") + (name + kPrimaryLen);
    return read_ple_env_single(legacy.c_str());
  }
  return {};
}

static PleGatherSettings read_ple_gather_settings() {
  PleGatherSettings settings;
  const auto read_int = [](const char* name, int fallback) {
    const std::string value = read_ple_env(name);
    return value.empty() ? fallback : std::atoi(value.c_str());
  };
  const int span = read_int("ORT_QWEN4_PLE_GATHER_SPAN", settings.span);
  if (span >= 8 && span <= 4096) settings.span = span;
  const std::string timing = read_ple_env("QWEN4_PLE_TIMING");
  settings.timing = !timing.empty() && timing != "0";
#ifdef _WIN32
  settings.decode_workers = std::clamp(read_int("ORT_QWEN4_PLE_DECODE_WORKERS", settings.decode_workers), 1, 12);
  settings.decode_mt_min = read_int("ORT_QWEN4_PLE_DECODE_MT_MIN", settings.decode_mt_min);
  settings.decode_mt_slices = std::clamp(read_int("ORT_QWEN4_PLE_DECODE_SLICES", settings.decode_mt_slices), 2, 32);
#endif
  return settings;
}

static size_t resolve_ple_cache_slots() {
  const std::string env_slots = read_ple_env("ORT_QWEN4_PLE_CACHE_SLOTS");
  if (!env_slots.empty()) {
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(env_slots.c_str(), &end, 10);
    if (end != env_slots.c_str() && *end == '\0' && parsed > 0) {
      if (parsed <= static_cast<long long>(StagedPleWorkspace::kMinOverrideCacheSlots)) {
        return StagedPleWorkspace::kMinOverrideCacheSlots;
      }
      size_t pow2 = StagedPleWorkspace::kMinOverrideCacheSlots;
      while (pow2 * 2 <= static_cast<size_t>(parsed) && pow2 * 2 <= StagedPleWorkspace::kCacheSlots) {
        pow2 *= 2;
      }
      return pow2;
    }
  }
  cudaDeviceProp prop{};
  int cur_dev = 0;
  const bool is_integrated =
      (cudaGetDevice(&cur_dev) == cudaSuccess && cudaGetDeviceProperties(&prop, cur_dev) == cudaSuccess && prop.integrated);
  if (!is_integrated) {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
      if (ms.ullTotalPhys >= (48ULL << 30)) return StagedPleWorkspace::kCacheSlots;
      return (ms.ullTotalPhys >= (28ULL << 30)) ? StagedPleWorkspace::kMidCacheSlots : StagedPleWorkspace::kMinCacheSlots;
    }
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
      const unsigned long long total_ram = (unsigned long long)pages * (unsigned long long)psize;
      if (total_ram >= (48ULL << 30)) return StagedPleWorkspace::kCacheSlots;
      return (total_ram >= (28ULL << 30)) ? StagedPleWorkspace::kMidCacheSlots : StagedPleWorkspace::kMinCacheSlots;
    }
#endif
  }
  size_t free_mem = 0, total_mem = 0;
  if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
    if (free_mem < (12ULL << 30)) {
      return StagedPleWorkspace::kMinCacheSlots;
    }
  } else {
    cudaGetLastError();
  }
  return StagedPleWorkspace::kCacheSlots;
}

// Gives the workspace the pinned buffers one call needs: the scalar words and the prep ring and, for rows > 0, a token buffer
// and a mapped FP8 buffer for `rows` rows of `row_bytes` bytes. All or nothing: every new buffer is allocated, and its
// device alias verified, before any of them is published, so on failure what was allocated is freed and the workspace,
// including its recorded capacities, is exactly as it was. Releases registry_lock and ws_lock across cudaDeviceSynchronize()
// when replacing buffers so other models' async fold workers on the same device cannot deadlock, keeping ws_ref alive and
// revalidating liveness, prefetch_job, and gpu_submit_epoch after re-acquiring the locks.
static cudaError_t ensure_staged_buffers(const std::shared_ptr<StagedPleWorkspace>& ws_ref, size_t rows, size_t row_bytes,
                                         std::unique_lock<std::mutex>& registry_lock,
                                         std::unique_lock<std::mutex>& ws_lock,
                                         bool* retry_drain_prefetch = nullptr) {
  StagedPleWorkspace& ws = *ws_ref;
  constexpr size_t kMinPrefillRows = 4096;
  constexpr size_t kMinPrefillBytes = 4096ULL * 4096ULL;
  if (retry_drain_prefetch) *retry_drain_prefetch = false;
  if (rows != 0 && row_bytes != 0 && rows > SIZE_MAX / row_bytes) {
    return cudaErrorInvalidValue;
  }
  const size_t need_bytes = rows * row_bytes;
  for (;;) {
    PendingStagedBuffers fresh;
    size_t new_cache_slots = ws.cache_slots;
    size_t new_rows = ws.prefill_cap_rows;
    size_t new_bytes = ws.prefill_cap_bytes;
    bool replaces_buffer = false;
    cudaError_t err = cudaSuccess;
    if (!ws.scalars) {
      err = staged_host_alloc(&fresh.scalars, kScalarWords * sizeof(i64), cudaHostAllocPortable);
    }
    if (err == cudaSuccess && !ws.prep_ring) {
      err = staged_host_alloc(&fresh.prep_ring, StagedPleWorkspace::kPrepRingRows * StagedPleWorkspace::kPrepRingRowBytes,
                              cudaHostAllocMapped | cudaHostAllocPortable);
      if (err == cudaSuccess) err = staged_device_alias(&fresh.prep_ring_dev, fresh.prep_ring);
    }
    if (err == cudaSuccess && !ws.ngram_cache_data) {
      new_cache_slots = resolve_ple_cache_slots();
      err = staged_malloc(&fresh.ngram_cache_data, new_cache_slots * StagedPleWorkspace::kMaxRowBytes);
    }
    if (err == cudaSuccess && rows != 0 && (!ws.prefill_tokens || rows > ws.prefill_cap_rows)) {
      new_rows = rows < kMinPrefillRows ? kMinPrefillRows : rows;
      err = staged_host_alloc(&fresh.prefill_tokens, new_rows * sizeof(i64), cudaHostAllocPortable);
      replaces_buffer = replaces_buffer || ws.prefill_tokens != nullptr;
    }
    if (err == cudaSuccess && rows != 0 && (!ws.prefill_fp8 || need_bytes > ws.prefill_cap_bytes)) {
      new_bytes = need_bytes < kMinPrefillBytes ? kMinPrefillBytes : need_bytes;
      err = staged_host_alloc(&fresh.prefill_fp8, new_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
      if (err == cudaSuccess) err = staged_device_alias(&fresh.prefill_fp8_dev, fresh.prefill_fp8);
      replaces_buffer = replaces_buffer || ws.prefill_fp8 != nullptr;
    }
    if (err != cudaSuccess) {
      fresh.discard();
      return err;
    }
    // The buffers being replaced may still be read by kernels of earlier calls: wait for them outside the locks before
    // freeing, keeping ws_ref alive and revalidating liveness, prefetch_job, and gpu_submit_epoch afterward.
    if (replaces_buffer) {
      const uint64_t sync_epoch = ws.gpu_submit_epoch;
      ws_lock.unlock();
      registry_lock.unlock();
      err = staged_device_sync();
      registry_lock.lock();
      ws_lock.lock();
      if (err != cudaSuccess) {
        fresh.discard();
        return err;
      }
      if (ws.retired.load(std::memory_order_acquire)) {
        fresh.discard();
        return cudaErrorInvalidValue;
      }
      if (ws.prefetch_job != nullptr) {
        fresh.discard();
        if (retry_drain_prefetch) *retry_drain_prefetch = true;
        return cudaSuccess;
      }
      if (ws.gpu_submit_epoch != sync_epoch) {
        fresh.discard();
        continue;
      }
      ws.prep_in_flight = false;
      ws.prefill_in_flight = false;
    }

    if (fresh.scalars) {
      if (!ws.scalars) {
        ws.scalars = fresh.scalars;
      } else {
        staged_host_free(fresh.scalars);
      }
    }
    if (fresh.prep_ring) {
      if (!ws.prep_ring) {
        ws.prep_ring = fresh.prep_ring;
        ws.prep_ring_dev = fresh.prep_ring_dev;
      } else {
        staged_host_free(fresh.prep_ring);
      }
    }
    if (fresh.ngram_cache_data) {
      if (!ws.ngram_cache_data) {
        ws.ngram_cache_data = fresh.ngram_cache_data;
        ws.cache_slots = new_cache_slots;
        memset(ws.ngram_cache_valid, 0, sizeof(ws.ngram_cache_valid));
      } else {
        free(fresh.ngram_cache_data);
      }
    }
    if (fresh.prefill_tokens) {
      if (!ws.prefill_tokens || new_rows > ws.prefill_cap_rows) {
        staged_host_free(ws.prefill_tokens);
        ws.prefill_tokens = fresh.prefill_tokens;
        ws.prefill_cap_rows = new_rows;
      } else {
        staged_host_free(fresh.prefill_tokens);
      }
    }
    if (fresh.prefill_fp8) {
      if (!ws.prefill_fp8 || new_bytes > ws.prefill_cap_bytes) {
        ws.invalidate_prefetch();
        staged_host_free(ws.prefill_fp8);
        ws.prefill_fp8 = fresh.prefill_fp8;
        ws.prefill_fp8_dev = fresh.prefill_fp8_dev;
        ws.prefill_cap_bytes = new_bytes;
      } else {
        staged_host_free(fresh.prefill_fp8);
      }
    }
    if (replaces_buffer) ++ws.gpu_submit_epoch;
    return cudaSuccess;
  }
}

// The pad_ word of a table (qwen4_plane_abi.h) holds whether its rows are gathered on the host and the format of its shards;
// every reader of the word goes through these two.
static inline bool ple_is_staged(int pad) { return (pad & QWEN4_PLANE_PLE_STAGED) != 0; }

__host__ __device__ static inline int ple_format(int pad) { return QWEN4_PLANE_PLE_FORMAT_OF(pad); }

__host__ __device__ static inline bool ple_format_is_gguf(int format) {
  return format == QWEN4_PLANE_PLE_FORMAT_IQ4_NL || format == QWEN4_PLANE_PLE_FORMAT_Q8_0;
}

// The bytes of one head of a PLE row: head_dim / 32 GGUF blocks, or head_dim FP8 / INT8 codes.
__host__ __device__ static inline int ple_head_row_bytes(int head_dim, int format) {
  if (format == QWEN4_PLANE_PLE_FORMAT_IQ4_NL) return (head_dim / 32) * 18;
  if (format == QWEN4_PLANE_PLE_FORMAT_Q8_0) return (head_dim / 32) * 34;
  return head_dim;
}

__device__ __constant__ int8_t kPleIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ static __forceinline__ __nv_bfloat16 decode_ple_iq4nl_elem(const unsigned char* head_src, int c) {
  const int blk = c >> 5;
  const int in_blk = c & 31;
  const unsigned char* bp = head_src + blk * 18;
  const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float d = __half2float(__ushort_as_half(d_bits));
  const unsigned char qbyte = bp[2 + (in_blk & 15)];
  const int nib = (in_blk < 16) ? (qbyte & 0xF) : (qbyte >> 4);
  return __float2bfloat16_rn(d * static_cast<float>(kPleIq4NlValues[nib]));
}

__device__ static __forceinline__ __nv_bfloat16 decode_ple_q8_0_elem(const unsigned char* head_src, int c) {
  const int blk = c >> 5;
  const int in_blk = c & 31;
  const unsigned char* bp = head_src + blk * 34;
  const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
  const float d = __half2float(__ushort_as_half(d_bits));
  const int8_t q = static_cast<int8_t>(bp[2 + in_blk]);
  return __float2bfloat16_rn(d * static_cast<float>(q));
}

// Value `c` of a head of a GGUF table (ple_format_is_gguf), whose blocks start at `head_src`.
__device__ static __forceinline__ __nv_bfloat16 decode_ple_gguf_elem(const unsigned char* head_src, int c, int format) {
  return (format == QWEN4_PLANE_PLE_FORMAT_Q8_0) ? decode_ple_q8_0_elem(head_src, c) : decode_ple_iq4nl_elem(head_src, c);
}

// Where head `h` of the PLE row for the n-gram (c0, c1, tok) sits in the host table.
static inline const unsigned char* resolve_ple_head_ptr(const PleParams& HP, int h, i64 tok, i64 c0, i64 c1) {
  unsigned long long mixed = (unsigned long long)tok * (unsigned long long)HP.mult[0];
  mixed ^= (unsigned long long)c1 * (unsigned long long)HP.mult[1];
  if (h >= HP.heads_per_ngram) mixed ^= (unsigned long long)c0 * (unsigned long long)HP.mult[2];
  const i64 v = HP.vocab[h];
  i64 r = (i64)mixed % v;
  if (r < 0) r += v;
  const i64 id = r + HP.offset[h];
  int lo = 0, hi = HP.n_shards - 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (HP.shard_end[mid] > id)
      hi = mid;
    else
      lo = mid + 1;
  }
  const i64 first = lo == 0 ? 0 : HP.shard_end[lo - 1];
  const i64 row_idx = id - first;
  const size_t rb = (size_t)ple_head_row_bytes(HP.head_dim, ple_format(HP.pad_));
  return HP.shard_ptr[lo] + (size_t)row_idx * rb;
}

static inline size_t ple_ngram_hash(i64 tok, i64 c0, i64 c1) {
  unsigned long long h =
      ((unsigned long long)tok * 11400714819323198485ULL) ^
      ((unsigned long long)c1 * 14029467366897019727ULL) ^
      ((unsigned long long)c0 * 1609587929392839161ULL);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return (size_t)h;
}

static inline size_t ple_ngram_cache_set_base(const StagedPleWorkspace& ws, size_t h) {
  const size_t cap = (ws.cache_slots >= 4 && ws.cache_slots <= StagedPleWorkspace::kCacheSlots)
                         ? ws.cache_slots
                         : StagedPleWorkspace::kCacheSlots;
  return h & (cap - 4);
}

static inline bool ple_ngram_cache_lookup(const StagedPleWorkspace& ws, int group, i64 tok, i64 c0, i64 c1,
                                          size_t* out_hit_slot, size_t* out_victim_slot) {
  const size_t h = ple_ngram_hash(tok, c0, c1);
  const size_t base = ple_ngram_cache_set_base(ws, h);
  size_t empty_way = (size_t)-1;
  for (size_t w = 0; w < 4; ++w) {
    const size_t s = base + w;
    if (ws.ngram_cache_valid[group][s]) {
      if (ws.ngram_cache_keys[group][s][0] == tok &&
          ws.ngram_cache_keys[group][s][1] == c0 &&
          ws.ngram_cache_keys[group][s][2] == c1) {
        *out_hit_slot = s;
        return true;
      }
    } else if (empty_way == (size_t)-1) {
      empty_way = s;
    }
  }
  *out_victim_slot = (empty_way != (size_t)-1) ? empty_way : (base + ((h >> 29) & 3));
  return false;
}

struct PleCacheLayout {
  explicit PleCacheLayout(const StagedPleWorkspace& ws)
      : row_bytes(ple_head_row_bytes(ws.params.head_dim, ple_format(ws.params.pad_))),
        heads{0, std::clamp(ws.params.heads_per_ngram, 0, ws.params.n_heads), ws.params.n_heads},
        enabled(ws.ngram_cache_data && static_cast<size_t>(heads[2]) * row_bytes <= StagedPleWorkspace::kMaxRowBytes) {}

  size_t Offset(int group) const { return static_cast<size_t>(heads[group]) * row_bytes; }
  size_t Bytes(int group) const { return Offset(group + 1) - Offset(group); }
  unsigned char* Slot(const StagedPleWorkspace& ws, int group, size_t slot) const {
    return ws.ngram_cache_data + slot * StagedPleWorkspace::kMaxRowBytes + Offset(group);
  }

  int row_bytes;
  int heads[3];
  bool enabled;
};

template <typename OnMiss>
static void visit_ple_cache_misses(const StagedPleWorkspace& ws, const PleCacheLayout& layout,
                                   i64 tok, i64 c0, i64 c1, unsigned char* dst_row, OnMiss&& on_miss) {
  for (int group = 0; group < 2; ++group) {
    if (layout.Bytes(group) == 0) continue;
    const i64 key_c0 = group == 0 ? 0 : c0;
    size_t hit = 0, victim = 0;
    if (layout.enabled && ple_ngram_cache_lookup(ws, group, tok, key_c0, c1, &hit, &victim)) {
      memcpy(dst_row + layout.Offset(group), layout.Slot(ws, group, hit), layout.Bytes(group));
    } else {
      on_miss(group, key_c0, victim);
    }
  }
}

static void ple_ngram_cache_store(StagedPleWorkspace& ws, const PleCacheLayout& layout, int group, size_t slot,
                                  i64 tok, i64 c0, i64 c1, const unsigned char* src_row) {
  memcpy(layout.Slot(ws, group, slot), src_row + layout.Offset(group), layout.Bytes(group));
  ws.ngram_cache_keys[group][slot][0] = tok;
  ws.ngram_cache_keys[group][slot][1] = c0;
  ws.ngram_cache_keys[group][slot][2] = c1;
  ws.ngram_cache_valid[group][slot] = 1;
}

static inline void host_gather_ple_row(StagedPleWorkspace& ws, i64 tok, i64 s_c0, i64 s_c1, unsigned char* dst_fp8) {
  hook_gather();
  const PleParams& HP = ws.params;
  const i64 c1 = s_c1;
  const i64 c0 = (c1 == HP.eos) ? HP.eos : s_c0;
  const PleCacheLayout layout(ws);
  visit_ple_cache_misses(ws, layout, tok, c0, c1, dst_fp8, [&](int group, i64 key_c0, size_t victim) {
    for (int h = layout.heads[group]; h < layout.heads[group + 1]; ++h) {
      memcpy(dst_fp8 + static_cast<size_t>(h) * layout.row_bytes, resolve_ple_head_ptr(HP, h, tok, c0, c1),
             layout.row_bytes);
    }
    if (layout.enabled) ple_ngram_cache_store(ws, layout, group, victim, tok, key_c0, c1, dst_fp8);
  });
}

struct PleGatherPool;
static PleGatherPool* get_ple_gather_pool_locked();

struct PleGatherTask {
  StagedPleWorkspace* ws = nullptr;
  const i64* h_toks = nullptr;
  i64 ctx0 = 0;
  i64 ctx1 = 0;
  int n = 0;
  int span = 64;
  size_t row_stride = 0;
  unsigned char* dst_base = nullptr;
  std::atomic<int> next_row{0};
  // Set by a thread that could not allocate its scratch lists. The rows it had claimed are not gathered, so the gather failed.
  std::atomic<bool> failed{false};
#ifdef QWEN4_PLANE_TEST_HOOKS
  // QWEN4_PLANE_FAULT_GATHER_SCRATCH: the next thread to size its scratch lists fails, as if the allocation threw.
  std::atomic<bool> fail_next_scratch{false};
#endif
};

// Creates a gather worker. A test build can make the creation fail (QWEN4_PLANE_FAULT_THREAD_START), as std::thread does when
// the system is out of threads.
static std::thread start_gather_thread(std::function<void()> entry) {
  if (hook_fault(QWEN4_PLANE_FAULT_THREAD_START) != cudaSuccess) {
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
  }
  return std::thread(std::move(entry));
}

// The worker threads of the staged PLE gather. They run code of this module, so release_all_staged_state_locked stops and
// joins them before the last loader detaches, i.e. before the host unloads the library.
struct PleGatherPool {
  qwen4_plane::ParallelPool pool{qwen4_plane::DefaultParallelWorkerCount(std::thread::hardware_concurrency()),
                                  start_gather_thread};

  // The body that every thread of the pool runs. A body must not throw (a worker that did would terminate the process, and the
  // calling thread's exception would leave through the C interface), and the scratch lists of GatherSpans are the one thing in
  // it that allocates, so a thread that cannot make them is stopped here, the others carry on, and run() reports the failure.
  static void process_task(PleGatherTask* t) {
    try {
      GatherSpans(t);
    } catch (const std::exception&) {
      t->failed.store(true, std::memory_order_relaxed);
    }
  }

  static void GatherSpans(PleGatherTask* t) {
    StagedPleWorkspace& ws = *t->ws;
    const PleParams& HP = ws.params;
    const PleCacheLayout layout(ws);
    const int rb = layout.row_bytes;
    const int nh = HP.n_heads;
    // Locals, not thread_local: the caller of the pool is a host thread, and a thread_local with a destructor would leave that
    // destructor, which is code of this module, to run when the host thread exits, perhaps after the module was unloaded.
#ifdef _WIN32
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
#endif
    std::vector<const unsigned char*> miss_srcs;
    std::vector<unsigned char*> miss_dsts;
    const int span = t->span;

    while (true) {
      const int i0 = t->next_row.fetch_add(span, std::memory_order_relaxed);
      if (i0 >= t->n) break;
      const int i1 = (i0 + span < t->n) ? (i0 + span) : t->n;
#ifdef QWEN4_PLANE_TEST_HOOKS
      if (t->fail_next_scratch.exchange(false)) throw std::bad_alloc();
#endif
#ifdef _WIN32
      ranges.clear();
      ranges.reserve((size_t)(i1 - i0) * (size_t)nh);
#endif
      miss_srcs.clear();
      miss_dsts.clear();
      miss_srcs.reserve((size_t)(i1 - i0) * (size_t)nh);
      miss_dsts.reserve((size_t)(i1 - i0) * (size_t)nh);

      for (int i = i0; i < i1; ++i) {
        const i64 tok = t->h_toks[i];
        const i64 c1 = i >= 1 ? t->h_toks[i - 1] : t->ctx1;
        const i64 c0raw = i >= 2 ? t->h_toks[i - 2] : (i == 1 ? t->ctx1 : t->ctx0);
        const i64 c0 = (c1 == HP.eos) ? HP.eos : c0raw;
        unsigned char* dst_fp8 = t->dst_base + (size_t)i * t->row_stride;
        visit_ple_cache_misses(ws, layout, tok, c0, c1, dst_fp8, [&](int group, i64, size_t) {
          for (int h = layout.heads[group]; h < layout.heads[group + 1]; ++h) {
            const unsigned char* src = resolve_ple_head_ptr(HP, h, tok, c0, c1);
            miss_srcs.push_back(src);
            miss_dsts.push_back(dst_fp8 + (size_t)h * (size_t)rb);
#ifdef _WIN32
            ranges.push_back({const_cast<unsigned char*>(src), (SIZE_T)rb});
#endif
          }
        });
      }

#ifdef _WIN32
      // The rows stay in the working set, as in host_gather_ple_rows_batch.
      if (!ranges.empty()) {
        (void)PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)ranges.size(), ranges.data(), 0);
      }
#endif
      for (size_t k = 0; k < miss_srcs.size(); ++k) {
        memcpy(miss_dsts[k], miss_srcs[k], (size_t)rb);
      }
    }
  }

  // Gathers the PLE rows of the `n` token ids at `h_toks` into `dst_base`, `row_stride` bytes apart, on every worker and on the
  // calling thread. Returns cudaErrorMemoryAllocation when the worker threads cannot be started, in which case nothing is
  // gathered, or when a thread cannot allocate its scratch lists, in which case the rows are incomplete and the n-gram cache
  // is left as it was. The workers are alive after either, so the next call gathers as usual.
  cudaError_t run(StagedPleWorkspace& ws, const i64* h_toks, i64 ctx0, i64 ctx1, int n, unsigned char* dst_base,
                  size_t row_stride) {
    PleGatherTask t;
    t.ws = &ws;
    t.h_toks = h_toks;
    t.ctx0 = ctx0;
    t.ctx1 = ctx1;
    t.n = n;
    t.span = ws.settings.span;
    t.row_stride = row_stride;
    t.dst_base = dst_base;
    t.next_row.store(0, std::memory_order_relaxed);
#ifdef QWEN4_PLANE_TEST_HOOKS
    t.fail_next_scratch.store(hook_fault(QWEN4_PLANE_FAULT_GATHER_SCRATCH) != cudaSuccess, std::memory_order_relaxed);
#endif

    if (pool.Run([&t] { process_task(&t); })) return cudaErrorMemoryAllocation;
    if (t.failed.load(std::memory_order_relaxed)) return cudaErrorMemoryAllocation;

    const PleParams& HP = ws.params;
    const PleCacheLayout layout(ws);
    if (layout.enabled) {
      const int max_cache_rows = static_cast<int>(ws.cache_slots / 4);
      const int start_i = (n > max_cache_rows) ? (n - max_cache_rows) : 0;
      for (int i = start_i; i < n; ++i) {
        const i64 tok = h_toks[i];
        const i64 c1 = i >= 1 ? h_toks[i - 1] : ctx1;
        const i64 c0raw = i >= 2 ? h_toks[i - 2] : (i == 1 ? ctx1 : ctx0);
        const i64 c0 = (c1 == HP.eos) ? HP.eos : c0raw;
        for (int group = 0; group < 2; ++group) {
          if (layout.Bytes(group) == 0) continue;
          const i64 key_c0 = group == 0 ? 0 : c0;
          size_t hit_slot = 0, victim_slot = 0;
          if (!ple_ngram_cache_lookup(ws, group, tok, key_c0, c1, &hit_slot, &victim_slot)) {
            ple_ngram_cache_store(ws, layout, group, victim_slot, tok, key_c0, c1,
                                  dst_base + static_cast<size_t>(i) * row_stride);
          }
        }
      }
    }
    return cudaSuccess;
  }
};

// The pool is created by the first large staged gather and destroyed, its workers stopped and joined, by
// release_all_staged_state_locked. Guarded by g_staged_ple_mu. It is a plain pointer on purpose: nothing may run (and join
// threads) when the module is unloaded or the process exits, so a pool is only ever stopped at that explicit teardown.
static PleGatherPool* g_ple_gather_pool = nullptr;

// Returns nullptr when the pool cannot be allocated. Caller holds g_staged_ple_mu.
static PleGatherPool* get_ple_gather_pool_locked() {
  if (g_ple_gather_pool == nullptr) {
    try {
      g_ple_gather_pool = new PleGatherPool();
    } catch (const std::bad_alloc&) {
      return nullptr;
    }
  }
  return g_ple_gather_pool;
}

#ifdef _WIN32
// Dedicated small worker pool for decode verify PLE batch misses: avoids waking all prefill workers and
// preempting the main thread while it launches the Target CUDA graph right after k_prep_fold_staged.
// Uses a plain std::thread starter (not start_gather_thread) because decode batch gather falls back to
// single-threaded prefetch on thread-start failure and must not consume QWEN4_PLANE_FAULT_THREAD_START.
static std::mutex g_ple_decode_pool_mu;
static std::shared_ptr<qwen4_plane::ParallelPool> g_ple_decode_pool;

static std::shared_ptr<qwen4_plane::ParallelPool> get_ple_decode_pool(int workers) {
  std::lock_guard<std::mutex> lock(g_ple_decode_pool_mu);
  if (!g_ple_decode_pool) {
    try {
      g_ple_decode_pool = std::make_shared<qwen4_plane::ParallelPool>(workers);
    } catch (const std::bad_alloc&) {
      return nullptr;
    }
  }
  return g_ple_decode_pool;
}

static std::shared_ptr<qwen4_plane::ParallelPool> take_ple_decode_pool() {
  std::lock_guard<std::mutex> lock(g_ple_decode_pool_mu);
  return std::move(g_ple_decode_pool);
}
#endif
struct PleBatchMisses {
  int rows = 0;
  int heads = 0;
};

// 4-way set-associative PLE batch gather for decode verify windows (rows <= 8) with batched PrefetchVirtualMemory.
static PleBatchMisses host_gather_ple_rows_batch(StagedPleWorkspace& ws, int rows, const i64* d_toks, const i64* d_c0s,
                                                const i64* d_c1s, unsigned char* fp8_base, size_t row_stride) {
  const PleParams& HP = ws.params;
  const PleCacheLayout layout(ws);
  const int rb = layout.row_bytes;
  constexpr int kMaxBatchRows = StagedPleWorkspace::kMaxBatchRows;
  constexpr int kMaxBatchMisses = StagedPleWorkspace::kMaxBatchMisses;
  const unsigned char** miss_srcs = ws.batch_miss_srcs;
  unsigned char** miss_dsts = ws.batch_miss_dsts;
#ifdef _WIN32
  WIN32_MEMORY_RANGE_ENTRY* ranges = ws.batch_miss_ranges;
#endif
  int num_misses = 0;
  struct CacheMiss {
    int row;
    int group;
    i64 key_c0;
  };
  CacheMiss unfilled[2 * kMaxBatchRows];
  int num_unfilled = 0;
  PleBatchMisses misses;

  for (int r = 0; r < rows; ++r) {
    hook_gather();
    const i64 tok = d_toks[r];
    const i64 c1 = d_c1s[r];
    const i64 c0 = (c1 == HP.eos) ? HP.eos : d_c0s[r];
    unsigned char* dst_fp8 = fp8_base + (size_t)r * row_stride;
    bool row_missed = false;
    visit_ple_cache_misses(ws, layout, tok, c0, c1, dst_fp8, [&](int group, i64 key_c0, size_t) {
      row_missed = true;
      misses.heads += layout.heads[group + 1] - layout.heads[group];
      for (int h = layout.heads[group]; h < layout.heads[group + 1]; ++h) {
        const unsigned char* src = resolve_ple_head_ptr(HP, h, tok, c0, c1);
        unsigned char* dst = dst_fp8 + static_cast<size_t>(h) * rb;
        if (num_misses < kMaxBatchMisses) {
          miss_srcs[num_misses] = src;
          miss_dsts[num_misses] = dst;
#ifdef _WIN32
          ranges[num_misses] = {const_cast<unsigned char*>(src), (SIZE_T)rb};
#endif
          ++num_misses;
        } else {
          memcpy(dst, src, static_cast<size_t>(rb));
        }
      }
      if (layout.enabled) unfilled[num_unfilled++] = {r, group, key_c0};
    });
    if (row_missed) ++misses.rows;
  }

  if (num_misses > 0) {
    bool gathered_parallel = false;
#ifdef _WIN32
    const int decode_mt_min = ws.settings.decode_mt_min;
    const int decode_mt_slices = ws.settings.decode_mt_slices;
    if (decode_mt_min > 0 && num_misses >= decode_mt_min) {
      if (auto pool = get_ple_decode_pool(ws.settings.decode_workers)) {
        struct DecodeMissBatchCtx {
          std::atomic<int> next_miss{0};
          int slice{0};
          int num_misses{0};
          int rb{0};
          WIN32_MEMORY_RANGE_ENTRY* ranges{nullptr};
          unsigned char** miss_dsts{nullptr};
          const unsigned char** miss_srcs{nullptr};
        } ctx;
        ctx.slice = std::max(4, (num_misses + decode_mt_slices - 1) / decode_mt_slices);
        ctx.num_misses = num_misses;
        ctx.rb = rb;
        ctx.ranges = ranges;
        ctx.miss_dsts = miss_dsts;
        ctx.miss_srcs = miss_srcs;
        const std::error_code ec = pool->Run([&ctx] {
          while (true) {
            const int m0 = ctx.next_miss.fetch_add(ctx.slice, std::memory_order_relaxed);
            if (m0 >= ctx.num_misses) break;
            const int m1 = std::min(ctx.num_misses, m0 + ctx.slice);
            if (m1 - m0 > 1) {
              (void)PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)(m1 - m0), ctx.ranges + m0, 0);
            }
            for (int k = m0; k < m1; ++k) {
              memcpy(ctx.miss_dsts[k], ctx.miss_srcs[k], (size_t)ctx.rb);
            }
          }
        });
        gathered_parallel = !ec;
      }
    }
    if (!gathered_parallel && num_misses > 1) {
      (void)PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR)num_misses, ranges, 0);
    }
#endif
    if (!gathered_parallel) {
      for (int k = 0; k < num_misses; ++k) {
        memcpy(miss_dsts[k], miss_srcs[k], (size_t)rb);
      }
    }
    for (int m = 0; m < num_unfilled; ++m) {
      const auto [r, group, key_c0] = unfilled[m];
      size_t hit = 0, victim = 0;
      // A prior fill in this batch may have populated the same key or a different way in the same set.
      if (!ple_ngram_cache_lookup(ws, group, d_toks[r], key_c0, d_c1s[r], &hit, &victim)) {
        ple_ngram_cache_store(ws, layout, group, victim, d_toks[r], key_c0, d_c1s[r],
                              fp8_base + static_cast<size_t>(r) * row_stride);
      }
    }
  }
  return misses;
}

// Finds the staged workspace of the table `P` (a registered host key or the device copy of its parameters). Returns nullptr
// for a table that is not staged; *out_unregistered_staged is set when `P` is staged but was never registered, and *out_error
// when the device parameters could not be read back (or, on a capturing stream, could not be told from a resident table's),
// in which case nothing may be launched for `P`.
static std::shared_ptr<StagedPleWorkspace> resolve_staged_ple_workspace(const void* P, cudaStream_t stream,
                                                                        bool allow_sync,
                                                                        bool* out_unregistered_staged,
                                                                        cudaError_t* out_error) {
  *out_unregistered_staged = false;
  *out_error = cudaSuccess;
  if (P == nullptr) {
    if (g_last_staged_host_key != nullptr) {
      auto it = g_host_ple_workspaces.find(g_last_staged_host_key);
      if (it != g_host_ple_workspaces.end()) return it->second;
    }
    *out_unregistered_staged = true;
    return nullptr;
  }
  auto host_it = g_host_ple_workspaces.find(P);
  if (host_it != g_host_ple_workspaces.end()) {
    return host_it->second;
  }
  auto dev_it = g_dev_to_host_ple.find(P);
  if (dev_it != g_dev_to_host_ple.end()) {
    if (dev_it->second == nullptr) {
      return nullptr;
    }
    if (!allow_sync || g_host_ple_workspaces.size() == 1) {
      auto ws_it = g_host_ple_workspaces.find(dev_it->second);
      if (ws_it != g_host_ple_workspaces.end()) {
        return ws_it->second;
      }
      g_dev_to_host_ple.erase(dev_it);
    }
  }
  // Telling a staged table from a resident one takes a read back of the descriptor, which a capturing stream cannot make. A
  // descriptor that has not been told apart is an error there, not a resident table: a staged table taken for one would reach
  // kernels that dereference host-only shard pointers on every replay. An eager call has to use a descriptor first.
  if (staged_stream_is_capturing(stream)) {
    *out_error = cudaErrorStreamCaptureUnsupported;
    return nullptr;
  }
  PleParams dev_params{};
  cudaError_t err = staged_copy_to_host(&dev_params, P, sizeof(PleParams), cudaMemcpyDefault, stream);
  if (err == cudaSuccess) {
    err = staged_stream_sync(stream);
  }
  if (err != cudaSuccess) {
    *out_error = err;
    return nullptr;
  }
  if (ple_is_staged(dev_params.pad_)) {
    for (auto& kv : g_host_ple_workspaces) {
      if (memcmp(&kv.second->params, &dev_params, sizeof(PleParams)) == 0) {
        g_dev_to_host_ple[P] = kv.first;
        return kv.second;
      }
    }
    if (dev_params.n_shards > 0 && dev_params.n_shards <= 256) {
      for (auto& kv : g_host_ple_workspaces) {
        const PleParams& hp = kv.second->params;
        if (hp.n_shards == dev_params.n_shards &&
            memcmp(hp.shard_ptr, dev_params.shard_ptr, (size_t)dev_params.n_shards * sizeof(void*)) == 0) {
          g_dev_to_host_ple[P] = kv.first;
          return kv.second;
        }
      }
    }
    *out_unregistered_staged = true;
    return nullptr;
  }
  if (dev_params.n_heads == 0 && dev_params.n_shards == 0 && g_host_ple_workspaces.size() == 1) {
    auto it = g_host_ple_workspaces.begin();
    g_dev_to_host_ple[P] = it->first;
    return it->second;
  }
  g_dev_to_host_ple[P] = nullptr;
  return nullptr;
}

__global__ void k_prep_staged(i64 capacity, int n_heads, int head_dim, float scale, int format, i64 tok, i64 pos, i64 s_c1,
                              const unsigned char* fp8_row, i64* ctx_out, i64* input_ids, i64* position_ids,
                              int* committed, i64* past_pos, __nv_bfloat16* ple_out, i64* state) {
  const int tid = threadIdx.x;
  if (tid == 0) {
    input_ids[0] = tok;
    position_ids[0] = pos;
    if (committed != nullptr) committed[0] = (int)pos;
    if (pos >= 0 && pos < capacity)
      past_pos[pos] = pos;
    else
      state[5] |= 1;
  }
  const int total = n_heads * head_dim;
  if (ple_format_is_gguf(format)) {
    const int rb = ple_head_row_bytes(head_dim, format);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = tid + u * blockDim.x;
      if (j < total) {
        const int h = j / head_dim, c = j - h * head_dim;
        ple_out[j] = decode_ple_gguf_elem(fp8_row + h * rb, c, format);
      }
    }
    if (tid == 0) {
      ctx_out[0] = s_c1;
      ctx_out[1] = tok;
    }
    return;
  }
  unsigned char b[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    b[u] = (j < total) ? fp8_row[j] : 0;
  }
  const bool is_int8 = (scale < 0.0f);
  const float abs_scale = is_int8 ? -scale : scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    if (j < total) {
      float f;
      if (is_int8) {
        f = static_cast<float>(static_cast<signed char>(b[u]));
      } else {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(b[u], __NV_E4M3);
        f = __half2float(*reinterpret_cast<const __half*>(&hr));
      }
      ple_out[j] = __float2bfloat16_rn(f * abs_scale);
    }
  }
  if (tid == 0) {
    ctx_out[0] = s_c1;
    ctx_out[1] = tok;
  }
}

// The tokens of the `rows` rows of one folded step and the token in front of each of them (the c1 of its n-gram context).
// They are passed to the kernel by value, so the kernel reads nothing from host memory but the gathered rows.
struct StagedFoldRows {
  i64 tok[QWEN4_PLANE_MAX_PREP_ROWS];
  i64 c1[QWEN4_PLANE_MAX_PREP_ROWS];
};

// One block per row of a folded step of a staged table: the graph inputs, the context and the PLE row of row `blockIdx.x`.
// Only row 0 writes the committed length, and not at all for a null `committed`.
__global__ void k_prep_fold_staged(i64 capacity, int n_heads, int head_dim, float scale, int format, StagedFoldRows step,
                                   i64 base_pos, const unsigned char* fp8_rows, i64* ctx_out, i64* input_ids,
                                   i64* position_ids, int* committed, i64* past_pos, __nv_bfloat16* ple_out, i64* state) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const i64 tok = step.tok[row];
  const i64 pos = base_pos + row;
  if (tid == 0) {
    input_ids[row] = tok;
    position_ids[row] = pos;
    if (row == 0 && committed != nullptr) committed[0] = (int)pos;
    if (pos >= 0 && pos < capacity)
      past_pos[pos] = pos;
    else
      atomicOr((unsigned long long*)&state[5], 1ULL);
    ctx_out[2 * row + 0] = step.c1[row];
    ctx_out[2 * row + 1] = tok;
  }
  if (ple_out == nullptr) return;
  const int total = n_heads * head_dim;
  const unsigned char* fp8_row = fp8_rows + (size_t)row * StagedPleWorkspace::kPrepRingRowBytes;
  __nv_bfloat16* out_row = ple_out + (size_t)row * total;
  if (ple_format_is_gguf(format)) {
    const int rb = ple_head_row_bytes(head_dim, format);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = tid + u * blockDim.x;
      if (j < total) {
        const int h = j / head_dim, c = j - h * head_dim;
        out_row[j] = decode_ple_gguf_elem(fp8_row + h * rb, c, format);
      }
    }
    return;
  }
  unsigned char b[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    b[u] = (j < total) ? fp8_row[j] : 0;
  }
  const bool is_int8 = (scale < 0.0f);
  const float abs_scale = is_int8 ? -scale : scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    if (j < total) {
      float f;
      if (is_int8) {
        f = static_cast<float>(static_cast<signed char>(b[u]));
      } else {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(b[u], __NV_E4M3);
        f = __half2float(*reinterpret_cast<const __half*>(&hr));
      }
      out_row[j] = __float2bfloat16_rn(f * abs_scale);
    }
  }
}

__global__ void k_ple_rows_staged(int n_heads, int head_dim, float scale, int format, const unsigned char* fp8_rows, int n,
                                  i64 last_c1, i64 last_tok, i64* ctx_out, __nv_bfloat16* ple_out) {
  const int tid = threadIdx.x;
  const int i = blockIdx.x;
  const int total = n_heads * head_dim;
  const int rb = ple_head_row_bytes(head_dim, format);
  const unsigned char* src = fp8_rows + (size_t)i * (size_t)n_heads * (size_t)rb;
  __nv_bfloat16* out = ple_out + (size_t)i * total;
  if (ple_format_is_gguf(format)) {
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = tid + u * blockDim.x;
      if (j < total) {
        const int h = j / head_dim, c = j - h * head_dim;
        out[j] = decode_ple_gguf_elem(src + h * rb, c, format);
      }
    }
    if (i == n - 1 && tid == 0) {
      ctx_out[0] = last_c1;
      ctx_out[1] = last_tok;
    }
    return;
  }
  unsigned char b[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    b[u] = (j < total) ? src[j] : 0;
  }
  const bool is_int8 = (scale < 0.0f);
  const float abs_scale = is_int8 ? -scale : scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    if (j < total) {
      float f;
      if (is_int8) {
        f = static_cast<float>(static_cast<signed char>(b[u]));
      } else {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(b[u], __NV_E4M3);
        f = __half2float(*reinterpret_cast<const __half*>(&hr));
      }
      out[j] = __float2bfloat16_rn(f * abs_scale);
    }
  }
  if (i == n - 1 && tid == 0) {
    ctx_out[0] = last_c1;
    ctx_out[1] = last_tok;
  }
}

// The parameters in shared memory, valid behind the next __syncthreads(). A block of 1024 threads reads them in one
// round trip, while following them in global memory takes a chain of dependent ones, with a binary search over the
// shards.
__device__ __forceinline__ const PleParams* stage_ple_params(const PleParams* params) {
  __shared__ PleParams s_params;
  constexpr unsigned kWords = sizeof(PleParams) / sizeof(i64);
  static_assert(sizeof(PleParams) % sizeof(i64) == 0 && kWords <= 1024, "one word per thread");
  if (threadIdx.x < kWords) {
    reinterpret_cast<i64*>(&s_params)[threadIdx.x] = reinterpret_cast<const i64*>(params)[threadIdx.x];
  }
  return &s_params;
}

// Writes the PLE row of token `tok` after the tokens c0 and c1: the table entries its n-grams hash to, as bfloat16. All
// threads of a block of 1024 call it, with the staged parameters.
__device__ __forceinline__ void write_ple_row(const PleParams* P, i64 tok, i64 c0, i64 c1, __nv_bfloat16* out) {
  __shared__ i64 s_row[32];
  __shared__ const unsigned char* s_src[32];
  const int tid = threadIdx.x;
  if (c1 == P->eos) c0 = P->eos;  // n-gram positions behind an EOS are masked to EOS
  if (tid < P->n_heads) {
    const int h = tid;
    unsigned long long mixed = (unsigned long long)tok * (unsigned long long)P->mult[0];
    mixed ^= (unsigned long long)c1 * (unsigned long long)P->mult[1];
    if (h >= P->heads_per_ngram) mixed ^= (unsigned long long)c0 * (unsigned long long)P->mult[2];
    const i64 v = P->vocab[h];
    i64 r = (i64)mixed % v;
    if (r < 0) r += v;
    const i64 id = r + P->offset[h];
    int lo = 0, hi = P->n_shards - 1;  // first shard whose end > id
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (P->shard_end[mid] > id)
        hi = mid;
      else
        lo = mid + 1;
    }
    const i64 first = lo == 0 ? 0 : P->shard_end[lo - 1];
    s_row[h] = id - first;
    s_src[h] = P->shard_ptr[lo];
  }
  __syncthreads();
  const int hd = P->head_dim;
  const int total = P->n_heads * hd;
  const float scale = P->scale;
  const int format = ple_format(P->pad_);
  if (ple_format_is_gguf(format)) {
    // The rows come over PCIe: every thread requests one word of them, and the values are decoded from shared memory.
    const int rb = ple_head_row_bytes(hd, format);
    constexpr int kMaxWords = 3 * 1024 / 32 * 34 / static_cast<int>(sizeof(i64));  // of Q8_0, the widest format
    __shared__ i64 s_rows[kMaxWords];
    const bool staged = rb % sizeof(i64) == 0 && P->n_heads * rb <= static_cast<int>(sizeof(s_rows));
    if (staged && tid * static_cast<int>(sizeof(i64)) < P->n_heads * rb) {
      const int byte = tid * static_cast<int>(sizeof(i64));
      const int h = byte / rb;
      const unsigned char* word = s_src[h] + s_row[h] * rb + (byte - h * rb);
      if (reinterpret_cast<uintptr_t>(word) % sizeof(i64) == 0) {
        s_rows[tid] = *reinterpret_cast<const i64*>(word);
      } else {
        unsigned char bytes[sizeof(i64)];
#pragma unroll
        for (int i = 0; i < static_cast<int>(sizeof(i64)); ++i) bytes[i] = word[i];
        unsigned char* const staged_word = reinterpret_cast<unsigned char*>(s_rows + tid);
#pragma unroll
        for (int i = 0; i < static_cast<int>(sizeof(i64)); ++i) staged_word[i] = bytes[i];
      }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = tid + u * blockDim.x;
      if (j < total) {
        const int h = j / hd, c = j - h * hd;
        const unsigned char* head = staged ? reinterpret_cast<const unsigned char*>(s_rows) + h * rb
                                           : s_src[h] + s_row[h] * rb;
        out[j] = decode_ple_gguf_elem(head, c, format);
      }
    }
    return;
  }
  // all (<= 3) host-memory byte loads of this thread are issued before any use: one PCIe round trip
  unsigned char b[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    b[u] = 0;
    if (j < total) {
      const int h = j / hd, c = j - h * hd;
      b[u] = s_src[h][s_row[h] * hd + c];
    }
  }
  const bool is_int8 = (scale < 0.0f);
  const float abs_scale = is_int8 ? -scale : scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    if (j < total) {
      float f;
      if (is_int8) {
        f = static_cast<float>(static_cast<signed char>(b[u]));
      } else {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(b[u], __NV_E4M3);
        f = __half2float(*reinterpret_cast<const __half*>(&hr));
      }
      out[j] = __float2bfloat16_rn(f * abs_scale);
    }
  }
}

__global__ void k_prep(const PleParams* params, const i64* tok_ptr, const i64* pos_ptr, int pos_add, const i64* ctx_in,
                       i64* ctx_out, i64* input_ids, i64* position_ids, int* committed, i64* past_pos,
                       __nv_bfloat16* ple_out, i64* state) {
  __shared__ i64 s_tok, s_pos, s_c0, s_c1;
  const int tid = threadIdx.x;
  const PleParams* P = stage_ple_params(params);
  if (tid == 0) {
    s_tok = tok_ptr[0];
    s_pos = pos_ptr[0] + pos_add;
    s_c0 = ctx_in[0];
    s_c1 = ctx_in[1];
  }
  __syncthreads();
  const i64 tok = s_tok, pos = s_pos, c1 = s_c1;
  if (tid == 0) {
    input_ids[0] = tok;
    position_ids[0] = pos;
    if (committed != nullptr) committed[0] = (int)pos;
    if (pos >= 0 && pos < P->capacity)
      past_pos[pos] = pos;
    else
      state[5] |= 1;
  }
  write_ple_row(P, tok, s_c0, c1, ple_out);
  if (tid == 0) {
    ctx_out[0] = c1;  // history[-2:] = (c1, tok); uses the raw (unmasked) previous token
    ctx_out[1] = tok;
  }
}

// One block per (row, slot). `honor_mute` is set by prep_batched only: a slot whose control word state[3] is nonzero prepares
// idle inputs there, while prep (one slot, any control words the caller hands over) never reads that word. The contexts of
// slot b are written at ctx_a + b * QWEN4_PLANE_CTX_WORDS_PER_SLOT, not at b * 2 * rows: the buffer is laid out for the
// largest row count, which is the stride its readers use.
__global__ void __launch_bounds__(1024) k_prep_fold(const PleParams* params, const i64* ctx_in, i64* ctx_a,
                                                    i64* input_ids, i64* position_ids, int* committed, i64* past_pos,
                                                    __nv_bfloat16* ple_out, i64* state, int honor_mute) {
  __shared__ i64 s_tok, s_pos, s_c0, s_c1, s_muted;
  const int row = blockIdx.x;
  const int rows = gridDim.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  i64* state_b = state + (size_t)b * 16;
  const i64* ctx_in_b = ctx_in + (size_t)b * 2;
  i64* ctx_a_b = ctx_a + (size_t)b * QWEN4_PLANE_CTX_WORDS_PER_SLOT;
  i64* input_ids_b = input_ids + (size_t)b * rows;
  i64* position_ids_b = position_ids + (size_t)b * rows;
  int* committed_b = committed != nullptr ? committed + b : nullptr;  // null: the caller keeps no committed length
  const PleParams* P = stage_ple_params(params);

  if (tid == 0) {
    s_muted = honor_mute != 0 ? state_b[3] : 0;
    if (s_muted != 0) {
      s_tok = 0;
      s_pos = row;
      s_c1 = params->eos;
      s_c0 = params->eos;
    } else {
      constexpr int kSlots[8] = {0, 2, 8, 9, 10, 11, 12, 13};
      s_tok = state_b[kSlots[row]];
      s_pos = state_b[1] + row;
      s_c1 = (row == 0) ? ctx_in_b[1] : state_b[kSlots[row - 1]];
      s_c0 = (row == 0) ? ctx_in_b[0] : ((row == 1) ? ctx_in_b[1] : state_b[kSlots[row - 2]]);
    }
  }
  __syncthreads();
  i64* past_pos_b = past_pos + (size_t)b * P->capacity;
  const int total = P->n_heads * P->head_dim;
  __nv_bfloat16* row_ple = ple_out + ((size_t)b * rows + row) * total;
  if (s_muted != 0) {
    if (tid == 0) {
      input_ids_b[row] = 0;
      position_ids_b[row] = row;
      if (row == 0 && committed_b != nullptr) committed_b[0] = 0;
      if (row < P->capacity) past_pos_b[row] = row;
      ctx_a_b[2 * row + 0] = P->eos;
      ctx_a_b[2 * row + 1] = 0;
    }
    for (int j = tid; j < total; j += blockDim.x) {
      row_ple[j] = __float2bfloat16_rn(0.0f);
    }
    return;
  }
  const i64 tok = s_tok, pos = s_pos, c1 = s_c1;
  if (tid == 0) {
    input_ids_b[row] = tok;
    position_ids_b[row] = pos;
    if (row == 0 && committed_b != nullptr) committed_b[0] = (int)pos;
    if (pos >= 0 && pos < P->capacity)
      past_pos_b[pos] = pos;
    else
      atomicOr((unsigned long long*)&state_b[5], 1ULL);
  }
  write_ple_row(P, tok, s_c0, c1, row_ple);
  if (tid == 0) {
    ctx_a_b[2 * row + 0] = c1;
    ctx_a_b[2 * row + 1] = tok;
  }
}

// A row of a tree follows the context its parent produced: the last token before the parent and the parent's token. All
// threads of a block of 1024 call it. `rows` has the tokens, the parents, the depths and the active rows of the tree.
template <typename Rows>
__device__ __forceinline__ void prep_tree_row(const PleParams* P, const Qwen4TreeStep& step, const Rows& rows, int row,
                                              const Qwen4TreeStepBuffers& out) {
  const int parent = rows.parents[row];
  const i64 tok = rows.tokens[row];
  const i64 pos = step.length + rows.depths[row];
  i64 c0 = step.context[0], c1 = step.context[1];
  if (parent >= 0) {
    const int grandparent = rows.parents[parent];
    c0 = grandparent >= 0 ? rows.tokens[grandparent] : c1;
    c1 = rows.tokens[parent];
  }
  if (threadIdx.x == 0) {
    out.input_ids[row] = tok;
    out.position_ids[row] = pos;
    if (out.tree_parents != nullptr) out.tree_parents[row] = parent;
    out.ctx_out[2 * row + 0] = c1;
    out.ctx_out[2 * row + 1] = tok;
    if (pos >= 0 && pos < P->capacity)
      out.past_pos[pos] = pos;
    else
      atomicOr((unsigned long long*)&out.state[5], 1ULL);
    if (row == 0) {
      out.committed[0] = (int)pos;
      out.ctx_commit[0] = c0;
      out.ctx_commit[1] = c1;
      out.state[0] = tok;
      out.state[1] = pos;
      out.state[3] = 1;
      out.state[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = rows.active_rows;
      if (out.pending_updates != nullptr) out.pending_updates[0] = step.pending_updates;
    }
  }
  write_ple_row(P, tok, c0, c1, (__nv_bfloat16*)out.ple_out + (size_t)row * P->n_heads * P->head_dim);
}

constexpr int kTreeRowsWords = sizeof(Qwen4TreeRows) / sizeof(int32_t);

// One block per row of a tree. The tree is that of `step` or, when it is not null, of `device_rows`.
__global__ void __launch_bounds__(1024) k_prep_tree(const PleParams* params, Qwen4TreeStep step,
                                                    const Qwen4TreeRows* device_rows, Qwen4TreeStepBuffers out) {
  __shared__ Qwen4TreeRows s_rows;
  const PleParams* P = stage_ple_params(params);
  if (device_rows != nullptr && threadIdx.x < kTreeRowsWords)
    reinterpret_cast<int32_t*>(&s_rows)[threadIdx.x] = reinterpret_cast<const int32_t*>(device_rows)[threadIdx.x];
  __syncthreads();
  if (device_rows != nullptr) {
    prep_tree_row(P, step, s_rows, blockIdx.x, out);
  } else {
    prep_tree_row(P, step, step, blockIdx.x, out);
  }
}

// k_prep_tree for a tree in device memory (Qwen4DraftedTree). Every block builds the whole step.
__global__ void __launch_bounds__(1024)
    k_prep_drafted_tree(const PleParams* params, Qwen4TreeStep step, Qwen4DraftedTree tree, Qwen4TreeStepBuffers out) {
  __shared__ Qwen4TreeStep s_step;
  __shared__ float s_log_probs[QWEN4_PLANE_MAX_TREE_ROWS];
  const PleParams* P = stage_ple_params(params);
  const int tid = threadIdx.x;
  if (tid < tree.nodes) {
    s_step.tokens[tid + 1] = tree.tokens[tid];
    s_step.parents[tid + 1] = tree.parents[tid];
    s_log_probs[tid] = tree.row_cost > 0.0f ? tree.log_probs[tid] : 0.0f;
  }
  __syncthreads();
  if (tid == 0) {
    const int rows = step.rows;
    int kept = tree.nodes;
    if (tree.row_cost > 0.0f) {
      float expected = 1.0f, best_rate = 0.0f;
      for (int n = 1; n <= tree.nodes; ++n) {
        expected += expf(s_log_probs[n - 1]);
        const float rate = expected / (1.0f + tree.row_cost * (float)n);
        if (rate > best_rate) {
          best_rate = rate;
          kept = n;
        }
      }
      kept = min(max(kept, tree.min_nodes), tree.nodes);
    }
    s_step.tokens[0] = step.tokens[0];
    s_step.parents[0] = -1;
    s_step.depths[0] = 0;
    bool valid = true;
    for (int r = 1; r <= kept; ++r) {
      const int parent = s_step.parents[r];
      valid = valid && parent >= 0 && parent < r;
      s_step.depths[r] = valid ? s_step.depths[parent] + 1 : 1;
    }
    if (!valid) kept = 0;
    for (int r = kept + 1; r < rows; ++r) {
      s_step.tokens[r] = step.tokens[0];
      s_step.parents[r] = 0;
      s_step.depths[r] = 1;
    }
    s_step.length = step.length;
    s_step.context[0] = step.context[0];
    s_step.context[1] = step.context[1];
    s_step.rows = rows;
    s_step.active_rows = tree.row_cost > 0.0f && kept + 1 < rows ? max(kept + 1, 2) : 0;
    s_step.pending_updates = step.pending_updates;
    if (blockIdx.x == 0) {
      tree.result[0] = valid ? kept : -1;
      for (int r = 0; r < rows; ++r) {
        tree.result[1 + r] = s_step.tokens[r];
        tree.result[1 + rows + r] = s_step.parents[r];
      }
      if (tree.device_rows != nullptr) {
        tree.device_rows->sequence = 0;
        tree.device_rows->nodes = kept;
        tree.device_rows->active_rows = s_step.active_rows;
        for (int r = 0; r < rows; ++r) {
          tree.device_rows->tokens[r] = s_step.tokens[r];
          tree.device_rows->parents[r] = s_step.parents[r];
          tree.device_rows->depths[r] = s_step.depths[r];
        }
      }
    }
  }
  __syncthreads();
  prep_tree_row(P, s_step, s_step, blockIdx.x, out);
}

__global__ void k_argmax_part(const __nv_bfloat16* logits, int n, float* outv, int* outi) {
  __shared__ float sv[256];
  __shared__ int si[256];
  const int per = (n + gridDim.x - 1) / gridDim.x;
  const int lo = blockIdx.x * per, hi = min(n, lo + per);
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const float v = __bfloat162float(logits[i]);
    if (v > best || (v == best && i < bi)) {
      best = v;
      bi = i;
    }
  }
  sv[threadIdx.x] = best;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      const float v = sv[threadIdx.x + s];
      const int i = si[threadIdx.x + s];
      if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) {
        sv[threadIdx.x] = v;
        si[threadIdx.x] = i;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    outv[blockIdx.x] = sv[0];
    outi[blockIdx.x] = si[0];
  }
}

__device__ int merge_argmax(const float* v, const int* idx, int nb) {
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int b = 0; b < nb; ++b)
    if (v[b] > best || (v[b] == best && idx[b] < bi)) {
      best = v[b];
      bi = idx[b];
    }
  return bi;
}

/* state (int64[QWEN4_PLANE_STATE_MIN_WORDS], the `ctl` of a fold): [0]=pending token, [1]=committed length L, [2]=draft token,
 * [4]=sequence counter, [5]=error bits (1 = position capacity, 2 = nonzero validation status), [6]=last accept flag,
 * [8..13]=draft tokens of rows 2..7 of a fold ([3] and [7] are not used here)
 * result ring (pinned, 8 int64 per record, `ring` records, slot = seq % ring):
 *   [0]=seq (written last), [1]=pred0, [2]=pred1, [3]=accept, [4]=status OR, [5]=new pending, [6]=new L
 * accept==1 -> commit row 1 (2 tokens), else commit row 0 (1 token). */
/* verify epilogue for graphs that output argmax tokens (qwen.fused_gemm ArgmaxRows -> int64[2]) */
__global__ void k_post_tok(const i64* tok01, i64* state, i64* ctx_commit, const i64* ctx_a, const i64* ctx_b,
                           const int* st0, int nst, i64* result, int ring) {
  if (threadIdx.x != 0) return;
  const i64 pred0 = tok01[0];
  const i64 pred1 = tok01[1];
  const bool accept = pred0 == state[2];
  i64 status = 0;
  for (int k = 0; k < nst; ++k) status |= (i64)st0[k];
  const i64 new_pending = accept ? pred1 : pred0;
  const i64 new_len = state[1] + (accept ? 2 : 1);
  const i64* src = accept ? ctx_b : ctx_a;
  ctx_commit[0] = src[0];
  ctx_commit[1] = src[1];
  volatile i64* r = result + 8 * (state[4] % ring);
  state[0] = new_pending;
  state[1] = new_len;
  state[4] += 1;
  state[5] |= status ? 2 : 0;
  state[6] = accept ? 1 : 0;
  r[1] = pred0;
  r[2] = pred1;
  r[3] = accept ? 1 : 0;
  r[4] = status;
  r[5] = new_pending;
  r[6] = new_len;
  __threadfence_system();
  r[0] = state[4];
}

/* plain S=1 step epilogue: argmax merge, commit one token, publish */
__global__ void k_post1(const float* v0, const int* i0, int nb, i64* state, i64* ctx_commit, const i64* ctx_a,
                        const int* st0, int nst, i64* result, int ring) {
  if (threadIdx.x != 0) return;
  const i64 pred0 = merge_argmax(v0, i0, nb);
  i64 status = 0;
  for (int k = 0; k < nst; ++k) status |= (i64)st0[k];
  ctx_commit[0] = ctx_a[0];
  ctx_commit[1] = ctx_a[1];
  volatile i64* r = result + 8 * (state[4] % ring);
  state[0] = pred0;
  state[1] += 1;
  state[4] += 1;
  state[5] |= status ? 2 : 0;
  r[1] = pred0;
  r[4] = status;
  r[5] = pred0;
  r[6] = state[1];
  __threadfence_system();
  r[0] = state[4];
}

/* WP-D head launch preparation (device-pointer driver).  ctl = verifier state: [0]=pending token (already the NEXT pending after post),
 * [1]=committed length L' (position of pending), [2]=verified draft.  rows==2 (accepted cycle): head rows [(draft, h0) @ L'-1,
 * (pending, h1) @ L'], rows==1: [(pending, h0) @ L'].  Copies rows x hidden_width bf16 hidden from src (verify hidden output rows). */
__global__ void k_head_prep(const i64* ctl, int rows, int hlen, int hidden_width, const uint4* src, uint4* dst, i64* tokens,
                            i64* positions, int* committed) {
  if (threadIdx.x == 0) {
    const i64 pend = ctl[0], L = ctl[1], draft = ctl[2];
    if (rows == 2) {
      tokens[0] = draft;
      tokens[1] = pend;
      positions[0] = L - 1;
      positions[1] = L;
      committed[0] = hlen;
      committed[1] = hlen + 1;
    } else {
      tokens[0] = pend;
      positions[0] = L;
      committed[0] = hlen;
    }
  }
  const int n16 = rows * hidden_width * 2 / 16;
  for (int i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_head_post(const i64* next_token, i64* ctl) {
  if (threadIdx.x == 0) ctl[2] = next_token[0];
}

__global__ void k_or_status(const int* st, int nst, i64* state) {
  if (threadIdx.x != 0) return;
  i64 status = 0;
  for (int k = 0; k < nst; ++k) status |= (i64)st[k];
  if (status) state[5] |= 2;
}

__global__ void k_publish_tree(const int* status, int status_count, i64* state, const i64* next_tokens, int rows,
                               volatile i64* result, i64 sequence) {
  // Every thread reads its words at once: one thread after the other would wait for memory once per word.
  const int tid = threadIdx.x;
  int bits = 0;
  for (int k = tid; k < status_count; k += blockDim.x) bits |= status[k];
  const i64 token = tid < rows ? next_tokens[tid] : 0;
  const i64 previous = tid == 0 ? state[5] : 0;
  const bool failed = __syncthreads_or(bits) != 0;
  if (tid < rows) result[2 + tid] = token;
  if (tid == 0) {
    const i64 errors = previous | (failed ? 2 : 0);
    state[3] = 0;
    state[5] = errors;
    state[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    result[1] = errors;
  }
  __threadfence_system();
  __syncthreads();
  if (tid == 0) result[0] = sequence;
}

/* ---- the largest logits of a row (qwen4_plane_top_logits) ----
 * A thread is responsible for a group of values. The count-th largest of the groups' maxima is a threshold that at least
 * `count` values reach, and hardly more. Then only the threads whose maximum reaches it look at their values again. */
constexpr int kTopLogitsThreads = 512;
constexpr int kTopLogitsSlices = QWEN4_PLANE_TOP_LOGITS_GROUPS / kTopLogitsThreads;

struct TopLogitsWorkspace {
  unsigned short maxima[QWEN4_PLANE_TOP_LOGITS_GROUPS];
  int threshold;
  int count;
  int finished_slices;
  int reserved;
};
static_assert(sizeof(TopLogitsWorkspace) == QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(1), "the ABI's workspace size");

// The bits of a bfloat16 in the order of its values, 0 for a NaN.
__device__ __forceinline__ int bf16_order(unsigned short bits) {
  if ((bits & 0x7fff) > 0x7f80) return 0;
  return (bits & 0x8000) ? 0xffff - bits : bits + 0x8000;
}

__global__ void __launch_bounds__(kTopLogitsThreads) k_top_logits_maxima(const unsigned short* logits, int vocab,
                                                                         TopLogitsWorkspace* work) {
  const int group = blockIdx.x * kTopLogitsThreads + threadIdx.x;
  const unsigned short* row = logits + (size_t)blockIdx.y * vocab;
  int best = 0;
#pragma unroll 4
  for (int i = group; i < vocab; i += QWEN4_PLANE_TOP_LOGITS_GROUPS) best = max(best, bf16_order(row[i]));
  work[blockIdx.y].maxima[group] = (unsigned short)best;
}

__global__ void __launch_bounds__(kTopLogitsThreads) k_top_logits_threshold(int count, TopLogitsWorkspace* work) {
  __shared__ int s_reached[2];
  TopLogitsWorkspace& row = work[blockIdx.x];
  int value[kTopLogitsSlices];
#pragma unroll
  for (int s = 0; s < kTopLogitsSlices; ++s) value[s] = row.maxima[s * kTopLogitsThreads + threadIdx.x];
  int threshold = 0;
#pragma unroll
  for (int bit = 15; bit >= 0; --bit) {
    int& reached = s_reached[bit & 1];
    if (threadIdx.x == 0) reached = 0;
    __syncthreads();
    int mine = 0;
#pragma unroll
    for (int s = 0; s < kTopLogitsSlices; ++s) mine += value[s] >= (threshold | (1 << bit)) ? 1 : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, off);
    if (threadIdx.x % 32 == 0 && mine > 0) atomicAdd(&reached, mine);
    __syncthreads();
    if (reached >= count) threshold |= 1 << bit;
  }
  if (threadIdx.x == 0) {
    row.threshold = threshold;
    row.count = 0;
    row.finished_slices = 0;
  }
}

__global__ void __launch_bounds__(kTopLogitsThreads) k_top_logits_collect(const unsigned short* logits, int vocab,
                                                                          TopLogitsWorkspace* work,
                                                                          Qwen4TopLogits* results) {
  const int group = blockIdx.x * kTopLogitsThreads + threadIdx.x;
  const unsigned short* row = logits + (size_t)blockIdx.y * vocab;
  TopLogitsWorkspace& w = work[blockIdx.y];
  const int threshold = max(w.threshold, 1);
  if (w.maxima[group] >= threshold) {
    for (int i = group; i < vocab; i += QWEN4_PLANE_TOP_LOGITS_GROUPS) {
      const unsigned short bits = row[i];
      if (bf16_order(bits) < threshold) continue;
      const int entry = atomicAdd(&w.count, 1);
      if (entry < QWEN4_PLANE_TOP_LOGITS_CAPACITY) {
        results[blockIdx.y].entries[entry].token = i;
        results[blockIdx.y].entries[entry].logit = __int_as_float((int)bits << 16);
      }
    }
  }
  __syncthreads();
  // The slice that finishes last knows the final count.
  if (threadIdx.x == 0 && atomicAdd(&w.finished_slices, 1) == (int)gridDim.x - 1) results[blockIdx.y].count = w.count;
}

// One block per row. A thread holds an entry of the row, then the entry of its rank.
__device__ void SampleRow(const Qwen4RowSampler& sampler, const Qwen4TreeRows* device_rows, const Qwen4TopLogits* logits,
                          i64* tokens, int index) {
  __shared__ float s_logit[kTopLogitsThreads];
  __shared__ int s_token[kTopLogitsThreads];
  __shared__ float s_sorted[QWEN4_PLANE_MAX_TOP_LOGITS];
  __shared__ int s_sorted_token[QWEN4_PLANE_MAX_TOP_LOGITS];
  __shared__ int s_kept;
  __shared__ float s_best[kTopLogitsThreads / 32];
  __shared__ int s_best_token[kTopLogitsThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const Qwen4TopLogits& row = logits[index];
  // More values than the capacity tie with the smallest one: any of them may take the last places.
  const int count = min(row.count, QWEN4_PLANE_TOP_LOGITS_CAPACITY);
  const int depth = device_rows != nullptr ? device_rows->depths[index] : sampler.depths[index];
  const float logit = tid < count ? row.entries[tid].logit : -INFINITY;
  const int token = tid < count ? row.entries[tid].token : -1;
  s_logit[tid] = logit;
  s_token[tid] = token;
  __syncthreads();
  if (tid < count) {
    int rank = 0;
    for (int other = 0; other < count; ++other) rank += s_logit[other] > logit || (s_logit[other] == logit && s_token[other] < token);
    if (rank < sampler.top_k) {
      s_sorted[rank] = logit;
      s_sorted_token[rank] = token;
    }
  }
  __syncthreads();
  const int candidates = min(count, sampler.top_k);
  const float scale = 1.0f / sampler.temperature;
  if (tid < candidates) s_logit[tid] = expf((s_sorted[tid] - s_sorted[0]) * scale);
  __syncthreads();
  if (tid == 0) {
    int kept = candidates;
    if (sampler.top_p > 0.0f && sampler.top_p < 1.0f) {
      float sum = 0.0f, before = 0.0f;
      for (int i = 0; i < candidates; ++i) sum += s_logit[i];
      for (kept = 0; kept < candidates && before < sampler.top_p; ++kept) before += s_logit[kept] / sum;
    }
    s_kept = kept;
  }
  __syncthreads();
  // The noise of equal scores differs, so the order of the candidates does not matter from here on.
  float best = -INFINITY;
  int choice = -1;
  if (tid < s_kept) {
    const unsigned long long key = Qwen4PositionNoiseKey(sampler.noise_key, sampler.root_position + depth + 1);
    choice = s_sorted_token[tid];
    best = s_sorted[tid] * scale + Qwen4GumbelNoise(key, choice);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, best, offset);
    const int other_choice = __shfl_xor_sync(0xffffffffu, choice, offset);
    if (other > best || (other == best && other_choice > choice)) {
      best = other;
      choice = other_choice;
    }
  }
  if (lane == 0) {
    s_best[warp] = best;
    s_best_token[warp] = choice;
  }
  __syncthreads();
  if (tid == 0) {
    for (int w = 1; w < kTopLogitsThreads / 32; ++w) {
      if (s_best[w] > best) {
        best = s_best[w];
        choice = s_best_token[w];
      }
    }
    tokens[index] = choice;  // -1 when the row has no number
  }
}

__global__ void __launch_bounds__(kTopLogitsThreads) k_sample_rows(Qwen4RowSampler sampler, const Qwen4TreeRows* device_rows,
                                                                   const Qwen4TopLogits* logits, i64* tokens) {
  SampleRow(sampler, device_rows, logits, tokens, blockIdx.x);
}

struct PassSamplers {
  Qwen4RowSampler samplers[QWEN4_PLANE_MAX_SAMPLERS];
  int first_rows[QWEN4_PLANE_MAX_SAMPLERS];
};

// One block per row of a sampler, the samplers one after the other.
__global__ void __launch_bounds__(kTopLogitsThreads) k_sample_pass(PassSamplers pass, const Qwen4TopLogits* logits, i64* tokens) {
  int which = 0, row = blockIdx.x;
  while (row >= pass.samplers[which].rows) row -= pass.samplers[which++].rows;
  const int first = pass.first_rows[which];
  SampleRow(pass.samplers[which], nullptr, logits + first, tokens + first, row);
}

/* ---- fast prefill support (v12): batched PLE rows for the dense prompt chunks, dense -> packed state hand-off ---- */

/* PLE embedding rows of n consecutive tokens (one block per row; same arithmetic as k_prep). history before the first
 * token = ctx_in = (older, last); ctx_out = history[-2:] after the last token. */
__global__ void k_ple_rows(const PleParams* P, const i64* tokens, int n, const i64* ctx_in, i64* ctx_out,
                           __nv_bfloat16* ple_out) {
  __shared__ i64 s_row[32];
  __shared__ const unsigned char* s_src[32];
  const int tid = threadIdx.x;
  const int i = blockIdx.x;
  const i64 tok = tokens[i];
  const i64 c1 = i >= 1 ? tokens[i - 1] : ctx_in[1];
  const i64 c0raw = i >= 2 ? tokens[i - 2] : (i == 1 ? ctx_in[1] : ctx_in[0]);
  const i64 c0 = (c1 == P->eos) ? P->eos : c0raw;
  if (tid < P->n_heads) {
    const int h = tid;
    unsigned long long mixed = (unsigned long long)tok * (unsigned long long)P->mult[0];
    mixed ^= (unsigned long long)c1 * (unsigned long long)P->mult[1];
    if (h >= P->heads_per_ngram) mixed ^= (unsigned long long)c0 * (unsigned long long)P->mult[2];
    const i64 v = P->vocab[h];
    i64 r = (i64)mixed % v;
    if (r < 0) r += v;
    const i64 id = r + P->offset[h];
    int lo = 0, hi = P->n_shards - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (P->shard_end[mid] > id)
        hi = mid;
      else
        lo = mid + 1;
    }
    const i64 first = lo == 0 ? 0 : P->shard_end[lo - 1];
    s_row[h] = id - first;
    s_src[h] = P->shard_ptr[lo];
  }
  __syncthreads();
  const int hd = P->head_dim;
  const int total = P->n_heads * hd;
  __nv_bfloat16* out = ple_out + (size_t)i * total;
  const float scale = P->scale;
  const int format = ple_format(P->pad_);
  if (ple_format_is_gguf(format)) {
    const int rb = ple_head_row_bytes(hd, format);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const int j = tid + u * blockDim.x;
      if (j < total) {
        const int h = j / hd, c = j - h * hd;
        out[j] = decode_ple_gguf_elem(s_src[h] + s_row[h] * rb, c, format);
      }
    }
    if (i == n - 1 && tid == 0) {
      ctx_out[0] = c1;
      ctx_out[1] = tok;
    }
    return;
  }
  unsigned char b[3];
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    b[u] = 0;
    if (j < total) {
      const int h = j / hd, c = j - h * hd;
      b[u] = s_src[h][s_row[h] * hd + c];
    }
  }
  const bool is_int8 = (scale < 0.0f);
  const float abs_scale = is_int8 ? -scale : scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int j = tid + u * blockDim.x;
    if (j < total) {
      float f;
      if (is_int8) {
        f = static_cast<float>(static_cast<signed char>(b[u]));
      } else {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw(b[u], __NV_E4M3);
        f = __half2float(*reinterpret_cast<const __half*>(&hr));
      }
      out[j] = __float2bfloat16_rn(f * abs_scale);
    }
  }
  if (i == n - 1 && tid == 0) {
    ctx_out[0] = c1;
    ctx_out[1] = tok;
  }
}

/* Mean-pooled, RMS-normalised, leading-half-RoPE compressed index keys of complete blocks of 4 raw keys
 * (arithmetic order of handoff_lib.pooled_block_keys; no FMA contraction, the python reference rounds every elementwise op).
 * raw bf16 [nb*4, 128] -> out fp32 [nb, 128]; block b has position 4 * (b + first_block). */
__global__ void k_pool_keys(const __nv_bfloat16* raw, const __nv_bfloat16* knorm, const __nv_bfloat16* cosv,
                            const __nv_bfloat16* sinv, int width, float eps, int first_block, float* out) {
  __shared__ float s_red[4];
  __shared__ float s_norm[128];
  const int b = blockIdx.x, c = threadIdx.x;
  const __nv_bfloat16* r = raw + (size_t)b * 4 * 128 + c;
  const float k0 = __bfloat162float(r[0]), k1 = __bfloat162float(r[128]), k2 = __bfloat162float(r[256]),
              k3 = __bfloat162float(r[384]);
  float pooled = __fadd_rn(__fadd_rn(__fadd_rn(k0, k1), k2), k3);
  pooled = __fmul_rn(pooled, 0.25f);
  float sq = __fmul_rn(pooled, pooled);
  for (int o = 16; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
  if ((c & 31) == 0) s_red[c >> 5] = sq;
  __syncthreads();
  const float total = __fadd_rn(__fadd_rn(s_red[0], s_red[1]), __fadd_rn(s_red[2], s_red[3]));
  const float inv_rms = rsqrtf(__fadd_rn(__fmul_rn(total, 0.0078125f), eps));
  const float normed = __fmul_rn(__fmul_rn(pooled, inv_rms), __bfloat162float(knorm[c]));
  s_norm[c] = normed;
  __syncthreads();
  const int half = width / 2;
  const size_t position = (size_t)(b + first_block) * 4;
  float result = normed;
  if (c < half) {
    const float cs = __bfloat162float(cosv[position * width + c]), sn = __bfloat162float(sinv[position * width + c]);
    result = __fadd_rn(__fmul_rn(normed, cs), __fmul_rn(-s_norm[c + half], sn));
  } else if (c < width) {
    const float cs = __bfloat162float(cosv[position * width + c]), sn = __bfloat162float(sinv[position * width + c]);
    result = __fadd_rn(__fmul_rn(normed, cs), __fmul_rn(s_norm[c - half], sn));
  }
  out[(size_t)b * 128 + c] = result;
}

/* dst[b][k][v] = src[b][v][k] for batches of n x n fp32 matrices (GDN recurrent state: dense [V, K] -> packed [K, V]) */
__global__ void k_transpose_f32(const float* src, float* dst, int n) {
  __shared__ float tile[32][33];
  const size_t base = (size_t)blockIdx.z * n * n;
  const int x = blockIdx.x * 32 + threadIdx.x;
  for (int j = 0; j < 32; j += 8) {
    const int y = blockIdx.y * 32 + threadIdx.y + j;
    if (x < n && y < n) {
      tile[threadIdx.y + j][threadIdx.x] = src[base + (size_t)y * n + x];
    }
  }
  __syncthreads();
  const int tx = blockIdx.y * 32 + threadIdx.x;
  for (int j = 0; j < 32; j += 8) {
    const int ty = blockIdx.x * 32 + threadIdx.y + j;
    if (tx < n && ty < n) {
      dst[base + (size_t)ty * n + tx] = tile[threadIdx.x][threadIdx.y + j];
    }
  }
}

/* Quantize BF16 KV rows into 1-byte per-channel INT8 (mode=1) or FP8 E4M3FN (mode=2).
 * Each row has 256 elements (1 KV head of dim 256); `scale` points to the 256 float scales of that head.
 * `src` has stride `src_pitch_elems` BF16 elements between rows; `dst` has stride `dst_pitch_elems` bytes between rows. */
__global__ void k_quantize_kv(const __nv_bfloat16* src, uint8_t* dst, const float* scale, int rows, int src_pitch_elems,
                              int dst_pitch_elems, int mode) {
  const int r = blockIdx.x;
  const int c = threadIdx.x;
  if (r >= rows || c >= 256) return;
  const float x = __bfloat162float(src[(size_t)r * src_pitch_elems + c]);
  const float s = scale[c];
  const float q = s > 0.0f ? (x / s) : 0.0f;
  uint8_t out_byte = 0;
  if (mode == 1) {
    // Clamped in floating point before the conversion, so that it never sees a value outside the INT8 range (an overflow to
    // infinity included) whatever it does with one; a NaN is 0.
    const float qc = q != q ? 0.0f : fminf(fmaxf(q, -127.0f), 127.0f);
    out_byte = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(qc)));
  } else {
    float qc = fminf(fmaxf(q, -448.0f), 448.0f);
    out_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(qc, __NV_SATFINITE, __NV_E4M3));
  }
  dst[(size_t)r * dst_pitch_elems + c] = out_byte;
}

// The embedding gathers read row `tok` of a table of table_rows rows (the model's vocabulary size, passed by the loader); an
// id outside [0, table_rows) reads row 0.
__global__ void k_embed_rows(const __nv_bfloat16* table, i64 table_rows, const i64* ids, __nv_bfloat16* out, int rows,
                             int width) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const i64 raw_tok = ids[r];
  const i64 tok = (raw_tok >= 0 && raw_tok < table_rows) ? raw_tok : 0;
  const __nv_bfloat16* src = table + (size_t)tok * width;
  __nv_bfloat16* dst = out + (size_t)r * width;
  // A row is 2 * width bytes, so the rows are 16-byte aligned for the vector copy only when width is a multiple of 8 (and the
  // buffers are aligned). Otherwise, and for the elements past the last whole group of 8, the row is copied element by element.
  const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
  const int n8 = aligned ? width / 8 : 0;
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* dst4 = reinterpret_cast<uint4*>(dst);
  for (int i = threadIdx.x; i < n8; i += blockDim.x) dst4[i] = src4[i];
  for (int i = n8 * 8 + threadIdx.x; i < width; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_embed_rows_int8(const int8_t* table, const float* row_scales, i64 table_rows, const i64* ids,
                                  __nv_bfloat16* out, int rows, int width) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const i64 raw_tok = ids[r];
  const i64 tok = (raw_tok >= 0 && raw_tok < table_rows) ? raw_tok : 0;
  const int8_t* src = table + (size_t)tok * width;
  const float sc = row_scales[tok];
  __nv_bfloat16* dst = out + (size_t)r * width;
  if ((width & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int n16 = width >> 4;
    const uint4* src16 = reinterpret_cast<const uint4*>(src);
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n16; i += blockDim.x) {
      const uint4 q = src16[i];
      const int8_t* q8 = reinterpret_cast<const int8_t*>(&q);
      uint4 lo_u4, hi_u4;
      __nv_bfloat16* lo_bf = reinterpret_cast<__nv_bfloat16*>(&lo_u4);
      __nv_bfloat16* hi_bf = reinterpret_cast<__nv_bfloat16*>(&hi_u4);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        lo_bf[m] = __float2bfloat16_rn(static_cast<float>(q8[m]) * sc);
        hi_bf[m] = __float2bfloat16_rn(static_cast<float>(q8[m + 8]) * sc);
      }
      dst8[2 * i] = lo_u4;
      dst8[2 * i + 1] = hi_u4;
    }
    return;
  }
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    dst[i] = __float2bfloat16_rn(static_cast<float>(src[i]) * sc);
  }
}

#ifdef _WIN32
#define QWEN4_PLANE_EXPORT __declspec(dllexport)
#else
#define QWEN4_PLANE_EXPORT
#endif

static inline uint16_t float_to_bf16_rne_host(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<uint16_t>((u >> 16) | 0x0040U);
  u += 0x00007fffU + ((u >> 16) & 1U);
  return static_cast<uint16_t>(u >> 16);
}

struct PleAsyncFoldJob {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int rc = (int)cudaErrorUnknown;

  void complete(int status) {
    {
      std::lock_guard<std::mutex> lk(mu);
      rc = status;
      done = true;
    }
    cv.notify_all();
  }

  int wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [this] { return done; });
    return rc;
  }
};

struct PleAsyncFoldWorker {
  std::mutex mu;
  std::condition_variable work_cv;
  std::atomic<bool> stopping{false};
  std::deque<std::function<void()>> queue;
  std::thread worker;

  PleAsyncFoldWorker() : worker(start_gather_thread([this] { loop(); })) {}

  void loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(mu);
        work_cv.wait(lk, [this] { return !queue.empty() || stopping.load(std::memory_order_relaxed); });
        if (queue.empty() && stopping.load(std::memory_order_relaxed)) break;
        task = std::move(queue.front());
        queue.pop_front();
      }
      task();
    }
  }

  bool submit(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (stopping.load(std::memory_order_relaxed)) return false;
      queue.push_back(std::move(task));
    }
    work_cv.notify_one();
    return true;
  }

  ~PleAsyncFoldWorker() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stopping.store(true, std::memory_order_release);
    }
    work_cv.notify_all();
    if (worker.joinable()) worker.join();
  }
};

static PleAsyncFoldWorker* g_ple_async_worker = nullptr;

static PleAsyncFoldWorker* get_ple_async_worker_locked(int* out_err) {
  if (g_ple_async_worker == nullptr) {
    try {
      g_ple_async_worker = new PleAsyncFoldWorker();
    } catch (const std::bad_alloc&) {
      if (out_err) *out_err = (int)cudaErrorMemoryAllocation;
      return nullptr;
    } catch (const std::system_error&) {
      if (out_err) *out_err = (int)cudaErrorOperatingSystem;
      return nullptr;
    }
  }
  return g_ple_async_worker;
}

// Detaches every staged table, the async fold worker, and the gather pool from the global registry under g_staged_ple_mu
// so the caller can stop workers and drain devices without holding the registry lock.
static void take_all_staged_state_locked(std::vector<std::shared_ptr<StagedPleWorkspace>>& removed,
                                         PleAsyncFoldWorker*& async_worker_to_stop,
                                         PleGatherPool*& pool_to_stop) {
  async_worker_to_stop = g_ple_async_worker;
  g_ple_async_worker = nullptr;
  pool_to_stop = g_ple_gather_pool;
  g_ple_gather_pool = nullptr;
  removed.reserve(g_host_ple_workspaces.size());
  for (auto& kv : g_host_ple_workspaces) {
    if (kv.second) {
      kv.second->retired.store(true, std::memory_order_release);
      removed.push_back(std::move(kv.second));
    }
  }
  g_host_ple_workspaces.clear();
  g_dev_to_host_ple.clear();
  g_last_staged_host_key = nullptr;
  hook_cleanup();
}

static void finish_release_staged_state_unlocked(std::vector<std::shared_ptr<StagedPleWorkspace>>& removed,
                                                 PleAsyncFoldWorker* async_worker_to_stop,
                                                 PleGatherPool* pool_to_stop) {
  delete async_worker_to_stop;
#ifdef _WIN32
  auto decode_pool_to_stop = take_ple_decode_pool();
  decode_pool_to_stop.reset();
#endif
  delete pool_to_stop;  // ~ParallelPool() stops and joins the workers
  // Each workspace drains the device that owns it, which may differ from one table to the next, before it frees its buffers.
  for (auto& ws : removed) {
    if (ws) ws->release(true);
  }
}

// A kernel launch that is rejected (bad launch configuration, no kernel image for the device, a failed lazy module load) is
// recorded only in the calling thread's last-error slot: the stream stays healthy, so cudaStreamSynchronize still succeeds
// and the outputs keep whatever they held. The launch exports that return void therefore park the failure keyed by its
// originating (device, stream) and qwen4_plane_stream_sync reports and clears only that stream's entry; prep and ple_rows
// return the launch status directly.
struct ParkedStreamKey {
  int device = 0;
  cudaStream_t stream = nullptr;
  bool operator==(const ParkedStreamKey& other) const {
    return device == other.device && stream == other.stream;
  }
};

struct ParkedStreamKeyHash {
  size_t operator()(const ParkedStreamKey& k) const {
    return std::hash<int>{}(k.device) ^ (std::hash<void*>{}(reinterpret_cast<void*>(k.stream)) << 1);
  }
};

static std::mutex g_parked_launch_mu;
static std::unordered_map<ParkedStreamKey, int, ParkedStreamKeyHash> g_parked_launch_errors;

static inline ParkedStreamKey CurrentParkedStreamKey(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    dev = 0;
  }
  return ParkedStreamKey{dev, stream};
}

#ifdef QWEN4_PLANE_TEST_HOOKS
// QWEN4_PLANE_FAULT_LAUNCH: the number of launches to let through before the next one is made to look rejected, -1 when
// disarmed. It is not part of g_test_hooks because BeginLaunch is reached with and without g_staged_ple_mu.
static std::atomic<int> g_test_launch_skip{-1};

// A launch of no blocks is refused by the runtime, which records the error like it does for any rejected launch, in the
// last-error slot that LaunchStatus reads; nothing runs. The launch that follows is not affected.
static inline void RejectLaunchForTest() {
  int skip = g_test_launch_skip.load();
  while (skip >= 0 && !g_test_launch_skip.compare_exchange_weak(skip, skip > 0 ? skip - 1 : -1)) {
  }
  if (skip == 0) k_or_status<<<0, 32>>>(nullptr, 0, nullptr);
}
#endif

// BeginLaunch drops an error that the thread may still hold from an earlier call that nobody read, so that LaunchStatus
// reports only the launches since then. An error that sticks (a faulted context) is not dropped and still fails the launch.
static inline void BeginLaunch() {
  (void)cudaGetLastError();
#ifdef QWEN4_PLANE_TEST_HOOKS
  RejectLaunchForTest();
#endif
}
static inline int LaunchStatus() { return static_cast<int>(cudaGetLastError()); }
static inline void ParkLaunchStatus(cudaStream_t stream) {
  if (const int err = LaunchStatus()) {
    const ParkedStreamKey key = CurrentParkedStreamKey(stream);
    std::lock_guard<std::mutex> lock(g_parked_launch_mu);
    auto it = g_parked_launch_errors.find(key);
    if (it == g_parked_launch_errors.end() || it->second == 0) {
      g_parked_launch_errors[key] = err;
    }
  }
}

static inline int TakeParkedLaunchStatus(cudaStream_t stream) {
  const ParkedStreamKey key = CurrentParkedStreamKey(stream);
  std::lock_guard<std::mutex> lock(g_parked_launch_mu);
  auto it = g_parked_launch_errors.find(key);
  if (it == g_parked_launch_errors.end()) return 0;
  const int err = it->second;
  g_parked_launch_errors.erase(it);
  return err;
}

static inline void ClearParkedLaunchStatusForStream(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(g_parked_launch_mu);
  for (auto it = g_parked_launch_errors.begin(); it != g_parked_launch_errors.end();) {
    if (it->first.stream == stream) {
      it = g_parked_launch_errors.erase(it);
    } else {
      ++it;
    }
  }
}

// Geometry of the staged (host-gathered) PLE table that `P` selects: its row width (n_heads * head_dim) and its position
// capacity, both 0 when the table is read by the GPU. A staged table that was never registered, or whose parameters cannot
// be read back, is an error and nothing may be launched for it.
static cudaError_t resolve_staged_ple_geometry(const void* P, cudaStream_t stream, size_t* row_width, size_t* capacity) {
  *row_width = 0;
  *capacity = 0;
  std::lock_guard<std::mutex> lock(g_staged_ple_mu);
  bool unregistered_staged = false;
  cudaError_t err = cudaSuccess;
  std::shared_ptr<StagedPleWorkspace> ws =
      resolve_staged_ple_workspace(P, stream, /*allow_sync=*/true, &unregistered_staged, &err);
  if (err != cudaSuccess) return err;
  if (unregistered_staged) return cudaErrorInvalidValue;
  if (ws != nullptr) {
    *row_width = static_cast<size_t>(ws->params.n_heads) * static_cast<size_t>(ws->params.head_dim);
    *capacity = static_cast<size_t>(ws->params.capacity);
  }
  return cudaSuccess;
}

// Prepares the `rows` (2 .. QWEN4_PLANE_MAX_PREP_ROWS) rows of one folded step of one request slot of a staged table with a
// single launch. The pointers are those of prep for the slot; `committed` is null or the slot's own int. The control words and
// the context in are read back once, as row 0 of the one-row form does; the PLE rows are gathered on the host and one block per
// row prepares the rest, only row 0 getting the committed length. A step that fails returns its cudaError_t before it gathers
// or launches anything, and a launch that the runtime rejects returns its error too.
static void gather_staged_fold_rows(StagedPleWorkspace& ws, const StagedFoldRows& step, const i64* c0,
                                    int rows, int gather_rows, unsigned char* host_rows) {
  constexpr size_t kRowBytes = StagedPleWorkspace::kPrepRingRowBytes;
  const bool ple_timing = ws.settings.timing;
  const auto tg0 = ple_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const auto misses = host_gather_ple_rows_batch(ws, gather_rows, step.tok, c0, step.c1, host_rows, kRowBytes);
  if (ple_timing) {
    static std::mutex timing_mu;
    static long long t_us = 0, n_calls = 0, n_rows = 0, miss_rows = 0, miss_heads = 0, t_max = 0;
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tg0).count();
    std::lock_guard<std::mutex> timing_lock(timing_mu);
    t_us += us;
    ++n_calls;
    n_rows += gather_rows;
    miss_rows += misses.rows;
    miss_heads += misses.heads;
    t_max = std::max(t_max, us);
    if (n_calls % 128 == 0) {
      fprintf(stderr, "PLE gather calls=%lld avg_us=%.1f max_us=%lld rows/call=%.2f miss_rows/call=%.2f miss_heads/call=%.2f\n",
              n_calls, static_cast<double>(t_us) / n_calls, t_max, static_cast<double>(n_rows) / n_calls,
              static_cast<double>(miss_rows) / n_calls, static_cast<double>(miss_heads) / n_calls);
      t_us = n_calls = n_rows = miss_rows = miss_heads = t_max = 0;
    }
  }
  if (gather_rows < rows) {
    memset(host_rows + static_cast<size_t>(gather_rows) * kRowBytes, 0,
           static_cast<size_t>(rows - gather_rows) * kRowBytes);
  }
}

static int prep_staged_fold_rows(cudaStream_t stream, const void* P, int rows, const void* ctx_in, void* ctx_out,
                                 void* input_ids, void* position_ids, void* committed, void* past_pos, void* ple_out,
                                 void* state, uint32_t* ready = nullptr, void** job = nullptr) {
  if (rows < 2 || rows > QWEN4_PLANE_MAX_PREP_ROWS) return (int)cudaErrorInvalidValue;
  constexpr int kSlots[QWEN4_PLANE_MAX_PREP_ROWS] = {0, 2, 8, 9, 10, 11, 12, 13};
  constexpr size_t kRowBytes = StagedPleWorkspace::kPrepRingRowBytes;
  std::unique_lock<std::mutex> lock(g_staged_ple_mu);
  bool unregistered_staged = false;
  cudaError_t err = cudaSuccess;
  std::shared_ptr<StagedPleWorkspace> ws =
      resolve_staged_ple_workspace(P, stream, /*allow_sync=*/true, &unregistered_staged, &err);
  if (err != cudaSuccess) return (int)err;
  if (unregistered_staged || ws == nullptr) return (int)cudaErrorInvalidValue;
  std::unique_lock<std::mutex> ws_lock(ws->mu);
  if (ws->retired.load(std::memory_order_acquire)) return (int)cudaErrorInvalidValue;
  const int format = ple_format(ws->params.pad_);
  if (job && (format != QWEN4_PLANE_PLE_FORMAT_Q8_0 || (ws->params.head_dim % 32) != 0 ||
              ws->params.n_heads * ple_head_row_bytes(ws->params.head_dim, format) > kRowBytes)) {
    return (int)cudaErrorNotSupported;
  }
  err = staged_bind_device(*ws);
  if (err == cudaSuccess) err = ensure_staged_buffers(ws, 0, 0, lock, ws_lock);
  if (err == cudaSuccess) err = staged_ensure_done_event(&ws->prep_done_event);
  if (err != cudaSuccess) return (int)err;
  if (ws->prep_in_flight && ws->last_prep_stream != stream) {
    err = cudaEventSynchronize(ws->prep_done_event);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return (int)err;
    }
    ws->prep_in_flight = false;
  }

  // The words that the one-row form keeps a snapshot of are overwritten here, so that snapshot, a half-written one included,
  // must not be reused by a row that follows.
  ws->cached_state_ptr = nullptr;
  ws->cached_ctx_out_ptr = nullptr;
  // Folded prep reads words 0..14 (including QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD) and the two context-in words behind them.
  constexpr size_t kFoldWords = QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD + 1;
  static_assert(kFoldWords == kStateWords && kFoldWords <= QWEN4_PLANE_CTL_WORDS_PER_SLOT,
                "QWEN4_PLANE_STATE_MIN_WORDS must cover the folded control words through active verify rows");
  static_assert(kFoldWords + 2 <= kScalarWords, "the control words and the context in must fit in the scalars");
  err = staged_copy_to_host(&ws->scalars[0], state, kFoldWords * sizeof(i64), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) {
    err = staged_copy_to_host(&ws->scalars[kFoldWords], ctx_in, 2 * sizeof(i64), cudaMemcpyDeviceToHost, stream);
  }
  if (err == cudaSuccess) err = staged_stream_sync(stream);
  if (err != cudaSuccess) return (int)err;
  if (ws->prep_in_flight && ws->last_prep_stream == stream) {
    ws->prep_in_flight = false;
  }

  // The rows of one step are contiguous in the ring. Writing over rows of earlier steps is safe: the wait above has retired
  // every kernel that read them.
  size_t first = ws->ring_idx % StagedPleWorkspace::kPrepRingRows;
  if (first + static_cast<size_t>(rows) > StagedPleWorkspace::kPrepRingRows) first = 0;
  ws->ring_idx = static_cast<unsigned int>(first + static_cast<size_t>(rows));
  unsigned char* host_rows = ws->prep_ring + first * kRowBytes;
  const unsigned char* device_rows = ws->prep_ring_dev + first * kRowBytes;

  StagedFoldRows step{};
  std::array<i64, QWEN4_PLANE_MAX_PREP_ROWS> h_c0s{};
  i64 c0 = ws->scalars[kFoldWords];
  i64 c1 = ws->scalars[kFoldWords + 1];
  for (int r = 0; r < rows; ++r) {
    const i64 tok = ws->scalars[kSlots[r]];
    step.tok[r] = tok;
    step.c1[r] = c1;
    h_c0s[r] = c0;
    c0 = c1;
    c1 = tok;
  }
  const i64 active_cap = ws->scalars[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
  const int gather_rows = (active_cap > 0 && active_cap < rows) ? static_cast<int>(active_cap) : rows;
  if (!job) gather_staged_fold_rows(*ws, step, h_c0s.data(), rows, gather_rows, host_rows);
  ++ws->gpu_submit_epoch;
  hook_launch();
  BeginLaunch();
  k_prep_fold_staged<<<rows, 1024, 0, stream>>>(ws->params.capacity, ws->params.n_heads, ws->params.head_dim,
                                                ws->params.scale, format, step, ws->scalars[1],
                                                device_rows, (i64*)ctx_out, (i64*)input_ids, (i64*)position_ids,
                                                (int*)committed, (i64*)past_pos,
                                                job ? nullptr : static_cast<__nv_bfloat16*>(ple_out), (i64*)state);
  const int rc = LaunchStatus();
  if (rc != 0) return rc;
  if (!job) {
    return (int)staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight);
  }

  // The stream sync above has retired every consumer of this flag from the previous step.
  std::atomic_ref<uint32_t>(*ready).store(0, std::memory_order_release);
  int worker_err = (int)cudaErrorOperatingSystem;
  PleAsyncFoldWorker* worker = get_ple_async_worker_locked(&worker_err);
  if (!worker) {
    std::atomic_ref<uint32_t>(*ready).store(1, std::memory_order_release);
    return worker_err;
  }
  try {
    auto job_state = std::make_shared<PleAsyncFoldJob>();
    auto holder = std::make_unique<std::shared_ptr<PleAsyncFoldJob>>(job_state);
    // Capture ws by shared_ptr and synchronize on ws->mu (never g_staged_ple_mu) so teardown of another model's workspace
    // cannot deadlock with this worker via cudaDeviceSynchronize().
    const bool submitted = worker->submit([worker, job_state, ws_ref = ws, step, h_c0s, gather_rows, rows, ready, ple_out]() {
      int rc = (int)cudaErrorUnknown;
      struct Notify {
        uint32_t* word;
        void signal() noexcept {
          if (word) {
            std::atomic_ref<uint32_t>(*word).store(1, std::memory_order_release);
            word = nullptr;
          }
        }
        ~Notify() { signal(); }
      } notify{ready};
      try {
        std::unique_lock<std::mutex> guard(ws_ref->mu, std::defer_lock);
        while (!guard.try_lock()) {
          if (worker->stopping.load(std::memory_order_acquire)) {
            notify.signal();
            job_state->complete((int)cudaErrorUnknown);
            return;
          }
          std::this_thread::yield();
        }
        if (ws_ref->retired.load(std::memory_order_acquire) || !ws_ref->ngram_cache_data) {
          guard.unlock();
          notify.signal();
          job_state->complete((int)cudaErrorInvalidValue);
          return;
        }
        if (const cudaError_t fault = hook_fault(QWEN4_PLANE_FAULT_GATHER_SCRATCH); fault != cudaSuccess) {
          guard.unlock();
          notify.signal();
          job_state->complete((int)fault);
          return;
        }
        alignas(64) unsigned char staging[QWEN4_PLANE_MAX_PREP_ROWS * kRowBytes];
        gather_staged_fold_rows(*ws_ref, step, h_c0s.data(), rows, gather_rows, staging);
        auto* dst16 = static_cast<uint16_t*>(ple_out);
        const int blocks = ws_ref->params.n_heads * ws_ref->params.head_dim / 32;
        for (int r = 0; r < rows; ++r) {
          const auto* src = staging + static_cast<size_t>(r) * kRowBytes;
          for (int b = 0; b < blocks; ++b, src += 34) {
            __half_raw h{};
            h.x = static_cast<uint16_t>(src[0] | (src[1] << 8));
            const float d = __half2float(__half(h));
            const auto* qs = reinterpret_cast<const int8_t*>(src + 2);
            for (int q = 0; q < 32; q += 8) {
              dst16[0] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 0]));
              dst16[1] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 1]));
              dst16[2] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 2]));
              dst16[3] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 3]));
              dst16[4] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 4]));
              dst16[5] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 5]));
              dst16[6] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 6]));
              dst16[7] = float_to_bf16_rne_host(d * static_cast<float>(qs[q + 7]));
              dst16 += 8;
            }
          }
        }
        rc = (int)cudaSuccess;
      } catch (...) {
        rc = (int)cudaErrorUnknown;
      }
      notify.signal();
      job_state->complete(rc);
    });
    if (!submitted) {
      std::atomic_ref<uint32_t>(*ready).store(1, std::memory_order_release);
      return (int)cudaErrorOperatingSystem;
    }
    *job = holder.release();
    return (int)cudaSuccess;
  } catch (const std::bad_alloc&) {
    std::atomic_ref<uint32_t>(*ready).store(1, std::memory_order_release);
    return (int)cudaErrorMemoryAllocation;
  } catch (const std::system_error&) {
    std::atomic_ref<uint32_t>(*ready).store(1, std::memory_order_release);
    return (int)cudaErrorOperatingSystem;
  }
}

extern "C" {
QWEN4_PLANE_EXPORT int qwen4_plane_abi_version(void) { return QWEN4_PLANE_ABI_VERSION; }
QWEN4_PLANE_EXPORT int qwen4_plane_sizeof_ple_params(void) { return (int)sizeof(PleParams); }
// Optional export: what this build implements beyond the mandatory symbols (see the capabilities in qwen4_plane_abi.h).
QWEN4_PLANE_EXPORT unsigned long long qwen4_plane_capabilities(void) { return QWEN4_PLANE_ALL_CAPABILITIES; }

QWEN4_PLANE_EXPORT int qwen4_plane_prep_fold_async(void* s, const void* P, int rows, const void* ctx_in,
                                                    void* ctx_out, void* input_ids, void* position_ids, void* committed,
                                                    void* past_pos, void* state, void* mapped_ple, uint32_t* ready,
                                                    void** job) {
  if (!s || !P || !ctx_in || !ctx_out || !input_ids || !position_ids || !past_pos ||
      !state || !mapped_ple || !ready || !job) return (int)cudaErrorInvalidValue;
  *job = nullptr;
  return prep_staged_fold_rows(static_cast<cudaStream_t>(s), P, rows, ctx_in, ctx_out, input_ids, position_ids,
                               committed, past_pos, mapped_ple, state, ready, job);
}

QWEN4_PLANE_EXPORT int qwen4_plane_finish_fold_async(void* job) {
  if (!job) return (int)cudaSuccess;
  std::unique_ptr<std::shared_ptr<PleAsyncFoldJob>> holder(
      static_cast<std::shared_ptr<PleAsyncFoldJob>*>(job));
  return (*holder)->wait();
}

// The staged tables live in this module and the module is shared by every loader of the library file, so the state is
// released by the last loader to detach, not by whichever loader is destroyed first.
QWEN4_PLANE_EXPORT void qwen4_plane_attach(void) {
  std::lock_guard<std::mutex> lock(g_staged_ple_mu);
  ++g_attached_loaders;
}

QWEN4_PLANE_EXPORT void qwen4_plane_detach(void) {
  std::vector<std::shared_ptr<StagedPleWorkspace>> removed;
  PleAsyncFoldWorker* async_worker_to_stop = nullptr;
  PleGatherPool* pool_to_stop = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    if (g_attached_loaders > 0 && --g_attached_loaders == 0) {
      take_all_staged_state_locked(removed, async_worker_to_stop, pool_to_stop);
    }
  }
  finish_release_staged_state_unlocked(removed, async_worker_to_stop, pool_to_stop);
}

// Explicit teardown of all staged tables of the module (every loader's); loaders do not call it from their destructors.
QWEN4_PLANE_EXPORT void qwen4_plane_release_ple_workspace(void) {
  std::vector<std::shared_ptr<StagedPleWorkspace>> removed;
  PleAsyncFoldWorker* async_worker_to_stop = nullptr;
  PleGatherPool* pool_to_stop = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    take_all_staged_state_locked(removed, async_worker_to_stop, pool_to_stop);
  }
  finish_release_staged_state_unlocked(removed, async_worker_to_stop, pool_to_stop);
}

QWEN4_PLANE_EXPORT void qwen4_plane_unset_ple_host_params(const void* params) {
  if (params == nullptr) return;
  for (;;) {
    std::shared_ptr<PleAsyncFoldJob> pending_prefetch;
    std::shared_ptr<StagedPleWorkspace> removed;
    {
      std::lock_guard<std::mutex> lock(g_staged_ple_mu);
      auto it = g_host_ple_workspaces.find(params);
      if (it != g_host_ple_workspaces.end() && it->second && it->second->prefetch_job) {
        pending_prefetch = it->second->prefetch_job;
      } else {
        for (auto dit = g_dev_to_host_ple.begin(); dit != g_dev_to_host_ple.end();) {
          if (dit->first == params || dit->second == params) {
            dit = g_dev_to_host_ple.erase(dit);
          } else {
            ++dit;
          }
        }
        if (it != g_host_ple_workspaces.end()) {
          removed = std::move(it->second);
          if (removed) removed->retired.store(true, std::memory_order_release);
          g_host_ple_workspaces.erase(it);
        }
        if (g_last_staged_host_key == params) {
          g_last_staged_host_key = g_host_ple_workspaces.empty() ? nullptr : g_host_ple_workspaces.begin()->first;
        }
      }
    }
    if (removed) {
      removed->release(true);
      return;
    }
    if (!pending_prefetch) return;
    pending_prefetch->wait();
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    auto it = g_host_ple_workspaces.find(params);
    if (it != g_host_ple_workspaces.end() && it->second && it->second->prefetch_job == pending_prefetch) {
      it->second->prefetch_job.reset();
    }
  }
}

QWEN4_PLANE_EXPORT void qwen4_plane_set_ple_host_params(const void* params) {
  if (params == nullptr) {
    qwen4_plane_release_ple_workspace();
    return;
  }
  const PleParams* hp = static_cast<const PleParams*>(params);
  const PleGatherSettings settings = read_ple_gather_settings();
  for (;;) {
    std::shared_ptr<PleAsyncFoldJob> pending_prefetch;
    std::shared_ptr<StagedPleWorkspace> removed;
    {
      std::lock_guard<std::mutex> lock(g_staged_ple_mu);
      auto existing = g_host_ple_workspaces.find(params);
      if (existing != g_host_ple_workspaces.end() && existing->second && existing->second->prefetch_job) {
        pending_prefetch = existing->second->prefetch_job;
      } else {
        g_dev_to_host_ple.clear();
        if (ple_is_staged(hp->pad_)) {
          auto& ws = g_host_ple_workspaces[params];
          if (!ws) {
            ws = std::make_shared<StagedPleWorkspace>();
          }
          std::lock_guard<std::mutex> ws_lock(ws->mu);
          ws->params = *hp;
          ws->settings = settings;
          ws->reset_cache();
          ++ws->gpu_submit_epoch;
          g_last_staged_host_key = params;
        } else {
          if (existing != g_host_ple_workspaces.end()) {
            removed = std::move(existing->second);
            if (removed) removed->retired.store(true, std::memory_order_release);
            g_host_ple_workspaces.erase(existing);
          }
          if (g_last_staged_host_key == params) {
            g_last_staged_host_key = g_host_ple_workspaces.empty() ? nullptr : g_host_ple_workspaces.begin()->first;
          }
        }
      }
    }
    if (removed) {
      removed->release(true);
      return;
    }
    if (!pending_prefetch) return;
    pending_prefetch->wait();
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    auto it = g_host_ple_workspaces.find(params);
    if (it != g_host_ple_workspaces.end() && it->second && it->second->prefetch_job == pending_prefetch) {
      it->second->prefetch_job.reset();
    }
  }
}

QWEN4_PLANE_EXPORT int qwen4_plane_prep(void* s, const void* P, const void* tok_ptr, const void* pos_ptr, int pos_add, const void* ctx_in,
                                          void* ctx_out, void* input_ids, void* position_ids, void* committed, void* past_pos,
                                          void* ple_out, void* state) {
  // Only [-8, -2] selects the folded multi-row form; a value below it can only come from a caller that packed something else
  // into pos_add (the batched form has its own entry, qwen4_plane_prep_batched), so it fails instead of acting as a position
  // offset.
  if (pos_add < -8) return static_cast<int>(cudaErrorInvalidValue);
  if (pos_add <= -2) {
    // Prepares the `rows` = -pos_add rows of one fold/verify step in a single call.
    const int rows = -pos_add;
    cudaStream_t stream = (cudaStream_t)s;
    size_t staged_ple_total = 0;
    size_t staged_capacity = 0;
    const cudaError_t resolved = resolve_staged_ple_geometry(P, stream, &staged_ple_total, &staged_capacity);
    if (resolved != cudaSuccess) return (int)resolved;
    if (staged_ple_total != 0) {
      // The host-table gather is per row, so the staged path gathers every row on the host and prepares them all with one
      // launch (the mutex is not held here). Row 0 owns the committed length: no other row is handed a committed pointer.
      return prep_staged_fold_rows(stream, P, rows, ctx_in, ctx_out, input_ids, position_ids, committed, past_pos, ple_out,
                                   state);
    }
    BeginLaunch();
    k_prep_fold<<<rows, 1024, 0, stream>>>((const PleParams*)P, (const i64*)ctx_in, (i64*)ctx_out, (i64*)input_ids,
                                           (i64*)position_ids, (int*)committed, (i64*)past_pos,
                                           (__nv_bfloat16*)ple_out, (i64*)state, /*honor_mute=*/0);
    return LaunchStatus();
  }
  {
    std::unique_lock<std::mutex> lock(g_staged_ple_mu);
    cudaStream_t stream = (cudaStream_t)s;
    const bool allow_sync = !(pos_add >= 1 && pos_add <= 7 && state != nullptr);
    bool unregistered_staged = false;
    cudaError_t err = cudaSuccess;
    std::shared_ptr<StagedPleWorkspace> ws =
        resolve_staged_ple_workspace(P, stream, allow_sync, &unregistered_staged, &err);
    if (err != cudaSuccess) {
      return (int)err;
    }
    if (unregistered_staged) {
      return (int)cudaErrorInvalidValue;
    }
    if (ws != nullptr) {
      std::unique_lock<std::mutex> ws_lock(ws->mu);
      if (ws->retired.load(std::memory_order_acquire)) {
        return (int)cudaErrorInvalidValue;
      }
      if (staged_stream_is_capturing(stream)) {
        return (int)cudaErrorStreamCaptureUnsupported;
      }
      err = staged_bind_device(*ws);
      if (err == cudaSuccess) {
        err = ensure_staged_buffers(ws, 0, 0, lock, ws_lock);
      }
      if (err == cudaSuccess) {
        err = staged_ensure_done_event(&ws->prep_done_event);
      }
      if (err != cudaSuccess) {
        return (int)err;
      }
      if (ws->prep_in_flight && ws->last_prep_stream != stream) {
        err = cudaEventSynchronize(ws->prep_done_event);
        if (err != cudaSuccess) {
          cudaGetLastError();
          return (int)err;
        }
        ws->prep_in_flight = false;
      }
      const i64* state_i64 = (const i64*)state;
      i64 tok = 0, pos = 0, s_c0 = 0, s_c1 = 0;
      const i64* expected_fold_tok_ptr =
          (pos_add == 1) ? (state_i64 + 2) : ((pos_add >= 2 && pos_add <= 7) ? (state_i64 + 6 + pos_add) : nullptr);
      if (pos_add >= 1 && pos_add <= 7 && state != nullptr &&
          state == ws->cached_state_ptr &&
          pos_ptr == (state_i64 + 1) &&
          tok_ptr == expected_fold_tok_ptr &&
          ctx_in == ws->cached_ctx_out_ptr) {
        // Fast path for folded multi-draft rows 1..7: reuse the `ctl` snapshot copied on row 0
        // with zero additional D2H copies and zero cudaStreamSynchronize calls!
        const int ctl_idx = (pos_add == 1) ? 2 : (6 + pos_add);
        tok = ws->scalars[ctl_idx];
        pos = ws->scalars[1] + pos_add;
        s_c0 = ws->cached_c0;
        s_c1 = ws->cached_c1;
        ws->cached_ctx_out_ptr = ctx_out;
        ws->cached_c0 = s_c1;
        ws->cached_c1 = tok;
      } else if (pos_add == 0 && state != nullptr && tok_ptr == state_i64 && pos_ptr == (state_i64 + 1)) {
        // Row 0 of EnqueueFold / EnqueueVerify / EnqueueStep: copy the words of `ctl` (kStateWords of them, see
        // QWEN4_PLANE_STATE_MIN_WORDS) plus `ctx_in[0..1]` in one batch so subsequent draft rows 1..7 need no stream
        // synchronization.
        err = staged_copy_to_host(&ws->scalars[0], state_i64, kStateWords * sizeof(i64), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) {
          err = staged_copy_to_host(&ws->scalars[kStateWords], ctx_in, 2 * sizeof(i64), cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
          err = staged_stream_sync(stream);
        }
        if (err != cudaSuccess) {
          // The snapshot may be half written: rows 1..7 must not reuse it.
          ws->invalidate_fold_snapshot();
          return (int)err;
        }
        ws->prep_in_flight = false;
        tok = ws->scalars[0];
        pos = ws->scalars[1];
        s_c0 = ws->scalars[kStateWords];
        s_c1 = ws->scalars[kStateWords + 1];
        ws->cached_state_ptr = state;
        ws->cached_ctx_out_ptr = ctx_out;
        ws->cached_c0 = s_c1;
        ws->cached_c1 = tok;
      } else {
        ws->invalidate_fold_snapshot();
        err = staged_copy_to_host(&ws->scalars[0], tok_ptr, sizeof(i64), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) {
          err = staged_copy_to_host(&ws->scalars[1], pos_ptr, sizeof(i64), cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
          err = staged_copy_to_host(&ws->scalars[2], ctx_in, 2 * sizeof(i64), cudaMemcpyDeviceToHost, stream);
        }
        if (err == cudaSuccess) {
          err = staged_stream_sync(stream);
        }
        if (err != cudaSuccess) {
          return (int)err;
        }
        ws->prep_in_flight = false;
        tok = ws->scalars[0];
        pos = ws->scalars[1] + pos_add;
        s_c0 = ws->scalars[2];
        s_c1 = ws->scalars[3];
      }
      const size_t slot_offset = (size_t)(ws->ring_idx++ % StagedPleWorkspace::kPrepRingRows) *
                                 StagedPleWorkspace::kPrepRingRowBytes;
      unsigned char* slot_host = ws->prep_ring + slot_offset;
      const unsigned char* slot_dev = ws->prep_ring_dev + slot_offset;
      host_gather_ple_row(*ws, tok, s_c0, s_c1, slot_host);
      hook_launch();
      BeginLaunch();
      k_prep_staged<<<1, 1024, 0, stream>>>(ws->params.capacity, ws->params.n_heads, ws->params.head_dim,
                                            ws->params.scale, ple_format(ws->params.pad_), tok, pos, s_c1, slot_dev,
                                            (i64*)ctx_out, (i64*)input_ids, (i64*)position_ids, (int*)committed,
                                            (i64*)past_pos, (__nv_bfloat16*)ple_out, (i64*)state);
      const int launch_err = LaunchStatus();
      if (launch_err != 0) {
        return launch_err;
      }
      ++ws->gpu_submit_epoch;
      return (int)staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight);
    }
  }
  BeginLaunch();
  k_prep<<<1, 1024, 0, (cudaStream_t)s>>>((const PleParams*)P, (const i64*)tok_ptr, (const i64*)pos_ptr, pos_add,
                                          (const i64*)ctx_in, (i64*)ctx_out, (i64*)input_ids, (i64*)position_ids,
                                          (int*)committed, (i64*)past_pos, (__nv_bfloat16*)ple_out, (i64*)state);
  return LaunchStatus();
}

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_prep_tree_staged(void* s, const void* P, int rows, const int64_t* tokens,
                                                               const int32_t* parents, const int32_t* depths,
                                                               const void* ctx_in, void* ctx_out, size_t ctx_stride,
                                                               void* input_ids, void* position_ids, void* committed,
                                                               void* past_pos, void* ple_out, size_t ple_stride,
                                                               void* state) {
  if (rows <= 0 || rows > QWEN4_PLANE_MAX_TREE_ROWS || tokens == nullptr || parents == nullptr || depths == nullptr ||
      parents[0] != -1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  for (int r = 1; r < rows; ++r) {
    if (parents[r] < 0 || parents[r] >= r || depths[r] != depths[parents[r]] + 1)
      return static_cast<int>(cudaErrorInvalidValue);
  }
  std::unique_lock<std::mutex> lock(g_staged_ple_mu);
  cudaStream_t stream = (cudaStream_t)s;
  bool unregistered_staged = false;
  cudaError_t err = cudaSuccess;
  std::shared_ptr<StagedPleWorkspace> ws =
      resolve_staged_ple_workspace(P, stream, /*allow_sync=*/true, &unregistered_staged, &err);
  if (err != cudaSuccess) return (int)err;
  if (ws == nullptr || unregistered_staged) return (int)cudaErrorNotSupported;
  std::unique_lock<std::mutex> ws_lock(ws->mu);
  if (ws->retired.load(std::memory_order_acquire)) return (int)cudaErrorInvalidValue;
  if (staged_stream_is_capturing(stream)) return (int)cudaErrorStreamCaptureUnsupported;
  if (static_cast<size_t>(rows) > StagedPleWorkspace::kPrepRingRows / 2) return (int)cudaErrorInvalidValue;
  err = staged_bind_device(*ws);
  if (err == cudaSuccess) err = ensure_staged_buffers(ws, 0, 0, lock, ws_lock);
  if (err == cudaSuccess) err = staged_ensure_done_event(&ws->prep_done_event);
  if (err != cudaSuccess) return (int)err;
  if (ws->prep_in_flight && ws->last_prep_stream != stream) {
    err = cudaEventSynchronize(ws->prep_done_event);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return (int)err;
    }
    ws->prep_in_flight = false;
  }
  ws->invalidate_fold_snapshot();
  const i64* state_i64 = (const i64*)state;
  err = staged_copy_to_host(&ws->scalars[1], state_i64 + 1, sizeof(i64), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess)
    err = staged_copy_to_host(&ws->scalars[2], ctx_in, 2 * sizeof(i64), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) err = staged_stream_sync(stream);
  if (err != cudaSuccess) return (int)err;
  ws->prep_in_flight = false;
  const i64 pos0 = ws->scalars[1];
  // int64_t is long on LP64, so the ABI's tokens cannot be passed where the gather takes i64 (long long) pointers.
  i64 toks[QWEN4_PLANE_MAX_TREE_ROWS], c0[QWEN4_PLANE_MAX_TREE_ROWS], c1[QWEN4_PLANE_MAX_TREE_ROWS];
  for (int r = 0; r < rows; ++r) {
    toks[r] = tokens[r];
    // A row's context is the one its parent produced: (parent's c1, parent's token).
    c0[r] = r == 0 ? ws->scalars[2] : c1[parents[r]];
    c1[r] = r == 0 ? ws->scalars[3] : tokens[parents[r]];
  }

  // The sync above retired earlier readers, so reserve contiguous ring rows for the batched host gather.
  constexpr size_t kRowBytes = StagedPleWorkspace::kPrepRingRowBytes;
  static_assert(QWEN4_PLANE_MAX_TREE_ROWS <= StagedPleWorkspace::kMaxBatchRows);
  size_t first = ws->ring_idx % StagedPleWorkspace::kPrepRingRows;
  if (first + static_cast<size_t>(rows) > StagedPleWorkspace::kPrepRingRows) first = 0;
  ws->ring_idx = static_cast<unsigned int>(first + static_cast<size_t>(rows));
  auto* host_rows = ws->prep_ring + first * kRowBytes;
  const auto* device_rows = ws->prep_ring_dev + first * kRowBytes;
  (void)host_gather_ple_rows_batch(*ws, rows, toks, c0, c1, host_rows, kRowBytes);

  for (int r = 0; r < rows; ++r) {
    const i64 tok = toks[r];
    const i64 pos = pos0 + depths[r];
    hook_launch();
    BeginLaunch();
    k_prep_staged<<<1, 1024, 0, stream>>>(ws->params.capacity, ws->params.n_heads, ws->params.head_dim,
                                          ws->params.scale, ple_format(ws->params.pad_), tok, pos, c1[r],
                                          device_rows + static_cast<size_t>(r) * kRowBytes,
                                          (i64*)((unsigned char*)ctx_out + (size_t)r * ctx_stride),
                                          (i64*)input_ids + r, (i64*)position_ids + r,
                                          r == 0 ? (int*)committed : nullptr, (i64*)past_pos,
                                          (__nv_bfloat16*)((unsigned char*)ple_out + (size_t)r * ple_stride),
                                          (i64*)state);
    const int launch_err = LaunchStatus();
    if (launch_err != 0) {
      // The rows launched before stay in flight on their ring slots: track their completion as a successful call would.
      if (r > 0) {
        ++ws->gpu_submit_epoch;
        static_cast<void>(staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight));
      }
      return launch_err;
    }
  }
  ++ws->gpu_submit_epoch;
  return (int)staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight);
}
static_assert(std::is_same<decltype(&qwen4_plane_prep_tree_staged), Qwen4PlanePrepTreeStagedFn>::value,
              "qwen4_plane_prep_tree_staged must match Qwen4PlanePrepTreeStagedFn");

static int LaunchPrepTree(void* s, const void* P, const Qwen4TreeStep& step, const Qwen4TreeRows* device_rows,
                          const Qwen4TreeStepBuffers& buffers) {
  cudaStream_t stream = (cudaStream_t)s;
  size_t staged_ple_total = 0;
  size_t staged_capacity = 0;
  const cudaError_t resolved = resolve_staged_ple_geometry(P, stream, &staged_ple_total, &staged_capacity);
  if (resolved != cudaSuccess) return (int)resolved;
  if (staged_ple_total != 0) return (int)cudaErrorNotSupported;
  BeginLaunch();
  k_prep_tree<<<step.rows, 1024, 0, stream>>>((const PleParams*)P, step, device_rows, buffers);
  return LaunchStatus();
}

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_prep_tree(void* s, const void* P, const Qwen4TreeStep* step,
                                                        const Qwen4TreeStepBuffers* buffers) {
  if (step == nullptr || buffers == nullptr || step->rows <= 0 || step->rows > QWEN4_PLANE_MAX_TREE_ROWS ||
      step->parents[0] != -1 || step->depths[0] != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  for (int r = 1; r < step->rows; ++r) {
    const int parent = step->parents[r];
    if (parent < 0 || parent >= r || step->depths[r] != step->depths[parent] + 1)
      return static_cast<int>(cudaErrorInvalidValue);
  }
  return LaunchPrepTree(s, P, *step, nullptr, *buffers);
}
static_assert(std::is_same<decltype(&qwen4_plane_prep_tree), Qwen4PlanePrepTreeFn>::value,
              "qwen4_plane_prep_tree must match Qwen4PlanePrepTreeFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_prep_tree_rows(void* s, const void* P, const Qwen4TreeStep* step,
                                                             const Qwen4TreeRows* device_rows,
                                                             const Qwen4TreeStepBuffers* buffers) {
  if (step == nullptr || device_rows == nullptr || buffers == nullptr || step->rows <= 0 ||
      step->rows > QWEN4_PLANE_MAX_TREE_ROWS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  return LaunchPrepTree(s, P, *step, device_rows, *buffers);
}
static_assert(std::is_same<decltype(&qwen4_plane_prep_tree_rows), Qwen4PlanePrepTreeRowsFn>::value,
              "qwen4_plane_prep_tree_rows must match Qwen4PlanePrepTreeRowsFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_prep_drafted_tree(void* s, const void* P, const Qwen4TreeStep* step,
                                                                const Qwen4DraftedTree* tree,
                                                                const Qwen4TreeStepBuffers* buffers) {
  if (step == nullptr || tree == nullptr || buffers == nullptr || step->rows <= 1 ||
      step->rows > QWEN4_PLANE_MAX_TREE_ROWS || tree->nodes <= 0 || tree->nodes >= step->rows ||
      tree->tokens == nullptr || tree->parents == nullptr || tree->result == nullptr || !(tree->row_cost >= 0.0f) ||
      (tree->row_cost > 0.0f && tree->log_probs == nullptr)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = (cudaStream_t)s;
  size_t staged_ple_total = 0;
  size_t staged_capacity = 0;
  const cudaError_t resolved = resolve_staged_ple_geometry(P, stream, &staged_ple_total, &staged_capacity);
  if (resolved != cudaSuccess) return (int)resolved;
  if (staged_ple_total != 0) return (int)cudaErrorNotSupported;
  BeginLaunch();
  k_prep_drafted_tree<<<step->rows, 1024, 0, stream>>>((const PleParams*)P, *step, *tree, *buffers);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_prep_drafted_tree), Qwen4PlanePrepDraftedTreeFn>::value,
              "qwen4_plane_prep_drafted_tree must match Qwen4PlanePrepDraftedTreeFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_publish_tree(void* s, const void* status, int status_count, void* state,
                                                           const void* next_tokens, int rows, void* result,
                                                           int64_t sequence) {
  if (state == nullptr || next_tokens == nullptr || result == nullptr || status_count < 0 || rows <= 0 ||
      rows > QWEN4_PLANE_MAX_TREE_ROWS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  BeginLaunch();
  k_publish_tree<<<1, 32, 0, (cudaStream_t)s>>>((const int*)status, status_count, (i64*)state, (const i64*)next_tokens,
                                                rows, (i64*)result, sequence);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_publish_tree), Qwen4PlanePublishTreeFn>::value,
              "qwen4_plane_publish_tree must match Qwen4PlanePublishTreeFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_top_logits(void* s, const void* logits, int rows, int vocab, int count,
                                                         void* workspace, Qwen4TopLogits* results) {
  if (logits == nullptr || workspace == nullptr || results == nullptr || rows <= 0 || rows > QWEN4_PLANE_MAX_PASS_ROWS ||
      vocab <= 0 || count <= 0 || count > QWEN4_PLANE_MAX_TOP_LOGITS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t stream = (cudaStream_t)s;
  const auto* values = (const unsigned short*)logits;
  auto* work = (TopLogitsWorkspace*)workspace;
  const dim3 slices(kTopLogitsSlices, static_cast<unsigned>(rows));
  BeginLaunch();
  k_top_logits_maxima<<<slices, kTopLogitsThreads, 0, stream>>>(values, vocab, work);
  if (const int status = LaunchStatus()) return status;
  k_top_logits_threshold<<<rows, kTopLogitsThreads, 0, stream>>>(count, work);
  if (const int status = LaunchStatus()) return status;
  k_top_logits_collect<<<slices, kTopLogitsThreads, 0, stream>>>(values, vocab, work, results);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_top_logits), Qwen4PlaneTopLogitsFn>::value,
              "qwen4_plane_top_logits must match Qwen4PlaneTopLogitsFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_sample_rows(void* s, const Qwen4RowSampler* sampler,
                                                          const Qwen4TreeRows* device_rows, const Qwen4TopLogits* logits,
                                                          int64_t* tokens) {
  if (sampler == nullptr || logits == nullptr || tokens == nullptr || sampler->rows <= 0 ||
      sampler->rows > QWEN4_PLANE_MAX_TREE_ROWS || sampler->top_k < 1 || sampler->top_k > QWEN4_PLANE_MAX_TOP_LOGITS ||
      !(sampler->temperature > 0.0f)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  BeginLaunch();
  k_sample_rows<<<sampler->rows, kTopLogitsThreads, 0, (cudaStream_t)s>>>(*sampler, device_rows, logits, (i64*)tokens);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_sample_rows), Qwen4PlaneSampleRowsFn>::value,
              "qwen4_plane_sample_rows must match Qwen4PlaneSampleRowsFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_sample_pass(void* s, const Qwen4RowSampler* samplers, const int32_t* first_rows,
                                                          int count, const Qwen4TopLogits* logits, int64_t* tokens) {
  if (samplers == nullptr || first_rows == nullptr || logits == nullptr || tokens == nullptr || count < 1 ||
      count > QWEN4_PLANE_MAX_SAMPLERS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  PassSamplers pass{};
  int rows = 0;
  for (int i = 0; i < count; ++i) {
    const Qwen4RowSampler& sampler = samplers[i];
    if (sampler.rows <= 0 || sampler.rows > QWEN4_PLANE_MAX_TREE_ROWS || sampler.top_k < 1 ||
        sampler.top_k > QWEN4_PLANE_MAX_TOP_LOGITS || !(sampler.temperature > 0.0f) || first_rows[i] < 0 ||
        first_rows[i] + sampler.rows > QWEN4_PLANE_MAX_PASS_ROWS) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    pass.samplers[i] = sampler;
    pass.first_rows[i] = first_rows[i];
    rows += sampler.rows;
  }
  BeginLaunch();
  k_sample_pass<<<rows, kTopLogitsThreads, 0, (cudaStream_t)s>>>(pass, logits, (i64*)tokens);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_sample_pass), Qwen4PlaneSamplePassFn>::value,
              "qwen4_plane_sample_pass must match Qwen4PlaneSamplePassFn");

QWEN4_PLANE_EXPORT void qwen4_plane_argmax_part(void* s, const void* logits, int n, void* outv, void* outi, int nblocks) {
  BeginLaunch();
  k_argmax_part<<<nblocks, 256, 0, (cudaStream_t)s>>>((const __nv_bfloat16*)logits, n, (float*)outv, (int*)outi);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_post1(void* s, const void* v0, const void* i0, int nb, void* state, void* ctx_commit, const void* ctx_a,
                                            const void* st0, int nst, void* result, int ring) {
  BeginLaunch();
  k_post1<<<1, 32, 0, (cudaStream_t)s>>>((const float*)v0, (const int*)i0, nb, (i64*)state, (i64*)ctx_commit,
                                         (const i64*)ctx_a, (const int*)st0, nst, (i64*)result, ring);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_post_tok(void* s, const void* tok01, void* state, void* ctx_commit, const void* ctx_a, const void* ctx_b,
                                               const void* st0, int nst, void* result, int ring) {
  BeginLaunch();
  k_post_tok<<<1, 32, 0, (cudaStream_t)s>>>((const i64*)tok01, (i64*)state, (i64*)ctx_commit, (const i64*)ctx_a,
                                            (const i64*)ctx_b, (const int*)st0, nst, (i64*)result, ring);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_head_prep(void* s, const void* ctl, int rows, int hlen, int hidden_width, const void* src, void* dst,
                                                void* tokens, void* positions, void* committed) {
  BeginLaunch();
  k_head_prep<<<1, 1024, 0, (cudaStream_t)s>>>((const i64*)ctl, rows, hlen, hidden_width, (const uint4*)src, (uint4*)dst,
                                               (i64*)tokens, (i64*)positions, (int*)committed);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_head_post(void* s, const void* next_token, void* ctl) {
  BeginLaunch();
  k_head_post<<<1, 32, 0, (cudaStream_t)s>>>((const i64*)next_token, (i64*)ctl);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_or_status(void* s, const void* st, int nst, void* state) {
  BeginLaunch();
  k_or_status<<<1, 32, 0, (cudaStream_t)s>>>((const int*)st, nst, (i64*)state);
  ParkLaunchStatus((cudaStream_t)s);
}

static const void* lookup_staged_host_key_locked(const void* P) {
  if (P == nullptr) return g_last_staged_host_key;
  auto it_h = g_host_ple_workspaces.find(P);
  if (it_h != g_host_ple_workspaces.end() && it_h->second) return it_h->first;
  auto it_d = g_dev_to_host_ple.find(P);
  if (it_d != g_dev_to_host_ple.end() && it_d->second != nullptr) return it_d->second;
  return nullptr;
}

/* ---- fast prefill kernels: batched PLE rows, dense -> packed state hand-off ---- */
// Best-effort async prefill host PLE prefetch for the next chunk while the current chunk executes on GPU.
// Gathers directly into ws->prefill_fp8 once any in-flight k_ple_rows_staged has finished reading it.
QWEN4_PLANE_EXPORT int qwen4_plane_prefetch_ple_rows(const void* P, const int64_t* host_tokens, int n, int64_t ctx0,
                                                       int64_t ctx1) {
  if (!P || !host_tokens || n < 32) return 0;
  // Drain any previous prefetch job outside g_staged_ple_mu without clearing ws->prefetch_job until wait() completes.
  for (;;) {
    std::shared_ptr<PleAsyncFoldJob> prev_job;
    const void* host_key = nullptr;
    {
      std::unique_lock<std::mutex> lock(g_staged_ple_mu);
      host_key = lookup_staged_host_key_locked(P);
      if (!host_key) return 0;
      auto it_ws = g_host_ple_workspaces.find(host_key);
      if (it_ws == g_host_ple_workspaces.end() || !it_ws->second) return 0;
      std::shared_ptr<StagedPleWorkspace> ws = it_ws->second;
      if (ws->prefetch_job) {
        prev_job = ws->prefetch_job;
      } else {
        std::unique_lock<std::mutex> ws_lock(ws->mu);
        if (ws->retired.load(std::memory_order_acquire)) return 0;
        const size_t total =
            (size_t)ws->params.n_heads * (size_t)ple_head_row_bytes(ws->params.head_dim, ple_format(ws->params.pad_));
        cudaError_t err = staged_bind_device(*ws);
        bool retry_drain = false;
        if (err == cudaSuccess) {
          err = ensure_staged_buffers(ws, (size_t)n, total, lock, ws_lock, &retry_drain);
        }
        if (retry_drain) {
          prev_job = ws->prefetch_job;
        } else {
          if (err == cudaSuccess && ws->prefill_in_flight && ws->prefill_done_event) {
            err = cudaEventSynchronize(ws->prefill_done_event);
            if (err == cudaSuccess) ws->prefill_in_flight = false;
          }
          if (err != cudaSuccess) {
            cudaGetLastError();
            return (int)err;
          }
          int worker_err = (int)cudaErrorOperatingSystem;
          PleAsyncFoldWorker* worker = get_ple_async_worker_locked(&worker_err);
          if (!worker) return worker_err;
          try {
            ws->invalidate_prefetch();
            ws->prefetch_tokens.assign(host_tokens, host_tokens + n);
            ws->prefetch_ctx0 = ctx0;
            ws->prefetch_ctx1 = ctx1;
            ws->prefetch_n = n;
            ws->prefetch_row_bytes = total;
            const uint64_t gen = ++ws->prefetch_gen;
            ++ws->gpu_submit_epoch;
            auto job = std::make_shared<PleAsyncFoldJob>();
            ws->prefetch_job = job;
            const bool submitted = worker->submit([worker, job, host_key, ws_ref = ws, gen, n, ctx0, ctx1, total]() {
              int rc = (int)cudaErrorUnknown;
              try {
                std::unique_lock<std::mutex> guard(g_staged_ple_mu, std::defer_lock);
                while (!guard.try_lock()) {
                  if (worker->stopping.load(std::memory_order_acquire)) {
                    job->complete((int)cudaErrorUnknown);
                    return;
                  }
                  std::this_thread::yield();
                }
                const auto it = g_host_ple_workspaces.find(host_key);
                if (it == g_host_ple_workspaces.end() || it->second != ws_ref) {
                  job->complete((int)cudaErrorInvalidValue);
                  return;
                }
                std::lock_guard<std::mutex> ws_guard(ws_ref->mu);
                if (ws_ref->retired.load(std::memory_order_acquire) || ws_ref->prefetch_job != job ||
                    ws_ref->prefetch_gen != gen || ws_ref->prefetch_n != n || ws_ref->prefetch_row_bytes != total ||
                    ws_ref->prefetch_ctx0 != ctx0 || ws_ref->prefetch_ctx1 != ctx1 ||
                    ws_ref->prefetch_tokens.size() != static_cast<size_t>(n) || ws_ref->prefill_fp8 == nullptr) {
                  job->complete((int)cudaErrorInvalidValue);
                  return;
                }
                PleGatherPool* gather_pool = get_ple_gather_pool_locked();
                const cudaError_t gerr =
                    gather_pool != nullptr
                        ? gather_pool->run(*ws_ref, ws_ref->prefetch_tokens.data(), ctx0, ctx1, n, ws_ref->prefill_fp8,
                                           total)
                        : cudaErrorMemoryAllocation;
                if (gerr == cudaSuccess) {
                  ws_ref->prefetch_valid = true;
                } else {
                  ws_ref->invalidate_prefetch();
                }
                rc = (int)gerr;
              } catch (...) {
                rc = (int)cudaErrorUnknown;
              }
              job->complete(rc);
            });
            if (!submitted) {
              ws->prefetch_job.reset();
              ws->invalidate_prefetch();
              return (int)cudaErrorOperatingSystem;
            }
            return 0;
          } catch (const std::bad_alloc&) {
            ws->prefetch_job.reset();
            ws->invalidate_prefetch();
            return (int)cudaErrorMemoryAllocation;
          }
        }
      }
    }
    prev_job->wait();
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    auto it_ws = g_host_ple_workspaces.find(host_key);
    if (it_ws != g_host_ple_workspaces.end() && it_ws->second && it_ws->second->prefetch_job == prev_job) {
      it_ws->second->prefetch_job.reset();
    }
  }
}

QWEN4_PLANE_EXPORT int qwen4_plane_ple_rows(void* s, const void* P, const void* tokens, int n, const void* ctx_in, void* ctx_out,
                                              void* ple_out) {
  if (n <= 0) return 0;
  for (;;) {
    std::shared_ptr<PleAsyncFoldJob> pending_prefetch;
    const void* pending_host_key = nullptr;
    {
      std::unique_lock<std::mutex> lock(g_staged_ple_mu);
      if (const void* host_key = lookup_staged_host_key_locked(P)) {
        auto it_ws = g_host_ple_workspaces.find(host_key);
        if (it_ws != g_host_ple_workspaces.end() && it_ws->second && it_ws->second->prefetch_job) {
          pending_prefetch = it_ws->second->prefetch_job;
          pending_host_key = host_key;
        }
      }
      if (!pending_prefetch) {
        cudaStream_t stream = (cudaStream_t)s;
        bool unregistered_staged = false;
        cudaError_t err = cudaSuccess;
        std::shared_ptr<StagedPleWorkspace> ws =
            resolve_staged_ple_workspace(P, stream, /*allow_sync=*/true, &unregistered_staged, &err);
        if (err != cudaSuccess) {
          return (int)err;
        }
        if (unregistered_staged) {
          return (int)cudaErrorInvalidValue;
        }
        if (ws != nullptr) {
          std::unique_lock<std::mutex> ws_lock(ws->mu);
          if (ws->retired.load(std::memory_order_acquire)) {
            return (int)cudaErrorInvalidValue;
          }
          const void* ws_host_key = lookup_staged_host_key_locked(P);
          // If P was an uncached device descriptor resolved for the first time above, drain its prefetch_job too.
          if (ws->prefetch_job) {
            pending_prefetch = ws->prefetch_job;
            pending_host_key = ws_host_key;
          } else {
            if (staged_stream_is_capturing(stream)) {
              return (int)cudaErrorStreamCaptureUnsupported;
            }
            const size_t total = (size_t)ws->params.n_heads *
                                 (size_t)ple_head_row_bytes(ws->params.head_dim, ple_format(ws->params.pad_));
            err = staged_bind_device(*ws);
            bool retry_drain = false;
            if (err == cudaSuccess) {
              err = ensure_staged_buffers(ws, (size_t)n, total, lock, ws_lock, &retry_drain);
            }
            if (retry_drain) {
              pending_prefetch = ws->prefetch_job;
              pending_host_key = ws_host_key;
            } else {
              if (err == cudaSuccess) {
                err = staged_ensure_done_event(&ws->prefill_done_event);
              }
              if (err != cudaSuccess) {
                return (int)err;
              }
              if (ws->prefill_in_flight && ws->last_prefill_stream != stream) {
                err = cudaEventSynchronize(ws->prefill_done_event);
                if (err != cudaSuccess) {
                  cudaGetLastError();
                  return (int)err;
                }
                ws->prefill_in_flight = false;
              }
              // The context words land in scalars[2..3], which the snapshot of a fold in progress keeps its draft token in.
              ws->invalidate_fold_snapshot();
              err = staged_copy_to_host(ws->prefill_tokens, tokens, (size_t)n * sizeof(i64), cudaMemcpyDeviceToHost, stream);
              if (err == cudaSuccess) {
                err = staged_copy_to_host(&ws->scalars[2], ctx_in, 2 * sizeof(i64), cudaMemcpyDeviceToHost, stream);
              }
              if (err == cudaSuccess) {
                err = staged_stream_sync(stream);
              }
              if (err != cudaSuccess) {
                return (int)err;
              }
              ws->prefill_in_flight = false;
              const i64* h_toks = ws->prefill_tokens;
              const i64 ctx0 = ws->scalars[2];
              const i64 ctx1 = ws->scalars[3];
              const bool prefetch_hit =
                  ws->prefetch_valid && ws->prefetch_n == n && ws->prefetch_row_bytes == total &&
                  ws->prefetch_ctx0 == ctx0 && ws->prefetch_ctx1 == ctx1 &&
                  ws->prefetch_tokens.size() == static_cast<size_t>(n) &&
                  memcmp(ws->prefetch_tokens.data(), h_toks, static_cast<size_t>(n) * sizeof(i64)) == 0;
              ws->invalidate_prefetch();
              if (prefetch_hit) {
                hook_gather(n);
              } else if (n >= 32) {
                PleGatherPool* gather_pool = get_ple_gather_pool_locked();
                err = gather_pool != nullptr ? gather_pool->run(*ws, h_toks, ctx0, ctx1, n, ws->prefill_fp8, total)
                                             : cudaErrorMemoryAllocation;
                if (err != cudaSuccess) {
                  return (int)err;
                }
                hook_gather(n);
              } else {
                for (int i = 0; i < n; ++i) {
                  const i64 tok = h_toks[i];
                  const i64 c1 = i >= 1 ? h_toks[i - 1] : ctx1;
                  const i64 c0raw = i >= 2 ? h_toks[i - 2] : (i == 1 ? ctx1 : ctx0);
                  host_gather_ple_row(*ws, tok, c0raw, c1, ws->prefill_fp8 + (size_t)i * total);
                }
              }
              const i64 last_tok = h_toks[n - 1];
              const i64 last_c1 = n >= 2 ? h_toks[n - 2] : ctx1;
              hook_launch();
              BeginLaunch();
              k_ple_rows_staged<<<n, 1024, 0, stream>>>(ws->params.n_heads, ws->params.head_dim, ws->params.scale,
                                                        ple_format(ws->params.pad_), ws->prefill_fp8_dev, n, last_c1, last_tok,
                                                        (i64*)ctx_out, (__nv_bfloat16*)ple_out);
              const int launch_err = LaunchStatus();
              if (launch_err != 0) {
                return launch_err;
              }
              ++ws->gpu_submit_epoch;
              return (int)staged_record_done(ws->prefill_done_event, stream, &ws->last_prefill_stream, &ws->prefill_in_flight);
            }
          }
        } else {
          break;
        }
      }
    }
    pending_prefetch->wait();
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    if (pending_host_key) {
      auto it_ws = g_host_ple_workspaces.find(pending_host_key);
      if (it_ws != g_host_ple_workspaces.end() && it_ws->second && it_ws->second->prefetch_job == pending_prefetch) {
        it_ws->second->prefetch_job.reset();
      }
    } else {
      for (auto& kv : g_host_ple_workspaces) {
        if (kv.second && kv.second->prefetch_job == pending_prefetch) {
          kv.second->prefetch_job.reset();
        }
      }
    }
  }
  BeginLaunch();
  k_ple_rows<<<n, 1024, 0, (cudaStream_t)s>>>((const PleParams*)P, (const i64*)tokens, n, (const i64*)ctx_in, (i64*)ctx_out,
                                              (__nv_bfloat16*)ple_out);
  return LaunchStatus();
}

QWEN4_PLANE_EXPORT void qwen4_plane_pool_keys(void* s, const void* raw, int nb, const void* knorm, const void* cosv, const void* sinv,
                                                int width, float eps, int first_block, void* out) {
  if (nb <= 0) return;
  BeginLaunch();
  k_pool_keys<<<nb, 128, 0, (cudaStream_t)s>>>((const __nv_bfloat16*)raw, (const __nv_bfloat16*)knorm,
                                               (const __nv_bfloat16*)cosv, (const __nv_bfloat16*)sinv, width, eps,
                                               first_block, (float*)out);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_transpose_f32(void* s, const void* src, void* dst, int n, int batch) {
  if (n <= 0 || batch <= 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 31) / 32);
  dim3 grid(blocks, blocks, static_cast<unsigned int>(batch)), block(32, 8);
  BeginLaunch();
  k_transpose_f32<<<grid, block, 0, (cudaStream_t)s>>>((const float*)src, (float*)dst, n);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_quantize_kv(void* s, const void* src, void* dst, const void* scale, int rows, int src_pitch_elems,
                                                  int dst_pitch_elems, int mode) {
  if (rows <= 0) return;
  BeginLaunch();
  k_quantize_kv<<<rows, 256, 0, (cudaStream_t)s>>>((const __nv_bfloat16*)src, (uint8_t*)dst, (const float*)scale, rows,
                                                   src_pitch_elems, dst_pitch_elems, mode);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT void qwen4_plane_embed_rows(void* s, const void* table, const void* ids, void* out, int rows, int width) {
  if (rows <= 0 || width <= 0) return;
  // Kept for loaders that predate embed_gather: the row count of the table is unknown here, so no id is too large.
  BeginLaunch();
  k_embed_rows<<<rows, 256, 0, (cudaStream_t)s>>>((const __nv_bfloat16*)table, LLONG_MAX, (const i64*)ids, (__nv_bfloat16*)out, rows,
                                                  width);
  ParkLaunchStatus((cudaStream_t)s);
}

QWEN4_PLANE_EXPORT int qwen4_plane_embed_gather(void* s, const void* table, long long table_rows, int format, const void* ids,
                                                  void* out, int n, int width) {
  if (n <= 0) return 0;
  if (table == nullptr || ids == nullptr || out == nullptr || table_rows <= 0 || width <= 0)
    return (int)cudaErrorInvalidValue;
  if (format == QWEN4_PLANE_EMBEDDING_INT8_ROW) {
    // The row scales follow the int8 payload, whose size comes from the row count of the table.
    const size_t payload_bytes = (size_t)table_rows * (size_t)width;
    if (payload_bytes % sizeof(float) != 0) return (int)cudaErrorInvalidValue;
    const int8_t* payload = static_cast<const int8_t*>(table);
    const float* row_scales = reinterpret_cast<const float*>(payload + payload_bytes);
    BeginLaunch();
    k_embed_rows_int8<<<n, 256, 0, (cudaStream_t)s>>>(payload, row_scales, table_rows, (const i64*)ids, (__nv_bfloat16*)out, n,
                                                      width);
    return LaunchStatus();
  }
  if (format != QWEN4_PLANE_EMBEDDING_BF16) return (int)cudaErrorInvalidValue;
  // A BF16 row is copied in 16-byte vectors: another width would leave the tail of each row unwritten and misalign every
  // row after the first.
  if (width % 8 != 0) return (int)cudaErrorInvalidValue;
  BeginLaunch();
  k_embed_rows<<<n, 256, 0, (cudaStream_t)s>>>((const __nv_bfloat16*)table, table_rows, (const i64*)ids, (__nv_bfloat16*)out, n,
                                               width);
  return LaunchStatus();
}

static_assert(std::is_same<decltype(&qwen4_plane_capabilities), Qwen4PlaneCapabilitiesFn>::value,
              "qwen4_plane_capabilities must match Qwen4PlaneCapabilitiesFn");
static_assert(std::is_same<decltype(&qwen4_plane_embed_gather), Qwen4PlaneEmbedGatherFn>::value,
              "qwen4_plane_embed_gather must match Qwen4PlaneEmbedGatherFn");

/* ---- CUDA runtime helpers (all return cudaError_t as int, 0 = success) ---- */
QWEN4_PLANE_EXPORT int qwen4_plane_set_device(int device) { return (int)cudaSetDevice(device); }
QWEN4_PLANE_EXPORT const char* qwen4_plane_error_string(int err) { return cudaGetErrorString((cudaError_t)err); }
QWEN4_PLANE_EXPORT int qwen4_plane_device_alloc(void** p, size_t bytes) { return (int)cudaMalloc(p, bytes); }
QWEN4_PLANE_EXPORT int qwen4_plane_device_free(void* p) {
  {
    std::lock_guard<std::mutex> lock(g_staged_ple_mu);
    if (!g_dev_to_host_ple.empty()) {
      g_dev_to_host_ple.erase(p);
    }
  }
  return (int)cudaFree(p);
}
QWEN4_PLANE_EXPORT int qwen4_plane_host_alloc(void** p, size_t bytes) {
  cudaError_t err = cudaHostAlloc(p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (err != cudaSuccess) {
    cudaGetLastError();
    err = cudaHostAlloc(p, bytes, cudaHostAllocPortable);
  }
  return (int)err;
}
QWEN4_PLANE_EXPORT int qwen4_plane_host_free(void* p) { return (int)cudaFreeHost(p); }
QWEN4_PLANE_EXPORT int qwen4_plane_host_register(void* p, size_t bytes, unsigned flags) {
  // Include cudaHostRegisterPortable whenever mapping host memory so UVA pointers are visible to all CUDA contexts/GPUs.
  if ((flags & cudaHostRegisterMapped) != 0) flags |= cudaHostRegisterPortable;
  cudaError_t err = cudaHostRegister(p, bytes, flags);
  if (err != cudaSuccess && (flags & 8u) != 0) {
    cudaGetLastError();
    err = cudaHostRegister(p, bytes, flags & ~8u);
  }
  // The caller gets the error as the return value; a failure the host tolerates must not stay behind as the last error of
  // the thread, where the next cudaGetLastError() of another CUDA user of the process would report it.
  if (err != cudaSuccess) cudaGetLastError();
  return (int)err;
}
QWEN4_PLANE_EXPORT int qwen4_plane_host_unregister(void* p) {
  cudaError_t err = cudaHostUnregister(p);
  if (err != cudaSuccess) cudaGetLastError();
  return (int)err;
}
QWEN4_PLANE_EXPORT int qwen4_plane_host_get_device_pointer(void** dp, void* hp, unsigned flags) {
  cudaError_t err = cudaHostGetDevicePointer(dp, hp, flags);
  if (err != cudaSuccess) cudaGetLastError();
  return (int)err;
}
QWEN4_PLANE_EXPORT int qwen4_plane_device_memset(void* p, int value, size_t bytes, void* s) {
  return (int)cudaMemsetAsync(p, value, bytes, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_memcpy_h2d(void* dst, const void* src, size_t bytes, void* s) {
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_memcpy_d2h(void* dst, const void* src, size_t bytes, void* s) {
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_memcpy_d2d(void* dst, const void* src, size_t bytes, void* s) {
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_memcpy2d_d2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                                  void* s) {
  return (int)cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_stream_create(void** s) { return (int)cudaStreamCreateWithFlags((cudaStream_t*)s, cudaStreamNonBlocking); }
QWEN4_PLANE_EXPORT int qwen4_plane_stream_destroy(void* s) {
  ClearParkedLaunchStatusForStream((cudaStream_t)s);
  return (int)cudaStreamDestroy((cudaStream_t)s);
}
// Besides the stream's own status this reports a launch that an earlier void export could not enqueue on this stream
// (see g_parked_launch_errors), once.
QWEN4_PLANE_EXPORT int qwen4_plane_stream_sync(void* s) {
  const cudaStream_t stream = (cudaStream_t)s;
  const int parked = TakeParkedLaunchStatus(stream);
  const cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return (int)err;
  return parked;
}
QWEN4_PLANE_EXPORT int qwen4_plane_get_device(int* device) {
  if (!device) return (int)cudaErrorInvalidValue;
  return (int)cudaGetDevice(device);
}
QWEN4_PLANE_EXPORT int qwen4_plane_get_device_count(int* count) {
  if (!count) return (int)cudaErrorInvalidValue;
  return (int)cudaGetDeviceCount(count);
}
QWEN4_PLANE_EXPORT int qwen4_plane_get_device_info(int device, size_t* free_bytes, size_t* total_bytes, int* sm_count,
                                                     int* clock_khz, int* compute_major, int* compute_minor,
                                                     char* name_buf, size_t name_cap) {
  // Without `free_bytes` only device properties are read: no CUDA context is created on `device`.
  const bool query_free = free_bytes != nullptr;
  int prev_dev = -1;
  const bool have_prev = query_free && (cudaGetDevice(&prev_dev) == cudaSuccess);
  cudaError_t err = cudaSuccess;
  size_t fb = 0, tb = 0;
  if (query_free) {
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return (int)err;
    }
    err = cudaMemGetInfo(&fb, &tb);
    if (err != cudaSuccess) {
      cudaGetLastError();
      if (have_prev && prev_dev != device) (void)cudaSetDevice(prev_dev);
      return (int)err;
    }
    *free_bytes = fb;
  }
  cudaDeviceProp prop{};
  const bool have_prop = cudaGetDeviceProperties(&prop, device) == cudaSuccess;
  if (!have_prop) {
    cudaGetLastError();
    if (!query_free) return (int)cudaErrorInvalidDevice;
  }
  if (total_bytes) *total_bytes = query_free ? tb : prop.totalGlobalMem;
  int sms = 0, khz = 0, maj = 0, minr = 0;
  (void)cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device) != cudaSuccess || khz <= 0) {
    cudaGetLastError();
    khz = 1800000;
  }
  (void)cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device);
  (void)cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, device);
  if (sm_count) *sm_count = sms;
  if (clock_khz) *clock_khz = khz;
  if (compute_major) *compute_major = maj;
  if (compute_minor) *compute_minor = minr;
  if (name_buf && name_cap > 0) {
    name_buf[0] = '\0';
    if (have_prop) {
      strncpy(name_buf, prop.name, name_cap - 1);
      name_buf[name_cap - 1] = '\0';
    }
  }
  if (have_prev && prev_dev != device) (void)cudaSetDevice(prev_dev);
  return 0;
}
QWEN4_PLANE_EXPORT int qwen4_plane_enable_peer_access(int device, int peer_device) {
  if (device < 0 || peer_device < 0 || device == peer_device) return 0;
  int can_access = 0;
  if (cudaDeviceCanAccessPeer(&can_access, device, peer_device) != cudaSuccess || can_access == 0) {
    cudaGetLastError();
    return 0;
  }
  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  cudaError_t err = cudaSetDevice(device);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return (int)err;
  }
  err = cudaDeviceEnablePeerAccess(peer_device, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    err = cudaSuccess;
  } else if (err != cudaSuccess) {
    cudaGetLastError();
  }
  if (have_prev && prev_dev != device) (void)cudaSetDevice(prev_dev);
  return err == cudaSuccess ? 1 : 0;
}
QWEN4_PLANE_EXPORT int qwen4_plane_memcpy_peer(void* dst, int dst_device, const void* src, int src_device,
                                                 size_t bytes, void* s) {
  if (bytes == 0) return 0;
  return (int)cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_event_create(void** ev) {
  if (!ev) return (int)cudaErrorInvalidValue;
  return (int)cudaEventCreateWithFlags((cudaEvent_t*)ev, cudaEventDisableTiming);
}
QWEN4_PLANE_EXPORT int qwen4_plane_event_destroy(void* ev) {
  if (!ev) return 0;
  return (int)cudaEventDestroy((cudaEvent_t)ev);
}
QWEN4_PLANE_EXPORT int qwen4_plane_event_record(void* ev, void* s) {
  return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)s);
}
QWEN4_PLANE_EXPORT int qwen4_plane_stream_wait_event(void* s, void* ev) {
  return (int)cudaStreamWaitEvent((cudaStream_t)s, (cudaEvent_t)ev, 0);
}

namespace {
struct PlaneDriverVmmTable {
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

  static const PlaneDriverVmmTable& Get() noexcept {
    static const PlaneDriverVmmTable tbl = Load();
    return tbl;
  }

  static PlaneDriverVmmTable Load() noexcept {
    PlaneDriverVmmTable t{};
#if defined(_WIN32)
    HMODULE mod = GetModuleHandleA("nvcuda.dll");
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
}  // namespace

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_granularity(int device, size_t* granularity) {
  if (!granularity || device < 0) return (int)cudaErrorInvalidValue;
  *granularity = 0;
  const auto& vmm = PlaneDriverVmmTable::Get();
  if (!vmm.ok) return (int)cudaErrorNotSupported;
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  size_t gran = 0;
  if (vmm.get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
    return (int)cudaErrorNotSupported;
  }
  *granularity = gran;
  return 0;
}

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_reserve(void** ptr, size_t bytes, size_t alignment) {
  if (!ptr || bytes == 0) return (int)cudaErrorInvalidValue;
  *ptr = nullptr;
  const auto& vmm = PlaneDriverVmmTable::Get();
  if (!vmm.ok) return (int)cudaErrorNotSupported;
  CUdeviceptr va = 0;
  if (vmm.address_reserve(&va, bytes, alignment, 0, 0) != CUDA_SUCCESS || va == 0) {
    return (int)cudaErrorMemoryAllocation;
  }
  *ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
  return 0;
}

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_free(void* ptr, size_t bytes) {
  if (!ptr || bytes == 0) return 0;
  const auto& vmm = PlaneDriverVmmTable::Get();
  if (!vmm.ok) return (int)cudaErrorNotSupported;
  return vmm.address_free(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(ptr)), bytes) == CUDA_SUCCESS
             ? 0
             : (int)cudaErrorInvalidValue;
}

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_map_pages(void* const* page_vas, int count, size_t page_bytes, int device,
                                                 uint64_t* out_handles) {
  if (!page_vas || count < 0 || page_bytes == 0 || device < 0 || !out_handles) return (int)cudaErrorInvalidValue;
  for (int i = 0; i < count; ++i) {
    out_handles[i] = 0;
    if (!page_vas[i]) return (int)cudaErrorInvalidValue;
  }
  const auto& vmm = PlaneDriverVmmTable::Get();
  if (!vmm.ok) return (int)cudaErrorNotSupported;

  int prev_dev = -1;
  const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (have_prev && prev_dev != device) {
    if (cudaSetDevice(device) != cudaSuccess) {
      cudaGetLastError();
      return (int)cudaErrorInvalidDevice;
    }
  }
  (void)cudaFree(nullptr);

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  CUmemAccessDesc acc{};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = device;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  auto page = [&](int i) { return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(page_vas[i])); };
  // The zero fills need not wait for the work that the engine has in flight.
  cudaStream_t fill_stream = nullptr;
  cudaError_t err = count > 0 ? cudaStreamCreateWithFlags(&fill_stream, cudaStreamNonBlocking) : cudaSuccess;
  int mapped = 0;
  while (mapped < count && err == cudaSuccess) {
    CUmemGenericAllocationHandle h = 0;
    if (vmm.mem_create(&h, page_bytes, &prop, 0) != CUDA_SUCCESS || h == 0) {
      err = cudaErrorMemoryAllocation;
      break;
    }
    if (vmm.mem_map(page(mapped), page_bytes, 0, h, 0) != CUDA_SUCCESS) {
      (void)vmm.mem_release(h);
      err = cudaErrorMemoryAllocation;
      break;
    }
    out_handles[mapped] = static_cast<uint64_t>(h);
    err = vmm.mem_set_access(page(mapped), page_bytes, &acc, 1) == CUDA_SUCCESS
              ? cudaMemsetAsync(page_vas[mapped], 0, page_bytes, fill_stream)
              : cudaErrorMemoryAllocation;
    ++mapped;
  }
  if (fill_stream) {
    // The engine's streams do not order against this one: finish the fills before any of them can touch the pages.
    const cudaError_t sync = cudaStreamSynchronize(fill_stream);
    if (err == cudaSuccess) err = sync;
    (void)cudaStreamDestroy(fill_stream);
  }
  if (err != cudaSuccess) {
    cudaGetLastError();
    while (mapped > 0) {
      --mapped;
      (void)vmm.mem_unmap(page(mapped), page_bytes);
      (void)vmm.mem_release(static_cast<CUmemGenericAllocationHandle>(out_handles[mapped]));
      out_handles[mapped] = 0;
    }
  }
  if (have_prev && prev_dev != device) (void)cudaSetDevice(prev_dev);
  return (int)err;
}

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_map_page(void* page_va, size_t page_bytes, int device, uint64_t* out_handle) {
  return qwen4_plane_vmm_map_pages(&page_va, 1, page_bytes, device, out_handle);
}

QWEN4_PLANE_EXPORT int qwen4_plane_vmm_unmap_page(void* page_va, size_t page_bytes, uint64_t handle) {
  if (!page_va || page_bytes == 0 || handle == 0) return 0;
  const auto& vmm = PlaneDriverVmmTable::Get();
  if (!vmm.ok) return (int)cudaErrorNotSupported;
  const CUdeviceptr va = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(page_va));
  (void)vmm.mem_unmap(va, page_bytes);
  (void)vmm.mem_release(static_cast<CUmemGenericAllocationHandle>(handle));
  return 0;
}

static_assert(std::is_same<decltype(&qwen4_plane_get_device), Qwen4PlaneGetDeviceFn>::value,
              "qwen4_plane_get_device must match Qwen4PlaneGetDeviceFn");
static_assert(std::is_same<decltype(&qwen4_plane_get_device_count), Qwen4PlaneGetDeviceCountFn>::value,
              "qwen4_plane_get_device_count must match Qwen4PlaneGetDeviceCountFn");
static_assert(std::is_same<decltype(&qwen4_plane_get_device_info), Qwen4PlaneGetDeviceInfoFn>::value,
              "qwen4_plane_get_device_info must match Qwen4PlaneGetDeviceInfoFn");
static_assert(std::is_same<decltype(&qwen4_plane_enable_peer_access), Qwen4PlaneEnablePeerAccessFn>::value,
              "qwen4_plane_enable_peer_access must match Qwen4PlaneEnablePeerAccessFn");
static_assert(std::is_same<decltype(&qwen4_plane_memcpy_peer), Qwen4PlaneMemcpyPeerFn>::value,
              "qwen4_plane_memcpy_peer must match Qwen4PlaneMemcpyPeerFn");
static_assert(std::is_same<decltype(&qwen4_plane_event_create), Qwen4PlaneEventCreateFn>::value,
              "qwen4_plane_event_create must match Qwen4PlaneEventCreateFn");
static_assert(std::is_same<decltype(&qwen4_plane_event_destroy), Qwen4PlaneEventDestroyFn>::value,
              "qwen4_plane_event_destroy must match Qwen4PlaneEventDestroyFn");
static_assert(std::is_same<decltype(&qwen4_plane_event_record), Qwen4PlaneEventRecordFn>::value,
              "qwen4_plane_event_record must match Qwen4PlaneEventRecordFn");
static_assert(std::is_same<decltype(&qwen4_plane_stream_wait_event), Qwen4PlaneStreamWaitEventFn>::value,
              "qwen4_plane_stream_wait_event must match Qwen4PlaneStreamWaitEventFn");

#ifdef QWEN4_PLANE_TEST_HOOKS
QWEN4_PLANE_EXPORT int qwen4_plane_test_inject_staged_fault(int site, int skip, int error) {
  const bool disarm = site == QWEN4_PLANE_FAULT_NONE;
  if (site < QWEN4_PLANE_FAULT_NONE || site > QWEN4_PLANE_FAULT_GATHER_SCRATCH || (!disarm && error == 0)) {
    return (int)cudaErrorInvalidValue;
  }
  std::lock_guard<std::mutex> lock(g_test_hooks.fault_mu);
  const bool launch = site == QWEN4_PLANE_FAULT_LAUNCH;
  g_test_launch_skip.store(launch ? (skip < 0 ? 0 : skip) : -1);
  g_test_hooks.fault_site = launch ? QWEN4_PLANE_FAULT_NONE : site;
  g_test_hooks.fault_skip = skip < 0 ? 0 : skip;
  g_test_hooks.fault_error = error;
  return 0;
}

QWEN4_PLANE_EXPORT int qwen4_plane_test_stats(Qwen4PlaneTestStats* stats) {
  if (stats == nullptr) return (int)cudaErrorInvalidValue;
  std::lock_guard<std::mutex> lock(g_staged_ple_mu);
  long long capacity_rows = 0;
  long long ple_cache_slots = 0;
  for (const auto& kv : g_host_ple_workspaces) {
    if (kv.second) {
      std::lock_guard<std::mutex> ws_lock(kv.second->mu);
      capacity_rows += (long long)kv.second->prefill_cap_rows;
      if (kv.second->ngram_cache_data) ple_cache_slots += (long long)kv.second->cache_slots;
    }
  }
  int fault_armed = 0;
  {
    std::lock_guard<std::mutex> fault_lock(g_test_hooks.fault_mu);
    fault_armed = (g_test_hooks.fault_site != QWEN4_PLANE_FAULT_NONE || g_test_launch_skip.load() >= 0) ? 1 : 0;
  }
  stats->gather_rows = g_test_hooks.gather_rows.load(std::memory_order_relaxed);
  stats->staged_launches = g_test_hooks.staged_launches.load(std::memory_order_relaxed);
  stats->global_cleanups = g_test_hooks.global_cleanups.load(std::memory_order_relaxed);
  stats->live_pinned_allocations = g_test_hooks.live_pinned.load(std::memory_order_relaxed);
  stats->prefill_capacity_rows = capacity_rows;
  stats->staged_tables = (long long)g_host_ple_workspaces.size();
  stats->attached_loaders = g_attached_loaders;
  stats->fault_armed = fault_armed;
  stats->unfenced_drains = g_test_hooks.unfenced_drains.load(std::memory_order_relaxed);
  stats->gather_pool_threads = g_ple_gather_pool != nullptr ? g_ple_gather_pool->pool.ThreadCount() : 0;
#ifdef _WIN32
  {
    std::lock_guard<std::mutex> decode_lock(g_ple_decode_pool_mu);
    if (g_ple_decode_pool) stats->gather_pool_threads += g_ple_decode_pool->ThreadCount();
  }
#endif
  stats->ple_cache_slots = ple_cache_slots;
  stats->environment_reads = g_test_hooks.environment_reads.load(std::memory_order_relaxed);
  return 0;
}

QWEN4_PLANE_EXPORT int qwen4_plane_test_peek_last_error(void) { return (int)cudaPeekAtLastError(); }

// The graph of the capture is thrown away: tests only need the stream to be capturing while they call the module.
QWEN4_PLANE_EXPORT int qwen4_plane_test_stream_capture(void* stream, int begin) {
  const cudaStream_t s = (cudaStream_t)stream;
  if (begin != 0) return (int)cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
  cudaGraph_t graph = nullptr;
  const cudaError_t err = cudaStreamEndCapture(s, &graph);
  if (graph != nullptr) cudaGraphDestroy(graph);
  return (int)err;
}

QWEN4_PLANE_EXPORT int qwen4_plane_test_device_count(void) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return count;
}
#endif
}

static int prep_staged_batched_fold_rows(cudaStream_t stream, const void* P, int rows, int batch, const void* ctx_in,
                                         void* ctx_out, void* input_ids, void* position_ids, void* committed,
                                         void* past_pos, void* ple_out, void* state) {
  if (rows < 2 || rows > QWEN4_PLANE_MAX_PREP_ROWS || batch < 2 || batch > QWEN4_PLANE_MAX_PREP_BATCH) {
    return (int)cudaErrorInvalidValue;
  }
  constexpr int kSlots[QWEN4_PLANE_MAX_PREP_ROWS] = {0, 2, 8, 9, 10, 11, 12, 13};
  constexpr size_t kRowBytes = StagedPleWorkspace::kPrepRingRowBytes;
  constexpr size_t kCtlStride = QWEN4_PLANE_CTL_WORDS_PER_SLOT;
  static_assert(QWEN4_PLANE_MAX_PREP_BATCH * (kCtlStride + 2) <= kScalarWords,
                "batched fold control words and context-in must fit in ws->scalars");
  std::unique_lock<std::mutex> lock(g_staged_ple_mu);
  bool unregistered_staged = false;
  cudaError_t err = cudaSuccess;
  std::shared_ptr<StagedPleWorkspace> ws =
      resolve_staged_ple_workspace(P, stream, /*allow_sync=*/true, &unregistered_staged, &err);
  if (err != cudaSuccess) return (int)err;
  if (unregistered_staged || ws == nullptr) return (int)cudaErrorInvalidValue;
  std::unique_lock<std::mutex> ws_lock(ws->mu);
  if (ws->retired.load(std::memory_order_acquire)) return (int)cudaErrorInvalidValue;
  const int format = ple_format(ws->params.pad_);
  err = staged_bind_device(*ws);
  if (err == cudaSuccess) err = ensure_staged_buffers(ws, 0, 0, lock, ws_lock);
  if (err == cudaSuccess) err = staged_ensure_done_event(&ws->prep_done_event);
  if (err != cudaSuccess) return (int)err;
  if (ws->prep_in_flight && ws->last_prep_stream != stream) {
    err = cudaEventSynchronize(ws->prep_done_event);
    if (err != cudaSuccess) {
      cudaGetLastError();
      return (int)err;
    }
    ws->prep_in_flight = false;
  }

  ws->cached_state_ptr = nullptr;
  ws->cached_ctx_out_ptr = nullptr;
  const size_t state_words = static_cast<size_t>(batch) * kCtlStride;
  const size_t ctx_words = static_cast<size_t>(batch) * 2;
  err = staged_copy_to_host(&ws->scalars[0], state, state_words * sizeof(i64), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess) {
    err = staged_copy_to_host(&ws->scalars[state_words], ctx_in, ctx_words * sizeof(i64), cudaMemcpyDeviceToHost, stream);
  }
  if (err == cudaSuccess) err = staged_stream_sync(stream);
  if (err != cudaSuccess) return (int)err;
  if (ws->prep_in_flight && ws->last_prep_stream == stream) {
    ws->prep_in_flight = false;
  }

  const size_t total_rows = static_cast<size_t>(batch) * static_cast<size_t>(rows);
  size_t first = ws->ring_idx % StagedPleWorkspace::kPrepRingRows;
  if (first + total_rows > StagedPleWorkspace::kPrepRingRows) first = 0;
  ws->ring_idx = static_cast<unsigned int>(first + total_rows);
  unsigned char* host_rows = ws->prep_ring + first * kRowBytes;
  const unsigned char* device_rows = ws->prep_ring_dev + first * kRowBytes;

  constexpr size_t kMaxBatchRows = QWEN4_PLANE_MAX_PREP_BATCH * QWEN4_PLANE_MAX_PREP_ROWS;
  std::array<StagedFoldRows, QWEN4_PLANE_MAX_PREP_BATCH> steps{};
  std::array<i64, QWEN4_PLANE_MAX_PREP_BATCH> base_pos{};
  std::array<int, QWEN4_PLANE_MAX_PREP_BATCH> slot_gather_rows{};
  std::array<i64, kMaxBatchRows> all_tok{};
  std::array<i64, kMaxBatchRows> all_c0{};
  std::array<i64, kMaxBatchRows> all_c1{};
  bool any_partial = false;
  for (int b = 0; b < batch; ++b) {
    const i64* sb = &ws->scalars[static_cast<size_t>(b) * kCtlStride];
    const i64* cb = &ws->scalars[state_words + static_cast<size_t>(b) * 2];
    base_pos[b] = sb[1];
    const i64 active_cap = sb[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    const int gather_rows = (active_cap > 0 && active_cap < rows) ? static_cast<int>(active_cap) : rows;
    slot_gather_rows[b] = gather_rows;
    if (gather_rows < rows) any_partial = true;
    i64 c0 = cb[0];
    i64 c1 = cb[1];
    for (int r = 0; r < rows; ++r) {
      const i64 tok = sb[kSlots[r]];
      steps[b].tok[r] = tok;
      steps[b].c1[r] = c1;
      const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(rows) + static_cast<size_t>(r);
      all_tok[flat] = tok;
      all_c0[flat] = c0;
      all_c1[flat] = c1;
      c0 = c1;
      c1 = tok;
    }
  }

  // Single batched PrefetchVirtualMemory + parallel multi-threaded PLE gather across all active slots.
  if (!any_partial) {
    (void)host_gather_ple_rows_batch(*ws, static_cast<int>(total_rows), all_tok.data(), all_c0.data(), all_c1.data(),
                                     host_rows, kRowBytes);
  } else {
    const size_t row_bytes =
        static_cast<size_t>(ws->params.n_heads) * static_cast<size_t>(ple_head_row_bytes(ws->params.head_dim, format));
    for (int b = 0; b < batch; ++b) {
      unsigned char* slot_host = host_rows + static_cast<size_t>(b) * static_cast<size_t>(rows) * kRowBytes;
      const size_t flat_base = static_cast<size_t>(b) * static_cast<size_t>(rows);
      const int g = slot_gather_rows[b];
      if (g > 0) {
        (void)host_gather_ple_rows_batch(*ws, g, &all_tok[flat_base], &all_c0[flat_base], &all_c1[flat_base],
                                         slot_host, kRowBytes);
      }
      for (int r = g; r < rows; ++r) {
        std::memset(slot_host + static_cast<size_t>(r) * kRowBytes, 0, row_bytes);
      }
    }
  }
  ++ws->gpu_submit_epoch;
  const size_t row_width = static_cast<size_t>(ws->params.n_heads) * static_cast<size_t>(ws->params.head_dim);
  const size_t cap = static_cast<size_t>(ws->params.capacity);
  int launched = 0;
  for (int b = 0; b < batch; ++b) {
    i64* state_b = static_cast<i64*>(state) + static_cast<size_t>(b) * kCtlStride;
    i64* ctx_out_b = static_cast<i64*>(ctx_out) + static_cast<size_t>(b) * QWEN4_PLANE_CTX_WORDS_PER_SLOT;
    i64* input_ids_b = static_cast<i64*>(input_ids) + static_cast<size_t>(b) * rows;
    i64* position_ids_b = static_cast<i64*>(position_ids) + static_cast<size_t>(b) * rows;
    int* committed_b = committed != nullptr ? static_cast<int*>(committed) + b : nullptr;
    i64* past_pos_b = static_cast<i64*>(past_pos) + static_cast<size_t>(b) * cap;
    __nv_bfloat16* ple_out_b =
        static_cast<__nv_bfloat16*>(ple_out) + static_cast<size_t>(b) * static_cast<size_t>(rows) * row_width;
    const unsigned char* dev_rows_b = device_rows + static_cast<size_t>(b) * static_cast<size_t>(rows) * kRowBytes;
    hook_launch();
    BeginLaunch();
    k_prep_fold_staged<<<rows, 1024, 0, stream>>>(ws->params.capacity, ws->params.n_heads, ws->params.head_dim,
                                                  ws->params.scale, format, steps[b], base_pos[b], dev_rows_b,
                                                  ctx_out_b, input_ids_b, position_ids_b, committed_b, past_pos_b,
                                                  ple_out_b, state_b);
    if (const int rc = LaunchStatus(); rc != 0) {
      if (launched > 0) {
        static_cast<void>(staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight));
      }
      return rc;
    }
    ++launched;
  }
  return (int)staged_record_done(ws->prep_done_event, stream, &ws->last_prep_stream, &ws->prep_in_flight);
}

// The graph inputs of the `rows` rows of one folded verify step for each of `batch` request slots
// (QWEN4_PLANE_CAP_BATCHED_PREP and QWEN4_PLANE_CAP_CTX_SLOT_STRIDE; the contract is in qwen4_plane_abi.h). Both counts are
// checked before anything is launched.
extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_prep_batched(void* s, const void* P, int rows, int batch, const void* ctx_in,
                                                             void* ctx_out, void* input_ids, void* position_ids,
                                                             void* committed, void* past_pos, void* ple_out, void* state) {
  if (rows < 1 || rows > QWEN4_PLANE_MAX_PREP_ROWS || batch < 1 || batch > QWEN4_PLANE_MAX_PREP_BATCH || P == nullptr ||
      ctx_in == nullptr || ctx_out == nullptr || input_ids == nullptr || position_ids == nullptr || past_pos == nullptr ||
      ple_out == nullptr || state == nullptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(s);
  size_t staged_row_width = 0;
  size_t staged_capacity = 0;
  const cudaError_t resolved = resolve_staged_ple_geometry(P, stream, &staged_row_width, &staged_capacity);
  if (resolved != cudaSuccess) return static_cast<int>(resolved);
  if (staged_row_width != 0) {
    if (rows >= 2 && batch >= 2) {
      return prep_staged_batched_fold_rows(stream, P, rows, batch, ctx_in, ctx_out, input_ids, position_ids,
                                           committed, past_pos, ple_out, state);
    }
    // Single-slot or single-row fallback.
    for (int b = 0; b < batch; ++b) {
      i64* state_b = static_cast<i64*>(state) + static_cast<size_t>(b) * QWEN4_PLANE_CTL_WORDS_PER_SLOT;
      const i64* ctx_in_b = static_cast<const i64*>(ctx_in) + static_cast<size_t>(b) * 2;
      i64* ctx_out_b = static_cast<i64*>(ctx_out) + static_cast<size_t>(b) * QWEN4_PLANE_CTX_WORDS_PER_SLOT;
      i64* input_ids_b = static_cast<i64*>(input_ids) + static_cast<size_t>(b) * rows;
      i64* position_ids_b = static_cast<i64*>(position_ids) + static_cast<size_t>(b) * rows;
      int* committed_b = committed != nullptr ? static_cast<int*>(committed) + b : nullptr;
      i64* past_pos_b = static_cast<i64*>(past_pos) + static_cast<size_t>(b) * staged_capacity;
      __nv_bfloat16* ple_out_b =
          static_cast<__nv_bfloat16*>(ple_out) + static_cast<size_t>(b) * static_cast<size_t>(rows) * staged_row_width;
      const int rc = rows >= 2 ? prep_staged_fold_rows(stream, P, rows, ctx_in_b, ctx_out_b, input_ids_b, position_ids_b,
                                                       committed_b, past_pos_b, ple_out_b, state_b)
                               : qwen4_plane_prep(s, P, state_b, state_b + 1, 0, ctx_in_b, ctx_out_b, input_ids_b,
                                                   position_ids_b, committed_b, past_pos_b, ple_out_b, state_b);
      if (rc != 0) return rc;
    }
    return 0;
  }
  BeginLaunch();
  k_prep_fold<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(batch)), 1024, 0, stream>>>(
      static_cast<const PleParams*>(P), static_cast<const i64*>(ctx_in), static_cast<i64*>(ctx_out),
      static_cast<i64*>(input_ids), static_cast<i64*>(position_ids), static_cast<int*>(committed),
      static_cast<i64*>(past_pos), static_cast<__nv_bfloat16*>(ple_out), static_cast<i64*>(state), /*honor_mute=*/1);
  return LaunchStatus();
}

// Empirical DFlash2 per-step acceptance calibration (matches verified DFlash2 calibration buckets).
__device__ __forceinline__ float DflashCalibratedAcc(float p) {
  return p < 0.30f ? 0.12f : p < 0.50f ? 0.32f : p < 0.70f ? 0.50f : p < 0.80f ? 0.64f
       : p < 0.90f ? 0.75f : p < 0.95f ? 0.85f : p < 0.99f ? 0.93f : 0.99f;
}

// Smooth piecewise-linear interpolation through the calibrated DFlash2 acceptance midpoints
// (input p is exact top-16 conditional softmax probability without tail double-discounting).
__device__ __forceinline__ float DflashCalibratedAccSmooth(float p) {
  constexpr float kX[9] = {0.00f, 0.15f, 0.40f, 0.60f, 0.75f, 0.85f, 0.925f, 0.97f, 1.00f};
  constexpr float kY[9] = {0.00f, 0.12f, 0.32f, 0.50f, 0.64f, 0.75f, 0.85f,  0.93f, 0.995f};
  if (p <= 0.0f) return 0.0f;
  if (p >= 1.0f) return 0.995f;
  for (int i = 0; i < 8; ++i) {
    if (p <= kX[i + 1]) {
      const float alpha = (p - kX[i]) / (kX[i + 1] - kX[i]);
      return kY[i] + alpha * (kY[i + 1] - kY[i]);
    }
  }
  return 0.995f;
}

// Packed request (negated): bits 0..7 cap, 8..15 floor, 16..27 param_milli (per-row verify cost or curve scale in
// thousandths), bits 28..30 rule mode (0 = raw_rate, 1 = cal_rate, 2 = cal_curve).
struct DflashSelectRequest {
  bool adaptive;  // choose the rows to verify
  int rule_mode;
  int param_milli;
  int floor_rows;
  int cap_rows;

  __device__ __forceinline__ DflashSelectRequest(i64 packed_req, const i64* control) {
    const i64 raw_req = packed_req == 0 ? control[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] : packed_req;
    adaptive = raw_req < 0;
    const uint64_t packed = adaptive ? static_cast<uint64_t>(-raw_req) : 0ull;
    rule_mode = static_cast<int>((packed >> 28) & 0x7u);
    param_milli = static_cast<int>((packed >> 16) & 0xFFFu);
    floor_rows = static_cast<int>((packed >> 8) & 0xFFu);
    cap_rows = static_cast<int>(packed & 0xFFu);
  }
};

// The best successor of a candidate and its probability among the successors.
struct DflashSuccessor {
  int best;
  float probability;
};

// The raw-rate rule estimates the probability mass beyond top_k with the lowest ranked score.
__device__ __forceinline__ float DflashProbability(int rule_mode, float sum_exp, float lowest_exp) {
  if (rule_mode != 1 && rule_mode != 2) sum_exp += 5.0f * lowest_exp;
  return (sum_exp > 1.0f) ? (1.0f / sum_exp) : 1.0f;
}

// Follows the chain of best successors, writes its tokens and the number of rows that are worth verifying.
// successor(step, previous) and token(step, index) read the lattice.
template <typename Successor, typename Token>
__device__ void DflashSelectChain(i64* control, int drafts, i64 packed_req, const DflashSelectRequest& request,
                                  const Successor& successor, const Token& token) {
  const int slots[] = {2, 8, 9, 10, 11, 12, 13};
  // Measured relative verify-step latency T(t)/T(2) on resident full-GPU Qwen4-35B-A3B (concave MoE scaling).
  constexpr float kCurveDelta[7] = {0.000f, 0.041f, 0.081f, 0.122f, 0.154f, 0.183f, 0.201f};
  const int rule_mode = request.rule_mode;
  const float row_cost = request.param_milli > 0 ? 0.001f * static_cast<float>(request.param_milli) : 0.065f;
  const float curve_scale = request.param_milli > 0 ? 0.001f * static_cast<float>(request.param_milli) : 1.0f;
  const int max_t = drafts + 1;
  int floor_t = request.floor_rows;
  int cap_t = request.cap_rows;
  if (floor_t < 2) floor_t = 2;
  if (floor_t > max_t) floor_t = max_t;
  if (cap_t < floor_t) cap_t = floor_t;
  if (cap_t > max_t) cap_t = max_t;
  int previous = 0;
  float joint = 1.0f;
  float expected = 1.0f;
  float best_rate = (rule_mode == 2) ? 0.0f : 1.0f;
  int score_best_t = (rule_mode == 2) ? floor_t : 2;
  for (int step = 0; step < drafts; ++step) {
    const DflashSuccessor next = successor(step, previous);
    if (request.adaptive) {
      const float p = next.probability;
      const float p_step = rule_mode == 2 ? DflashCalibratedAccSmooth(p)
                         : rule_mode == 1 ? DflashCalibratedAcc(p)
                                          : p;
      joint *= p_step;
      expected += joint;
      const int t = step + 2;
      if (rule_mode == 2) {
        const float rel_cost = 1.0f + curve_scale * kCurveDelta[step < 7 ? step : 6];
        const float rate = expected / rel_cost;
        if (t >= floor_t && t <= cap_t && rate >= best_rate) {
          best_rate = rate;
          score_best_t = t;
        }
      } else {
        const float rate = expected / (1.0f + row_cost * static_cast<float>(t - 1));
        if (rate >= best_rate) {
          best_rate = rate;
          score_best_t = t;
        }
      }
    }
    control[slots[step]] = token(step, next.best);
    previous = next.best;
  }
  if (request.adaptive) {
    int chosen = floor_t;
    if (floor_t < cap_t) {
      chosen = score_best_t;
      if (chosen < floor_t) chosen = floor_t;
      if (chosen > cap_t) chosen = cap_t;
    }
    control[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = static_cast<i64>(chosen);
  } else if (packed_req > 0) {
    control[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
  }
}

// Any top_k, one score after the other.
__global__ void DflashSelect(const int32_t* candidates, const float* scores, i64* control,
                             int drafts, int top_k, i64 packed_req) {
  const DflashSelectRequest request(packed_req, control);
  const size_t width = static_cast<size_t>(top_k);
  const auto successor = [&](int step, int previous) {
    // The flattened lattice holds drafts * top_k * top_k scores, which exceeds the int range for a large top_k.
    const float* row = scores + (static_cast<size_t>(step) * width + static_cast<size_t>(previous)) * width;
    DflashSuccessor next{0, 1.0f};
    for (int index = 1; index < top_k; ++index) {
      if (row[next.best] < row[index]) next.best = index;
    }
    if (request.adaptive) {
      const float max_l = row[next.best];
      float min_l = max_l;
      float sum_exp = 0.0f;
      for (int index = 0; index < top_k; ++index) {
        const float lv = row[index];
        if (lv < min_l) min_l = lv;
        sum_exp += expf(lv - max_l);
      }
      next.probability = DflashProbability(request.rule_mode, sum_exp, expf(min_l - max_l));
    }
    return next;
  };
  DflashSelectChain(control, drafts, packed_req, request, successor, [&](int step, int index) {
    return candidates[static_cast<size_t>(step) * width + static_cast<size_t>(index)];
  });
}

constexpr int kDflashSelectMaxDrafts = 7;
constexpr int kDflashSelectMaxTopK = 32;
constexpr int kDflashSelectMaxRows = kDflashSelectMaxDrafts * kDflashSelectMaxTopK;
constexpr int kDflashSelectThreads = 1024;

// top_k <= 32: the same selection with a single round trip to memory. A warp per row of scores (one draft after one of
// its predecessors) finds the best successor, whatever the chain is going to be, and then one thread follows the chain.
__global__ void __launch_bounds__(kDflashSelectThreads) DflashSelectAllRows(
    const int32_t* candidates, const float* scores, i64* control, int drafts, int top_k, i64 packed_req) {
  __shared__ int32_t shared_candidate[kDflashSelectMaxRows];
  __shared__ DflashSuccessor shared_successor[kDflashSelectMaxRows];
  constexpr int kWarps = kDflashSelectThreads / 32;
  constexpr int kRowsPerWarp = (kDflashSelectMaxRows + kWarps - 1) / kWarps;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rows = drafts * top_k;
  const bool has_score = lane < top_k;
  float score[kRowsPerWarp];
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int row = warp + i * kWarps;
    score[i] = has_score && row < rows ? scores[row * top_k + lane] : -INFINITY;
  }
  const DflashSelectRequest request(packed_req, control);
  if (tid < rows) shared_candidate[tid] = candidates[tid];
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int row = warp + i * kWarps;
    if (row < rows) {
      float top = score[i];
      int best = lane;  // the lowest index among equal scores
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float other_top = __shfl_xor_sync(0xffffffffu, top, off);
        const int other_best = __shfl_xor_sync(0xffffffffu, best, off);
        if (other_top > top || (other_top == top && other_best < best)) {
          top = other_top;
          best = other_best;
        }
      }
      float lowest = has_score ? score[i] : INFINITY;
      float sum_exp = has_score ? expf(score[i] - top) : 0.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        lowest = fminf(lowest, __shfl_xor_sync(0xffffffffu, lowest, off));
        sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
      }
      if (lane == 0) {
        shared_successor[row] = {best, DflashProbability(request.rule_mode, sum_exp, expf(lowest - top))};
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    DflashSelectChain(
        control, drafts, packed_req, request,
        [&](int step, int previous) { return shared_successor[step * top_k + previous]; },
        [&](int step, int index) { return shared_candidate[step * top_k + index]; });
  }
}

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_dflash_select_req(
    void* stream, const void* candidates, const void* scores,
    void* control, int drafts, int top_k, int64_t packed_req) {
  if (!candidates || !scores || !control || drafts < 1 || drafts > 7 || top_k < 1)
    return static_cast<int>(cudaErrorInvalidValue);
  BeginLaunch();
  const auto s = static_cast<cudaStream_t>(stream);
  const auto* ids = static_cast<const int32_t*>(candidates);
  const auto* lattice = static_cast<const float*>(scores);
  auto* words = static_cast<i64*>(control);
  if (top_k <= kDflashSelectMaxTopK) {
    DflashSelectAllRows<<<1, kDflashSelectThreads, 0, s>>>(ids, lattice, words, drafts, top_k,
                                                           static_cast<i64>(packed_req));
  } else {
    DflashSelect<<<1, 1, 0, s>>>(ids, lattice, words, drafts, top_k, static_cast<i64>(packed_req));
  }
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_dflash_select_req), Qwen4PlaneDflashSelectReqFn>::value,
              "qwen4_plane_dflash_select_req must match Qwen4PlaneDflashSelectReqFn");

namespace {
constexpr int kMaxDraftInputWords = 512;

__global__ void k_select_draft_inputs(int32_t* destination, const int32_t* templates, int words, int count,
                                      const i64* control) {
  const int word = static_cast<int>(threadIdx.x);
  if (word >= words) return;
  const i64 rows = min(max(control[6] + 1, i64{1}), static_cast<i64>(count));
  const uint32_t token[2] = {static_cast<uint32_t>(control[0]), static_cast<uint32_t>(control[0] >> 32)};
  destination[word] = word < 2 ? static_cast<int32_t>(token[word]) : templates[(rows - 1) * words + word];
}
}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_select_draft_inputs(
    void* stream, void* destination, const void* templates, int words, int count, const void* control) {
  if (!destination || !templates || !control || words < 2 || words > kMaxDraftInputWords || count < 1)
    return static_cast<int>(cudaErrorInvalidValue);
  BeginLaunch();
  k_select_draft_inputs<<<1, kMaxDraftInputWords, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t*>(destination), static_cast<const int32_t*>(templates), words, count,
      static_cast<const i64*>(control));
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_select_draft_inputs), Qwen4PlaneSelectDraftInputsFn>::value,
              "qwen4_plane_select_draft_inputs must match Qwen4PlaneSelectDraftInputsFn");

namespace {
// The inputs of a drafter step for r committed rows, written by a block of 1024 threads per row: block b copies the
// features of the b-th of them, and block r - 1 the template for r rows. The templates can be host memory, so a block
// reads the one it may have to copy before r is known.
struct DraftStartBlock {
  int32_t word;

  __device__ __forceinline__ explicit DraftStartBlock(const Qwen4DraftStart& draft) {
    const int thread = threadIdx.x;
    word = thread < draft.words
               ? static_cast<const int32_t*>(draft.templates)[static_cast<int>(blockIdx.x) * draft.words + thread]
               : 0;
  }

  __device__ __forceinline__ void Finish(const Qwen4DraftStart& draft, int committed, int source_row, i64 token) const {
    const int row = blockIdx.x;
    const int thread = threadIdx.x;
    if (row >= committed) return;
    const size_t columns = draft.feature_bytes / sizeof(uint4);
    const auto* source = static_cast<const uint4*>(draft.features) + source_row * columns;
    auto* destination = static_cast<uint4*>(draft.draft_features) + row * columns;
    for (size_t column = thread; column < columns; column += blockDim.x) destination[column] = source[column];
    if (row == committed - 1 && thread < draft.words) {
      static_cast<int32_t*>(draft.inputs)[thread] =
          thread < 2 ? static_cast<int32_t>(static_cast<uint64_t>(token) >> (32 * thread)) : word;
    }
  }
};

__global__ void __launch_bounds__(1024) k_start_draft(Qwen4DraftStart draft, const i64* control) {
  const DraftStartBlock block(draft);
  const i64 token = control[0];
  const int committed = static_cast<int>(min(max(control[6] + 1, i64{1}), static_cast<i64>(draft.rows)));
  block.Finish(draft, committed, blockIdx.x, token);
}

bool IsValidDraftStart(const Qwen4DraftStart* draft) {
  return draft && draft->features && draft->draft_features && draft->inputs && draft->templates && draft->words >= 2 &&
         draft->words <= kMaxDraftInputWords && draft->rows >= 1 && draft->rows <= QWEN4_PLANE_MAX_PREP_ROWS &&
         draft->feature_bytes > 0 && draft->feature_bytes % sizeof(uint4) == 0 &&
         reinterpret_cast<uintptr_t>(draft->features) % sizeof(uint4) == 0 &&
         reinterpret_cast<uintptr_t>(draft->draft_features) % sizeof(uint4) == 0;
}
}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_start_draft(void* stream, const Qwen4DraftStart* draft,
                                                          const void* control) {
  if (!IsValidDraftStart(draft) || !control) return static_cast<int>(cudaErrorInvalidValue);
  BeginLaunch();
  k_start_draft<<<draft->rows, 1024, 0, static_cast<cudaStream_t>(stream)>>>(*draft, static_cast<const i64*>(control));
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_start_draft), Qwen4PlaneStartDraftFn>::value,
              "qwen4_plane_start_draft must match Qwen4PlaneStartDraftFn");

namespace {
__global__ void k_store_int32(int32_t* destination, int32_t value) { *destination = value; }
}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_store_int32(void* stream, void* destination, int32_t value) {
  if (!destination) return static_cast<int>(cudaErrorInvalidValue);
  BeginLaunch();
  k_store_int32<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<int32_t*>(destination), value);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_store_int32), Qwen4PlaneStoreInt32Fn>::value,
              "qwen4_plane_store_int32 must match Qwen4PlaneStoreInt32Fn");

namespace {
struct StoredWords {
  int32_t values[QWEN4_PLANE_MAX_STORE_WORDS];
};
__global__ void k_store_words(int32_t* destination, StoredWords words, int count) {
  if (static_cast<int>(threadIdx.x) < count) destination[threadIdx.x] = words.values[threadIdx.x];
}
}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_store_words(void* stream, void* destination, const int32_t* values, int count) {
  if (!destination || !values || count < 1 || count > QWEN4_PLANE_MAX_STORE_WORDS) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  StoredWords words{};
  for (int i = 0; i < count; ++i) words.values[i] = values[i];
  BeginLaunch();
  k_store_words<<<1, QWEN4_PLANE_MAX_STORE_WORDS, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<int32_t*>(destination),
                                                                                          words, count);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_store_words), Qwen4PlaneStoreWordsFn>::value,
              "qwen4_plane_store_words must match Qwen4PlaneStoreWordsFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_submit(void* stream) {
  const cudaError_t query = cudaStreamQuery(static_cast<cudaStream_t>(stream));
  if (query != cudaErrorNotReady) return static_cast<int>(query);
  static_cast<void>(cudaGetLastError());
  return 0;
}
static_assert(std::is_same<decltype(&qwen4_plane_submit), Qwen4PlaneSubmitFn>::value,
              "qwen4_plane_submit must match Qwen4PlaneSubmitFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_dflash_select(
    void* stream, const void* candidates, const void* scores,
    void* control, int drafts, int top_k) {
  return qwen4_plane_dflash_select_req(stream, candidates, scores, control, drafts, top_k, 0);
}
static_assert(std::is_same<decltype(&qwen4_plane_dflash_select), Qwen4PlaneDflashSelectFn>::value,
              "qwen4_plane_dflash_select must match Qwen4PlaneDflashSelectFn");

namespace {

constexpr int kPlaneReplayThreads = 256;
constexpr int kPlaneReplayRows = QWEN4_PLANE_REPLAY_ROWS_PER_BLOCK;
constexpr int kPlaneMaxReplayTransitions = QWEN4_PLANE_MAX_REPLAY_TRANSITIONS;
constexpr int kPlaneMaxReplayKeyWidth = QWEN4_PLANE_MAX_REPLAY_KEY_WIDTH;
static_assert(kPlaneMaxReplayKeyWidth % 4 == 0, "k_replay_gdn loads float4 along the key width");
constexpr int kPlaneGenericBlocksPerDesc = 128;

__global__ void __launch_bounds__(kPlaneReplayThreads) k_replay_gdn(
    const Qwen4StateReplayDesc* __restrict__ descs, int kept_override) {
  __shared__ float key_tile[kPlaneMaxReplayTransitions * kPlaneMaxReplayKeyWidth];
  __shared__ float delta_tile[kPlaneMaxReplayTransitions * kPlaneReplayRows];
  __shared__ float decay_tile[kPlaneMaxReplayTransitions];

  const Qwen4StateReplayDesc d = descs[blockIdx.y];
  const int value_width = static_cast<int>(d.state_width);
  const int key_width = static_cast<int>(d.key_width);
  const int heads = static_cast<int>(d.channel_count);
  const int key_heads = static_cast<int>(d.key_head_count);
  const int kept = kept_override > 0 ? kept_override : static_cast<int>(d.kept_count);
  const int chunks = QWEN4_PLANE_REPLAY_BLOCKS_PER_HEAD(value_width);
  const int head = blockIdx.x / chunks;
  if (head >= heads) return;
  const int first_row = (blockIdx.x - head * chunks) * kPlaneReplayRows;
  const int key_head = head / (heads / key_heads);

  for (int i = threadIdx.x; i < kept * key_width; i += blockDim.x) {
    const int t = i / key_width;
    const int k = i - t * key_width;
    key_tile[t * key_width + k] =
        d.key[(static_cast<size_t>(t) * key_heads + key_head) * key_width + k];
  }
  for (int i = threadIdx.x; i < kept * kPlaneReplayRows; i += blockDim.x) {
    const int t = i / kPlaneReplayRows;
    const int r = i - t * kPlaneReplayRows;
    const int v = first_row + r;
    delta_tile[i] = v < value_width
                        ? d.delta[(static_cast<size_t>(t) * heads + head) * value_width + v]
                        : 0.0f;
  }
  if (static_cast<int>(threadIdx.x) < kept) {
    decay_tile[threadIdx.x] = d.decay[static_cast<size_t>(threadIdx.x) * heads + head];
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const auto* source = static_cast<const float*>(d.source_state);
  auto* destination = static_cast<float*>(d.destination_state);
  for (int r = warp; r < kPlaneReplayRows; r += kPlaneReplayThreads / 32) {
    const int v = first_row + r;
    if (v >= value_width) break;
    const size_t row = (static_cast<size_t>(head) * value_width + v) * key_width;
    for (int k = lane * 4; k < key_width; k += 128) {
      float4 s = *reinterpret_cast<const float4*>(source + row + k);
      for (int t = 0; t < kept; ++t) {
        const float decay = decay_tile[t];
        const float delta = delta_tile[t * kPlaneReplayRows + r];
        const float* key = key_tile + t * key_width + k;
        s.x = __fmaf_rn(key[0], delta, __fmul_rn(s.x, decay));
        s.y = __fmaf_rn(key[1], delta, __fmul_rn(s.y, decay));
        s.z = __fmaf_rn(key[2], delta, __fmul_rn(s.z, decay));
        s.w = __fmaf_rn(key[3], delta, __fmul_rn(s.w, decay));
      }
      *reinterpret_cast<float4*>(destination + row + k) = s;
    }
  }
}

__global__ void k_replay_generic(const Qwen4StateReplayDesc* __restrict__ descs, int kept_override) {
  const Qwen4StateReplayDesc descriptor = descs[blockIdx.y];
  const uint32_t kept_count = kept_override > 0 ? static_cast<uint32_t>(kept_override) : descriptor.kept_count;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (descriptor.kind == 4) {
    const int32_t old_key_length = descriptor.source_lengths[0];
    const int32_t old_buffer_length = descriptor.source_lengths[1];
    const uint64_t new_block_count =
        (static_cast<uint64_t>(old_buffer_length) + kept_count) / descriptor.compress_ratio;
    const uint64_t new_buffer_length =
        (static_cast<uint64_t>(old_buffer_length) + kept_count) % descriptor.compress_ratio;
    for (uint64_t index = start; index < descriptor.aux_capacity * descriptor.state_width; index += stride) {
      const uint64_t entry = index / descriptor.state_width;
      const uint64_t component = index % descriptor.state_width;
      uint64_t source_index = index;
      const void* source = descriptor.source_aux_state;
      if (entry < new_buffer_length) {
        const uint64_t virtual_position = new_block_count * descriptor.compress_ratio + entry;
        const bool from_old_buffer = virtual_position < static_cast<uint64_t>(old_buffer_length);
        source_index =
            (from_old_buffer ? virtual_position : virtual_position - old_buffer_length) *
                descriptor.state_width +
            component;
        source = from_old_buffer ? descriptor.source_aux_state : descriptor.value;
      }
      if (descriptor.element_size == 2) {
        static_cast<uint16_t*>(descriptor.destination_aux_state)[index] =
            static_cast<const uint16_t*>(source)[source_index];
      } else {
        static_cast<uint32_t*>(descriptor.destination_aux_state)[index] =
            static_cast<const uint32_t*>(source)[source_index];
      }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      descriptor.destination_lengths[0] = old_key_length + static_cast<int32_t>(new_block_count);
      descriptor.destination_lengths[1] = static_cast<int32_t>(new_buffer_length);
    }
    return;
  }

  if (descriptor.kind == 1) {
    const uint64_t channel_count = descriptor.channel_count;
    const uint64_t state_width = descriptor.state_width;
    const bool history_first = descriptor.layout == QWEN4_PLANE_CONV_STATE_HISTORY_FIRST;
    const uint64_t state_elements = channel_count * state_width;
    for (uint64_t state_index = start; state_index < state_elements; state_index += stride) {
      // state_index is the offset of the element in the physical state, which keeps (channel, position) at
      // channel * state_width + position channel-first and at position * channel_count + channel history-first. The new
      // state at `position` is the old state (or, past its end, the update) `kept_count` positions later; the update
      // [capacity, channel_count] has the same layout whatever the state has.
      const uint64_t channel = history_first ? state_index % channel_count : state_index / state_width;
      const uint64_t position = history_first ? state_index / channel_count : state_index % state_width;
      const uint64_t shifted_position = position + kept_count;
      const bool from_state = shifted_position < state_width;
      uint64_t source_index;
      if (!from_state) {
        source_index = (shifted_position - state_width) * channel_count + channel;
      } else if (history_first) {
        source_index = shifted_position * channel_count + channel;
      } else {
        source_index = channel * state_width + shifted_position;
      }
      if (descriptor.element_size == 2) {
        const auto* source = from_state ? static_cast<const uint16_t*>(descriptor.source_state)
                                        : static_cast<const uint16_t*>(descriptor.value);
        static_cast<uint16_t*>(descriptor.destination_state)[state_index] = source[source_index];
      } else if (descriptor.element_size == 4) {
        const auto* source = from_state ? static_cast<const uint32_t*>(descriptor.source_state)
                                        : static_cast<const uint32_t*>(descriptor.value);
        static_cast<uint32_t*>(descriptor.destination_state)[state_index] = source[source_index];
      }
    }
  }
}

struct BatchedReplayParams {
  const Qwen4StateReplayDesc* descs[QWEN4_PLANE_MAX_PREP_BATCH];
  int kept[QWEN4_PLANE_MAX_PREP_BATCH];
};

__device__ __forceinline__ Qwen4StateReplayDesc LoadReplayDescReadOnly(const Qwen4StateReplayDesc* ptr) {
  Qwen4StateReplayDesc d;
  static_assert(sizeof(Qwen4StateReplayDesc) % sizeof(uint2) == 0,
                "Qwen4StateReplayDesc must be 8-byte divisible");
  const auto* src = reinterpret_cast<const uint2*>(ptr);
  auto* dst = reinterpret_cast<uint2*>(&d);
#pragma unroll
  for (size_t i = 0; i < sizeof(Qwen4StateReplayDesc) / sizeof(uint2); ++i) {
    dst[i] = __ldg(src + i);
  }
  return d;
}

__global__ void __launch_bounds__(kPlaneReplayThreads) k_replay_gdn_batched(
    BatchedReplayParams batch_params, int generic_offset) {
  (void)generic_offset;
  __shared__ float key_tile[kPlaneMaxReplayTransitions * kPlaneMaxReplayKeyWidth];
  __shared__ float delta_tile[kPlaneMaxReplayTransitions * kPlaneReplayRows];
  __shared__ float decay_tile[kPlaneMaxReplayTransitions];

  const int slot = static_cast<int>(blockIdx.z);
  const Qwen4StateReplayDesc d = LoadReplayDescReadOnly(batch_params.descs[slot] + blockIdx.y);
  const int value_width = static_cast<int>(d.state_width);
  const int key_width = static_cast<int>(d.key_width);
  const int heads = static_cast<int>(d.channel_count);
  const int key_heads = static_cast<int>(d.key_head_count);
  const int kept = batch_params.kept[slot];
  const int chunks = QWEN4_PLANE_REPLAY_BLOCKS_PER_HEAD(value_width);
  const int head = blockIdx.x / chunks;
  if (head >= heads) return;
  const int first_row = (blockIdx.x - head * chunks) * kPlaneReplayRows;
  const int key_head = head / (heads / key_heads);

  for (int i = threadIdx.x; i < kept * key_width; i += blockDim.x) {
    const int t = i / key_width;
    const int k = i - t * key_width;
    key_tile[t * key_width + k] =
        __ldg(&d.key[(static_cast<size_t>(t) * key_heads + key_head) * key_width + k]);
  }
  for (int i = threadIdx.x; i < kept * kPlaneReplayRows; i += blockDim.x) {
    const int t = i / kPlaneReplayRows;
    const int r = i - t * kPlaneReplayRows;
    const int v = first_row + r;
    delta_tile[i] = v < value_width
                        ? __ldg(&d.delta[(static_cast<size_t>(t) * heads + head) * value_width + v])
                        : 0.0f;
  }
  if (static_cast<int>(threadIdx.x) < kept) {
    decay_tile[threadIdx.x] = __ldg(&d.decay[static_cast<size_t>(threadIdx.x) * heads + head]);
  }
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const auto* __restrict__ source = static_cast<const float*>(d.source_state);
  auto* __restrict__ destination = static_cast<float*>(d.destination_state);
  for (int r = warp; r < kPlaneReplayRows; r += kPlaneReplayThreads / 32) {
    const int v = first_row + r;
    if (v >= value_width) break;
    const size_t row = (static_cast<size_t>(head) * value_width + v) * key_width;
    for (int k = lane * 4; k < key_width; k += 128) {
      float4 s = __ldg(reinterpret_cast<const float4*>(source + row + k));
      for (int t = 0; t < kept; ++t) {
        const float decay = decay_tile[t];
        const float delta = delta_tile[t * kPlaneReplayRows + r];
        const float* key = key_tile + t * key_width + k;
        s.x = __fmaf_rn(key[0], delta, __fmul_rn(s.x, decay));
        s.y = __fmaf_rn(key[1], delta, __fmul_rn(s.y, decay));
        s.z = __fmaf_rn(key[2], delta, __fmul_rn(s.z, decay));
        s.w = __fmaf_rn(key[3], delta, __fmul_rn(s.w, decay));
      }
      *reinterpret_cast<float4*>(destination + row + k) = s;
    }
  }
}

__global__ void __launch_bounds__(kPlaneReplayThreads) k_replay_generic_batched(
    BatchedReplayParams batch_params, int fast_count) {
  const int slot = static_cast<int>(blockIdx.z);
  const Qwen4StateReplayDesc descriptor =
      LoadReplayDescReadOnly(batch_params.descs[slot] + fast_count + blockIdx.y);
  const uint32_t kept_count = static_cast<uint32_t>(batch_params.kept[slot]);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t start = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (descriptor.kind == 4) {
    const int32_t old_key_length = __ldg(&descriptor.source_lengths[0]);
    const int32_t old_buffer_length = __ldg(&descriptor.source_lengths[1]);
    const uint64_t new_block_count =
        (static_cast<uint64_t>(old_buffer_length) + kept_count) / descriptor.compress_ratio;
    const uint64_t new_buffer_length =
        (static_cast<uint64_t>(old_buffer_length) + kept_count) % descriptor.compress_ratio;
    for (uint64_t index = start; index < descriptor.aux_capacity * descriptor.state_width; index += stride) {
      const uint64_t entry = index / descriptor.state_width;
      const uint64_t component = index % descriptor.state_width;
      uint64_t source_index = index;
      const void* source = descriptor.source_aux_state;
      if (entry < new_buffer_length) {
        const uint64_t virtual_position = new_block_count * descriptor.compress_ratio + entry;
        const bool from_old_buffer = virtual_position < static_cast<uint64_t>(old_buffer_length);
        source_index =
            (from_old_buffer ? virtual_position : virtual_position - old_buffer_length) *
                descriptor.state_width +
            component;
        source = from_old_buffer ? descriptor.source_aux_state : descriptor.value;
      }
      if (descriptor.element_size == 2) {
        static_cast<uint16_t*>(descriptor.destination_aux_state)[index] =
            __ldg(&static_cast<const uint16_t*>(source)[source_index]);
      } else {
        static_cast<uint32_t*>(descriptor.destination_aux_state)[index] =
            __ldg(&static_cast<const uint32_t*>(source)[source_index]);
      }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      descriptor.destination_lengths[0] = old_key_length + static_cast<int32_t>(new_block_count);
      descriptor.destination_lengths[1] = static_cast<int32_t>(new_buffer_length);
    }
    return;
  }

  if (descriptor.kind == 1) {
    const uint64_t channel_count = descriptor.channel_count;
    const uint64_t state_width = descriptor.state_width;
    const bool history_first = descriptor.layout == QWEN4_PLANE_CONV_STATE_HISTORY_FIRST;
    const uint64_t state_elements = channel_count * state_width;
    for (uint64_t state_index = start; state_index < state_elements; state_index += stride) {
      const uint64_t channel = history_first ? state_index % channel_count : state_index / state_width;
      const uint64_t position = history_first ? state_index / channel_count : state_index % state_width;
      const uint64_t shifted_position = position + kept_count;
      const bool from_state = shifted_position < state_width;
      uint64_t source_index;
      if (!from_state) {
        source_index = (shifted_position - state_width) * channel_count + channel;
      } else if (history_first) {
        source_index = shifted_position * channel_count + channel;
      } else {
        source_index = channel * state_width + shifted_position;
      }
      if (descriptor.element_size == 2) {
        const auto* source = from_state ? static_cast<const uint16_t*>(descriptor.source_state)
                                        : static_cast<const uint16_t*>(descriptor.value);
        static_cast<uint16_t*>(descriptor.destination_state)[state_index] = __ldg(&source[source_index]);
      } else if (descriptor.element_size == 4) {
        const auto* source = from_state ? static_cast<const uint32_t*>(descriptor.source_state)
                                        : static_cast<const uint32_t*>(descriptor.value);
        static_cast<uint32_t*>(descriptor.destination_state)[state_index] = __ldg(&source[source_index]);
      }
    }
  }
}

}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_replay_state_updates(
    void* stream, const void* descs, int fast_count, int generic_count,
    int fast_blocks_per_descriptor, int kept_count) {
  // Counts and block budgets that would skip a launch without a word leave the destination bank stale: they are refused.
  if (!descs || kept_count < 1 || kept_count > kPlaneMaxReplayTransitions || fast_count < 0 || generic_count < 0 ||
      (fast_count > 0 && fast_blocks_per_descriptor < 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const auto* typed = static_cast<const Qwen4StateReplayDesc*>(descs);
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  BeginLaunch();
  if (fast_count > 0) {
    const dim3 grid(static_cast<unsigned>(fast_blocks_per_descriptor), static_cast<unsigned>(fast_count));
    k_replay_gdn<<<grid, kPlaneReplayThreads, 0, cu_stream>>>(typed, kept_count);
    if (const int status = LaunchStatus()) return status;
  }
  if (generic_count > 0) {
    const dim3 grid(kPlaneGenericBlocksPerDesc, static_cast<unsigned>(generic_count));
    k_replay_generic<<<grid, kPlaneReplayThreads, 0, cu_stream>>>(typed + fast_count, kept_count);
    if (const int status = LaunchStatus()) return status;
  }
  return 0;
}
static_assert(std::is_same<decltype(&qwen4_plane_replay_state_updates), Qwen4PlaneReplayStateUpdatesFn>::value,
              "qwen4_plane_replay_state_updates must match Qwen4PlaneReplayStateUpdatesFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_replay_state_updates_batched(
    void* stream, const void* const* descs_per_slot, const int* kept_per_slot, int slot_count,
    int fast_count, int generic_count, int fast_blocks_per_descriptor) {
  if (!descs_per_slot || !kept_per_slot || slot_count < 1 || slot_count > QWEN4_PLANE_MAX_PREP_BATCH ||
      fast_count < 0 || generic_count < 0 || (fast_count > 0 && fast_blocks_per_descriptor < 1)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  BatchedReplayParams params{};
  for (int s = 0; s < slot_count; ++s) {
    if (!descs_per_slot[s] || kept_per_slot[s] < 1 || kept_per_slot[s] > kPlaneMaxReplayTransitions) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    params.descs[s] = static_cast<const Qwen4StateReplayDesc*>(descs_per_slot[s]);
    params.kept[s] = kept_per_slot[s];
  }
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  BeginLaunch();
  if (fast_count > 0) {
    const dim3 grid(static_cast<unsigned>(fast_blocks_per_descriptor), static_cast<unsigned>(fast_count),
                    static_cast<unsigned>(slot_count));
    k_replay_gdn_batched<<<grid, kPlaneReplayThreads, 0, cu_stream>>>(params, 0);
    if (const int status = LaunchStatus()) return status;
  }
  if (generic_count > 0) {
    constexpr unsigned kPlaneGenericBatchedBlocksPerDesc = 16;
    const dim3 grid(kPlaneGenericBatchedBlocksPerDesc, static_cast<unsigned>(generic_count),
                    static_cast<unsigned>(slot_count));
    k_replay_generic_batched<<<grid, kPlaneReplayThreads, 0, cu_stream>>>(params, fast_count);
    if (const int status = LaunchStatus()) return status;
  }
  return 0;
}
static_assert(
    std::is_same<decltype(&qwen4_plane_replay_state_updates_batched), Qwen4PlaneReplayStateUpdatesBatchedFn>::value,
    "qwen4_plane_replay_state_updates_batched must match Qwen4PlaneReplayStateUpdatesBatchedFn");

// ---------------------------------------------------------------------------------------------------------------------
// Speculative-tree commit
// ---------------------------------------------------------------------------------------------------------------------
namespace {

struct TreePathParams {
  int32_t rows[QWEN4_PLANE_MAX_TREE_ROWS];
  int32_t kept;
  int64_t row_offset;
};

// One thread block per (descriptor, row set): moves row path[i] to row i for i = 1 .. kept - 1 in ascending order. Rows
// of a path increase, so no copy reads a row an earlier copy wrote.
__global__ void k_tree_gather_rows(const Qwen4TreeRowsDesc* __restrict__ descs, TreePathParams path) {
  const Qwen4TreeRowsDesc descriptor = descs[blockIdx.x];
  if (blockIdx.y >= descriptor.set_count) return;
  unsigned char* set_base = static_cast<unsigned char*>(descriptor.base) + blockIdx.y * descriptor.set_stride;
  const int64_t offset = descriptor.positional ? path.row_offset : 0;
  const uint64_t words = descriptor.row_bytes / 4;
  for (int i = 1; i < path.kept; ++i) {
    const int source_row = path.rows[i];
    if (source_row != i) {
      const uint32_t* source = reinterpret_cast<const uint32_t*>(set_base + static_cast<uint64_t>(offset + source_row) *
                                                                                descriptor.row_stride);
      uint32_t* destination =
          reinterpret_cast<uint32_t*>(set_base + static_cast<uint64_t>(offset + i) * descriptor.row_stride);
      for (uint64_t w = threadIdx.x; w < words; w += blockDim.x) destination[w] = source[w];
    }
    __syncthreads();
  }
}

// One thread block of 128 threads (one per channel) per (descriptor, closed block): the arithmetic of the target
// indexer's QsaUpdateStateKernel (float mean, RMSNorm with a 128-thread tree reduction, leading split-half rotary at
// the block start).
__global__ void __launch_bounds__(128) k_tree_pool_index_keys(const Qwen4TreePoolDesc* __restrict__ descs, int kept) {
  const Qwen4TreePoolDesc d = descs[blockIdx.x];
  __shared__ float s_reduce[128];
  __shared__ float s_pooled[128];
  const int c = threadIdx.x;
  const int committed = d.lengths[0];
  const int buffered = d.lengths[1];
  const int k = blockIdx.y;
  if (k >= (buffered + kept) / 4 || committed + k >= d.state_capacity) return;
  float sum = 0.0f;
  for (int t = 0; t < 4; ++t) {
    const int v = k * 4 + t;
    sum += v < buffered ? d.buffer[v * 128 + c] : d.raw_keys[(v - buffered) * 128 + c];
  }
  const float p = sum / 4.0f;
  s_reduce[c] = p * p;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (c < stride) s_reduce[c] += s_reduce[c + stride];
    __syncthreads();
  }
  const float inverse_rms = rsqrtf(s_reduce[0] / 128.0f + d.epsilon);
  s_pooled[c] = p * inverse_rms * d.knorm[c];
  __syncthreads();
  const int entry = committed + k;
  const size_t row = static_cast<size_t>(entry) * 4 * d.width;
  float result = s_pooled[c];
  if (c < d.width) {
    const int half = d.width / 2;
    const float paired = c < half ? -s_pooled[c + half] : s_pooled[c - half];
    result = s_pooled[c] * d.cos[row + c] + paired * d.sin[row + c];
  }
  d.index_key[static_cast<size_t>(entry) * 128 + c] = result;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Tree drafts without the host
// ---------------------------------------------------------------------------------------------------------------------
namespace {

// A block per row, as for k_start_draft; every block walks the tree.
__global__ void __launch_bounds__(1024) k_walk_tree(Qwen4TreeRows rows, const Qwen4TreeRows* device_rows,
                                                    const i64* next_tokens, Qwen4DraftStart draft, i64* pending) {
  __shared__ Qwen4TreeRows s_rows;
  __shared__ i64 s_next[QWEN4_PLANE_MAX_PREP_ROWS];
  __shared__ int s_path[QWEN4_PLANE_MAX_PREP_ROWS];
  __shared__ int s_committed;
  __shared__ i64 s_token;
  const DraftStartBlock block(draft);
  const int tid = threadIdx.x;
  if (tid < kTreeRowsWords) {
    reinterpret_cast<int32_t*>(&s_rows)[tid] = device_rows != nullptr
                                                   ? reinterpret_cast<const int32_t*>(device_rows)[tid]
                                                   : reinterpret_cast<const int32_t*>(&rows)[tid];
  }
  if (tid < draft.rows) s_next[tid] = next_tokens[tid];
  __syncthreads();
  if (tid == 0) {
    int row = 0, committed = 1;
    s_path[0] = 0;
    // The children of a row come after it.
    for (int child = 1; child <= s_rows.nodes; ++child) {
      if (s_rows.parents[child] == row && s_rows.tokens[child] == s_next[row]) {
        row = child;
        s_path[committed++] = child;
      }
    }
    s_committed = committed;
    s_token = s_next[row];
    if (blockIdx.x == 0) {
      pending[0] = s_token;
      pending[1] = committed;
    }
  }
  __syncthreads();
  const int committed = s_committed;
  if (blockIdx.x == 0 && draft.kv_rows != nullptr && tid < draft.rows) {
    draft.kv_rows[tid] = tid < committed ? s_path[tid] : tid;
  }
  block.Finish(draft, committed, blockIdx.x < static_cast<unsigned>(committed) ? s_path[blockIdx.x] : 0, s_token);
}

constexpr int kTreeMaxDepth = QWEN4_PLANE_MAX_TREE_DRAFTS;
constexpr int kTreeMaxNodes = kTreeMaxDepth * kTreeMaxDepth;
constexpr int kTreeMaxTopK = QWEN4_PLANE_MAX_TREE_TOP_K;
constexpr int kBuildTreeThreads = kTreeMaxDepth * 32;  // a warp per node of the previous depth, a lane per successor
static_assert(kTreeMaxTopK == 32 && kBuildTreeThreads >= kTreeRowsWords && kBuildTreeThreads >= kTreeMaxNodes,
              "a lane per candidate, a thread per word and per node");

struct TreeBuildState {
  float edges[kTreeMaxDepth * kTreeMaxTopK * kTreeMaxTopK];
  int32_t candidates[kTreeMaxDepth * kTreeMaxTopK];
  uint32_t twins[kTreeMaxDepth * kTreeMaxTopK];  // the other candidates of the depth with the same token
  float noise[kTreeMaxDepth * kTreeMaxTopK];
  // The nodes by depth and then by score; 0 is the root.
  int32_t token[1 + kTreeMaxNodes], parent[1 + kTreeMaxNodes], depth[1 + kTreeMaxNodes], candidate[1 + kTreeMaxNodes];
  float path_score[1 + kTreeMaxNodes];  // of the path at the temperature of the build
  float log_prob[1 + kTreeMaxNodes];    // of the path at temperature 1
  int row[1 + kTreeMaxNodes];
  uint32_t alive[kTreeMaxDepth];         // the successors that are left, per warp
  float alive_score[kBuildTreeThreads];  // theirs, in the order of the threads
  // The best nodes so far with the depth bonus: one copy is read while the next one is written.
  struct {
    float score[kTreeMaxDepth];
    int node[kTreeMaxDepth];
  } best[2];
  float probability[kTreeMaxDepth], weight[kTreeMaxDepth];
  int keep;
  int32_t anchor;
  Qwen4TreeRows rows;
};

__device__ __forceinline__ float WarpMax(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  return value;
}

__device__ __forceinline__ float WarpSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

// The scores among `count` that come before entry `index`: higher ones, and equal ones with a lower index.
__device__ __forceinline__ int ScoreRank(const float* scores, int count, int index) {
  const float score = scores[index];
  int rank = 0;
  for (int other = 0; other < count; ++other) {
    rank += scores[other] > score || (scores[other] == score && other < index);
  }
  return rank;
}

// BuildUbTreeProposal, BestUbTreeBudget and TrimUbTreeProposal (block_drafter.cpp) in one block. A depth takes the best
// `width` successors of the nodes that the previous depth took.
__global__ void __launch_bounds__(kBuildTreeThreads) k_build_tree(Qwen4TreeBuild build, const int32_t* candidates,
                                                                  const float* scores, const i64* pending,
                                                                  i64 sequence, Qwen4TreeRows* device_rows,
                                                                  Qwen4TreeRows* host_rows) {
  __shared__ TreeBuildState s;
  const int tid = threadIdx.x;
  const int slot = tid >> 5;
  const int lane = tid & 31;
  const int top_k = build.top_k;
  const int width = min(build.width, top_k);
  const int cells = build.depth * top_k * top_k;
  if (tid < kTreeRowsWords) reinterpret_cast<int32_t*>(&s.rows)[tid] = 0;
  for (int i = tid; i < cells; i += kBuildTreeThreads) s.edges[i] = scores[i];
  if (slot < build.depth) {
    const int32_t token = lane < top_k ? candidates[slot * top_k + lane] : -1;
    uint32_t twins = 0;
#pragma unroll
    for (int other = 0; other < 32; ++other) {
      if (__shfl_sync(0xffffffffu, token, other) == token && other != lane && other < top_k) twins |= 1u << other;
    }
    if (lane < top_k) {
      s.candidates[slot * top_k + lane] = token;
      s.twins[slot * top_k + lane] = twins;
      s.noise[slot * top_k + lane] =
          build.noise_scale != 0.0f
              ? build.noise_scale * Qwen4GumbelNoise(Qwen4PositionNoiseKey(build.noise_key, build.root_position + pending[1] + slot + 1), token)
              : 0.0f;
    }
  }
  if (tid == 0) {
    s.anchor = static_cast<int32_t>(pending[0]);
    s.candidate[0] = 0;
    s.path_score[0] = s.log_prob[0] = 0.0f;
    s.row[0] = 0;
  }
  __syncthreads();
  const float scale = build.temperature > 0.0f ? 1.0f / build.temperature : 1.0f;
  const bool scaled = scale != 1.0f;
  int count = 0;                // nodes without the root
  int first = 0, frontier = 1;  // the nodes of the previous depth
  int selected = 0;             // entries of the current list of the best nodes
  int current = 0;
  float threshold = -INFINITY;  // a node below it can neither be selected nor have a selected descendant
  float previous_bonus = 0.0f;
  for (int depth = 1; depth <= build.depth; ++depth) {
    const float bonus = build.depth_bonus * static_cast<float>(depth);
    const int node = first + slot;
    const int offset = (depth - 1) * top_k;
    float value = -INFINITY, log_prob = 0.0f;
    if (slot < frontier && s.path_score[node] + previous_bonus >= threshold) {
      float edge = lane < top_k ? s.edges[(offset + s.candidate[node]) * top_k + lane] : -INFINITY;
      if (!(edge > -0.5f * FLT_MAX && edge <= FLT_MAX)) edge = -INFINITY;
      if (build.noise_scale != 0.0f && lane < top_k) edge = edge * build.edge_scale + s.noise[offset + lane];
      const float top = WarpMax(edge);
      if (top > -INFINITY) {
        const float relative = edge - top;
        const float step = relative * scale - logf(WarpSum(expf(relative * scale)));
        value = s.path_score[node] + step;
        log_prob = s.log_prob[node] + (scaled ? relative - logf(WarpSum(expf(relative))) : step);
        if (value + bonus < threshold) value = -INFINITY;
        // Of the siblings with the same token, only the best one is a draft.
        const uint32_t twins = lane < top_k ? s.twins[offset + lane] : 0u;
        if (__any_sync(0xffffffffu, twins != 0u)) {
          bool redundant = false;
          for (int other = 0; other < 32; ++other) {
            const float other_value = __shfl_sync(0xffffffffu, value, other);
            const bool better = other_value > value || (other_value == value && other < lane);
            redundant |= better && ((twins >> other) & 1u) != 0u;
          }
          if (redundant) value = -INFINITY;
        }
      }
    }
    const bool alive = value > -INFINITY;
    const uint32_t mask = __ballot_sync(0xffffffffu, alive);
    if (lane == 0) s.alive[slot] = mask;
    __syncthreads();
    int before = 0, total = 0;
#pragma unroll
    for (int warp = 0; warp < kTreeMaxDepth; ++warp) {
      const int left = __popc(s.alive[warp]);
      if (warp < slot) before += left;
      total += left;
    }
    if (total == 0) break;
    const int index = before + __popc(mask & ((1u << lane) - 1u));
    if (alive) s.alive_score[index] = value;
    __syncthreads();
    const int picked = min(total, width);
    const int rank = alive ? ScoreRank(s.alive_score, total, index) : total;
    if (rank < picked) {
      const int id = count + 1 + rank;
      s.token[id] = s.candidates[offset + lane];
      s.parent[id] = node;
      s.depth[id] = depth;
      s.candidate[id] = lane;
      s.path_score[id] = value;
      s.log_prob[id] = log_prob;
    }
    __syncthreads();
    // Merges the new nodes into the list of the best ones.
    const auto& list = s.best[current];
    auto& next = s.best[current ^ 1];
    const int entries = selected + picked;
    if (tid < entries) {
      const auto score_of = [&](int entry) {
        return entry < selected ? list.score[entry] : s.path_score[count + 1 + entry - selected] + bonus;
      };
      const float score = score_of(tid);
      int position = 0;
      for (int other = 0; other < entries; ++other) {
        const float other_score = score_of(other);
        position += other_score > score || (other_score == score && other < tid);
      }
      if (position < build.budget) {
        next.score[position] = score;
        next.node[position] = tid < selected ? list.node[tid] : count + 1 + tid - selected;
      }
    }
    __syncthreads();
    current ^= 1;
    selected = min(entries, build.budget);
    if (selected == build.budget) threshold = s.best[current].score[selected - 1];
    first = count + 1;
    frontier = picked;
    count += picked;
    previous_bonus = bonus;
  }

  // The best nodes are a subtree, and so are the best of them: no node ranks before its parent.
  const int* by_rank = s.best[current].node;
  if (build.row_cost >= 0.0f && tid < selected) {
    s.probability[tid] = expf(s.log_prob[by_rank[tid]]);
    s.weight[tid] = 1.0f / (1.0f + build.row_cost * static_cast<float>(tid + 1));
  }
  __syncthreads();
  if (tid == 0) {
    int keep = selected;
    if (build.row_cost >= 0.0f) {
      int best = 0;
      float expected = 1.0f, best_rate = 0.0f;
      for (int n = 1; n <= selected; ++n) {
        expected += s.probability[n - 1];
        const float rate = expected * s.weight[n - 1];
        if (rate > best_rate) {
          best_rate = rate;
          best = n;
        }
      }
      keep = min(selected, max(best, build.floor_rows - 1));
    }
    s.keep = keep;
  }
  __syncthreads();
  const int keep = s.keep;
  int row = 0;
  if (tid < keep) {  // the rows follow the order of the nodes
    const int node = by_rank[tid];
    row = 1;
    for (int other = 0; other < keep; ++other) row += by_rank[other] < node;
    s.row[node] = row;
  }
  __syncthreads();
  if (row > 0) {
    const int node = by_rank[tid];
    s.rows.tokens[row] = s.token[node];
    s.rows.parents[row] = s.row[s.parent[node]];
    s.rows.depths[row] = s.depth[node];
  }
  if (tid < build.rows && (tid == 0 || tid > keep)) {
    s.rows.tokens[tid] = s.anchor;
    s.rows.parents[tid] = tid == 0 ? -1 : 0;
    s.rows.depths[tid] = tid == 0 ? 0 : 1;
  }
  if (tid == 0) {
    const int active_rows = max(keep + 1, 2);
    s.rows.sequence = sequence;
    s.rows.nodes = keep;
    s.rows.active_rows = build.row_cost >= 0.0f && active_rows < build.rows ? active_rows : 0;
  }
  __syncthreads();
  if (tid < kTreeRowsWords) {
    const int32_t word = reinterpret_cast<const int32_t*>(&s.rows)[tid];
    reinterpret_cast<int32_t*>(device_rows)[tid] = word;
    reinterpret_cast<int32_t*>(host_rows)[tid] = word;
  }
}

}  // namespace

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_walk_tree(void* stream, const Qwen4TreeRows* rows,
                                                        const Qwen4TreeRows* device_rows, const void* next_tokens,
                                                        const Qwen4DraftStart* draft, int64_t* pending) {
  if ((rows == nullptr) == (device_rows == nullptr) || !next_tokens || !IsValidDraftStart(draft) || !pending ||
      (rows != nullptr && (rows->nodes < 0 || rows->nodes >= draft->rows))) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  BeginLaunch();
  k_walk_tree<<<draft->rows, 1024, 0, static_cast<cudaStream_t>(stream)>>>(
      rows != nullptr ? *rows : Qwen4TreeRows{}, device_rows, static_cast<const i64*>(next_tokens), *draft,
      reinterpret_cast<i64*>(pending));
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_walk_tree), Qwen4PlaneWalkTreeFn>::value,
              "qwen4_plane_walk_tree must match Qwen4PlaneWalkTreeFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_build_tree(void* stream, const Qwen4TreeBuild* build,
                                                         const void* candidates, const void* scores,
                                                         const int64_t* pending, int64_t sequence,
                                                         Qwen4TreeRows* device_rows, Qwen4TreeRows* host_rows) {
  if (!build || !candidates || !scores || !pending || !device_rows || !host_rows || build->depth < 1 ||
      build->depth > QWEN4_PLANE_MAX_TREE_DRAFTS || build->top_k < 1 || build->top_k > QWEN4_PLANE_MAX_TREE_TOP_K ||
      build->budget < 1 || build->budget > QWEN4_PLANE_MAX_TREE_DRAFTS || build->width < 1 ||
      build->width > build->budget || build->rows <= build->budget || build->rows > QWEN4_PLANE_MAX_PREP_ROWS ||
      !(build->depth_bonus <= 0.0f)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  BeginLaunch();
  k_build_tree<<<1, kBuildTreeThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      *build, static_cast<const int32_t*>(candidates), static_cast<const float*>(scores),
      reinterpret_cast<const i64*>(pending), sequence, device_rows, host_rows);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_build_tree), Qwen4PlaneBuildTreeFn>::value,
              "qwen4_plane_build_tree must match Qwen4PlaneBuildTreeFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_tree_gather_rows(void* stream, const void* descs, int count,
                                                               const int32_t* path, int kept, int64_t row_offset) {
  if (!descs || !path || count < 0 || kept < 1 || kept > QWEN4_PLANE_MAX_TREE_ROWS || row_offset < 0 || path[0] != 0)
    return static_cast<int>(cudaErrorInvalidValue);
  TreePathParams params{};
  for (int i = 0; i < kept; ++i) {
    if (i > 0 && path[i] <= path[i - 1]) return static_cast<int>(cudaErrorInvalidValue);
    params.rows[i] = path[i];
  }
  params.kept = kept;
  params.row_offset = row_offset;
  if (kept == 1 || count == 0) return 0;
  BeginLaunch();
  // Up to 4 row sets per descriptor (the QSA KV caches have 2 heads); a descriptor with more sets is refused by the
  // host.
  k_tree_gather_rows<<<dim3(static_cast<unsigned>(count), 4), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const Qwen4TreeRowsDesc*>(descs), params);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_tree_gather_rows), Qwen4PlaneTreeGatherRowsFn>::value,
              "qwen4_plane_tree_gather_rows must match Qwen4PlaneTreeGatherRowsFn");

extern "C" QWEN4_PLANE_EXPORT int qwen4_plane_tree_pool_index_keys(void* stream, const void* descs, int count,
                                                                   int kept) {
  if (!descs || count < 0 || kept < 1 || kept > QWEN4_PLANE_MAX_TREE_ROWS)
    return static_cast<int>(cudaErrorInvalidValue);
  if (count == 0) return 0;
  BeginLaunch();
  // At most (3 + kept) / 4 blocks close: three buffered tokens plus the path.
  k_tree_pool_index_keys<<<dim3(static_cast<unsigned>(count), static_cast<unsigned>((3 + kept) / 4)), 128, 0,
                           static_cast<cudaStream_t>(stream)>>>(static_cast<const Qwen4TreePoolDesc*>(descs), kept);
  return LaunchStatus();
}
static_assert(std::is_same<decltype(&qwen4_plane_tree_pool_index_keys), Qwen4PlaneTreePoolIndexKeysFn>::value,
              "qwen4_plane_tree_pool_index_keys must match Qwen4PlaneTreePoolIndexKeysFn");
