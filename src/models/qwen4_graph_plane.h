// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Host side of the Qwen3.8-Flash CUDA data plane (libqwen4_plane, see src/qwen4_plane): the dynamic loader, RAII device
// buffers and the host-registered PLE table. Everything that needs POSIX (dlopen, mmap) or a CUDA runtime lives behind the
// plane's C ABI, so this file compiles on every platform; on Windows the loader and the table report that the
// qwen4_graph model type is not supported there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../span.h"
#include "env_utils.h"
#include "qwen4_plane/qwen4_plane_abi.h"
#include "qwen4_replay_geometry.h"

#if defined(QWEN38_GRAPH_NO_POSIX) && !defined(QWEN4_GRAPH_NO_POSIX)
#define QWEN4_GRAPH_NO_POSIX
#endif

namespace Generators {

// Reads ORT_QWEN4_<suffix>, falling back to the legacy ORT_QWEN38_<suffix> name when unset/empty.
inline std::string GetQwen4Env(const char* suffix) {
  std::string primary = GetEnv((std::string("ORT_QWEN4_") + suffix).c_str());
  if (!primary.empty()) return primary;
  return GetEnv((std::string("ORT_QWEN38_") + suffix).c_str());
}

inline void GetQwen4Env(const char* suffix, bool& value) {
  const std::string primary_name = std::string("ORT_QWEN4_") + suffix;
  if (!GetEnv(primary_name.c_str()).empty()) {
    GetEnv(primary_name.c_str(), value);
    return;
  }
  const std::string legacy_name = std::string("ORT_QWEN38_") + suffix;
  GetEnv(legacy_name.c_str(), value);
}

inline bool HasQwen4Env(const char* suffix) { return !GetQwen4Env(suffix).empty(); }

// Resolves a POSIX-named shared library path (`libfoo.so` / `foo.so`) to an existing Windows `.dll` sibling
// (`libfoo.dll` or `foo.dll`) when present alongside `path`; otherwise returns `path` unchanged.
std::filesystem::path ResolveWindowsSharedLibraryPath(const std::filesystem::path& path);

// True in a Windows build: the host that translates a POSIX library name in a package to the `.dll` the package ships.
#if defined(_WIN32)
inline constexpr bool kQwen4WindowsHost = true;
#else
inline constexpr bool kQwen4WindowsHost = false;
#endif

// Resolves model.qwen4_graph.plane_library (`configured`, relative to `model_root`) to the standalone plane library to
// load, or to an empty path when the plane built into onnxruntime-genai-cuda is to be used: nothing is configured, or the
// configured library is not in the package. On a Windows host a configured `libfoo.so` / `foo.so` stands for the
// `libfoo.dll` / `foo.dll` the package ships, so that alias is looked up (ResolveWindowsSharedLibraryPath, the translation
// the loader applies) before the library is judged missing. The library, and the alias, must resolve inside `model_root`,
// symlinks included (std::runtime_error otherwise). `windows_host` is a parameter so that the decision of a Windows host
// can be tested on every platform; the model passes kQwen4WindowsHost.
std::filesystem::path ResolveQwen4PlaneLibraryPath(const std::filesystem::path& model_root,
                                                   const std::string& configured, bool windows_host);

#if !defined(QWEN4_GRAPH_NO_POSIX) && !defined(_WIN32)
// Opens the library built into onnxruntime-genai-cuda, named `library`, for the loader of an empty plane library path: the
// copy that is already loaded (normally by the CUDA execution provider) if there is one, otherwise `beside / library` (when
// `beside` is not empty), otherwise `library` through the search path of the dynamic loader. Returns the module, or null with
// `failures` naming each file that was tried and the loader's reason for it ("<file>: <reason>", joined by "; "), so that every
// reason is the one of its own file. A declaration of the loader's own steps so that a test can run them on a directory it
// controls, as with ResolveQwen4PlaneLibraryPath above.
void* OpenQwen4BuiltInPlaneModule(const char* library, const std::filesystem::path& beside, std::string& failures);
#endif

// A CPU embedding table that the plane gathers rows from (the model's embed_tokens, mapped from <embedding>.data).
struct Qwen4EmbeddingTable {
  const void* data{};  // device-addressable base of the table
  long long rows{};    // rows in the table: the model's vocabulary size
  int width{};         // elements per row: the model's hidden size
  bool int8{};         // per-row INT8 payload followed by one float scale per row; bfloat16 rows otherwise
};

// The loaded plane library: one function pointer per entry of QWEN4_PLANE_FUNCTIONS, named like the entry.
//
// The destructor detaches from the module, which stops and joins the threads the module started and releases the staged
// tables once the last loader is gone, but it does not unload the module: a plane library that was loaded and attached stays
// mapped until the process exits, and a loader of the same file that follows (the next model, or the same model loaded again)
// shares that copy. Unloading a library that has launched CUDA kernels and loading it again made the first kernel launch of the
// later copy crash inside the CUDA runtime (a SIGSEGV in libcudart 13.0, in its lazy loading of the module of the kernel), so the
// host never takes that path. The built-in plane is part of onnxruntime-genai-cuda, so that library stays mapped as well, also
// across OgaShutdown(): the next init enters it again without a reload. Its device interface (src/ep/cuda/interface.cpp) is
// written for that: it releases its stream and its allocator pointer when it is destroyed, and GetInterface() destroys the
// interface of the previous init before it creates the next one. A library that is rejected while it loads (a stale ABI, a
// missing symbol) has launched nothing and is released.
struct Qwen4Plane {
  // An empty plane with no library loaded; the function pointers are filled in by the caller (tests).
  Qwen4Plane() = default;
  // Loads `path` (or the built-in onnxruntime-genai-cuda library when `path` is empty), resolves every symbol and checks
  // the ABI version and structure layout. Throws std::runtime_error naming each file that was tried and why it did not load,
  // or the library that lacks a symbol, has another ABI version, or has another structure layout.
  explicit Qwen4Plane(const std::filesystem::path& path);
  ~Qwen4Plane();
  Qwen4Plane(const Qwen4Plane&) = delete;
  Qwen4Plane& operator=(const Qwen4Plane&) = delete;

  // Throws std::runtime_error naming `what` when `error` (a cudaError_t) is not 0.
  void Check(int error, const char* what) const;

  // Throws std::runtime_error when the library lacks any of the QWEN4_PLANE_CAP_* bits in `required`. The message reads
  // "<required_by> requires the plane capability <names>, which the plane library <path> does not provide (it reports: ...)",
  // with `required_by` naming what the package selected (e.g. "the INT8 PLE table <path>"), so a package that needs a newer
  // library fails when the model is loaded instead of running on a library that would misread it.
  void RequireCapabilities(unsigned long long required, const std::string& required_by) const;

  // Gathers `n` rows of `table` for the int64 token ids at `ids` into the bfloat16 `out` ([n, table.width]) on `stream`. Uses
  // embed_gather, which takes the row count of the table; a library without it only has the legacy BF16 embed_rows, and
  // throws (naming the int8_embedding capability) for an INT8 table.
  void EmbedRows(void* stream, const Qwen4EmbeddingTable& table, const void* ids, void* out, int n) const;

  // prep for the `rows` rows of one folded verify step of each of `batch` request slots in one call (the optional export
  // qwen4_plane_prep_batched; the layout of the arrays is documented in the ABI header). Throws std::invalid_argument for a
  // `rows` or `batch` out of range, std::runtime_error naming the batched_prep or ctx_slot_stride capability for a library
  // without it, and std::runtime_error with the CUDA error the plane returns.
  void PrepBatched(void* stream, const void* params, int rows, int batch, const void* ctx_in, void* ctx_out, void* input_ids,
                   void* position_ids, void* committed, void* past_pos, void* ple_out, void* state) const;

  // Returns true when all optional multi-GPU device query, peer copy, and event synchronization exports are present.
  bool SupportsMultiGpu() const noexcept {
    return set_device && get_device && get_device_count && get_device_info && memcpy_peer && event_create &&
           event_destroy && event_record && stream_wait_event;
  }

  // Returns true when all optional CUDA Driver VMM demand-paged allocation exports are present.
  bool SupportsVmm() const noexcept {
    return vmm_granularity && vmm_reserve && vmm_free && vmm_map_page && vmm_unmap_page;
  }

#define QWEN4_PLANE_DECLARE(ret, name, args) ret(*name) args{};
  QWEN4_PLANE_FUNCTIONS(QWEN4_PLANE_DECLARE)
#undef QWEN4_PLANE_DECLARE
  // Optional exports: null in a library that predates them (see "Optional exports and capabilities" in the ABI header).
  void (*quantize_kv)(void* stream, const void* src, void* dst, const void* scale, int rows, int src_pitch_elems,
                      int dst_pitch_elems, int mode){};
  void (*embed_rows)(void* stream, const void* table, const void* ids, void* out, int rows, int width){};
  Qwen4PlaneEmbedGatherFn embed_gather{};
  Qwen4PlanePrepBatchedFn prep_batched{};
  Qwen4PlanePrepFoldAsyncFn prep_fold_async{};
  Qwen4PlaneFinishFoldAsyncFn finish_fold_async{};
  Qwen4PlanePrefetchPleRowsFn prefetch_ple_rows{};
  void (*set_ple_host_params)(const void* params){};
  void (*unset_ple_host_params)(const void* params){};
  // Drops the staged PLE tables of the whole module, i.e. of every loader of the same library file, not just this one.
  // The destructor does not call it: it detaches from the module, which releases that state when the last loader goes.
  void (*release_ple_workspace)(void){};
  Qwen4PlaneDflashSelectFn dflash_select{};
  Qwen4PlaneDflashSelectReqFn dflash_select_req{};
  Qwen4PlaneSelectDraftInputsFn select_draft_inputs{};
  Qwen4PlaneStartDraftFn start_draft{};
  Qwen4PlaneStoreInt32Fn store_int32{};
  Qwen4PlaneStoreWordsFn store_words{};
  Qwen4PlaneSubmitFn submit{};
  Qwen4PlaneReplayStateUpdatesFn replay_state_updates{};
  Qwen4PlaneTreeGatherRowsFn tree_gather_rows{};
  Qwen4PlaneTreePoolIndexKeysFn tree_pool_index_keys{};
  Qwen4PlanePrepTreeStagedFn prep_tree_staged{};
  Qwen4PlanePrepTreeFn prep_tree{};
  Qwen4PlanePrepDraftedTreeFn prep_drafted_tree{};
  Qwen4PlanePublishTreeFn publish_tree{};
  Qwen4PlaneTopLogitsFn top_logits{};
  Qwen4PlaneSampleRowsFn sample_rows{};
  Qwen4PlaneSamplePassFn sample_pass{};
  Qwen4PlaneWalkTreeFn walk_tree{};
  Qwen4PlaneBuildTreeFn build_tree{};
  Qwen4PlanePrepTreeRowsFn prep_tree_rows{};
  Qwen4PlaneGetDeviceFn get_device{};
  Qwen4PlaneGetDeviceCountFn get_device_count{};
  Qwen4PlaneGetDeviceInfoFn get_device_info{};
  Qwen4PlaneEnablePeerAccessFn enable_peer_access{};
  Qwen4PlaneMemcpyPeerFn memcpy_peer{};
  Qwen4PlaneEventCreateFn event_create{};
  Qwen4PlaneEventDestroyFn event_destroy{};
  Qwen4PlaneEventRecordFn event_record{};
  Qwen4PlaneStreamWaitEventFn stream_wait_event{};
  Qwen4PlaneVmmGranularityFn vmm_granularity{};
  Qwen4PlaneVmmReserveFn vmm_reserve{};
  Qwen4PlaneVmmFreeFn vmm_free{};
  Qwen4PlaneVmmMapPageFn vmm_map_page{};
  Qwen4PlaneVmmUnmapPageFn vmm_unmap_page{};
  Qwen4PlaneVmmMapPagesFn vmm_map_pages{};
  Qwen4PlaneReplayStateUpdatesBatchedFn replay_state_updates_batched{};

  // The QWEN4_PLANE_CAP_* bits the library reports; 0 for a library that predates qwen4_plane_capabilities.
  unsigned long long capabilities{};
  // The file the library was loaded from, which the diagnostics of the loader and of RequireCapabilities name: the path that
  // was given or, for the built-in plane, the file the module was found in (the library name when the loader cannot tell).
  std::string library_path;

 private:
  void* handle_{};   // the module; never released once the library is attached (see above)
  bool attached_{};  // attach() has been called and detach() has not
};

// The names of the QWEN4_PLANE_CAP_* bits set in `mask`, comma separated ("none" for 0); bits this build has no name for
// are listed as one hexadecimal value.
std::string DescribeQwen4PlaneCapabilities(unsigned long long mask);

// The descriptor of the compact replay of one CausalConvWithState state (past_key_values.<layer>.conv_state | ple_conv_state)
// of a request slot: `request` (kind kConvolution, the batch-1 shapes of the slot) is validated by
// ValidateQwen4ReplayDescriptor, and `source` (the old state), `destination` (the new state) and `value` (the slot's
// state_update output) are the device pointers of the slot. The descriptor carries the layout of the state. A history-first
// state [batch, history, channels] needs the conv_history_first_replay capability of `plane`: a library without it reads every
// conv state as channel-first and would corrupt that one on a partial acceptance, so this throws a std::runtime_error naming
// the capability, the state and the library (Qwen4Plane::RequireCapabilities) instead of handing it the descriptor. A
// channel-first state needs no capability, so such a package keeps loading with a library that predates it.
Qwen4StateReplayDesc MakeQwen4ConvReplayDescriptor(const Qwen4Plane& plane, const Qwen4ReplayRequest& request,
                                                   const void* source, void* destination, const void* value);

// RAII guard that selects `target_device` on construction (when non-negative and different from the thread's active
// CUDA device) and restores the previous CUDA device on scope exit, including stack unwinding on exceptions.
struct ScopedPlaneDevice {
  Qwen4Plane* plane{};
  int prev_device{-1};
  bool switched{false};

  ScopedPlaneDevice(Qwen4Plane& p, int target_device, const char* what = "cudaSetDevice") : plane{&p} {
    if (target_device >= 0 && p.get_device && p.set_device &&
        p.get_device(&prev_device) == 0 && prev_device != target_device) {
      p.Check(p.set_device(target_device), what);
      switched = true;
    }
  }
  ~ScopedPlaneDevice() noexcept {
    if (switched && plane && plane->set_device) {
      (void)plane->set_device(prev_device);
    }
  }
  ScopedPlaneDevice(const ScopedPlaneDevice&) = delete;
  ScopedPlaneDevice& operator=(const ScopedPlaneDevice&) = delete;
};

// Events own their device as well as their handle, including during partial pipeline setup.
struct PlaneEvent {
  PlaneEvent() = default;
  PlaneEvent(Qwen4Plane& plane, int device);
  ~PlaneEvent();
  PlaneEvent(PlaneEvent&& other) noexcept;
  PlaneEvent& operator=(PlaneEvent&& other) noexcept;
  PlaneEvent(const PlaneEvent&) = delete;
  PlaneEvent& operator=(const PlaneEvent&) = delete;
  operator void*() const noexcept { return event_; }
  void reset() noexcept;

 private:
  Qwen4Plane* plane_{};
  void* event_{};
  int device_{-1};
};

// Zero-initialised device allocation owned by RAII.
struct PlaneBuffer {
  PlaneBuffer() = default;
  PlaneBuffer(Qwen4Plane& plane, size_t bytes, void* stream, int device = -1);
  ~PlaneBuffer();
  PlaneBuffer(PlaneBuffer&& other) noexcept;
  PlaneBuffer& operator=(PlaneBuffer&& other) noexcept;
  PlaneBuffer(const PlaneBuffer&) = delete;
  PlaneBuffer& operator=(const PlaneBuffer&) = delete;

  uint8_t* data() const { return ptr_; }
  size_t size() const { return bytes_; }
  int device() const noexcept { return device_; }

 private:
  Qwen4Plane* plane_{};
  uint8_t* ptr_{};
  size_t bytes_{};
  int device_{-1};
};

// A CUDA stream created on `device` (the thread's current device when negative) and destroyed on that device when the owner
// goes, so a holder whose constructor throws after creating it (e.g. a model whose Stage 1 session fails to load after the
// Stage 0 stream exists) does not leak it. The previous device of the thread is restored after both.
struct PlaneStream {
  PlaneStream() = default;
  PlaneStream(Qwen4Plane& plane, int device);
  ~PlaneStream();
  PlaneStream(PlaneStream&& other) noexcept;
  PlaneStream& operator=(PlaneStream&& other) noexcept;
  PlaneStream(const PlaneStream&) = delete;
  PlaneStream& operator=(const PlaneStream&) = delete;

  void* get() const noexcept { return stream_; }
  int device() const noexcept { return device_; }
  // Destroys the stream now (no-op when there is none).
  void reset() noexcept;

 private:
  Qwen4Plane* plane_{};
  void* stream_{};
  int device_{-1};
};

// Guards a pinned host staging buffer that asynchronous uploads on another stream read, such as the Stage 0 embedding upload
// of the pipelined two-GPU prefill: the Stage 0 worker only reports that its work was submitted, so that upload can still be
// reading the buffer when the host refills it for the next chunk. RecordUpload() marks the end of an upload enqueued on
// `upload_stream` with `event` (an event of that stream's device, reused for every upload). When an upload is recorded,
// WaitBeforeRefill() makes `host_stream` wait for it and synchronizes `host_stream`, so the buffer can be overwritten;
// uploads on `host_stream` itself are ordered by its own synchronization. Not thread-safe: the host thread that fills the
// buffer calls both.
class Qwen4PinnedUploadFence {
 public:
  void RecordUpload(Qwen4Plane& plane, void* event, void* upload_stream);
  void WaitBeforeRefill(Qwen4Plane& plane, void* host_stream);
  bool pending() const noexcept { return event_ != nullptr; }

 private:
  void* event_{};
};

struct PlaneVmmTensor;

// One page a PlaneVmmTensor lacks for its next watermark.
struct PlaneVmmPageRequest {
  PlaneVmmTensor* tensor{};
  size_t page{};
};

// Demand-paged CUDA Driver VMM device allocation for sequence-strided KV / index-key cache tensors
// (`[outer_slices, seq_capacity, inner_stride_bytes]`). Reserves the full `seq_capacity` virtual address range up
// front (`0 B` unmapped tail physical VRAM) so captured CUDA Graphs never change base pointer or stride, while
// mapping and unmapping 2 MiB physical pages per outer slice as the active sequence watermark grows and resets.
struct PlaneVmmTensor {
  PlaneVmmTensor() = default;
  PlaneVmmTensor(Qwen4Plane& plane, int device, size_t outer_slices, size_t seq_capacity, size_t inner_stride_bytes,
                 size_t seq_ratio, size_t initial_token_watermark, size_t batch_slots = 1);
  ~PlaneVmmTensor();
  PlaneVmmTensor(PlaneVmmTensor&& other) noexcept;
  PlaneVmmTensor& operator=(PlaneVmmTensor&& other) noexcept;
  PlaneVmmTensor(const PlaneVmmTensor&) = delete;
  PlaneVmmTensor& operator=(const PlaneVmmTensor&) = delete;

  bool valid() const noexcept { return ptr_ != nullptr; }
  uint8_t* data() const noexcept { return ptr_; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  size_t max_va_bytes() const noexcept { return va_bytes_; }
  size_t granularity() const noexcept { return granularity_; }
  int device() const noexcept { return device_; }

  size_t BytesForTokenWatermark(size_t token_watermark) const noexcept;
  size_t BytesForSlotTokenWatermarks(std::span<const size_t> slot_watermarks) const noexcept;
  void EnsureTokenWatermark(size_t token_watermark);
  void EnsureSlotTokenWatermarks(std::span<const size_t> slot_watermarks);
  // EnsureSlotTokenWatermarks for several tensors: collect what each of them lacks, then map all of it in one call, which
  // waits for the zero fills once instead of once per page.
  void CollectMissingPages(std::span<const size_t> slot_watermarks, std::vector<PlaneVmmPageRequest>& requests);
  static void MapPages(Qwen4Plane& plane, std::span<const PlaneVmmPageRequest> requests);
  void ShrinkToTokenWatermark(size_t floor_watermark) noexcept;
  void ShrinkToSlotTokenWatermarks(std::span<const size_t> slot_watermarks) noexcept;
  // Zeroes the first `positions` tokens of a slot. They must have pages.
  void ClearSlotPositions(size_t slot, size_t positions, void* stream);

 private:
  bool PageNeededAtWatermark(size_t page_idx, size_t token_watermark) const noexcept;
  bool PageNeededForSlots(size_t page_idx, std::span<const size_t> slot_watermarks) const noexcept;
  void ReleaseAll() noexcept;

  Qwen4Plane* plane_{};
  int device_{0};
  uint8_t* ptr_{};
  size_t granularity_{};  // mapping page size: ~2 MiB rounded up to the device's minimum VMM granularity
  size_t va_bytes_{};
  size_t mapped_bytes_{};
  size_t outer_slices_{};
  size_t seq_capacity_{};
  size_t inner_stride_bytes_{};
  size_t seq_ratio_{1};
  size_t batch_slots_{1};
  std::vector<uint64_t> page_handles_;
};

// Returns true when the CUDA Driver VMM APIs can allocate elastic KV buffers on `device_id` and the loaded CUDA
// execution provider can release expert VRAM for them (Qwen4EnsureMoEPackedFreeVram, Qwen4EnsureQMoEFreeVram).
bool Qwen4SupportsElasticKv(int device_id);

// Address of `symbol` exported by the loaded ORT CUDA execution provider (plugin or in-tree build), or null when it is
// not loaded or does not export it.
void* Qwen4FindCudaEpSymbol(const char* symbol);

// Whether Qwen4PleTable stages the PLE table (the CPU gathers rows into pinned buffers) instead of registering it for
// zero-copy GPU reads: staged on smaller-RAM Windows hosts unless ORT_QWEN4_PIN_PLE=1 / ORT_QMOE_WIN_PIN_PLE=1 is set
// (auto-pinned on Windows hosts with >= 36 GiB total and >= 24 GiB available RAM), and auto-pinned elsewhere unless
// ORT_QWEN4_PIN_PLE=0. When `automatic_pin` is non-null, it is set to true iff pinning was chosen automatically rather
// than requested explicitly by an environment variable.
bool Qwen4PleTableIsStaged(bool* automatic_pin = nullptr);

// Asks the loaded ORT CUDA provider plugin to release tail VMM MoEPacked slots if free VRAM is below
// `required_free_bytes`.
void Qwen4EnsureMoEPackedFreeVram(int device_id, uint64_t required_free_bytes);
// Asks the loaded ORT CUDA provider plugin to restore previously unmapped VMM MoEPacked slots while keeping
// `keep_free_bytes` free.
void Qwen4RestoreMoEPackedVram(int device_id, uint64_t keep_free_bytes);

// The same for QMoE experts, which the CUDA provider can only release when the session was created with
// session.moe.offload.elastic_reclaim_bytes. Both return the bytes of experts that are released now.
bool Qwen4CanReleaseQMoEVram();
uint64_t Qwen4EnsureQMoEFreeVram(int device_id, uint64_t required_free_bytes);
uint64_t Qwen4RestoreQMoEVram(int device_id, uint64_t keep_free_bytes);

// CUDA Driver VMM-backed multi-plane KV cache buffer ([batch, kv_heads, capacity, head_dim]): reserves the full virtual
// address range up front so OrtValue / CUDA graph bindings never change pointer, while mapping physical 2 MiB VRAM pages
// only for [0, mapped_positions) of each plane [p * plane_stride, p * plane_stride + mapped_positions * row_bytes).
struct PlaneElasticKvBuffer {
  PlaneElasticKvBuffer() = default;
  PlaneElasticKvBuffer(Qwen4Plane& plane, int device_id, size_t num_planes, size_t capacity_positions,
                       size_t row_bytes, size_t initial_positions, void* stream);
  ~PlaneElasticKvBuffer();
  PlaneElasticKvBuffer(PlaneElasticKvBuffer&& other) noexcept;
  PlaneElasticKvBuffer& operator=(PlaneElasticKvBuffer&& other) noexcept;
  PlaneElasticKvBuffer(const PlaneElasticKvBuffer&) = delete;
  PlaneElasticKvBuffer& operator=(const PlaneElasticKvBuffer&) = delete;

  bool valid() const noexcept { return ptr_ != nullptr; }
  uint8_t* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return logical_bytes_; }
  size_t mapped_positions() const noexcept { return mapped_positions_; }
  size_t AdditionalBytesForPositions(size_t target_positions) const noexcept;
  void EnsurePositionsMapped(size_t target_positions, void* stream);
  void ShrinkToPositions(size_t target_positions) noexcept;
  void ClearPositions(size_t positions, void* stream);
  void ClearPlanePositions(size_t first_plane, size_t plane_count, size_t positions, void* stream);

 private:
  struct MappedSpan {
    size_t va_offset{};
    size_t length{};
    unsigned long long handle{};
  };

  // Unmaps and releases the physical pages and frees the address range; the buffer is then empty.
  void Release() noexcept;

  Qwen4Plane* plane_{};
  int device_id_{0};
  uint8_t* ptr_{};
  size_t logical_bytes_{};
  size_t reserved_bytes_{};
  size_t gran_{};
  size_t num_planes_{};
  size_t capacity_positions_{};
  size_t row_bytes_{};
  size_t plane_stride_{};
  size_t mapped_positions_{};
  std::vector<MappedSpan> spans_;
  std::vector<uint8_t> page_mapped_;
};

// Pinned host allocation owned by RAII (the result ring and staging words).
struct PlaneHostBuffer {
  PlaneHostBuffer() = default;
  PlaneHostBuffer(Qwen4Plane& plane, size_t bytes);
  ~PlaneHostBuffer();
  PlaneHostBuffer(PlaneHostBuffer&& other) noexcept;
  PlaneHostBuffer& operator=(PlaneHostBuffer&& other) noexcept;
  PlaneHostBuffer(const PlaneHostBuffer&) = delete;
  PlaneHostBuffer& operator=(const PlaneHostBuffer&) = delete;

  int64_t* data() const { return ptr_; }

 private:
  Qwen4Plane* plane_{};
  int64_t* ptr_{};
};

// The encoding of the shards of a PLE table, which the `format` line of its description names (fp8, int8, iq4_nl, q8_0). A
// description without that line is FP8 when its scale is positive and INT8 when it is negative, as every table was before the
// line existed: only the line selects a GGUF format.
enum class Qwen4PleFormat {
  kFp8,    // FP8 E4M3 codes times the scale, which is positive
  kInt8,   // int8 values times |scale|: the scale line holds the negative of the dequantization scale
  kIq4Nl,  // GGUF IQ4_NL blocks of 32 values in 18 bytes, each with its fp16 scale (plane capability iq4_nl_ple)
  kQ8_0,   // GGUF Q8_0 blocks of 32 values in 34 bytes, each with its fp16 scale (plane capability q8_0_ple)
};

// Parsed PLE table description: the hash/gather parameters and the shard files in row order (the platform-independent half
// of Qwen4PleTable, kept separate so it can be validated without mapping any file).
struct Qwen4PleDescription {
  struct Shard {
    std::string path;  // relative to the model folder
    uint64_t offset{};
    long long rows{};
  };
  Qwen4PleFormat format{Qwen4PleFormat::kFp8};
  // shard_ptr / shard_end / capacity are filled when the shards are mapped. pad_ holds the plane's encoding of `format`
  // (Qwen4PlanePleFormat; the staged bit is the mapping's), and scale is 1 for the GGUF formats.
  Qwen4PleParams params{};
  std::vector<Shard> shards;
};

// Reads a "qwen4_ple_table 1" description: one `key values` line per key, in any order, with the keys n_heads, head_dim,
// heads_per_ngram, eos, scale, mult (4 values), vocab and offset (n_heads values each, after n_heads), shard (path, byte
// offset and row count of one shard, in row order) and format.
// The optional `format` line (at most one: fp8, int8, iq4_nl or q8_0) decides the encoding of the shards. Without it the sign
// of the scale does, whatever its value, as before the line existed: positive for FP8 shards, negative for INT8 shards, whose
// scale line holds the negative of the dequantization scale. A GGUF table therefore has to carry its format line. FP8 and INT8
// tables need a finite scale line of that sign (a format line has to agree with it). The GGUF formats keep an fp16 scale in
// every block: their scale line is optional and its value is ignored, and their head_dim has to be a multiple of 32, the
// values of a block.
// Throws std::runtime_error on a wrong header, a malformed table, a format line that is unknown, repeated or contradicts the
// scale, a missing, zero or non-finite scale of an FP8 or INT8 table, or a shard path that is absolute or contains "..":
// shards must live inside the model folder. Lines may end in LF or CRLF, here and in the two parsers below.
Qwen4PleDescription ParseQwen4PleDescription(const std::filesystem::path& table_path);

// Throws std::runtime_error, naming the missing capability and the library, when `plane` cannot decode the shards of the table:
// INT8 shards need int8_ple (a library without it decodes them as FP8), IQ4_NL and Q8_0 shards iq4_nl_ple and q8_0_ple. FP8
// shards need none. Checked before any shard is mapped.
void RequireQwen4PleTableSupported(const Qwen4Plane& plane, const Qwen4PleDescription& description,
                                   const std::filesystem::path& table_path);

// The bytes of one row of a shard of the table, one head of a PLE row: head_dim FP8 or INT8 codes, or head_dim / 32 GGUF
// blocks of 18 (IQ4_NL) or 34 (Q8_0) bytes.
uint64_t Qwen4PleShardRowBytes(const Qwen4PleDescription& description);

// The layout of a CPU embedding table file (<model.embedding.filename>.data).
enum class Qwen4EmbeddingFormat {
  kNone,  // neither layout below: nothing may gather rows from the file
  kBf16,  // rows x width bfloat16
  kInt8,  // rows x width int8, followed by one float scale per row (per-row symmetric)
};

// The size in bytes of a `rows` x `width` table in `format` (0 for kNone).
size_t Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat format, long long rows, long long width);

// The most that a file may be larger than the INT8 layout and still be read as that layout: the 4096-byte alignment that
// external data can be padded to. (Two layouts that differ by no more than this cannot be told apart by size.)
constexpr size_t kQwen4Int8EmbeddingSlackBytes = 4096;

// Decides the layout of the embedding table file `table_path` of `file_bytes` bytes for a vocabulary of `rows` and a hidden
// size of `width`: bfloat16 when the file holds at least that many bytes, INT8 when it is the size of the INT8 layout plus
// at most kQwen4Int8EmbeddingSlackBytes, otherwise kNone. The size is all that tells the layouts apart, so a file between
// the two sizes (a truncated bfloat16 table, or a vocabulary that is not the one of the file) is kNone, not INT8, which
// would gather garbage from it.
// Throws std::runtime_error when the plane cannot gather the table: when it is INT8 and `plane` lacks the int8_embedding
// capability (the message names it and the library), when a bfloat16 table has a width that is not a multiple of 8 (rows
// are copied in 16-byte vectors), or when the float scales that follow the int8 rows would not be 4-byte aligned
// (rows * width is not a multiple of 4). The model constructor calls it when the table is mapped, i.e. at model load.
Qwen4EmbeddingFormat SelectQwen4EmbeddingFormat(const Qwen4Plane& plane, const std::filesystem::path& table_path,
                                                size_t file_bytes, long long rows, long long width);

// Parsed "qwen4_weights_pool 1" manifest: the initializers that several sessions of the stack share, as tensors stored in
// files of the model folder, plus the (session label -> initializer name, pool id) lists. Kept apart from the weight pool
// that uploads them so that it can be validated without a GPU.
struct Qwen4WeightPoolManifest {
  struct Entry {
    int dtype{};  // ONNX tensor element type
    uint64_t offset{};
    uint64_t length{};
    std::vector<int64_t> shape;
    std::string file;                 // relative to the model folder
    std::string placement{"device"};  // "device", "cpu", or "host_mapped"
    bool host_mapped{false};
  };
  std::vector<Entry> entries;
  std::map<std::string, std::vector<std::pair<std::string, int>>> sessions;
};

// Read-only memory-mapped weight file (optionally registered with CUDA UVA mapped memory).
struct Qwen4FileMapping {
  Qwen4FileMapping(Qwen4Plane& plane, const std::filesystem::path& full_path, bool register_cuda_mapped);
  ~Qwen4FileMapping();
  Qwen4FileMapping(const Qwen4FileMapping&) = delete;
  Qwen4FileMapping& operator=(const Qwen4FileMapping&) = delete;

  uint8_t* data() const { return static_cast<uint8_t*>(base_); }
  uint8_t* device_data() const { return static_cast<uint8_t*>(dev_ptr_ ? dev_ptr_ : base_); }
  size_t size() const { return length_; }
  void PrepareNumaRange(size_t offset, size_t bytes);

 private:
  Qwen4Plane& plane_;
  std::filesystem::path path_;
  void* base_{};
  size_t length_{};
  void* registered_{};
  void* dev_ptr_{};
  void* file_handle_{};
  void* map_handle_{};
  bool virtual_alloc_{};
};

// Throws std::runtime_error on a wrong header, non-consecutive pool ids, an unknown pool id in a session line, or a file
// path that is absolute or contains "..": the files must live inside the model folder.
Qwen4WeightPoolManifest ParseQwen4WeightPoolManifest(const std::filesystem::path& manifest_path);

// Parsed "qwen4_qsa_consts 1" index of the dense -> packed hand-off constants (key-norm weights and RoPE tables).
struct Qwen4QsaConstantsDescription {
  struct Item {
    std::string set;   // "target" or "head"
    std::string name;  // "cos", "sin" or "knorm.<layer>"
    size_t offset{};
    size_t bytes{};
  };
  std::string file;  // relative to the model folder
  float epsilon{};
  int width{};
  std::vector<Item> items;
};

Qwen4QsaConstantsDescription ParseQwen4QsaConstantsIndex(const std::filesystem::path& index_path);

// Parsed "qwen4_tree_qsa_consts 1" index of the float32 key norms and rotary tables a tree commit re-pools index blocks with.
struct Qwen4TreeQsaConstantsDescription {
  std::string file;  // relative to the model folder
  float epsilon{};
  int width{};    // rotary width (leading channels)
  size_t rows{};  // positions of the rotary tables
  size_t cos_offset{};
  size_t sin_offset{};
  std::map<int, size_t> knorm_offsets;  // by layer
};

// Rejects rotary tables that cannot serve every index block a sequence of `positions` tokens closes.
Qwen4TreeQsaConstantsDescription ParseQwen4TreeQsaConstantsIndex(const std::filesystem::path& index_path, size_t positions);

// The rows of the KV cache tensor `name`, of shape [1, sets, capacity, width], as a tree commit gathers them. Throws for a
// layout the gather kernel cannot copy.
Qwen4TreeRowsDesc Qwen4TreeKvRows(const std::string& name, void* base, const std::vector<int64_t>& shape,
                                  size_t element_bytes);

// Host-registered FP8 PLE shards. The table file (written by tools/qwen4_graph/build_package.py) lists the shard files;
// each is mapped read-only and registered with the CUDA driver so that the gather kernel reads it zero-copy over PCIe.
struct Qwen4PleTable {
  // `table_path` is the description file, `root` the model folder that relative shard paths resolve against (and may not
  // leave), `capacity` the KV capacity (positions the kernels may write), `staged` whether the CPU gathers rows into
  // staged buffers rather than registering shards for zero-copy GPU reads.
  Qwen4PleTable(Qwen4Plane& plane, const std::filesystem::path& table_path, const std::filesystem::path& root,
                int capacity, bool staged = Qwen4PleTableIsStaged());
  static std::unique_ptr<Qwen4PleTable> Load(Qwen4Plane& plane, const std::filesystem::path& table_path,
                                             const std::filesystem::path& root, int capacity, bool staged,
                                             bool allow_staged_fallback);
  ~Qwen4PleTable();
  Qwen4PleTable(const Qwen4PleTable&) = delete;
  Qwen4PleTable& operator=(const Qwen4PleTable&) = delete;

  Qwen4PleParams params{};
  double register_seconds{};
  bool pinned_copy{};  // pinned as private copies because the driver could not register the read-only mapping
  bool device_copy{};  // ORT_QWEN4_DEVICE_PLE=1: the shards were copied into VRAM

 private:
  struct Mapping {
    void* base{};
    size_t length{};
    void* registered{};
    void* file_handle{};
    void* map_handle{};
    bool virtual_alloc{};
  };
  int ReleaseMappings() noexcept;
  Qwen4Plane& plane_;
  std::vector<Mapping> mappings_;
  // ORT_QWEN4_DEVICE_PLE=1: device copies of the shards (the gather kernels read VRAM instead of mapped host memory,
  // for drivers that cannot register the mapping and would otherwise stage every lookup through the host).
  std::vector<void*> device_shards_;
};

}  // namespace Generators
