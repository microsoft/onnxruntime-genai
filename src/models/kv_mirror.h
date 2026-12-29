// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A KvBuffer transfers one request from prefill to decode. Its host-accessible
// allocation contains a header, the KV cache, convolution and recurrent state,
// prompt tokens, and the logits needed to generate the first decode token.
//
// Prefill can mirror new KV rows after each layer (AMDGPU) or run (CPU).
// Only the last chunk needs to copy state, since each chunk replaces it.
// Without mirroring, export copies all tensors after prefill.
//
// Decode can use the buffer's KV regions in place via GeneratorParams::kv_buffer.
// Import always restores recurrent and convolution state into the decoder's own tensors.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "models/onnxruntime_api.h"
#include "smartptrs.h"

namespace Generators {

struct Model;
struct State;

struct KvBufferRegion {
  enum class Kind { Key,
                    Value,
                    State };
  std::string name;  // Decoder input name (past_key_values.N.key, past.N.recurrent, ...)
  Kind kind;
  ONNXTensorElementDataType type;
  // KV: [1, kv_heads, capacity, head_size]; state: the tensor's shape at batch 1.
  std::vector<int64_t> shape;
  size_t offset;  // From the start of the buffer, 4 KB aligned
  size_t bytes;
};

// Use the live tensor's shape: a private cache can have a different pitch from the buffer.
struct KvMirrorSource {
  KvMirrorSource(const std::string& name, OrtValue* value, KvBufferRegion::Kind kind);

  std::string name;  // Same key as KvBufferRegion::name
  OrtValue* value;   // KV addresses are stable; state buffers can swap on each forward pass.
  KvBufferRegion::Kind kind;
  ONNXTensorElementDataType type;
  std::vector<int64_t> shape;
  size_t row_bytes;  // A state tensor is a single row.
};

struct KvBuffer : std::enable_shared_from_this<KvBuffer>, ExternalRefCounted<KvBuffer> {
  // Bytes a buffer for `model` at `capacity` tokens needs.
  static size_t Size(const Model& model, size_t capacity);

  // Allocated from the model device's host-accessible allocator (or host memory on CPU).
  KvBuffer(std::shared_ptr<const Model> model, size_t capacity);
  // Caller memory, e.g. a shared mapping registered with the GPU in this process. `device` is the
  // GPU address of `host` (the same pointer on ROCm for hipHostMalloc memory).
  KvBuffer(std::shared_ptr<const Model> model, size_t capacity, void* host, void* device, size_t bytes);
  ~KvBuffer();

  KvBuffer(const KvBuffer&) = delete;
  KvBuffer& operator=(const KvBuffer&) = delete;

  const KvBufferRegion& Region(const std::string& name) const;
  void ValidateSources(const std::vector<KvMirrorSource>& sources, size_t length) const;

  // Tensor over a region, for the decode generator.
  std::unique_ptr<OrtValue> WrapRegion(const std::string& name, std::span<const int64_t> shape,
                                       ONNXTensorElementDataType type) const;

  uint8_t* Host() const { return host_; }
  size_t Capacity() const { return capacity_; }
  const Model& GetModel() const { return *model_; }
  // True when both wrappers refer to the same allocation, including two virtual
  // mappings of one shared region in the same process.
  bool SameStorage(const KvBuffer& other) const;

  // The exported request: `capacity` tokens and the vocabulary's logits fit. The counts are 0
  // until a prefill exported into the buffer.
  int32_t* Tokens() const { return reinterpret_cast<int32_t*>(host_ + tokens_offset_); }
  float* Logits() const { return reinterpret_cast<float*>(host_ + logits_offset_); }
  size_t LogitsCapacity() const { return logits_capacity_; }
  // Search and KV rows include padding; the decoder's sequence counters need not.
  struct Export {
    size_t tokens{};
    size_t valid_tokens{};
    size_t position_prefix{};  // Tokens used to initialize positions before any continuation.
  };
  Export ReadExport() const;
  void BeginWrite(size_t first_row = 0);
  void SetExported(Export request);

 private:
  void Plan();

  std::shared_ptr<const Model> model_;
  size_t capacity_;
  uint8_t* host_{};
  uint8_t* device_{};
  size_t bytes_{};
  Ort::Allocator* allocator_{};  // Set when this buffer owns host_
  std::vector<KvBufferRegion> regions_;
  size_t tokens_offset_{};
  size_t logits_offset_{};
  size_t logits_capacity_{};
  uint64_t fingerprint_{};
  std::array<uint32_t, 4> storage_id_{};
  const OrtMemoryInfo* memory_info_{};
};

// Device mirrors use this process-local table, not the shared KvBuffer header.
// Match hip-ep's lib/Runtime/real/kv_mirror.h and
// bump the table version on both sides when changing the layout.
constexpr uint32_t kKvMirrorMagic = 0x544D564Bu;  // "KVMT"
constexpr uint32_t kKvMirrorVersion = 3;
// Only device completion can be deferred. Keep both buffers alive until the final chunk drains the copies.
constexpr uint32_t kKvMirrorMoreChunks = 1u;

struct KvMirrorRange {
  uint64_t src_offset;
  uint64_t dst_offset;
  uint64_t width;
  uint64_t height;
  uint64_t src_pitch;
  uint64_t dst_pitch;
};

struct KvMirrorEntry {
  const void* device_base;
  void* host_base;
  KvMirrorRange range;  // Nothing to copy when width or height is 0
  uint32_t copied;      // The EP collected this entry. Read only after a successful run, not as a completion fence.
  uint32_t reserved;
};

struct KvMirrorTableHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t entry_count;
  uint32_t active;
  uint32_t flags;  // kKvMirrorMoreChunks
  uint32_t reserved;
};

// Version 3 wire layout. Only the 64-bit AMDGPU path passes this table to hip-ep.
static_assert(sizeof(void*) != 8 ||
              (offsetof(KvMirrorTableHeader, flags) == 16 && sizeof(KvMirrorTableHeader) == 24 &&
               offsetof(KvMirrorEntry, range) == 16 && offsetof(KvMirrorEntry, copied) == 64 &&
               sizeof(KvMirrorEntry) == 72));

// The range of `source` that a run writing positions [start, end) changes, for a destination
// region of `capacity` rows. A state source always gives the whole tensor.
KvMirrorRange KvMirrorRangeFor(const KvMirrorSource& source, size_t capacity, size_t start, size_t end);

// Copy KV positions [0, length) and complete state tensors. Skip tensors that already alias the buffer.
enum class KvCopyDirection { ToBuffer,
                             FromBuffer };
void CopyKvRows(KvBuffer& buffer, const std::vector<KvMirrorSource>& sources, size_t length,
                KvCopyDirection direction, bool in_place);

// Prefill-side mirror of one generator into one KvBuffer.
struct KvMirror {
  KvMirror(State& state, std::shared_ptr<KvBuffer> buffer, std::vector<KvMirrorSource> sources);
  // Unpublish the table before releasing it if the state can run again.
  void Detach();

  // Set before processing an append. Chunks ending before this position can defer synchronization.
  void SetTargetLength(size_t length) { target_length_ = length; }
  // Fill the table for a run that writes rows [start, end); called right before the run. Unless
  // another chunk follows, the run also copies the state and waits for every copy before it returns.
  void BeforeRun(size_t start, size_t end);
  // Only successful runs advance coverage. On CPU this is also where we copy the rows.
  void AfterRun();

  // Rows [0, Covered()) have been mirrored without a gap.
  size_t Covered() const { return covered_; }
  // The buffer's state regions hold the state after this many tokens; 0 when they are not current.
  size_t StateLength() const { return state_length_; }
  KvBuffer& Buffer() const { return *buffer_; }

 private:
  KvMirrorTableHeader* Header() { return reinterpret_cast<KvMirrorTableHeader*>(table_.data()); }
  KvMirrorEntry* Entries() { return reinterpret_cast<KvMirrorEntry*>(Header() + 1); }

  State& state_;
  std::shared_ptr<KvBuffer> buffer_;
  std::vector<KvMirrorSource> sources_;
  std::vector<uint64_t> table_;  // KvMirrorTableHeader, then one KvMirrorEntry per source
  bool ep_copies_{};             // True when the EP issues the copies; false for the host-copy fallback
  bool has_state_{};
  size_t covered_{};
  size_t run_start_{};
  size_t run_end_{};
  size_t target_length_{};
  size_t state_length_{};
};

}  // namespace Generators
