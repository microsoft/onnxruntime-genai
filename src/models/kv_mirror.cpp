// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/model.h"
#include "models/io/kv_cache.h"
#include "models/kv_mirror.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <random>

namespace Generators {
namespace {

constexpr char kBufferMagic[8] = {'O', 'G', 'A', 'K', 'V', 'B', '0', '1'};
constexpr uint32_t kBufferVersion = 5;
constexpr size_t kPage = 4096;

struct BufferHeader {
  char magic[8];
  uint32_t version;
  uint32_t position_prefix;
  uint64_t capacity;
  uint64_t fingerprint;
  uint64_t exported_tokens;  // 0 until a prefill exported into the buffer
  uint64_t exported_logits;
  uint64_t valid_tokens;
  std::array<uint32_t, 4> storage_id;
};
static_assert(sizeof(BufferHeader) == 72);

// The serial distinguishes local allocations even on deterministic random_device
// implementations. The other words separate independent producers across processes.
std::array<uint32_t, 4> NewStorageId() {
  static std::atomic<uint32_t> serial{1};
  std::random_device rd;
  return {rd(), rd(), rd(), serial.fetch_add(1, std::memory_order_relaxed)};
}

// Every offset must fit a pointer difference and every byte view an ORT int64 dimension.
constexpr size_t kMaxBytes = std::numeric_limits<ptrdiff_t>::max();

size_t NextPage(size_t offset, size_t bytes) {
  if (bytes > kMaxBytes - offset || offset + bytes > kMaxBytes - (kPage - 1))
    throw std::overflow_error("KvBuffer: allocation size overflow");
  return (offset + bytes + kPage - 1) / kPage * kPage;
}

size_t TensorBytes(std::span<const int64_t> shape, ONNXTensorElementDataType type) {
  size_t bytes = Ort::SizeOf(type);
  for (auto dim : shape) {
    if (dim <= 0 || static_cast<uint64_t>(dim) > kMaxBytes / bytes)
      throw std::overflow_error("KvBuffer: invalid tensor dimension or byte size overflow");
    bytes *= static_cast<size_t>(dim);
  }
  return bytes;
}

uint64_t Fnv(uint64_t hash, const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < bytes; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
  return hash;
}

std::vector<int> LayerIndices(const Model& model, const std::string& name_template) {
  std::vector<int> indices;
  const auto placeholder = name_template.find("%d");
  if (placeholder == std::string::npos) return indices;
  const auto prefix = name_template.substr(0, placeholder);
  const auto suffix = name_template.substr(placeholder + 2);
  for (const auto& name : model.session_info_.GetInputNames()) {
    if (name.size() > prefix.size() + suffix.size() && name.compare(0, prefix.size(), prefix) == 0 &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
      indices.push_back(std::stoi(name.substr(prefix.size(), name.size() - prefix.size() - suffix.size())));
  }
  std::sort(indices.begin(), indices.end());
  return indices;
}

struct LayoutPlan {
  std::vector<KvBufferRegion> regions;
  size_t tokens_offset{};
  size_t logits_offset{};
  size_t logits_capacity{};
  size_t bytes{};
  uint64_t fingerprint{};
};

LayoutPlan MakePlan(const Model& model, size_t capacity) {
  if (capacity == 0 || capacity > std::numeric_limits<int32_t>::max())
    throw std::runtime_error("KvBuffer: capacity must be a positive int32 token count");
  const auto& device = *model.p_device_kvcache_;
  if ((device.GetType() != DeviceType::CPU && !device.SupportsDeviceKvMirror()) ||
      !device.SupportsOffsetTensorViews())
    throw std::runtime_error("KvBuffer: requires CPU or a device with KV mirroring and offset tensor views");
  const auto& decoder = model.config_->model.decoder;
  const auto& info = model.session_info_;
  LayoutPlan plan;
  size_t offset = kPage;  // BufferHeader
  const auto add = [&](std::string name, KvBufferRegion::Kind kind, std::vector<int64_t> shape) {
    if (shape[0] > 1) throw std::runtime_error("KvBuffer: " + name + " requires batch size 1");
    shape[0] = 1;
    const auto type = info.GetInputDataType(name);
    const size_t bytes = TensorBytes(shape, type);
    plan.regions.push_back({std::move(name), kind, type, std::move(shape), offset, bytes});
    offset = NextPage(offset, bytes);
  };

  for (int layer : LayerIndices(model, decoder.inputs.past_key_names)) {
    for (const auto kind : {KvBufferRegion::Kind::Key, KvBufferRegion::Kind::Value}) {
      const auto& names = kind == KvBufferRegion::Kind::Key ? decoder.inputs.past_key_names
                                                            : decoder.inputs.past_value_names;
      auto name = ComposeKeyValueName(names, layer);
      const auto shape = info.GetInputShape(name);
      if (shape.size() != 4) throw std::runtime_error("KvBuffer: " + name + " is not a rank-4 KV tensor");
      if (shape[2] > 0 && static_cast<size_t>(shape[2]) != capacity)
        throw std::runtime_error("KvBuffer: " + name + " has a fixed length of " + std::to_string(shape[2]));
      const int64_t heads = shape[1] > 0 ? shape[1] : decoder.num_key_value_heads;
      const int64_t head_size = shape[3] > 0 ? shape[3] : decoder.head_size;
      add(std::move(name), kind, {shape[0], heads, static_cast<int64_t>(capacity), head_size});
    }
  }
  if (plan.regions.empty()) throw std::runtime_error("KvBuffer: the model has no KV cache inputs");
  if (!LayerIndices(model, decoder.inputs.past_indexer_names).empty())
    throw std::runtime_error("KvBuffer: indexer caches are not supported");

  // Match RecurrentState's order: convolution followed by recurrent state for each layer.
  if (!decoder.inputs.past_recurrent_names.empty() && !decoder.inputs.past_conv_names.empty()) {
    const auto add_state = [&](std::string name, size_t rank) {
      auto shape = info.GetInputShape(name);
      if (shape.size() == rank + 1)
        throw std::runtime_error("KvBuffer: windowed state (" + name + ") is not supported");
      if (shape.size() != rank)
        throw std::runtime_error("KvBuffer: " + name + " has an unexpected rank " + std::to_string(shape.size()));
      add(std::move(name), KvBufferRegion::Kind::State, std::move(shape));
    };
    for (int layer : LayerIndices(model, decoder.inputs.past_recurrent_names)) {
      add_state(ComposeKeyValueName(decoder.inputs.past_conv_names, layer), /*rank=*/3);
      add_state(ComposeKeyValueName(decoder.inputs.past_recurrent_names, layer), /*rank=*/4);
    }
  }

  const int64_t tokens[] = {static_cast<int64_t>(capacity)};
  const int64_t logits[] = {model.config_->model.vocab_size};
  plan.tokens_offset = offset;
  plan.logits_offset = NextPage(offset, TensorBytes(tokens, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
  plan.bytes = NextPage(plan.logits_offset, TensorBytes(logits, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
  plan.logits_capacity = static_cast<size_t>(logits[0]);

  uint64_t hash = 1469598103934665603ULL;
  hash = Fnv(hash, model.config_->model.type.data(), model.config_->model.type.size());
  for (const auto& r : plan.regions) {
    hash = Fnv(hash, r.name.data(), r.name.size());
    hash = Fnv(hash, &r.type, sizeof(r.type));
    hash = Fnv(hash, r.shape.data(), r.shape.size() * sizeof(int64_t));
    hash = Fnv(hash, &r.offset, sizeof(r.offset));
  }
  hash = Fnv(hash, &plan.bytes, sizeof(plan.bytes));
  plan.fingerprint = hash;
  return plan;
}

DeviceInterface& KvDevice(const Model& model) { return *model.p_device_kvcache_; }

// Host memory the KV device can read and write in place.
Ort::Allocator& HostAccessibleAllocator(const Model& model) {
  auto& device = KvDevice(model);
  if (device.GetType() == DeviceType::CPU) return model.allocator_cpu_;
  auto* allocator = device.GetHostAccessibleAllocator();
  if (!allocator)
    throw std::runtime_error("KvBuffer: " + to_string(device.GetType()) + " has no host-accessible allocator");
  return *allocator;
}

// The wire format always describes tensor-to-buffer offsets, even when import copies in reverse.
template <typename Fn>
void ForEachRowOffset(const KvMirrorRange& range, Fn&& copy) {
  for (uint64_t row = 0; row < range.height; ++row) {
    copy(range.src_offset + row * range.src_pitch, range.dst_offset + row * range.dst_pitch);
  }
}

}  // namespace

KvMirrorSource::KvMirrorSource(const std::string& name, OrtValue* value, KvBufferRegion::Kind kind)
    : name{name}, value{value}, kind{kind} {
  const auto info = value->GetTensorTypeAndShapeInfo();
  type = info->GetElementType();
  shape = info->GetShape();
  row_bytes = TensorBytes(shape, type);
  if (kind != KvBufferRegion::Kind::State) {
    if (shape.size() != 4 || shape[0] != 1)
      throw std::runtime_error("KV handoff buffers need batch size 1 and rank-4 KV tensors.");
    row_bytes /= static_cast<size_t>(shape[1]) * static_cast<size_t>(shape[2]);
  }
}

size_t KvBuffer::Size(const Model& model, size_t capacity) { return MakePlan(model, capacity).bytes; }

KvBuffer::KvBuffer(std::shared_ptr<const Model> model, size_t capacity)
    : model_{std::move(model)}, capacity_{capacity} {
  Plan();
  storage_id_ = NewStorageId();
  allocator_ = &HostAccessibleAllocator(*model_);
  host_ = static_cast<uint8_t*>(allocator_->Alloc(bytes_));
  if (!host_) throw std::runtime_error("KvBuffer: could not allocate " + std::to_string(bytes_) + " bytes");
  device_ = host_;  // hipHostMalloc'd mapped memory has the same address on the GPU
  // In-place decode can read masked rows beyond the prompt. Even a zero
  // attention weight does not suppress a NaN left by the previous allocation.
  std::memset(host_, 0, bytes_);
  SetExported({});
}

KvBuffer::KvBuffer(std::shared_ptr<const Model> model, size_t capacity, void* host, void* device, size_t bytes)
    : model_{std::move(model)}, capacity_{capacity} {
  Plan();
  if (!host) throw std::runtime_error("KvBuffer: memory is null");
  if (bytes < bytes_)
    throw std::runtime_error("KvBuffer: memory holds " + std::to_string(bytes) + " bytes, the layout needs " +
                             std::to_string(bytes_));
  host_ = static_cast<uint8_t*>(host);
  device_ = static_cast<uint8_t*>(device ? device : host);
  if (reinterpret_cast<uintptr_t>(host_) % 8 || reinterpret_cast<uintptr_t>(device_) % 8)
    throw std::runtime_error("KvBuffer: host and device addresses must be 8-byte aligned");
  if (KvDevice(*model_).GetType() == DeviceType::CPU && device_ != host_)
    throw std::runtime_error("KvBuffer: CPU buffers require the same host and device address");
  if (std::all_of(host_, host_ + sizeof(BufferHeader), [](uint8_t byte) { return byte == 0; })) {
    storage_id_ = NewStorageId();
    SetExported({});
  } else {
    std::memcpy(&storage_id_, host_ + offsetof(BufferHeader, storage_id), sizeof(storage_id_));
    ReadExport();  // Validate an existing mapping without overwriting it.
  }
}

KvBuffer::~KvBuffer() {
  if (allocator_ && host_) allocator_->Free(host_);
}

void KvBuffer::Plan() {
  auto plan = MakePlan(*model_, capacity_);
  regions_ = std::move(plan.regions);
  tokens_offset_ = plan.tokens_offset;
  logits_offset_ = plan.logits_offset;
  logits_capacity_ = plan.logits_capacity;
  bytes_ = plan.bytes;
  fingerprint_ = plan.fingerprint;
  memory_info_ = &HostAccessibleAllocator(*model_).GetInfo();
}

KvBuffer::Export KvBuffer::ReadExport() const {
  // Snapshot once per operation. This neither synchronizes processes nor protects the payload:
  // the caller must hold exclusive access to the mapping for the entire handoff.
  BufferHeader header;
  std::memcpy(&header, host_, sizeof(header));
  if (std::memcmp(header.magic, kBufferMagic, sizeof(kBufferMagic)) != 0 || header.version != kBufferVersion ||
      header.fingerprint != fingerprint_ || header.capacity != capacity_ ||
      header.storage_id != storage_id_ || header.storage_id == std::array<uint32_t, 4>{})
    throw std::runtime_error("KvBuffer: invalid header or incompatible model or capacity");
  if (header.exported_tokens > capacity_ || header.valid_tokens > header.exported_tokens ||
      header.position_prefix > header.exported_tokens || (header.position_prefix == 0) != (header.exported_tokens == 0) ||
      header.exported_logits != (header.exported_tokens ? logits_capacity_ : 0))
    throw std::runtime_error("KvBuffer: invalid exported token, position prefix or logit count");
  return {static_cast<size_t>(header.exported_tokens), static_cast<size_t>(header.valid_tokens), header.position_prefix};
}

bool KvBuffer::SameStorage(const KvBuffer& other) const {
  return storage_id_ == other.storage_id_;
}

void KvBuffer::BeginWrite(size_t first_row) {
  // Appending beyond a saved prefix is safe. Replacing any part of it invalidates the export.
  if (ReadExport().tokens > first_row) SetExported({});
}

void KvBuffer::SetExported(Export request) {
  BufferHeader header{};
  std::memcpy(header.magic, kBufferMagic, sizeof(kBufferMagic));
  header.version = kBufferVersion;
  header.position_prefix = static_cast<uint32_t>(request.position_prefix);
  header.capacity = capacity_;
  header.fingerprint = fingerprint_;
  header.exported_tokens = request.tokens;
  header.exported_logits = request.tokens ? logits_capacity_ : 0;
  header.valid_tokens = request.valid_tokens;
  header.storage_id = storage_id_;
  std::memcpy(host_, &header, sizeof(header));
}

const KvBufferRegion& KvBuffer::Region(const std::string& name) const {
  for (const auto& r : regions_)
    if (r.name == name) return r;
  throw std::runtime_error("KvBuffer: no region for " + name);
}

std::unique_ptr<OrtValue> KvBuffer::WrapRegion(const std::string& name, std::span<const int64_t> shape,
                                               ONNXTensorElementDataType type) const {
  const auto& region = Region(name);
  if (type != region.type || !std::equal(shape.begin(), shape.end(), region.shape.begin(), region.shape.end())) {
    std::string have, want;
    for (auto d : shape) have += std::to_string(d) + ",";
    for (auto d : region.shape) want += std::to_string(d) + ",";
    throw std::runtime_error("KvBuffer: " + name + " is [" + have + "] in this generator but [" + want +
                             "] in the buffer; the decode max_length must equal the buffer capacity (" +
                             std::to_string(capacity_) + ")");
  }
  return OrtValue::CreateTensor(*memory_info_, device_ + region.offset, region.bytes, shape, type);
}

KvMirrorRange KvMirrorRangeFor(const KvMirrorSource& source, size_t capacity, size_t start, size_t end) {
  const uint64_t rb = source.row_bytes;
  if (source.kind == KvBufferRegion::Kind::State) return {0, 0, rb, 1, rb, rb};
  if (end <= start) return {};
  const auto heads = static_cast<size_t>(source.shape[1]);
  const auto rows = static_cast<size_t>(source.shape[2]);
  if (end > rows || end > capacity)
    throw std::runtime_error("KvBuffer: copy exceeds the tensor or buffer capacity");
  // [1, heads, rows, head_size]: the window of every head, one strided copy.
  return {start * rb, start * rb, (end - start) * rb, heads, rows * rb, capacity * rb};
}

void CopyKvRows(KvBuffer& buffer, const std::vector<KvMirrorSource>& sources, size_t length,
                KvCopyDirection direction, bool in_place) {
  struct CopyBatch {
    explicit CopyBatch(const OrtMemoryInfo& info) : device_info{info} {}
    const OrtMemoryInfo& device_info;
    std::vector<std::unique_ptr<OrtValue>> views;  // Keep both sides alive until CopyTensors returns.
    std::vector<const OrtValue*> src;
    std::vector<OrtValue*> dst;
  };
  std::vector<CopyBatch> batches;
  const bool cpu = KvDevice(buffer.GetModel()).GetType() == DeviceType::CPU;
  const auto& cpu_info = buffer.GetModel().allocator_cpu_.GetInfo();
  const bool to_buffer = direction == KvCopyDirection::ToBuffer;
  for (const auto& source : sources) {
    // Aliased mappings need not have matching addresses. State tensors are always private.
    if (in_place && source.kind != KvBufferRegion::Kind::State) continue;
    auto* region = buffer.Host() + buffer.Region(source.name).offset;
    const auto range = KvMirrorRangeFor(source, buffer.Capacity(), 0, length);
    if (cpu) {
      auto* tensor = static_cast<uint8_t*>(source.value->GetTensorMutableRawData());
      ForEachRowOffset(range, [&](size_t tensor_offset, size_t buffer_offset) {
        auto* buffer_row = region + buffer_offset;
        auto* tensor_row = tensor + tensor_offset;
        std::memcpy(to_buffer ? buffer_row : tensor_row, to_buffer ? tensor_row : buffer_row, range.width);
      });
      continue;
    }

    // ORT requires one memory location per side of a batch. The KV tensors
    // come first and may be pinned, while recurrent state stays device-local.
    const auto& info = source.value->GetTensorMemoryInfo();
    if (batches.empty() || !(batches.back().device_info == info)) batches.emplace_back(info);
    auto& batch = batches.back();
    const int64_t shape[] = {static_cast<int64_t>(range.width)};
    ForEachRowOffset(range, [&](size_t tensor_offset, size_t buffer_offset) {
      auto view = source.value->CreateTensorView(tensor_offset, range.width, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      auto host = OrtValue::CreateTensor(cpu_info, region + buffer_offset, range.width, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
      batch.src.push_back(to_buffer ? view.get() : host.get());
      batch.dst.push_back(to_buffer ? host.get() : view.get());
      batch.views.push_back(std::move(view));
      batch.views.push_back(std::move(host));
    });
  }
  for (const auto& batch : batches) {
    if (!batch.src.empty()) GetOrtEnv().CopyTensors(batch.src, batch.dst);
  }
}

void KvBuffer::ValidateSources(const std::vector<KvMirrorSource>& sources, size_t length) const {
  if (sources.size() != regions_.size())
    throw std::runtime_error("KvBuffer: the generator's cache and state tensors do not match the buffer layout");
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto& source = sources[i];
    const auto& region = regions_[i];
    bool match = region.name == source.name && region.kind == source.kind && region.type == source.type;
    if (match && source.kind == KvBufferRegion::Kind::State) {
      match = region.shape == source.shape;
    } else if (match) {
      // Only the sequence dimension may differ between a private cache and the buffer.
      match = region.shape[1] == source.shape[1] && region.shape[3] == source.shape[3] &&
              length <= static_cast<size_t>(source.shape[2]) && length <= capacity_;
    }
    if (!match) throw std::runtime_error("KvBuffer: " + source.name + " does not match the buffer layout");
  }
}

KvMirror::KvMirror(State& state, std::shared_ptr<KvBuffer> buffer, std::vector<KvMirrorSource> sources)
    : state_{state}, buffer_{std::move(buffer)}, sources_{std::move(sources)} {
  buffer_->ValidateSources(sources_, 0);
  table_.assign((sizeof(KvMirrorTableHeader) + sources_.size() * sizeof(KvMirrorEntry)) / sizeof(uint64_t), 0);
  auto* header = Header();
  header->magic = kKvMirrorMagic;
  header->version = kKvMirrorVersion;
  header->entry_count = static_cast<uint32_t>(sources_.size());
  for (size_t i = 0; i < sources_.size(); ++i) {
    has_state_ = has_state_ || sources_[i].kind == KvBufferRegion::Kind::State;
    Entries()[i].device_base = sources_[i].value->GetTensorRawData();
    Entries()[i].host_base = buffer_->Host() + buffer_->Region(sources_[i].name).offset;
  }

  auto& device = KvDevice(state_.model_);
  ep_copies_ = device.SupportsDeviceKvMirror();
  if (ep_copies_) device.SetKvMirrorTable(state_, header);
}

void KvMirror::Detach() {
  if (ep_copies_) KvDevice(state_.model_).SetKvMirrorTable(state_, nullptr);
}

void KvMirror::BeforeRun(size_t start, size_t end) {
  const size_t capacity = buffer_->Capacity();
  if (start > end || end > capacity)
    throw std::runtime_error("KV mirror: positions [" + std::to_string(start) + ", " + std::to_string(end) +
                             ") do not fit the buffer capacity " + std::to_string(capacity));
  const bool more_chunks = end < target_length_;
  const bool copy_state = has_state_ && !more_chunks;
  if (copy_state) {
    // RecurrentState can swap the past and present tensors on each forward pass.
    auto current = state_.GetKvHandoff().CollectSources();
    buffer_->ValidateSources(current, end);
    sources_ = std::move(current);
  }
  for (size_t i = 0; i < sources_.size(); ++i) {
    const auto& source = sources_[i];
    auto& entry = Entries()[i];
    entry.copied = 0;
    if (source.kind == KvBufferRegion::Kind::State) {
      if (!copy_state) {
        entry.range = {};  // Only the final chunk's state survives.
        continue;
      }
      entry.device_base = source.value->GetTensorRawData();
    }
    entry.range = KvMirrorRangeFor(source, capacity, start, end);
  }
  buffer_->BeginWrite();
  covered_ = std::min(covered_, start);  // Rows from `start` on are rewritten
  run_start_ = start;
  run_end_ = end;
  state_length_ = 0;
  auto* header = Header();
  header->flags = more_chunks ? kKvMirrorMoreChunks : 0;
  header->active = 1;
}

void KvMirror::AfterRun() {
  Header()->active = 0;
  bool kv_copied = true;
  bool state_copied = has_state_ && !(Header()->flags & kKvMirrorMoreChunks);
  for (size_t i = 0; i < sources_.size(); ++i) {
    const auto& entry = Entries()[i];
    const auto& range = entry.range;
    if (!range.width || !range.height) continue;
    if (!ep_copies_) {
      const auto* tensor = static_cast<const uint8_t*>(entry.device_base);
      auto* buffer = static_cast<uint8_t*>(entry.host_base);
      ForEachRowOffset(range, [&](size_t tensor_offset, size_t buffer_offset) {
        std::memcpy(buffer + buffer_offset, tensor + tensor_offset, range.width);
      });
    } else if (!entry.copied) {
      // Export can recover missing state from the live tensors, but it requires continuous KV coverage.
      if (sources_[i].kind == KvBufferRegion::Kind::State)
        state_copied = false;
      else
        kv_copied = false;
    }
  }
  // A run without kKvMirrorMoreChunks returns after every copy has landed.
  if (kv_copied && covered_ == run_start_) covered_ = run_end_;
  state_length_ = state_copied ? run_end_ : 0;
}

}  // namespace Generators
