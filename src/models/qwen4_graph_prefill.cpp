// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Qwen3.8-Flash-Next NVFP4 (model.type "qwen4_graph"), fast prefill: shared weight pool, dense chunked prefill,
// dense -> packed state hand-off, batched KV-only head prefill. See qwen4_graph.h and tools/qwen4_graph/README.md.
#include "env_utils.h"
#include "generator/generators.h"
#include "logging.h"
#include "qwen4_graph.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

namespace Generators {

namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

float Bf16ToFloat(uint16_t bits) {
  const uint32_t widened = static_cast<uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

// Waits for the stream when an exception leaves the scope: a run that returned early may still write to what the scope owns.
struct DrainStreamOnException {
  Qwen4Plane& plane;
  void* stream;
  int exceptions{std::uncaught_exceptions()};
  ~DrainStreamOnException() {
    if (std::uncaught_exceptions() > exceptions) (void)plane.stream_sync(stream);
  }
};

// The arena gives memory back at the end of a run. A short run needs few buffers and KV pages before that.
constexpr size_t kReleaseRunTokens = 64;

// Expert-compaction wave of the ORT QMoE kernels for the dense prompt chunk of `m` rows that starts at `pos`.
int PromptChunkCompactExperts(size_t pos, size_t m) {
#if defined(_WIN32)
  (void)pos;
  (void)m;
  return 64;
#else
  return (pos + m <= 2048) ? (m <= 1024 ? 128 : 64) : 128;
#endif
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// Shared weight pool
// ------------------------------------------------------------------------------------------------
void Qwen4WeightPool::Cleanup() noexcept {
  for (auto& entry : entries_) {
    entry.value.reset();
    entry.gpu_mapped_value.reset();
    if (entry.owns_device_ptr && entry.ptr) {
      plane_.device_free(entry.ptr);
      entry.ptr = nullptr;
      entry.owns_device_ptr = false;
    }
  }
  for (void* p : registered_ranges_) plane_.host_unregister(p);
  registered_ranges_.clear();
  entries_.clear();
  file_mappings_.clear();
}

Qwen4WeightPool::Qwen4WeightPool(Qwen4Plane& plane, const std::filesystem::path& manifest_path,
                                 const std::filesystem::path& root, const OrtMemoryInfo& memory_info, int threads,
                                 bool host_map_embed)
    : plane_{plane},
      cpu_memory_info_{OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)} {
  Qwen4WeightPoolManifest manifest = ParseQwen4WeightPoolManifest(manifest_path);
  sessions_ = std::move(manifest.sessions);
  std::vector<bool> only_embed_consumer(manifest.entries.size(), false);
  if (host_map_embed) {
    std::vector<int> total_refs(manifest.entries.size(), 0);
    std::vector<int> embed_refs(manifest.entries.size(), 0);
    for (const auto& [_, bindings] : sessions_) {
      for (const auto& [tensor_name, pool_idx] : bindings) {
        if (pool_idx < total_refs.size()) {
          ++total_refs[pool_idx];
          if (tensor_name.find("embed_tokens") != std::string::npos) {
            ++embed_refs[pool_idx];
          }
        }
      }
    }
    for (size_t i = 0; i < manifest.entries.size(); ++i) {
      only_embed_consumer[i] = (total_refs[i] > 0 && total_refs[i] == embed_refs[i]);
    }
  }
  for (size_t i = 0; i < manifest.entries.size(); ++i) {
    auto& source = manifest.entries[i];
    Entry entry;
    entry.dtype = source.dtype;
    entry.offset = source.offset;
    entry.length = source.length;
    entry.shape = std::move(source.shape);
    entry.file = root / source.file;
    entry.placement = std::move(source.placement);
    entry.host_mapped = source.host_mapped || (entry.placement == "host_mapped");
    if (!entry.host_mapped && entry.placement == "device" && only_embed_consumer[i] &&
        entry.length >= (size_t{64} << 20)) {
      entry.placement = "host_mapped";
      entry.host_mapped = true;
      entry.auto_host_mapped = true;
    }
    entries_.push_back(std::move(entry));
  }

  const std::string cache_mib = GetEnv("ORT_QMOE_HOST_CACHE_MIB");
  const bool bounded_host_cache = !cache_mib.empty() && cache_mib != "0";
  bool pin_cpu_pool = false;
  GetEnv("ORTGENAI_PIN_CPU_POOL", pin_cpu_pool);
  if (bounded_host_cache && pin_cpu_pool)
    throw std::runtime_error("Bounded host cache cannot be combined with ORTGENAI_PIN_CPU_POOL");
  const auto start = Clock::now();
  std::vector<size_t> device_indices;
  std::map<std::filesystem::path, std::vector<std::pair<size_t, size_t>>> raw_ranges;
  constexpr size_t kPage = 4096;

  try {
    for (size_t idx = 0; idx < entries_.size(); ++idx) {
      auto& entry = entries_[idx];
      if (entry.placement == "cpu" || entry.placement == "host_mapped" || entry.host_mapped) {
        auto key = std::make_pair(entry.file, false);
        auto it = file_mappings_.find(key);
        if (it == file_mappings_.end()) {
          it = file_mappings_.emplace(key, std::make_unique<Qwen4FileMapping>(plane_, entry.file, false)).first;
        }
        Qwen4FileMapping& mapping = *it->second;
        if (entry.offset > mapping.size() || entry.length > mapping.size() - entry.offset) {
          throw std::runtime_error("qwen4_graph: weight pool entry exceeds mapped file size: " + entry.file.string());
        }
        entry.ptr = mapping.data() + entry.offset;
        entry.owns_device_ptr = false;
        const size_t aligned_start = (static_cast<size_t>(entry.offset) / kPage) * kPage;
        const size_t aligned_end =
            std::min(mapping.size(), ((static_cast<size_t>(entry.offset + entry.length) + kPage - 1) / kPage) * kPage);
#if defined(_WIN32)
        const bool skip_large_cpu_pin = (bounded_host_cache || (sessions_.count("dense") == 0 && !pin_cpu_pool));
#else
        const bool skip_large_cpu_pin = bounded_host_cache;
#endif
        if (aligned_end > aligned_start &&
            !(skip_large_cpu_pin && entry.placement == "cpu" && entry.length >= (size_t{1} << 20))) {
          raw_ranges[entry.file].emplace_back(aligned_start, aligned_end);
          entry.pinned = true;
        }
        if (entry.placement == "host_mapped" || entry.host_mapped) {
          host_mapped_bytes += entry.length;
          entry.value = OrtValue::CreateTensor(memory_info, entry.ptr, static_cast<size_t>(entry.length), entry.shape,
                                               static_cast<ONNXTensorElementDataType>(entry.dtype));
        } else {
          cpu_bytes += entry.length;
          entry.value = OrtValue::CreateTensor(*cpu_memory_info_, entry.ptr, static_cast<size_t>(entry.length),
                                               entry.shape, static_cast<ONNXTensorElementDataType>(entry.dtype));
          entry.gpu_mapped_value = OrtValue::CreateTensor(memory_info, entry.ptr, static_cast<size_t>(entry.length),
                                                          entry.shape,
                                                          static_cast<ONNXTensorElementDataType>(entry.dtype));
        }
      } else {
        void* p = nullptr;
        plane_.Check(plane_.device_alloc(&p, std::max<uint64_t>(entry.length, 16)), "cudaMalloc(weight pool)");
        entry.ptr = static_cast<uint8_t*>(p);
        entry.owns_device_ptr = true;
        bytes += entry.length;
        entry.value = OrtValue::CreateTensor(memory_info, entry.ptr, static_cast<size_t>(entry.length), entry.shape,
                                             static_cast<ONNXTensorElementDataType>(entry.dtype));
        device_indices.push_back(idx);
      }
    }

    // Register only the merged page-aligned active subranges of cpu/host_mapped files for UVA access. Cleanup() releases
    // only the ranges it can see, so the room to record them is reserved up front: a failed push_back after a successful
    // registration would leave that range registered for good. Merging never makes more ranges than there are intervals.
    size_t range_bound = 0;
    for (const auto& file_ranges : raw_ranges) range_bound += file_ranges.second.size();
    registered_ranges_.reserve(range_bound);
    for (auto& [file, intervals] : raw_ranges) {
      if (intervals.empty()) continue;
      std::sort(intervals.begin(), intervals.end());
      std::vector<std::pair<size_t, size_t>> merged;
      for (const auto& iv : intervals) {
        if (merged.empty() || iv.first > merged.back().second) {
          merged.push_back(iv);
        } else {
          merged.back().second = std::max(merged.back().second, iv.second);
        }
      }
      uint8_t* base = file_mappings_.at({file, false})->data();
      for (const auto& [lo, hi] : merged) {
        void* p = base + lo;
        file_mappings_.at({file, false})->PrepareNumaRange(lo, hi - lo);
#if defined(_WIN32)
        if (plane_.host_register(p, hi - lo, 2 | 8) == 0) {
          registered_ranges_.push_back(p);
        } else if (sessions_.count("dense") > 0) {
          plane_.Check(plane_.host_register(p, hi - lo, 2 | 8), "cudaHostRegister(weight pool range)");
          registered_ranges_.push_back(p);
        }
#else
        plane_.Check(plane_.host_register(p, hi - lo, 2 | 8), "cudaHostRegister(weight pool range)");
        registered_ranges_.push_back(p);
#endif
      }
    }
    // A host-mapped initializer reaches ORT as a CUDA tensor, so it needs the device alias of its registered range:
    // without one the graph would read through the raw host address. CPU-placed initializers only use an alias for the
    // dense session, and only when their whole range is registered (the alias of the page they start on says nothing
    // about the rest); without one they stay plain CPU tensors (see AddTo).
    for (size_t idx = 0; idx < entries_.size(); ++idx) {
      Entry& entry = entries_[idx];
      const bool host_mapped = entry.placement == "host_mapped" || entry.host_mapped;
      if (!host_mapped && entry.placement != "cpu") continue;
      if (!host_mapped && !entry.pinned) {
        entry.gpu_mapped_value.reset();
        continue;
      }
      void* dev_ptr = nullptr;
      const bool has_alias = plane_.host_get_device_pointer != nullptr &&
                             plane_.host_get_device_pointer(&dev_ptr, entry.ptr, 0) == 0 && dev_ptr != nullptr;
      if (!has_alias) {
        if (host_mapped) {
          if (entry.auto_host_mapped) {
            void* p = nullptr;
            plane_.Check(plane_.device_alloc(&p, std::max<uint64_t>(entry.length, 16)), "cudaMalloc(weight pool fallback)");
            entry.ptr = static_cast<uint8_t*>(p);
            entry.owns_device_ptr = true;
            entry.placement = "device";
            entry.host_mapped = false;
            entry.auto_host_mapped = false;
            host_mapped_bytes -= entry.length;
            bytes += entry.length;
            entry.value = OrtValue::CreateTensor(memory_info, entry.ptr, static_cast<size_t>(entry.length), entry.shape,
                                                 static_cast<ONNXTensorElementDataType>(entry.dtype));
            device_indices.push_back(idx);
            continue;
          }
          throw std::runtime_error("qwen4_graph: no device address for the host-mapped weight pool entry " +
                                   std::to_string(idx) + " of " + entry.file.string() +
                                   ": its range is not registered with CUDA as mapped memory");
        }
        entry.gpu_mapped_value.reset();
        continue;
      }
      if (dev_ptr == entry.ptr) continue;  // unified addressing: the host address is the device address
      if (host_mapped) {
        entry.value = OrtValue::CreateTensor(memory_info, dev_ptr, static_cast<size_t>(entry.length), entry.shape,
                                             static_cast<ONNXTensorElementDataType>(entry.dtype));
      } else {
        entry.gpu_mapped_value =
            OrtValue::CreateTensor(memory_info, dev_ptr, static_cast<size_t>(entry.length), entry.shape,
                                   static_cast<ONNXTensorElementDataType>(entry.dtype));
      }
    }
  } catch (...) {
    Cleanup();
    throw;
  }

  // Copy the device-placed files in parallel: pinned staging buffer per worker, unbuffered reads from the page cache,
  // async H2D on a private stream.
  constexpr size_t kStage = size_t{64} << 20;
  // CUDA's current device is per thread: a worker starts on device 0 whatever the thread that created the pool selected.
  const int device_id = memory_info.GetDeviceId();
  std::atomic<size_t> next{0};
  std::mutex error_mutex;
  std::string error;
  auto worker = [&]() {
    void* stage = nullptr;
    void* stream = nullptr;
    std::map<std::filesystem::path, std::ifstream> files;
    try {
      plane_.Check(plane_.set_device(device_id), "cudaSetDevice(weight pool worker)");
      plane_.Check(plane_.host_alloc(&stage, kStage), "cudaHostAlloc(pool stage)");
      plane_.Check(plane_.stream_create(&stream), "cudaStreamCreate");
      for (size_t k = next.fetch_add(1); k < device_indices.size(); k = next.fetch_add(1)) {
        Entry& entry = entries_[device_indices[k]];
        auto [found, inserted] = files.try_emplace(entry.file);
        std::ifstream& file = found->second;
        if (inserted) {
          file.rdbuf()->pubsetbuf(nullptr, 0);
          file.open(entry.file, std::ios::binary);
        }
        if (!file) throw std::runtime_error("qwen4_graph: cannot open the weight file " + entry.file.string());
        for (uint64_t done = 0; done < entry.length;) {
          const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, entry.length - done));
          file.clear();
          file.seekg(static_cast<std::streamoff>(entry.offset + done));
          file.read(static_cast<char*>(stage), static_cast<std::streamsize>(n));
          if (static_cast<size_t>(file.gcount()) != n)
            throw std::runtime_error("qwen4_graph: short read of the weight file " + entry.file.string());
          plane_.Check(plane_.memcpy_h2d(entry.ptr + done, stage, n, stream), "weight upload");
          plane_.Check(plane_.stream_sync(stream), "weight upload sync");
          done += n;
        }
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (error.empty()) error = e.what();
      next.store(device_indices.size());
    }
    if (stream) plane_.stream_destroy(stream);
    if (stage) plane_.host_free(stage);
  };
  if (!device_indices.empty()) {
    std::vector<std::thread> workers;
    const int active_threads = std::min<int>(std::max(1, threads), static_cast<int>(device_indices.size()));
    std::exception_ptr launch_exception;
    try {
      workers.reserve(active_threads);
      for (int t = 0; t < active_threads; ++t) workers.emplace_back(worker);
    } catch (...) {
      launch_exception = std::current_exception();
      next.store(device_indices.size());
    }
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    if (launch_exception) {
      Cleanup();
      std::rethrow_exception(launch_exception);
    }
  }
  if (!error.empty()) {
    Cleanup();
    throw std::runtime_error(error);
  }
  seconds = SecondsSince(start);
  if (g_log.enabled)
    Log("qwen4_graph") << "weight pool: " << entries_.size() << " initializers, device=" << bytes / double(1 << 30)
                       << " GiB, cpu=" << cpu_bytes / double(1 << 30)
                       << " GiB, host_mapped=" << host_mapped_bytes / double(1 << 30) << " GiB in " << seconds << " s"
                       << std::endl;
}

Qwen4WeightPool::~Qwen4WeightPool() { Cleanup(); }

size_t Qwen4WeightPool::AddTo(OrtSessionOptions& options, const std::string& label) const {
  auto it = sessions_.find(label);
  if (it == sessions_.end() && (label == "head_r2" || label == "mtp" || label == "drafter")) {
    for (const char* alt : {"mtp", "drafter", "head_r2"}) {
      it = sessions_.find(alt);
      if (it != sessions_.end()) break;
    }
  }
  if (it == sessions_.end()) return 0;
  const bool use_gpu_mapped = (label == "dense");
  for (const auto& [name, id] : it->second) {
    const Entry& entry = entries_[id];
    const OrtValue& val = (use_gpu_mapped && entry.gpu_mapped_value) ? *entry.gpu_mapped_value : *entry.value;
    options.AddInitializer(name.c_str(), val);
  }
  return it->second.size();
}

bool Qwen4WeightPool::Supplies(const std::string& name) const {
  return std::any_of(sessions_.begin(), sessions_.end(), [&](const auto& session) {
    return std::any_of(session.second.begin(), session.second.end(),
                       [&](const auto& initializer) { return initializer.first == name; });
  });
}

// ------------------------------------------------------------------------------------------------
// QSA constants
// ------------------------------------------------------------------------------------------------
Qwen4QsaConstants::Qwen4QsaConstants(Qwen4Plane& plane, const std::filesystem::path& index_path,
                                     const std::filesystem::path& root, void* stream) {
  const Qwen4QsaConstantsDescription description = ParseQwen4QsaConstantsIndex(index_path);
  if (description.width <= 0 || description.width > 128 || (description.width % 2) != 0)
    throw std::runtime_error("qwen4_graph: invalid QSA RoPE width in " + index_path.string());
  epsilon = description.epsilon;
  target.width = head.width = description.width;
  std::ifstream data(root / description.file, std::ios::binary | std::ios::ate);
  if (!data) throw std::runtime_error("qwen4_graph: cannot open the QSA constants data " + description.file);
  const auto end_pos = data.tellg();
  if (end_pos <= 0) throw std::runtime_error("qwen4_graph: empty QSA constants data " + description.file);
  const size_t total = static_cast<size_t>(end_pos);
  std::vector<uint8_t> host(total);
  data.seekg(0);
  data.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(total));
  if (static_cast<size_t>(data.gcount()) != total)
    throw std::runtime_error("qwen4_graph: short read of the QSA constants data " + description.file);
  buffer_ = PlaneBuffer(plane, total, stream);
  plane.Check(plane.memcpy_h2d(buffer_.data(), host.data(), total, stream), "QSA constants upload");
  plane.Check(plane.stream_sync(stream), "QSA constants sync");  // `host` dies here
  const size_t rope_row_bytes = static_cast<size_t>(description.width) * 2;
  // The kernels read cos, sin and knorm as bf16 and kscale and vscale as fp32, so a constant that does not start on an
  // element boundary would be read through a misaligned pointer.
  const auto require_alignment = [](const auto& item, const uint8_t* ptr, size_t alignment) {
    if (reinterpret_cast<std::uintptr_t>(ptr) % alignment != 0)
      throw std::runtime_error("qwen4_graph: QSA constant " + item.name + " at offset " + std::to_string(item.offset) +
                               " is not aligned to " + std::to_string(alignment) + " bytes");
  };
  for (const auto& item : description.items) {
    if (item.bytes == 0 || item.offset > total || item.bytes > total - item.offset)
      throw std::runtime_error("qwen4_graph: QSA constant outside of the data file: " + item.name);
    if (item.set != "target" && item.set != "head")
      throw std::runtime_error("qwen4_graph: unknown QSA constant set: " + item.set);
    Set& set = item.set == "head" ? head : target;
    const uint8_t* ptr = buffer_.data() + item.offset;
    if (item.name == "cos" || item.name == "sin") {
      if ((item.bytes % rope_row_bytes) != 0)
        throw std::runtime_error("qwen4_graph: QSA RoPE table byte size is not a multiple of width: " + item.name);
      require_alignment(item, ptr, sizeof(uint16_t));
      const size_t rows = item.bytes / rope_row_bytes;
      if (item.name == "cos") {
        set.cos = ptr;
        set.cos_rows = rows;
      } else {
        set.sin = ptr;
        set.sin_rows = rows;
      }
    } else if (item.name.rfind("knorm.", 0) == 0) {
      if (item.bytes != 128 * 2)
        throw std::runtime_error("qwen4_graph: unexpected QSA knorm byte size: " + item.name);
      require_alignment(item, ptr, sizeof(uint16_t));
      set.knorm[std::stoi(item.name.substr(6))] = ptr;
    } else if (item.name.rfind("kscale.", 0) == 0 || item.name.rfind("vscale.", 0) == 0) {
      // Both quantized-KV hand-off paths read one fp32 scale per channel of the 2 KV heads x 256 channels.
      if (item.bytes != Qwen4QsaConstants::kKvScaleCount * sizeof(float))
        throw std::runtime_error("qwen4_graph: a QSA KV scale must hold exactly " +
                                 std::to_string(Qwen4QsaConstants::kKvScaleCount) + " floats: " + item.name);
      require_alignment(item, ptr, sizeof(float));
      const bool is_key = item.name[0] == 'k';
      const int layer = std::stoi(item.name.substr(7));
      (is_key ? set.kscale : set.vscale)[layer] = ptr;
      std::vector<float>& values = (is_key ? set.host_kscale : set.host_vscale)[layer];
      values.resize(Qwen4QsaConstants::kKvScaleCount);
      std::memcpy(values.data(), host.data() + item.offset, item.bytes);
    }
  }
  if (!target.cos || !target.sin || !head.cos || !head.sin || target.knorm.empty() || head.knorm.empty())
    throw std::runtime_error("qwen4_graph: incomplete QSA constants " + index_path.string());
}

void Qwen4QsaConstants::Set::RequireRopePositions(size_t blocks, const char* set_name) const {
  if (blocks == 0) return;
  const size_t required_rows = (blocks - 1) * static_cast<size_t>(kQwen4IndexKeyRatio) + 1;
  if (cos_rows < required_rows || sin_rows < required_rows) {
    throw std::runtime_error(std::string("qwen4_graph: QSA ") + set_name +
                             " RoPE tables have too few rows (cos=" + std::to_string(cos_rows) +
                             ", sin=" + std::to_string(sin_rows) + ", required=" + std::to_string(required_rows) +
                             ") for " + std::to_string(blocks) + " pooled blocks");
  }
}

// ------------------------------------------------------------------------------------------------
// Fast prefill state
// ------------------------------------------------------------------------------------------------

namespace {

constexpr int kRatio = kQwen4IndexKeyRatio;  // PackedQSAIndexer pooling ratio

// The prefill graphs that take inputs_embeds get them from the CPU embedding session (RunCpuEmbedding).
void RequireCpuEmbeddingSession(const Qwen4GraphModel& model) {
  if (!model.session_embedding_)
    throw std::runtime_error(
        "qwen4_graph: the prefill graphs take inputs_embeds, which the CPU embedding session computes, but "
        "model.embedding.filename is not configured");
}

int LayerOf(const std::string& name) {
  const size_t first = name.find('.');
  const size_t second = name.find('.', first + 1);
  return std::stoi(name.substr(first + 1, second - first - 1));
}

std::string TailOf(const std::string& name) {
  const size_t first = name.find('.');
  const size_t second = name.find('.', first + 1);
  return name.substr(second + 1);
}

}  // namespace

size_t Qwen4DenseLogitsElementBytes(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      return sizeof(uint16_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return sizeof(float);
    default:
      throw std::runtime_error("qwen4_graph: the dense prefill logits must be bfloat16 or float32, got element type " +
                               std::to_string(static_cast<int>(type)));
  }
}

int Qwen4ArgmaxLogits(const void* row, ONNXTensorElementDataType type, size_t count) {
  const size_t element_bytes = Qwen4DenseLogitsElementBytes(type);
  const auto* bytes = static_cast<const uint8_t*>(row);
  int best = 0;
  float best_value = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    float v;
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      std::memcpy(&v, bytes + i * element_bytes, sizeof(v));
    } else {
      uint16_t bits;
      std::memcpy(&bits, bytes + i * element_bytes, sizeof(bits));
      v = Bf16ToFloat(bits);
    }
    if (v > best_value) {
      best_value = v;
      best = static_cast<int>(i);
    }
  }
  return best;
}

bool Qwen4GraphEngine::CanUseDevicePrefillEmbedding() const noexcept {
  return (plane_.embed_gather != nullptr || (!model_.embed_is_int8_ && plane_.embed_rows != nullptr)) &&
         model_.embed_mapping_ != nullptr;
}

void Qwen4GraphEngine::BuildFastPrefill() {
  const auto& q = model_.config_->model.qwen4_graph;
  auto fast = std::make_unique<FastPrefillState>();
  const bool device_prefill_embed = CanUseDevicePrefillEmbedding();
  if (!model_.session_dense_) {
    const bool dflash = !model_.config_->model.dflash2.filename.empty();
    if (!model_.session_target_ || (!dflash && !model_.session_head_r2_))
      throw std::runtime_error("qwen4_graph: unified prefill requires target and head_r2 sessions");
    fast->unified = true;
    fast->dense = model_.session_target_.get();
    fast->head_kv = model_.session_head_r2_.get();
    fast->dense_info.Add(*fast->dense);
    if (fast->head_kv) fast->head_kv_info.Add(*fast->head_kv);
    const bool offload_elastic = (!elastic_store_kv_.empty() || !elastic_shared_index_.empty()) &&
                                 ParseQwen4MoeOffloadSettings(model_.config_->model.decoder.session_options.config_entries).enabled;
    const std::string env_chunk = GetQwen4Env("PREFILL_CHUNK");
    fast->chunk = ResolveQwen4FastPrefillChunk(q, capacity_, /*unified=*/true, offload_elastic,
                                               env_chunk.empty() ? 0 : std::atoi(env_chunk.c_str()));
    if (fast->chunk < 1 || fast->chunk > capacity_) throw std::runtime_error("qwen4_graph: invalid prefill.chunk");
    fast->min_chunk = grow_kv_ahead_ ? std::min(q.prefill.min_chunk.value_or(fast->chunk), fast->chunk) : fast->chunk;
    fast->dense_inputs = fast->dense->GetInputNames();
    fast->dense_outputs = fast->dense->GetOutputNames();
    const size_t slots = std::max<size_t>(static_cast<size_t>(capacity_) + 8, static_cast<size_t>(fast->chunk));
    {
      std::vector<int64_t> ones(slots, 1);
      fast->ones = PlaneBuffer(plane_, slots * 8, stream_);
      plane_.Check(plane_.memcpy_h2d(fast->ones.data(), ones.data(), slots * 8, stream_), "ones");
      SyncStream();
    }
    fast->idx = PlaneBuffer(plane_, 256, stream_);
    fast->ples = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * ple_width_ * 2, stream_);
    fast->scratch = PlaneBuffer(plane_, 4096, stream_);
    if (max_batch_ > 1) {
      fast->batch_ids = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * sizeof(int64_t), stream_);
      fast->batch_pos = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * sizeof(int64_t), stream_);
      fast->batch_stage = PlaneHostBuffer(plane_, 128 * sizeof(int64_t));
      if (dflash) {
        fast->batch_aux = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * dflash_width_ * 2, stream_);
      }
    }
    const bool any_inputs_embeds =
        fast->dense_info.HasInput("inputs_embeds") ||
        (model_.dual_gpu_ && model_.stage0_session_info_.HasInput("inputs_embeds")) ||
        (fast->head_kv && fast->head_kv_info.HasInput("inputs_embeds"));
    if (any_inputs_embeds) {
      const size_t max_emb_bytes =
          static_cast<size_t>(fast->chunk) * static_cast<size_t>(model_.config_->model.decoder.hidden_size) * 2;
      fast->embeds = PlaneBuffer(plane_, max_emb_bytes, stream_);
      if (!device_prefill_embed || stage0_) {
        RequireCpuEmbeddingSession(model_);
        fast->embeds_host = PlaneHostBuffer(plane_, max_emb_bytes);
      }
    }
    if (stage0_) {
      fast->stage0_dense = model_.session_target_stage0_.get();
      fast->stage0_dense_info.Add(*fast->stage0_dense);
      fast->stage0_inputs = fast->stage0_dense->GetInputNames();
      fast->stage0_outputs = fast->stage0_dense->GetOutputNames();
      fast->stage0_tokens = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * 8, stage0_->stream, stage0_->device_id);
      fast->stage0_arange64 = PlaneBuffer(plane_, slots * 8, stage0_->stream, stage0_->device_id);
      fast->stage0_ones = PlaneBuffer(plane_, slots * 8, stage0_->stream, stage0_->device_id);
      fast->stage0_idx = PlaneBuffer(plane_, 64, stage0_->stream, stage0_->device_id);
      fast->stage0_ples =
          PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * ple_width_ * 2, stage0_->stream, stage0_->device_id);
      if (any_inputs_embeds) {
        const size_t max_emb_bytes =
            static_cast<size_t>(fast->chunk) * static_cast<size_t>(model_.config_->model.decoder.hidden_size) * 2;
        fast->stage0_embeds = PlaneBuffer(plane_, max_emb_bytes, stage0_->stream, stage0_->device_id);
        ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(s0 embeds upload event)"};
        fast->ev_s0_embeds_uploaded = PlaneEvent{plane_, stage0_->device_id};
      }
      {
        std::vector<int64_t> ones_h(slots, 1), ar64_h(slots);
        for (size_t i = 0; i < slots; ++i) ar64_h[i] = static_cast<int64_t>(i);
        ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 fast init)"};
        plane_.Check(plane_.memcpy_h2d(fast->stage0_ones.data(), ones_h.data(), slots * 8, stage0_->stream), "s0 ones");
        plane_.Check(plane_.memcpy_h2d(fast->stage0_arange64.data(), ar64_h.data(), slots * 8, stage0_->stream),
                     "s0 arange64");
        plane_.Check(plane_.stream_sync(stage0_->stream), "s0 fast init sync");
      }
      size_t max_br = 0;
      for (const auto& bspec : model_.bridge_specs_) {
        max_br = ((max_br + 255) & ~size_t{255}) + bspec.BytesFor(1, fast->chunk);
      }
      max_br = ((std::max<size_t>(max_br, 256) + 255) & ~size_t{255});
      fast->prefill_bridge_total_bytes = max_br;
      bool enable_pipe_prefill = true;
      GetQwen4Env("PIPELINE_PREFILL", enable_pipe_prefill);
      if (!enable_pipe_prefill) {
        fast->stage0_bridge_out = PlaneBuffer(plane_, max_br, stage0_->stream, stage0_->device_id);
        fast->stage1_bridge_in = PlaneBuffer(plane_, max_br, stream_, stage1_device_id_);
      }
      if (enable_pipe_prefill) {
        const int pipe_cap = fast->chunk;
        const size_t pipe_br = max_br;
        fast->pipe_ple_ctx = PlaneBuffer(plane_, 64, stream_, stage1_device_id_);
        for (int b = 0; b < 2; ++b) {
          fast->pipe_idx[b] = PlaneBuffer(plane_, 64, stream_, stage1_device_id_);
          fast->pipe_ples[b] =
              PlaneBuffer(plane_, static_cast<size_t>(pipe_cap) * ple_width_ * 2, stream_, stage1_device_id_);
          fast->pipe_stage1_bridge_in[b] = PlaneBuffer(plane_, pipe_br, stream_, stage1_device_id_);
          fast->pipe_stage0_tokens[b] =
              PlaneBuffer(plane_, static_cast<size_t>(pipe_cap) * 8, stage0_->stream, stage0_->device_id);
          fast->pipe_stage0_idx[b] = PlaneBuffer(plane_, 64, stage0_->stream, stage0_->device_id);
          fast->pipe_stage0_ples[b] =
              PlaneBuffer(plane_, static_cast<size_t>(pipe_cap) * ple_width_ * 2, stage0_->stream, stage0_->device_id);
          fast->pipe_stage0_bridge_out[b] = PlaneBuffer(plane_, pipe_br, stage0_->stream, stage0_->device_id);
          if (any_inputs_embeds) {
            const size_t pipe_emb_bytes =
                static_cast<size_t>(pipe_cap) * static_cast<size_t>(model_.config_->model.decoder.hidden_size) * 2;
            fast->pipe_embeds[b] = PlaneBuffer(plane_, pipe_emb_bytes, stream_, stage1_device_id_);
            fast->pipe_stage0_embeds[b] =
                PlaneBuffer(plane_, pipe_emb_bytes, stage0_->stream, stage0_->device_id);
          }
          {
            ScopedPlaneDevice s1_guard{plane_, stage1_device_id_, "cudaSetDevice(pipe s1 event)"};
            fast->ev_s0_inputs_ready[b] = PlaneEvent{plane_, stage1_device_id_};
          }
          {
            ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(pipe s0 event)"};
            fast->ev_s0_bridge_ready[b] = PlaneEvent{plane_, stage0_->device_id};
          }
        }
        fast->stage0_run_options = OrtRunOptions::Create();
        fast->stage0_run_options->AddConfigEntry("gpu_graph_id", "-1");
        FastPrefillState* raw_fast = fast.get();
        fast->s0_worker = std::thread([raw_fast]() {
          for (;;) {
            std::function<void()> task;
            {
              std::unique_lock<std::mutex> lk(raw_fast->s0_worker_mu);
              raw_fast->s0_worker_cv.wait(lk, [raw_fast]() { return raw_fast->s0_stop || raw_fast->s0_busy; });
              if (raw_fast->s0_stop && !raw_fast->s0_busy) return;
              task = std::move(raw_fast->s0_task);
            }
            std::exception_ptr err;
            try {
              if (task) task();
            } catch (...) {
              err = std::current_exception();
            }
            {
              std::lock_guard<std::mutex> lk(raw_fast->s0_worker_mu);
              raw_fast->s0_error = err;
              raw_fast->s0_busy = false;
            }
            raw_fast->s0_done_cv.notify_all();
          }
        });
      }
    }
    if (d_prompt_hidden_.size() == 0)
      d_prompt_hidden_ = PlaneBuffer(plane_, (dflash ? size_t(fast->chunk) : slots) * hidden_width_ * 2, stream_);
    SyncStream();
    fast->run_options = OrtRunOptions::Create();
    fast->run_options->AddConfigEntry("gpu_graph_id", "-1");
    if (grow_kv_ahead_) {
      fast->no_wait_run_options = OrtRunOptions::Create();
      fast->no_wait_run_options->AddConfigEntry("gpu_graph_id", "-1");
      fast->no_wait_run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
    if (fast->min_chunk < fast->chunk) {
      prompt_memory_.release_run_options = OrtRunOptions::Create();
      prompt_memory_.release_run_options->AddConfigEntry("gpu_graph_id", "-1");
      const std::string arena = "gpu:" + std::to_string(model_.p_device_->GetDeviceId(nullptr));
      prompt_memory_.release_run_options->AddConfigEntry("memory.enable_memory_arena_shrinkage", arena.c_str());
    }
    fast_ = std::move(fast);
    return;
  }
  if (!model_.session_dense_ || !model_.session_head_kv_ || !model_.qsa_constants_)
    throw std::runtime_error("qwen4_graph: prefill.enabled requires the dense, head_kv sessions and the QSA constants");
  fast->dense = model_.session_dense_.get();
  fast->head_kv = model_.session_head_kv_.get();
  fast->dense_info.Add(*fast->dense);
  fast->head_kv_info.Add(*fast->head_kv);
  fast->chunk = ResolveQwen4FastPrefillChunk(q, capacity_, /*unified=*/false, /*offload_elastic=*/false, 0);
  fast->consts = model_.qsa_constants_.get();
  if (fast->chunk < 1 || fast->chunk > capacity_) throw std::runtime_error("qwen4_graph: invalid prefill.chunk");
  fast->dense_inputs = fast->dense->GetInputNames();
  fast->dense_outputs = fast->dense->GetOutputNames();
  for (const auto& name : fast->dense_inputs) {
    if (name.rfind("past_key_values.", 0) != 0) continue;
    const auto type = fast->dense_info.GetInputDataType(name);
    const auto shape = fast->dense_info.GetInputShape(name);
    const auto it = store_.find(name);
    if (it != store_.end()) {
      RequireQwen4DenseHandoffStore(name, it->second->type, store_slot_shape_.at(name), type, shape);
    } else {
      RequireQwen4DenseHandoffStore(name, type, shape, type, shape);
    }
  }
  for (const auto& [name, tensor] : store_) {
    if (name != "past_position_ids" && !fast->dense_info.HasInput(name)) {
      throw std::runtime_error("qwen4_graph: the dense prefill session has no \"" + name +
                               "\" input to hand off into the decode store");
    }
  }
  if (prefill_head_) {
    const auto& key = head_store_.at("past_key_values.0.key");
    const auto& value = head_store_.at("past_key_values.0.value");
    const bool has_side_plane = head_store_.count("past_key_values.0.key_side") != 0 ||
                                head_store_.count("past_key_values.0.value_side") != 0;
    RequireQwen4HeadPrefillStore({key->type, value->type, key->shape, value->shape, has_side_plane,
                                  fast->head_kv_info.GetOutputDataType("key"),
                                  fast->head_kv_info.GetOutputDataType("value")});
  }
  if (fast->dense_info.HasOutput("logits")) Qwen4DenseLogitsElementBytes(fast->dense_info.GetOutputDataType("logits"));

  const size_t slots = static_cast<size_t>(capacity_) + 8;
  {
    std::vector<int64_t> ones(slots, 1);
    fast->ones = PlaneBuffer(plane_, slots * 8, stream_);
    plane_.Check(plane_.memcpy_h2d(fast->ones.data(), ones.data(), slots * 8, stream_), "ones");
    SyncStream();
  }
  fast->idx = PlaneBuffer(plane_, 8, stream_);
  fast->ples = PlaneBuffer(plane_, static_cast<size_t>(fast->chunk) * ple_width_ * 2, stream_);
  fast->raw_keys = PlaneBuffer(plane_, slots * 128 * 2, stream_);
  fast->scratch = PlaneBuffer(plane_, 256, stream_);
  if (fast->dense_info.HasInput("inputs_embeds") || fast->head_kv_info.HasInput("inputs_embeds")) {
    RequireCpuEmbeddingSession(model_);
    const size_t max_emb_bytes =
        static_cast<size_t>(fast->chunk) * static_cast<size_t>(model_.config_->model.decoder.hidden_size) * 2;
    fast->embeds = PlaneBuffer(plane_, max_emb_bytes, stream_);
    fast->embeds_host = PlaneHostBuffer(plane_, max_emb_bytes);
  }
  if (d_prompt_hidden_.size() == 0) d_prompt_hidden_ = PlaneBuffer(plane_, slots * hidden_width_ * 2, stream_);

  // Initial dense state: zero-length KV / index keys / positions, zero recurrent and conv states.
  const auto& info = fast->dense_info;
  for (const auto& name : fast->dense_inputs) {
    if (name != "past_position_ids" && name.rfind("past_key_values.", 0) != 0) continue;
    std::vector<int64_t> shape = info.GetInputShape(name);
    const std::string tail = name == "past_position_ids" ? "positions" : TailOf(name);
    for (int64_t& d : shape)
      if (d <= 0) d = 1;
    if (tail == "positions")
      shape = {1, 0};
    else if (tail == "key" || tail == "value")
      shape[2] = 0;
    else if (tail == "index_key")
      shape[1] = 0;
    const auto type = info.GetInputDataType(name);
    size_t elements = 1;
    for (int64_t d : shape) elements *= static_cast<size_t>(d);
    const size_t bytes = elements * Ort::SizeOf(type);
    fast->zero_buffers.emplace_back(plane_, std::max<size_t>(bytes, 16), stream_);
    fast->initial[name] = OrtValue::CreateTensor(*memory_info_, fast->zero_buffers.back().data(), bytes, shape, type);
  }
  SyncStream();
  fast->run_options = OrtRunOptions::Create();
  // The chunk shapes and buffer addresses change from run to run, so these sessions must never capture or replay a CUDA
  // graph, even when their own provider options enable it (as in the unified path above).
  fast->run_options->AddConfigEntry("gpu_graph_id", "-1");
  const std::string shrink_cfg = "gpu:" + std::to_string(model_.p_device_->GetDeviceId(nullptr));
  fast->run_options->AddConfigEntry("memory.enable_memory_arena_shrinkage", shrink_cfg.c_str());
  fast_ = std::move(fast);
}

void Qwen4GraphEngine::ShutdownFastPrefillPipeline() noexcept {
  if (!fast_) return;
  fast_->StopWorker();
  for (int b = 0; b < 2; ++b) {
    fast_->ev_s0_inputs_ready[b].reset();
    fast_->ev_s0_bridge_ready[b].reset();
  }
  fast_->ev_s0_embeds_uploaded.reset();
}

std::vector<int64_t> Qwen4GraphEngine::PromptIndexKeyShape(const std::string& name, size_t end) const {
  const auto& slot_shape = shared_slot_shape_.at(name);
  return symbolic_index_capacity_ && !stage0_ ? Qwen4PromptIndexKeyShape(slot_shape, end) : slot_shape;
}

void Qwen4GraphEngine::FastReset() {
  if (!fast_) return;
  fast_->states.clear();
  fast_->logits.reset();
  fast_->dense_length = 0;
}

// One call = whole chunk loop over `tokens`, continuing the dense state of earlier calls (chunked AppendTokens).
void Qwen4GraphEngine::FastAppendSlot(int slot, std::span<const int32_t> tokens) {
  auto next_ple_tokens = std::exchange(pending_prefill_ple_tokens_, {});
  const int64_t next_ple_ctx0 = pending_prefill_ple_ctx0_;
  const int64_t next_ple_ctx1 = pending_prefill_ple_ctx1_;
  FastPrefillState& f = *fast_;
  if (slot_decode_started_[slot]) throw std::logic_error("qwen4_graph: PrefillChunkSlot after decoding started");
  const size_t n = tokens.size();
  if (n == 0) throw std::logic_error("qwen4_graph: empty prefill chunk");
  ValidateQwen4PromptTokens(tokens, vocab_);
  slot_ledgers_[slot].RequireRoom(n, "the prompt", static_cast<size_t>(verify_rows_ + 1));
  const size_t base = slot_ledgers_[slot].Length();
  EnsureStoreKvCapacity(base + n + static_cast<size_t>(verify_rows_) + 16);
  const size_t peak_m = std::min<size_t>(n, static_cast<size_t>(f.chunk));
  if ((!elastic_store_kv_.empty() || !elastic_shared_index_.empty()) && peak_m >= 1024 && peak_m > max_warmed_prefill_chunk_) {
    const uint64_t full_need = (f.chunk <= 2048) ? (1152ULL << 20) : (2304ULL << 20);
    const uint64_t req_free = (max_warmed_prefill_chunk_ < 1024) ? full_need : (512ULL << 20);
    Qwen4EnsureMoEPackedFreeVram(model_.p_device_->GetDeviceId(nullptr), req_free);
  }
  const size_t total_expected = run_hints_.BeginPromptChunk(static_cast<size_t>(slot), base, n);
  const size_t chunk_tokens = PromptChunkTokens(slot, NextPromptPositions(base + n, total_expected));
  MapKvForPromptChunk(slot, base + (prompt_memory_.release ? std::min(n, kReleaseRunTokens) : n), total_expected, grow_kv_ahead_);
  std::vector<int64_t> chunk(n);
  for (size_t i = 0; i < n; ++i) chunk[i] = tokens[i];
  plane_.Check(plane_.memcpy_h2d(d_tokens_slot(slot) + 8 * base, chunk.data(), n * 8, stream_), "upload slot prompt");
  SyncStream();
  if (slot == 0) {
    prompt_tokens_.insert(prompt_tokens_.end(), tokens.begin(), tokens.end());
    if (suffix_lookup_mode_ > 0) {
      suffix_drafter_.AppendSpan(tokens);
    }
  }
  const int embed_width = model_.config_->model.decoder.hidden_size;
  const size_t embed_row_bytes = static_cast<size_t>(embed_width) * 2;
  const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const std::string ple_name = "ple_embeddings." + std::to_string(ple_layer_);

  if (dflash_) {
    // The chunk the previous call saved is still in the slot's buffer: ingest it now unless it ends before the context
    // window of the drafter, measured from the end of the prompt announced for the turn.
    if (const auto saved = slot_dflash_prompt_[slot].BeginCall(total_expected)) {
      DraftSlot(slot, d_dflash_prompt_slot(slot), saved->rows, saved->position, 0, false);
    }
  }
  MutedPrefillSlot(slot, true);
  // Decode cycles rotate the shared phase while this slot's prompt can be paused between chunks.
  const int cur_bank = max_batch_ == 1 ? bank_phase_ : slot_ledgers_[slot].Bank();
  const int scratch_bank = (cur_bank + 1) % num_banks_;
  size_t last_m = 1;
  size_t feature_rows = 0;  // of the drafter, that the slot's buffer holds: the runs of a chunk append to it
  for (size_t lo = 0; lo < n;) {
    const size_t pos = base + lo;
    const bool release = prompt_memory_.release;
    const size_t run = release ? kReleaseRunTokens : NextQwen4PromptRun(n - lo, chunk_tokens);
    const size_t m = std::min({run, n - lo, static_cast<size_t>(f.chunk) - feature_rows});
    last_m = m;
    const Qwen4PromptRunHints prompt_run{total_expected, PromptChunkCompactExperts(pos, m),
                                         run_hints_.CompletesPrompt(pos + m, Qwen4SlotBit(static_cast<size_t>(slot)))};
    plane_.Check(plane_.ple_rows(stream_, params_dev_.data(), d_tokens_slot(slot) + 8 * pos, static_cast<int>(m),
                                 ctx_commit_slot(slot), ctx_b_slot(slot), f.ples.data()),
                 "slot ple_rows");
    plane_.Check(plane_.memcpy_d2d(ctx_commit_slot(slot), ctx_b_slot(slot), 16, stream_), "slot ctx commit");
    plane_.Check(plane_.memcpy_d2d(past_pos_slot(slot) + 8 * pos, d_arange64_.data() + 8 * pos, m * 8, stream_), "slot past_pos");
    const int32_t meta32[4] = {
        static_cast<int32_t>(pos),
        static_cast<int32_t>(m - 1),
        0,
        static_cast<int32_t>(m),
    };
    std::memcpy(stage_host_ + 8, meta32, sizeof(meta32));
    plane_.Check(plane_.memcpy_h2d(f.idx.data(), stage_host_ + 8, sizeof(meta32), stream_), "unified slot prefill meta");
    if (f.dense_info.HasInput("inputs_embeds")) {
      if (CanUseDevicePrefillEmbedding()) {
        plane_.EmbedRows(stream_, model_.EmbeddingTable(), d_tokens_slot(slot) + 8 * pos, f.embeds.data(),
                         static_cast<int>(m));
      } else {
        model_.RunCpuEmbedding(chunk.data() + lo, m, f.embeds_host.data());
        plane_.Check(plane_.memcpy_h2d(f.embeds.data(), f.embeds_host.data(), m * embed_row_bytes, stream_),
                     "upload slot inputs_embeds");
        SyncStream();
      }
    }
    // The graph run is prepared while ple_rows is running.
    if (plane_.submit) static_cast<void>(plane_.submit(stream_));
    // Overlap the next prefill chunk's host PLE gather behind this chunk's GPU execution.
    if (plane_.prefetch_ple_rows) {
      bool prefill_ple_prefetch = true;
      GetQwen4Env("PREFILL_PLE_PREFETCH", prefill_ple_prefetch);
      if (prefill_ple_prefetch) {
        if (lo + m < n && m >= 2) {
          const size_t next_m = NextQwen4PromptRun(n - (lo + m), chunk_tokens);
          if (next_m >= 32) {
            (void)plane_.prefetch_ple_rows(params_dev_.data(), chunk.data() + lo + m, static_cast<int>(next_m),
                                           chunk[lo + m - 2], chunk[lo + m - 1]);
          }
        } else if (lo + m == n && next_ple_tokens.size() >= 32) {
          (void)plane_.prefetch_ple_rows(params_dev_.data(), next_ple_tokens.data(),
                                         static_cast<int>(next_ple_tokens.size()), next_ple_ctx0, next_ple_ctx1);
          next_ple_tokens.clear();
        }
      }
    }

    auto binding = OrtIoBinding::Create(*f.dense);
    std::vector<std::unique_ptr<OrtValue>> views;
    auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
      size_t count = 1;
      for (int64_t d : shape) count *= static_cast<size_t>(d);
      views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
      return *views.back();
    };
    for (const auto& name : f.dense_inputs) {
      if (BindPendingStateUpdateInput(*binding, name, slot, 1, 0, false)) continue;
      if (name == "input_ids")
        binding->BindInput(name.c_str(), view(d_tokens_slot(slot) + 8 * pos, {1, int64_t(m)}, i64));
      else if (name == "inputs_embeds")
        binding->BindInput(name.c_str(), view(f.embeds.data(), {1, int64_t(m), embed_width}, bf16));
      else if (name == "attention_mask")
        binding->BindInput(name.c_str(), view(f.ones.data(), {1, int64_t(m)}, i64));
      else if (name == "position_ids")
        binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * pos, {1, int64_t(m)}, i64));
      else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
      {
        const int64_t tree_rows = static_cast<int64_t>(m);
        binding->BindInput(name.c_str(),
                           view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
      } else if (name == "committed_length")
        binding->BindInput(name.c_str(), view(f.idx.data() + 0, {1}, i32));
      else if (name == "sequence_length_minus_one")
        binding->BindInput(name.c_str(), view(f.idx.data() + 4, {1}, i32));
      else if (name == "cumulative_sequence_lengths")
        binding->BindInput(name.c_str(), view(f.idx.data() + 8, {2}, i32));
      else if (name == "state_update_capture_count")
        binding->BindInput(name.c_str(), view(f.idx.data() + 8, {1}, i32));
      else if (name == ple_name)
        binding->BindInput(name.c_str(), view(f.ples.data(), {1, int64_t(m), ple_width_}, bf16));
      else if (name == kQwen4FoldCtl)
        binding->BindInput(name.c_str(), view(ctl_slot(slot), {kFoldCtlWords}, i64));
      else if (name == kQwen4FoldCtxCommit)
        binding->BindInput(name.c_str(), view(ctx_commit_slot(slot), {kFoldCtxCommitWords}, i64));
      else if (name == kQwen4FoldCtxA)
        binding->BindInput(name.c_str(), view(ctx_a_slot(slot), {2 * verify_rows_}, i64));
      else if (fold_tensors_.count(name))
        binding->BindInput(name.c_str(), *fold_tensors_.at(name)->value);
      else if (store_.count(name))
        binding->BindInput(
            name.c_str(),
            view(store_.at(name)->ptr + static_cast<size_t>(slot) * store_slot_bytes_.at(name),
                 store_slot_shape_.at(name), store_.at(name)->type));
      else if (shared_.count(name))
        binding->BindInput(
            name.c_str(),
            view(shared_.at(name)->ptr + static_cast<size_t>(slot) * shared_slot_bytes_.at(name),
                 PromptIndexKeyShape(name, pos + m), shared_.at(name)->type));
      else if (banks_[cur_bank].tensors.count(name))
        binding->BindInput(
            name.c_str(),
            view(banks_[cur_bank].tensors.at(name)->ptr + static_cast<size_t>(slot) * bank_slot_bytes_.at(name),
                 bank_slot_shape_.at(name), banks_[cur_bank].tensors.at(name)->type));
      else
        throw std::runtime_error("qwen4_graph: unsupported unified slot prefill input " + name);
    }
    const size_t tok_rows = std::min<size_t>(m, static_cast<size_t>(verify_rows_));
    for (const auto& name : f.dense_outputs) {
      if (name == "hidden_states" || name == "hidden_states_out")
        binding->BindOutput(name.c_str(), view(d_prompt_hidden_.data(), {1, int64_t(m), hidden_width_}, bf16));
      else if (name == "aux_hidden_states") {
        if (!dflash_) throw std::runtime_error("Unexpected DFlash auxiliary prefill output");
        binding->BindOutput(name.c_str(), view(d_dflash_prompt_slot(slot) + feature_rows * dflash_width_ * 2,
                                               {1, int64_t(m), int64_t(dflash_width_)}, bf16));
      } else if (name == "next_tokens")
        binding->BindOutput(name.c_str(), view(f.scratch.data(), {1, int64_t(tok_rows)}, i64));
      else if (name == kQwen4FoldCtlOut)  // muted during prefill: the op rewrites the unchanged state in place
        binding->BindOutput(name.c_str(), view(ctl_slot(slot), {kFoldCtlWords}, i64));
      else if (name == kQwen4FoldCtxCommitOut)
        binding->BindOutput(name.c_str(), view(ctx_commit_slot(slot), {kFoldCtxCommitWords}, i64));
      else if (name == "validation.aggregate")
        binding->BindOutput(name.c_str(), view(f.scratch.data() + 64, {int64_t(status_count_)}, i32));
      else if (name == "present_position_ids")
        binding->BindOutput(
            name.c_str(),
            view(store_.at("past_position_ids")->ptr + static_cast<size_t>(slot) * store_slot_bytes_.at("past_position_ids"),
                 store_slot_shape_.at("past_position_ids"), store_.at("past_position_ids")->type));
      else if (name.rfind("state_update.", 0) == 0) {
        binding->BindOutput(
            name.c_str(),
            view(state_update_tensors_.at(name)->ptr + static_cast<size_t>(slot) * su_slot_bytes_.at(name),
                 su_slot_shape_.at(name), state_update_tensors_.at(name)->type));
      } else if (name.rfind("present.", 0) == 0) {
        const std::string in_n = "past_key_values." + name.substr(8);
        if (store_.count(in_n)) {
          binding->BindOutput(
              name.c_str(),
              view(store_.at(in_n)->ptr + static_cast<size_t>(slot) * store_slot_bytes_.at(in_n),
                   store_slot_shape_.at(in_n), store_.at(in_n)->type));
        } else if (shared_.count(in_n)) {
          binding->BindOutput(
              name.c_str(),
              view(shared_.at(in_n)->ptr + static_cast<size_t>(slot) * shared_slot_bytes_.at(in_n),
                   PromptIndexKeyShape(in_n, pos + m), shared_.at(in_n)->type));
        } else {
          binding->BindOutput(
              name.c_str(),
              view(banks_[scratch_bank].tensors.at(in_n)->ptr + static_cast<size_t>(slot) * bank_slot_bytes_.at(in_n),
                   bank_slot_shape_.at(in_n), banks_[scratch_bank].tensors.at(in_n)->type));
        }
      } else {
        binding->BindOutput(name.c_str(), *memory_info_);
      }
    }
    const DrainStreamOnException drain{plane_, stream_};
    RunSession(*f.dense, PromptRunOptions(), *binding, &prompt_run, Qwen4SlotBit(static_cast<size_t>(slot)));
    if (lo + m == n) GrowKvForNextPromptChunk(slot, base + n, total_expected);  // reading the logits below waits for the GPU
    if (lo + m == n) SaveSamplingLogits(*binding, static_cast<size_t>(slot),
                                        std::min<size_t>(m, static_cast<size_t>(verify_rows_)) - 1);
    plane_.or_status(stream_, f.scratch.data() + 64, static_cast<int>(status_count_), ctl_slot(slot));
    if (max_batch_ == 1) {
      plane_.Check(plane_.memcpy_d2d(banks_[cur_bank].arena.data(), banks_[scratch_bank].arena.data(),
                                     banks_[cur_bank].arena.size(), stream_),
                   "commit unified bank");
    } else {
      for (const auto& [bname, t_dst] : banks_[cur_bank].tensors) {
        const size_t sb = bank_slot_bytes_.at(bname);
        const uint8_t* src_ptr = banks_[scratch_bank].tensors.at(bname)->ptr + static_cast<size_t>(slot) * sb;
        plane_.Check(plane_.memcpy_d2d(t_dst->ptr + static_cast<size_t>(slot) * sb, src_ptr, sb, stream_),
                     "commit unified slot bank");
      }
    }
    SyncStream();
    if (release) MapKvForPromptChunk(slot, base + n, total_expected, grow_kv_ahead_);
    if (slot == 0) f.dense_length += m;
    max_warmed_prefill_chunk_ = std::max(max_warmed_prefill_chunk_, m);
    lo += m;
    feature_rows += m;
    if (lo < n && feature_rows < static_cast<size_t>(f.chunk)) continue;
    if (dflash_ && (!token_samplers_[slot] || SampledDflashActive(slot))) {
      const Qwen4DflashPromptFeatures::Chunk produced{base + lo - feature_rows, feature_rows};
      if (const auto ingest = slot_dflash_prompt_[slot].ChunkDone(produced, lo == n, total_expected)) {
        DraftSlot(slot, d_dflash_prompt_slot(slot), ingest->rows, ingest->position, 0, false);
      }
    }
    feature_rows = 0;
  }
  slot_ledgers_[slot].AdvancePrompt(n);
  const size_t last_tok_idx = std::min<size_t>(last_m, static_cast<size_t>(verify_rows_)) - 1;
  plane_.Check(plane_.memcpy_d2h(stage_host_ + 4, f.scratch.data() + 8 * last_tok_idx, 8, stream_), "read slot prediction");
  SyncStream();
  if (ReadCtlSlot(slot, 5) != 0) CheckDeviceStatus("unified prefill", nullptr);
  slot_pending_[slot] = static_cast<int32_t>(stage_host_[4]);
  MutedPrefillSlot(slot, false);
  run_hints_.EndPromptChunk(static_cast<size_t>(slot), slot_ledgers_[slot].Length());
  if (slot == 0) {
    ledger_ = slot_ledgers_[0];
    pending_ = slot_pending_[0];
  }
}

void Qwen4GraphEngine::FastAppendSlotsBatched(int first_slot,
                                              std::span<const std::span<const int32_t>> chunks) {
  const int B_p = static_cast<int>(chunks.size());
  if (B_p <= 1 || !fast_ || !fast_->unified) {
    for (int i = 0; i < B_p; ++i) {
      PrefillChunkSlot(static_cast<size_t>(first_slot + i), chunks[static_cast<size_t>(i)]);
    }
    return;
  }
  FastPrefillState& f = *fast_;
  const size_t n = chunks[0].size();
  const size_t base = slot_ledgers_[first_slot].Length();
  const int cur_bank = slot_ledgers_[first_slot].Bank();
  const size_t min_room_tail = static_cast<size_t>(verify_rows_ + 1);
  bool can_batch = n > 0 && static_cast<size_t>(f.chunk) >= static_cast<size_t>(B_p);
  if (can_batch) {
    for (int b = 0; b < B_p; ++b) {
      const int s = first_slot + b;
      const auto span = chunks[static_cast<size_t>(b)];
      if (slot_decode_started_[s] || span.size() != n || slot_ledgers_[s].Length() != base ||
          slot_ledgers_[s].Bank() != cur_bank ||
          base + n + min_room_tail > static_cast<size_t>(capacity_)) {
        can_batch = false;
        break;
      }
      for (int32_t tok : span) {
        if (tok < 0 || tok >= vocab_) {
          can_batch = false;
          break;
        }
      }
      if (!can_batch) break;
    }
  }
  if (!can_batch) {
    for (int b = 0; b < B_p; ++b) {
      PrefillChunkSlot(static_cast<size_t>(first_slot + b), chunks[static_cast<size_t>(b)]);
    }
    return;
  }

  // Batched steps do not prefetch the next chunk's PLE rows; drop the hint a single-slot chunk would consume.
  pending_prefill_ple_tokens_.clear();
  size_t chunk_tokens = static_cast<size_t>(f.chunk);
  for (int b = 0; b < B_p; ++b) {
    const size_t expected = run_hints_.ExpectedPrefillTokens(static_cast<size_t>(first_slot + b));
    chunk_tokens = std::min(chunk_tokens, PromptChunkTokens(first_slot + b, NextPromptPositions(base + n, expected)));
  }
  size_t max_m = std::max<size_t>(chunk_tokens / static_cast<size_t>(B_p), 1);
  if (max_m >= 64) {
    max_m = (max_m / 64) * 64;
  }
  for (int b = 0; b < B_p; ++b) {
    const auto span = chunks[static_cast<size_t>(b)];
    ValidateQwen4PromptTokens(span, vocab_);
    slot_ledgers_[first_slot + b].RequireRoom(n, "the prompt", min_room_tail);
  }
  EnsureStoreKvCapacity(base + n + static_cast<size_t>(verify_rows_) + 16);
  const size_t peak_m = std::min(n, max_m) * static_cast<size_t>(B_p);
  if ((!elastic_store_kv_.empty() || !elastic_shared_index_.empty()) && peak_m >= 1024 &&
      peak_m > max_warmed_prefill_chunk_) {
    const uint64_t full_need = (f.chunk <= 2048) ? (1152ULL << 20) : (2304ULL << 20);
    const uint64_t req_free = (max_warmed_prefill_chunk_ < 1024) ? full_need : (512ULL << 20);
    Qwen4EnsureMoEPackedFreeVram(model_.p_device_->GetDeviceId(nullptr), req_free);
  }
  for (int b = 0; b < B_p; ++b) {
    MapKvForPromptChunk(first_slot + b, base + n, run_hints_.ExpectedPrefillTokens(static_cast<size_t>(first_slot + b)),
                        /*grows_ahead=*/false);
  }

  std::array<size_t, kMaxBatch> total_expected{};
  size_t max_expected = 0;
  std::vector<int64_t> host_tokens(n);
  for (int b = 0; b < B_p; ++b) {
    const int s = first_slot + b;
    const auto span = chunks[static_cast<size_t>(b)];
    total_expected[static_cast<size_t>(b)] = run_hints_.BeginPromptChunk(static_cast<size_t>(s), base, n);
    max_expected = std::max(max_expected, total_expected[static_cast<size_t>(b)]);
    for (size_t i = 0; i < n; ++i) host_tokens[i] = span[i];
    plane_.Check(plane_.memcpy_h2d(d_tokens_slot(s) + 8 * base, host_tokens.data(), n * 8, stream_),
                 "upload batched slot prompt");
    if (s == 0) {
      prompt_tokens_.insert(prompt_tokens_.end(), span.begin(), span.end());
      if (suffix_lookup_mode_ > 0) {
        suffix_drafter_.AppendSpan(span);
      }
    }
  }
  SyncStream();

  if (dflash_) {
    for (int b = 0; b < B_p; ++b) {
      const int s = first_slot + b;
      if (const auto saved = slot_dflash_prompt_[s].BeginCall(total_expected[static_cast<size_t>(b)])) {
        DraftSlot(s, d_dflash_prompt_slot(s), saved->rows, saved->position, 0, false);
      }
    }
  }
  for (int b = 0; b < B_p; ++b) {
    MutedPrefillSlot(first_slot + b, true);
  }

  const int scratch_bank = (cur_bank + 1) % num_banks_;
  const int embed_width = model_.config_->model.decoder.hidden_size;
  const size_t embed_row_bytes = static_cast<size_t>(embed_width) * 2;
  const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const std::string ple_name = "ple_embeddings." + std::to_string(ple_layer_);
  const bool device_embed = CanUseDevicePrefillEmbedding();
  auto with_batch = [](std::vector<int64_t> shape, int batch) {
    if (!shape.empty()) shape[0] = batch;
    return shape;
  };

  const size_t qsa_layer_count = shared_.empty() ? 12 : shared_.size();
  const size_t batch_status_count = Qwen4BatchedTargetStatusCount(status_count_, qsa_layer_count, B_p);
  size_t last_m = 1;
  Qwen4SlotMask participants = 0;
  for (int b = 0; b < B_p; ++b) {
    participants |= Qwen4SlotBit(static_cast<size_t>(first_slot + b));
  }

  for (size_t lo = 0; lo < n;) {
    const size_t pos = base + lo;
    const size_t m = std::min(max_m, n - lo);
    const size_t total_m = static_cast<size_t>(B_p) * m;
    last_m = m;
    const Qwen4PromptRunHints prompt_run{max_expected, PromptChunkCompactExperts(pos, total_m),
                                         run_hints_.CompletesPrompt(pos + m, participants)};

    for (int b = 0; b < B_p; ++b) {
      const int s = first_slot + b;
      const uint8_t* slot_tok_ptr = d_tokens_slot(s) + 8 * pos;
      plane_.Check(plane_.memcpy_d2d(f.batch_ids.data() + static_cast<size_t>(b) * m * 8, slot_tok_ptr, m * 8, stream_),
                   "pack batched prefill ids");
      plane_.Check(plane_.memcpy_d2d(f.batch_pos.data() + static_cast<size_t>(b) * m * 8, d_arange64_.data() + 8 * pos,
                                     m * 8, stream_),
                   "pack batched prefill pos");
      plane_.Check(plane_.ple_rows(stream_, params_dev_.data(), slot_tok_ptr, static_cast<int>(m),
                                   ctx_commit_slot(s), ctx_b_slot(s),
                                   f.ples.data() + static_cast<size_t>(b) * m * static_cast<size_t>(ple_width_) * 2),
                   "batched slot ple_rows");
      plane_.Check(plane_.memcpy_d2d(ctx_commit_slot(s), ctx_b_slot(s), 16, stream_), "batched slot ctx commit");
      plane_.Check(plane_.memcpy_d2d(past_pos_slot(s) + 8 * pos, d_arange64_.data() + 8 * pos, m * 8, stream_),
                   "batched slot past_pos");
    }

    auto* meta_i32 = reinterpret_cast<int32_t*>(f.batch_stage.data());
    // [0..7]: committed_length[B_p], [8]: seq_minus_one[1], [16..24]: cu_seqlens[B_p+1], [32..39]: capture_count[B_p]
    std::memset(meta_i32, 0, 48 * sizeof(int32_t));
    for (int b = 0; b < B_p; ++b) {
      meta_i32[b] = static_cast<int32_t>(pos);
      meta_i32[16 + b] = static_cast<int32_t>(static_cast<size_t>(b) * m);
    }
    meta_i32[8] = static_cast<int32_t>(m - 1);
    meta_i32[16 + B_p] = static_cast<int32_t>(total_m);
    plane_.Check(plane_.memcpy_h2d(f.idx.data(), meta_i32, 48 * sizeof(int32_t), stream_),
                 "batched unified prefill meta");

    if (f.dense_info.HasInput("inputs_embeds")) {
      if (device_embed) {
        plane_.EmbedRows(stream_, model_.EmbeddingTable(), f.batch_ids.data(), f.embeds.data(),
                         static_cast<int>(total_m));
      } else {
        for (int b = 0; b < B_p; ++b) {
          const auto span = chunks[static_cast<size_t>(b)];
          for (size_t i = 0; i < m; ++i) host_tokens[i] = span[lo + i];
          model_.RunCpuEmbedding(host_tokens.data(), m,
                                 reinterpret_cast<uint8_t*>(f.embeds_host.data()) +
                                     static_cast<size_t>(b) * m * embed_row_bytes);
        }
        plane_.Check(plane_.memcpy_h2d(f.embeds.data(), f.embeds_host.data(), total_m * embed_row_bytes, stream_),
                     "upload batched inputs_embeds");
        SyncStream();
      }
    }

    auto binding = OrtIoBinding::Create(*f.dense);
    std::vector<std::unique_ptr<OrtValue>> views;
    auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
      size_t count = 1;
      for (int64_t d : shape) count *= static_cast<size_t>(d);
      views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
      return *views.back();
    };
    for (const auto& name : f.dense_inputs) {
      if (BindPendingStateUpdateInput(*binding, name, first_slot, B_p, 0, false)) continue;
      if (name == "input_ids")
        binding->BindInput(name.c_str(), view(f.batch_ids.data(), {B_p, int64_t(m)}, i64));
      else if (name == "inputs_embeds")
        binding->BindInput(name.c_str(), view(f.embeds.data(), {B_p, int64_t(m), embed_width}, bf16));
      else if (name == "attention_mask")
        binding->BindInput(name.c_str(), view(f.ones.data(), {B_p, int64_t(m)}, i64));
      else if (name == "position_ids")
        binding->BindInput(name.c_str(), view(f.batch_pos.data(), {B_p, int64_t(m)}, i64));
      else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
      {
        const int64_t tree_rows = static_cast<int64_t>(B_p) * static_cast<int64_t>(m);
        binding->BindInput(name.c_str(),
                           view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
      } else if (name == "committed_length")
        binding->BindInput(name.c_str(), view(f.idx.data() + 0, {B_p}, i32));
      else if (name == "sequence_length_minus_one")
        binding->BindInput(name.c_str(), view(f.idx.data() + 8 * sizeof(int32_t), {1}, i32));
      else if (name == "cumulative_sequence_lengths")
        binding->BindInput(name.c_str(), view(f.idx.data() + 16 * sizeof(int32_t), {B_p + 1}, i32));
      else if (name == "state_update_capture_count")
        binding->BindInput(name.c_str(), view(f.idx.data() + 32 * sizeof(int32_t), {B_p}, i32));
      else if (name == ple_name)
        binding->BindInput(name.c_str(), view(f.ples.data(), {B_p, int64_t(m), ple_width_}, bf16));
      else if (name == kQwen4FoldCtl)
        binding->BindInput(name.c_str(), view(ctl_slot(first_slot), {B_p * kFoldCtlWords}, i64));
      else if (name == kQwen4FoldCtxCommit)
        binding->BindInput(name.c_str(), view(ctx_commit_slot(first_slot), {B_p * kFoldCtxCommitWords}, i64));
      else if (name == kQwen4FoldCtxA)
        binding->BindInput(name.c_str(), view(ctx_a_slot(first_slot), {B_p * kFoldCtxAWords}, i64));
      else if (name == "fold.ptrs")
        binding->BindInput(name.c_str(),
                           view(fold_ptrs_.data() + static_cast<size_t>(first_slot) * 2 * sizeof(int64_t), {2}, i64));
      else if (fold_tensors_.count(name))
        binding->BindInput(name.c_str(), *fold_tensors_.at(name)->value);
      else if (store_.count(name))
        binding->BindInput(
            name.c_str(),
            view(store_.at(name)->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at(name),
                 with_batch(store_slot_shape_.at(name), B_p), store_.at(name)->type));
      else if (shared_.count(name))
        binding->BindInput(
            name.c_str(),
            view(shared_.at(name)->ptr + static_cast<size_t>(first_slot) * shared_slot_bytes_.at(name),
                 with_batch(shared_slot_shape_.at(name), B_p), shared_.at(name)->type));
      else if (banks_[cur_bank].tensors.count(name))
        binding->BindInput(
            name.c_str(),
            view(banks_[cur_bank].tensors.at(name)->ptr + static_cast<size_t>(first_slot) * bank_slot_bytes_.at(name),
                 with_batch(bank_slot_shape_.at(name), B_p), banks_[cur_bank].tensors.at(name)->type));
      else
        throw std::runtime_error("qwen4_graph: unsupported unified batched prefill input " + name);
    }

    const size_t tok_rows = std::min<size_t>(m, static_cast<size_t>(verify_rows_));
    for (const auto& name : f.dense_outputs) {
      if (name == "hidden_states" || name == "hidden_states_out")
        binding->BindOutput(name.c_str(), view(d_prompt_hidden_.data(), {B_p, int64_t(m), hidden_width_}, bf16));
      else if (name == "aux_hidden_states") {
        if (!dflash_) throw std::runtime_error("Unexpected DFlash auxiliary prefill output");
        binding->BindOutput(name.c_str(), view(f.batch_aux.data(), {B_p, int64_t(m), int64_t(dflash_width_)}, bf16));
      } else if (name == "next_tokens")
        binding->BindOutput(name.c_str(), view(f.scratch.data(), {B_p, int64_t(tok_rows)}, i64));
      else if (name == "fold.tail_done")
        binding->BindOutput(name.c_str(), view(f.scratch.data() + 512, {B_p}, i32));
      else if (name == kQwen4FoldCtlOut)
        binding->BindOutput(name.c_str(), view(ctl_slot(first_slot), {B_p * kFoldCtlWords}, i64));
      else if (name == kQwen4FoldCtxCommitOut)
        binding->BindOutput(name.c_str(), view(ctx_commit_slot(first_slot), {B_p * kFoldCtxCommitWords}, i64));
      else if (name == "validation.aggregate")
        binding->BindOutput(name.c_str(), view(f.scratch.data() + 1024, {int64_t(batch_status_count)}, i32));
      else if (name == "present_position_ids")
        binding->BindOutput(
            name.c_str(),
            view(store_.at("past_position_ids")->ptr +
                     static_cast<size_t>(first_slot) * store_slot_bytes_.at("past_position_ids"),
                 with_batch(store_slot_shape_.at("past_position_ids"), B_p),
                 store_.at("past_position_ids")->type));
      else if (name.rfind("state_update.", 0) == 0) {
        binding->BindOutput(
            name.c_str(),
            view(state_update_tensors_.at(name)->ptr + static_cast<size_t>(first_slot) * su_slot_bytes_.at(name),
                 with_batch(su_slot_shape_.at(name), B_p), state_update_tensors_.at(name)->type));
      } else if (name.rfind("present.", 0) == 0) {
        const std::string in_n = "past_key_values." + name.substr(8);
        if (store_.count(in_n)) {
          binding->BindOutput(
              name.c_str(),
              view(store_.at(in_n)->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at(in_n),
                   with_batch(store_slot_shape_.at(in_n), B_p), store_.at(in_n)->type));
        } else if (shared_.count(in_n)) {
          binding->BindOutput(
              name.c_str(),
              view(shared_.at(in_n)->ptr + static_cast<size_t>(first_slot) * shared_slot_bytes_.at(in_n),
                   with_batch(shared_slot_shape_.at(in_n), B_p), shared_.at(in_n)->type));
        } else {
          binding->BindOutput(
              name.c_str(),
              view(banks_[scratch_bank].tensors.at(in_n)->ptr +
                       static_cast<size_t>(first_slot) * bank_slot_bytes_.at(in_n),
                   with_batch(bank_slot_shape_.at(in_n), B_p), banks_[scratch_bank].tensors.at(in_n)->type));
        }
      } else {
        binding->BindOutput(name.c_str(), *memory_info_);
      }
    }

    OrtRunOptions* release_run_options = TakeReleaseRunOptions();
    RunSession(*f.dense, release_run_options ? release_run_options : f.run_options.get(), *binding, &prompt_run, participants);

    const bool is_last_subchunk = (lo + m == n);
    if (is_last_subchunk) {
      for (int b = 0; b < B_p; ++b) {
        SaveSamplingLogits(*binding, static_cast<size_t>(first_slot + b), static_cast<size_t>(b) * tok_rows + tok_rows - 1);
      }
    }
    for (int b = 0; b < B_p; ++b) {
      plane_.or_status(stream_, f.scratch.data() + 1024, static_cast<int>(batch_status_count),
                       ctl_slot(first_slot + b));
    }
    for (const auto& [bname, t_dst] : banks_[cur_bank].tensors) {
      const size_t sb = bank_slot_bytes_.at(bname);
      const uint8_t* src_ptr = banks_[scratch_bank].tensors.at(bname)->ptr + static_cast<size_t>(first_slot) * sb;
      plane_.Check(plane_.memcpy_d2d(t_dst->ptr + static_cast<size_t>(first_slot) * sb, src_ptr,
                                     static_cast<size_t>(B_p) * sb, stream_),
                   "commit unified batched slot banks");
    }
    SyncStream();

    max_warmed_prefill_chunk_ = std::max(max_warmed_prefill_chunk_, total_m);
    if (dflash_) {
      const size_t aux_bytes = m * dflash_width_ * 2;
      for (int b = 0; b < B_p; ++b) {
        const int s = first_slot + b;
        if (token_samplers_[s] && !SampledDflashActive(s)) continue;
        const uint8_t* slot_aux = f.batch_aux.data() + static_cast<size_t>(b) * aux_bytes;
        const Qwen4DflashPromptFeatures::Chunk produced{pos, m};
        if (const auto ingest =
                slot_dflash_prompt_[s].ChunkDone(produced, is_last_subchunk, total_expected[static_cast<size_t>(b)])) {
          DraftSlot(s, slot_aux, ingest->rows, ingest->position, 0, false);
        } else if (is_last_subchunk) {
          plane_.Check(plane_.memcpy_d2d(d_dflash_prompt_slot(s), slot_aux, aux_bytes, stream_),
                       "save batched slot dflash prompt aux");
        }
      }
    }
    if (first_slot == 0) f.dense_length += m;
    lo += m;
  }

  const size_t tok_rows = std::min<size_t>(last_m, static_cast<size_t>(verify_rows_));
  const size_t last_tok_idx = tok_rows - 1;
  int64_t* next_tok_host = f.batch_stage.data() + 64;
  plane_.Check(plane_.memcpy_d2h(next_tok_host, f.scratch.data(), static_cast<size_t>(B_p) * tok_rows * 8, stream_),
               "read batched slot predictions");
  SyncStream();
  for (int b = 0; b < B_p; ++b) {
    const int s = first_slot + b;
    slot_ledgers_[s].AdvancePrompt(n);
    if (ReadCtlSlot(s, 5) != 0) CheckDeviceStatus("unified prefill", nullptr);
    slot_pending_[s] = static_cast<int32_t>(next_tok_host[static_cast<size_t>(b) * tok_rows + last_tok_idx]);
    MutedPrefillSlot(s, false);
    run_hints_.EndPromptChunk(static_cast<size_t>(s), slot_ledgers_[s].Length());
    if (s == 0) {
      ledger_ = slot_ledgers_[0];
      pending_ = slot_pending_[0];
    }
  }
}

void Qwen4GraphEngine::FastAppend(std::span<const int32_t> tokens) {
  if (fast_ && fast_->unified && max_batch_ > 1) {
    FastAppendSlot(0, tokens);
    return;
  }
  auto next_ple_tokens = std::exchange(pending_prefill_ple_tokens_, {});
  const int64_t next_ple_ctx0 = pending_prefill_ple_ctx0_;
  const int64_t next_ple_ctx1 = pending_prefill_ple_ctx1_;
  FastPrefillState& f = *fast_;
  if (decode_started_) throw std::logic_error("qwen4_graph: PrefillChunk after decoding started");
  const size_t n = tokens.size();
  if (n == 0) throw std::logic_error("qwen4_graph: empty prefill chunk");
  ledger_.RequireRoom(n, "the prompt", 3);
  const size_t base = ledger_.Length();
  EnsureStoreKvCapacity(base + n + static_cast<size_t>(verify_rows_) + 16);
  const size_t peak_m = std::min<size_t>(n, static_cast<size_t>(f.chunk));
  if ((!elastic_store_kv_.empty() || !elastic_shared_index_.empty()) && peak_m >= 1024 && peak_m > max_warmed_prefill_chunk_) {
    const uint64_t full_need = (f.chunk <= 2048) ? (1152ULL << 20) : (2304ULL << 20);
    const uint64_t req_free = (max_warmed_prefill_chunk_ < 1024) ? full_need : (512ULL << 20);
    Qwen4EnsureMoEPackedFreeVram(model_.p_device_->GetDeviceId(nullptr), req_free);
  }
  const size_t total_expected = run_hints_.BeginPromptChunk(base, n);
  const size_t chunk_tokens = PromptChunkTokens(0, NextPromptPositions(base + n, total_expected));
  const auto map_kv = [&](size_t end) {
    for (int s = 0; s < max_batch_; ++s) MapKvForPromptChunk(s, end, total_expected, grow_kv_ahead_ && f.unified);
  };
  map_kv(base + (prompt_memory_.release ? std::min(n, kReleaseRunTokens) : n));
  std::vector<int64_t> chunk(n);
  for (size_t i = 0; i < n; ++i) chunk[i] = tokens[i];
  plane_.Check(plane_.memcpy_h2d(d_tokens_.data() + 8 * base, chunk.data(), n * 8, stream_), "upload prompt");
  SyncStream();
  prompt_tokens_.insert(prompt_tokens_.end(), tokens.begin(), tokens.end());
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  const int embed_width = model_.config_->model.decoder.hidden_size;
  const size_t embed_row_bytes = static_cast<size_t>(embed_width) * 2;
  const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const std::string ple_name = "ple_embeddings." + std::to_string(ple_layer_);

  if (f.unified) {
    if (DraftsFromAux()) {
      // The chunk the previous call saved is still in the buffer: ingest it now unless it ends before the context window of
      // the drafter, measured in absolute positions from the end of the prompt announced for the turn.
      if (const auto saved = slot_dflash_prompt_[0].BeginCall(total_expected)) {
        Draft(d_dflash_prompt_.data(), saved->rows, saved->position, 0, false);
      }
    }
    MutedPrefill(true);
    size_t last_m = 1;
    bool allow_pipe_prefill = true;
    GetQwen4Env("PIPELINE_PREFILL", allow_pipe_prefill);
    const size_t pipe_cap = static_cast<size_t>(f.chunk);
    if (stage0_ && allow_pipe_prefill && f.s0_worker.joinable() && n > pipe_cap) {
      std::vector<std::pair<size_t, size_t>> chunks;
      for (size_t lo = 0; lo < n; lo += pipe_cap) {
        chunks.emplace_back(lo, std::min(pipe_cap, n - lo));
      }
      last_m = chunks.back().second;

      std::unordered_map<std::string, const Qwen4BridgeTensorSpec*> bspec_map;
      for (const auto& bspec : model_.bridge_specs_) bspec_map.emplace(bspec.name, &bspec);
      const bool need_s0_embeds = f.stage0_dense_info.HasInput("inputs_embeds");
      const bool need_s1_embeds = f.dense_info.HasInput("inputs_embeds");

      auto compute_bridge_layout = [&](size_t m_c, std::unordered_map<std::string, size_t>& offsets) -> size_t {
        size_t total = 0;
        offsets.clear();
        for (const auto& bspec : model_.bridge_specs_) {
          total = ((total + 255) & ~size_t{255});
          offsets.emplace(bspec.name, total);
          total += bspec.BytesFor(1, static_cast<int64_t>(m_c));
        }
        return ((std::max<size_t>(total, 256) + 255) & ~size_t{255});
      };

      plane_.Check(plane_.memcpy_d2d(f.pipe_ple_ctx.data(), ctx_commit_.data(), 16, stream_), "init pipe ple ctx");
      if (auto it = head_banks_[0].tensors.find("past_key_values.0.index_lengths");
          it != head_banks_[0].tensors.end()) {
        plane_.Check(plane_.device_memset(it->second->ptr, 0, it->second->Bytes(), stream_), "zero muted head len");
      }

      auto wait_s0_noexcept = [&]() noexcept {
        std::unique_lock<std::mutex> lk(f.s0_worker_mu);
        f.s0_done_cv.wait(lk, [&]() { return !f.s0_busy; });
      };
      auto wait_s0 = [&]() {
        std::exception_ptr err;
        {
          std::unique_lock<std::mutex> lk(f.s0_worker_mu);
          f.s0_done_cv.wait(lk, [&]() { return !f.s0_busy; });
          err = f.s0_error;
          f.s0_error = nullptr;
        }
        if (err) std::rethrow_exception(err);
      };
      // Stage 0 runs on the worker thread, outside RunSession, while Stage 1 runs here. Publish the engine's hints once
      // for the whole overlapped phase (before the worker starts, restored only after it drained) instead of once per
      // Stage 1 Run, so the Stage 0 Run never observes the process environment changing under it (for example
      // ORT_FORCE_DETERMINISTIC_MOE appearing or disappearing between its kernels). The environment carries the hints
      // of the first chunk for the whole phase; Stage 0 gets its per-chunk turn state from its per-run config entries.
      const Qwen4PromptRunHints pipe_prompt{total_expected, PromptChunkCompactExperts(base, chunks.front().second)};
      std::optional<Qwen4OrtEnvScope> pipe_env;
      pipe_env.emplace(run_hints_.Collect(&pipe_prompt));
      struct Stage0DrainGuard {
        decltype(wait_s0_noexcept)& fn;
        ~Stage0DrainGuard() noexcept { fn(); }
      } drain_guard{wait_s0_noexcept};

      auto prep_chunk = [&](size_t c_idx) {
        const int b = static_cast<int>(c_idx & 1);
        const auto [lo_c, m_c] = chunks[c_idx];
        const size_t pos_c = base + lo_c;
        plane_.Check(plane_.ple_rows(stream_, params_dev_.data(), d_tokens_.data() + 8 * pos_c, static_cast<int>(m_c),
                                     f.pipe_ple_ctx.data(), ctx_b_.data(), f.pipe_ples[b].data()),
                     "pipe ple_rows");
        plane_.Check(plane_.memcpy_d2d(f.pipe_ple_ctx.data(), ctx_b_.data(), 16, stream_), "pipe ple ctx");
        plane_.Check(plane_.memcpy_d2d(past_pos_ + 8 * pos_c, d_arange64_.data() + 8 * pos_c, m_c * 8, stream_),
                     "pipe past_pos");
        const int32_t meta32[4] = {
            static_cast<int32_t>(pos_c),
            static_cast<int32_t>(m_c - 1),
            0,
            static_cast<int32_t>(m_c),
        };
        plane_.Check(plane_.memcpy_h2d(f.pipe_idx[b].data(), meta32, sizeof(meta32), stream_), "pipe prefill meta");
        if (need_s0_embeds || need_s1_embeds) {
          // The Stage 0 upload of an earlier chunk may still be reading embeds_host (the worker only reported that its
          // Run was submitted): wait for it before the buffer is refilled.
          f.embeds_host_fence.WaitBeforeRefill(plane_, stream_);
          model_.RunCpuEmbedding(chunk.data() + lo_c, m_c, f.embeds_host.data());
          if (need_s1_embeds) {
            plane_.Check(plane_.memcpy_h2d(f.pipe_embeds[b].data(), f.embeds_host.data(), m_c * embed_row_bytes, stream_),
                         "upload pipe s1 embeds");
          }
          if (need_s0_embeds) {
            ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(pipe s0 embeds)"};
            plane_.Check(plane_.memcpy_h2d(f.pipe_stage0_embeds[b].data(), f.embeds_host.data(), m_c * embed_row_bytes,
                                           stage0_->stream),
                         "upload pipe s0 embeds");
            f.embeds_host_fence.RecordUpload(plane_, f.ev_s0_embeds_uploaded, stage0_->stream);
          }
        }
        plane_.Check(plane_.event_record(f.ev_s0_inputs_ready[b], stream_), "record pipe ev_s0_inputs_ready");
      };

      auto launch_s0 = [&](size_t c_idx) {
        const int b = static_cast<int>(c_idx & 1);
        const auto [lo_c, m_c] = chunks[c_idx];
        const size_t pos_c = base + lo_c;
        const Qwen4PromptRunHints prompt_run{total_expected, 0, run_hints_.CompletesPrompt(pos_c + m_c)};
        run_hints_.ApplyRunConfigEntries(*f.stage0_run_options, &prompt_run);
        f.stage0_run_options->AddConfigEntry("ep.cuda.qmoe_prefill_new_turn",
                                             (c_idx == 0 && base == 0 && !run_hints_.InWarmup()) ? "1" : "0");
        f.stage0_run_options->AddConfigEntry("ep.cuda.qmoe_prefill_total_tokens",
                                             std::to_string(total_expected).c_str());
        {
          std::lock_guard<std::mutex> lk(f.s0_worker_mu);
          f.s0_error = nullptr;
          f.s0_busy = true;
          f.s0_task = [&, b, m_c, pos_c]() {
            ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 pipe prefill)"};
            plane_.Check(plane_.stream_wait_event(stage0_->stream, f.ev_s0_inputs_ready[b]),
                         "stage0 wait pipe prefill inputs");
            plane_.Check(plane_.memcpy_peer(f.pipe_stage0_tokens[b].data(), stage0_->device_id,
                                            d_tokens_.data() + 8 * pos_c, stage1_device_id_, m_c * 8, stage0_->stream),
                         "peer pipe tokens");
            plane_.Check(plane_.memcpy_peer(f.pipe_stage0_idx[b].data(), stage0_->device_id, f.pipe_idx[b].data(),
                                            stage1_device_id_, 16, stage0_->stream),
                         "peer pipe idx");
            plane_.Check(plane_.memcpy_peer(f.pipe_stage0_ples[b].data(), stage0_->device_id, f.pipe_ples[b].data(),
                                            stage1_device_id_, m_c * static_cast<size_t>(ple_width_) * 2,
                                            stage0_->stream),
                         "peer pipe ples");
            // Host fence before the Stage 0 Run (on this worker thread, so Stage 1 keeps overlapping); see RunTarget.
            plane_.Check(plane_.stream_sync(stage0_->stream), "stage0 pipe prefill inputs landed");
            std::unordered_map<std::string, size_t> br_offsets;
            const size_t br_bytes = compute_bridge_layout(m_c, br_offsets);

            auto s0_binding = OrtIoBinding::Create(*f.stage0_dense);
            std::vector<std::unique_ptr<OrtValue>> s0_views;
            auto s0_view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
              size_t count = 1;
              for (int64_t d : shape) count *= static_cast<size_t>(d);
              s0_views.push_back(
                  OrtValue::CreateTensor(*stage0_->memory_info, ptr, count * Ort::SizeOf(type), shape, type));
              return *s0_views.back();
            };
            for (const auto& name : f.stage0_inputs) {
              if (name == "input_ids")
                s0_binding->BindInput(name.c_str(), s0_view(f.pipe_stage0_tokens[b].data(), {1, int64_t(m_c)}, i64));
              else if (name == "inputs_embeds")
                s0_binding->BindInput(name.c_str(),
                                      s0_view(f.pipe_stage0_embeds[b].data(), {1, int64_t(m_c), embed_width}, bf16));
              else if (name == "attention_mask")
                s0_binding->BindInput(name.c_str(), s0_view(f.stage0_ones.data(), {1, int64_t(m_c)}, i64));
              else if (name == "position_ids")
                s0_binding->BindInput(name.c_str(),
                                      s0_view(f.stage0_arange64.data() + 8 * pos_c, {1, int64_t(m_c)}, i64));
              else if (name == "committed_length")
                s0_binding->BindInput(name.c_str(), s0_view(f.pipe_stage0_idx[b].data() + 0, {1}, i32));
              else if (name == "sequence_length_minus_one")
                s0_binding->BindInput(name.c_str(), s0_view(f.pipe_stage0_idx[b].data() + 4, {1}, i32));
              else if (name == "cumulative_sequence_lengths")
                s0_binding->BindInput(name.c_str(), s0_view(f.pipe_stage0_idx[b].data() + 8, {2}, i32));
              else if (name == "state_update_capture_count")
                s0_binding->BindInput(name.c_str(), s0_view(f.pipe_stage0_idx[b].data() + 8, {1}, i32));
              else if (name == ple_name)
                s0_binding->BindInput(name.c_str(),
                                      s0_view(f.pipe_stage0_ples[b].data(), {1, int64_t(m_c), ple_width_}, bf16));
              else if (stage0_->store.count(name))
                s0_binding->BindInput(name.c_str(), *stage0_->store.at(name)->value);
              else if (stage0_->shared.count(name))
                s0_binding->BindInput(name.c_str(), *stage0_->shared.at(name)->value);
              else if (stage0_->banks[0].tensors.count(name))
                s0_binding->BindInput(name.c_str(), *stage0_->banks[0].tensors.at(name)->value);
              else
                throw std::runtime_error("qwen4_graph: unsupported unified Stage 0 prefill input " + name);
            }
            for (const auto& name : f.stage0_outputs) {
              if (name.rfind("present_mid.", 0) == 0) {
                const std::string in_n = "past_key_values." + name.substr(12);
                s0_binding->BindOutput(name.c_str(), *stage0_->banks[2].tensors.at(in_n)->value);
              } else if (name.rfind("present_mid2.", 0) == 0) {
                const std::string in_n = "past_key_values." + name.substr(13);
                s0_binding->BindOutput(name.c_str(), *stage0_->banks[3].tensors.at(in_n)->value);
              } else if (name.rfind("present_mid3.", 0) == 0) {
                const std::string in_n = "past_key_values." + name.substr(13);
                s0_binding->BindOutput(name.c_str(), *stage0_->banks[4].tensors.at(in_n)->value);
              } else if (name.rfind("state_update.", 0) == 0) {
                s0_binding->BindOutput(name.c_str(), *stage0_->state_update_tensors.at(name)->value);
              } else if (name.rfind("present.", 0) == 0) {
                const std::string in_n = "past_key_values." + name.substr(8);
                OrtValue& val = stage0_->store.count(in_n)    ? *stage0_->store.at(in_n)->value
                                : stage0_->shared.count(in_n) ? *stage0_->shared.at(in_n)->value
                                                              : *stage0_->banks[1].tensors.at(in_n)->value;
                s0_binding->BindOutput(name.c_str(), val);
              } else if (auto bit = bspec_map.find(name); bit != bspec_map.end()) {
                const auto* bspec = bit->second;
                s0_binding->BindOutput(
                    name.c_str(),
                    s0_view(f.pipe_stage0_bridge_out[b].data() + br_offsets.at(name),
                            bspec->ShapeFor(1, static_cast<int64_t>(m_c)),
                            static_cast<ONNXTensorElementDataType>(bspec->elem_type)));
              } else {
                s0_binding->BindOutput(name.c_str(), *stage0_->memory_info);
              }
            }
            f.stage0_dense->Run(f.stage0_run_options.get(), *s0_binding);
            plane_.Check(plane_.memcpy_d2d(stage0_->banks[0].arena.data(), stage0_->banks[1].arena.data(),
                                           stage0_->banks[0].arena.size(), stage0_->stream),
                         "commit stage0 unified bank 0");
            plane_.Check(plane_.memcpy_peer(f.pipe_stage1_bridge_in[b].data(), stage1_device_id_,
                                            f.pipe_stage0_bridge_out[b].data(), stage0_->device_id,
                                            br_bytes, stage0_->stream),
                         "peer pipe bridge stage0 -> stage1");
            plane_.Check(plane_.event_record(f.ev_s0_bridge_ready[b], stage0_->stream),
                         "record pipe ev_s0_bridge_ready");
          };
        }
        f.s0_worker_cv.notify_one();
      };

      // Prologue: prepare and launch chunk 0 on Stage 0.
      prep_chunk(0);
      SyncStream();
      launch_s0(0);

      for (size_t c_idx = 0; c_idx < chunks.size(); ++c_idx) {
        wait_s0();
        // Immediately prepare and launch chunk c_idx + 1 on Stage 0 so Stage 0 (GPU 1) overlaps 100% with Stage 1 (GPU 0).
        if (c_idx + 1 < chunks.size()) {
          prep_chunk(c_idx + 1);
          launch_s0(c_idx + 1);
        }

        const int b = static_cast<int>(c_idx & 1);
        const auto [lo_c, m] = chunks[c_idx];
        const size_t pos = base + lo_c;
        std::unordered_map<std::string, size_t> chunk_bridge_offsets;
        (void)compute_bridge_layout(m, chunk_bridge_offsets);

        plane_.Check(plane_.stream_wait_event(stream_, f.ev_s0_bridge_ready[b]), "stage1 wait pipe stage0");

        auto binding = OrtIoBinding::Create(*f.dense);
        std::vector<std::unique_ptr<OrtValue>> views;
        auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
          size_t count = 1;
          for (int64_t d : shape) count *= static_cast<size_t>(d);
          views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
          return *views.back();
        };
        for (const auto& name : f.dense_inputs) {
          if (BindPendingStateUpdateInput(*binding, name, 0, 1, 0, false)) continue;
          if (name == "input_ids")
            binding->BindInput(name.c_str(), view(d_tokens_.data() + 8 * pos, {1, int64_t(m)}, i64));
          else if (name == "inputs_embeds")
            binding->BindInput(name.c_str(), view(f.pipe_embeds[b].data(), {1, int64_t(m), embed_width}, bf16));
          else if (name == "attention_mask")
            binding->BindInput(name.c_str(), view(f.ones.data(), {1, int64_t(m)}, i64));
          else if (name == "position_ids")
            binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * pos, {1, int64_t(m)}, i64));
          else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
          {
            const int64_t tree_rows = static_cast<int64_t>(m);
            binding->BindInput(name.c_str(),
                               view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
          } else if (name == "committed_length")
            binding->BindInput(name.c_str(), view(f.pipe_idx[b].data() + 0, {1}, i32));
          else if (name == "sequence_length_minus_one")
            binding->BindInput(name.c_str(), view(f.pipe_idx[b].data() + 4, {1}, i32));
          else if (name == "cumulative_sequence_lengths")
            binding->BindInput(name.c_str(), view(f.pipe_idx[b].data() + 8, {2}, i32));
          else if (name == "state_update_capture_count")
            binding->BindInput(name.c_str(), view(f.pipe_idx[b].data() + 8, {1}, i32));
          else if (name == ple_name)
            binding->BindInput(name.c_str(), view(f.pipe_ples[b].data(), {1, int64_t(m), ple_width_}, bf16));
          else if (fold_tensors_.count(name))
            binding->BindInput(name.c_str(), *fold_tensors_.at(name)->value);
          else if (name.rfind("head.past_key_values.0.", 0) == 0) {
            const std::string sub = "past_key_values.0." + name.substr(23);
            OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[0].tensors.at(sub)->value;
            binding->BindInput(name.c_str(), val);
          } else if (store_.count(name))
            binding->BindInput(name.c_str(), *store_.at(name)->value);
          else if (shared_.count(name))
            binding->BindInput(name.c_str(), *shared_.at(name)->value);
          else if (banks_[0].tensors.count(name))
            binding->BindInput(name.c_str(), *banks_[0].tensors.at(name)->value);
          else if (auto bit = bspec_map.find(name); bit != bspec_map.end()) {
            const auto* bspec = bit->second;
            binding->BindInput(
                name.c_str(),
                view(f.pipe_stage1_bridge_in[b].data() + chunk_bridge_offsets.at(name),
                     bspec->ShapeFor(1, static_cast<int64_t>(m)),
                     static_cast<ONNXTensorElementDataType>(bspec->elem_type)));
          } else
            throw std::runtime_error("qwen4_graph: unsupported unified target prefill input " + name);
        }
        const size_t tok_rows = std::min<size_t>(m, static_cast<size_t>(verify_rows_));
        for (const auto& name : f.dense_outputs) {
          if (name == "hidden_states" || name == "hidden_states_out")
            binding->BindOutput(name.c_str(),
                                view(d_prompt_hidden_.data() + (dflash_ ? 0 : pos * row_bytes),
                                     {1, int64_t(m), hidden_width_}, bf16));
          else if (name == "aux_hidden_states") {
            if (!dflash_) throw std::runtime_error("Unexpected DFlash auxiliary prefill output");
            binding->BindOutput(name.c_str(), view(d_dflash_prompt_.data(), {1, int64_t(m), int64_t(dflash_width_)}, bf16));
          } else if (name == "next_tokens")
            binding->BindOutput(name.c_str(), view(f.scratch.data(), {1, int64_t(tok_rows)}, i64));
          else if (const char* state_in = Qwen4FoldStateInput(name))
            binding->BindOutput(name.c_str(), *fold_tensors_.at(state_in)->value);
          else if (name == "validation.aggregate")
            binding->BindOutput(name.c_str(), view(f.scratch.data() + 64, {int64_t(status_count_)}, i32));
          else if (name == "present_position_ids")
            binding->BindOutput(name.c_str(), *store_.at("past_position_ids")->value);
          else if (name.rfind("present_mid.", 0) == 0) {
            const std::string in_n = "past_key_values." + name.substr(12);
            binding->BindOutput(name.c_str(), *banks_[2].tensors.at(in_n)->value);
          } else if (name.rfind("present_mid2.", 0) == 0) {
            const std::string in_n = "past_key_values." + name.substr(13);
            binding->BindOutput(name.c_str(), *banks_[3].tensors.at(in_n)->value);
          } else if (name.rfind("present_mid3.", 0) == 0) {
            const std::string in_n = "past_key_values." + name.substr(13);
            binding->BindOutput(name.c_str(), *banks_[4].tensors.at(in_n)->value);
          } else if (name.rfind("state_update.", 0) == 0) {
            binding->BindOutput(name.c_str(), *state_update_tensors_.at(name)->value);
          } else if (name.rfind("present.", 0) == 0) {
            const std::string in_n = "past_key_values." + name.substr(8);
            OrtValue& val = store_.count(in_n)    ? *store_.at(in_n)->value
                            : shared_.count(in_n) ? *shared_.at(in_n)->value
                                                  : *banks_[1].tensors.at(in_n)->value;
            binding->BindOutput(name.c_str(), val);
          } else if (name.rfind("head.present_mid.0.", 0) == 0) {
            const std::string sub = "past_key_values.0." + name.substr(19);
            OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[2].tensors.at(sub)->value;
            binding->BindOutput(name.c_str(), val);
          } else if (name.rfind("head.present_mid2.0.", 0) == 0 || name.rfind("head.present_mid3.0.", 0) == 0) {
            const std::string sub = "past_key_values.0." + name.substr(20);
            OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[2].tensors.at(sub)->value;
            binding->BindOutput(name.c_str(), val);
          } else if (name.rfind("head.present_s1.0.", 0) == 0 || name.rfind("head.present_s2.0.", 0) == 0) {
            const std::string sub = "past_key_values.0." + name.substr(18);
            OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[1].tensors.at(sub)->value;
            binding->BindOutput(name.c_str(), val);
          } else if (name.rfind("head.present.0.", 0) == 0) {
            const std::string sub = "past_key_values.0." + name.substr(15);
            OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[1].tensors.at(sub)->value;
            binding->BindOutput(name.c_str(), val);
          } else {
            binding->BindOutput(name.c_str(), *memory_info_);
          }
        }
        const Qwen4PromptRunHints prompt_run{total_expected, 0, run_hints_.CompletesPrompt(pos + m)};
        run_hints_.ApplyRunConfigEntries(*f.run_options, &prompt_run);
        f.dense->Run(f.run_options.get(), *binding);
        if (lo_c + m == n) SaveSamplingLogits(*binding, 0,
                                              std::min<size_t>(m, static_cast<size_t>(verify_rows_)) - 1);
        plane_.or_status(stream_, f.scratch.data() + 64, static_cast<int>(status_count_), ctl_.data());
        plane_.Check(plane_.memcpy_d2d(banks_[0].arena.data(), banks_[1].arena.data(), banks_[0].arena.size(), stream_),
                     "commit unified bank 0");
        SyncStream();
        f.dense_length += m;
        if (dflash_ && (!token_samplers_[0] || SampledDflashActive(0))) {
          const Qwen4DflashPromptFeatures::Chunk produced{pos, m};
          if (const auto ingest = slot_dflash_prompt_[0].ChunkDone(produced, lo_c + m == n, total_expected)) {
            Draft(d_dflash_prompt_.data(), ingest->rows, ingest->position, 0, false);
          }
        }
      }
      // Every chunk ran and the worker is idle: settle the one-shot notices, then restore the environment.
      run_hints_.RunReturned(*pipe_env);
      pipe_env.reset();
      plane_.Check(plane_.memcpy_d2d(ctx_commit_.data(), f.pipe_ple_ctx.data(), 16, stream_), "commit pipe ple ctx");
      ledger_.AdvancePrompt(n);
      const size_t last_tok_idx = std::min<size_t>(last_m, static_cast<size_t>(verify_rows_)) - 1;
      const size_t last_hidden_row = dflash_ ? (last_m - 1) : (ledger_.Length() - 1);
      plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data(), d_prompt_hidden_.data() + last_hidden_row * row_bytes,
                                     row_bytes, stream_),
                   "last hidden");
      plane_.Check(plane_.memcpy_d2h(stage_host_ + 4, f.scratch.data() + 8 * last_tok_idx, 8, stream_),
                   "read prediction");
      SyncStream();
      if (ReadCtl(5) != 0) CheckDeviceStatus("unified prefill", nullptr);
      pending_ = static_cast<int32_t>(stage_host_[4]);
      MutedPrefill(false);
      slot_ledgers_[0] = ledger_;
      slot_pending_[0] = pending_;
      return;
    }

    size_t feature_rows = 0;  // of the drafter, that the buffer holds: the runs of a chunk append to it
    for (size_t lo = 0; lo < n;) {
      const size_t pos = base + lo;
      const bool release = prompt_memory_.release;
      const size_t run = release ? kReleaseRunTokens : NextQwen4PromptRun(n - lo, chunk_tokens);
      const size_t m = std::min({run, n - lo, static_cast<size_t>(f.chunk) - feature_rows});
      last_m = m;
      const Qwen4PromptRunHints prompt_run{total_expected, PromptChunkCompactExperts(pos, m),
                                           run_hints_.CompletesPrompt(pos + m)};
      plane_.Check(plane_.ple_rows(stream_, params_dev_.data(), d_tokens_.data() + 8 * pos, static_cast<int>(m),
                                   ctx_commit_.data(), ctx_b_.data(), f.ples.data()),
                   "ple_rows");
      plane_.Check(plane_.memcpy_d2d(ctx_commit_.data(), ctx_b_.data(), 16, stream_), "ctx commit");
      plane_.Check(plane_.memcpy_d2d(past_pos_ + 8 * pos, d_arange64_.data() + 8 * pos, m * 8, stream_), "past_pos");
      const int32_t meta32[4] = {
          static_cast<int32_t>(pos),
          static_cast<int32_t>(m - 1),
          0,
          static_cast<int32_t>(m),
      };
      std::memcpy(stage_host_ + 8, meta32, sizeof(meta32));
      plane_.Check(plane_.memcpy_h2d(f.idx.data(), stage_host_ + 8, sizeof(meta32), stream_), "unified prefill meta");
      if (auto it = head_banks_[0].tensors.find("past_key_values.0.index_lengths"); it != head_banks_[0].tensors.end()) {
        plane_.Check(plane_.device_memset(it->second->ptr, 0, it->second->Bytes(), stream_), "zero muted head len");
      }
      if (f.dense_info.HasInput("inputs_embeds") ||
          (stage0_ && f.stage0_dense_info.HasInput("inputs_embeds"))) {
        if (!stage0_ && model_.EmbeddingTable().data != nullptr) {
          plane_.EmbedRows(stream_, model_.EmbeddingTable(), d_tokens_.data() + 8 * pos, f.embeds.data(),
                           static_cast<int>(m));
        } else {
          f.embeds_host_fence.WaitBeforeRefill(plane_, stream_);
          model_.RunCpuEmbedding(chunk.data() + lo, m, f.embeds_host.data());
          if (stage0_) {
            ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 embeds)"};
            plane_.Check(plane_.memcpy_h2d(f.stage0_embeds.data(), f.embeds_host.data(), m * embed_row_bytes,
                                           stage0_->stream),
                         "upload stage0 inputs_embeds");
            f.embeds_host_fence.RecordUpload(plane_, f.ev_s0_embeds_uploaded, stage0_->stream);
          } else {
            plane_.Check(plane_.memcpy_h2d(f.embeds.data(), f.embeds_host.data(), m * embed_row_bytes, stream_),
                         "upload inputs_embeds");
          }
        }
      }
      // Only an upload of host memory needs a wait. Without one the graph run is prepared while ple_rows is running.
      if (stage0_ || (f.dense_info.HasInput("inputs_embeds") && model_.EmbeddingTable().data == nullptr)) {
        SyncStream();
      } else if (plane_.submit) {
        static_cast<void>(plane_.submit(stream_));
      }
      // Overlap the next prefill chunk's host PLE gather behind this chunk's GPU execution.
      if (plane_.prefetch_ple_rows) {
        bool prefill_ple_prefetch = true;
        GetQwen4Env("PREFILL_PLE_PREFETCH", prefill_ple_prefetch);
        if (prefill_ple_prefetch) {
          if (lo + m < n && m >= 2) {
            const size_t next_m = NextQwen4PromptRun(n - (lo + m), chunk_tokens);
            if (next_m >= 32) {
              (void)plane_.prefetch_ple_rows(params_dev_.data(), chunk.data() + lo + m, static_cast<int>(next_m),
                                             chunk[lo + m - 2], chunk[lo + m - 1]);
            }
          } else if (lo + m == n && next_ple_tokens.size() >= 32) {
            (void)plane_.prefetch_ple_rows(params_dev_.data(), next_ple_tokens.data(),
                                           static_cast<int>(next_ple_tokens.size()), next_ple_ctx0, next_ple_ctx1);
            next_ple_tokens.clear();
          }
        }
      }

      std::unordered_map<std::string, size_t> chunk_bridge_offsets;
      size_t chunk_bridge_bytes = 0;
      if (stage0_) {
        for (const auto& bspec : model_.bridge_specs_) {
          chunk_bridge_bytes = ((chunk_bridge_bytes + 255) & ~size_t{255});
          chunk_bridge_offsets.emplace(bspec.name, chunk_bridge_bytes);
          chunk_bridge_bytes += bspec.BytesFor(1, static_cast<int64_t>(m));
        }
        chunk_bridge_bytes = ((std::max<size_t>(chunk_bridge_bytes, 256) + 255) & ~size_t{255});

        // Copy chunk tokens, metadata, and PLE embeddings from Stage 1 GPU -> Stage 0 GPU, then run Stage 0 prefill.
        plane_.Check(plane_.event_record(stage0_->ev_inputs_ready, stream_), "record prefill ev_inputs_ready");

        {
          ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 prefill)"};
          plane_.Check(plane_.stream_wait_event(stage0_->stream, stage0_->ev_inputs_ready), "stage0 wait prefill inputs");
          plane_.Check(plane_.memcpy_peer(f.stage0_tokens.data(), stage0_->device_id, d_tokens_.data() + 8 * pos,
                                          stage1_device_id_, m * 8, stage0_->stream),
                       "peer prefill tokens");
          plane_.Check(plane_.memcpy_peer(f.stage0_idx.data(), stage0_->device_id, f.idx.data(), stage1_device_id_, 16,
                                          stage0_->stream),
                       "peer prefill idx");
          plane_.Check(plane_.memcpy_peer(f.stage0_ples.data(), stage0_->device_id, f.ples.data(), stage1_device_id_,
                                          m * static_cast<size_t>(ple_width_) * 2, stage0_->stream),
                       "peer prefill ples");
          // Host fence before the Stage 0 Run; see RunTarget.
          plane_.Check(plane_.stream_sync(stage0_->stream), "stage0 prefill inputs landed");

          auto s0_binding = OrtIoBinding::Create(*f.stage0_dense);
          std::vector<std::unique_ptr<OrtValue>> s0_views;
          auto s0_view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
            size_t count = 1;
            for (int64_t d : shape) count *= static_cast<size_t>(d);
            s0_views.push_back(
                OrtValue::CreateTensor(*stage0_->memory_info, ptr, count * Ort::SizeOf(type), shape, type));
            return *s0_views.back();
          };
          for (const auto& name : f.stage0_inputs) {
            if (name == "input_ids")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_tokens.data(), {1, int64_t(m)}, i64));
            else if (name == "inputs_embeds")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_embeds.data(), {1, int64_t(m), embed_width}, bf16));
            else if (name == "attention_mask")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_ones.data(), {1, int64_t(m)}, i64));
            else if (name == "position_ids")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_arange64.data() + 8 * pos, {1, int64_t(m)}, i64));
            else if (name == "committed_length")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_idx.data() + 0, {1}, i32));
            else if (name == "sequence_length_minus_one")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_idx.data() + 4, {1}, i32));
            else if (name == "cumulative_sequence_lengths")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_idx.data() + 8, {2}, i32));
            else if (name == "state_update_capture_count")
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_idx.data() + 8, {1}, i32));
            else if (name == ple_name)
              s0_binding->BindInput(name.c_str(), s0_view(f.stage0_ples.data(), {1, int64_t(m), ple_width_}, bf16));
            else if (stage0_->store.count(name))
              s0_binding->BindInput(name.c_str(), *stage0_->store.at(name)->value);
            else if (stage0_->shared.count(name))
              s0_binding->BindInput(name.c_str(), *stage0_->shared.at(name)->value);
            else if (stage0_->banks[0].tensors.count(name))
              s0_binding->BindInput(name.c_str(), *stage0_->banks[0].tensors.at(name)->value);
            else
              throw std::runtime_error("qwen4_graph: unsupported unified Stage 0 prefill input " + name);
          }
          std::unordered_map<std::string, const Qwen4BridgeTensorSpec*> bspec_map;
          for (const auto& bspec : model_.bridge_specs_) bspec_map.emplace(bspec.name, &bspec);
          for (const auto& name : f.stage0_outputs) {
            if (name.rfind("present_mid.", 0) == 0) {
              const std::string in_n = "past_key_values." + name.substr(12);
              s0_binding->BindOutput(name.c_str(), *stage0_->banks[2].tensors.at(in_n)->value);
            } else if (name.rfind("present_mid2.", 0) == 0) {
              const std::string in_n = "past_key_values." + name.substr(13);
              s0_binding->BindOutput(name.c_str(), *stage0_->banks[3].tensors.at(in_n)->value);
            } else if (name.rfind("present_mid3.", 0) == 0) {
              const std::string in_n = "past_key_values." + name.substr(13);
              s0_binding->BindOutput(name.c_str(), *stage0_->banks[4].tensors.at(in_n)->value);
            } else if (name.rfind("state_update.", 0) == 0) {
              s0_binding->BindOutput(name.c_str(), *stage0_->state_update_tensors.at(name)->value);
            } else if (name.rfind("present.", 0) == 0) {
              const std::string in_n = "past_key_values." + name.substr(8);
              OrtValue& val = stage0_->store.count(in_n)    ? *stage0_->store.at(in_n)->value
                              : stage0_->shared.count(in_n) ? *stage0_->shared.at(in_n)->value
                                                            : *stage0_->banks[1].tensors.at(in_n)->value;
              s0_binding->BindOutput(name.c_str(), val);
            } else if (auto bit = bspec_map.find(name); bit != bspec_map.end()) {
              const auto* bspec = bit->second;
              uint8_t* const s0_br_base =
                  f.stage0_bridge_out.size() > 0 ? f.stage0_bridge_out.data() : f.pipe_stage0_bridge_out[0].data();
              s0_binding->BindOutput(
                  name.c_str(),
                  s0_view(s0_br_base + chunk_bridge_offsets.at(name),
                          bspec->ShapeFor(1, static_cast<int64_t>(m)),
                          static_cast<ONNXTensorElementDataType>(bspec->elem_type)));
            } else {
              s0_binding->BindOutput(name.c_str(), *stage0_->memory_info);
            }
          }
          RunSession(*f.stage0_dense, f.run_options.get(), *s0_binding, &prompt_run);
          plane_.Check(plane_.memcpy_d2d(stage0_->banks[0].arena.data(), stage0_->banks[1].arena.data(),
                                         stage0_->banks[0].arena.size(), stage0_->stream),
                       "commit stage0 unified bank 0");
          uint8_t* const s0_br_base =
              f.stage0_bridge_out.size() > 0 ? f.stage0_bridge_out.data() : f.pipe_stage0_bridge_out[0].data();
          uint8_t* const s1_br_base =
              f.stage1_bridge_in.size() > 0 ? f.stage1_bridge_in.data() : f.pipe_stage1_bridge_in[0].data();
          plane_.Check(plane_.memcpy_peer(s1_br_base, stage1_device_id_,
                                          s0_br_base, stage0_->device_id,
                                          chunk_bridge_bytes, stage0_->stream),
                       "peer prefill bridge stage0 -> stage1");
          plane_.Check(plane_.event_record(stage0_->ev_stage0_done, stage0_->stream), "record prefill ev_stage0_done");
        }

        plane_.Check(plane_.stream_wait_event(stream_, stage0_->ev_stage0_done), "stage1 wait prefill stage0");
      }

      auto binding = OrtIoBinding::Create(*f.dense);
      std::vector<std::unique_ptr<OrtValue>> views;
      auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
        size_t count = 1;
        for (int64_t d : shape) count *= static_cast<size_t>(d);
        views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
        return *views.back();
      };
      std::unordered_map<std::string, const Qwen4BridgeTensorSpec*> s1_bspec_map;
      if (stage0_) {
        for (const auto& bspec : model_.bridge_specs_) s1_bspec_map.emplace(bspec.name, &bspec);
      }
      for (const auto& name : f.dense_inputs) {
        if (BindPendingStateUpdateInput(*binding, name, 0, 1, 0, false)) continue;
        if (name == "input_ids")
          binding->BindInput(name.c_str(), view(d_tokens_.data() + 8 * pos, {1, int64_t(m)}, i64));
        else if (name == "inputs_embeds")
          binding->BindInput(name.c_str(), view(f.embeds.data(), {1, int64_t(m), embed_width}, bf16));
        else if (name == "attention_mask")
          binding->BindInput(name.c_str(), view(f.ones.data(), {1, int64_t(m)}, i64));
        else if (name == "position_ids")
          binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * pos, {1, int64_t(m)}, i64));
        else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
        {
          const int64_t tree_rows = static_cast<int64_t>(m);
          binding->BindInput(name.c_str(),
                             view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
        } else if (name == "committed_length")
          binding->BindInput(name.c_str(), view(f.idx.data() + 0, {1}, i32));
        else if (name == "sequence_length_minus_one")
          binding->BindInput(name.c_str(), view(f.idx.data() + 4, {1}, i32));
        else if (name == "cumulative_sequence_lengths")
          binding->BindInput(name.c_str(), view(f.idx.data() + 8, {2}, i32));
        else if (name == "state_update_capture_count")
          binding->BindInput(name.c_str(), view(f.idx.data() + 8, {1}, i32));
        else if (name == ple_name)
          binding->BindInput(name.c_str(), view(f.ples.data(), {1, int64_t(m), ple_width_}, bf16));
        else if (fold_tensors_.count(name))
          binding->BindInput(name.c_str(), *fold_tensors_.at(name)->value);
        else if (name.rfind("head.past_key_values.0.", 0) == 0) {
          const std::string sub = "past_key_values.0." + name.substr(23);
          OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[0].tensors.at(sub)->value;
          binding->BindInput(name.c_str(), val);
        } else if (store_.count(name))
          binding->BindInput(name.c_str(), *store_.at(name)->value);
        else if (shared_.count(name))
          binding->BindInput(name.c_str(),
                             view(shared_.at(name)->ptr, PromptIndexKeyShape(name, pos + m), shared_.at(name)->type));
        else if (banks_[0].tensors.count(name))
          binding->BindInput(name.c_str(), *banks_[0].tensors.at(name)->value);
        else if (auto bit = s1_bspec_map.find(name); bit != s1_bspec_map.end()) {
          const auto* bspec = bit->second;
          uint8_t* const s1_br_base =
              f.stage1_bridge_in.size() > 0 ? f.stage1_bridge_in.data() : f.pipe_stage1_bridge_in[0].data();
          binding->BindInput(
              name.c_str(),
              view(s1_br_base + chunk_bridge_offsets.at(name),
                   bspec->ShapeFor(1, static_cast<int64_t>(m)),
                   static_cast<ONNXTensorElementDataType>(bspec->elem_type)));
        } else
          throw std::runtime_error("qwen4_graph: unsupported unified target prefill input " + name);
      }
      const size_t tok_rows = std::min<size_t>(m, static_cast<size_t>(verify_rows_));
      for (const auto& name : f.dense_outputs) {
        if (name == "hidden_states" || name == "hidden_states_out")
          binding->BindOutput(name.c_str(), view(d_prompt_hidden_.data() + (DraftsFromAux() ? 0 : pos * row_bytes), {1, int64_t(m), hidden_width_}, bf16));
        else if (name == "aux_hidden_states") {
          if (!DraftsFromAux()) throw std::runtime_error("Unexpected DFlash auxiliary prefill output");
          // A DSpine2 target emits the aux rows of the last verify block of a run only.
          const size_t aux_rows = dspine2_ ? tok_rows : m;
          binding->BindOutput(name.c_str(), view(d_dflash_prompt_.data() + (dspine2_ ? 0 : feature_rows) * dflash_width_ * 2,
                                                 {1, int64_t(aux_rows), int64_t(dflash_width_)}, bf16));
        } else if (name == "next_tokens")
          binding->BindOutput(name.c_str(), view(f.scratch.data(), {1, int64_t(tok_rows)}, i64));
        else if (const char* state_in = Qwen4FoldStateInput(name))
          binding->BindOutput(name.c_str(), *fold_tensors_.at(state_in)->value);
        else if (name == "validation.aggregate")
          binding->BindOutput(name.c_str(), view(f.scratch.data() + 64, {int64_t(status_count_)}, i32));
        else if (name == "present_position_ids")
          binding->BindOutput(name.c_str(), *store_.at("past_position_ids")->value);
        else if (name.rfind("present_mid.", 0) == 0) {
          const std::string in_n = "past_key_values." + name.substr(12);
          binding->BindOutput(name.c_str(), *banks_[2].tensors.at(in_n)->value);
        } else if (name.rfind("present_mid2.", 0) == 0) {
          const std::string in_n = "past_key_values." + name.substr(13);
          binding->BindOutput(name.c_str(), *banks_[3].tensors.at(in_n)->value);
        } else if (name.rfind("present_mid3.", 0) == 0) {
          const std::string in_n = "past_key_values." + name.substr(13);
          binding->BindOutput(name.c_str(), *banks_[4].tensors.at(in_n)->value);
        } else if (name.rfind("state_update.", 0) == 0) {
          binding->BindOutput(name.c_str(), *state_update_tensors_.at(name)->value);
        } else if (name.rfind("present.", 0) == 0) {
          const std::string in_n = "past_key_values." + name.substr(8);
          OrtValue& val =
              store_.count(in_n)    ? *store_.at(in_n)->value
              : shared_.count(in_n) ? view(shared_.at(in_n)->ptr, PromptIndexKeyShape(in_n, pos + m), shared_.at(in_n)->type)
                                    : *banks_[1].tensors.at(in_n)->value;
          binding->BindOutput(name.c_str(), val);
        } else if (name.rfind("head.present_mid.0.", 0) == 0) {
          const std::string sub = "past_key_values.0." + name.substr(19);
          OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[2].tensors.at(sub)->value;
          binding->BindOutput(name.c_str(), val);
        } else if (name.rfind("head.present_mid2.0.", 0) == 0 || name.rfind("head.present_mid3.0.", 0) == 0) {
          const std::string sub = "past_key_values.0." + name.substr(20);
          OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[2].tensors.at(sub)->value;
          binding->BindOutput(name.c_str(), val);
        } else if (name.rfind("head.present_s1.0.", 0) == 0 || name.rfind("head.present_s2.0.", 0) == 0) {
          const std::string sub = "past_key_values.0." + name.substr(18);
          OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[1].tensors.at(sub)->value;
          binding->BindOutput(name.c_str(), val);
        } else if (name.rfind("head.present.0.", 0) == 0) {
          const std::string sub = "past_key_values.0." + name.substr(15);
          OrtValue& val = head_store_.count(sub) ? *head_store_.at(sub)->value : *head_banks_[1].tensors.at(sub)->value;
          binding->BindOutput(name.c_str(), val);
        } else {
          binding->BindOutput(name.c_str(), *memory_info_);
        }
      }
      const DrainStreamOnException drain{plane_, stream_};
      RunSession(*f.dense, PromptRunOptions(), *binding, &prompt_run);
      if (lo + m == n) GrowKvForNextPromptChunk(0, base + n, total_expected);  // reading the logits below waits for the GPU
      if (lo + m == n) SaveSamplingLogits(*binding, 0,
                                          std::min<size_t>(m, static_cast<size_t>(verify_rows_)) - 1);
      plane_.or_status(stream_, f.scratch.data() + 64, static_cast<int>(status_count_), ctl_.data());
      plane_.Check(plane_.memcpy_d2d(banks_[0].arena.data(), banks_[1].arena.data(), banks_[0].arena.size(), stream_),
                   "commit unified bank 0");
      SyncStream();  // also before the next chunk reuses the pinned staging memory
      if (release) map_kv(base + n);
      f.dense_length += m;
      max_warmed_prefill_chunk_ = std::max(max_warmed_prefill_chunk_, m);
      lo += m;
      feature_rows += m;
      if (!dspine2_ && lo < n && feature_rows < static_cast<size_t>(f.chunk)) continue;
      if (DraftsFromAux() && (!token_samplers_[0] || SampledDflashActive(0))) {
        // Every run of a DSpine2 target is a chunk of its own: the aux rows of its last verify block.
        const size_t produced_rows = dspine2_ ? tok_rows : feature_rows;
        const Qwen4DflashPromptFeatures::Chunk produced{base + lo - produced_rows, produced_rows};
        if (const auto ingest = slot_dflash_prompt_[0].ChunkDone(produced, lo == n, total_expected)) {
          Draft(d_dflash_prompt_.data(), ingest->rows, ingest->position, 0, false);
        }
      }
      feature_rows = 0;
    }
    ledger_.AdvancePrompt(n);
    const size_t last_tok_idx = std::min<size_t>(last_m, static_cast<size_t>(verify_rows_)) - 1;
    const size_t last_hidden_row = DraftsFromAux() ? (last_m - 1) : (ledger_.Length() - 1);
    plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data(), d_prompt_hidden_.data() + last_hidden_row * row_bytes, row_bytes, stream_),
                 "last hidden");
    plane_.Check(plane_.memcpy_d2h(stage_host_ + 4, f.scratch.data() + 8 * last_tok_idx, 8, stream_), "read prediction");
    SyncStream();
    if (ReadCtl(5) != 0) CheckDeviceStatus("unified prefill", nullptr);
    pending_ = static_cast<int32_t>(stage_host_[4]);
    MutedPrefill(false);
    slot_ledgers_[0] = ledger_;
    slot_pending_[0] = pending_;
    return;
  }

  for (size_t lo = 0; lo < n;) {
    const size_t pos = base + lo;  // == f.dense_length
    size_t max_m = static_cast<size_t>(f.chunk);
    if (pos >= 16384 && max_m > 2048) {
      max_m = std::min<size_t>(max_m, 2048);
    }
    const size_t m = std::min(max_m, n - lo);
    const Qwen4PromptRunHints prompt_run{total_expected, PromptChunkCompactExperts(pos, m),
                                         run_hints_.CompletesPrompt(pos + m)};
    plane_.Check(plane_.ple_rows(stream_, params_dev_.data(), d_tokens_.data() + 8 * pos, static_cast<int>(m),
                                 ctx_commit_.data(), ctx_b_.data(), f.ples.data()),
                 "ple_rows");
    plane_.Check(plane_.memcpy_d2d(ctx_commit_.data(), ctx_b_.data(), 16, stream_), "ctx commit");
    const int64_t last_row = static_cast<int64_t>(m) - 1;
    plane_.Check(plane_.memcpy_h2d(f.idx.data(), &last_row, 8, stream_), "logits_indices");
    if (f.dense_info.HasInput("inputs_embeds")) {
      model_.RunCpuEmbedding(chunk.data() + lo, m, f.embeds_host.data());
      plane_.Check(plane_.memcpy_h2d(f.embeds.data(), f.embeds_host.data(), m * embed_row_bytes, stream_),
                   "upload inputs_embeds");
    }

    auto binding = OrtIoBinding::Create(*f.dense);
    std::vector<std::unique_ptr<OrtValue>> views;
    auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
      size_t count = 1;
      for (int64_t d : shape) count *= static_cast<size_t>(d);
      views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
      return *views.back();
    };
    for (const auto& name : f.dense_inputs) {
      if (BindPendingStateUpdateInput(*binding, name, 0, 1, 0, false)) continue;
      if (name == "input_ids")
        binding->BindInput(name.c_str(), view(d_tokens_.data() + 8 * pos, {1, int64_t(m)}, i64));
      else if (name == "inputs_embeds")
        binding->BindInput(name.c_str(), view(f.embeds.data(), {1, int64_t(m), embed_width}, bf16));
      else if (name == "attention_mask")
        binding->BindInput(name.c_str(), view(f.ones.data(), {1, int64_t(pos + m)}, i64));
      else if (name == "position_ids")
        binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * pos, {1, int64_t(m)}, i64));
      else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
      {
        const int64_t tree_rows = static_cast<int64_t>(m);
        binding->BindInput(name.c_str(),
                           view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
      } else if (name == "logits_indices")
        binding->BindInput(name.c_str(), view(f.idx.data(), {1}, i64));
      else if (name == ple_name)
        binding->BindInput(name.c_str(), view(f.ples.data(), {1, int64_t(m), ple_width_}, bf16));
      else {
        auto it = f.states.find(name);
        OrtValue* value = it != f.states.end() ? it->second.get() : f.initial.at(name).get();
        binding->BindInput(name.c_str(), *value);
      }
    }
    for (const auto& name : f.dense_outputs) {
      if (name == "hidden_states")
        binding->BindOutput(name.c_str(), view(d_prompt_hidden_.data() + pos * row_bytes, {1, int64_t(m), hidden_width_}, bf16));
      else
        binding->BindOutput(name.c_str(), *memory_info_);
    }
    RunSession(*f.dense, f.run_options.get(), *binding, &prompt_run);
    SyncStream();

    const auto names = binding->GetOutputNames();
    auto values = binding->GetOutputValues();
    std::map<std::string, std::unique_ptr<OrtValue>> next;
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == "present_position_ids")
        next["past_position_ids"] = std::move(values[i]);
      else if (names[i].rfind("present.", 0) == 0)
        next["past_key_values." + names[i].substr(8)] = std::move(values[i]);
      else if (names[i] == "logits")
        f.logits = std::move(values[i]);
    }
    f.states = std::move(next);
    f.dense_length += m;
    lo += m;
  }
  ledger_.AdvancePrompt(n);

  // Last prompt row: logits (host argmax, smallest index on ties like the device argmax), last hidden row.
  const auto shape_info = f.logits->GetTensorTypeAndShapeInfo();
  const auto shape = shape_info->GetShape();
  size_t rows = 1;
  for (size_t d = 0; d + 1 < shape.size(); ++d) rows *= static_cast<size_t>(shape[d]);
  if (shape.back() != vocab_) throw std::runtime_error("qwen4_graph: unexpected dense logits shape");
  const auto logits_type = shape_info->GetElementType();
  const size_t logits_row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(logits_type);
  if (token_samplers_[0]) {
    sampling_logits_[0] = ReadLogits(f.logits->GetTensorMutableRawData(), logits_type, rows - 1);
  }
  std::vector<uint8_t> raw(logits_row_bytes);
  plane_.Check(plane_.memcpy_d2h(raw.data(), static_cast<uint8_t*>(f.logits->GetTensorMutableRawData()) + (rows - 1) * logits_row_bytes,
                                 raw.size(), stream_),
               "read logits");
  plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data(), d_prompt_hidden_.data() + (ledger_.Length() - 1) * row_bytes, row_bytes, stream_),
               "last hidden");
  SyncStream();
  f.logits.reset();
  pending_ = Qwen4ArgmaxLogits(raw.data(), logits_type, static_cast<size_t>(vocab_));
}

// Dense state (KV, positions, GDN / conv / PLE state, raw index keys) -> packed decode state: KV rows into the fixed store,
// GDN state transposed into ring bank 0, PLE / conv state copied, raw index keys pooled into the shared compressed keys
// (+ pending rows and lengths). Mirrors handoff.py (HandoffWriter.write).
void Qwen4GraphEngine::FastHandoff(size_t slot_idx) {
  FastPrefillState& f = *fast_;
  if (f.unified) return;
  if (slot_idx != 0) throw std::logic_error("qwen4_graph: the non-unified dense hand-off serves slot 0 only");
  const size_t P = ledger_.Length();
  if (ledger_.Bank() != 0) throw std::logic_error("qwen4_graph: the dense hand-off writes bank 0");
  if (f.dense_length != P) throw std::runtime_error("qwen4_graph: dense state length differs from the prompt length");
  auto dense_ptr = [&](const std::string& name) -> uint8_t* {
    auto it = f.states.find(name);
    if (it == f.states.end()) throw std::runtime_error("qwen4_graph: dense state lacks " + name);
    return static_cast<uint8_t*>(it->second->GetTensorMutableRawData());
  };
  const auto& qc = *f.consts;
  for (auto& [name, t] : store_) {
    const uint8_t* src = dense_ptr(name);
    if (name == "past_position_ids") {
      plane_.Check(plane_.memcpy_d2d(t->ptr, src, P * 8, stream_), "handoff positions");
    } else if (t->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
      // [1, 2, cap, 256] <- [1, 2, P, 256]
      const size_t head_dst = static_cast<size_t>(capacity_) * 256 * 2, head_src = P * 256 * 2;
      for (int h = 0; h < 2; ++h)
        plane_.Check(plane_.memcpy_d2d(t->ptr + h * head_dst, src + h * head_src, head_src, stream_), "handoff kv");
    } else if (t->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || t->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) {
      if (!plane_.quantize_kv)
        throw std::runtime_error("qwen4_graph: plane library lacks qwen4_plane_quantize_kv for quantized KV cache");
      const int layer = LayerOf(name);
      const std::string tail = TailOf(name);
      const auto& smap = (tail == "key") ? qc.target.kscale : qc.target.vscale;
      auto sit = smap.find(layer);
      if (sit == smap.end())
        throw std::runtime_error("qwen4_graph: missing KV scale in qsa_consts for " + name);
      const int mode = (t->type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) ? 1 : 2;
      const size_t head_dst = static_cast<size_t>(capacity_) * 256, head_src = P * 256 * 2;
      for (int h = 0; h < 2; ++h) {
        plane_.quantize_kv(stream_, src + h * head_src, t->ptr + h * head_dst, sit->second + h * 256 * sizeof(float),
                           static_cast<int>(P), 256, 256, mode);
      }
    } else {
      throw std::runtime_error("qwen4_graph: unsupported store tensor dtype for " + name);
    }
  }
  const size_t blocks = P / kRatio, pending = P % kRatio;
  for (auto& [name, t] : banks_[0].tensors) {
    const std::string tail = TailOf(name);
    if (tail == "index_buffer" || tail == "index_lengths") continue;
    const uint8_t* src = dense_ptr(name);
    if (tail == "recurrent_state") {
      // dense [V, K] -> packed [K, V]; shape [1, heads, 128, 128] fp32
      plane_.transpose_f32(stream_, src, t->ptr, static_cast<int>(t->shape.back()),
                           static_cast<int>(t->Bytes() / (4 * t->shape.back() * t->shape.back())));
    } else {
      plane_.Check(plane_.memcpy_d2d(t->ptr, src, t->Bytes(), stream_), "handoff state");
    }
  }
  const int32_t lengths[2] = {static_cast<int32_t>(blocks), static_cast<int32_t>(pending)};
  if (!shared_.empty()) qc.target.RequireRopePositions(blocks, "target");
  for (auto& [name, shared] : shared_) {
    const int layer = LayerOf(name);
    const uint8_t* raw = dense_ptr(name);  // raw per-token keys bf16 [1, P, 128]
    const std::string base = "past_key_values." + std::to_string(layer) + ".";
    auto knorm = qc.target.knorm.find(layer);
    if (knorm == qc.target.knorm.end()) throw std::runtime_error("qwen4_graph: no QSA key norm for layer " + std::to_string(layer));
    plane_.pool_keys(stream_, raw, static_cast<int>(blocks), knorm->second, qc.target.cos, qc.target.sin, qc.target.width,
                     qc.epsilon, 0, shared->ptr);
    if (pending)
      plane_.Check(plane_.memcpy_d2d(banks_[0].tensors.at(base + "index_buffer")->ptr, raw + blocks * kRatio * 128 * 2,
                                     pending * 128 * 2, stream_),
                   "handoff index buffer");
    plane_.Check(plane_.memcpy_h2d(banks_[0].tensors.at(base + "index_lengths")->ptr, lengths, 8, stream_), "handoff index lengths");
  }
  SyncStream();  // `lengths` lives on the stack
  f.states.clear();
  f.logits.reset();
}

// Batched head prompt prefill: KV-only head model over rows p = 1..P-1 = (token p, target hidden p-1) in chunks, written to
// head slot p-1, then the pooled index keys / pending rows / lengths. Mirrors head_kv.py.
void Qwen4GraphEngine::FastHeadKvPrefill() {
  FastPrefillState& f = *fast_;
  const size_t P = ledger_.Length();
  if (P < 2) {
    head_length_ = 0;
    return;
  }
  const size_t rows = P - 1;
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  const int embed_width = model_.config_->model.decoder.hidden_size;
  const size_t embed_row_bytes = static_cast<size_t>(embed_width) * 2;
  const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  if (f.unified) {
    const size_t head_chunk = static_cast<size_t>(f.chunk);
    head_cur_ = 0;
    for (size_t lo = 0; lo < rows; lo += head_chunk) {
      const size_t m = std::min(head_chunk, rows - lo);
      const int32_t committed = static_cast<int32_t>(lo);
      plane_.Check(plane_.memcpy_h2d(f.idx.data(), &committed, sizeof(committed), stream_), "head committed");
      auto binding = OrtIoBinding::Create(*f.head_kv);
      std::vector<std::unique_ptr<OrtValue>> views;
      auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
        size_t count = 1;
        for (int64_t d : shape) count *= static_cast<size_t>(d);
        views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
        return *views.back();
      };
      for (const auto& name : f.head_kv->GetInputNames()) {
        if (name == "input_ids")
          binding->BindInput(name.c_str(), view(d_tokens_.data() + 8 * (1 + lo), {1, int64_t(m)}, i64));
        else if (name == "position_ids")
          binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * (1 + lo), {1, int64_t(m)}, i64));
        else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
        {
          const int64_t tree_rows = static_cast<int64_t>(m);
          binding->BindInput(name.c_str(),
                             view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
        } else if (name == "hidden_states")
          binding->BindInput(name.c_str(), view(d_prompt_hidden_.data() + lo * row_bytes, {1, int64_t(m), hidden_width_}, bf16));
        else if (name == "committed_length")
          binding->BindInput(name.c_str(), view(f.idx.data(), {1}, i32));
        else if (head_store_.count(name))
          binding->BindInput(name.c_str(), *head_store_.at(name)->value);
        else if (head_banks_[0].tensors.count(name))
          binding->BindInput(name.c_str(), *head_banks_[0].tensors.at(name)->value);
        else
          throw std::runtime_error("qwen4_graph: unsupported unified head_r2 prefill input " + name);
      }
      for (const auto& name : f.head_kv->GetOutputNames()) {
        const std::string state = "past_key_values." + name.substr(name.find('.') + 1);
        if (name == "validation.aggregate")
          binding->BindOutput(name.c_str(), view(f.scratch.data(), {int64_t(head_r2_.status_count)}, i32));
        else if (name.rfind("present_mid.", 0) == 0) {
          OrtValue& val = head_store_.count(state) ? *head_store_.at(state)->value : *head_banks_[2].tensors.at(state)->value;
          binding->BindOutput(name.c_str(), val);
        } else if (name.rfind("present.", 0) == 0) {
          OrtValue& val = head_store_.count(state) ? *head_store_.at(state)->value : *head_banks_[1].tensors.at(state)->value;
          binding->BindOutput(name.c_str(), val);
        } else {
          binding->BindOutput(name.c_str(), *memory_info_);
        }
      }
      RunSession(*f.head_kv, f.run_options.get(), *binding);
      plane_.or_status(stream_, f.scratch.data(), static_cast<int>(head_r2_.status_count), ctl_.data());
      for (auto& entry : head_banks_[1].tensors) {
        plane_.Check(plane_.memcpy_d2d(head_banks_[0].tensors.at(entry.first)->ptr, entry.second->ptr, entry.second->Bytes(), stream_),
                     "commit unified head bank 0");
      }
      SyncStream();
    }
    if (ReadCtl(5) != 0) CheckDeviceStatus("unified head prefill", nullptr);
    head_length_ = static_cast<int>(rows);
    return;
  }
  const DevTensor& key_tensor = *head_store_.at("past_key_values.0.key");
  const DevTensor& value_tensor = *head_store_.at("past_key_values.0.value");
  uint8_t* key = key_tensor.ptr;
  uint8_t* value = value_tensor.ptr;
  const bool kv_quant =
      (key_tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || key_tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN);
  const int kv_mode = (key_tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) ? 1 : 2;
  const size_t elem_bytes = kv_quant ? 1 : 2;
  const size_t head_stride = static_cast<size_t>(capacity_) * 256 * elem_bytes;
  const auto& qc = f.consts->head;
  const uint8_t* head_kscale = nullptr;
  const uint8_t* head_vscale = nullptr;
  if (kv_quant) {
    if (!plane_.quantize_kv)
      throw std::runtime_error("qwen4_graph: plane library lacks qwen4_plane_quantize_kv for quantized head KV cache");
    auto ksit = qc.kscale.find(0);
    auto vsit = qc.vscale.find(0);
    if (ksit == qc.kscale.end() || vsit == qc.vscale.end())
      throw std::runtime_error("qwen4_graph: missing head KV scale in qsa_consts");
    head_kscale = ksit->second;
    head_vscale = vsit->second;
  }
  const size_t head_chunk = std::min<size_t>(static_cast<size_t>(f.chunk), 512);
  for (size_t lo = 0; lo < rows; lo += head_chunk) {
    const size_t m = std::min(head_chunk, rows - lo);
    if (f.head_kv_info.HasInput("inputs_embeds")) {
      std::vector<int64_t> h_ids(m);
      for (size_t i = 0; i < m; ++i) h_ids[i] = prompt_tokens_[1 + lo + i];
      model_.RunCpuEmbedding(h_ids.data(), m, f.embeds_host.data());
      plane_.Check(plane_.memcpy_h2d(f.embeds.data(), f.embeds_host.data(), m * embed_row_bytes, stream_),
                   "upload head_kv inputs_embeds");
    }
    auto binding = OrtIoBinding::Create(*f.head_kv);
    std::vector<std::unique_ptr<OrtValue>> views;
    auto view = [&](void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) -> OrtValue& {
      size_t count = 1;
      for (int64_t d : shape) count *= static_cast<size_t>(d);
      views.push_back(OrtValue::CreateTensor(*memory_info_, ptr, count * Ort::SizeOf(type), shape, type));
      return *views.back();
    };
    for (const auto& name : f.head_kv->GetInputNames()) {
      if (name == "input_ids")
        binding->BindInput(name.c_str(), view(d_tokens_.data() + 8 * (1 + lo), {1, int64_t(m)}, i64));
      else if (name == "inputs_embeds")
        binding->BindInput(name.c_str(), view(f.embeds.data(), {1, int64_t(m), embed_width}, bf16));
      else if (name == "attention_mask")
        binding->BindInput(name.c_str(), view(f.ones.data(), {1, int64_t(m)}, i64));
      else if (name == "position_ids")
        binding->BindInput(name.c_str(), view(d_arange64_.data() + 8 * (1 + lo), {1, int64_t(m)}, i64));
      else if (name == kQwen4TreeParentIds)  // a linear run of a tree-capable target: every row is -2
      {
        const int64_t tree_rows = static_cast<int64_t>(m);
        binding->BindInput(name.c_str(),
                           view(TreeLinearParents(tree_rows), {tree_rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32));
      } else if (name == "past_position_ids")
        binding->BindInput(name.c_str(), view(f.scratch.data(), {1, 0}, i64));
      else if (name == "past_key_values.0.index_key")
        binding->BindInput(name.c_str(), view(f.scratch.data(), {1, 0, 128}, bf16));
      else if (name == "hidden_states")
        binding->BindInput(name.c_str(), view(d_prompt_hidden_.data() + lo * row_bytes, {1, int64_t(m), hidden_width_}, bf16));
      else
        throw std::runtime_error("qwen4_graph: unsupported head_kv input " + name);
    }
    for (const char* name : {"key", "value", "index_key"}) binding->BindOutput(name, *memory_info_);
    RunSession(*f.head_kv, f.run_options.get(), *binding);
    const auto names = binding->GetOutputNames();
    auto values = binding->GetOutputValues();
    for (size_t i = 0; i < names.size(); ++i) {
      uint8_t* src = static_cast<uint8_t*>(values[i]->GetTensorMutableRawData());
      const auto shape = values[i]->GetTensorTypeAndShapeInfo()->GetShape();
      if (names[i] == "key") {
        if (shape.size() == 4 && shape[1] == 2 && shape[2] == int64_t(m) && shape[3] == 256) {
          // [1, 2, m, 256]
          for (int h = 0; h < 2; ++h) {
            if (!kv_quant) {
              plane_.Check(plane_.memcpy_d2d(key + h * head_stride + lo * 512, src + h * m * 512, m * 512, stream_), "head key");
            } else {
              plane_.quantize_kv(stream_, src + h * m * 512, key + h * head_stride + lo * 256,
                                 head_kscale + h * 256 * sizeof(float), static_cast<int>(m), 256, 256, kv_mode);
            }
          }
        } else if (shape.size() == 3 && shape[1] == int64_t(m) && shape[2] == 512) {
          // [1, m, 512] -> per head h columns [256 h, 256 (h+1))
          for (int h = 0; h < 2; ++h) {
            if (!kv_quant) {
              plane_.Check(plane_.memcpy2d_d2d(key + h * head_stride + lo * 512, 512, src + h * 512, 1024, 512, m, stream_), "head key");
            } else {
              plane_.quantize_kv(stream_, src + h * 512, key + h * head_stride + lo * 256,
                                 head_kscale + h * 256 * sizeof(float), static_cast<int>(m), 512, 256, kv_mode);
            }
          }
        } else {
          std::ostringstream message;
          message << "qwen4_graph: unexpected head_kv key shape [";
          for (int64_t d : shape) message << d << ' ';
          throw std::runtime_error(message.str() + "]");
        }
      } else if (names[i] == "value") {
        // [1, m, 512] -> per head h columns [256 h, 256 (h+1))
        if (shape.size() != 3 || shape[1] != int64_t(m) || shape[2] != 512)
          throw std::runtime_error("qwen4_graph: unexpected head_kv value shape");
        for (int h = 0; h < 2; ++h) {
          if (!kv_quant) {
            plane_.Check(plane_.memcpy2d_d2d(value + h * head_stride + lo * 512, 512, src + h * 512, 1024, 512, m, stream_), "head value");
          } else {
            plane_.quantize_kv(stream_, src + h * 512, value + h * head_stride + lo * 256,
                               head_vscale + h * 256 * sizeof(float), static_cast<int>(m), 512, 256, kv_mode);
          }
        }
      } else if (names[i] == "index_key") {
        if (shape.size() != 3 || shape[1] != int64_t(m) || shape[2] != 128)
          throw std::runtime_error("qwen4_graph: unexpected head_kv index_key shape");
        plane_.Check(plane_.memcpy_d2d(f.raw_keys.data() + lo * 256, src, m * 256, stream_), "head raw keys");
      }
    }
    SyncStream();  // the output values die here
  }
  const size_t blocks = rows / kRatio, pending = rows % kRatio;
  qc.RequireRopePositions(blocks, "head");
  plane_.pool_keys(stream_, f.raw_keys.data(), static_cast<int>(blocks), qc.knorm.at(0), qc.cos, qc.sin, qc.width,
                   f.consts->epsilon, 0, head_store_.at("past_key_values.0.index_key")->ptr);
  HeadBank& bank = head_banks_[head_cur_];
  if (pending)
    plane_.Check(plane_.memcpy_d2d(bank.tensors.at("past_key_values.0.index_buffer")->ptr, f.raw_keys.data() + blocks * kRatio * 256,
                                   pending * 256, stream_),
                 "head index buffer");
  const int32_t lengths[2] = {static_cast<int32_t>(blocks), static_cast<int32_t>(pending)};
  plane_.Check(plane_.memcpy_h2d(bank.tensors.at("past_key_values.0.index_lengths")->ptr, lengths, 8, stream_), "head lengths");
  SyncStream();
  head_length_ = static_cast<int>(rows);
}

}  // namespace Generators
