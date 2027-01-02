// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "generator/generators.h"
#include "../search.h"
#include "../tracing.h"
#include "../engine/kv_cache_plan.h"
#include "model.h"
#include "threadpool.h"
#include "runtime_profiles.h"
#include "model_package.h"
#include "env_utils.h"
#include "io/kv_cache.h"
#include "paged_cache_graph.h"
#include "gpt.h"
#include "florence2.h"
#include "decoder_only.h"
#include "qwen4_graph.h"
#include "speculative_decoding.h"
#include "whisper.h"
#include "parakeet.h"
#include "nemotron_speech.h"
#include "nemotron_bolt.h"
#include "moonshine_streaming.h"
#include "multi_modal.h"
#include "lfm2.h"
#include "marian.h"
#include "decoder_only_pipeline.h"
#include "qwen4_graph_plane.h"
#include "qwen_vl_model.h"
#include "ep/amdgpu/interface.h"
#include "ep/amdgpu/logit_reductions.h"
#include "ep/dml/interface.h"
#include "ep/openvino/interface.h"
#include "ep/qnn/interface.h"
#include "ep/ryzenai/interface.h"
#include "session_options.h"

namespace Generators {

namespace {

constexpr const char* kOrtSessionOptionsModelExternalInitializersFileFolderPath =
    "session.model_external_initializers_file_folder_path";
constexpr const char* kOrtSessionOptionEpContextFilePath = "ep.context_file_path";
constexpr const char* kDisableCpuFallback = "session.disable_cpu_ep_fallback";

std::string SessionConfigValue(const OrtSessionOptions& options, const char* key) {
  if (!options.HasConfigEntry(key)) return {};
  size_t size = 0;
  Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, nullptr, &size));
  std::string value(size, '\0');
  Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key, value.data(), &size));
  value.resize(size - 1);
  return value;
}

std::string ReadPagedHostViewGraph(const fs::path& path, const Config::Model::Decoder& decoder,
                                   const OrtSessionOptions& options, std::string* reason = nullptr) {
  const auto fail = [&](std::string msg) -> std::string {
    if (reason) *reason = std::move(msg);
    return {};
  };
  const auto& config = decoder.session_options;
  const std::filesystem::path graph_path{path.c_str()};
  if (graph_path.extension() != ".onnx") {
    return fail("decoder model filename does not have a .onnx extension");
  }
  if (config.providers.size() != 1 || config.providers.front() != "MLXExecutionProvider") {
    return fail("decoder session is not configured with standalone MLXExecutionProvider");
  }
  if (config.custom_ops_library || !config.custom_ops_libraries.empty()) {
    return fail("decoder session configures custom ops libraries");
  }
  if (options.HasConfigEntry("session.load_model_format")) {
    return fail("session.load_model_format is set");
  }
  if (options.HasConfigEntry("ep.context_enable")) {
    return fail("ep.context_enable is set");
  }
  if (GetEnv("ORT_LOAD_CONFIG_FROM_MODEL", kMaxEnvironmentVariableBytes).value_or("1") == "1") {
    return fail("ORT_LOAD_CONFIG_FROM_MODEL is enabled (must not be \"1\")");
  }
  if (SessionConfigValue(options, kDisableCpuFallback) != "1") {
    return fail("session.disable_cpu_ep_fallback is not set to \"1\"");
  }

  auto bytes = ReadPagedCacheGraphFile(graph_path, reason);
  if (bytes.empty()) return {};

  std::vector<std::pair<std::string, std::string>> keys, values;
  const auto group = ResolvePagedKeyValueGroup(decoder);
  for (int layer : group.layer_ids) {
    keys.emplace_back(ComposeKeyValueName(decoder.inputs.past_key_names, layer),
                      ComposeKeyValueName(decoder.outputs.present_key_names, layer));
    values.emplace_back(ComposeKeyValueName(decoder.inputs.past_value_names, layer),
                        ComposeKeyValueName(decoder.outputs.present_value_names, layer));
  }
  if (!HasIsolatedPagedCacheBindings(bytes, decoder.inputs.block_table, keys, values, reason)) return {};
  return bytes;
}

// One device copy of a file range, shared by the shared initializer descriptors and shared GGUF mappings that name
// those bytes (see GetOrUploadSharedInitializer). Each session binds its own view of it, with its graph's shape.
struct SharedInitializerEntry {
  DeviceSpan<uint8_t> device_data;
};

std::mutex g_shared_initializers_mutex;
std::unordered_map<std::string, std::weak_ptr<SharedInitializerEntry>> g_shared_initializers;

// A GGUF tensor directory entry as read from the header. Its type, geometry, and file bounds are validated only when a
// mapping selects it (see GgufFileEntry::Resolve), so unused tensors cannot prevent loading the ones a model uses.
struct GgufTensorInfo {
  std::string name;
  uint32_t ggml_type{};
  std::vector<uint64_t> ggml_dims;
  uint64_t rel_offset{};
};

// A selected GGUF tensor whose type, geometry, and file bounds have been validated.
struct GgufTensorView {
  ONNXTensorElementDataType default_dtype{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  std::vector<int64_t> default_shape;
  uint64_t data_offset{};
  size_t n_bytes{};
};

// Returns false for GGML types this loader does not know.
bool GetGgmlTypeGeometry(uint32_t ggml_type, size_t& blck_size, size_t& type_size,
                         ONNXTensorElementDataType& default_dtype) {
  default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
  switch (ggml_type) {
    case 0:  // F32
      blck_size = 1;
      type_size = 4;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      return true;
    case 1:  // F16
      blck_size = 1;
      type_size = 2;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
      return true;
    case 2:  // Q4_0
      blck_size = 32;
      type_size = 18;
      return true;
    case 3:  // Q4_1
      blck_size = 32;
      type_size = 20;
      return true;
    case 6:  // Q5_0
      blck_size = 32;
      type_size = 22;
      return true;
    case 7:  // Q5_1
      blck_size = 32;
      type_size = 24;
      return true;
    case 8:  // Q8_0
      blck_size = 32;
      type_size = 34;
      return true;
    case 9:  // Q8_1
      blck_size = 32;
      type_size = 36;
      return true;
    case 10:  // Q2_K
      blck_size = 256;
      type_size = 84;
      return true;
    case 11:  // Q3_K
      blck_size = 256;
      type_size = 110;
      return true;
    case 12:  // Q4_K
      blck_size = 256;
      type_size = 144;
      return true;
    case 13:  // Q5_K
      blck_size = 256;
      type_size = 176;
      return true;
    case 14:  // Q6_K
      blck_size = 256;
      type_size = 210;
      return true;
    case 15:  // Q8_K
      blck_size = 256;
      type_size = 292;
      return true;
    case 16:  // IQ2_XXS
      blck_size = 256;
      type_size = 66;
      return true;
    case 17:  // IQ2_XS
      blck_size = 256;
      type_size = 74;
      return true;
    case 18:  // IQ3_XXS
      blck_size = 256;
      type_size = 98;
      return true;
    case 19:  // IQ1_S
      blck_size = 256;
      type_size = 50;
      return true;
    case 20:  // IQ4_NL
      blck_size = 32;
      type_size = 18;
      return true;
    case 21:  // IQ3_S
      blck_size = 256;
      type_size = 110;
      return true;
    case 22:  // IQ2_S
      blck_size = 256;
      type_size = 82;
      return true;
    case 23:  // IQ4_XS
      blck_size = 256;
      type_size = 136;
      return true;
    case 24:  // I8
      blck_size = 1;
      type_size = 1;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
      return true;
    case 25:  // I16
      blck_size = 1;
      type_size = 2;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
      return true;
    case 26:  // I32
      blck_size = 1;
      type_size = 4;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
      return true;
    case 27:  // I64
      blck_size = 1;
      type_size = 8;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
      return true;
    case 28:  // F64
      blck_size = 1;
      type_size = 8;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
      return true;
    case 29:  // IQ1_M
      blck_size = 256;
      type_size = 56;
      return true;
    case 30:  // BF16
      blck_size = 1;
      type_size = 2;
      default_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
      return true;
    case 39:  // MXFP4
      blck_size = 32;
      type_size = 17;
      return true;
    case 40:  // NVFP4
      blck_size = 64;
      type_size = 36;
      return true;
    default:
      return false;
  }
}

struct OrtTensorElementLayout {
  size_t bytes_per_element{0};
  size_t elements_per_byte{1};  // > 1 for packed sub-byte types (e.g. 2 for INT4/UINT4/FLOAT4, 4 for INT2/UINT2)
};

// Validates `dt` as an int before casting to ONNXTensorElementDataType so out-of-range config values never cause UB.
OrtTensorElementLayout GetOrtTensorElementLayout(int dt) {
  switch (dt) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
#if ORT_API_VERSION >= 30
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E8M0:
#endif
      return {1, 1};
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      return {2, 1};
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return {4, 1};
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
      return {8, 1};
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
#if ORT_API_VERSION >= 23
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT4E2M1:
#endif
      return {1, 2};
#if ORT_API_VERSION >= 25
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2:
      return {1, 4};
#endif
    default:
      throw std::runtime_error("Unsupported ONNX tensor element data type: " + std::to_string(dt));
  }
}

size_t ComputeTensorByteSize(int dt, std::span<const int64_t> shape, std::string_view kind, const std::string& name) {
  const OrtTensorElementLayout layout = GetOrtTensorElementLayout(dt);
  uint64_t element_count = 1;
  for (int64_t d : shape) {
    if (d < 0) {
      throw std::runtime_error("Negative dimension in " + std::string{kind} + " shape for '" + name + "'.");
    }
    const uint64_t dim = static_cast<uint64_t>(d);
    if (dim > 0 && element_count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / dim) {
      throw std::runtime_error("Byte size overflow in " + std::string{kind} + " shape for '" + name + "'.");
    }
    element_count *= dim;
  }
  if (element_count == 0) {
    return 0;
  }
  // Packed sub-byte types store `elements_per_byte` logical elements per byte (ceil(N / elements_per_byte)).
  const uint64_t storage_elements =
      layout.elements_per_byte == 1
          ? element_count
          : (element_count / layout.elements_per_byte) + (element_count % layout.elements_per_byte != 0 ? 1 : 0);
  if (storage_elements > std::numeric_limits<size_t>::max() / layout.bytes_per_element) {
    throw std::runtime_error("Byte size overflow in " + std::string{kind} + " shape for '" + name + "'.");
  }
  return static_cast<size_t>(storage_elements) * layout.bytes_per_element;
}

#ifdef _WIN32
struct Win32HandleCloser {
  void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using UniqueWin32Handle = std::unique_ptr<void, Win32HandleCloser>;
#endif

struct GgufFileEntry {
  fs::path path;
  std::string identity;
  uint8_t* mmap_base{nullptr};
  size_t mmap_size{0};
  uint64_t tensor_data_offset{0};
  std::unordered_map<std::string, GgufTensorInfo> tensors;

  explicit GgufFileEntry(const fs::path& file_path, std::string file_identity)
      : path{file_path}, identity{std::move(file_identity)} {
    Map();
    try {
      ParseHeader();
    } catch (...) {
      Unmap();
      throw;
    }
  }

  ~GgufFileEntry() { Unmap(); }

  GgufFileEntry(const GgufFileEntry&) = delete;
  GgufFileEntry& operator=(const GgufFileEntry&) = delete;

  // Validates a tensor that a mapping selected. Unsupported or malformed selected tensors still fail here.
  GgufTensorView Resolve(const GgufTensorInfo& info) const {
    GgufTensorView view;
    size_t blck_size = 1, type_size = 1;
    if (!GetGgmlTypeGeometry(info.ggml_type, blck_size, type_size, view.default_dtype)) {
      throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(info.ggml_type) + " for tensor '" +
                               info.name + "' in " + path.string());
    }
    const size_t n_dims = info.ggml_dims.size();
    if (info.ggml_dims[0] % blck_size != 0) {
      throw std::runtime_error("GGUF tensor '" + info.name + "' dim[0] is not divisible by block size in " +
                               path.string());
    }
    const uint64_t n_blocks = info.ggml_dims[0] / blck_size;
    if (n_blocks > std::numeric_limits<size_t>::max() / type_size) {
      throw std::runtime_error("GGUF tensor '" + info.name + "' byte size overflow in " + path.string());
    }
    size_t total_bytes = static_cast<size_t>(n_blocks) * type_size;
    for (size_t d = 1; d < n_dims; ++d) {
      const uint64_t dim = info.ggml_dims[d];
      if (dim > std::numeric_limits<size_t>::max() ||
          (dim > 0 && total_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
        throw std::runtime_error("GGUF tensor '" + info.name + "' byte size overflow in " + path.string());
      }
      total_bytes *= static_cast<size_t>(dim);
    }
    view.default_shape.resize(n_dims);
    for (size_t d = 0; d + 1 < n_dims; ++d) {
      view.default_shape[d] = static_cast<int64_t>(info.ggml_dims[n_dims - 1 - d]);
    }
    view.default_shape[n_dims - 1] = static_cast<int64_t>(n_blocks * (blck_size == 1 ? 1 : type_size));

    if (tensor_data_offset > mmap_size || info.rel_offset > mmap_size - tensor_data_offset) {
      throw std::runtime_error("GGUF tensor '" + info.name + "' offset exceeds file bounds in " + path.string());
    }
    view.data_offset = tensor_data_offset + info.rel_offset;
    if (total_bytes > mmap_size - view.data_offset) {
      throw std::runtime_error("GGUF tensor '" + info.name + "' exceeds file bounds in " + path.string());
    }
    view.n_bytes = total_bytes;
    return view;
  }

 private:
  // Maps the whole file read-only, so tensor pages are loaded on demand and remain reclaimable by the OS.
  void Map() {
#ifdef _WIN32
    const auto win32_error = [this](const char* message) {
      const DWORD error = ::GetLastError();
      return std::runtime_error(message + path.string() + " (Win32 error " + std::to_string(error) + ")");
    };
    HANDLE file_handle = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
      throw win32_error("Failed to open GGUF file: ");
    }
    const UniqueWin32Handle file{file_handle};
    LARGE_INTEGER file_size{};
    if (!::GetFileSizeEx(file.get(), &file_size)) {
      throw win32_error("Failed to stat GGUF file: ");
    }
    // CreateFileMappingW rejects zero-length files, so report them like the POSIX path does.
    if (file_size.QuadPart <= 0) {
      throw std::runtime_error("Empty GGUF file: " + path.string());
    }
    if (static_cast<uint64_t>(file_size.QuadPart) > std::numeric_limits<size_t>::max()) {
      throw std::runtime_error("GGUF file is too large to map: " + path.string());
    }
    mmap_size = static_cast<size_t>(file_size.QuadPart);
    // The view keeps the mapping and the file open, so both handles can be closed once it exists.
    const UniqueWin32Handle mapping{::CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr)};
    if (!mapping) {
      throw win32_error("Failed to create GGUF file mapping: ");
    }
    void* mapped = ::MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, 0);
    if (mapped == nullptr) {
      throw win32_error("Failed to map GGUF file: ");
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("Failed to open GGUF file: " + path.string());
    }
    struct stat st = {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw std::runtime_error("Failed to stat GGUF file: " + path.string());
    }
    if (st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("Empty GGUF file: " + path.string());
    }
    mmap_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, mmap_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
      throw std::runtime_error("Failed to mmap GGUF file: " + path.string());
    }
#endif
    mmap_base = static_cast<uint8_t*>(mapped);
  }

  void Unmap() noexcept {
    if (mmap_base == nullptr) {
      return;
    }
#ifdef _WIN32
    ::UnmapViewOfFile(mmap_base);
#else
    ::munmap(mmap_base, mmap_size);
#endif
    mmap_base = nullptr;
  }

  void ParseHeader() {
    size_t cursor = 0;
    auto require_bytes = [&](size_t n) {
      if (cursor > mmap_size || n > mmap_size - cursor) {
        throw std::runtime_error("Truncated GGUF header in " + path.string());
      }
    };
    auto read_u32 = [&]() -> uint32_t {
      require_bytes(4);
      uint32_t v = 0;
      std::memcpy(&v, mmap_base + cursor, 4);
      cursor += 4;
      return v;
    };
    auto read_u64 = [&]() -> uint64_t {
      require_bytes(8);
      uint64_t v = 0;
      std::memcpy(&v, mmap_base + cursor, 8);
      cursor += 8;
      return v;
    };
    auto read_str = [&]() -> std::string {
      const uint64_t len = read_u64();
      if (len > mmap_size - cursor) {
        throw std::runtime_error("Truncated GGUF string in " + path.string());
      }
      const size_t slen = static_cast<size_t>(len);
      std::string s(reinterpret_cast<const char*>(mmap_base + cursor), slen);
      cursor += slen;
      return s;
    };
    std::function<uint64_t(uint32_t, int)> skip_or_read_val = [&](uint32_t vtype, int depth) -> uint64_t {
      if (depth > 4) {
        throw std::runtime_error("GGUF metadata array nesting too deep in " + path.string());
      }
      switch (vtype) {
        case 0:
        case 1:
        case 7: {
          require_bytes(1);
          uint8_t v = mmap_base[cursor];
          cursor += 1;
          return v;
        }
        case 2:
        case 3: {
          require_bytes(2);
          uint16_t v = 0;
          std::memcpy(&v, mmap_base + cursor, 2);
          cursor += 2;
          return v;
        }
        case 4:
        case 5:
        case 6:
          return read_u32();
        case 8: {
          const uint64_t len = read_u64();
          if (len > mmap_size - cursor) {
            throw std::runtime_error("Truncated GGUF metadata string in " + path.string());
          }
          cursor += static_cast<size_t>(len);
          return 0;
        }
        case 9: {
          const uint32_t elem_type = read_u32();
          const uint64_t count = read_u64();
          for (uint64_t i = 0; i < count; ++i) {
            skip_or_read_val(elem_type, depth + 1);
          }
          return 0;
        }
        case 10:
        case 11:
        case 12:
          return read_u64();
        default:
          throw std::runtime_error("Unsupported GGUF metadata value type " + std::to_string(vtype) + " in " +
                                   path.string());
      }
    };

    require_bytes(4);
    if (std::memcmp(mmap_base, "GGUF", 4) != 0) {
      throw std::runtime_error("Invalid GGUF magic in " + path.string());
    }
    cursor += 4;
    const uint32_t version = read_u32();
    if (version < 2 || version > 3) {
      throw std::runtime_error("Unsupported GGUF version " + std::to_string(version) + " in " + path.string());
    }
    const uint64_t tensor_count = read_u64();
    const uint64_t kv_count = read_u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
      const std::string key = read_str();
      const uint32_t vtype = read_u32();
      const uint64_t val = skip_or_read_val(vtype, 0);
      if (key == "general.alignment") {
        if (val == 0 || (val & (val - 1)) != 0 || val > (1ULL << 20)) {
          throw std::runtime_error("Invalid GGUF general.alignment in " + path.string());
        }
        alignment = val;
      }
    }

    if (tensor_count > mmap_size / 16) {
      throw std::runtime_error("GGUF tensor_count exceeds file bounds in " + path.string());
    }
    for (uint64_t i = 0; i < tensor_count; ++i) {
      GgufTensorInfo info;
      info.name = read_str();
      const uint32_t n_dims = read_u32();
      if (n_dims == 0 || n_dims > 8) {
        throw std::runtime_error("Invalid GGUF tensor rank for '" + info.name + "' in " + path.string());
      }
      info.ggml_dims.resize(n_dims);
      for (uint32_t d = 0; d < n_dims; ++d) {
        info.ggml_dims[d] = read_u64();
      }
      info.ggml_type = read_u32();
      info.rel_offset = read_u64();
      auto name = info.name;
      if (!tensors.emplace(std::move(name), std::move(info)).second) {
        throw std::runtime_error("Duplicate GGUF tensor name in " + path.string());
      }
    }

    if (cursor > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
      throw std::runtime_error("GGUF tensor_data_offset overflow in " + path.string());
    }
    tensor_data_offset = ((cursor + alignment - 1) / alignment) * alignment;
  }
};

std::string SharedInitializerFileIdentity(const fs::path& path) {
#ifndef _WIN32
  struct stat file_info = {};
  if (::stat(path.c_str(), &file_info) == 0) {
    return std::to_string(file_info.st_dev) + ":" + std::to_string(file_info.st_ino);
  }
  return path.string();
#else
  return fs::path{std::filesystem::canonical(path.c_str()).native()}.string();
#endif
}

uint64_t ParseStrictUnsignedDecimal(std::string_view value, std::string_view field_name,
                                    const std::string& initializer_name) {
  if (value.empty()) {
    throw std::runtime_error("Invalid shared initializer " + std::string{field_name} + " for '" +
                             initializer_name + "': value must not be empty.");
  }
  uint64_t parsed = 0;
  const char* begin = value.data();
  const char* end = begin + value.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed, 10);
  if (ec != std::errc{} || ptr != end) {
    throw std::runtime_error("Invalid shared initializer " + std::string{field_name} + " '" +
                             std::string{value} + "' for '" + initializer_name +
                             "': expected an unsigned base-10 integer.");
  }
  return parsed;
}

// Returns the copy of `length` bytes at `offset` in the file `file_identity` names, as `data_type`, in the memory
// `memory_info` describes, uploading `read_bytes()` to `device` if no live model holds one. The key is the bytes and
// where they live, not a shape: graphs that view one range differently (e.g. an embedding table [vocab, hidden / 2]
// tied to a MatMulNBits LM head [vocab, blocks, block_bytes]) share one copy, as do a shared initializer descriptor and
// a shared GGUF mapping of the same tensor.
template <typename ReadBytes>
std::shared_ptr<SharedInitializerEntry> GetOrUploadSharedInitializer(
    const std::string& file_identity, uint64_t offset, size_t length, ONNXTensorElementDataType data_type,
    const OrtMemoryInfo& memory_info, DeviceInterface& device, ReadBytes read_bytes) {
  // ~Model closes the global DML allocator while shared entries (possibly held by other models) are still alive.
  if (device.GetType() == DeviceType::DML) {
    throw std::runtime_error("Shared initializers are not supported on DML.");
  }
  std::ostringstream key;
  key << file_identity << ':' << offset << ':' << length << ':' << static_cast<int>(data_type) << ':'
      << memory_info.GetAllocatorName() << ':' << memory_info.GetDeviceType() << ':' << memory_info.GetDeviceId();

  std::lock_guard lock{g_shared_initializers_mutex};
  if (auto it = g_shared_initializers.find(key.str()); it != g_shared_initializers.end()) {
    if (auto entry = it->second.lock()) {
      return entry;
    }
  }
  const std::span<const uint8_t> bytes = read_bytes();
  auto entry = std::make_shared<SharedInitializerEntry>();
  entry->device_data = device.Allocate<uint8_t>(length);
  if (length > 0) {
    entry->device_data.CopyFromCpu(bytes);
  }
  g_shared_initializers[key.str()] = entry;
  return entry;
}

std::mutex g_gguf_files_mutex;
std::unordered_map<std::string, std::weak_ptr<GgufFileEntry>> g_gguf_files;

std::shared_ptr<GgufFileEntry> GetOrOpenGgufFile(const fs::path& path) {
  const std::string key = SharedInitializerFileIdentity(path);
  std::lock_guard lock{g_gguf_files_mutex};
  if (auto it = g_gguf_files.find(key); it != g_gguf_files.end()) {
    if (auto existing = it->second.lock()) {
      return existing;
    }
  }
  auto entry = std::make_shared<GgufFileEntry>(path, key);
  g_gguf_files[key] = entry;
  return entry;
}

// Session-option config keys whose values are file/folder path references. When a model is loaded
// from a package these may be sha256: shared-asset URIs or relative paths, so their values are
// resolved against the model root (Config::ResolvePath) before reaching ORT.
bool IsPathValuedSessionOption(std::string_view key) {
  return key == kOrtSessionOptionsModelExternalInitializersFileFolderPath ||
         key == kOrtSessionOptionEpContextFilePath;
}

constexpr std::string_view kMoeOffloadCpuThreadsOption = "session.moe.offload.cpu_threads";

// Adds a string-valued session config entry, resolving path-valued keys against the model root and
// clamping session.moe.offload.cpu_threads to the host CPU's logical concurrency to avoid oversubscription.
void AddSessionConfigEntry(const Config& config, OrtSessionOptions& session_options, const std::string& key,
                           const std::string& value) {
  // ORT ignores unknown entries, so a KV cache format requested this way would silently not apply.
  if (key.rfind("session.kv_cache.", 0) == 0) {
    throw std::runtime_error("Session option '" + key +
                             "' is not supported: the KV cache format is part of the model. Use a variant of the "
                             "model that stores the format (python -m onnxruntime.tools.kv_cache_format_variant writes "
                             "one) and declare it in decoder.kv_cache.format, for example in the runtime profile that "
                             "selects the variant.");
  }
  if (!value.empty() && IsPathValuedSessionOption(key)) {
    const std::string resolved = config.ResolvePath(value).string();
    session_options.AddConfigEntry(key.c_str(), resolved.c_str());
  } else if (key == kMoeOffloadCpuThreadsOption) {
    const unsigned int hw_threads = std::thread::hardware_concurrency();
    const std::string clamped = ClampMoeOffloadCpuThreads(value, hw_threads);
    if (clamped != value && g_log.enabled) {
      Log("info") << "Clamped " << key << " from " << value << " to " << clamped
                  << " (hardware_concurrency=" << hw_threads << ")" << std::endl;
    }
    session_options.AddConfigEntry(key.c_str(), clamped.c_str());
  } else {
    session_options.AddConfigEntry(key.c_str(), value.c_str());
  }
}

}  // namespace

State::State(const GeneratorParams& params, const Model& model, DeviceInterface* session_device)
    : model_{model},
      params_{params.shared_from_this()},
      p_session_device_{session_device ? session_device : model.p_device_},
      // p_device_inputs_ was picked for the model's device (e.g. CPU for WebGPU without graph
      // capture), so only a state on that device may use it.
      p_session_device_inputs_{p_session_device_ == model.p_device_ ? model.p_device_inputs_ : p_session_device_},
      run_options_{OrtRunOptions::Create()},
      extra_outputs_{*this} {
  // Reserve the default (1-token) decode capture identity.
  if (params_->use_graph_capture) {
    GraphIdForLength(1, 0);
  }
}

ValidTokenRange InferPrefillValidTokenRangeFromPadId(const Model& model,
                                                     DeviceSpan<int32_t>& next_tokens) {
  const size_t num_tokens = next_tokens.size();
  const auto& sliding_window = model.config_->model.decoder.sliding_window;
  const bool slide_inputs = sliding_window.has_value() && sliding_window->slide_inputs;
  auto tokens_cpu = next_tokens.GetBuffer().p_cpu_ ? next_tokens.CpuSpan() : next_tokens.CopyDeviceToCpu();
  const int32_t pad_token_id = model.config_->model.pad_token_id;
  if (slide_inputs && sliding_window->alignment != "left") {
    size_t begin = 0;
    while (begin < num_tokens && tokens_cpu[begin] == pad_token_id) {
      ++begin;
    }
    return {begin, num_tokens};
  }

  size_t end = num_tokens;
  while (end > 0 && tokens_cpu[end - 1] == pad_token_id) {
    --end;
  }
  if (end > 0 || slide_inputs) {
    return {0, end};
  }
  return {0, num_tokens};
}

int State::GraphIdForLength(int graph_capture_length, int graph_capture_variant) {
  // Activation is additive: each successful SetActiveAdapter appends one name.
  // Replaying an older adapter set would bypass the new inputs and kernel selection.
  const auto known_ids = graph_ids_.size();
  const int id = graph_ids_.Id({static_cast<size_t>(graph_capture_length), static_cast<size_t>(graph_capture_variant),
                                adapter_names_.size(), static_cast<size_t>(device_logits_selection_)});
  if (g_log.enabled && g_log.graph_capture) {
    if (graph_ids_.size() != known_ids) {
      Log("graph_capture") << "State graph id=" << id << " length=" << graph_capture_length
                           << " variant=" << graph_capture_variant << " adapters=" << adapter_names_.size() << std::endl;
    } else if (id < 0 && !graph_capture_fallback_logged_) {
      Log("graph_capture") << "State graph capture fallback: "
                           << (graph_ids_.size() >= GraphAnnotationIds::kMaxCapturedShapes
                                   ? "capture budget exhausted"
                                   : "annotation IDs exhausted")
                           << "; running new keys without capture (" << graph_ids_.size() << "/"
                           << GraphAnnotationIds::kMaxCapturedShapes << " keys assigned)" << std::endl;
      graph_capture_fallback_logged_ = true;
    }
  }
  return id;
}

void State::DumpInputs() {
  if (g_log.enabled && g_log.model_input_values) {
    auto& stream = Log("model_input_values");
    stream << std::endl;
    DumpTensors(model_, stream, inputs_.data(), input_names_.data(), input_names_.size(), true);
  }

  if (g_log.enabled && g_log.model_output_shapes) {
    auto& stream = Log("model_output_shapes");
    stream << std::endl;
    DumpTensors(model_, stream, outputs_.data(), output_names_.data(), output_names_.size(), false);
  }
}

void State::DumpOutputs() {
  if (g_log.enabled && g_log.model_output_values) {
    auto& stream = Log("model_output_values");
    stream << std::endl;
    DumpTensors(model_, stream, outputs_.data(), output_names_.data(), output_names_.size(), true);
  }
}

void State::Run(OrtSession& session, bool graph_capture_this_run, int graph_capture_length,
                int graph_capture_variant, OrtIoBinding* binding) {
  DurationTrace trace{"State::Run"};

  if (params_->use_graph_capture) {
    graph_capture_session_ = &session;
    if (graph_capture_this_run) {
      run_options_->AddConfigEntry("gpu_graph_id",
                                   std::to_string(GraphIdForLength(graph_capture_length, graph_capture_variant)).c_str());
    } else {
      run_options_->AddConfigEntry("gpu_graph_id", "-1");
    }
  }

  if (first_run_) {
    extra_outputs_.Add(session.GetOutputNames());
    if (params_->use_multi_profile) {
      // Run the context phase profile for the first run
      run_options_->AddConfigEntry("nv_profile_index", "0");
    }
    first_run_ = false;
  } else {
    extra_outputs_.Update();
    if (params_->use_multi_profile) {
      run_options_->AddConfigEntry("nv_profile_index", "1");
    }
  }

  DumpInputs();

  if (!ep_dynamic_options_next_run_.empty()) {
    std::vector<const char*> keys;
    std::vector<const char*> values;
    for (auto& kv_pair : ep_dynamic_options_next_run_) {
      keys.push_back(kv_pair.first.c_str());
      values.push_back(kv_pair.second.c_str());
    }
    session.SetEpDynamicOptions(keys.data(), values.data(), ep_dynamic_options_next_run_.size());
    ep_dynamic_options_next_run_.clear();
  }

  if (model_.p_device_ && model_.p_device_->GetType() == DeviceType::NvTensorRtRtx) {
    run_options_->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }

  if (binding) {
    session.Run(run_options_.get(), *binding);
    binding->SynchronizeOutputs();
  } else {
    session.Run(run_options_.get(), input_names_.data(), inputs_.data(), input_names_.size(),
                output_names_.data(), outputs_.data(), output_names_.size());
  }

  extra_outputs_.RegisterOutputs();

  DumpOutputs();
}

void ApplyRunOption(OrtRunOptions& run_options, const char* key, const char* value) {
  if (strcmp(key, "terminate_session") == 0) {
    if (strcmp(value, "0") == 0) {
      run_options.UnsetTerminate();
    } else if (strcmp(value, "1") == 0) {
      run_options.SetTerminate();
    } else {
      // Value not expected
      throw std::runtime_error(std::string("terminate_session key value unexpected: ") + value);
    }
    return;
  } else if (strcmp(key, "enable_profiling") == 0) {
#if ORT_API_VERSION >= 25
    if (strcmp(value, "0") == 0) {
      run_options.DisableProfiling();
    } else {
      // Enable run-level profiling. The profiling output file is named: <prefix>_<timestamp>.json
      // Value "1" uses the default prefix; any other value is treated as a custom prefix.
      constexpr const char* default_profile_prefix = "onnxruntime_run_profile";
      const char* prefix = (strcmp(value, "1") == 0) ? default_profile_prefix : value;
      run_options.EnableProfiling(fs::path(prefix).c_str());
    }
#else
    throw std::runtime_error("enable_profiling requires ONNX Runtime 1.25 or later");
#endif
    return;
  }
  run_options.AddConfigEntry(key, value);
}

bool State::IsRunSynchronous() const {
  if (!run_options_)
    return true;
  const char* value = Ort::api->GetRunConfigEntry(run_options_.get(), "disable_synchronize_execution_providers");
  return !value || std::string_view(value) != "1";
}

void State::SetRunOption(const char* key, const char* value) {
  ApplyRunOption(*run_options_, key, value);
  if (strcmp(key, "terminate_session") == 0) {
    session_terminated_ = strcmp(value, "1") == 0;
  }
}

/*
 * Set all run options that are key-value pairs of strings.
 * Reference: https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_run_options_config_keys.h
 */
void State::SetRunOptions(const Config::RunOptions& config_run_options) {
  for (auto& config_entry : config_run_options) {
    SetRunOption(config_entry.first.c_str(), config_entry.second.c_str());
  }
}

OrtValue* State::GetInput(const char* name) {
  ThrowErrorIfSessionTerminated(session_terminated_);
  for (size_t i = 0; i < input_names_.size(); i++) {
    if (std::strcmp(input_names_[i], name) == 0) {
      return inputs_[i];
    }
  }
  return nullptr;
}

OrtValue* State::GetOutput(const char* name) {
  ThrowErrorIfSessionTerminated(session_terminated_);
  for (size_t i = 0; i < output_names_.size(); i++) {
    if (std::strcmp(output_names_[i], name) == 0) {
      return outputs_[i];
    }
  }
  return nullptr;
}

void State::ClearIO() {
  input_names_.clear();
  output_names_.clear();
  inputs_.clear();
  outputs_.clear();
}

void State::SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) {
  if (!adapters_) {
    adapters_ = adapters->shared_from_this();
  } else if (adapters_.get() != adapters) {
    // Two different instances of Adapters are being used. The Generator state can only manage
    // active adapters from a single Adapters container.
    throw std::runtime_error("Generator state can only register a single Adapters container.");
  }

  run_options_->AddActiveLoraAdapter(*adapters_->AcquireAdapter(adapter_name));
  adapter_names_.push_back(adapter_name);
}

State::~State() {
  // Release captured graph resources in the EP.
  // Note: the EP contract is to no-op when the id was never captured (e.g., when
  // graph_capture_this_run was always false for this State). The call is wrapped
  // in try/catch because destructors must not throw -- a throw during unwinding
  // would call std::terminate.
#if ORT_API_VERSION >= 27
  if (graph_capture_session_) {
    // Include captures from earlier adapter sets, as well as all input lengths.
    graph_ids_.ForEachAssignedId([&](int id_value) {
      try {
        graph_capture_session_->ReleaseCapturedGraph(id_value);
      } catch (...) {
        // Best-effort cleanup; swallow to keep the destructor non-throwing.
        if (g_log.enabled && g_log.ort_lib) {
          Log("ort_lib") << "ReleaseCapturedGraph(id=" << id_value
                         << ") failed: unknown exception" << std::endl;
        }
      }
    });
  }
#endif

  if (adapters_) {
    for (const auto& adapter_name : adapter_names_) {
      adapters_->ReleaseAdapter(adapter_name);
    }
  }
}

void CheckResult(extError_t error) {
  if (error != kOrtxOK)
    throw std::runtime_error(OrtxGetLastErrorMessage());
}

// Since Python/Others can and will hold onto a generator object past the model object's lifetime we need to ensure
// the allocator used is not destroyed until last. This keeps the allocator around until exit, after all other memory
// has been destroyed. Without this, we will crash in the OnnxRuntime BFCArena code when deleting tensors due to the
// arena already being destroyed.
void EnsureDeviceOrtInit(DeviceInterface& device, const Config& config) {
  // CPU Allocator is a special case, it's not in the owned 'allocator_device_' table below so we handle it separately
  // OpenVINO delegates to the CPU device allocator
  auto type = device.GetType();
  if (type == DeviceType::CPU || type == DeviceType::OpenVINO || !device.UsesInitSessionAllocator())
    return;

  auto& allocator = GetOrtGlobals()->device_allocators_[static_cast<int>(type)];
  if (allocator.allocator_)
    return;

  // Allocator lifetime is tied to the execution provider lifetime, which is typically per Session.
  // We create a global dummy Session using a trivial model with the required EP in order to get the allocator so we can
  // re-use it for all models.
  // This ensures memory allocated on-device for model inputs/outputs is valid for the lifetime of GenAI.

  // Create an OrtSessionOptions and set the options to use the DeviceType we're using here
  auto session_options = OrtSessionOptions::Create();
  std::vector<Config::ProviderOptions> provider_options_list;
  std::string provider_name = device.GetExecutionProviderName();
  Config::ProviderOptions init_session_provider_options{provider_name, {}};

  // Look up the user-supplied provider options entry for this provider (if any),
  // preferring decoder session_options only while that provider is active there
  // and falling back to encoder session_options for hybrid encoder-decoder models.
  const Config::ProviderOptions* user_provider_options =
      FindInitSessionProviderOptions(config, provider_name);
  if (user_provider_options)
    init_session_provider_options.device_filtering_options = user_provider_options->device_filtering_options;

  device.ShapeInitSessionProviderOptions(init_session_provider_options, user_provider_options);
  if (type == DeviceType::WEBGPU) {
    // Native provider factories capture this option when appended, before options are cloned.
    init_session_provider_options.options.emplace_back("enableGraphCapture", "0");
  }

  provider_options_list.emplace_back(std::move(init_session_provider_options));
  const std::vector<std::string> providers{provider_name};
  SetProviderSessionOptions(*session_options, providers, provider_options_list, true, config);
  session_options->SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);  // Errors only here, as warnings are not useful to the user

  const auto trivial_model = GetTrivialModel();
  allocator.session_ = OrtSession::Create(GetOrtEnv(), trivial_model.data(), trivial_model.size(), session_options.get());

  // Bind the allocator to the selected device rather than assuming device 0.
  allocator.device_id_ = device.GetDeviceId(user_provider_options);
  try {
    auto memory_info = device.GetMemoryInfo();
    allocator.allocator_ = Ort::Allocator::Create(*allocator.session_, *memory_info);
  } catch (const Ort::Exception& e) {
    throw std::runtime_error("Failed to create allocator for " + to_string(type) + ": " + std::string(e.what()));
  }
  if (!allocator.allocator_) {
    allocator = {};  // Reset everything just to be safe
    throw std::runtime_error("Unexpected failure to create device memory allocator for " + to_string(type));
  }
  device.InitOrt(*Ort::api, *allocator.allocator_);

  // Let the device set up any additional allocators it offers (e.g. host-accessible memory for
  // decode inputs). Devices that offer none leave the defaults in place.
  device.InitDeviceAllocators(user_provider_options, allocator.device_id_);
  allocator.host_accessible_allocator_ = device.GetHostAccessibleAllocator();
  if (type == DeviceType::WEBGPU || type == DeviceType::AMDGPU) {
    allocator.session_options_ = std::move(session_options);
  }
}

// Update provider options using values from a parent if they are not already specified in the child.
// Used for pipeline models that opt in to inheritance to ensure that top-level provider options are
// communicated into the options for those component models.
static void InheritParentProviderOptions(const std::vector<Config::ProviderOptions>& parent_provider_options,
                                         std::vector<Config::ProviderOptions>& child_provider_options) {
  std::unordered_set<std::string> child_ep_option_keys;
  for (const auto& parent_provider_option : parent_provider_options) {
    auto child_provider_option_it = std::find_if(
        child_provider_options.begin(),
        child_provider_options.end(),
        [&parent_provider_option](const Config::ProviderOptions& po) { return po.name == parent_provider_option.name; });
    if (child_provider_option_it == child_provider_options.end()) {
      // Child has no provider option for this provider, so just copy from parent.
      child_provider_options.emplace_back(parent_provider_option);
    } else {
      // Use device filtering options from parent if not already set
      if (!child_provider_option_it->device_filtering_options.has_value()) {
        child_provider_option_it->device_filtering_options = parent_provider_option.device_filtering_options;
      }

      // Merge parent EP provider options
      child_ep_option_keys.clear();
      for (const auto& opt : child_provider_option_it->options) {
        child_ep_option_keys.insert(opt.first);
      }

      for (const auto& parent_opt : parent_provider_option.options) {
        if (child_ep_option_keys.find(parent_opt.first) == child_ep_option_keys.end()) {
          child_provider_option_it->options.emplace_back(parent_opt);
        }
      }
    }
  }
}

void SessionInfo::Add(OrtSession& session) {
  auto input_names = session.GetInputNames();
  for (size_t i = 0; i < input_names.size(); i++) {
    auto type_info = session.GetInputTypeInfo(i);
    auto input_type = type_info->GetTensorTypeAndShapeInfo().GetElementType();
    auto found_input = inputs_.find(input_names[i]);
    if (found_input != inputs_.end() && found_input->second->GetTensorTypeAndShapeInfo().GetElementType() != input_type)
      throw std::runtime_error("Model input type mismatch: " + input_names[i] + " expected " +
                               std::to_string(found_input->second->GetTensorTypeAndShapeInfo().GetElementType()) +
                               " got " + std::to_string(input_type));
    inputs_.emplace(std::make_pair(std::move(input_names[i]), std::move(type_info)));
  }

  auto output_names = session.GetOutputNames();
  for (size_t i = 0; i < output_names.size(); i++) {
    auto type_info = session.GetOutputTypeInfo(i);
    outputs_.emplace(std::make_pair(std::move(output_names[i]), std::move(type_info)));
  }
}

bool SessionInfo::HasInput(const std::string& name) const {
  return inputs_.find(name) != inputs_.end();
}

bool SessionInfo::HasOutput(const std::string& name) const {
  return outputs_.find(name) != outputs_.end();
}

ONNXTensorElementDataType SessionInfo::GetInputDataType(const std::string& name) const {
  auto result = inputs_.find(name);
  if (result == inputs_.end())
    throw std::runtime_error("Model input was not found: " + name);
  return result->second->GetTensorTypeAndShapeInfo().GetElementType();
}

ONNXTensorElementDataType SessionInfo::GetOutputDataType(const std::string& name) const {
  auto result = outputs_.find(name);
  if (result == outputs_.end())
    throw std::runtime_error("Model output was not found: " + name);
  return result->second->GetTensorTypeAndShapeInfo().GetElementType();
}

std::vector<std::string> SessionInfo::GetInputNames() const {
  std::vector<std::string> names;
  names.reserve(inputs_.size());
  for (const auto& input : inputs_)
    names.push_back(input.first);
  return names;
}

std::vector<int64_t> SessionInfo::GetInputShape(const std::string& name) const {
  auto type_info = inputs_.find(name);
  if (type_info == inputs_.end())
    throw std::runtime_error("Model input was not found: " + name);
  return type_info->second->GetTensorTypeAndShapeInfo().GetShape();
}

std::vector<int64_t> SessionInfo::GetOutputShape(const std::string& name) const {
  auto type_info = outputs_.find(name);
  if (type_info == outputs_.end())
    throw std::runtime_error("Model output was not found: " + name);
  return type_info->second->GetTensorTypeAndShapeInfo().GetShape();
}

std::vector<const char*> SessionInfo::GetInputSymbolicShape(const std::string& name) const {
  auto type_info = inputs_.find(name);
  if (type_info == inputs_.end())
    throw std::runtime_error("Model input was not found: " + name);
  return type_info->second->GetTensorTypeAndShapeInfo().GetSymbolicDimensions();
}

std::vector<const char*> SessionInfo::GetOutputSymbolicShape(const std::string& name) const {
  auto type_info = outputs_.find(name);
  if (type_info == outputs_.end())
    throw std::runtime_error("Model output was not found: " + name);
  return type_info->second->GetTensorTypeAndShapeInfo().GetSymbolicDimensions();
}

Model::Model(std::unique_ptr<Config> config) : config_{std::move(config)} {
  if (config_->engine.dynamic_batching) {
    paged_host_view_config_ = ReadPagedHostViewConfigFromEnv();
  }
  CreateSessionOptions();
  EnsureDeviceOrtInit(*p_device_, *config_);
  if (config_->engine.dynamic_batching &&
      config_->engine.dynamic_batching->device_memory_budget_bytes &&
      p_device_->GetType() == DeviceType::CUDA) {
    size_t free_bytes, total_bytes;
    p_device_->GetAvailableMemory(free_bytes, total_bytes);
    device_memory_budget_initial_free_bytes_ = free_bytes;
  }
  AddSharedInitializers();
  AddGgufInitializers(*session_options_);

  // Inputs-only interface backed by a host-accessible allocation, so the CPU updates the small
  // decode inputs in place with no per-step roundtrip. Null if the device offers no such allocator.
  DeviceInterface* p_host_accessible_inputs = p_device_->GetHostAccessibleDevice();

  // Only CUDA, TRT-RTX, RyzenAI and DML does every input on the device
  // For WebGPU, use device memory only if graph capture is enabled, otherwise use CPU
  if (p_device_->GetType() == DeviceType::CUDA || p_device_->GetType() == DeviceType::DML || p_device_->GetType() == DeviceType::NvTensorRtRtx ||
      p_device_->GetType() == DeviceType::RyzenAI ||
      (p_device_->GetType() == DeviceType::WEBGPU && IsGraphCaptureEnabled(config_->model.decoder.session_options)))
    p_device_inputs_ = p_device_;
  else if (p_host_accessible_inputs)
    p_device_inputs_ = p_host_accessible_inputs;
  else
    p_device_inputs_ = GetDeviceInterface(DeviceType::CPU);

  // Logits are read back on the CPU every step, which is slow from a host-accessible allocation.
  p_device_logits_ = (p_device_->GetType() == DeviceType::AMDGPU) ? GetDeviceInterface(DeviceType::CPU) : p_device_inputs_;

  // Search and sampling are performed on the CPU for all device types,
  // except for CUDA and NvTensorRtRtx, where this is performed on the device.
  if (p_device_->GetType() == DeviceType::CUDA ||
      p_device_->GetType() == DeviceType::NvTensorRtRtx)
    p_device_scoring_ = p_device_;
  else
    p_device_scoring_ = GetDeviceInterface(DeviceType::CPU);

  // The kvcache is always allocated in device memory
  p_device_kvcache_ = p_device_;

  // Acquire the shared AMDGPU singleton, released in ~Model. Done last, after everything that can
  // throw: a failed construction never runs ~Model, so acquiring earlier would pin the device forever.
  if (p_device_->GetType() == DeviceType::AMDGPU)
    AcquireAMDGPUInterface();
}

void Model::AddSharedInitializers() {
  AddSharedInitializers(config_->model.decoder.shared_initializers, *session_options_, *p_device_);
}

void Model::AddSharedInitializers(const std::vector<Config::Model::SharedInitializer>& initializers,
                                  OrtSessionOptions& session_options, DeviceInterface& device) {
  if (initializers.empty()) {
    return;
  }
  if (config_->memory_assets_only_) {
    throw std::runtime_error("Memory-only loading does not support shared initializer descriptors.");
  }
  // ~Model closes the global DML allocator while shared entries (possibly held by other models) are still alive.
  if (device.GetType() == DeviceType::DML) {
    throw std::runtime_error("Shared initializers are not supported on DML.");
  }

  for (const auto& initializer : initializers) {
    if (initializer.name.empty() || initializer.data_file.empty() || initializer.length.empty() ||
        initializer.shape.empty() || initializer.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
      throw std::runtime_error("Invalid shared initializer metadata for '" + initializer.name + "'.");
    }

    ValidateConfigPath(initializer.data_file, "shared_initializers.data_file");
    const fs::path data_path = config_->ResolvePath(initializer.data_file);
    const std::string data_path_string = data_path.string();
    const uint64_t offset =
        initializer.offset.empty() ? 0 : ParseStrictUnsignedDecimal(initializer.offset, "offset", initializer.name);
    const uint64_t length_u64 = ParseStrictUnsignedDecimal(initializer.length, "length", initializer.name);
    if (offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
      throw std::runtime_error("Shared initializer offset out of range for '" + initializer.name + "'.");
    }
    if (length_u64 > std::numeric_limits<size_t>::max() ||
        length_u64 > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
      throw std::runtime_error("Shared initializer length out of range for '" + initializer.name + "'.");
    }
    const size_t length = static_cast<size_t>(length_u64);
    const size_t expected_bytes =
        ComputeTensorByteSize(initializer.data_type, initializer.shape, "shared initializer", initializer.name);
    if (expected_bytes != length) {
      throw std::runtime_error("Byte size mismatch for shared initializer '" + initializer.name + "': expected " +
                               std::to_string(expected_bytes) + " bytes from shape/type, descriptor length is " +
                               std::to_string(length) + " bytes.");
    }
    const auto data_type = static_cast<ONNXTensorElementDataType>(initializer.data_type);
    // Generic CPU-backed providers (including OpenVINO, which allocates via the CPU interface) need not expose
    // device-only memory metadata.
    auto memory_info = (device.GetType() == DeviceType::CPU || device.GetType() == DeviceType::OpenVINO)
                           ? OrtMemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)
                           : device.GetMemoryInfo();

    std::vector<uint8_t> bytes;
    auto entry = GetOrUploadSharedInitializer(
        SharedInitializerFileIdentity(data_path), offset, length, data_type, *memory_info, device,
        [&]() -> std::span<const uint8_t> {
          // Opened by the path's wide form on Windows: the UTF-8 string would be read in the ANSI code page, which
          // fails for a model under a non-ASCII directory (e.g. a user profile).
          std::ifstream input = data_path.open(std::ios::binary | std::ios::ate);
          if (!input) {
            throw std::runtime_error("Failed to open shared initializer data file: " + data_path_string);
          }
          const std::streampos end_pos = input.tellg();
          if (end_pos < 0) {
            throw std::runtime_error("Failed to determine size of shared initializer data file: " + data_path_string);
          }
          const uint64_t file_size = static_cast<uint64_t>(end_pos);
          if (offset > file_size || length > file_size - offset) {
            throw std::runtime_error("Shared initializer '" + initializer.name + "' range [" + std::to_string(offset) +
                                     ", " + std::to_string(offset) + "+" + std::to_string(length) +
                                     ") exceeds file size (" + std::to_string(file_size) + " bytes) of " +
                                     data_path_string);
          }
          input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
          if (!input) {
            throw std::runtime_error("Failed to seek to shared initializer '" + initializer.name + "' in " +
                                     data_path_string);
          }
          bytes.resize(length);
          if (length > 0) {
            input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(length));
            if (input.gcount() != static_cast<std::streamsize>(length)) {
              throw std::runtime_error("Failed to read shared initializer '" + initializer.name + "' from " +
                                       data_path_string);
            }
          }
          return bytes;
        });

    // ORT keeps a pointer to the view, so it lives as long as the model, like the buffer it points into.
    auto view = OrtValue::CreateTensor(
        *memory_info, entry->device_data.Span().data(), length, initializer.shape, data_type);
    session_options.AddInitializer(initializer.name.c_str(), *view);
    shared_initializer_views_.push_back(std::move(view));
    shared_initializer_entries_.push_back(std::move(entry));
  }
}

void Model::AddGgufInitializers(OrtSessionOptions& session_options,
                                const std::unordered_set<std::string>* filter_onnx_names) {
  auto gguf_cfg = config_->model.decoder.gguf_initializers;
  if (!gguf_cfg.config_file.empty()) {
    if (config_->memory_assets_only_) {
      throw std::runtime_error("Memory-only loading does not support GGUF initializer files.");
    }
    const fs::path cfg_path = config_->ResolvePath(gguf_cfg.config_file);
    Config::Model::GgufInitializers loaded;
    LoadGgufInitializersConfig(cfg_path, loaded);
    if (gguf_cfg.has_share) {
      loaded.share = gguf_cfg.share;
      loaded.has_share = true;
    }
    loaded.files.insert(loaded.files.end(), gguf_cfg.files.begin(), gguf_cfg.files.end());
    loaded.tensors.insert(loaded.tensors.end(), gguf_cfg.tensors.begin(), gguf_cfg.tensors.end());
    gguf_cfg = std::move(loaded);
  }
  if (gguf_cfg.tensors.empty()) {
    return;
  }
  if (!config_->model.decoder.pipeline.empty()) {
    throw std::runtime_error("GGUF initializers are not supported for pipelined decoders.");
  }
  // MoonshineStreamingModel replaces session_options_ after this registration and shares it across all of its
  // sessions, so the mappings would be lost (and would not match the non-decoder graphs).
  if (ModelType::IsStreamingEncDecASR(config_->model.type)) {
    throw std::runtime_error("GGUF initializers are not supported for streaming_enc_dec_asr models.");
  }
  if (config_->memory_assets_only_) {
    throw std::runtime_error("Memory-only loading does not support GGUF initializers.");
  }

  std::unordered_map<std::string, std::shared_ptr<GgufFileEntry>> opened_files;
  std::vector<std::shared_ptr<GgufFileEntry>> ordered_files;
  auto open_file = [&](const std::string& rel_file) -> std::shared_ptr<GgufFileEntry> {
    if (auto it = opened_files.find(rel_file); it != opened_files.end()) {
      return it->second;
    }
    const fs::path resolved = config_->ResolvePath(rel_file);
    auto entry = GetOrOpenGgufFile(resolved);
    opened_files.emplace(rel_file, entry);
    shared_initializer_entries_.push_back(entry);
    return entry;
  };

  for (const auto& f : gguf_cfg.files) {
    auto entry = open_file(f);
    if (std::find(ordered_files.begin(), ordered_files.end(), entry) == ordered_files.end()) {
      ordered_files.push_back(std::move(entry));
    }
  }

  auto cpu_memory_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  std::vector<std::string> ext_names;
  ext_names.reserve(gguf_cfg.tensors.size());
  std::vector<std::unique_ptr<OrtValue>> ext_values;
  ext_values.reserve(gguf_cfg.tensors.size());

  for (const auto& mapping : gguf_cfg.tensors) {
    if (mapping.onnx_name.empty() || mapping.gguf_name.empty()) {
      throw std::runtime_error("Invalid GGUF tensor mapping: onnx_name and gguf_name must be non-empty.");
    }
    if (filter_onnx_names != nullptr && filter_onnx_names->find(mapping.onnx_name) == filter_onnx_names->end()) {
      continue;
    }
    const GgufFileEntry* matched_file = nullptr;
    const GgufTensorInfo* matched_info = nullptr;
    if (!mapping.file.empty()) {
      auto file_entry = open_file(mapping.file);
      if (auto it = file_entry->tensors.find(mapping.gguf_name); it != file_entry->tensors.end()) {
        matched_file = file_entry.get();
        matched_info = &it->second;
      }
    } else {
      for (const auto& file_entry : ordered_files) {
        if (auto it = file_entry->tensors.find(mapping.gguf_name); it != file_entry->tensors.end()) {
          if (matched_info != nullptr) {
            throw std::runtime_error("Ambiguous GGUF tensor '" + mapping.gguf_name +
                                     "' found in multiple GGUF files; specify 'file' in mapping.");
          }
          matched_file = file_entry.get();
          matched_info = &it->second;
        }
      }
    }
    if (matched_info == nullptr) {
      throw std::runtime_error("GGUF tensor '" + mapping.gguf_name + "' for ONNX initializer '" +
                               mapping.onnx_name + "' was not found in configured GGUF file(s).");
    }

    const GgufTensorView tensor = matched_file->Resolve(*matched_info);
    const int raw_data_type = mapping.data_type != 0 ? mapping.data_type : static_cast<int>(tensor.default_dtype);
    const auto& shape = mapping.has_shape || !mapping.shape.empty() ? mapping.shape : tensor.default_shape;
    const size_t expected_bytes = ComputeTensorByteSize(raw_data_type, shape, "GGUF initializer", mapping.onnx_name);
    const auto data_type = static_cast<ONNXTensorElementDataType>(raw_data_type);
    if (expected_bytes != tensor.n_bytes) {
      throw std::runtime_error("Byte size mismatch for GGUF initializer '" + mapping.onnx_name + "' -> '" +
                               mapping.gguf_name + "': expected " + std::to_string(expected_bytes) +
                               " bytes from shape/type, GGUF tensor has " + std::to_string(tensor.n_bytes) +
                               " bytes.");
    }

    void* tensor_ptr = matched_file->mmap_base + tensor.data_offset;
    auto cpu_view = OrtValue::CreateTensor(*cpu_memory_info, tensor_ptr, tensor.n_bytes, shape, data_type);
    ext_names.push_back(mapping.onnx_name);
    ext_values.push_back(std::move(cpu_view));

    const bool share_tensor = mapping.has_share ? mapping.share : gguf_cfg.share;
    if (share_tensor && p_device_ && p_device_->GetType() != DeviceType::CPU &&
        p_device_->GetType() != DeviceType::OpenVINO) {
      // ~Model closes the global DML allocator while these entries (possibly held by other models) are still alive.
      if (p_device_->GetType() == DeviceType::DML) {
        throw std::runtime_error("GGUF initializer '" + mapping.onnx_name +
                                 "' cannot use \"share\": true because device sharing is not supported on DML.");
      }
      auto memory_info = p_device_->GetMemoryInfo();
      // Uploads straight from the mapped file; device buffers keep no host staging copy afterwards.
      auto shared_entry = GetOrUploadSharedInitializer(
          matched_file->identity, tensor.data_offset, tensor.n_bytes, data_type, *memory_info, *p_device_, [&] {
            return std::span<const uint8_t>(static_cast<const uint8_t*>(tensor_ptr), tensor.n_bytes);
          });
      // Binds its own view: a descriptor or another mapping may have uploaded these bytes with another shape.
      auto view = OrtValue::CreateTensor(
          *memory_info, shared_entry->device_data.Span().data(), tensor.n_bytes, shape, data_type);
      session_options.AddInitializer(mapping.onnx_name.c_str(), *view);
      shared_initializer_views_.push_back(std::move(view));
      gguf_shared_device_data_.push_back(shared_entry->device_data);
      shared_initializer_entries_.push_back(std::move(shared_entry));
    }
  }

  session_options.AddConfigEntry("session.use_external_initializer_file_buffers_directly", "1");
  if (!ext_names.empty()) {
    session_options.AddExternalInitializers(ext_names, ext_values);
  }
  for (auto& value : ext_values) {
    gguf_external_values_.push_back(std::move(value));
  }
}

std::unordered_map<std::string, uint64_t> Model::GetGgufInitializerByteSizes() const {
  std::unordered_map<std::string, uint64_t> sizes;
  auto gguf_cfg = config_->model.decoder.gguf_initializers;
  if (!gguf_cfg.config_file.empty()) {
    if (config_->memory_assets_only_) return sizes;
    const fs::path cfg_path = config_->ResolvePath(gguf_cfg.config_file);
    Config::Model::GgufInitializers loaded;
    LoadGgufInitializersConfig(cfg_path, loaded);
    loaded.files.insert(loaded.files.end(), gguf_cfg.files.begin(), gguf_cfg.files.end());
    loaded.tensors.insert(loaded.tensors.end(), gguf_cfg.tensors.begin(), gguf_cfg.tensors.end());
    gguf_cfg = std::move(loaded);
  }
  if (gguf_cfg.tensors.empty() || config_->memory_assets_only_) return sizes;

  std::unordered_map<std::string, std::shared_ptr<GgufFileEntry>> opened_files;
  std::vector<std::shared_ptr<GgufFileEntry>> ordered_files;
  auto open_file = [&](const std::string& rel_file) -> std::shared_ptr<GgufFileEntry> {
    if (auto it = opened_files.find(rel_file); it != opened_files.end()) return it->second;
    auto entry = GetOrOpenGgufFile(config_->ResolvePath(rel_file));
    opened_files.emplace(rel_file, entry);
    return entry;
  };
  for (const auto& f : gguf_cfg.files) {
    auto entry = open_file(f);
    if (std::find(ordered_files.begin(), ordered_files.end(), entry) == ordered_files.end()) {
      ordered_files.push_back(std::move(entry));
    }
  }
  sizes.reserve(gguf_cfg.tensors.size());
  for (const auto& mapping : gguf_cfg.tensors) {
    if (mapping.onnx_name.empty() || mapping.gguf_name.empty()) continue;
    const GgufFileEntry* matched_file = nullptr;
    const GgufTensorInfo* matched_info = nullptr;
    if (!mapping.file.empty()) {
      auto file_entry = open_file(mapping.file);
      if (auto it = file_entry->tensors.find(mapping.gguf_name); it != file_entry->tensors.end()) {
        matched_file = file_entry.get();
        matched_info = &it->second;
      }
    } else {
      for (const auto& file_entry : ordered_files) {
        if (auto it = file_entry->tensors.find(mapping.gguf_name); it != file_entry->tensors.end()) {
          matched_file = file_entry.get();
          matched_info = &it->second;
          break;
        }
      }
    }
    if (matched_file && matched_info) {
      sizes[mapping.onnx_name] = static_cast<uint64_t>(matched_file->Resolve(*matched_info).n_bytes);
    }
  }
  return sizes;
}

Model::~Model() {
  // Snapshot the type before teardown: CloseDmlInterface() frees the singleton p_device_ points to,
  // so reading p_device_->GetType() afterwards would be a use-after-free.
  const DeviceType device_type = p_device_ ? p_device_->GetType() : DeviceType::CPU;
#if USE_DML
  if (device_type == DeviceType::DML) {
    auto& allocator = GetOrtGlobals()->device_allocators_[static_cast<int>(DeviceType::DML)];
    allocator.session_.reset();
    allocator.allocator_.reset();
    session_options_.reset();
    // DML objects are globally scoped and launch background threads that retain hardware resources.
    // These threads persist beyond the lifetime of a Model, preventing proper cleanup and potentially causing deadlocks.
    // To avoid blocking driver threads, we explicitly destroy DML objects when the Model is destroyed.
    // They will be recreated as needed when a new Model is initialized.
    CloseDmlInterface();
  }
#endif
  if (device_type == DeviceType::AMDGPU) {
    // Drop EP factory references before unregistering the library, and release device-backed
    // initializers while the AMDGPU allocator is still alive.
    pipeline_session_options_.clear();
    session_options_.reset();
    gguf_external_values_.clear();
    gguf_shared_device_data_.clear();
    shared_initializer_views_.clear();
    shared_initializer_entries_.clear();
    CloseAMDGPUInterface();
  }
}

// Returns the device the session will run on: CPU when the options name no device-backed provider.
// Non-primary options get CPU even when they name one, as SetProviderSessionOptions resolves no device for them.
static DeviceInterface* AppendSessionProviders(Model& model,
                                               const Config::SessionOptions& config_session_options,
                                               OrtSessionOptions& session_options,
                                               bool is_primary_session_options,
                                               bool disable_graph_capture = false) {
  auto session_device = SetProviderSessionOptions(session_options, config_session_options.providers,
                                                  config_session_options.provider_options, is_primary_session_options,
                                                  *model.config_, disable_graph_capture, &model.provider_lifetimes_);

  if (!model.p_device_) {
    model.p_device_ = session_device;
  } else if (session_device != nullptr && session_device->GetType() != model.p_device_->GetType()) {
    throw std::runtime_error("Running a model with multiple providers is not supported. Encountered " +
                             to_string(session_device->GetType()) + " and " + to_string(model.p_device_->GetType()));
  }

  return session_device ? session_device : GetDeviceInterface(DeviceType::CPU);
}

void ApplySessionOptionsFromConfig(
    const Config& config,
    const Config::SessionOptions& config_session_options,
    OrtSessionOptions& session_options, bool cloned_from_parent) {
  // Default to a limit of 16 threads to optimize performance
  constexpr int min_thread_nums = 1;
  constexpr int max_thread_nums = 16;
  int num_of_cores = std::max(min_thread_nums, static_cast<int>(std::thread::hardware_concurrency() / 2));
  if (!cloned_from_parent) {
    session_options.SetIntraOpNumThreads(std::min(num_of_cores, max_thread_nums));
  }

  if (config_session_options.intra_op_num_threads.has_value()) {
    session_options.SetIntraOpNumThreads(config_session_options.intra_op_num_threads.value());
  }

  if (config_session_options.inter_op_num_threads.has_value()) {
    session_options.SetInterOpNumThreads(config_session_options.inter_op_num_threads.value());
  }

  if (config_session_options.use_deterministic_compute.has_value()) {
    session_options.SetDeterministicCompute(config_session_options.use_deterministic_compute.value());
  }

  if (config_session_options.enable_cpu_mem_arena.has_value()) {
    if (config_session_options.enable_cpu_mem_arena.value())
      session_options.EnableCpuMemArena();
    else
      session_options.DisableCpuMemArena();
  }

  if (config_session_options.enable_mem_pattern.has_value()) {
    if (config_session_options.enable_mem_pattern.value())
      session_options.EnableMemPattern();
    else
      session_options.DisableMemPattern();
  }

  if (config_session_options.log_id.has_value()) {
    session_options.SetLogId(config_session_options.log_id.value().c_str());
  }

  if (config_session_options.log_severity_level.has_value()) {
    session_options.SetLogSeverityLevel(config_session_options.log_severity_level.value());
  }

  if (config_session_options.log_verbosity_level.has_value()) {
    session_options.SetLogVerbosityLevel(config_session_options.log_verbosity_level.value());
  }

  if (config_session_options.enable_profiling.has_value()) {
    fs::path profile_file_prefix{config_session_options.enable_profiling.value()};
    session_options.EnableProfiling(profile_file_prefix.c_str());
  }

  /*
   * Set all session options that are key-value pairs of strings.
   * Reference: https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h
   */
  for (const auto& [key, value] : config_session_options.config_entries) {
    AddSessionConfigEntry(config, session_options, key, value);
  }

  // Register custom ops libraries only if explicitly configured. custom_ops_library comes first, then every entry of
  // custom_ops_libraries in order. All paths pass the allow-list checks before registration starts; registration then
  // runs in order, so a later library load failure can still leave earlier libraries registered on session_options.
  std::vector<std::string> custom_ops_libraries;
  if (config_session_options.custom_ops_library.has_value()) {
    custom_ops_libraries.push_back(config_session_options.custom_ops_library.value());
  }
  custom_ops_libraries.insert(custom_ops_libraries.end(), config_session_options.custom_ops_libraries.begin(),
                              config_session_options.custom_ops_libraries.end());

  // Build the set of allowed directories once. The resolved library path must fall
  // within one of these to prevent loading arbitrary libraries from disk.
  std::vector<std::filesystem::path> allowed_dirs;
  if (!custom_ops_libraries.empty()) {
    if (config.memory_assets_only_) {
      throw std::runtime_error("Memory-only loading does not support custom-ops library paths.");
    }
    // Reference: https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/session/onnxruntime_ep_device_ep_metadata_keys.h
    constexpr const char* const library_path_metadata_key_name = "library_path";

    // 1. GenAI model folder
    std::error_code ec;
    auto model_dir = std::filesystem::canonical(
        std::filesystem::path(config.config_path.string()), ec);
    if (!ec) allowed_dirs.push_back(model_dir);

    // 2. EP library directories
    {
      size_t num_devices = 0;
      const OrtEpDevice* const* device_ptrs = nullptr;
      Ort::GetEpDevices(&GetOrtEnv(), &device_ptrs, &num_devices);

      for (size_t i = 0; i < num_devices; ++i) {
        const OrtKeyValuePairs* keyvals = Ort::GetEpDeviceMetadata(device_ptrs[i]);
        size_t num_entries = 0;
        const char* const* keys = nullptr;
        const char* const* values = nullptr;
        Ort::GetKeyValuePairs(keyvals, &keys, &values, &num_entries);

        for (size_t kvi = 0; kvi < num_entries; kvi++) {
          if (std::string(keys[kvi]) == library_path_metadata_key_name) {
            auto ep_dir = std::filesystem::canonical(std::filesystem::path(values[kvi]).parent_path(), ec);
            if (!ec) allowed_dirs.push_back(ep_dir);
          }
        }
      }
    }

    // 3. Current working directory
    {
      auto cwd = std::filesystem::current_path(ec);
      if (!ec) {
        auto cwd_canonical = std::filesystem::canonical(cwd, ec);
        if (!ec) allowed_dirs.push_back(cwd_canonical);
      }
    }
  }

  std::vector<fs::path> validated_custom_ops_libraries;
  std::vector<std::string> registered_library_names;
  for (const std::string& configured_library : custom_ops_libraries) {
    std::string custom_library_file_prefix = configured_library;

    std::filesystem::path custom_library_path{custom_library_file_prefix};

    // Reject path traversal components regardless of absolute/relative
    if (custom_library_file_prefix.find("..") != std::string::npos) {
      throw std::runtime_error("custom ops library must not contain path traversal (..): " + custom_library_file_prefix);
    }

    std::error_code ec;

    // Resolve the library path. For relative paths, search allowed directories in order.
    // For absolute paths, use as-is and validate against the allowlist.
    bool resolved = false;
    if (custom_library_path.is_relative()) {
      for (const auto& dir : allowed_dirs) {
        std::filesystem::path candidate = dir / custom_library_path;
#if defined(_WIN32)
        candidate = ResolveWindowsSharedLibraryPath(candidate);
#endif
        if (std::filesystem::exists(candidate, ec)) {
          custom_library_file_prefix = std::filesystem::canonical(candidate).string();
          resolved = true;
          break;
        }
      }
    } else {
      // Absolute path — canonicalize and validate below
      auto canonical_path = std::filesystem::canonical(custom_library_path, ec);
      if (!ec && std::filesystem::exists(canonical_path, ec)) {
        custom_library_file_prefix = canonical_path.string();
        resolved = true;
      }
    }

    // Entries that cannot be resolved are rejected rather than handed to the platform loader, which would search
    // locations (e.g. LD_LIBRARY_PATH, PATH) that are not part of the allow-list.
    if (!resolved) {
      throw std::runtime_error(
          "custom ops library was not found in any allowed directory (model folder, EP library directories, "
          "current working directory): " +
          configured_library);
    }

    // Validate that the resolved path is under one of the allowed directories
    {
      std::filesystem::path resolved_canonical =
          std::filesystem::canonical(std::filesystem::path(custom_library_file_prefix), ec);
      if (ec) {
        throw std::runtime_error("Failed to canonicalize custom ops library path: " + custom_library_file_prefix);
      }
      bool in_allowed_dir = false;
      auto resolved_str = resolved_canonical.string();
      for (const auto& dir : allowed_dirs) {
        auto dir_str = dir.string();
        // Check that resolved path starts with the allowed directory prefix
        if (resolved_str.size() >= dir_str.size() &&
            resolved_str.compare(0, dir_str.size(), dir_str) == 0 &&
            (resolved_str.size() == dir_str.size() ||
             resolved_str[dir_str.size()] == std::filesystem::path::preferred_separator)) {
          in_allowed_dir = true;
          break;
        }
      }
      if (!in_allowed_dir) {
        throw std::runtime_error(
            "custom ops library path is not within an allowed directory: " + custom_library_file_prefix);
      }
    }

    // Convert to fs::path for proper wide string handling on Windows. A library that was already listed (for
    // example in both custom_ops_library and custom_ops_libraries) is only registered once.
    fs::path custom_ops_lib_path(custom_library_file_prefix);
    if (std::find(registered_library_names.begin(), registered_library_names.end(), custom_library_file_prefix) ==
        registered_library_names.end()) {
      registered_library_names.push_back(custom_library_file_prefix);
      validated_custom_ops_libraries.push_back(std::move(custom_ops_lib_path));
    }
  }
  // Path validation is complete; load and register each library in order.
  for (const fs::path& custom_ops_lib_path : validated_custom_ops_libraries) {
    session_options.RegisterCustomOpsLibrary(custom_ops_lib_path.c_str());
  }

  if (config_session_options.graph_optimization_level.has_value()) {
    session_options.SetGraphOptimizationLevel(config_session_options.graph_optimization_level.value());
  }
}

DeviceInterface* Model::CreateSessionOptionsFromConfig(
    const Config::SessionOptions& config_session_options,
    OrtSessionOptions& session_options, bool is_primary_session_options,
    bool disable_graph_capture, bool cloned_from_parent,
    bool append_providers) {
  ApplySessionOptionsFromConfig(*config_, config_session_options,
                                session_options, cloned_from_parent);
  if (!append_providers) {
    return nullptr;
  }

  return AppendSessionProviders(*this, config_session_options, session_options, is_primary_session_options,
                                disable_graph_capture);
}

void Model::CreateSessionOptions() {
  // Start the CUDA EP from the graph-capture switch that IsGraphCaptureEnabled reports for the decoder.
  SyncCudaGraphProviderOption(config_->model.decoder.session_options);
  const auto appended_cuda_graph = GetCudaGraphProviderOption(config_->model.decoder.session_options);

  const auto build_session_options = [this]() {
    session_options_ = OrtSessionOptions::Create();
    pipeline_session_options_.clear();

    CreateSessionOptionsFromConfig(config_->model.decoder.session_options,
                                   *session_options_,
                                   true,    // is_primary_session_options
                                   false,   // disable_graph_capture
                                   false,   // cloned_from_parent
                                   false);  // append_providers. Note: providers are only appended to the main options
                                            //                    after (potentially) cloning it for the pipeline models.

    for (auto& pipeline_model : config_->model.decoder.pipeline) {
      if (pipeline_model.session_options.has_value()) {
        Config::SessionOptions session_options = *pipeline_model.session_options;
        if (pipeline_model.inherit_session_options) {
          // Update config ProviderOptions for pipeline model with values from top-level options
          InheritParentProviderOptions(config_->model.decoder.session_options.provider_options,
                                       session_options.provider_options);
        }

        // When inheriting, clone the main OrtSessionOptions to use as the base, then overlay the options explicitly
        // set for this pipeline model on top of it. Otherwise start from a fresh set of options.
        auto emplaced = pipeline_model.inherit_session_options
                            ? pipeline_session_options_.emplace(pipeline_model.model_id, session_options_->Clone())
                            : pipeline_session_options_.emplace(pipeline_model.model_id, OrtSessionOptions::Create());
        CreateSessionOptionsFromConfig(session_options,
                                       *emplaced.first->second,
                                       false,  // is_primary_session_options
                                       false,  // disable_graph_capture
                                       pipeline_model.inherit_session_options,
                                       true);  // append_providers
      }
    }

    // Append providers to the main session options only after cloning it for pipeline components, so that inheriting
    // components do not get the top level providers appended twice.
    AppendSessionProviders(*this, config_->model.decoder.session_options, *session_options_, true);

    // Fallback to CPU if no provider specific interface was set
    if (!p_device_)
      p_device_ = GetDeviceInterface(DeviceType::CPU);
  };
  build_session_options();

  // The runtime profile merges its session options into the decoder config entries, updating an entry in place or
  // appending a new one. Apply only the entries it changed or added to the primary session options, resolved like the
  // rest of the config. Replaying the others would undo that resolution and the provider setup above.
  const auto entries_before_profile = config_->model.decoder.session_options.config_entries;
  ApplyRuntimeProfileForSelectedDevice(*config_, *p_device_);
  if (config_->model.decoder.session_options.config_entries != entries_before_profile ||
      GetCudaGraphProviderOption(config_->model.decoder.session_options) != appended_cuda_graph) {
    // Rebuild so pipeline models that inherit these options take the profile's entries, and the CUDA EP sees the
    // profile's capture setting when appended. Replay the profile's entries below so they retain precedence over
    // provider setup.
    build_session_options();
  }
  const auto& entries = config_->model.decoder.session_options.config_entries;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i >= entries_before_profile.size() || entries[i] != entries_before_profile[i]) {
      AddSessionConfigEntry(*config_, *session_options_, entries[i].first, entries[i].second);
    }
  }
}

OrtSessionOptions* Model::GetSessionOptions(const std::string& model_id) const {
  auto session_options = pipeline_session_options_.find(model_id);
  // Use the pipeline model session options if config defined it.
  if (session_options != pipeline_session_options_.end())
    return session_options->second.get();

  // Else fallback to the main session options.
  return session_options_.get();
}

std::unique_ptr<OrtSession> Model::TryCreateDecoderWithArgMax(OrtEnv& ort_env, const std::string& model_filename,
                                                              const OrtSessionOptions& options) {
  const auto& decoder = config_->model.decoder;
  if (model_filename != decoder.filename || GetEnv("ORTGENAI_ENABLE_AMDGPU_IN_GRAPH_ARGMAX", 1) != "1")
    return {};
  const bool report = GetEnv("ORTGENAI_AMDGPU_TOKEN_SELECTION_DIAGNOSTICS", 1) == "1";
  if (config_->memory_assets_only_ || config_->model_data_spans_.contains(model_filename) ||
      !config_->package_root.string().empty() || !decoder.pipeline.empty() ||
      p_device_->GetType() != DeviceType::AMDGPU ||
      !(dynamic_cast<const DecoderOnly_Model*>(this) || dynamic_cast<const MultiModalLanguageModel*>(this))) {
    if (report)
      std::fprintf(stderr, "AMDGPU decoder ArgMax requires a standard file-backed decoder\n");
    return {};
  }
  const bool hip = std::any_of(decoder.session_options.provider_options.begin(), decoder.session_options.provider_options.end(),
                               [](const auto& provider) {
                                 return provider.name == "AMDGPU" &&
                                        std::find(provider.options.begin(), provider.options.end(),
                                                  std::pair<std::string, std::string>{"profile", "hip"}) != provider.options.end();
                               });
  if (!hip) {
    if (report)
      std::fprintf(stderr, "AMDGPU decoder ArgMax requires the HIP profile\n");
    return {};
  }
  const auto path = config_->config_path / fs::path(model_filename);
  try {
    auto session = AMDGPU::CreateDecoderWithArgMax(ort_env, path.c_str(), options, decoder.outputs.logits.c_str(),
                                                   config_->model.vocab_size, config_->model.eos_token_id);
    if (report)
      std::fprintf(stderr, "AMDGPU decoder ArgMax enabled\n");
    return session;
  } catch (const std::exception& error) {
    if (report)
      std::fprintf(stderr, "AMDGPU decoder ArgMax unavailable: %s\n", error.what());
    return {};
  }
}

std::unique_ptr<OrtSession> Model::CreateSession(OrtEnv& ort_env, const std::string& model_filename,
                                                 OrtSessionOptions* session_options, bool is_session_recreation) {
  std::unique_ptr<OrtSession> session;
  if (!is_session_recreation && session_options == session_options_.get() &&
      (session = TryCreateDecoderWithArgMax(ort_env, model_filename, *session_options))) {
    has_in_graph_argmax_ = true;
  } else if (config_->memory_assets_only_) {
    auto graph = config_->model_data_spans_.find(model_filename);
    if (graph == config_->model_data_spans_.end() || graph->second.empty()) {
      throw std::runtime_error("Memory asset bundle is missing graph: " + model_filename);
    }
    if (config_->external_data_spans_.empty()) {
      throw std::runtime_error("Memory asset bundle is missing external initializer buffers.");
    }
    auto options = session_options->Clone();
    std::vector<fs::path> paths;
    std::vector<char*> buffers;
    std::vector<size_t> lengths;
    paths.reserve(config_->external_data_spans_.size());
    for (const auto& [name, data] : config_->external_data_spans_) {
      paths.emplace_back(name);
      // ORT's C API takes char*, but direct-buffer mode does not modify inputs.
      buffers.push_back(const_cast<char*>(reinterpret_cast<const char*>(data.data())));
      lengths.push_back(data.size());
    }
    std::vector<const ORTCHAR_T*> names;
    for (const auto& path : paths) {
      names.push_back(path.c_str());
    }
    Ort::ThrowOnError(Ort::api->AddExternalInitializersFromFilesInMemory(
        options.get(), names.data(), buffers.data(), lengths.data(), names.size()));
    options->AddConfigEntry("session.use_external_initializer_file_buffers_directly", "1");
    session = OrtSession::Create(ort_env, graph->second.data(),
                                 graph->second.size(), options.get());
  } else if (auto model_data_it = config_->model_data_spans_.find(model_filename);
             !is_session_recreation && model_data_it != config_->model_data_spans_.end()) {
    // If model data was provided, load the model from memory
    if (model_data_it->second.empty()) {
      throw std::runtime_error("Failed to load model data from memory for " + model_filename);
    }
    // For models loaded from memory that reference external data files, ORT has no model
    // directory to resolve them against. Default the external-initializers folder to the config
    // directory, but only when the config did not already set it (a genai_config session option,
    // resolved in CreateSessionOptionsFromConfig, takes precedence).
    if (!session_options->HasConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath)) {
      const fs::path external_initializers_path = fs::absolute(config_->config_path);
      session_options->AddConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                      external_initializers_path.string().c_str());
    }
    session = OrtSession::Create(ort_env, model_data_it->second.data(), model_data_it->second.size(), session_options);
    if (paged_host_view_config_.enabled && !is_session_recreation && session_options == session_options_.get() &&
        model_filename == config_->model.decoder.filename) {
      paged_host_view_fallback_reason_ = "decoder model is loaded from in-memory bytes rather than a file";
    }
  } else {
    const auto path = config_->config_path / fs::path(model_filename);
    const auto& decoder = config_->model.decoder;
    if (paged_host_view_config_.enabled && !is_session_recreation && session_options == session_options_.get() &&
        model_filename == decoder.filename) {
      if (!decoder.pipeline.empty()) {
        paged_host_view_fallback_reason_ = "pipelined decoder models are not supported";
      } else if (!config_->package_root.string().empty()) {
        paged_host_view_fallback_reason_ = "packaged models are not supported";
      } else {
        std::string reason;
        const auto bytes = ReadPagedHostViewGraph(path, decoder, *session_options, &reason);
        if (!bytes.empty()) {
          // ORT must load the exact bytes certified above, not reopen the graph path.
          auto options = session_options->Clone();
          if (SessionConfigValue(*options, kOrtSessionOptionsModelExternalInitializersFileFolderPath).empty()) {
            auto folder = std::filesystem::path{fs::absolute(path).c_str()}.parent_path().u8string();
            options->AddConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                    reinterpret_cast<const char*>(folder.c_str()));
          }
          session = OrtSession::Create(ort_env, bytes.data(), bytes.size(), options.get());
          certified_paged_host_views_ = true;
          paged_host_view_fallback_reason_.clear();
        } else {
          paged_host_view_fallback_reason_ = std::move(reason);
        }
      }
    }
    if (!session) session = OrtSession::Create(ort_env, path.c_str(), session_options);
  }

  if (!is_session_recreation && session_options == session_options_.get() &&
      model_filename == config_->model.decoder.filename && config_->model.decoder.pipeline.empty() &&
      !config_->model.decoder.state_groups && p_device_ && p_device_->GetType() == DeviceType::AMDGPU &&
      (dynamic_cast<const DecoderOnly_Model*>(this) || dynamic_cast<const MultiModalLanguageModel*>(this))) {
    AMDGPU::PrepareDefaultSampling(*p_device_, *config_, *session);
  }

  if (config_->model.decoder.state_groups &&
      config_->model.decoder.pipeline.empty() &&
      model_filename == config_->model.decoder.filename) {
    SessionInfo decoder_session_info;
    decoder_session_info.Add(*session);
    ModelStateManifest::ResolveDisabledIndexerCapacity(
        config_->model.decoder, decoder_session_info);
    ModelStateManifest{config_->model.decoder}.ValidateSession(decoder_session_info);
  }

  if (config_->model.decoder.kv_cache.has_value() &&
      config_->model.decoder.pipeline.empty() &&
      model_filename == config_->model.decoder.filename) {
    SessionInfo decoder_session_info;
    decoder_session_info.Add(*session);
    ValidateEffectiveKvCacheLayouts(*config_, decoder_session_info);
  }

  return session;
}

bool Model::IsPruned() const {
  const auto& logits_name = config_->model.decoder.outputs.logits;
  if (!session_info_.HasOutput(logits_name))
    return false;
  const auto logits_shape = session_info_.GetOutputShape(logits_name);
  return logits_shape[1] == 1;
}

std::shared_ptr<Model> CreateModel(OrtEnv& ort_env, const char* config_path, const RuntimeSettings* settings /*= nullptr*/) {
  std::string config_overlay;
  if (settings) {
    config_overlay = settings->GenerateConfigOverlay();
  }
  auto config = CreateConfig(ort_env, config_path, /*ep=*/nullptr, config_overlay);
  return CreateModel(ort_env, std::move(config));
}

std::unique_ptr<Config> CreateConfig(OrtEnv& ort_env, const char* config_path, const char* ep,
                                     std::string_view json_overlay) {
  const std::string ep_str = (ep != nullptr) ? std::string{ep} : std::string{};
  const fs::path path{config_path};

  if (IsModelPackage(path)) {
#if ORT_GENAI_HAS_MODEL_PACKAGE
    if (!json_overlay.empty()) {
      throw std::runtime_error(
          "Loading a model package with runtime settings is not supported.");
    }
    auto load = OpenAndSelectVariant(ort_env, path, ep_str);
    auto config = std::make_unique<Config>(load.variant_dir, std::string_view{});
    config->package_root = load.package_root;
    // Delegate genai_config path resolution to ORT's package resolver, capturing the package
    // context to keep it alive for the lifetime of the config.
    auto package_context = load.context;
    config->package_resolver = [package_context](const fs::path& base_dir,
                                                 std::string_view value) -> fs::path {
      return fs::path{package_context->ResolveStringRef(base_dir.string(), std::string{value},
                                                        /*must_exist=*/false)};
    };
    return config;
#else
    throw std::runtime_error(
        "Model package support requires building onnxruntime-genai against "
        "ONNX Runtime with the OrtModelPackageApi experimental functions.");
#endif
  }

  if (!ep_str.empty()) {
    throw std::runtime_error(
        "An execution provider was specified, but \"" + path.string() +
        "\" is not a model package. Drop the ep argument to load a flat directory.");
  }
  return std::make_unique<Config>(path, json_overlay);
}

std::shared_ptr<Model> CreateModel(OrtEnv& ort_env, std::unique_ptr<Config> config) {
  const bool text_only = ModelType::IsLLM(config->model.type);
  if (text_only && (!config->model.vision.filename.empty() || !config->model.vision.pipeline.empty())) {
    throw std::runtime_error(
        "Text-only model type '" + config->model.type +
        "' cannot configure a vision encoder. Export the complete vision-language model instead.");
  }
  if (config->model.type == "nemotron_bolt")
    return std::make_shared<NemotronBoltModel>(std::move(config), ort_env);
  if (config->model.type == "florence2")
    return std::make_shared<Florence2Model>(std::move(config), ort_env);
  if (config->model.draft)
    return std::make_shared<SpeculativeDecodingModel>(std::move(config), ort_env);
  if (!config->model.decoder.pipeline.empty() &&
      (ModelType::IsVLM(config->model.type) || ModelType::IsMMM(config->model.type))) {
    if (!ModelType::IsPipe(config->model.type))
      throw std::runtime_error("Pipelined decoder is not supported for model type '" + config->model.type + "'");
    return std::make_shared<Qwen2_5_VL_PipelineModel>(std::move(config), ort_env);
  }
  // Only paged exports have state groups; they run in the Engine, which takes a DecoderOnly_Model.
  if (ModelType::IsLFM2(config->model.type) && !config->model.decoder.state_groups)
    return std::make_shared<LFM2_Model>(std::move(config), ort_env);
  if (config->model.type == "gpt2")
    return std::make_shared<Gpt_Model>(std::move(config), ort_env);
  if (ModelType::IsQwen4Graph(config->model.type))
    return std::make_shared<Qwen4GraphModel>(std::move(config), ort_env);
  if (text_only)
    return std::make_shared<DecoderOnly_Model>(std::move(config), ort_env);
  if (ModelType::IsVLM(config->model.type) && config->engine.dynamic_batching) {
    if (config->model.vision.filename.empty()) {
      throw std::runtime_error("Packed vision requires an exported vision encoder.");
    }
    return std::make_shared<DecoderOnly_Model>(std::move(config), ort_env);
  }
  if (ModelType::IsRNNT(config->model.type))
    return std::make_shared<NemotronSpeechModel>(std::move(config), ort_env);
  if (ModelType::IsStreamingEncDecASR(config->model.type))
    return std::make_shared<MoonshineStreamingModel>(std::move(config), ort_env);
  if (ModelType::IsTDT(config->model.type))
    return std::make_shared<ParakeetTdtModel>(std::move(config), ort_env);
  if (config->model.type == "lfm2_audio" || config->model.type == "lfm3_audio")
    return std::make_shared<MultiModalLanguageModel>(std::move(config), ort_env, /*vision=*/false, /*speech=*/true);
  if (ModelType::IsALM(config->model.type))
    return std::make_shared<WhisperModel>(std::move(config), ort_env);
  if (ModelType::IsVLM(config->model.type))
    return MultiModalLanguageModel::Create(std::move(config), ort_env, true, false);
  if (ModelType::IsMMM(config->model.type)) {
    // Auto-detect speech support: require both the speech ONNX model filename
    // and the preprocessing config to be present. If only one is set, throw
    // a clear error so misconfigurations don't silently disable audio.
    bool has_speech_model = !config->model.speech.filename.empty();
    bool has_speech_config = !config->model.speech.config_filename.empty();
    if (has_speech_model && !has_speech_config) {
      throw std::runtime_error(
          "speech.filename is set but speech.config_filename is missing. "
          "Both are required for audio support.");
    }
    if (!has_speech_model && has_speech_config) {
      throw std::runtime_error(
          "speech.config_filename is set but speech.filename is missing. "
          "Both are required for audio support.");
    }
    return MultiModalLanguageModel::Create(std::move(config), ort_env, true, has_speech_model);
  }
  if (ModelType::IsPipe(config->model.type))
    return std::make_shared<DecoderOnlyPipelineModel>(std::move(config), ort_env);
  if (config->model.type == "marian-ssru")
    return std::make_shared<MarianModel>(std::move(config), ort_env);
  // Omni export: embedding + decoder, plus the vision and speech encoders when the config names
  // them. NemotronOmniProcessor prepares text and one image; for audio and video, callers feed the
  // encoder inputs and the num_image_tokens/audio_sizes counts as named tensors. model.vision is
  // one encoder: an export takes video on a model created with the config overlay that points
  // model.vision at its video encoder.
  if (config->model.type == "nemotron_h_omni") {
    const bool has_vision = !config->model.vision.filename.empty();
    const bool has_speech = !config->model.speech.filename.empty();
    return std::make_shared<MultiModalLanguageModel>(std::move(config), ort_env, has_vision, has_speech);
  }

  throw std::runtime_error("Unsupported model_type in config.json: " + config->model.type);
}

std::shared_ptr<GeneratorParams> CreateGeneratorParams(const Model& model) {
  return std::make_shared<GeneratorParams>(model);
}

// Used by benchmarking tests only, should not be used normally
std::shared_ptr<GeneratorParams> CreateGeneratorParams(const Config& config) {
  return std::make_shared<GeneratorParams>(config);
}

void Cast(OrtValue& input, std::unique_ptr<OrtValue>& output, DeviceInterface& device, ONNXTensorElementDataType output_type) {
  auto input_info = input.GetTensorTypeAndShapeInfo();
  auto shape = input_info->GetShape();

  if (output) {
    auto output_info = output->GetTensorTypeAndShapeInfo();
    if (shape != output_info->GetShape() || output_type != output_info->GetElementType())
      output = nullptr;
  }
  if (!output)
    output = OrtValue::CreateTensor(device.GetAllocator(), shape, output_type);

  auto input_type = input_info->GetElementType();
  auto element_count = input_info->GetElementCount();
  if (element_count != output->GetTensorTypeAndShapeInfo()->GetElementCount())
    throw std::runtime_error("Cast: input and output element count mismatch");

  void* input_data = input.GetTensorMutableRawData();
  void* output_data = output->GetTensorMutableRawData();
  if (!device.Cast(input_data, output_data, input_type, output_type, element_count)) {
    auto input_span = ByteWrapTensor(device, input);
    auto output_span = ByteWrapTensor(device, *output);
    input_data = input_span.CopyDeviceToCpu().data();
    output_data = output_span.CopyDeviceToCpu().data();
    GetDeviceInterface(DeviceType::CPU)->Cast(input_data, output_data, input_type, output_type, element_count);
    output_span.CopyCpuToDevice();
  }
}

std::unique_ptr<OrtValue> Model::ExpandInputs(std::unique_ptr<OrtValue>& input, int num_beams) const {
  // Input shape (batch_size, sequence_length). The input is required with data type T.
  // Output shape (batch_size * num_beams, sequence_length)

  // When num_beams == 1, we don't need to expand the input, but the expand has a side effect of copying from
  // CPU memory to device memory, so we can skip if the p_device_inputs_ is the CPU device
  if (num_beams == 1 && p_device_inputs_ == GetDeviceInterface(DeviceType::CPU))
    return std::move(input);

  auto input_type_info = input->GetTensorTypeAndShapeInfo();
  auto element_type = input_type_info->GetElementType();
  auto input_shape = input_type_info->GetShape();
  const int64_t batch_size = input_shape[0];
  const int64_t data_size_bytes = input_type_info->GetElementCount() * Ort::SizeOf(element_type) / batch_size;

  input_shape[0] *= num_beams;

  auto input_span = ByteWrapTensor(*GetDeviceInterface(DeviceType::CPU), *input);
  auto expanded = OrtValue::CreateTensor(p_device_inputs_->GetAllocator(), input_shape, element_type);
  auto expanded_span = ByteWrapTensor(*p_device_inputs_, *expanded);

  // Detect fast & simple copy case
  if (num_beams == 1) {
    expanded_span.CopyFrom(input_span);
  } else {
    // TODO (RyanHill): To avoid cuda uninitialized memory warnings, we should copy input_span to device memory first
    for (int i = 0; i < batch_size; i++) {
      for (int j = 0; j < num_beams; j++) {
        expanded_span.subspan((i * num_beams + j) * data_size_bytes, data_size_bytes).CopyFrom(input_span.subspan(i * data_size_bytes, data_size_bytes));
      }
    }
  }
  return expanded;
}

}  // namespace Generators
