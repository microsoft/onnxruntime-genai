// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "qwen38_graph_plane.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../logging.h"
#include "env_utils.h"
#include "qwen38_numa.h"

// QWEN38_GRAPH_NO_POSIX forces the unsupported-platform stub variant on any platform (used to compile-check it).
#if defined(_WIN32) && !defined(QWEN38_GRAPH_NO_POSIX)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(QWEN38_GRAPH_NO_POSIX)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <link.h>
#endif
#endif

namespace Generators {

namespace {

constexpr int kMaxPleHeads = 32;
constexpr int kMaxPleLaunchElems = 3 * 1024;
constexpr size_t kMaxPleShards = 256;

// std::getline for the text files of a model package, minus the carriage return a CRLF line leaves at its end: a text stream
// only translates CRLF on Windows, and the package may have been written on either platform. The header of a file is compared
// as a whole, so a stray '\r' would make a CRLF file unreadable.
bool GetTextLine(std::istream& in, std::string& line) {
  if (!std::getline(in, line)) return false;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return true;
}

// Sets `format` to the encoding that `name`, the value of the `format` line of a PLE table description, names. False for a name
// that is not one of fp8, int8, iq4_nl and q8_0.
bool ParsePleFormatName(const std::string& name, Qwen38PleFormat& format) {
  if (name == "fp8") {
    format = Qwen38PleFormat::kFp8;
  } else if (name == "int8") {
    format = Qwen38PleFormat::kInt8;
  } else if (name == "iq4_nl") {
    format = Qwen38PleFormat::kIq4Nl;
  } else if (name == "q8_0") {
    format = Qwen38PleFormat::kQ8_0;
  } else {
    return false;
  }
  return true;
}

bool IsGgufPleFormat(Qwen38PleFormat format) {
  return format == Qwen38PleFormat::kIq4Nl || format == Qwen38PleFormat::kQ8_0;
}

#if defined(QWEN38_GRAPH_NO_POSIX)
[[noreturn]] void ThrowUnsupportedPlatform() {
  throw std::runtime_error("The qwen38_flash_graph model type is not supported when QWEN38_GRAPH_NO_POSIX is set.");
}
#endif

#if defined(_WIN32) && !defined(QWEN38_GRAPH_NO_POSIX)
bool ReadExactWin32(HANDLE hFile, uint64_t offset, void* dst, size_t bytes) {
  LARGE_INTEGER li{};
  li.QuadPart = static_cast<LONGLONG>(offset);
  if (!SetFilePointerEx(hFile, li, nullptr, FILE_BEGIN)) return false;
  uint8_t* out = static_cast<uint8_t*>(dst);
  size_t remaining = bytes;
  while (remaining > 0) {
    const DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 64u * 1024u * 1024u));
    DWORD read_bytes = 0;
    if (!ReadFile(hFile, out, chunk, &read_bytes, nullptr) || read_bytes == 0) return false;
    out += read_bytes;
    remaining -= read_bytes;
  }
  return true;
}
#endif

}  // namespace

// ------------------------------------------------------------------------------------------------
// Plane library
// ------------------------------------------------------------------------------------------------
std::filesystem::path ResolveWindowsSharedLibraryPath(const std::filesystem::path& path) {
  if (path.extension() != ".so") {
    return path;
  }
  std::error_code ec;
  auto dll_path = path;
  dll_path.replace_extension(".dll");
  if (std::filesystem::exists(dll_path, ec)) {
    return dll_path;
  }
  const std::string stem = path.stem().string();
  if (stem.rfind("lib", 0) == 0 && stem.size() > 3) {
    auto stripped = path.parent_path() / (stem.substr(3) + ".dll");
    if (std::filesystem::exists(stripped, ec)) {
      return stripped;
    }
  }
  return path;
}

std::filesystem::path ResolveQwen38PlaneLibraryPath(const std::filesystem::path& model_root,
                                                    const std::string& configured, bool windows_host) {
  if (configured.empty()) return {};
  const std::filesystem::path root = std::filesystem::weakly_canonical(model_root);
  const std::string root_prefix = (root / "").string();
  const auto resolve_inside_root = [&](const std::filesystem::path& candidate) {
    std::filesystem::path resolved = std::filesystem::weakly_canonical(candidate);
    if (resolved.string().compare(0, root_prefix.size(), root_prefix) != 0)
      throw std::runtime_error("model.qwen38_graph.plane_library must resolve inside the model folder: " +
                               resolved.string());
    return resolved;
  };
  std::filesystem::path library = resolve_inside_root(root / configured);
  if (windows_host) {
    const std::filesystem::path alias = ResolveWindowsSharedLibraryPath(library);
    if (alias != library) {
      (void)resolve_inside_root(alias);
      library = alias;
    }
  }
  return std::filesystem::exists(library) ? library : std::filesystem::path{};
}

#if defined(QWEN38_GRAPH_NO_POSIX)

Qwen38Plane::Qwen38Plane(const std::filesystem::path&) { ThrowUnsupportedPlatform(); }
Qwen38Plane::~Qwen38Plane() = default;

#elif defined(_WIN32)

Qwen38Plane::Qwen38Plane(const std::filesystem::path& path) {
  HMODULE mod = nullptr;
  std::filesystem::path actual_path = path;
  // "<file> (Win32 error N)" for each file that did not load, in the order tried. The error is read right after its own
  // LoadLibraryW: GetLastError() after a second attempt would report that attempt for the file of the first.
  std::string failures;
  const auto open = [&failures](const std::filesystem::path& name) -> HMODULE {
    HMODULE module = LoadLibraryW(name.wstring().c_str());
    if (!module) {
      const DWORD err = GetLastError();
      if (!failures.empty()) failures += "; ";
      failures += name.string() + " (Win32 error " + std::to_string(err) + ")";
    }
    return module;
  };
  if (actual_path.empty()) {
    const std::filesystem::path built_in_name = "onnxruntime-genai-cuda.dll";
    actual_path = built_in_name;
    HMODULE self_mod = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&ParseQwen38PleDescription), &self_mod) &&
        self_mod) {
      wchar_t self_buf[MAX_PATH]{};
      if (GetModuleFileNameW(self_mod, self_buf, MAX_PATH) > 0) {
        const auto beside = std::filesystem::path(self_buf).parent_path() / built_in_name;
        std::error_code ec;
        if (std::filesystem::exists(beside, ec)) {
          actual_path = beside;
        }
      }
    }
    mod = open(actual_path);
    // Then by name, through the DLL search path, unless that was the name that has just been tried.
    if (!mod && actual_path != built_in_name) {
      actual_path = built_in_name;
      mod = open(actual_path);
    }
  } else {
    actual_path = ResolveWindowsSharedLibraryPath(actual_path);
    mod = open(actual_path);
  }
  if (!mod) {
    throw std::runtime_error("qwen38_graph: failed to load the plane library " + failures);
  }
  handle_ = static_cast<void*>(mod);
  library_path = actual_path.string();
  auto load = [this, mod](auto& function, const char* symbol_name) {
    FARPROC symbol = GetProcAddress(mod, symbol_name);
    if (!symbol) {
      throw std::runtime_error("qwen38_graph: the plane library " + library_path + " lacks the symbol " + symbol_name);
    }
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(symbol);
  };
  try {
    // The version is checked before the other symbols are resolved so that a stale library is reported as such rather than
    // as lacking a symbol that a newer ABI added.
    load(abi_version, "qwen38_plane_abi_version");
    if (abi_version() != QWEN38_PLANE_ABI_VERSION) {
      throw std::runtime_error("qwen38_graph: the plane library " + library_path + " has ABI version " +
                               std::to_string(abi_version()) + ", expected " + std::to_string(QWEN38_PLANE_ABI_VERSION));
    }
#define QWEN38_PLANE_LOAD(ret, name, args) load(name, "qwen38_plane_" #name);
    QWEN38_PLANE_FUNCTIONS(QWEN38_PLANE_LOAD)
#undef QWEN38_PLANE_LOAD
    quantize_kv = reinterpret_cast<decltype(quantize_kv)>(GetProcAddress(mod, "qwen38_plane_quantize_kv"));
    embed_rows = reinterpret_cast<decltype(embed_rows)>(GetProcAddress(mod, "qwen38_plane_embed_rows"));
    embed_gather = reinterpret_cast<decltype(embed_gather)>(GetProcAddress(mod, "qwen38_plane_embed_gather"));
    prep_batched = reinterpret_cast<decltype(prep_batched)>(GetProcAddress(mod, "qwen38_plane_prep_batched"));
    prep_fold_async = reinterpret_cast<decltype(prep_fold_async)>(GetProcAddress(mod, "qwen38_plane_prep_fold_async"));
    finish_fold_async = reinterpret_cast<decltype(finish_fold_async)>(GetProcAddress(mod, "qwen38_plane_finish_fold_async"));
    prefetch_ple_rows =
        reinterpret_cast<decltype(prefetch_ple_rows)>(GetProcAddress(mod, "qwen38_plane_prefetch_ple_rows"));
    set_ple_host_params =
        reinterpret_cast<decltype(set_ple_host_params)>(GetProcAddress(mod, "qwen38_plane_set_ple_host_params"));
    unset_ple_host_params =
        reinterpret_cast<decltype(unset_ple_host_params)>(GetProcAddress(mod, "qwen38_plane_unset_ple_host_params"));
    release_ple_workspace =
        reinterpret_cast<decltype(release_ple_workspace)>(GetProcAddress(mod, "qwen38_plane_release_ple_workspace"));
    dflash_select = reinterpret_cast<decltype(dflash_select)>(GetProcAddress(mod, "qwen38_plane_dflash_select"));
    replay_state_updates =
        reinterpret_cast<decltype(replay_state_updates)>(GetProcAddress(mod, "qwen38_plane_replay_state_updates"));
    get_device = reinterpret_cast<decltype(get_device)>(GetProcAddress(mod, "qwen38_plane_get_device"));
    get_device_count =
        reinterpret_cast<decltype(get_device_count)>(GetProcAddress(mod, "qwen38_plane_get_device_count"));
    get_device_info = reinterpret_cast<decltype(get_device_info)>(GetProcAddress(mod, "qwen38_plane_get_device_info"));
    enable_peer_access =
        reinterpret_cast<decltype(enable_peer_access)>(GetProcAddress(mod, "qwen38_plane_enable_peer_access"));
    memcpy_peer = reinterpret_cast<decltype(memcpy_peer)>(GetProcAddress(mod, "qwen38_plane_memcpy_peer"));
    event_create = reinterpret_cast<decltype(event_create)>(GetProcAddress(mod, "qwen38_plane_event_create"));
    event_destroy = reinterpret_cast<decltype(event_destroy)>(GetProcAddress(mod, "qwen38_plane_event_destroy"));
    event_record = reinterpret_cast<decltype(event_record)>(GetProcAddress(mod, "qwen38_plane_event_record"));
    stream_wait_event =
        reinterpret_cast<decltype(stream_wait_event)>(GetProcAddress(mod, "qwen38_plane_stream_wait_event"));
    vmm_granularity =
        reinterpret_cast<decltype(vmm_granularity)>(GetProcAddress(mod, "qwen38_plane_vmm_granularity"));
    vmm_reserve = reinterpret_cast<decltype(vmm_reserve)>(GetProcAddress(mod, "qwen38_plane_vmm_reserve"));
    vmm_free = reinterpret_cast<decltype(vmm_free)>(GetProcAddress(mod, "qwen38_plane_vmm_free"));
    vmm_map_page = reinterpret_cast<decltype(vmm_map_page)>(GetProcAddress(mod, "qwen38_plane_vmm_map_page"));
    vmm_unmap_page = reinterpret_cast<decltype(vmm_unmap_page)>(GetProcAddress(mod, "qwen38_plane_vmm_unmap_page"));
    // A library that predates the capabilities export has none: it still loads, for the packages that need none.
    const auto capabilities_export =
        reinterpret_cast<Qwen38PlaneCapabilitiesFn>(GetProcAddress(mod, "qwen38_plane_capabilities"));
    capabilities = capabilities_export ? capabilities_export() : 0ull;
    if (sizeof_ple_params() != static_cast<int>(sizeof(Qwen38PleParams))) {
      throw std::runtime_error("qwen38_graph: the PLE parameter layout of the plane library " + library_path +
                               " differs from the host definition");
    }
    attach();
    attached_ = true;
  } catch (...) {
    FreeLibrary(mod);
    handle_ = nullptr;
    throw;
  }
}

Qwen38Plane::~Qwen38Plane() {
  // detach() stops and joins the threads the module started. The module stays loaded: see the comment of the class.
  if (attached_) detach();
}

#else

namespace {

// Appends "<name>: <why dlopen(name) failed>" to `failures`. Call it right after the failed dlopen: dlerror() reports the
// latest failed call, so the reason read after a later attempt would be paired with the wrong file.
void NoteDlopenFailure(std::string& failures, const std::string& name) {
  const char* reason = dlerror();
  if (!failures.empty()) failures += "; ";
  failures += name + ": " + (reason ? reason : "unknown error");
}

}  // namespace

void* OpenQwen38BuiltInPlaneModule(const char* library, const std::filesystem::path& beside, std::string& failures) {
  failures.clear();
  // The CUDA library is normally already loaded by the CUDA execution provider, and that copy is the one to use. A miss is
  // the expected case here and not a failure, so its pending error is dropped.
  if (void* module = dlopen(library, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD)) return module;
  (void)dlerror();
  if (!beside.empty()) {
    const std::string candidate = (beside / library).string();
    if (void* module = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL)) return module;
    NoteDlopenFailure(failures, candidate);
  }
  if (void* module = dlopen(library, RTLD_NOW | RTLD_LOCAL)) return module;
  NoteDlopenFailure(failures, library);
  return nullptr;
}

Qwen38Plane::Qwen38Plane(const std::filesystem::path& path) {
  const bool built_in = path.empty();
  const char* default_lib =
#if defined(__APPLE__)
      "libonnxruntime-genai-cuda.dylib";
#else
      "libonnxruntime-genai-cuda.so";
#endif
  std::string failures;
  if (built_in) {
    // Look next to the module that holds this loader (GenAI) unless the library is already loaded.
    std::filesystem::path beside;
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&ParseQwen38PleDescription), &info) != 0 && info.dli_fname) {
      beside = std::filesystem::path(info.dli_fname).parent_path();
    }
    handle_ = OpenQwen38BuiltInPlaneModule(default_lib, beside, failures);
  } else {
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) NoteDlopenFailure(failures, path.string());
  }
  if (!handle_) {
    throw std::runtime_error("qwen38_graph: failed to load the plane library " + failures);
  }
  library_path = path.string();
  if (built_in) {
    // The file the module was loaded from: the diagnostics that name the library are about it, and the lookup above
    // does not say which of its steps found it.
    library_path = default_lib;
    Dl_info loaded{};
    const void* symbol = dlsym(handle_, "qwen38_plane_abi_version");
    if (symbol && dladdr(symbol, &loaded) != 0 && loaded.dli_fname) library_path = loaded.dli_fname;
  }
  auto load = [this](auto& function, const char* symbol_name) {
    void* symbol = dlsym(handle_, symbol_name);
    if (!symbol) {
      throw std::runtime_error("qwen38_graph: the plane library " + library_path + " lacks the symbol " + symbol_name);
    }
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(symbol);
  };
  try {
    // The version is checked before the other symbols are resolved so that a stale library is reported as such rather than
    // as lacking a symbol that a newer ABI added.
    load(abi_version, "qwen38_plane_abi_version");
    if (abi_version() != QWEN38_PLANE_ABI_VERSION) {
      throw std::runtime_error("qwen38_graph: the plane library " + library_path + " has ABI version " +
                               std::to_string(abi_version()) + ", expected " + std::to_string(QWEN38_PLANE_ABI_VERSION));
    }
#define QWEN38_PLANE_LOAD(ret, name, args) load(name, "qwen38_plane_" #name);
    QWEN38_PLANE_FUNCTIONS(QWEN38_PLANE_LOAD)
#undef QWEN38_PLANE_LOAD
    quantize_kv = reinterpret_cast<decltype(quantize_kv)>(dlsym(handle_, "qwen38_plane_quantize_kv"));
    embed_rows = reinterpret_cast<decltype(embed_rows)>(dlsym(handle_, "qwen38_plane_embed_rows"));
    embed_gather = reinterpret_cast<decltype(embed_gather)>(dlsym(handle_, "qwen38_plane_embed_gather"));
    prep_batched = reinterpret_cast<decltype(prep_batched)>(dlsym(handle_, "qwen38_plane_prep_batched"));
    prep_fold_async = reinterpret_cast<decltype(prep_fold_async)>(dlsym(handle_, "qwen38_plane_prep_fold_async"));
    finish_fold_async = reinterpret_cast<decltype(finish_fold_async)>(dlsym(handle_, "qwen38_plane_finish_fold_async"));
    prefetch_ple_rows =
        reinterpret_cast<decltype(prefetch_ple_rows)>(dlsym(handle_, "qwen38_plane_prefetch_ple_rows"));
    set_ple_host_params =
        reinterpret_cast<decltype(set_ple_host_params)>(dlsym(handle_, "qwen38_plane_set_ple_host_params"));
    unset_ple_host_params =
        reinterpret_cast<decltype(unset_ple_host_params)>(dlsym(handle_, "qwen38_plane_unset_ple_host_params"));
    release_ple_workspace =
        reinterpret_cast<decltype(release_ple_workspace)>(dlsym(handle_, "qwen38_plane_release_ple_workspace"));
    dflash_select = reinterpret_cast<decltype(dflash_select)>(dlsym(handle_, "qwen38_plane_dflash_select"));
    replay_state_updates =
        reinterpret_cast<decltype(replay_state_updates)>(dlsym(handle_, "qwen38_plane_replay_state_updates"));
    get_device = reinterpret_cast<decltype(get_device)>(dlsym(handle_, "qwen38_plane_get_device"));
    get_device_count = reinterpret_cast<decltype(get_device_count)>(dlsym(handle_, "qwen38_plane_get_device_count"));
    get_device_info = reinterpret_cast<decltype(get_device_info)>(dlsym(handle_, "qwen38_plane_get_device_info"));
    enable_peer_access =
        reinterpret_cast<decltype(enable_peer_access)>(dlsym(handle_, "qwen38_plane_enable_peer_access"));
    memcpy_peer = reinterpret_cast<decltype(memcpy_peer)>(dlsym(handle_, "qwen38_plane_memcpy_peer"));
    event_create = reinterpret_cast<decltype(event_create)>(dlsym(handle_, "qwen38_plane_event_create"));
    event_destroy = reinterpret_cast<decltype(event_destroy)>(dlsym(handle_, "qwen38_plane_event_destroy"));
    event_record = reinterpret_cast<decltype(event_record)>(dlsym(handle_, "qwen38_plane_event_record"));
    stream_wait_event = reinterpret_cast<decltype(stream_wait_event)>(dlsym(handle_, "qwen38_plane_stream_wait_event"));
    vmm_granularity = reinterpret_cast<decltype(vmm_granularity)>(dlsym(handle_, "qwen38_plane_vmm_granularity"));
    vmm_reserve = reinterpret_cast<decltype(vmm_reserve)>(dlsym(handle_, "qwen38_plane_vmm_reserve"));
    vmm_free = reinterpret_cast<decltype(vmm_free)>(dlsym(handle_, "qwen38_plane_vmm_free"));
    vmm_map_page = reinterpret_cast<decltype(vmm_map_page)>(dlsym(handle_, "qwen38_plane_vmm_map_page"));
    vmm_unmap_page = reinterpret_cast<decltype(vmm_unmap_page)>(dlsym(handle_, "qwen38_plane_vmm_unmap_page"));
    // A library that predates the capabilities export has none: it still loads, for the packages that need none.
    const auto capabilities_export =
        reinterpret_cast<Qwen38PlaneCapabilitiesFn>(dlsym(handle_, "qwen38_plane_capabilities"));
    capabilities = capabilities_export ? capabilities_export() : 0ull;
    if (sizeof_ple_params() != static_cast<int>(sizeof(Qwen38PleParams))) {
      throw std::runtime_error("qwen38_graph: the PLE parameter layout of the plane library " + library_path +
                               " differs from the host definition");
    }
    attach();
    attached_ = true;
  } catch (...) {
    dlclose(handle_);
    handle_ = nullptr;
    throw;
  }
}

Qwen38Plane::~Qwen38Plane() {
  // detach() stops and joins the threads the module started. The module stays loaded: see the comment of the class.
  if (attached_) detach();
}

#endif

void Qwen38Plane::Check(int error, const char* what) const {
  if (error != 0) {
    throw std::runtime_error(std::string("qwen38_graph: CUDA error in ") + what + ": " + error_string(error));
  }
}

namespace {
struct Qwen38PlaneCapabilityName {
  unsigned long long bit;
  const char* name;
};

#define QWEN38_PLANE_CAPABILITY_NAME(bit, name) {bit, name},
constexpr Qwen38PlaneCapabilityName kQwen38PlaneCapabilityNames[] = {
    QWEN38_PLANE_CAPABILITIES(QWEN38_PLANE_CAPABILITY_NAME)};
#undef QWEN38_PLANE_CAPABILITY_NAME
}  // namespace

std::string DescribeQwen38PlaneCapabilities(unsigned long long mask) {
  std::string description;
  unsigned long long named = 0;
  for (const auto& capability : kQwen38PlaneCapabilityNames) {
    named |= capability.bit;
    if ((mask & capability.bit) == 0) continue;
    if (!description.empty()) description += ", ";
    description += capability.name;
  }
  if ((mask & ~named) != 0) {
    char unknown[40];
    std::snprintf(unknown, sizeof(unknown), "unknown bits 0x%llx", mask & ~named);
    if (!description.empty()) description += ", ";
    description += unknown;
  }
  return description.empty() ? "none" : description;
}

void Qwen38Plane::RequireCapabilities(unsigned long long required, const std::string& required_by) const {
  const unsigned long long missing = required & ~capabilities;
  if (missing == 0) return;
  throw std::runtime_error(
      "qwen38_graph: " + required_by + " requires the plane capability " + DescribeQwen38PlaneCapabilities(missing) +
      ", which the plane library " + library_path + " does not provide (it reports: " +
      DescribeQwen38PlaneCapabilities(capabilities) +
      "). Use a plane library built from the same source as this model package.");
}

Qwen38StateReplayDesc MakeQwen38ConvReplayDescriptor(const Qwen38Plane& plane, const Qwen38ReplayRequest& request,
                                                     const void* source, void* destination, const void* value) {
  if (request.kind != Qwen38ReplayKind::kConvolution) {
    throw std::invalid_argument("qwen38_graph: " + request.state.name + " is not the state of a convolution replay");
  }
  const Qwen38ReplayGeometry geometry = ValidateQwen38ReplayDescriptor(request);
  if (geometry.layout == QWEN38_PLANE_CONV_STATE_HISTORY_FIRST) {
    plane.RequireCapabilities(QWEN38_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY,
                              "the history-first conv state " + request.state.name);
  }
  Qwen38StateReplayDesc descriptor{};
  descriptor.source_state = source;
  descriptor.destination_state = destination;
  descriptor.value = value;
  descriptor.channel_count = geometry.channel_count;
  descriptor.state_width = geometry.state_width;
  descriptor.capacity = static_cast<uint32_t>(request.capacity);
  descriptor.kept_count = 1;
  descriptor.element_size = geometry.element_size;
  descriptor.kind = 1;
  descriptor.layout = static_cast<uint32_t>(geometry.layout);
  return descriptor;
}

void Qwen38Plane::EmbedRows(void* stream, const Qwen38EmbeddingTable& table, const void* ids, void* out, int n) const {
  if (embed_gather) {
    const int format = table.int8 ? QWEN38_PLANE_EMBEDDING_INT8_ROW : QWEN38_PLANE_EMBEDDING_BF16;
    Check(embed_gather(stream, table.data, table.rows, format, ids, out, n, table.width), "embed_gather");
    return;
  }
  if (table.int8) {
    // The legacy embed_rows has no INT8 mode: it returns without writing anything.
    RequireCapabilities(QWEN38_PLANE_CAP_INT8_EMBEDDING, "an INT8 embedding table");
  } else if (embed_rows) {
    embed_rows(stream, table.data, ids, out, n, table.width);
    return;
  }
  throw std::runtime_error("qwen38_graph: the plane library " + library_path +
                           " lacks the qwen38_plane_embed_gather export needed to gather embedding rows");
}

void Qwen38Plane::PrepBatched(void* stream, const void* params, int rows, int batch, const void* ctx_in, void* ctx_out,
                              void* input_ids, void* position_ids, void* committed, void* past_pos, void* ple_out,
                              void* state) const {
  if (rows < 1 || rows > QWEN38_PLANE_MAX_PREP_ROWS) {
    throw std::invalid_argument("qwen38_graph: batched prep needs 1.." + std::to_string(QWEN38_PLANE_MAX_PREP_ROWS) +
                                " rows per slot, got " + std::to_string(rows));
  }
  if (batch < 1 || batch > QWEN38_PLANE_MAX_PREP_BATCH) {
    throw std::invalid_argument("qwen38_graph: batched prep needs 1.." + std::to_string(QWEN38_PLANE_MAX_PREP_BATCH) +
                                " slots, got " + std::to_string(batch));
  }
  RequireCapabilities(QWEN38_PLANE_CAP_BATCHED_PREP | QWEN38_PLANE_CAP_CTX_SLOT_STRIDE,
                      "preparing the inputs of several request slots in one call");
  if (!prep_batched) {
    throw std::runtime_error("qwen38_graph: the plane library " + library_path +
                             " lacks the qwen38_plane_prep_batched export needed to prepare several request slots");
  }
  Check(prep_batched(stream, params, rows, batch, ctx_in, ctx_out, input_ids, position_ids, committed, past_pos, ple_out,
                     state),
        "prep_batched");
}

size_t Qwen38EmbeddingTableBytes(Qwen38EmbeddingFormat format, long long rows, long long width) {
  if (rows <= 0 || width <= 0) return 0;
  const size_t payload = static_cast<size_t>(rows) * static_cast<size_t>(width);
  if (format == Qwen38EmbeddingFormat::kBf16) return payload * sizeof(uint16_t);
  if (format == Qwen38EmbeddingFormat::kInt8) return payload + static_cast<size_t>(rows) * sizeof(float);
  return 0;
}

Qwen38EmbeddingFormat SelectQwen38EmbeddingFormat(const Qwen38Plane& plane, const std::filesystem::path& table_path,
                                                  size_t file_bytes, long long rows, long long width) {
  if (rows <= 0 || width <= 0) return Qwen38EmbeddingFormat::kNone;
  const std::string geometry = " (vocab_size " + std::to_string(rows) + ", hidden_size " + std::to_string(width) + ")";
  const size_t bf16_bytes = Qwen38EmbeddingTableBytes(Qwen38EmbeddingFormat::kBf16, rows, width);
  const size_t int8_bytes = Qwen38EmbeddingTableBytes(Qwen38EmbeddingFormat::kInt8, rows, width);
  const bool matches_bf16 = file_bytes >= bf16_bytes;
  const bool matches_int8 =
      file_bytes >= int8_bytes && file_bytes - int8_bytes <= kQwen38Int8EmbeddingSlackBytes;
  if ((matches_bf16 && matches_int8) || (width <= 4 && (matches_bf16 || matches_int8))) {
    throw std::runtime_error(
        "qwen38_graph: the embedding table " + table_path.string() + geometry + " has an ambiguous byte size (" +
        std::to_string(file_bytes) + ") that matches both the bfloat16 (" + std::to_string(bf16_bytes) +
        " bytes) and the INT8 (" + std::to_string(int8_bytes) + ".." +
        std::to_string(int8_bytes + kQwen38Int8EmbeddingSlackBytes) + " bytes) layouts");
  }
  if (matches_bf16) {
    if (width % 8 != 0) {
      throw std::runtime_error("qwen38_graph: the bfloat16 embedding table " + table_path.string() + geometry +
                               " cannot be gathered by the plane: it copies a row in 16-byte vectors, so hidden_size must "
                               "be a multiple of 8");
    }
    return Qwen38EmbeddingFormat::kBf16;
  }
  if (!matches_int8) {
    return Qwen38EmbeddingFormat::kNone;
  }
  plane.RequireCapabilities(QWEN38_PLANE_CAP_INT8_EMBEDDING, "the INT8 embedding table " + table_path.string());
  if (static_cast<size_t>(rows) * static_cast<size_t>(width) % sizeof(float) != 0) {
    throw std::runtime_error("qwen38_graph: the INT8 embedding table " + table_path.string() + geometry +
                             " cannot be gathered by the plane: the float row scales that follow the int8 rows must be "
                             "4-byte aligned, so vocab_size * hidden_size must be a multiple of 4");
  }
  return Qwen38EmbeddingFormat::kInt8;
}

PlaneBuffer::PlaneBuffer(Qwen38Plane& plane, size_t bytes, void* stream, int device)
    : plane_{&plane}, bytes_{bytes}, device_{device} {
  ScopedPlaneDevice dev_guard{plane, device, "cudaSetDevice(PlaneBuffer)"};
  void* p = nullptr;
  plane.Check(plane.device_alloc(&p, std::max<size_t>(bytes, 16)), "cudaMalloc");
  ptr_ = static_cast<uint8_t*>(p);
  try {
    plane.Check(plane.device_memset(ptr_, 0, bytes_, stream), "cudaMemsetAsync");
  } catch (...) {
    plane.device_free(ptr_);
    ptr_ = nullptr;
    throw;
  }
}

PlaneBuffer::~PlaneBuffer() {
  if (ptr_ && plane_) {
    int prev_dev = -1;
    const bool switch_dev =
        (device_ >= 0 && plane_->get_device && plane_->set_device &&
         plane_->get_device(&prev_dev) == 0 && prev_dev != device_);
    if (switch_dev) (void)plane_->set_device(device_);
    plane_->device_free(ptr_);
    if (switch_dev) (void)plane_->set_device(prev_dev);
  }
}

PlaneBuffer::PlaneBuffer(PlaneBuffer&& other) noexcept
    : plane_{other.plane_}, ptr_{other.ptr_}, bytes_{other.bytes_}, device_{other.device_} {
  other.ptr_ = nullptr;
  other.bytes_ = 0;
  other.device_ = -1;
}

PlaneBuffer& PlaneBuffer::operator=(PlaneBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr_ && plane_) {
      int prev_dev = -1;
      const bool switch_dev =
          (device_ >= 0 && plane_->get_device && plane_->set_device &&
           plane_->get_device(&prev_dev) == 0 && prev_dev != device_);
      if (switch_dev) (void)plane_->set_device(device_);
      plane_->device_free(ptr_);
      if (switch_dev) (void)plane_->set_device(prev_dev);
    }
    plane_ = other.plane_;
    ptr_ = other.ptr_;
    bytes_ = other.bytes_;
    device_ = other.device_;
    other.ptr_ = nullptr;
    other.bytes_ = 0;
    other.device_ = -1;
  }
  return *this;
}

PlaneEvent::PlaneEvent(Qwen38Plane& plane, int device) : plane_{&plane}, device_{device} {
  ScopedPlaneDevice guard{plane, device, "cudaSetDevice(PlaneEvent)"};
  plane.Check(plane.event_create(&event_), "cudaEventCreate");
}

PlaneEvent::~PlaneEvent() { reset(); }

void PlaneEvent::reset() noexcept {
  if (!event_) return;
  try {
    ScopedPlaneDevice guard{*plane_, device_, "cudaSetDevice(destroy event)"};
    (void)plane_->event_destroy(event_);
  } catch (...) {
  }
  event_ = nullptr;
}

PlaneEvent::PlaneEvent(PlaneEvent&& other) noexcept
    : plane_{other.plane_}, event_{std::exchange(other.event_, nullptr)}, device_{other.device_} {}

PlaneEvent& PlaneEvent::operator=(PlaneEvent&& other) noexcept {
  if (this != &other) {
    reset();
    plane_ = other.plane_;
    event_ = std::exchange(other.event_, nullptr);
    device_ = other.device_;
  }
  return *this;
}

PlaneStream::PlaneStream(Qwen38Plane& plane, int device) : plane_{&plane}, device_{device} {
  ScopedPlaneDevice dev_guard{plane, device, "cudaSetDevice(PlaneStream)"};
  plane.Check(plane.stream_create(&stream_), "cudaStreamCreate");
}

PlaneStream::~PlaneStream() { reset(); }

void PlaneStream::reset() noexcept {
  if (!stream_ || !plane_) return;
  int prev_dev = -1;
  const bool switch_dev = (device_ >= 0 && plane_->get_device && plane_->set_device &&
                           plane_->get_device(&prev_dev) == 0 && prev_dev != device_);
  if (switch_dev) (void)plane_->set_device(device_);
  (void)plane_->stream_destroy(stream_);
  if (switch_dev) (void)plane_->set_device(prev_dev);
  stream_ = nullptr;
}

PlaneStream::PlaneStream(PlaneStream&& other) noexcept
    : plane_{other.plane_}, stream_{std::exchange(other.stream_, nullptr)}, device_{other.device_} {}

PlaneStream& PlaneStream::operator=(PlaneStream&& other) noexcept {
  if (this != &other) {
    reset();
    plane_ = other.plane_;
    stream_ = std::exchange(other.stream_, nullptr);
    device_ = other.device_;
  }
  return *this;
}

void Qwen38PinnedUploadFence::RecordUpload(Qwen38Plane& plane, void* event, void* upload_stream) {
  plane.Check(plane.event_record(event, upload_stream), "record the pinned staging upload");
  event_ = event;
}

void Qwen38PinnedUploadFence::WaitBeforeRefill(Qwen38Plane& plane, void* host_stream) {
  if (!event_) return;
  plane.Check(plane.stream_wait_event(host_stream, event_), "wait for the pinned staging upload");
  plane.Check(plane.stream_sync(host_stream), "synchronize before refilling the pinned staging buffer");
  event_ = nullptr;
}

PlaneVmmTensor::PlaneVmmTensor(Qwen38Plane& plane, int device, size_t outer_slices, size_t seq_capacity,
                               size_t inner_stride_bytes, size_t seq_ratio, size_t initial_token_watermark,
                               size_t batch_slots)
    : plane_{&plane},
      device_{device >= 0 ? device : 0},
      outer_slices_{std::max<size_t>(outer_slices, 1)},
      seq_capacity_{std::max<size_t>(seq_capacity, 1)},
      inner_stride_bytes_{std::max<size_t>(inner_stride_bytes, 1)},
      seq_ratio_{std::max<size_t>(seq_ratio, 1)},
      batch_slots_{std::max<size_t>(batch_slots, 1)} {
  if (!plane.SupportsVmm()) {
    throw std::runtime_error("qwen38_graph: plane library lacks CUDA VMM exports");
  }
  size_t gran = 0;
  plane.Check(plane.vmm_granularity(device_, &gran), "cuMemGetAllocationGranularity");
  if (gran == 0) throw std::runtime_error("qwen38_graph: CUDA VMM granularity unavailable for PlaneVmmTensor");
  // Map in pages of about 2 MiB (a multiple of the minimum granularity): far fewer driver map calls and handles than
  // the minimum granularity, which may be as small as 64 KiB on some devices.
  constexpr size_t kTargetPageBytes = size_t{2} << 20;
  granularity_ = ((kTargetPageBytes + gran - 1) / gran) * gran;
  const size_t raw_bytes = outer_slices_ * seq_capacity_ * inner_stride_bytes_;
  const size_t num_pages = (std::max<size_t>(raw_bytes, 16) + granularity_ - 1) / granularity_;
  va_bytes_ = num_pages * granularity_;
  page_handles_.assign(num_pages, 0);

  void* va = nullptr;
  plane.Check(plane.vmm_reserve(&va, va_bytes_, granularity_), "cuMemAddressReserve(KV)");
  ptr_ = static_cast<uint8_t*>(va);
  try {
    EnsureTokenWatermark(initial_token_watermark);
  } catch (...) {
    ReleaseAll();
    throw;
  }
}

PlaneVmmTensor::~PlaneVmmTensor() {
  ReleaseAll();
}

PlaneVmmTensor::PlaneVmmTensor(PlaneVmmTensor&& other) noexcept
    : plane_{other.plane_},
      device_{other.device_},
      ptr_{other.ptr_},
      granularity_{other.granularity_},
      va_bytes_{other.va_bytes_},
      mapped_bytes_{other.mapped_bytes_},
      outer_slices_{other.outer_slices_},
      seq_capacity_{other.seq_capacity_},
      inner_stride_bytes_{other.inner_stride_bytes_},
      seq_ratio_{other.seq_ratio_},
      batch_slots_{other.batch_slots_},
      page_handles_{std::move(other.page_handles_)} {
  other.ptr_ = nullptr;
  other.va_bytes_ = 0;
  other.mapped_bytes_ = 0;
}

PlaneVmmTensor& PlaneVmmTensor::operator=(PlaneVmmTensor&& other) noexcept {
  if (this != &other) {
    ReleaseAll();
    plane_ = other.plane_;
    device_ = other.device_;
    ptr_ = other.ptr_;
    granularity_ = other.granularity_;
    va_bytes_ = other.va_bytes_;
    mapped_bytes_ = other.mapped_bytes_;
    outer_slices_ = other.outer_slices_;
    seq_capacity_ = other.seq_capacity_;
    inner_stride_bytes_ = other.inner_stride_bytes_;
    seq_ratio_ = other.seq_ratio_;
    batch_slots_ = other.batch_slots_;
    page_handles_ = std::move(other.page_handles_);
    other.ptr_ = nullptr;
    other.va_bytes_ = 0;
    other.mapped_bytes_ = 0;
  }
  return *this;
}

namespace {

#if !defined(QWEN38_GRAPH_NO_POSIX)
struct Qwen38CuVmmAllocProp {
  int type;
  int requestedHandleTypes;
  struct {
    int type;
    int id;
  } location;
  void* win32SecurityAttributes;
  unsigned char allocFlags[64];
};

struct Qwen38CuVmmAccessDesc {
  struct {
    int type;
    int id;
  } location;
  int flags;
};

struct Qwen38CuVmmApi {
  using FnGetGranularity = int (*)(size_t*, const Qwen38CuVmmAllocProp*, int);
  using FnAddressReserve = int (*)(unsigned long long*, size_t, size_t, unsigned long long, unsigned long long);
  using FnAddressFree = int (*)(unsigned long long, size_t);
  using FnCreate = int (*)(unsigned long long*, size_t, const Qwen38CuVmmAllocProp*, unsigned long long);
  using FnRelease = int (*)(unsigned long long);
  using FnMap = int (*)(unsigned long long, size_t, size_t, unsigned long long, unsigned long long);
  using FnUnmap = int (*)(unsigned long long, size_t);
  using FnSetAccess = int (*)(unsigned long long, size_t, const Qwen38CuVmmAccessDesc*, size_t);

  FnGetGranularity get_granularity{nullptr};
  FnAddressReserve address_reserve{nullptr};
  FnAddressFree address_free{nullptr};
  FnCreate create{nullptr};
  FnRelease release{nullptr};
  FnMap map{nullptr};
  FnUnmap unmap{nullptr};
  FnSetAccess set_access{nullptr};
  bool ok{false};

  static const Qwen38CuVmmApi& Instance() {
    static Qwen38CuVmmApi api = []() {
      Qwen38CuVmmApi a{};
#if defined(_WIN32)
      HMODULE mod = GetModuleHandleA("nvcuda.dll");
      if (!mod) mod = LoadLibraryA("nvcuda.dll");
      if (!mod) return a;
      auto sym = [mod](const char* name) -> void* { return reinterpret_cast<void*>(GetProcAddress(mod, name)); };
#else
      void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (!mod) return a;
      auto sym = [mod](const char* name) -> void* { return dlsym(mod, name); };
#endif
      a.get_granularity = reinterpret_cast<FnGetGranularity>(sym("cuMemGetAllocationGranularity"));
      a.address_reserve = reinterpret_cast<FnAddressReserve>(sym("cuMemAddressReserve"));
      a.address_free = reinterpret_cast<FnAddressFree>(sym("cuMemAddressFree"));
      a.create = reinterpret_cast<FnCreate>(sym("cuMemCreate"));
      a.release = reinterpret_cast<FnRelease>(sym("cuMemRelease"));
      a.map = reinterpret_cast<FnMap>(sym("cuMemMap"));
      a.unmap = reinterpret_cast<FnUnmap>(sym("cuMemUnmap"));
      a.set_access = reinterpret_cast<FnSetAccess>(sym("cuMemSetAccess"));
      a.ok = a.get_granularity && a.address_reserve && a.address_free &&
             a.create && a.release && a.map && a.unmap && a.set_access;
      return a;
    }();
    return api;
  }

  size_t QueryGranularity(int device_id) const {
    if (!ok) return 0;
    Qwen38CuVmmAllocProp prop{};
    prop.type = 1;           // CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = 1;  // CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device_id;
    size_t gran = 0;
    if (get_granularity(&gran, &prop, 1 /* CU_MEM_ALLOC_GRANULARITY_RECOMMENDED */) != 0 || gran == 0) {
      return 0;
    }
    return gran;
  }
};
#endif

}  // namespace

bool Qwen38SupportsElasticKv(int device_id) {
#if defined(QWEN38_GRAPH_NO_POSIX)
  (void)device_id;
  return false;
#else
  bool enabled = true;
  GetEnv("ORT_QWEN38_ELASTIC_KV", enabled);
  if (!enabled) return false;
  const auto& api = Qwen38CuVmmApi::Instance();
  // Growing the KV cache needs the VRAM that MoEPacked expert slots hold.
  return api.QueryGranularity(device_id) > 0 && Qwen38FindCudaEpSymbol("OrtCudaMoEPackedEnsureFreeVram") != nullptr;
#endif
}

void* Qwen38FindCudaEpSymbol(const char* symbol) {
#if defined(QWEN38_GRAPH_NO_POSIX)
  (void)symbol;
  return nullptr;
#elif defined(_WIN32)
  for (const wchar_t* dll : {L"onnxruntime_providers_cuda_plugin.dll", L"onnxruntime_providers_cuda.dll"}) {
    if (HMODULE mod = GetModuleHandleW(dll)) {
      if (FARPROC fn = GetProcAddress(mod, symbol)) return reinterpret_cast<void*>(fn);
    }
  }
  return nullptr;
#elif defined(__linux__)
  // ORT loads the provider by path with RTLD_LOCAL, so its symbols are not in the global scope, and a module library
  // has no soname to find it by file name: look it up among the loaded objects by path instead.
  std::vector<std::string> paths;
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* data) -> int {
        const char* name = info->dlpi_name;
        if (name == nullptr || name[0] == '\0') return 0;
        const char* slash = std::strrchr(name, '/');
        const std::string_view base = slash != nullptr ? slash + 1 : name;
        if (base == "libonnxruntime_providers_cuda_plugin.so" || base == "libonnxruntime_providers_cuda.so") {
          static_cast<std::vector<std::string>*>(data)->emplace_back(name);
        }
        return 0;
      },
      &paths);
  // dlopen outside the iteration, which holds the loader lock.
  for (const std::string& path : paths) {
    if (void* module = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD)) {
      void* fn = dlsym(module, symbol);
      dlclose(module);  // drops the reference RTLD_NOLOAD added; ORT keeps the provider loaded
      if (fn != nullptr) return fn;
    }
  }
  return nullptr;
#else
  (void)symbol;
  return nullptr;
#endif
}

bool Qwen38PleTableIsStaged() {
#if defined(_WIN32)
  bool pin_ple = false;
  GetEnv("ORT_QMOE_WIN_PIN_PLE", pin_ple);
#else
  bool pin_ple = true;
#endif
  GetEnv("ORT_QWEN38_PIN_PLE", pin_ple);
  return !pin_ple;
}

void Qwen38EnsureMoEPackedFreeVram(int device_id, uint64_t required_free_bytes) {
  using FnEnsureFreeVram = int (*)(int, uint64_t);
  if (auto fn = reinterpret_cast<FnEnsureFreeVram>(Qwen38FindCudaEpSymbol("OrtCudaMoEPackedEnsureFreeVram"))) {
    static_cast<void>(fn(device_id, required_free_bytes));
  }
}

void Qwen38RestoreMoEPackedVram(int device_id, uint64_t keep_free_bytes) {
  using FnRestoreVram = int (*)(int, uint64_t);
  if (auto fn = reinterpret_cast<FnRestoreVram>(Qwen38FindCudaEpSymbol("OrtCudaMoEPackedRestoreVram"))) {
    static_cast<void>(fn(device_id, keep_free_bytes));
  }
}

PlaneElasticKvBuffer::PlaneElasticKvBuffer(Qwen38Plane& plane, int device_id, size_t num_planes,
                                           size_t capacity_positions, size_t row_bytes,
                                           size_t initial_positions, void* stream)
    : plane_{&plane},
      device_id_{device_id},
      logical_bytes_{num_planes * capacity_positions * row_bytes},
      num_planes_{num_planes},
      capacity_positions_{capacity_positions},
      row_bytes_{row_bytes},
      plane_stride_{capacity_positions * row_bytes} {
#if defined(QWEN38_GRAPH_NO_POSIX)
  (void)initial_positions;
  (void)stream;
  ThrowUnsupportedPlatform();
#else
  const auto& api = Qwen38CuVmmApi::Instance();
  gran_ = api.QueryGranularity(device_id);
  if (gran_ == 0 || logical_bytes_ == 0) {
    throw std::runtime_error("qwen38_graph: CUDA VMM granularity unavailable for PlaneElasticKvBuffer");
  }
  const size_t num_pages = (logical_bytes_ + gran_ - 1) / gran_;
  reserved_bytes_ = num_pages * gran_;
  unsigned long long dptr = 0;
  if (api.address_reserve(&dptr, reserved_bytes_, gran_, 0ULL, 0ULL) != 0 || dptr == 0) {
    throw std::runtime_error("qwen38_graph: cuMemAddressReserve failed for PlaneElasticKvBuffer");
  }
  ptr_ = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(dptr));
  page_mapped_.assign(num_pages, 0);
  try {
    EnsurePositionsMapped(initial_positions, stream);
  } catch (...) {
    Release();
    throw;
  }
#endif
}

PlaneElasticKvBuffer::~PlaneElasticKvBuffer() { Release(); }

void PlaneElasticKvBuffer::Release() noexcept {
#if !defined(QWEN38_GRAPH_NO_POSIX)
  if (ptr_ != nullptr) {
    const auto& api = Qwen38CuVmmApi::Instance();
    const unsigned long long base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr_));
    for (const auto& sp : spans_) {
      static_cast<void>(api.unmap(base + sp.va_offset, sp.length));
      static_cast<void>(api.release(sp.handle));
    }
    static_cast<void>(api.address_free(base, reserved_bytes_));
  }
#endif
  ptr_ = nullptr;
  spans_.clear();
  page_mapped_.clear();
  logical_bytes_ = 0;
  reserved_bytes_ = 0;
  mapped_positions_ = 0;
}

PlaneElasticKvBuffer::PlaneElasticKvBuffer(PlaneElasticKvBuffer&& other) noexcept
    : plane_{other.plane_},
      device_id_{other.device_id_},
      ptr_{other.ptr_},
      logical_bytes_{other.logical_bytes_},
      reserved_bytes_{other.reserved_bytes_},
      gran_{other.gran_},
      num_planes_{other.num_planes_},
      capacity_positions_{other.capacity_positions_},
      row_bytes_{other.row_bytes_},
      plane_stride_{other.plane_stride_},
      mapped_positions_{other.mapped_positions_},
      spans_{std::move(other.spans_)},
      page_mapped_{std::move(other.page_mapped_)} {
  other.ptr_ = nullptr;
  other.logical_bytes_ = 0;
  other.reserved_bytes_ = 0;
  other.mapped_positions_ = 0;
}

PlaneElasticKvBuffer& PlaneElasticKvBuffer::operator=(PlaneElasticKvBuffer&& other) noexcept {
  if (this != &other) {
    Release();
    plane_ = other.plane_;
    device_id_ = other.device_id_;
    ptr_ = other.ptr_;
    logical_bytes_ = other.logical_bytes_;
    reserved_bytes_ = other.reserved_bytes_;
    gran_ = other.gran_;
    num_planes_ = other.num_planes_;
    capacity_positions_ = other.capacity_positions_;
    row_bytes_ = other.row_bytes_;
    plane_stride_ = other.plane_stride_;
    mapped_positions_ = other.mapped_positions_;
    spans_ = std::move(other.spans_);
    page_mapped_ = std::move(other.page_mapped_);
    other.ptr_ = nullptr;
    other.logical_bytes_ = 0;
    other.reserved_bytes_ = 0;
    other.mapped_positions_ = 0;
  }
  return *this;
}

size_t PlaneElasticKvBuffer::AdditionalBytesForPositions(size_t target_positions) const noexcept {
  if (!ptr_ || gran_ == 0) return 0;
  const size_t clamped = std::min(target_positions, capacity_positions_);
  if (clamped <= mapped_positions_) return 0;
  size_t newly_needed = 0;
  std::vector<uint8_t> seen = page_mapped_;
  for (size_t p = 0; p < num_planes_; ++p) {
    const size_t start_byte = p * plane_stride_;
    const size_t end_byte = start_byte + clamped * row_bytes_;
    if (end_byte <= start_byte) continue;
    const size_t first_page = start_byte / gran_;
    const size_t end_page = std::min(seen.size(), (end_byte + gran_ - 1) / gran_);
    for (size_t pg = first_page; pg < end_page; ++pg) {
      if (!seen[pg]) {
        seen[pg] = 1;
        newly_needed += gran_;
      }
    }
  }
  return newly_needed;
}

void PlaneElasticKvBuffer::EnsurePositionsMapped(size_t target_positions, void* stream) {
#if !defined(QWEN38_GRAPH_NO_POSIX)
  if (!ptr_ || gran_ == 0) return;
  const size_t clamped = std::min(target_positions, capacity_positions_);
  if (clamped <= mapped_positions_) return;
  const auto& api = Qwen38CuVmmApi::Instance();
  Qwen38CuVmmAllocProp prop{};
  prop.type = 1;
  prop.location.type = 1;
  prop.location.id = device_id_;
  Qwen38CuVmmAccessDesc acc{};
  acc.location.type = 1;
  acc.location.id = device_id_;
  acc.flags = 3;  // CU_MEM_ACCESS_FLAGS_PROT_READWRITE

  std::vector<uint8_t> want = page_mapped_;
  for (size_t p = 0; p < num_planes_; ++p) {
    const size_t start_byte = p * plane_stride_;
    const size_t end_byte = start_byte + clamped * row_bytes_;
    if (end_byte <= start_byte) continue;
    const size_t first_page = start_byte / gran_;
    const size_t end_page = std::min(want.size(), (end_byte + gran_ - 1) / gran_);
    for (size_t pg = first_page; pg < end_page; ++pg) {
      want[pg] = 1;
    }
  }

  // Allocate each contiguous unmapped page run as a single VMM handle to minimize WDDM residency handles.
  const unsigned long long base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr_));
  size_t pg = 0;
  while (pg < want.size()) {
    if (!want[pg] || page_mapped_[pg]) {
      ++pg;
      continue;
    }
    size_t run_end = pg + 1;
    while (run_end < want.size() && want[run_end] && !page_mapped_[run_end]) {
      ++run_end;
    }
    const size_t va_off = pg * gran_;
    const size_t span_bytes = (run_end - pg) * gran_;
    unsigned long long h = 0;
    if (api.create(&h, span_bytes, &prop, 0ULL) != 0) {
      throw std::runtime_error("qwen38_graph: cuMemCreate failed expanding PlaneElasticKvBuffer");
    }
    const unsigned long long va = base + va_off;
    if (api.map(va, span_bytes, 0, h, 0ULL) != 0) {
      static_cast<void>(api.release(h));
      throw std::runtime_error("qwen38_graph: cuMemMap failed expanding PlaneElasticKvBuffer");
    }
    if (api.set_access(va, span_bytes, &acc, 1) != 0) {
      static_cast<void>(api.unmap(va, span_bytes));
      static_cast<void>(api.release(h));
      throw std::runtime_error("qwen38_graph: cuMemSetAccess failed expanding PlaneElasticKvBuffer");
    }
    spans_.push_back({va_off, span_bytes, h});
    for (size_t k = pg; k < run_end; ++k) {
      page_mapped_[k] = 1;
    }
    plane_->Check(plane_->device_memset(ptr_ + va_off, 0, span_bytes, stream), "zero elastic kv span");
    pg = run_end;
  }
  mapped_positions_ = clamped;
#else
  (void)target_positions;
  (void)stream;
#endif
}

void PlaneElasticKvBuffer::ShrinkToPositions(size_t target_positions) noexcept {
#if !defined(QWEN38_GRAPH_NO_POSIX)
  if (!ptr_ || gran_ == 0 || target_positions >= mapped_positions_) return;
  std::vector<uint8_t> keep(page_mapped_.size(), 0);
  for (size_t p = 0; p < num_planes_; ++p) {
    const size_t start_byte = p * plane_stride_;
    const size_t end_byte = start_byte + target_positions * row_bytes_;
    if (end_byte <= start_byte) continue;
    const size_t first_page = start_byte / gran_;
    const size_t end_page = std::min(keep.size(), (end_byte + gran_ - 1) / gran_);
    for (size_t pg = first_page; pg < end_page; ++pg) {
      keep[pg] = 1;
    }
  }
  const auto& api = Qwen38CuVmmApi::Instance();
  const unsigned long long base = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr_));
  std::vector<MappedSpan> remaining;
  remaining.reserve(spans_.size());
  for (const auto& sp : spans_) {
    const size_t pg0 = sp.va_offset / gran_;
    const size_t pg1 = std::min(keep.size(), (sp.va_offset + sp.length) / gran_);
    bool needed = false;
    for (size_t pg = pg0; pg < pg1; ++pg) {
      if (keep[pg]) {
        needed = true;
        break;
      }
    }
    if (needed) {
      remaining.push_back(sp);
    } else {
      static_cast<void>(api.unmap(base + sp.va_offset, sp.length));
      static_cast<void>(api.release(sp.handle));
      for (size_t pg = pg0; pg < pg1; ++pg) {
        page_mapped_[pg] = 0;
      }
    }
  }
  spans_ = std::move(remaining);
  mapped_positions_ = target_positions;
#else
  (void)target_positions;
#endif
}

void PlaneElasticKvBuffer::ClearPositions(size_t positions, void* stream) {
  ClearPlanePositions(0, num_planes_, positions, stream);
}

void PlaneElasticKvBuffer::ClearPlanePositions(size_t first_plane, size_t plane_count, size_t positions, void* stream) {
  if (!ptr_ || !plane_) return;
  const size_t clear_pos = std::min(positions, mapped_positions_);
  if (clear_pos == 0) return;
  const size_t bytes_per_plane = clear_pos * row_bytes_;
  const size_t end_plane = std::min(num_planes_, first_plane + plane_count);
  for (size_t p = first_plane; p < end_plane; ++p) {
    plane_->Check(plane_->device_memset(ptr_ + p * plane_stride_, 0, bytes_per_plane, stream), "clear elastic kv plane");
  }
}

bool PlaneVmmTensor::PageNeededForSlots(size_t page_idx, std::span<const size_t> slot_watermarks) const noexcept {
  if (!ptr_ || granularity_ == 0 || page_idx >= page_handles_.size() || slot_watermarks.empty()) return false;
  if (batch_slots_ == 0 || (outer_slices_ % batch_slots_) != 0 || slot_watermarks.size() < batch_slots_) {
    const size_t max_wm = *std::max_element(slot_watermarks.begin(), slot_watermarks.end());
    return PageNeededAtWatermark(page_idx, max_wm);
  }
  const size_t full_slice_bytes = seq_capacity_ * inner_stride_bytes_;
  if (full_slice_bytes == 0) return false;
  const size_t slots = batch_slots_;
  const size_t slices_per_slot = outer_slices_ / slots;

  const size_t p_lo = page_idx * granularity_;
  const size_t p_hi = p_lo + granularity_;
  const size_t s_first = p_lo / full_slice_bytes;
  if (s_first >= outer_slices_) return false;
  const size_t s_last = std::min<size_t>(outer_slices_ - 1, (p_hi - 1) / full_slice_bytes);
  for (size_t s = s_first; s <= s_last; ++s) {
    const size_t slot = std::min<size_t>(slots - 1, s / slices_per_slot);
    const size_t wm = slot_watermarks[slot];
    if (wm == 0) continue;
    const size_t active_positions = std::min<size_t>(seq_capacity_, (wm / seq_ratio_) + 2);
    const size_t active_slice_bytes = active_positions * inner_stride_bytes_;
    if (active_slice_bytes == 0) continue;
    const size_t s_lo = s * full_slice_bytes;
    const size_t s_active_hi = s_lo + active_slice_bytes;
    if (std::max(p_lo, s_lo) < std::min(p_hi, s_active_hi)) {
      return true;
    }
  }
  return false;
}

bool PlaneVmmTensor::PageNeededAtWatermark(size_t page_idx, size_t token_watermark) const noexcept {
  if (!ptr_ || granularity_ == 0 || page_idx >= page_handles_.size()) return false;
  const size_t full_slice_bytes = seq_capacity_ * inner_stride_bytes_;
  if (full_slice_bytes == 0) return false;
  const size_t active_positions = std::min<size_t>(seq_capacity_, (token_watermark / seq_ratio_) + 2);
  const size_t active_slice_bytes = active_positions * inner_stride_bytes_;
  if (active_slice_bytes == 0) return false;

  const size_t p_lo = page_idx * granularity_;
  const size_t p_hi = p_lo + granularity_;
  const size_t s_first = p_lo / full_slice_bytes;
  if (s_first >= outer_slices_) return false;
  const size_t s_last = std::min<size_t>(outer_slices_ - 1, (p_hi - 1) / full_slice_bytes);
  for (size_t s = s_first; s <= s_last; ++s) {
    const size_t s_lo = s * full_slice_bytes;
    const size_t s_active_hi = s_lo + active_slice_bytes;
    if (std::max(p_lo, s_lo) < std::min(p_hi, s_active_hi)) {
      return true;
    }
  }
  return false;
}

size_t PlaneVmmTensor::BytesForSlotTokenWatermarks(std::span<const size_t> slot_watermarks) const noexcept {
  size_t needed_pages = 0;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (PageNeededForSlots(p, slot_watermarks)) ++needed_pages;
  }
  return needed_pages * granularity_;
}

size_t PlaneVmmTensor::BytesForTokenWatermark(size_t token_watermark) const noexcept {
  size_t needed_pages = 0;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (PageNeededAtWatermark(p, token_watermark)) ++needed_pages;
  }
  return needed_pages * granularity_;
}

void PlaneVmmTensor::EnsureSlotTokenWatermarks(std::span<const size_t> slot_watermarks) {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0 || !PageNeededForSlots(p, slot_watermarks)) continue;
    uint64_t h = 0;
    plane_->Check(plane_->vmm_map_page(ptr_ + p * granularity_, granularity_, device_, &h),
                  "cuMemCreate+cuMemMap(KV page)");
    page_handles_[p] = h;
    mapped_bytes_ += granularity_;
  }
}

void PlaneVmmTensor::EnsureTokenWatermark(size_t token_watermark) {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0 || !PageNeededAtWatermark(p, token_watermark)) continue;
    uint64_t h = 0;
    plane_->Check(plane_->vmm_map_page(ptr_ + p * granularity_, granularity_, device_, &h),
                  "cuMemCreate+cuMemMap(KV page)");
    page_handles_[p] = h;
    mapped_bytes_ += granularity_;
  }
}

void PlaneVmmTensor::ShrinkToSlotTokenWatermarks(std::span<const size_t> slot_watermarks) noexcept {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0 && !PageNeededForSlots(p, slot_watermarks)) {
      (void)plane_->vmm_unmap_page(ptr_ + p * granularity_, granularity_, page_handles_[p]);
      page_handles_[p] = 0;
      if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
    }
  }
}

void PlaneVmmTensor::ShrinkToTokenWatermark(size_t floor_watermark) noexcept {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0 && !PageNeededAtWatermark(p, floor_watermark)) {
      (void)plane_->vmm_unmap_page(ptr_ + p * granularity_, granularity_, page_handles_[p]);
      page_handles_[p] = 0;
      if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
    }
  }
}

void PlaneVmmTensor::ClearMappedPages(void* stream) {
  if (!ptr_ || !plane_) return;
  ScopedPlaneDevice dev_guard{*plane_, device_, "cudaSetDevice(ClearMappedPages)"};
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0) {
      plane_->Check(plane_->device_memset(ptr_ + p * granularity_, 0, granularity_, stream),
                    "cudaMemsetAsync(VMM KV page)");
    }
  }
}

void PlaneVmmTensor::ClearMappedPagesRange(size_t byte_offset, size_t byte_len, void* stream) {
  if (!ptr_ || !plane_ || byte_len == 0 || granularity_ == 0 || page_handles_.empty()) return;
  const size_t range_end = std::min(va_bytes_, byte_offset + byte_len);
  if (byte_offset >= range_end) return;
  ScopedPlaneDevice dev_guard{*plane_, device_, "cudaSetDevice(ClearMappedPagesRange)"};
  const size_t first_page = byte_offset / granularity_;
  const size_t last_page = std::min(page_handles_.size() - 1, (range_end - 1) / granularity_);
  for (size_t p = first_page; p <= last_page; ++p) {
    if (page_handles_[p] == 0) continue;
    const size_t p_lo = p * granularity_;
    const size_t p_hi = p_lo + granularity_;
    const size_t lo = std::max(p_lo, byte_offset);
    const size_t hi = std::min(p_hi, range_end);
    if (lo < hi) {
      plane_->Check(plane_->device_memset(ptr_ + lo, 0, hi - lo, stream),
                    "cudaMemsetAsync(VMM KV slot range)");
    }
  }
}

void PlaneVmmTensor::ReleaseAll() noexcept {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] != 0) {
      (void)plane_->vmm_unmap_page(ptr_ + p * granularity_, granularity_, page_handles_[p]);
      page_handles_[p] = 0;
    }
  }
  page_handles_.clear();
  (void)plane_->vmm_free(ptr_, va_bytes_);
  ptr_ = nullptr;
  va_bytes_ = 0;
  mapped_bytes_ = 0;
}

PlaneHostBuffer::PlaneHostBuffer(Qwen38Plane& plane, size_t bytes) : plane_{&plane} {
  void* p = nullptr;
  plane.Check(plane.host_alloc(&p, bytes), "cudaHostAlloc");
  ptr_ = static_cast<int64_t*>(p);
  std::fill_n(reinterpret_cast<uint8_t*>(ptr_), bytes, uint8_t{0});
}

PlaneHostBuffer::~PlaneHostBuffer() {
  if (ptr_ && plane_) plane_->host_free(ptr_);
}

PlaneHostBuffer::PlaneHostBuffer(PlaneHostBuffer&& other) noexcept : plane_{other.plane_}, ptr_{other.ptr_} {
  other.ptr_ = nullptr;
}

PlaneHostBuffer& PlaneHostBuffer::operator=(PlaneHostBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr_ && plane_) plane_->host_free(ptr_);
    plane_ = other.plane_;
    ptr_ = other.ptr_;
    other.ptr_ = nullptr;
  }
  return *this;
}

// ------------------------------------------------------------------------------------------------
// PLE table
// ------------------------------------------------------------------------------------------------
Qwen38PleDescription ParseQwen38PleDescription(const std::filesystem::path& table_path) {
  std::ifstream in(table_path);
  if (!in) throw std::runtime_error("qwen38_graph: cannot open the PLE table " + table_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen38_ple_table 1") throw std::runtime_error("qwen38_graph: unsupported PLE table header: " + line);

  Qwen38PleDescription description;
  Qwen38PleParams& params = description.params;
  bool has_scale = false;
  bool has_format = false;
  bool has_mult = false;
  bool has_vocab = false;
  bool has_offset = false;
  std::string unusable_scale_line;  // the first scale line of a zero or non-finite scale
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    if (!(fields >> key)) continue;
    if (key == "n_heads") {
      fields >> params.n_heads;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE n_heads line: " + line);
    } else if (key == "head_dim") {
      fields >> params.head_dim;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE head_dim line: " + line);
    } else if (key == "heads_per_ngram") {
      fields >> params.heads_per_ngram;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE heads_per_ngram line: " + line);
    } else if (key == "eos") {
      fields >> params.eos;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE eos line: " + line);
    } else if (key == "scale") {
      fields >> params.scale;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE scale line: " + line);
      // Refused below unless the format ignores the scale: the format line may come after this one.
      if ((params.scale == 0.0f || !std::isfinite(params.scale)) && unusable_scale_line.empty()) unusable_scale_line = line;
      has_scale = true;
    } else if (key == "format") {
      std::string name;
      std::string extra;
      if (!(fields >> name) || (fields >> extra))
        throw std::runtime_error("qwen38_graph: malformed PLE format line: " + line);
      if (has_format)
        throw std::runtime_error("qwen38_graph: the PLE table " + table_path.string() + " has more than one format line");
      if (!ParsePleFormatName(name, description.format))
        throw std::runtime_error("qwen38_graph: unknown PLE format '" + name + "' in " + table_path.string() +
                                 " (expected fp8, int8, iq4_nl or q8_0)");
      has_format = true;
    } else if (key == "mult") {
      for (long long& m : params.mult) fields >> m;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE mult line: " + line);
      has_mult = true;
    } else if (key == "vocab" || key == "offset") {
      if (params.n_heads <= 0 || params.n_heads > kMaxPleHeads)
        throw std::runtime_error("qwen38_graph: the PLE table must declare n_heads (1.." + std::to_string(kMaxPleHeads) +
                                 ") before " + key);
      long long* values = key == "vocab" ? params.vocab : params.offset;
      for (int h = 0; h < params.n_heads; ++h) fields >> values[h];
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed PLE " + key + " line: " + line);
      if (key == "vocab")
        has_vocab = true;
      else
        has_offset = true;
    } else if (key == "shard") {
      Qwen38PleDescription::Shard shard;
      fields >> shard.path >> shard.offset >> shard.rows;
      if (fields.fail() || shard.rows <= 0)
        throw std::runtime_error("qwen38_graph: malformed PLE shard line: " + line);
      const std::filesystem::path shard_path{shard.path};
      // has_root_path(), not is_absolute(): on Windows "/a.bin" and "C:a.bin" are not absolute but still leave the folder.
      if (shard_path.has_root_path() || shard.path.find("..") != std::string::npos)
        throw std::runtime_error(
            "qwen38_graph: a PLE shard path must be relative to the model folder and must not contain "
            "'..': " +
            shard.path);
      description.shards.push_back(std::move(shard));
    }
  }
  if (params.n_heads <= 0 || params.n_heads > kMaxPleHeads || params.head_dim <= 0 ||
      params.n_heads > kMaxPleLaunchElems / params.head_dim || params.heads_per_ngram < 0 ||
      params.heads_per_ngram > params.n_heads || !has_mult || !has_vocab || !has_offset || description.shards.empty() ||
      description.shards.size() > kMaxPleShards)
    throw std::runtime_error("qwen38_graph: malformed PLE table " + table_path.string());
  if (IsGgufPleFormat(description.format)) {
    // A GGUF block carries its own fp16 scale, so the scale line is optional and its value is ignored. Only the format line
    // selects these formats.
    if (params.head_dim % 32 != 0)
      throw std::runtime_error("qwen38_graph: the GGUF block-quantized PLE table " + table_path.string() +
                               " requires head_dim to be a multiple of 32");
    params.scale = 1.0f;
    const Qwen38PlanePleFormat plane_format =
        description.format == Qwen38PleFormat::kIq4Nl ? QWEN38_PLANE_PLE_FORMAT_IQ4_NL : QWEN38_PLANE_PLE_FORMAT_Q8_0;
    params.pad_ = QWEN38_PLANE_PLE_PAD_OF_FORMAT(plane_format);
  } else {
    // FP8 and INT8 shards are dequantized with the scale, so a missing, zero or non-finite one would decode every PLE row to
    // zero or NaN without a diagnostic. Without a format line the sign of the scale selects the decoder (positive: FP8;
    // negative: INT8, the negative of the dequantization scale) whatever its value, as it always did, so that a description
    // that predates the format line keeps its meaning and only a format line selects a GGUF format; with a format line, the
    // sign has to agree with it.
    if (!unusable_scale_line.empty())
      throw std::runtime_error("qwen38_graph: malformed PLE scale line: " + unusable_scale_line);
    if (!has_scale)
      throw std::runtime_error("qwen38_graph: the PLE table " + table_path.string() +
                               " needs a finite, non-zero scale line (positive for FP8 shards, negative for INT8 shards)");
    if (!has_format) {
      description.format = params.scale > 0.0f ? Qwen38PleFormat::kFp8 : Qwen38PleFormat::kInt8;
    } else if (description.format == Qwen38PleFormat::kFp8 && params.scale < 0.0f) {
      throw std::runtime_error("qwen38_graph: the PLE table " + table_path.string() +
                               " declares format fp8 but its scale is negative, which marks INT8 shards");
    } else if (description.format == Qwen38PleFormat::kInt8 && params.scale > 0.0f) {
      throw std::runtime_error("qwen38_graph: the PLE table " + table_path.string() +
                               " declares format int8 but its scale is positive: the scale line of INT8 shards holds the "
                               "negative of their dequantization scale");
    }
    params.pad_ = QWEN38_PLANE_PLE_PAD_OF_FORMAT(QWEN38_PLANE_PLE_FORMAT_LEGACY);
  }
  long long total_rows = 0;
  for (const auto& shard : description.shards) {
    if (shard.rows <= 0 || shard.rows > std::numeric_limits<long long>::max() - total_rows)
      throw std::runtime_error("qwen38_graph: malformed PLE table " + table_path.string());
    total_rows += shard.rows;
  }
  for (int h = 0; h < params.n_heads; ++h) {
    if (params.vocab[h] <= 0 || params.offset[h] < 0 || params.vocab[h] > total_rows - params.offset[h])
      throw std::runtime_error("qwen38_graph: PLE head " + std::to_string(h) +
                               " vocab/offset out of shard row bounds in " + table_path.string());
  }
  params.n_shards = static_cast<int>(description.shards.size());
  return description;
}

void RequireQwen38PleTableSupported(const Qwen38Plane& plane, const Qwen38PleDescription& description,
                                    const std::filesystem::path& table_path) {
  // Every library decodes FP8 shards; one without the capability of another format would decode its shards as FP8.
  switch (description.format) {
    case Qwen38PleFormat::kFp8:
      break;
    case Qwen38PleFormat::kInt8:
      plane.RequireCapabilities(QWEN38_PLANE_CAP_INT8_PLE, "the INT8 PLE table " + table_path.string());
      break;
    case Qwen38PleFormat::kIq4Nl:
      plane.RequireCapabilities(QWEN38_PLANE_CAP_IQ4_NL_PLE, "the IQ4_NL PLE table " + table_path.string());
      break;
    case Qwen38PleFormat::kQ8_0:
      plane.RequireCapabilities(QWEN38_PLANE_CAP_Q8_0_PLE, "the Q8_0 PLE table " + table_path.string());
      break;
  }
}

uint64_t Qwen38PleShardRowBytes(const Qwen38PleDescription& description) {
  const int head_dim = description.params.head_dim;
  const uint64_t values = head_dim > 0 ? static_cast<uint64_t>(head_dim) : 0;
  switch (description.format) {
    case Qwen38PleFormat::kIq4Nl:
      return values / 32 * 18;
    case Qwen38PleFormat::kQ8_0:
      return values / 32 * 34;
    case Qwen38PleFormat::kFp8:
    case Qwen38PleFormat::kInt8:
      break;
  }
  return values;
}

// ------------------------------------------------------------------------------------------------
// Weight pool manifest / QSA constants index
// ------------------------------------------------------------------------------------------------
namespace {

void RequireInsideModelFolder(const std::string& path, const char* what) {
  // has_root_path(), not is_absolute(): on Windows "/a.bin" and "C:a.bin" are not absolute but still leave the folder.
  if (path.empty() || std::filesystem::path{path}.has_root_path() || path.find("..") != std::string::npos)
    throw std::runtime_error(std::string("qwen38_graph: ") + what + " must be relative to the model folder and must not contain '..': " +
                             path);
}

#if !defined(QWEN38_GRAPH_NO_POSIX)
bool IsCanonicalPathWithinRoot(const std::filesystem::path& candidate, const std::filesystem::path& canonical_root) {
  auto root_it = canonical_root.begin();
  auto cand_it = candidate.begin();
  for (; root_it != canonical_root.end(); ++root_it, ++cand_it) {
    if (cand_it == candidate.end() || *cand_it != *root_it) return false;
  }
  return true;
}

std::filesystem::path ResolvePleShardPathWithinRoot(const std::filesystem::path& root,
                                                    const std::string& shard_rel_path) {
  std::error_code ec;
  const std::filesystem::path canonical_root = std::filesystem::canonical(root, ec);
  if (ec || canonical_root.empty()) {
    throw std::runtime_error("qwen38_graph: cannot resolve the model folder " + root.string());
  }
  const std::filesystem::path full = root / shard_rel_path;
  const std::filesystem::path canonical_shard = std::filesystem::canonical(full, ec);
  if (ec || canonical_shard.empty()) {
    throw std::runtime_error("qwen38_graph: cannot open the PLE shard file " + full.string());
  }
  if (!IsCanonicalPathWithinRoot(canonical_shard, canonical_root)) {
    throw std::runtime_error("qwen38_graph: PLE shard path resolves outside the model folder: " + full.string());
  }
  return canonical_shard;
}
#endif

}  // namespace

Qwen38WeightPoolManifest ParseQwen38WeightPoolManifest(const std::filesystem::path& manifest_path) {
  std::ifstream in(manifest_path);
  if (!in) throw std::runtime_error("qwen38_graph: cannot open the weight pool manifest " + manifest_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen38_weights_pool 1")
    throw std::runtime_error("qwen38_graph: unsupported weight pool manifest header: " + line);
  Qwen38WeightPoolManifest manifest;
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    fields >> key;
    if (key == "pool" || key == "host_pool") {
      size_t id, rank;
      Qwen38WeightPoolManifest::Entry entry;
      if (key == "host_pool") {
        entry.placement = "host_mapped";
        entry.host_mapped = true;
      }
      fields >> id >> entry.dtype >> entry.offset >> entry.length >> rank;
      if (fields.fail() || rank > 8) throw std::runtime_error("qwen38_graph: malformed weight pool line: " + line);
      entry.shape.resize(rank);
      for (auto& d : entry.shape) fields >> d;
      fields >> entry.file;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed weight pool line: " + line);
      std::string placement;
      if (fields >> placement) {
        if (placement != "device" && placement != "cpu" && placement != "host_mapped") {
          throw std::runtime_error("qwen38_graph: invalid weight pool placement '" + placement + "' in line: " + line);
        }
        entry.placement = std::move(placement);
        entry.host_mapped = (entry.placement == "host_mapped");
      }
      if (id != manifest.entries.size()) throw std::runtime_error("qwen38_graph: weight pool ids must be consecutive");
      RequireInsideModelFolder(entry.file, "a weight pool file");
      manifest.entries.push_back(std::move(entry));
    } else if (key == "session") {
      std::string label, name;
      int id = -1;
      fields >> label >> name >> id;
      if (fields.fail() || id < 0 || static_cast<size_t>(id) >= manifest.entries.size())
        throw std::runtime_error("qwen38_graph: weight pool session entry references an unknown pool id: " + line);
      manifest.sessions[label].emplace_back(name, id);
    }
  }
  return manifest;
}

Qwen38QsaConstantsDescription ParseQwen38QsaConstantsIndex(const std::filesystem::path& index_path) {
  std::ifstream in(index_path);
  if (!in) throw std::runtime_error("qwen38_graph: cannot open the QSA constants index " + index_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen38_qsa_consts 1") throw std::runtime_error("qwen38_graph: unsupported QSA constants header: " + line);
  Qwen38QsaConstantsDescription description;
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    if (!(fields >> key)) continue;
    if (key == "file") {
      fields >> description.file;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed QSA constants file line: " + line);
    } else if (key == "epsilon") {
      fields >> description.epsilon;
      if (fields.fail() || !(description.epsilon > 0.0f) || !std::isfinite(description.epsilon))
        throw std::runtime_error("qwen38_graph: malformed QSA constants epsilon line: " + line);
    } else if (key == "width") {
      fields >> description.width;
      if (fields.fail() || description.width <= 0)
        throw std::runtime_error("qwen38_graph: malformed QSA constants width line: " + line);
    } else if (key == "tensor") {
      Qwen38QsaConstantsDescription::Item item;
      fields >> item.set >> item.name >> item.offset >> item.bytes;
      if (fields.fail()) throw std::runtime_error("qwen38_graph: malformed QSA constants line: " + line);
      description.items.push_back(std::move(item));
    }
  }
  RequireInsideModelFolder(description.file, "the QSA constants file");
  if (!(description.epsilon > 0.0f) || !std::isfinite(description.epsilon) || description.width <= 0)
    throw std::runtime_error("qwen38_graph: incomplete QSA constants index " + index_path.string());
  return description;
}

#if defined(QWEN38_GRAPH_NO_POSIX)

Qwen38FileMapping::Qwen38FileMapping(Qwen38Plane& plane, const std::filesystem::path&, bool) : plane_{plane} {
  ThrowUnsupportedPlatform();
}
Qwen38FileMapping::~Qwen38FileMapping() = default;
void Qwen38FileMapping::PrepareNumaRange(size_t, size_t) { ThrowUnsupportedPlatform(); }

Qwen38PleTable::Qwen38PleTable(Qwen38Plane& plane, const std::filesystem::path&, const std::filesystem::path&, int)
    : plane_{plane} {
  ThrowUnsupportedPlatform();
}
Qwen38PleTable::~Qwen38PleTable() = default;

#elif defined(_WIN32)

Qwen38FileMapping::Qwen38FileMapping(Qwen38Plane& plane, const std::filesystem::path& full_path,
                                     bool register_cuda_mapped)
    : plane_{plane}, path_{full_path} {
  HANDLE hFile = CreateFileW(full_path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hFile == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("qwen38_graph: cannot open weight pool file " + full_path.string());
  }
  LARGE_INTEGER file_size{};
  if (!GetFileSizeEx(hFile, &file_size) || file_size.QuadPart <= 0) {
    CloseHandle(hFile);
    throw std::runtime_error("qwen38_graph: empty or invalid weight pool file " + full_path.string());
  }
  length_ = static_cast<size_t>(file_size.QuadPart);
  HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hMap) {
    CloseHandle(hFile);
    throw std::runtime_error("qwen38_graph: CreateFileMappingW failed for " + full_path.string());
  }
  void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
  if (!base) {
    CloseHandle(hMap);
    CloseHandle(hFile);
    throw std::runtime_error("qwen38_graph: MapViewOfFile failed for " + full_path.string());
  }
  file_handle_ = hFile;
  map_handle_ = hMap;
  base_ = base;
  dev_ptr_ = base;
  if (register_cuda_mapped) {
    int err = plane_.host_register(base_, length_, 2 | 8);
    if (err == 0) {
      registered_ = base_;
      try {
        void* dev_ptr = nullptr;
        plane_.Check(plane_.host_get_device_pointer(&dev_ptr, base_, 0), "cudaHostGetDevicePointer(weight pool file)");
        dev_ptr_ = dev_ptr;
      } catch (...) {
        plane_.host_unregister(registered_);
        UnmapViewOfFile(base_);
        CloseHandle(hMap);
        CloseHandle(hFile);
        registered_ = nullptr;
        base_ = nullptr;
        dev_ptr_ = nullptr;
        map_handle_ = nullptr;
        file_handle_ = nullptr;
        length_ = 0;
        throw;
      }
    } else {
      UnmapViewOfFile(base_);
      CloseHandle(hMap);
      map_handle_ = nullptr;
      base_ = nullptr;
      void* vbuf = VirtualAlloc(nullptr, length_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (!vbuf || !ReadExactWin32(hFile, 0, vbuf, length_)) {
        if (vbuf) VirtualFree(vbuf, 0, MEM_RELEASE);
        CloseHandle(hFile);
        file_handle_ = nullptr;
        throw std::runtime_error("qwen38_graph: failed to read weight pool file into VirtualAlloc buffer: " +
                                 full_path.string());
      }
      CloseHandle(hFile);
      file_handle_ = nullptr;
      base_ = vbuf;
      dev_ptr_ = vbuf;
      virtual_alloc_ = true;
      try {
        plane_.Check(plane_.host_register(base_, length_, 2), "cudaHostRegister(weight pool file)");
        registered_ = base_;
        void* dev_ptr = nullptr;
        plane_.Check(plane_.host_get_device_pointer(&dev_ptr, base_, 0), "cudaHostGetDevicePointer(weight pool file)");
        dev_ptr_ = dev_ptr;
      } catch (...) {
        if (registered_) plane_.host_unregister(registered_);
        VirtualFree(base_, 0, MEM_RELEASE);
        base_ = nullptr;
        dev_ptr_ = nullptr;
        registered_ = nullptr;
        length_ = 0;
        throw;
      }
    }
  }
}

void Qwen38FileMapping::PrepareNumaRange(size_t offset, size_t bytes) {
  if (offset > length_ || bytes > length_ - offset)
    throw std::runtime_error("qwen38_graph: NUMA range exceeds weight file");
}

Qwen38FileMapping::~Qwen38FileMapping() {
  if (registered_) plane_.host_unregister(registered_);
  if (base_) {
    if (virtual_alloc_) {
      VirtualFree(base_, 0, MEM_RELEASE);
    } else {
      UnmapViewOfFile(base_);
    }
  }
  if (map_handle_) CloseHandle(static_cast<HANDLE>(map_handle_));
  if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
}

Qwen38PleTable::Qwen38PleTable(Qwen38Plane& plane, const std::filesystem::path& table_path,
                               const std::filesystem::path& root, int capacity)
    : plane_{plane} {
  Qwen38PleDescription description = ParseQwen38PleDescription(table_path);
  RequireQwen38PleTableSupported(plane, description, table_path);
  params = description.params;
  params.capacity = capacity;
  const auto start = std::chrono::steady_clock::now();
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  const size_t page = si.dwAllocationGranularity ? static_cast<size_t>(si.dwAllocationGranularity) : 65536u;
  const bool pin_ple = !Qwen38PleTableIsStaged();
  // The description's pad_ holds the format of the shards; a table that is not pinned is staged as well.
  if (!pin_ple) params.pad_ |= QWEN38_PLANE_PLE_STAGED;
  const uint64_t row_bytes = Qwen38PleShardRowBytes(description);
  long long first_row = 0;
  bool ple_random_access = false;
  GetEnv("ORT_QWEN38_PLE_RANDOM_ACCESS", ple_random_access);
  const DWORD file_flags =
      FILE_ATTRIBUTE_NORMAL | (ple_random_access ? FILE_FLAG_RANDOM_ACCESS : 0);
  // Coalesce multiple staged shards referencing the same file into a single whole-file MapViewOfFile VAD so Windows
  // PrefetchVirtualMemory batches across heads do not stall across 128 separate VADs.
  struct SharedFileView {
    void* base{nullptr};
    uint64_t file_size{0};
  };
  std::unordered_map<std::wstring, SharedFileView> shared_views;
  mappings_.reserve(description.shards.size());
  try {
    for (size_t i = 0; i < description.shards.size(); ++i) {
      const auto& shard = description.shards[i];
      const std::filesystem::path full = ResolvePleShardPathWithinRoot(root, shard.path);
      const uint64_t rows_u64 = static_cast<uint64_t>(shard.rows);
      if (row_bytes == 0 || rows_u64 > std::numeric_limits<size_t>::max() / row_bytes) {
        throw std::runtime_error("qwen38_graph: PLE shard byte size overflows for " + full.string());
      }
      const size_t bytes = static_cast<size_t>(rows_u64 * row_bytes);
      if (!pin_ple) {
        const std::wstring key = full.wstring();
        auto it = shared_views.find(key);
        if (it != shared_views.end()) {
          if (shard.offset > it->second.file_size || static_cast<uint64_t>(bytes) > it->second.file_size - shard.offset) {
            throw std::runtime_error("qwen38_graph: PLE shard range exceeds file size for " + full.string());
          }
          params.shard_ptr[i] = static_cast<const unsigned char*>(it->second.base) + shard.offset;
          first_row += shard.rows;
          params.shard_end[i] = first_row;
          continue;
        }
      }
      HANDLE hFile = CreateFileW(full.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, file_flags, nullptr);
      if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("qwen38_graph: cannot open the PLE shard file " + full.string());
      }
      LARGE_INTEGER st_size{};
      if (!GetFileSizeEx(hFile, &st_size) || st_size.QuadPart <= 0) {
        CloseHandle(hFile);
        throw std::runtime_error("qwen38_graph: cannot stat the PLE shard file " + full.string());
      }
      const uint64_t file_size = static_cast<uint64_t>(st_size.QuadPart);
      if (shard.offset > file_size || static_cast<uint64_t>(bytes) > file_size - shard.offset) {
        CloseHandle(hFile);
        throw std::runtime_error("qwen38_graph: PLE shard range exceeds file size for " + full.string());
      }
      HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
      if (!pin_ple && hMap && file_size <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        void* whole_base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        if (whole_base) {
          mappings_.push_back(Mapping{whole_base, static_cast<size_t>(file_size), nullptr, hFile, hMap, false});
          shared_views.emplace(full.wstring(), SharedFileView{whole_base, file_size});
          params.shard_ptr[i] = static_cast<const unsigned char*>(whole_base) + shard.offset;
          first_row += shard.rows;
          params.shard_end[i] = first_row;
          continue;
        }
      }
      const uint64_t aligned = (shard.offset / page) * page;
      const size_t delta = static_cast<size_t>(shard.offset - aligned);
      if (bytes > std::numeric_limits<size_t>::max() - delta) {
        if (hMap) CloseHandle(hMap);
        CloseHandle(hFile);
        throw std::runtime_error("qwen38_graph: PLE shard mapped length overflows for " + full.string());
      }
      const size_t map_len = bytes + delta;
      void* base = nullptr;
      if (hMap) {
        base = MapViewOfFile(hMap, FILE_MAP_READ, static_cast<DWORD>(aligned >> 32),
                             static_cast<DWORD>(aligned & 0xFFFFFFFFu), map_len);
      }
      if (base && !pin_ple) {
        auto* rows = static_cast<unsigned char*>(base) + delta;
        mappings_.push_back(Mapping{base, map_len, nullptr, hFile, hMap, false});
        params.shard_ptr[i] = rows;
        first_row += shard.rows;
        params.shard_end[i] = first_row;
        continue;
      }
      if (base) {
        auto* rows = static_cast<unsigned char*>(base) + delta;
        if (plane.host_register(rows, bytes, 2 | 8) == 0) {
          mappings_.push_back(Mapping{base, map_len, rows, hFile, hMap, false});
          void* dev_rows = nullptr;
          plane.Check(plane.host_get_device_pointer(&dev_rows, rows, 0), "cudaHostGetDevicePointer(PLE shard)");
          params.shard_ptr[i] = static_cast<const unsigned char*>(dev_rows);
          first_row += shard.rows;
          params.shard_end[i] = first_row;
          continue;
        }
        UnmapViewOfFile(base);
      }
      if (hMap) CloseHandle(hMap);
      void* vbuf = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (!vbuf || !ReadExactWin32(hFile, shard.offset, vbuf, bytes)) {
        if (vbuf) VirtualFree(vbuf, 0, MEM_RELEASE);
        CloseHandle(hFile);
        throw std::runtime_error("qwen38_graph: failed to read PLE shard into VirtualAlloc buffer: " + full.string());
      }
      CloseHandle(hFile);
      mappings_.push_back(Mapping{vbuf, bytes, nullptr, nullptr, nullptr, true});
      if (pin_ple) {
        plane.Check(plane.host_register(vbuf, bytes, 2), "cudaHostRegister(PLE shard)");
        mappings_.back().registered = vbuf;
        void* dev_vbuf = nullptr;
        plane.Check(plane.host_get_device_pointer(&dev_vbuf, vbuf, 0), "cudaHostGetDevicePointer(PLE shard)");
        params.shard_ptr[i] = static_cast<const unsigned char*>(dev_vbuf);
      } else {
        params.shard_ptr[i] = static_cast<const unsigned char*>(vbuf);
      }
      first_row += shard.rows;
      params.shard_end[i] = first_row;
    }
  } catch (...) {
    for (auto& mapping : mappings_) {
      if (mapping.registered) plane_.host_unregister(mapping.registered);
      if (mapping.base) {
        if (mapping.virtual_alloc) {
          VirtualFree(mapping.base, 0, MEM_RELEASE);
        } else {
          UnmapViewOfFile(mapping.base);
        }
      }
      if (mapping.map_handle) CloseHandle(static_cast<HANDLE>(mapping.map_handle));
      if (mapping.file_handle) CloseHandle(static_cast<HANDLE>(mapping.file_handle));
    }
    mappings_.clear();
    throw;
  }
  if (plane.set_ple_host_params) plane.set_ple_host_params(&params);
  register_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Qwen38PleTable::~Qwen38PleTable() {
  if (plane_.unset_ple_host_params) plane_.unset_ple_host_params(&params);
  for (auto& mapping : mappings_) {
    if (mapping.registered) plane_.host_unregister(mapping.registered);
    if (mapping.base) {
      if (mapping.virtual_alloc) {
        VirtualFree(mapping.base, 0, MEM_RELEASE);
      } else {
        UnmapViewOfFile(mapping.base);
      }
    }
    if (mapping.map_handle) CloseHandle(static_cast<HANDLE>(mapping.map_handle));
    if (mapping.file_handle) CloseHandle(static_cast<HANDLE>(mapping.file_handle));
  }
}

#else

Qwen38FileMapping::Qwen38FileMapping(Qwen38Plane& plane, const std::filesystem::path& full_path,
                                     bool register_cuda_mapped)
    : plane_{plane}, path_{full_path} {
  const int fd = open(full_path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("qwen38_graph: cannot open weight pool file " + full_path.string());
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    close(fd);
    throw std::runtime_error("qwen38_graph: empty or invalid weight pool file " + full_path.string());
  }
  length_ = static_cast<size_t>(st.st_size);
  void* base = mmap(nullptr, length_, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (base == MAP_FAILED) throw std::runtime_error("qwen38_graph: mmap failed for " + full_path.string());
  base_ = base;
  if (register_cuda_mapped) {
    try {
      PrepareNumaRange(0, length_);
      plane_.Check(plane_.host_register(base_, length_, 2 | 8), "cudaHostRegister(weight pool file)");
      registered_ = base_;
      plane_.Check(plane_.host_get_device_pointer(&dev_ptr_, base_, 0), "cudaHostGetDevicePointer(weight pool file)");
    } catch (...) {
      if (registered_) plane_.host_unregister(registered_);
      munmap(base_, length_);
      base_ = nullptr;
      length_ = 0;
      registered_ = nullptr;
      dev_ptr_ = nullptr;
      throw;
    }
  }
}

void Qwen38FileMapping::PrepareNumaRange(size_t offset, size_t bytes) {
  if (offset > length_ || bytes > length_ - offset)
    throw std::runtime_error("qwen38_graph: NUMA range exceeds weight file");
  const bool interleave = qwen38_numa::Enabled("ORT_QMOE_NUMA_INTERLEAVE", true);
  // ORT_QMOE_NUMA_DIAGNOSTICS=1 also reports a placement that went well. Reports go through the GenAI logger, so they
  // appear only when the host enabled logging and follow the destination it chose (SetLogCallback or a log file).
  const bool diagnostics = qwen38_numa::Enabled("ORT_QMOE_NUMA_DIAGNOSTICS", false);
  if ((!interleave && !diagnostics) || bytes == 0 || registered_) return;
  const auto report = qwen38_numa::PrepareFileRange(data() + offset, bytes, offset, interleave,
                                                    qwen38_numa::Enabled("ORT_QMOE_NUMA_MIGRATE", true));
  const bool failed = report.policy_error || report.query_error || report.move_failures || report.restore_error;
  const bool warn = failed && g_log.warning;
  if (g_log.enabled && (diagnostics || warn)) {
    std::ostringstream line;
    line << "[QMoE NUMA] file=" << path_.filename().string() << " offset=" << offset << " bytes=" << bytes
         << " policy_applied=" << report.policy_applied << " pages=" << report.pages;
    for (size_t i = 0; i < report.nodes.size(); ++i)
      line << " N" << report.nodes[i] << "=" << report.pages_before[i] << "->" << report.pages_after[i];
    line << " misplaced=" << report.misplaced_before << "->" << report.misplaced_after
         << " move_attempts=" << report.move_attempts << " move_failures=" << report.move_failures
         << " unknown=" << report.unknown_pages << " policy_errno=" << report.policy_error
         << " query_errno=" << report.query_error << " move_errno=" << report.move_error
         << " restore_errno=" << report.restore_error;
    Log(warn ? "warning" : "info", line.str());
  }
  if (report.restore_error)
    throw std::runtime_error("qwen38_graph: failed to restore the loader thread NUMA policy (errno " +
                             std::to_string(report.restore_error) + ")");
}

Qwen38FileMapping::~Qwen38FileMapping() {
  if (registered_) plane_.host_unregister(registered_);
  if (base_) munmap(base_, length_);
}

Qwen38PleTable::Qwen38PleTable(Qwen38Plane& plane, const std::filesystem::path& table_path,
                               const std::filesystem::path& root, int capacity)
    : plane_{plane} {
  Qwen38PleDescription description = ParseQwen38PleDescription(table_path);
  RequireQwen38PleTableSupported(plane, description, table_path);
  params = description.params;
  params.capacity = capacity;
  const auto start = std::chrono::steady_clock::now();
  const long page = sysconf(_SC_PAGESIZE);
  const size_t page_sz = page > 0 ? static_cast<size_t>(page) : size_t{4096};
  const uint64_t row_bytes = Qwen38PleShardRowBytes(description);
  const bool pin_ple = !Qwen38PleTableIsStaged();
  if (!pin_ple) params.pad_ |= QWEN38_PLANE_PLE_STAGED;
  long long first_row = 0;
  try {
    for (size_t i = 0; i < description.shards.size(); ++i) {
      const auto& shard = description.shards[i];
      const std::filesystem::path full = ResolvePleShardPathWithinRoot(root, shard.path);
      const int fd = open(full.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("qwen38_graph: cannot open the PLE shard file " + full.string());
      struct stat st{};
      if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        throw std::runtime_error("qwen38_graph: cannot stat the PLE shard file " + full.string());
      }
      const uint64_t file_size = static_cast<uint64_t>(st.st_size);
      const uint64_t rows_u64 = static_cast<uint64_t>(shard.rows);
      if (row_bytes == 0 || rows_u64 > std::numeric_limits<size_t>::max() / row_bytes) {
        close(fd);
        throw std::runtime_error("qwen38_graph: PLE shard byte size overflows for " + full.string());
      }
      const size_t bytes = static_cast<size_t>(rows_u64 * row_bytes);
      if (shard.offset > file_size || static_cast<uint64_t>(bytes) > file_size - shard.offset) {
        close(fd);
        throw std::runtime_error("qwen38_graph: PLE shard range exceeds file size for " + full.string());
      }
      const size_t aligned = static_cast<size_t>(shard.offset / page_sz * page_sz);
      const size_t delta = static_cast<size_t>(shard.offset) - aligned;
      if (bytes > std::numeric_limits<size_t>::max() - delta) {
        close(fd);
        throw std::runtime_error("qwen38_graph: PLE shard mapped length overflows for " + full.string());
      }
      const size_t map_len = bytes + delta;
      void* base = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(aligned));
      close(fd);
      if (base == MAP_FAILED) throw std::runtime_error("qwen38_graph: mmap failed for " + full.string());
      auto* rows = static_cast<unsigned char*>(base) + delta;
      if (!pin_ple) {
        // The staged gather reads random rows of the mapping: readahead would only fault in pages the lookups never use.
        (void)madvise(base, map_len, MADV_RANDOM);
        mappings_.push_back(Mapping{base, map_len, nullptr});
        params.shard_ptr[i] = rows;
        first_row += shard.rows;
        params.shard_end[i] = first_row;
        continue;
      }
      (void)madvise(base, map_len, MADV_WILLNEED);
      mappings_.push_back(Mapping{base, map_len, nullptr});
      // cudaHostRegisterMapped | cudaHostRegisterReadOnly: the gather kernel reads the table zero-copy over PCIe.
      plane.Check(plane.host_register(rows, bytes, 2 | 8), "cudaHostRegister(PLE shard)");
      mappings_.back().registered = rows;
      void* dev_rows = nullptr;
      plane.Check(plane.host_get_device_pointer(&dev_rows, rows, 0), "cudaHostGetDevicePointer(PLE shard)");
      params.shard_ptr[i] = static_cast<const unsigned char*>(dev_rows);
      first_row += shard.rows;
      params.shard_end[i] = first_row;
    }
  } catch (...) {
    for (auto& mapping : mappings_) {
      if (mapping.registered) plane_.host_unregister(mapping.registered);
      if (mapping.base) munmap(mapping.base, mapping.length);
    }
    mappings_.clear();
    throw;
  }
  if (plane.set_ple_host_params) plane.set_ple_host_params(&params);
  register_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

Qwen38PleTable::~Qwen38PleTable() {
  if (plane_.unset_ple_host_params) plane_.unset_ple_host_params(&params);
  for (auto& mapping : mappings_) {
    if (mapping.registered) plane_.host_unregister(mapping.registered);
    if (mapping.base) munmap(mapping.base, mapping.length);
  }
}

#endif

}  // namespace Generators
