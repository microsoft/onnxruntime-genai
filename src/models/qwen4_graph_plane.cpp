// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "qwen4_graph_plane.h"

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
#include "qwen4_numa.h"

// QWEN4_GRAPH_NO_POSIX forces the unsupported-platform stub variant on any platform (used to compile-check it).
#if defined(_WIN32) && !defined(QWEN4_GRAPH_NO_POSIX)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(QWEN4_GRAPH_NO_POSIX)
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

class PlePinError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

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
bool ParsePleFormatName(const std::string& name, Qwen4PleFormat& format) {
  if (name == "fp8") {
    format = Qwen4PleFormat::kFp8;
  } else if (name == "int8") {
    format = Qwen4PleFormat::kInt8;
  } else if (name == "iq4_nl") {
    format = Qwen4PleFormat::kIq4Nl;
  } else if (name == "q8_0") {
    format = Qwen4PleFormat::kQ8_0;
  } else {
    return false;
  }
  return true;
}

bool IsGgufPleFormat(Qwen4PleFormat format) {
  return format == Qwen4PleFormat::kIq4Nl || format == Qwen4PleFormat::kQ8_0;
}

#if defined(QWEN4_GRAPH_NO_POSIX)
[[noreturn]] void ThrowUnsupportedPlatform() {
  throw std::runtime_error("The qwen4_graph model type is not supported when QWEN4_GRAPH_NO_POSIX is set.");
}
#endif

#if defined(_WIN32) && !defined(QWEN4_GRAPH_NO_POSIX)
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

std::filesystem::path ResolveQwen4PlaneLibraryPath(const std::filesystem::path& model_root,
                                                   const std::string& configured, bool windows_host) {
  if (configured.empty()) return {};
  const std::filesystem::path root = std::filesystem::weakly_canonical(model_root);
  const std::string root_prefix = (root / "").string();
  const auto resolve_inside_root = [&](const std::filesystem::path& candidate) {
    std::filesystem::path resolved = std::filesystem::weakly_canonical(candidate);
    if (resolved.string().compare(0, root_prefix.size(), root_prefix) != 0)
      throw std::runtime_error("model.qwen4_graph.plane_library must resolve inside the model folder: " +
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

#if defined(QWEN4_GRAPH_NO_POSIX)

Qwen4Plane::Qwen4Plane(const std::filesystem::path&) { ThrowUnsupportedPlatform(); }
Qwen4Plane::~Qwen4Plane() = default;

#elif defined(_WIN32)

Qwen4Plane::Qwen4Plane(const std::filesystem::path& path) {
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
                           reinterpret_cast<LPCWSTR>(&ParseQwen4PleDescription), &self_mod) &&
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
    throw std::runtime_error("qwen4_graph: failed to load the plane library " + failures);
  }
  handle_ = static_cast<void*>(mod);
  library_path = actual_path.string();
  // Prefer qwen4_plane_* symbols, falling back to legacy qwen38_plane_* exports for older external plane libraries.
  const std::string sym_prefix =
      GetProcAddress(mod, "qwen4_plane_abi_version")
          ? "qwen4_plane_"
          : (GetProcAddress(mod, "qwen38_plane_abi_version") ? "qwen38_plane_" : "qwen4_plane_");
  auto load = [this, mod, &sym_prefix](auto& function, const char* suffix) {
    const std::string symbol_name = sym_prefix + suffix;
    FARPROC symbol = GetProcAddress(mod, symbol_name.c_str());
    if (!symbol) {
      throw std::runtime_error("qwen4_graph: the plane library " + library_path + " lacks the symbol " + symbol_name);
    }
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(symbol);
  };
  auto load_opt = [mod, &sym_prefix](auto& function, const char* suffix) {
    const std::string symbol_name = sym_prefix + suffix;
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(GetProcAddress(mod, symbol_name.c_str()));
  };
  try {
    // The version is checked before the other symbols are resolved so that a stale library is reported as such rather than
    // as lacking a symbol that a newer ABI added.
    load(abi_version, "abi_version");
    if (abi_version() != QWEN4_PLANE_ABI_VERSION) {
      throw std::runtime_error("qwen4_graph: the plane library " + library_path + " has ABI version " +
                               std::to_string(abi_version()) + ", expected " + std::to_string(QWEN4_PLANE_ABI_VERSION));
    }
#define QWEN4_PLANE_LOAD(ret, name, args) load(name, #name);
    QWEN4_PLANE_FUNCTIONS(QWEN4_PLANE_LOAD)
#undef QWEN4_PLANE_LOAD
    load_opt(quantize_kv, "quantize_kv");
    load_opt(embed_rows, "embed_rows");
    load_opt(embed_gather, "embed_gather");
    load_opt(prep_batched, "prep_batched");
    load_opt(prep_fold_async, "prep_fold_async");
    load_opt(finish_fold_async, "finish_fold_async");
    load_opt(prefetch_ple_rows, "prefetch_ple_rows");
    load_opt(set_ple_host_params, "set_ple_host_params");
    load_opt(unset_ple_host_params, "unset_ple_host_params");
    load_opt(release_ple_workspace, "release_ple_workspace");
    load_opt(dflash_select, "dflash_select");
    load_opt(dflash_select_req, "dflash_select_req");
    load_opt(select_draft_inputs, "select_draft_inputs");
    load_opt(start_draft, "start_draft");
    load_opt(store_int32, "store_int32");
    load_opt(store_words, "store_words");
    load_opt(submit, "submit");
    load_opt(replay_state_updates, "replay_state_updates");
    load_opt(tree_gather_rows, "tree_gather_rows");
    load_opt(tree_pool_index_keys, "tree_pool_index_keys");
    load_opt(prep_tree_staged, "prep_tree_staged");
    load_opt(prep_tree, "prep_tree");
    load_opt(prep_drafted_tree, "prep_drafted_tree");
    load_opt(publish_tree, "publish_tree");
    load_opt(top_logits, "top_logits");
    load_opt(sample_rows, "sample_rows");
    load_opt(sample_pass, "sample_pass");
    load_opt(walk_tree, "walk_tree");
    load_opt(build_tree, "build_tree");
    load_opt(prep_tree_rows, "prep_tree_rows");
    load_opt(get_device, "get_device");
    load_opt(get_device_count, "get_device_count");
    load_opt(get_device_info, "get_device_info");
    load_opt(enable_peer_access, "enable_peer_access");
    load_opt(memcpy_peer, "memcpy_peer");
    load_opt(event_create, "event_create");
    load_opt(event_destroy, "event_destroy");
    load_opt(event_record, "event_record");
    load_opt(stream_wait_event, "stream_wait_event");
    load_opt(vmm_granularity, "vmm_granularity");
    load_opt(vmm_reserve, "vmm_reserve");
    load_opt(vmm_free, "vmm_free");
    load_opt(vmm_map_page, "vmm_map_page");
    load_opt(vmm_unmap_page, "vmm_unmap_page");
    load_opt(vmm_map_pages, "vmm_map_pages");
    load_opt(replay_state_updates_batched, "replay_state_updates_batched");
    // A library that predates the capabilities export has none: it still loads, for the packages that need none.
    Qwen4PlaneCapabilitiesFn capabilities_export{};
    load_opt(capabilities_export, "capabilities");
    capabilities = capabilities_export ? capabilities_export() : 0ull;
    if (sizeof_ple_params() != static_cast<int>(sizeof(Qwen4PleParams))) {
      throw std::runtime_error("qwen4_graph: the PLE parameter layout of the plane library " + library_path +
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

Qwen4Plane::~Qwen4Plane() {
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

void* OpenQwen4BuiltInPlaneModule(const char* library, const std::filesystem::path& beside, std::string& failures) {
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

Qwen4Plane::Qwen4Plane(const std::filesystem::path& path) {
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
    if (dladdr(reinterpret_cast<const void*>(&ParseQwen4PleDescription), &info) != 0 && info.dli_fname) {
      beside = std::filesystem::path(info.dli_fname).parent_path();
    }
    handle_ = OpenQwen4BuiltInPlaneModule(default_lib, beside, failures);
  } else {
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) NoteDlopenFailure(failures, path.string());
  }
  if (!handle_) {
    throw std::runtime_error("qwen4_graph: failed to load the plane library " + failures);
  }
  library_path = path.string();
  // Prefer qwen4_plane_* symbols, falling back to legacy qwen38_plane_* exports for older external plane libraries.
  const std::string sym_prefix =
      dlsym(handle_, "qwen4_plane_abi_version")
          ? "qwen4_plane_"
          : (dlsym(handle_, "qwen38_plane_abi_version") ? "qwen38_plane_" : "qwen4_plane_");
  if (built_in) {
    // The file the module was loaded from: the diagnostics that name the library are about it, and the lookup above
    // does not say which of its steps found it.
    library_path = default_lib;
    Dl_info loaded{};
    const void* symbol = dlsym(handle_, (sym_prefix + "abi_version").c_str());
    if (symbol && dladdr(symbol, &loaded) != 0 && loaded.dli_fname) library_path = loaded.dli_fname;
  }
  auto load = [this, &sym_prefix](auto& function, const char* suffix) {
    const std::string symbol_name = sym_prefix + suffix;
    void* symbol = dlsym(handle_, symbol_name.c_str());
    if (!symbol) {
      throw std::runtime_error("qwen4_graph: the plane library " + library_path + " lacks the symbol " + symbol_name);
    }
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(symbol);
  };
  auto load_opt = [this, &sym_prefix](auto& function, const char* suffix) {
    const std::string symbol_name = sym_prefix + suffix;
    function = reinterpret_cast<std::remove_reference_t<decltype(function)> >(dlsym(handle_, symbol_name.c_str()));
  };
  try {
    // The version is checked before the other symbols are resolved so that a stale library is reported as such rather than
    // as lacking a symbol that a newer ABI added.
    load(abi_version, "abi_version");
    if (abi_version() != QWEN4_PLANE_ABI_VERSION) {
      throw std::runtime_error("qwen4_graph: the plane library " + library_path + " has ABI version " +
                               std::to_string(abi_version()) + ", expected " + std::to_string(QWEN4_PLANE_ABI_VERSION));
    }
#define QWEN4_PLANE_LOAD(ret, name, args) load(name, #name);
    QWEN4_PLANE_FUNCTIONS(QWEN4_PLANE_LOAD)
#undef QWEN4_PLANE_LOAD
    load_opt(quantize_kv, "quantize_kv");
    load_opt(embed_rows, "embed_rows");
    load_opt(embed_gather, "embed_gather");
    load_opt(prep_batched, "prep_batched");
    load_opt(prep_fold_async, "prep_fold_async");
    load_opt(finish_fold_async, "finish_fold_async");
    load_opt(prefetch_ple_rows, "prefetch_ple_rows");
    load_opt(set_ple_host_params, "set_ple_host_params");
    load_opt(unset_ple_host_params, "unset_ple_host_params");
    load_opt(release_ple_workspace, "release_ple_workspace");
    load_opt(dflash_select, "dflash_select");
    load_opt(dflash_select_req, "dflash_select_req");
    load_opt(select_draft_inputs, "select_draft_inputs");
    load_opt(start_draft, "start_draft");
    load_opt(store_int32, "store_int32");
    load_opt(store_words, "store_words");
    load_opt(submit, "submit");
    load_opt(replay_state_updates, "replay_state_updates");
    load_opt(tree_gather_rows, "tree_gather_rows");
    load_opt(tree_pool_index_keys, "tree_pool_index_keys");
    load_opt(prep_tree_staged, "prep_tree_staged");
    load_opt(prep_tree, "prep_tree");
    load_opt(prep_drafted_tree, "prep_drafted_tree");
    load_opt(publish_tree, "publish_tree");
    load_opt(top_logits, "top_logits");
    load_opt(sample_rows, "sample_rows");
    load_opt(sample_pass, "sample_pass");
    load_opt(walk_tree, "walk_tree");
    load_opt(build_tree, "build_tree");
    load_opt(prep_tree_rows, "prep_tree_rows");
    load_opt(get_device, "get_device");
    load_opt(get_device_count, "get_device_count");
    load_opt(get_device_info, "get_device_info");
    load_opt(enable_peer_access, "enable_peer_access");
    load_opt(memcpy_peer, "memcpy_peer");
    load_opt(event_create, "event_create");
    load_opt(event_destroy, "event_destroy");
    load_opt(event_record, "event_record");
    load_opt(stream_wait_event, "stream_wait_event");
    load_opt(vmm_granularity, "vmm_granularity");
    load_opt(vmm_reserve, "vmm_reserve");
    load_opt(vmm_free, "vmm_free");
    load_opt(vmm_map_page, "vmm_map_page");
    load_opt(vmm_unmap_page, "vmm_unmap_page");
    load_opt(vmm_map_pages, "vmm_map_pages");
    load_opt(replay_state_updates_batched, "replay_state_updates_batched");
    // A library that predates the capabilities export has none: it still loads, for the packages that need none.
    Qwen4PlaneCapabilitiesFn capabilities_export{};
    load_opt(capabilities_export, "capabilities");
    capabilities = capabilities_export ? capabilities_export() : 0ull;
    if (sizeof_ple_params() != static_cast<int>(sizeof(Qwen4PleParams))) {
      throw std::runtime_error("qwen4_graph: the PLE parameter layout of the plane library " + library_path +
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

Qwen4Plane::~Qwen4Plane() {
  // detach() stops and joins the threads the module started. The module stays loaded: see the comment of the class.
  if (attached_) detach();
}

#endif

void Qwen4Plane::Check(int error, const char* what) const {
  if (error != 0) {
    throw std::runtime_error(std::string("qwen4_graph: CUDA error in ") + what + ": " + error_string(error));
  }
}

namespace {
struct Qwen4PlaneCapabilityName {
  unsigned long long bit;
  const char* name;
};

#define QWEN4_PLANE_CAPABILITY_NAME(bit, name) {bit, name},
constexpr Qwen4PlaneCapabilityName kQwen4PlaneCapabilityNames[] = {
    QWEN4_PLANE_CAPABILITIES(QWEN4_PLANE_CAPABILITY_NAME)};
#undef QWEN4_PLANE_CAPABILITY_NAME
}  // namespace

std::string DescribeQwen4PlaneCapabilities(unsigned long long mask) {
  std::string description;
  unsigned long long named = 0;
  for (const auto& capability : kQwen4PlaneCapabilityNames) {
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

void Qwen4Plane::RequireCapabilities(unsigned long long required, const std::string& required_by) const {
  const unsigned long long missing = required & ~capabilities;
  if (missing == 0) return;
  throw std::runtime_error(
      "qwen4_graph: " + required_by + " requires the plane capability " + DescribeQwen4PlaneCapabilities(missing) +
      ", which the plane library " + library_path + " does not provide (it reports: " +
      DescribeQwen4PlaneCapabilities(capabilities) +
      "). Use a plane library built from the same source as this model package.");
}

Qwen4StateReplayDesc MakeQwen4ConvReplayDescriptor(const Qwen4Plane& plane, const Qwen4ReplayRequest& request,
                                                   const void* source, void* destination, const void* value) {
  if (request.kind != Qwen4ReplayKind::kConvolution) {
    throw std::invalid_argument("qwen4_graph: " + request.state.name + " is not the state of a convolution replay");
  }
  const Qwen4ReplayGeometry geometry = ValidateQwen4ReplayDescriptor(request);
  if (geometry.layout == QWEN4_PLANE_CONV_STATE_HISTORY_FIRST) {
    plane.RequireCapabilities(QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY,
                              "the history-first conv state " + request.state.name);
  }
  Qwen4StateReplayDesc descriptor{};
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

void Qwen4Plane::EmbedRows(void* stream, const Qwen4EmbeddingTable& table, const void* ids, void* out, int n) const {
  if (embed_gather) {
    const int format = table.int8 ? QWEN4_PLANE_EMBEDDING_INT8_ROW : QWEN4_PLANE_EMBEDDING_BF16;
    Check(embed_gather(stream, table.data, table.rows, format, ids, out, n, table.width), "embed_gather");
    return;
  }
  if (table.int8) {
    // The legacy embed_rows has no INT8 mode: it returns without writing anything.
    RequireCapabilities(QWEN4_PLANE_CAP_INT8_EMBEDDING, "an INT8 embedding table");
  } else if (embed_rows) {
    embed_rows(stream, table.data, ids, out, n, table.width);
    return;
  }
  throw std::runtime_error("qwen4_graph: the plane library " + library_path +
                           " lacks the qwen4_plane_embed_gather export needed to gather embedding rows");
}

void Qwen4Plane::PrepBatched(void* stream, const void* params, int rows, int batch, const void* ctx_in, void* ctx_out,
                             void* input_ids, void* position_ids, void* committed, void* past_pos, void* ple_out,
                             void* state) const {
  if (rows < 1 || rows > QWEN4_PLANE_MAX_PREP_ROWS) {
    throw std::invalid_argument("qwen4_graph: batched prep needs 1.." + std::to_string(QWEN4_PLANE_MAX_PREP_ROWS) +
                                " rows per slot, got " + std::to_string(rows));
  }
  if (batch < 1 || batch > QWEN4_PLANE_MAX_PREP_BATCH) {
    throw std::invalid_argument("qwen4_graph: batched prep needs 1.." + std::to_string(QWEN4_PLANE_MAX_PREP_BATCH) +
                                " slots, got " + std::to_string(batch));
  }
  RequireCapabilities(QWEN4_PLANE_CAP_BATCHED_PREP | QWEN4_PLANE_CAP_CTX_SLOT_STRIDE,
                      "preparing the inputs of several request slots in one call");
  if (!prep_batched) {
    throw std::runtime_error("qwen4_graph: the plane library " + library_path +
                             " lacks the qwen4_plane_prep_batched export needed to prepare several request slots");
  }
  Check(prep_batched(stream, params, rows, batch, ctx_in, ctx_out, input_ids, position_ids, committed, past_pos, ple_out,
                     state),
        "prep_batched");
}

size_t Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat format, long long rows, long long width) {
  if (rows <= 0 || width <= 0) return 0;
  const size_t payload = static_cast<size_t>(rows) * static_cast<size_t>(width);
  if (format == Qwen4EmbeddingFormat::kBf16) return payload * sizeof(uint16_t);
  if (format == Qwen4EmbeddingFormat::kInt8) return payload + static_cast<size_t>(rows) * sizeof(float);
  return 0;
}

Qwen4EmbeddingFormat SelectQwen4EmbeddingFormat(const Qwen4Plane& plane, const std::filesystem::path& table_path,
                                                size_t file_bytes, long long rows, long long width) {
  if (rows <= 0 || width <= 0) return Qwen4EmbeddingFormat::kNone;
  const std::string geometry = " (vocab_size " + std::to_string(rows) + ", hidden_size " + std::to_string(width) + ")";
  const size_t bf16_bytes = Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kBf16, rows, width);
  const size_t int8_bytes = Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kInt8, rows, width);
  const bool matches_bf16 = file_bytes >= bf16_bytes;
  const bool matches_int8 =
      file_bytes >= int8_bytes && file_bytes - int8_bytes <= kQwen4Int8EmbeddingSlackBytes;
  if ((matches_bf16 && matches_int8) || (width <= 4 && (matches_bf16 || matches_int8))) {
    throw std::runtime_error(
        "qwen4_graph: the embedding table " + table_path.string() + geometry + " has an ambiguous byte size (" +
        std::to_string(file_bytes) + ") that matches both the bfloat16 (" + std::to_string(bf16_bytes) +
        " bytes) and the INT8 (" + std::to_string(int8_bytes) + ".." +
        std::to_string(int8_bytes + kQwen4Int8EmbeddingSlackBytes) + " bytes) layouts");
  }
  if (matches_bf16) {
    if (width % 8 != 0) {
      throw std::runtime_error("qwen4_graph: the bfloat16 embedding table " + table_path.string() + geometry +
                               " cannot be gathered by the plane: it copies a row in 16-byte vectors, so hidden_size must "
                               "be a multiple of 8");
    }
    return Qwen4EmbeddingFormat::kBf16;
  }
  if (!matches_int8) {
    return Qwen4EmbeddingFormat::kNone;
  }
  plane.RequireCapabilities(QWEN4_PLANE_CAP_INT8_EMBEDDING, "the INT8 embedding table " + table_path.string());
  if (static_cast<size_t>(rows) * static_cast<size_t>(width) % sizeof(float) != 0) {
    throw std::runtime_error("qwen4_graph: the INT8 embedding table " + table_path.string() + geometry +
                             " cannot be gathered by the plane: the float row scales that follow the int8 rows must be "
                             "4-byte aligned, so vocab_size * hidden_size must be a multiple of 4");
  }
  return Qwen4EmbeddingFormat::kInt8;
}

PlaneBuffer::PlaneBuffer(Qwen4Plane& plane, size_t bytes, void* stream, int device)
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

PlaneEvent::PlaneEvent(Qwen4Plane& plane, int device) : plane_{&plane}, device_{device} {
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

PlaneStream::PlaneStream(Qwen4Plane& plane, int device) : plane_{&plane}, device_{device} {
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

void Qwen4PinnedUploadFence::RecordUpload(Qwen4Plane& plane, void* event, void* upload_stream) {
  plane.Check(plane.event_record(event, upload_stream), "record the pinned staging upload");
  event_ = event;
}

void Qwen4PinnedUploadFence::WaitBeforeRefill(Qwen4Plane& plane, void* host_stream) {
  if (!event_) return;
  plane.Check(plane.stream_wait_event(host_stream, event_), "wait for the pinned staging upload");
  plane.Check(plane.stream_sync(host_stream), "synchronize before refilling the pinned staging buffer");
  event_ = nullptr;
}

PlaneVmmTensor::PlaneVmmTensor(Qwen4Plane& plane, int device, size_t outer_slices, size_t seq_capacity,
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
    throw std::runtime_error("qwen4_graph: plane library lacks CUDA VMM exports");
  }
  size_t gran = 0;
  plane.Check(plane.vmm_granularity(device_, &gran), "cuMemGetAllocationGranularity");
  if (gran == 0) throw std::runtime_error("qwen4_graph: CUDA VMM granularity unavailable for PlaneVmmTensor");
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

#if !defined(QWEN4_GRAPH_NO_POSIX)
struct Qwen4CuVmmAllocProp {
  int type;
  int requestedHandleTypes;
  struct {
    int type;
    int id;
  } location;
  void* win32SecurityAttributes;
  unsigned char allocFlags[64];
};

struct Qwen4CuVmmAccessDesc {
  struct {
    int type;
    int id;
  } location;
  int flags;
};

struct Qwen4CuVmmApi {
  using FnGetGranularity = int (*)(size_t*, const Qwen4CuVmmAllocProp*, int);
  using FnAddressReserve = int (*)(unsigned long long*, size_t, size_t, unsigned long long, unsigned long long);
  using FnAddressFree = int (*)(unsigned long long, size_t);
  using FnCreate = int (*)(unsigned long long*, size_t, const Qwen4CuVmmAllocProp*, unsigned long long);
  using FnRelease = int (*)(unsigned long long);
  using FnMap = int (*)(unsigned long long, size_t, size_t, unsigned long long, unsigned long long);
  using FnUnmap = int (*)(unsigned long long, size_t);
  using FnSetAccess = int (*)(unsigned long long, size_t, const Qwen4CuVmmAccessDesc*, size_t);

  FnGetGranularity get_granularity{nullptr};
  FnAddressReserve address_reserve{nullptr};
  FnAddressFree address_free{nullptr};
  FnCreate create{nullptr};
  FnRelease release{nullptr};
  FnMap map{nullptr};
  FnUnmap unmap{nullptr};
  FnSetAccess set_access{nullptr};
  bool ok{false};

  static const Qwen4CuVmmApi& Instance() {
    static Qwen4CuVmmApi api = []() {
      Qwen4CuVmmApi a{};
#if defined(_WIN32)
      HMODULE mod = GetModuleHandleA("nvcuda.dll");
      if (!mod) mod = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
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
    Qwen4CuVmmAllocProp prop{};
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

bool Qwen4SupportsElasticKv(int device_id) {
#if defined(QWEN4_GRAPH_NO_POSIX)
  (void)device_id;
  return false;
#else
  bool enabled = true;
  GetQwen4Env("ELASTIC_KV", enabled);
  if (!enabled) return false;
  const auto& api = Qwen4CuVmmApi::Instance();
  // Growing the KV cache needs the VRAM that MoEPacked expert slots hold.
  return api.QueryGranularity(device_id) > 0 && Qwen4FindCudaEpSymbol("OrtCudaMoEPackedEnsureFreeVram") != nullptr;
#endif
}

void* Qwen4FindCudaEpSymbol(const char* symbol) {
#if defined(QWEN4_GRAPH_NO_POSIX)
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
  return dlsym(RTLD_DEFAULT, symbol);
#else
  (void)symbol;
  return nullptr;
#endif
}

bool Qwen4PleTableIsStaged(bool* automatic_pin) {
  if (automatic_pin) *automatic_pin = false;
  const bool device_ple = GetQwen4Env("DEVICE_PLE") == "1";
#if defined(_WIN32)
  bool pin_ple = false;
#if !defined(QWEN4_GRAPH_NO_POSIX)
  // Auto-pin the PLE table on Windows when the host has ample free physical RAM (>= 36 GiB total and >= 24 GiB
  // available), eliminating per-round CPU PLE page-fault stalls during decode and prefill (matching Linux).
  // Smaller-RAM hosts remain staged unless ORT_QWEN4_PIN_PLE=1 is set explicitly.
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms) &&
      ms.ullTotalPhys >= (36ULL << 30) &&
      ms.ullAvailPhys >= (24ULL << 30)) {
    pin_ple = true;
  }
#endif
  const bool explicit_pin = !GetEnv("ORT_QMOE_WIN_PIN_PLE").empty() || !GetQwen4Env("PIN_PLE").empty();
  if (automatic_pin) *automatic_pin = pin_ple && !explicit_pin;
  GetEnv("ORT_QMOE_WIN_PIN_PLE", pin_ple);
#else
  bool pin_ple = true;
  const bool explicit_pin = !GetQwen4Env("PIN_PLE").empty();
  if (automatic_pin) *automatic_pin = !explicit_pin;
#endif
  GetQwen4Env("PIN_PLE", pin_ple);
  if (device_ple) {
    // A device copy is resolved before the staged / pinned choice: it is never staged and has no staged fallback.
    if (explicit_pin && !pin_ple)
      throw std::runtime_error("qwen4_graph: ORT_QWEN4_DEVICE_PLE=1 cannot be combined with ORT_QWEN4_PIN_PLE=0");
    if (automatic_pin) *automatic_pin = false;
    return false;
  }
  return !pin_ple;
}

std::unique_ptr<Qwen4PleTable> Qwen4PleTable::Load(Qwen4Plane& plane, const std::filesystem::path& table_path,
                                                   const std::filesystem::path& root, int capacity, bool staged,
                                                   bool allow_staged_fallback) {
  try {
    return std::make_unique<Qwen4PleTable>(plane, table_path, root, capacity, staged);
  } catch (const PlePinError& error) {
    if (!allow_staged_fallback || staged || !plane.set_ple_host_params || !plane.unset_ple_host_params) throw;
    if (g_log.enabled && g_log.warning) {
      Log("warning") << error.what() << "; retrying with staged PLE reads." << std::endl;
    }
    return std::make_unique<Qwen4PleTable>(plane, table_path, root, capacity, true);
  }
}

void Qwen4EnsureMoEPackedFreeVram(int device_id, uint64_t required_free_bytes) {
  using FnEnsureFreeVram = int (*)(int, uint64_t);
  if (auto fn = reinterpret_cast<FnEnsureFreeVram>(Qwen4FindCudaEpSymbol("OrtCudaMoEPackedEnsureFreeVram"))) {
    static_cast<void>(fn(device_id, required_free_bytes));
  }
}

void Qwen4RestoreMoEPackedVram(int device_id, uint64_t keep_free_bytes) {
  using FnRestoreVram = int (*)(int, uint64_t);
  if (auto fn = reinterpret_cast<FnRestoreVram>(Qwen4FindCudaEpSymbol("OrtCudaMoEPackedRestoreVram"))) {
    static_cast<void>(fn(device_id, keep_free_bytes));
  }
}

namespace {

uint64_t CallQMoEVramFunction(const char* symbol, int device_id, uint64_t free_bytes) {
  using FnQMoEVram = int (*)(int, uint64_t, uint64_t*);
  uint64_t released = 0;
  // Best effort: an error means that the experts could not give enough, and the KV cache then takes what is free.
  if (auto fn = reinterpret_cast<FnQMoEVram>(Qwen4FindCudaEpSymbol(symbol))) {
    static_cast<void>(fn(device_id, free_bytes, &released));
  }
  return released;
}

}  // namespace

bool Qwen4CanReleaseQMoEVram() {
  return Qwen4FindCudaEpSymbol("OrtCudaMoeEnsureFreeVram") != nullptr &&
         Qwen4FindCudaEpSymbol("OrtCudaMoeRestoreVram") != nullptr;
}

uint64_t Qwen4EnsureQMoEFreeVram(int device_id, uint64_t required_free_bytes) {
  return CallQMoEVramFunction("OrtCudaMoeEnsureFreeVram", device_id, required_free_bytes);
}

uint64_t Qwen4RestoreQMoEVram(int device_id, uint64_t keep_free_bytes) {
  return CallQMoEVramFunction("OrtCudaMoeRestoreVram", device_id, keep_free_bytes);
}

PlaneElasticKvBuffer::PlaneElasticKvBuffer(Qwen4Plane& plane, int device_id, size_t num_planes,
                                           size_t capacity_positions, size_t row_bytes,
                                           size_t initial_positions, void* stream)
    : plane_{&plane},
      device_id_{device_id},
      logical_bytes_{num_planes * capacity_positions * row_bytes},
      num_planes_{num_planes},
      capacity_positions_{capacity_positions},
      row_bytes_{row_bytes},
      plane_stride_{capacity_positions * row_bytes} {
#if defined(QWEN4_GRAPH_NO_POSIX)
  (void)initial_positions;
  (void)stream;
  ThrowUnsupportedPlatform();
#else
  const auto& api = Qwen4CuVmmApi::Instance();
  gran_ = api.QueryGranularity(device_id);
  if (gran_ == 0 || logical_bytes_ == 0) {
    throw std::runtime_error("qwen4_graph: CUDA VMM granularity unavailable for PlaneElasticKvBuffer");
  }
  const size_t num_pages = (logical_bytes_ + gran_ - 1) / gran_;
  reserved_bytes_ = num_pages * gran_;
  unsigned long long dptr = 0;
  if (api.address_reserve(&dptr, reserved_bytes_, gran_, 0ULL, 0ULL) != 0 || dptr == 0) {
    throw std::runtime_error("qwen4_graph: cuMemAddressReserve failed for PlaneElasticKvBuffer");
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
#if !defined(QWEN4_GRAPH_NO_POSIX)
  if (ptr_ != nullptr) {
    const auto& api = Qwen4CuVmmApi::Instance();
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
#if !defined(QWEN4_GRAPH_NO_POSIX)
  if (!ptr_ || gran_ == 0) return;
  const size_t clamped = std::min(target_positions, capacity_positions_);
  if (clamped <= mapped_positions_) return;
  const auto& api = Qwen4CuVmmApi::Instance();
  Qwen4CuVmmAllocProp prop{};
  prop.type = 1;
  prop.location.type = 1;
  prop.location.id = device_id_;
  Qwen4CuVmmAccessDesc acc{};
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
      throw std::runtime_error("qwen4_graph: cuMemCreate failed expanding PlaneElasticKvBuffer");
    }
    const unsigned long long va = base + va_off;
    if (api.map(va, span_bytes, 0, h, 0ULL) != 0) {
      static_cast<void>(api.release(h));
      throw std::runtime_error("qwen4_graph: cuMemMap failed expanding PlaneElasticKvBuffer");
    }
    if (api.set_access(va, span_bytes, &acc, 1) != 0) {
      static_cast<void>(api.unmap(va, span_bytes));
      static_cast<void>(api.release(h));
      throw std::runtime_error("qwen4_graph: cuMemSetAccess failed expanding PlaneElasticKvBuffer");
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
#if !defined(QWEN4_GRAPH_NO_POSIX)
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
  const auto& api = Qwen4CuVmmApi::Instance();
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

void PlaneVmmTensor::MapPages(Qwen4Plane& plane, std::span<const PlaneVmmPageRequest> requests) {
  // One call per device and page size, in the order of the requests.
  for (size_t begin = 0; begin < requests.size();) {
    const int device = requests[begin].tensor->device_;
    const size_t page_bytes = requests[begin].tensor->granularity_;
    size_t end = begin;
    std::vector<void*> pages;
    for (; end < requests.size() && requests[end].tensor->device_ == device &&
           requests[end].tensor->granularity_ == page_bytes;
         ++end) {
      pages.push_back(requests[end].tensor->ptr_ + requests[end].page * page_bytes);
    }
    std::vector<uint64_t> handles(pages.size(), 0);
    auto keep = [&](size_t i) {
      PlaneVmmTensor& tensor = *requests[begin + i].tensor;
      tensor.page_handles_[requests[begin + i].page] = handles[i];
      tensor.mapped_bytes_ += page_bytes;
    };
    if (plane.vmm_map_pages) {
      plane.Check(plane.vmm_map_pages(pages.data(), static_cast<int>(pages.size()), page_bytes, device, handles.data()),
                  "cuMemCreate+cuMemMap(KV pages)");
      for (size_t i = 0; i < pages.size(); ++i) keep(i);
    } else {  // a plane library that predates vmm_map_pages
      for (size_t i = 0; i < pages.size(); ++i) {
        plane.Check(plane.vmm_map_page(pages[i], page_bytes, device, &handles[i]), "cuMemCreate+cuMemMap(KV page)");
        keep(i);
      }
    }
    begin = end;
  }
}

void PlaneVmmTensor::CollectMissingPages(std::span<const size_t> slot_watermarks,
                                         std::vector<PlaneVmmPageRequest>& requests) {
  if (!ptr_ || !plane_) return;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] == 0 && PageNeededForSlots(p, slot_watermarks)) requests.push_back({this, p});
  }
}

void PlaneVmmTensor::EnsureSlotTokenWatermarks(std::span<const size_t> slot_watermarks) {
  std::vector<PlaneVmmPageRequest> requests;
  CollectMissingPages(slot_watermarks, requests);
  if (!requests.empty()) MapPages(*plane_, requests);
}

void PlaneVmmTensor::EnsureTokenWatermark(size_t token_watermark) {
  if (!ptr_ || !plane_) return;
  std::vector<PlaneVmmPageRequest> requests;
  for (size_t p = 0; p < page_handles_.size(); ++p) {
    if (page_handles_[p] == 0 && PageNeededAtWatermark(p, token_watermark)) requests.push_back({this, p});
  }
  if (!requests.empty()) MapPages(*plane_, requests);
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

void PlaneVmmTensor::ClearSlotPositions(size_t slot, size_t positions, void* stream) {
  if (!ptr_ || !plane_ || positions == 0) return;
  ScopedPlaneDevice dev_guard{*plane_, device_, "cudaSetDevice(ClearSlotPositions)"};
  const size_t rows = std::min<size_t>(seq_capacity_, positions / seq_ratio_ + 2);
  const size_t slices = outer_slices_ / batch_slots_;
  for (size_t s = slot * slices; s < (slot + 1) * slices; ++s) {
    plane_->Check(plane_->device_memset(ptr_ + s * seq_capacity_ * inner_stride_bytes_, 0, rows * inner_stride_bytes_, stream),
                  "cudaMemsetAsync(VMM KV rows)");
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

PlaneHostBuffer::PlaneHostBuffer(Qwen4Plane& plane, size_t bytes) : plane_{&plane} {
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
Qwen4PleDescription ParseQwen4PleDescription(const std::filesystem::path& table_path) {
  std::ifstream in(table_path);
  if (!in) throw std::runtime_error("qwen4_graph: cannot open the PLE table " + table_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen4_ple_table 1" && line != "qwen38_ple_table 1")
    throw std::runtime_error("qwen4_graph: unsupported PLE table header: " + line);

  Qwen4PleDescription description;
  Qwen4PleParams& params = description.params;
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
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE n_heads line: " + line);
    } else if (key == "head_dim") {
      fields >> params.head_dim;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE head_dim line: " + line);
    } else if (key == "heads_per_ngram") {
      fields >> params.heads_per_ngram;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE heads_per_ngram line: " + line);
    } else if (key == "eos") {
      fields >> params.eos;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE eos line: " + line);
    } else if (key == "scale") {
      fields >> params.scale;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE scale line: " + line);
      // Refused below unless the format ignores the scale: the format line may come after this one.
      if ((params.scale == 0.0f || !std::isfinite(params.scale)) && unusable_scale_line.empty()) unusable_scale_line = line;
      has_scale = true;
    } else if (key == "format") {
      std::string name;
      std::string extra;
      if (!(fields >> name) || (fields >> extra))
        throw std::runtime_error("qwen4_graph: malformed PLE format line: " + line);
      if (has_format)
        throw std::runtime_error("qwen4_graph: the PLE table " + table_path.string() + " has more than one format line");
      if (!ParsePleFormatName(name, description.format))
        throw std::runtime_error("qwen4_graph: unknown PLE format '" + name + "' in " + table_path.string() +
                                 " (expected fp8, int8, iq4_nl or q8_0)");
      has_format = true;
    } else if (key == "mult") {
      for (long long& m : params.mult) fields >> m;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE mult line: " + line);
      has_mult = true;
    } else if (key == "vocab" || key == "offset") {
      if (params.n_heads <= 0 || params.n_heads > kMaxPleHeads)
        throw std::runtime_error("qwen4_graph: the PLE table must declare n_heads (1.." + std::to_string(kMaxPleHeads) +
                                 ") before " + key);
      long long* values = key == "vocab" ? params.vocab : params.offset;
      for (int h = 0; h < params.n_heads; ++h) fields >> values[h];
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed PLE " + key + " line: " + line);
      if (key == "vocab")
        has_vocab = true;
      else
        has_offset = true;
    } else if (key == "shard") {
      Qwen4PleDescription::Shard shard;
      fields >> shard.path >> shard.offset >> shard.rows;
      if (fields.fail() || shard.rows <= 0)
        throw std::runtime_error("qwen4_graph: malformed PLE shard line: " + line);
      const std::filesystem::path shard_path{shard.path};
      // has_root_path(), not is_absolute(): on Windows "/a.bin" and "C:a.bin" are not absolute but still leave the folder.
      if (shard_path.has_root_path() || shard.path.find("..") != std::string::npos)
        throw std::runtime_error(
            "qwen4_graph: a PLE shard path must be relative to the model folder and must not contain "
            "'..': " +
            shard.path);
      description.shards.push_back(std::move(shard));
    }
  }
  if (params.n_heads <= 0 || params.n_heads > kMaxPleHeads || params.head_dim <= 0 ||
      params.n_heads > kMaxPleLaunchElems / params.head_dim || params.heads_per_ngram < 0 ||
      params.heads_per_ngram > params.n_heads || !has_mult || !has_vocab || !has_offset || description.shards.empty() ||
      description.shards.size() > kMaxPleShards)
    throw std::runtime_error("qwen4_graph: malformed PLE table " + table_path.string());
  if (IsGgufPleFormat(description.format)) {
    // A GGUF block carries its own fp16 scale, so the scale line is optional and its value is ignored. Only the format line
    // selects these formats.
    if (params.head_dim % 32 != 0)
      throw std::runtime_error("qwen4_graph: the GGUF block-quantized PLE table " + table_path.string() +
                               " requires head_dim to be a multiple of 32");
    params.scale = 1.0f;
    const Qwen4PlanePleFormat plane_format =
        description.format == Qwen4PleFormat::kIq4Nl ? QWEN4_PLANE_PLE_FORMAT_IQ4_NL : QWEN4_PLANE_PLE_FORMAT_Q8_0;
    params.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(plane_format);
  } else {
    // FP8 and INT8 shards are dequantized with the scale, so a missing, zero or non-finite one would decode every PLE row to
    // zero or NaN without a diagnostic. Without a format line the sign of the scale selects the decoder (positive: FP8;
    // negative: INT8, the negative of the dequantization scale) whatever its value, as it always did, so that a description
    // that predates the format line keeps its meaning and only a format line selects a GGUF format; with a format line, the
    // sign has to agree with it.
    if (!unusable_scale_line.empty())
      throw std::runtime_error("qwen4_graph: malformed PLE scale line: " + unusable_scale_line);
    if (!has_scale)
      throw std::runtime_error("qwen4_graph: the PLE table " + table_path.string() +
                               " needs a finite, non-zero scale line (positive for FP8 shards, negative for INT8 shards)");
    if (!has_format) {
      description.format = params.scale > 0.0f ? Qwen4PleFormat::kFp8 : Qwen4PleFormat::kInt8;
    } else if (description.format == Qwen4PleFormat::kFp8 && params.scale < 0.0f) {
      throw std::runtime_error("qwen4_graph: the PLE table " + table_path.string() +
                               " declares format fp8 but its scale is negative, which marks INT8 shards");
    } else if (description.format == Qwen4PleFormat::kInt8 && params.scale > 0.0f) {
      throw std::runtime_error("qwen4_graph: the PLE table " + table_path.string() +
                               " declares format int8 but its scale is positive: the scale line of INT8 shards holds the "
                               "negative of their dequantization scale");
    }
    params.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_LEGACY);
  }
  long long total_rows = 0;
  for (const auto& shard : description.shards) {
    if (shard.rows <= 0 || shard.rows > std::numeric_limits<long long>::max() - total_rows)
      throw std::runtime_error("qwen4_graph: malformed PLE table " + table_path.string());
    total_rows += shard.rows;
  }
  for (int h = 0; h < params.n_heads; ++h) {
    if (params.vocab[h] <= 0 || params.offset[h] < 0 || params.vocab[h] > total_rows - params.offset[h])
      throw std::runtime_error("qwen4_graph: PLE head " + std::to_string(h) +
                               " vocab/offset out of shard row bounds in " + table_path.string());
  }
  params.n_shards = static_cast<int>(description.shards.size());
  return description;
}

void RequireQwen4PleTableSupported(const Qwen4Plane& plane, const Qwen4PleDescription& description,
                                   const std::filesystem::path& table_path) {
  // Every library decodes FP8 shards; one without the capability of another format would decode its shards as FP8.
  switch (description.format) {
    case Qwen4PleFormat::kFp8:
      break;
    case Qwen4PleFormat::kInt8:
      plane.RequireCapabilities(QWEN4_PLANE_CAP_INT8_PLE, "the INT8 PLE table " + table_path.string());
      break;
    case Qwen4PleFormat::kIq4Nl:
      plane.RequireCapabilities(QWEN4_PLANE_CAP_IQ4_NL_PLE, "the IQ4_NL PLE table " + table_path.string());
      break;
    case Qwen4PleFormat::kQ8_0:
      plane.RequireCapabilities(QWEN4_PLANE_CAP_Q8_0_PLE, "the Q8_0 PLE table " + table_path.string());
      break;
  }
}

uint64_t Qwen4PleShardRowBytes(const Qwen4PleDescription& description) {
  const int head_dim = description.params.head_dim;
  const uint64_t values = head_dim > 0 ? static_cast<uint64_t>(head_dim) : 0;
  switch (description.format) {
    case Qwen4PleFormat::kIq4Nl:
      return values / 32 * 18;
    case Qwen4PleFormat::kQ8_0:
      return values / 32 * 34;
    case Qwen4PleFormat::kFp8:
    case Qwen4PleFormat::kInt8:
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
    throw std::runtime_error(std::string("qwen4_graph: ") + what + " must be relative to the model folder and must not contain '..': " +
                             path);
}

#if !defined(QWEN4_GRAPH_NO_POSIX)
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
    throw std::runtime_error("qwen4_graph: cannot resolve the model folder " + root.string());
  }
  const std::filesystem::path full = root / shard_rel_path;
  const std::filesystem::path canonical_shard = std::filesystem::canonical(full, ec);
  if (ec || canonical_shard.empty()) {
    throw std::runtime_error("qwen4_graph: cannot open the PLE shard file " + full.string());
  }
  if (!IsCanonicalPathWithinRoot(canonical_shard, canonical_root)) {
    throw std::runtime_error("qwen4_graph: PLE shard path resolves outside the model folder: " + full.string());
  }
  return canonical_shard;
}
#endif

}  // namespace

Qwen4WeightPoolManifest ParseQwen4WeightPoolManifest(const std::filesystem::path& manifest_path) {
  std::ifstream in(manifest_path);
  if (!in) throw std::runtime_error("qwen4_graph: cannot open the weight pool manifest " + manifest_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen4_weights_pool 1" && line != "qwen38_weights_pool 1")
    throw std::runtime_error("qwen4_graph: unsupported weight pool manifest header: " + line);
  Qwen4WeightPoolManifest manifest;
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    fields >> key;
    if (key == "pool" || key == "host_pool") {
      size_t id, rank;
      Qwen4WeightPoolManifest::Entry entry;
      if (key == "host_pool") {
        entry.placement = "host_mapped";
        entry.host_mapped = true;
      }
      fields >> id >> entry.dtype >> entry.offset >> entry.length >> rank;
      if (fields.fail() || rank > 8) throw std::runtime_error("qwen4_graph: malformed weight pool line: " + line);
      entry.shape.resize(rank);
      for (auto& d : entry.shape) fields >> d;
      fields >> entry.file;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed weight pool line: " + line);
      std::string placement;
      if (fields >> placement) {
        if (placement != "device" && placement != "cpu" && placement != "host_mapped") {
          throw std::runtime_error("qwen4_graph: invalid weight pool placement '" + placement + "' in line: " + line);
        }
        entry.placement = std::move(placement);
        entry.host_mapped = (entry.placement == "host_mapped");
      }
      if (id != manifest.entries.size()) throw std::runtime_error("qwen4_graph: weight pool ids must be consecutive");
      RequireInsideModelFolder(entry.file, "a weight pool file");
      manifest.entries.push_back(std::move(entry));
    } else if (key == "session") {
      std::string label, name;
      int id = -1;
      fields >> label >> name >> id;
      if (fields.fail() || id < 0 || static_cast<size_t>(id) >= manifest.entries.size())
        throw std::runtime_error("qwen4_graph: weight pool session entry references an unknown pool id: " + line);
      manifest.sessions[label].emplace_back(name, id);
    }
  }
  return manifest;
}

Qwen4QsaConstantsDescription ParseQwen4QsaConstantsIndex(const std::filesystem::path& index_path) {
  std::ifstream in(index_path);
  if (!in) throw std::runtime_error("qwen4_graph: cannot open the QSA constants index " + index_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen4_qsa_consts 1" && line != "qwen38_qsa_consts 1")
    throw std::runtime_error("qwen4_graph: unsupported QSA constants header: " + line);
  Qwen4QsaConstantsDescription description;
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    if (!(fields >> key)) continue;
    if (key == "file") {
      fields >> description.file;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed QSA constants file line: " + line);
    } else if (key == "epsilon") {
      fields >> description.epsilon;
      if (fields.fail() || !(description.epsilon > 0.0f) || !std::isfinite(description.epsilon))
        throw std::runtime_error("qwen4_graph: malformed QSA constants epsilon line: " + line);
    } else if (key == "width") {
      fields >> description.width;
      if (fields.fail() || description.width <= 0)
        throw std::runtime_error("qwen4_graph: malformed QSA constants width line: " + line);
    } else if (key == "tensor") {
      Qwen4QsaConstantsDescription::Item item;
      fields >> item.set >> item.name >> item.offset >> item.bytes;
      if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed QSA constants line: " + line);
      description.items.push_back(std::move(item));
    }
  }
  RequireInsideModelFolder(description.file, "the QSA constants file");
  if (!(description.epsilon > 0.0f) || !std::isfinite(description.epsilon) || description.width <= 0)
    throw std::runtime_error("qwen4_graph: incomplete QSA constants index " + index_path.string());
  return description;
}

Qwen4TreeQsaConstantsDescription ParseQwen4TreeQsaConstantsIndex(const std::filesystem::path& index_path,
                                                                 size_t positions) {
  std::ifstream in(index_path);
  if (!in) throw std::runtime_error("qwen4_graph: tree verification needs " + index_path.string());
  std::string line;
  GetTextLine(in, line);
  if (line != "qwen4_tree_qsa_consts 1")
    throw std::runtime_error("qwen4_graph: unsupported tree QSA constants header: " + line);
  Qwen4TreeQsaConstantsDescription description;
  while (GetTextLine(in, line)) {
    std::istringstream fields(line);
    std::string key;
    if (!(fields >> key)) continue;
    if (key == "file") {
      fields >> description.file;
    } else if (key == "epsilon") {
      fields >> description.epsilon;
    } else if (key == "width") {
      fields >> description.width;
    } else if (key == "rows") {
      fields >> description.rows;
    } else if (key == "cos") {
      fields >> description.cos_offset;
    } else if (key == "sin") {
      fields >> description.sin_offset;
    } else if (key == "knorm") {
      int layer = 0;
      size_t offset = 0;
      fields >> layer >> offset;
      description.knorm_offsets[layer] = offset;
    }
    if (fields.fail()) throw std::runtime_error("qwen4_graph: malformed tree QSA constants line: " + line);
  }
  RequireInsideModelFolder(description.file, "the tree QSA constants file");
  if (!(description.epsilon > 0.0f) || !std::isfinite(description.epsilon) || description.width <= 0 ||
      description.width > 128 || description.width % 2 != 0 || description.rows == 0 || description.knorm_offsets.empty())
    throw std::runtime_error("qwen4_graph: incomplete tree QSA constants index " + index_path.string());
  // Block k covers the positions from 4k on and rotates with the row of its first one.
  constexpr size_t kBlock = 4;
  const size_t required_rows = positions < kBlock ? 0 : (positions / kBlock - 1) * kBlock + 1;
  if (description.rows < required_rows)
    throw std::runtime_error("qwen4_graph: the tree QSA rotary tables have " + std::to_string(description.rows) +
                             " rows, but a context of " + std::to_string(positions) + " tokens needs " +
                             std::to_string(required_rows));
  return description;
}

Qwen4TreeRowsDesc Qwen4TreeKvRows(const std::string& name, void* base, const std::vector<int64_t>& shape,
                                  size_t element_bytes) {
  Qwen4TreeRowsDesc rows{};
  if (shape.size() == 4) {
    rows.base = base;
    rows.row_stride = rows.row_bytes = static_cast<uint64_t>(shape[3]) * element_bytes;
    rows.set_count = static_cast<uint64_t>(shape[1]);
    rows.set_stride = static_cast<uint64_t>(shape[2]) * rows.row_stride;
    rows.positional = 1;
  }
  // The kernel launches four row sets per descriptor and copies whole 32-bit words.
  if (rows.set_count == 0 || rows.set_count > 4 || rows.row_bytes == 0 || rows.row_bytes % 4 != 0)
    throw std::runtime_error("qwen4_graph: tree verification cannot move the rows of KV cache " + name + " (" +
                             std::to_string(rows.set_count) + " sets of " + std::to_string(rows.row_bytes) +
                             "-byte rows)");
  return rows;
}

#if defined(QWEN4_GRAPH_NO_POSIX)

Qwen4FileMapping::Qwen4FileMapping(Qwen4Plane& plane, const std::filesystem::path&, bool) : plane_{plane} {
  ThrowUnsupportedPlatform();
}
Qwen4FileMapping::~Qwen4FileMapping() = default;
void Qwen4FileMapping::PrepareNumaRange(size_t, size_t) { ThrowUnsupportedPlatform(); }

Qwen4PleTable::Qwen4PleTable(Qwen4Plane& plane, const std::filesystem::path&, const std::filesystem::path&, int, bool)
    : plane_{plane} {
  ThrowUnsupportedPlatform();
}
Qwen4PleTable::~Qwen4PleTable() = default;

#elif defined(_WIN32)

Qwen4FileMapping::Qwen4FileMapping(Qwen4Plane& plane, const std::filesystem::path& full_path,
                                   bool register_cuda_mapped)
    : plane_{plane}, path_{full_path} {
  HANDLE hFile = CreateFileW(full_path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hFile == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("qwen4_graph: cannot open weight pool file " + full_path.string());
  }
  LARGE_INTEGER file_size{};
  if (!GetFileSizeEx(hFile, &file_size) || file_size.QuadPart <= 0) {
    CloseHandle(hFile);
    throw std::runtime_error("qwen4_graph: empty or invalid weight pool file " + full_path.string());
  }
  length_ = static_cast<size_t>(file_size.QuadPart);
  HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hMap) {
    CloseHandle(hFile);
    throw std::runtime_error("qwen4_graph: CreateFileMappingW failed for " + full_path.string());
  }
  void* base = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
  if (!base) {
    CloseHandle(hMap);
    CloseHandle(hFile);
    throw std::runtime_error("qwen4_graph: MapViewOfFile failed for " + full_path.string());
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
        throw std::runtime_error("qwen4_graph: failed to read weight pool file into VirtualAlloc buffer: " +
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

void Qwen4FileMapping::PrepareNumaRange(size_t offset, size_t bytes) {
  if (offset > length_ || bytes > length_ - offset)
    throw std::runtime_error("qwen4_graph: NUMA range exceeds weight file");
}

Qwen4FileMapping::~Qwen4FileMapping() {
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

Qwen4PleTable::Qwen4PleTable(Qwen4Plane& plane, const std::filesystem::path& table_path,
                             const std::filesystem::path& root, int capacity, bool staged)
    : plane_{plane} {
  if (GetQwen4Env("DEVICE_PLE") == "1")
    throw std::runtime_error("qwen4_graph: ORT_QWEN4_DEVICE_PLE=1 is not supported by the Windows PLE loader");
  Qwen4PleDescription description = ParseQwen4PleDescription(table_path);
  RequireQwen4PleTableSupported(plane, description, table_path);
  params = description.params;
  params.capacity = capacity;
  const auto start = std::chrono::steady_clock::now();
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  const size_t page = si.dwAllocationGranularity ? static_cast<size_t>(si.dwAllocationGranularity) : 65536u;
  const bool pin_ple = !staged;
  // The description's pad_ holds the format of the shards; a table that is not pinned is staged as well.
  if (!pin_ple) params.pad_ |= QWEN4_PLANE_PLE_STAGED;
  const uint64_t row_bytes = Qwen4PleShardRowBytes(description);
  long long first_row = 0;
  bool ple_random_access = false;
  GetQwen4Env("PLE_RANDOM_ACCESS", ple_random_access);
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
        throw std::runtime_error("qwen4_graph: PLE shard byte size overflows for " + full.string());
      }
      const size_t bytes = static_cast<size_t>(rows_u64 * row_bytes);
      if (!pin_ple) {
        const std::wstring key = full.wstring();
        auto it = shared_views.find(key);
        if (it != shared_views.end()) {
          if (shard.offset > it->second.file_size || static_cast<uint64_t>(bytes) > it->second.file_size - shard.offset) {
            throw std::runtime_error("qwen4_graph: PLE shard range exceeds file size for " + full.string());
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
        throw std::runtime_error("qwen4_graph: cannot open the PLE shard file " + full.string());
      }
      LARGE_INTEGER st_size{};
      if (!GetFileSizeEx(hFile, &st_size) || st_size.QuadPart <= 0) {
        CloseHandle(hFile);
        throw std::runtime_error("qwen4_graph: cannot stat the PLE shard file " + full.string());
      }
      const uint64_t file_size = static_cast<uint64_t>(st_size.QuadPart);
      if (shard.offset > file_size || static_cast<uint64_t>(bytes) > file_size - shard.offset) {
        CloseHandle(hFile);
        throw std::runtime_error("qwen4_graph: PLE shard range exceeds file size for " + full.string());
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
        throw std::runtime_error("qwen4_graph: PLE shard mapped length overflows for " + full.string());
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
      int mapped_registration_error = 0;
      if (base) {
        auto* rows = static_cast<unsigned char*>(base) + delta;
        mapped_registration_error = plane.host_register(rows, bytes, 2 | 8);
        if (mapped_registration_error == 0) {
          mappings_.push_back(Mapping{base, map_len, rows, hFile, hMap, false});
          void* dev_rows = nullptr;
          if (const int error = plane.host_get_device_pointer(&dev_rows, rows, 0); error != 0)
            throw PlePinError("cudaHostGetDevicePointer(PLE shard): " + std::string(plane.error_string(error)));
          params.shard_ptr[i] = static_cast<const unsigned char*>(dev_rows);
          first_row += shard.rows;
          params.shard_end[i] = first_row;
          continue;
        }
        UnmapViewOfFile(base);
      }
      if (hMap) CloseHandle(hMap);
      void* vbuf = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
      if (!vbuf) {
        CloseHandle(hFile);
        if (mapped_registration_error != 0)
          throw PlePinError("cudaHostRegister(mapped PLE shard): " + std::string(plane.error_string(mapped_registration_error)) +
                            "; VirtualAlloc fallback failed for " + full.string());
        throw std::runtime_error("qwen4_graph: could not allocate a PLE shard buffer for " + full.string());
      }
      if (!ReadExactWin32(hFile, shard.offset, vbuf, bytes)) {
        VirtualFree(vbuf, 0, MEM_RELEASE);
        CloseHandle(hFile);
        throw std::runtime_error("qwen4_graph: failed to read PLE shard into VirtualAlloc buffer: " + full.string());
      }
      CloseHandle(hFile);
      mappings_.push_back(Mapping{vbuf, bytes, nullptr, nullptr, nullptr, true});
      if (pin_ple) {
        if (const int error = plane.host_register(vbuf, bytes, 2); error != 0)
          throw PlePinError("cudaHostRegister(PLE shard): " + std::string(plane.error_string(error)));
        mappings_.back().registered = vbuf;
        void* dev_vbuf = nullptr;
        if (const int error = plane.host_get_device_pointer(&dev_vbuf, vbuf, 0); error != 0)
          throw PlePinError("cudaHostGetDevicePointer(PLE shard): " + std::string(plane.error_string(error)));
        params.shard_ptr[i] = static_cast<const unsigned char*>(dev_vbuf);
      } else {
        params.shard_ptr[i] = static_cast<const unsigned char*>(vbuf);
      }
      first_row += shard.rows;
      params.shard_end[i] = first_row;
    }
  } catch (...) {
    if (const int error = ReleaseMappings(); error != 0) {
      plane_.Check(error, "cudaHostUnregister(PLE shard) during load rollback");
    }
    throw;
  }
  if (plane.set_ple_host_params) plane.set_ple_host_params(&params);
  register_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

#else

Qwen4FileMapping::Qwen4FileMapping(Qwen4Plane& plane, const std::filesystem::path& full_path,
                                   bool register_cuda_mapped)
    : plane_{plane}, path_{full_path} {
  const int fd = open(full_path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("qwen4_graph: cannot open weight pool file " + full_path.string());
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    close(fd);
    throw std::runtime_error("qwen4_graph: empty or invalid weight pool file " + full_path.string());
  }
  length_ = static_cast<size_t>(st.st_size);
  void* base = mmap(nullptr, length_, PROT_READ, MAP_SHARED, fd, 0);
  if (base == MAP_FAILED) {
    close(fd);
    throw std::runtime_error("qwen4_graph: mmap failed for " + full_path.string());
  }
  base_ = base;
  if (register_cuda_mapped) {
    try {
      PrepareNumaRange(0, length_);
      int reg_err = plane_.host_register(base_, length_, 2 | 8);
      if (reg_err == 1 || reg_err == 801) {
        // On drivers where cudaDevAttrHostRegisterReadOnlySupported == 0 (e.g. cuda-open 580), registering a
        // PROT_READ MAP_SHARED mapping fails with cudaErrorNotSupported (801) and retrying without ReadOnly fails
        // with cudaErrorInvalidValue (1). Remapping MAP_PRIVATE with PROT_READ|PROT_WRITE lets cudaHostRegisterMapped
        // succeed without modifying the underlying file.
        if (g_log.enabled && g_log.warning) {
          Log("warning") << "cudaHostRegister(read-only " << full_path.filename().string() << ", " << length_
                         << " bytes) failed (" << plane_.error_string(reg_err)
                         << "); retrying with a writable MAP_PRIVATE mapping." << std::endl;
        }
        void* rw_base = mmap(nullptr, length_, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (rw_base != MAP_FAILED) {
          munmap(base_, length_);
          base_ = rw_base;
          // Materialize copy-on-write private pages before PrepareNumaRange so NUMA migration/diagnostics apply to
          // the actual pages that cudaHostRegister will pin.
          const size_t page_sz = static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096L));
          auto* rw_bytes = static_cast<volatile unsigned char*>(base_);
          for (size_t off = 0; off < length_; off += page_sz) {
            rw_bytes[off] = rw_bytes[off];
          }
          PrepareNumaRange(0, length_);
          reg_err = plane_.host_register(base_, length_, 2);
        }
      }
      plane_.Check(reg_err, "cudaHostRegister(weight pool file)");
      registered_ = base_;
      plane_.Check(plane_.host_get_device_pointer(&dev_ptr_, base_, 0), "cudaHostGetDevicePointer(weight pool file)");
    } catch (...) {
      close(fd);
      if (registered_) plane_.host_unregister(registered_);
      munmap(base_, length_);
      base_ = nullptr;
      length_ = 0;
      registered_ = nullptr;
      dev_ptr_ = nullptr;
      throw;
    }
  }
  close(fd);
}

void Qwen4FileMapping::PrepareNumaRange(size_t offset, size_t bytes) {
  if (offset > length_ || bytes > length_ - offset)
    throw std::runtime_error("qwen4_graph: NUMA range exceeds weight file");
  const bool interleave = qwen4_numa::Enabled("ORT_QMOE_NUMA_INTERLEAVE", true);
  // ORT_QMOE_NUMA_DIAGNOSTICS=1 also reports a placement that went well. Reports go through the GenAI logger, so they
  // appear only when the host enabled logging and follow the destination it chose (SetLogCallback or a log file).
  const bool diagnostics = qwen4_numa::Enabled("ORT_QMOE_NUMA_DIAGNOSTICS", false);
  if ((!interleave && !diagnostics) || bytes == 0 || registered_) return;
  const auto report = qwen4_numa::PrepareFileRange(data() + offset, bytes, offset, interleave,
                                                   qwen4_numa::Enabled("ORT_QMOE_NUMA_MIGRATE", true));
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
    throw std::runtime_error("qwen4_graph: failed to restore the loader thread NUMA policy (errno " +
                             std::to_string(report.restore_error) + ")");
}

Qwen4FileMapping::~Qwen4FileMapping() {
  if (registered_) plane_.host_unregister(registered_);
  if (base_) munmap(base_, length_);
}

Qwen4PleTable::Qwen4PleTable(Qwen4Plane& plane, const std::filesystem::path& table_path,
                             const std::filesystem::path& root, int capacity, bool staged)
    : plane_{plane} {
  Qwen4PleDescription description = ParseQwen4PleDescription(table_path);
  RequireQwen4PleTableSupported(plane, description, table_path);
  params = description.params;
  params.capacity = capacity;
  const auto start = std::chrono::steady_clock::now();
  const long page = sysconf(_SC_PAGESIZE);
  const size_t page_sz = page > 0 ? static_cast<size_t>(page) : size_t{4096};
  const uint64_t row_bytes = Qwen4PleShardRowBytes(description);
  const bool pin_ple = !staged;
  // ORT_QWEN4_DEVICE_PLE=1 places the shards in VRAM; Qwen4PleTableIsStaged never stages such a table.
  const bool device_ple = GetQwen4Env("DEVICE_PLE") == "1";
  if (device_ple && staged)
    throw std::runtime_error("qwen4_graph: ORT_QWEN4_DEVICE_PLE=1 cannot be combined with a staged PLE table");
  if (!pin_ple) params.pad_ |= QWEN4_PLANE_PLE_STAGED;
  long long first_row = 0;
  bool pin_copies = false;  // the driver refused the read-only mapping: every shard is pinned as a private copy
  try {
    for (size_t i = 0; i < description.shards.size(); ++i) {
      const auto& shard = description.shards[i];
      const std::filesystem::path full = ResolvePleShardPathWithinRoot(root, shard.path);
      const int fd = open(full.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("qwen4_graph: cannot open the PLE shard file " + full.string());
      struct stat st{};
      if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        throw std::runtime_error("qwen4_graph: cannot stat the PLE shard file " + full.string());
      }
      const uint64_t file_size = static_cast<uint64_t>(st.st_size);
      const uint64_t rows_u64 = static_cast<uint64_t>(shard.rows);
      if (row_bytes == 0 || rows_u64 > std::numeric_limits<size_t>::max() / row_bytes) {
        close(fd);
        throw std::runtime_error("qwen4_graph: PLE shard byte size overflows for " + full.string());
      }
      const size_t bytes = static_cast<size_t>(rows_u64 * row_bytes);
      if (shard.offset > file_size || static_cast<uint64_t>(bytes) > file_size - shard.offset) {
        close(fd);
        throw std::runtime_error("qwen4_graph: PLE shard range exceeds file size for " + full.string());
      }
      const size_t aligned = static_cast<size_t>(shard.offset / page_sz * page_sz);
      const size_t delta = static_cast<size_t>(shard.offset) - aligned;
      if (bytes > std::numeric_limits<size_t>::max() - delta) {
        close(fd);
        throw std::runtime_error("qwen4_graph: PLE shard mapped length overflows for " + full.string());
      }
      const size_t map_len = bytes + delta;
      void* base = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(aligned));
      close(fd);
      if (base == MAP_FAILED) throw std::runtime_error("qwen4_graph: mmap failed for " + full.string());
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
      if (device_ple) {
        // A device copy of the shard: the gather kernel reads VRAM.
        void* device_rows = nullptr;
        if (const int error = plane.device_alloc(&device_rows, bytes); error != 0)
          throw std::runtime_error("qwen4_graph: cudaMalloc(PLE shard): " + std::string(plane.error_string(error)));
        device_shards_.push_back(device_rows);
        if (const int error = plane.memcpy_h2d(device_rows, rows, bytes, nullptr); error != 0)
          throw std::runtime_error("qwen4_graph: copy of the PLE shard: " + std::string(plane.error_string(error)));
        if (const int error = plane.stream_sync(nullptr); error != 0)
          throw std::runtime_error("qwen4_graph: copy of the PLE shard: " + std::string(plane.error_string(error)));
        params.shard_ptr[i] = static_cast<const unsigned char*>(device_rows);
        first_row += shard.rows;
        params.shard_end[i] = first_row;
        continue;
      }
      // cudaHostRegisterMapped | cudaHostRegisterReadOnly: the gather kernel reads the table zero-copy over PCIe.
      unsigned char* pinned = rows;
      int error = pin_copies ? 801 : plane.host_register(rows, bytes, 2 | 8);
      if (error == 1 || error == 801) {
        // The driver limitation Qwen4FileMapping works around (e.g. the Linux open kernel modules 580): a read-only
        // registration is cudaErrorNotSupported (801) and a writable pin of the read-only mapping cudaErrorInvalidValue
        // (1). Pin a writable MAP_PRIVATE mapping of the shard instead: its copy-on-write pages become private copies
        // (the same host memory as pinning the file's pages) and the file is not modified.
        if (!pin_copies && g_log.enabled && g_log.warning) {
          Log("warning") << "qwen4_graph: cudaHostRegister of the read-only PLE mapping failed ("
                         << plane.error_string(error) << "); pinning private copies of the shards instead" << std::endl;
        }
        pin_copies = true;
        const int rw_fd = open(full.c_str(), O_RDONLY);
        if (rw_fd < 0) throw std::runtime_error("qwen4_graph: cannot reopen the PLE shard file " + full.string());
        void* rw_base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE, rw_fd, static_cast<off_t>(aligned));
        close(rw_fd);
        if (rw_base == MAP_FAILED) throw PlePinError("qwen4_graph: private mapping of the PLE shard failed");
        munmap(base, map_len);
        mappings_.back() = Mapping{rw_base, map_len, nullptr};
        // The write pin breaks copy-on-write: the driver pins private copies of the pages.
        pinned = static_cast<unsigned char*>(rw_base) + delta;
        error = plane.host_register(pinned, bytes, 2);
      }
      if (error != 0) throw PlePinError("cudaHostRegister(PLE shard): " + std::string(plane.error_string(error)));
      mappings_.back().registered = pinned;
      void* dev_rows = nullptr;
      if (const int error_ptr = plane.host_get_device_pointer(&dev_rows, pinned, 0); error_ptr != 0)
        throw PlePinError("cudaHostGetDevicePointer(PLE shard): " + std::string(plane.error_string(error_ptr)));
      params.shard_ptr[i] = static_cast<const unsigned char*>(dev_rows);
      first_row += shard.rows;
      params.shard_end[i] = first_row;
    }
    pinned_copy = pin_copies;
    device_copy = device_ple;
  } catch (...) {
    if (const int error = ReleaseMappings(); error != 0) {
      plane_.Check(error, "cudaHostUnregister(PLE shard) during load rollback");
    }
    throw;
  }
  if (plane.set_ple_host_params) plane.set_ple_host_params(&params);
  register_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

#endif

#if !defined(QWEN4_GRAPH_NO_POSIX)
int Qwen4PleTable::ReleaseMappings() noexcept {
  int first_error = 0;
  for (void* device_rows : device_shards_) {
    const int error = plane_.device_free(device_rows);
    if (first_error == 0) first_error = error;
  }
  device_shards_.clear();
  for (const auto& mapping : mappings_) {
    const int error = mapping.registered ? plane_.host_unregister(mapping.registered) : 0;
    if (first_error == 0) first_error = error;
    // A view whose CUDA registration could not be removed must remain mapped.
    if (error == 0 && mapping.base) {
#if defined(_WIN32)
      if (mapping.virtual_alloc) {
        VirtualFree(mapping.base, 0, MEM_RELEASE);
      } else {
        UnmapViewOfFile(mapping.base);
      }
#else
      munmap(mapping.base, mapping.length);
#endif
    }
#if defined(_WIN32)
    if (mapping.map_handle) CloseHandle(static_cast<HANDLE>(mapping.map_handle));
    if (mapping.file_handle) CloseHandle(static_cast<HANDLE>(mapping.file_handle));
#endif
  }
  mappings_.clear();
  return first_error;
}

Qwen4PleTable::~Qwen4PleTable() {
  if (plane_.unset_ple_host_params) plane_.unset_ple_host_params(&params);
  if (const int error = ReleaseMappings(); error != 0 && g_log.enabled && g_log.warning) {
    Log("warning") << "cudaHostUnregister(PLE shard) during destruction: "
                   << plane_.error_string(error) << "; leaving the registered view mapped." << std::endl;
  }
}
#endif

}  // namespace Generators
