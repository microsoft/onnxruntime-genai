// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "generators.h"
#include "token_outputs.h"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include "config_utils.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/postprocessing/asr_post_processor.h"
#include "models/preprocessing/streaming_processor.h"
#include "models/nemotron_speech.h"
#include "models/nemotron_bolt.h"
#include "models/parakeet.h"
#include "sequences.h"
#include "models/env_utils.h"
#include "models/model.h"
#include "models/model_type.h"
#include "models/decoder_only.h"
#include "models/io/kv_cache.h"
#include "models/io/position_inputs.h"
#include "decoding/decoding_strategy.h"
#include "decoding/standard_decoding_strategy.h"
#include "decoding/n_gram_decoding_strategy.h"
#include "ep/webgpu/interface.h"
#include "constrained_logits_processor.h"
#include "search.h"
#include "tracing.h"
#include "ep/cpu/interface.h"
#include "ep/cuda/interface.h"
#include "ep/dml/interface.h"
#include "ep/qnn/interface.h"
#include "ep/webgpu/interface.h"
#include "ep/openvino/interface.h"
#include "ep/ryzenai/interface.h"
#include "ep/vitisai/interface.h"
#include "ep/amdgpu/interface.h"
#include "ep/amdgpu/session_options.h"
#include "engine/engine.h"
#include "cuda_vmm_paged_tensor.h"

#if defined(_WIN32)
EXTERN_C IMAGE_DOS_HEADER __ImageBase;

std::string CurrentModulePath() {
  char path[MAX_PATH];
  GetModuleFileNameA((HINSTANCE)&__ImageBase, path, _countof(path));

  char absolute_path[MAX_PATH];
  char* name;
  GetFullPathNameA(path, _countof(path), absolute_path, &name);

  auto idx = std::distance(absolute_path, name);
  auto out_path = std::string(absolute_path);
  out_path.resize(idx);

  return out_path;
}

#include "dll_load_error.h"
#endif

void ThrowErrorIfSessionTerminated(bool is_session_terminated) {
  if (is_session_terminated)
    throw std::runtime_error("Session in Terminated state, exiting!");
}

namespace Generators {

static bool _ = (Ort::InitApi(), false);

bool SupportsContinuousDecoding(DeviceType device_type) noexcept {
  // Some models fall back to CPU attention, where continuation is valid because their KV cache is
  // also on CPU. Other listed providers preserve appendable KV state across generation turns.
  constexpr std::array<DeviceType, 8> supported_devices{
      DeviceType::CPU,
      DeviceType::CUDA,
      DeviceType::WEBGPU,
      DeviceType::OpenVINO,
      DeviceType::NvTensorRtRtx,
      DeviceType::RyzenAI,
      DeviceType::AMDGPU,
      DeviceType::VitisAI};
  return std::find(supported_devices.begin(), supported_devices.end(), device_type) !=
         supported_devices.end();
}

static OrtLoggingLevel GetDefaultOrtLoggingLevel() {
  bool ort_verbose_logging = false;
  GetEnv("ORTGENAI_ORT_VERBOSE_LOGGING", ort_verbose_logging);
  return ort_verbose_logging ? OrtLoggingLevel::ORT_LOGGING_LEVEL_VERBOSE : OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR;
}

OrtGlobals::OrtGlobals()
    : env_{OrtEnv::Create(GetDefaultOrtLoggingLevel())} {
  const char* keys[] = {"max_mem", "arena_extend_strategy", "initial_chunk_size_bytes", "max_dead_bytes_per_chunk"};
  const size_t values[] = {static_cast<size_t>(0), static_cast<size_t>(-1), static_cast<size_t>(-1), static_cast<size_t>(-1)};
  auto arena_config = OrtArenaCfg::Create(keys, values, 4);
  Ort::Allocator& allocator_cpu{Ort::Allocator::GetWithDefaultOptions()};
  env_->CreateAndRegisterAllocator(allocator_cpu.GetInfo(), *arena_config);

  // Init the CPU device (special case because it always exists, and its allocator is special).
  GetDeviceInterface(DeviceType::CPU)->InitOrt(*Ort::api, allocator_cpu);
}

// The single genai global. Lazily (re)created by GetOrtGlobals() and reset by Shutdown(), so that
// genai can be torn down and re-initialized in-process (e.g. a host recreating its wrapper).
static std::unique_ptr<OrtGlobals> g_ort_globals;
// Guards lazy (re)creation and teardown of g_ort_globals so concurrent first-use (or first-use
// after a shutdown) cannot double-construct the globals, and a concurrent Shutdown() cannot race
// creation. Re-init after shutdown must remain possible, so this is a plain mutex rather than
// std::call_once (which is process-once).
static std::mutex g_ort_globals_mutex;
// Set by the process-exit EnsureShutdown destructor to prevent GetOrtGlobals() from resurrecting
// the globals during static destruction.
static bool g_process_exiting = false;

// Ensure Shutdown() has been called before process exit
struct EnsureShutdown {
  ~EnsureShutdown() {
    // Set the process-exit flag under the mutex so GetOrtGlobals() (which reads it under the same
    // lock) can never race with this write. Capture whether teardown is needed while holding the
    // lock, then call Shutdown() outside it -- Shutdown() re-acquires the mutex, so holding it here
    // would self-deadlock (the mutex is non-recursive).
    bool needs_shutdown = false;
    {
      std::scoped_lock lock{g_ort_globals_mutex};
      g_process_exiting = true;
      needs_shutdown = static_cast<bool>(g_ort_globals);
    }

    if (needs_shutdown)
      Shutdown();
  }
};

std::unique_ptr<OrtGlobals>& GetOrtGlobals() {
  // The final Shutdown clears these registries, so construct them before registering its exit handler.
  ElasticKvMoeCoordinator::InitializeRegistries();
  // Registered once; its destructor runs at process exit (before g_ort_globals is destroyed) and
  // performs the final Shutdown().
  static EnsureShutdown ensure_shutdown;
  // The OrtGlobals constructor does not re-enter GetOrtGlobals() (it bootstraps the CPU interface
  // via the OrtGlobals member accessor), so acquiring this lock here cannot deadlock. The lock is
  // released before the returned reference is dereferenced by callers, so it does not nest with
  // device_interfaces_mutex_.
  std::scoped_lock lock{g_ort_globals_mutex};
  if (!g_ort_globals && !g_process_exiting)
    g_ort_globals = std::make_unique<OrtGlobals>();

  return g_ort_globals;
}

// Used by Shutdown() to display the counts and types of any leaked objects.
// Leak reporting is gated to debug builds or when logging is enabled, since
// consuming applications often cannot guarantee model teardown before process
// exit, and there is little they can do in response at that point.
static bool ShouldReportLeaks() {
#if !defined(NDEBUG)
  return true;
#else
  return g_log.enabled;
#endif
}

template <typename... Types>
bool LeakTypeList<Types...>::Dump() {
  const bool report = ShouldReportLeaks();
  bool any_leaked = false;
  ((LeakChecked<Types>::Count() != 0
        ? (any_leaked = true,
           report ? (std::cerr << "OGA Error: " << LeakChecked<Types>::Count() << " instances of " << typeid(Types).name() << " were leaked." << std::endl, 0) : 0)
        : 0),
   ...);
  return any_leaked && report;
}

void Shutdown() {
  if (LeakTypes::Dump()) {
    std::cerr << "    Please see the documentation for the API being used to ensure proper cleanup." << std::endl;
  }

  // Reset g_ort_globals directly (rather than through GetOrtGlobals(), which would lazily construct
  // the globals just to immediately tear them down). If genai was never initialized there is nothing
  // to do. ~OrtGlobals clears the graph session cache and the device allocators, tears down the
  // device interfaces (including the RyzenAI EP shutdown), unloads the genai add-on libraries, and
  // finally releases the OrtEnv. All of that runs on both the runtime and the process-exit path; the
  // only difference at process exit is that the OrtEnv itself is leaked rather than destroyed, for
  // the reason described below.
  std::scoped_lock lock{g_ort_globals_mutex};

  if (g_ort_globals && g_process_exiting) {
    // At process exit (the EnsureShutdown static destructor sets g_process_exiting under this lock),
    // destroying the OrtEnv is unsafe: releasing it from within __cxa_finalize drives ORT's
    // Environment/LoggingManager destructor to lock a mutex whose backing static may already be
    // finalized, which throws "mutex lock failed: Invalid argument" -- and a throwing destructor at
    // teardown is uncaught, so the process aborts via std::terminate. Nothing else ~OrtGlobals does
    // (clearing the graph session cache, tearing down device interfaces including the RyzenAI EP
    // shutdown, unloading the CUDA add-on library, or releasing the trivial-session allocators)
    // touches that ORT static state, so only the env itself needs to be leaked: release it from the
    // unique_ptr before ~OrtGlobals runs below, so the rest of teardown still happens in full. The
    // released OrtEnv is simply never destructed -- it stays validly constructed in memory for as
    // long as the remaining teardown code (or anything else) needs it, and the OS reclaims it when
    // the process exits. The default OrtEnv owns no thread pools (genai never asks for global ones),
    // so leaking it keeps no threads alive. g_process_exiting is also set when the genai module is
    // unloaded at runtime (dlclose / FreeLibrary), where destroying the env would in fact be safe;
    // the cost there is one leaked OrtEnv per load/unload cycle, which is preferable to aborting.
    (void)g_ort_globals->env_.release();
  }

  g_ort_globals.reset();
}

OrtEnv& GetOrtEnv() {
  return *GetOrtGlobals()->env_;
}

// Fallback to copy between two separate device buffers by going through CPU memory (slow unless we're the CPU device)
void CopyThroughCpu(DeviceBuffer& dest, size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) {
  source.CopyDeviceToCpu();
  auto source_span = std::span<const uint8_t>(source.p_cpu_ + begin_source, size_in_bytes);
  // If we're overwriting the entire destination
  if (dest.size_in_bytes_ == size_in_bytes)
    dest.AllocateCpu();
  else
    dest.CopyDeviceToCpu();  // Overwriting part of destination, so copy over initial contents first
  std::copy(source_span.begin(), source_span.end(), dest.p_cpu_ + begin_dest);
  dest.CopyCpuToDevice();
}

struct GenaiInterfaceImpl : GenaiInterface {
#if _WIN32
  void* HeapAllocate(size_t size) override { return std::malloc(size); }
  void HeapFree(void* p) override { std::free(p); }
#endif

  void CopyThroughCpu(DeviceBuffer& dest, size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    return Generators::CopyThroughCpu(dest, begin_dest, source, begin_source, size_in_bytes);
  }

  Generators::LogItems& GetLogItems() override { return g_log; }
  std::ostream& operator_leftshift(std::ostream& stream, Generators::SGR sgr_code) override { return stream << sgr_code; }
  std::ostream& Log(std::string_view label, std::string_view text = {}) override { return Log(label, text); }

  void DumpSpan(std::ostream& stream, std::span<const float> values) override { return Generators::DumpSpan(stream, values); }
  void DumpSpan(std::ostream& stream, std::span<const int> values) override { return Generators::DumpSpan(stream, values); }

  void Sequences_AfterAppendNextTokens(Sequences* p_this, DeviceSpan<int32_t> next_tokens, size_t batch_beam_size) override { return p_this->AfterAppendNextTokens(next_tokens, batch_beam_size); }
  void Sequences_RewindTo(Sequences* p_this, size_t new_length) override { return p_this->RewindTo(new_length); }
  std::unique_ptr<KeyValueCache> CreateStandardKeyValueCache(State& state) override {
    return Generators::CreateStandardKeyValueCache(state);
  }
  DeviceInterface& GetCpuFallbackDevice() override {
    return *Generators::GetDeviceInterface(DeviceType::CPU);
  }
  std::unique_ptr<PositionInputs> CreateStandardPositionInputs(
      State& state,
      DeviceSpan<int32_t> sequence_lengths,
      const std::string& attention_mask_name) override {
    return Generators::CreateStandardPositionInputs(state, sequence_lengths, attention_mask_name);
  }
  int GetKvCacheQuantizationBits(const Config::SessionOptions& session_options,
                                 std::string_view provider_name) override {
    return Generators::GetKvCacheQuantizationBits(session_options, provider_name);
  }
} g_genai;

#if defined(_WIN32)
struct LibraryHandle {
  LibraryHandle(const char* filename) {
    auto path = CurrentModulePath() + filename;
    if (!fs::path(path).exists())
      path = filename;
    handle_ = LoadLibrary(path.c_str());
    if (!handle_)
      throw std::runtime_error(std::string("Failed to load library: ") + DetermineLoadLibraryError(filename));
  };

  ~LibraryHandle() { FreeLibrary(handle_); }

  FARPROC __stdcall GetSymbol(const char* name) { return ::GetProcAddress(handle_, name); }

  operator HANDLE() { return handle_; }

 private:
  HMODULE handle_{};
};
#elif defined(__linux__) && !defined(__ANDROID__)
struct LibraryHandle {
  LibraryHandle(const char* filename) {
    // Hosts such as Foundry Local may preload the add-on from a managed bundle outside this module's directory.
    handle_ = dlopen(filename, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!handle_) {
      auto path = Ort::GetCurrentModuleDir() + "/" + filename;
      handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!handle_)
      throw std::runtime_error(std::string("Failed to load library: ") + dlerror());  // dlerror() includes the path
  }
  ~LibraryHandle() {
    dlclose(handle_);
  }

  void* GetSymbol(const char* name) { return ::dlsym(handle_, name); }

  operator void*() { return handle_; }

 private:
  void* handle_{};
};
#else
struct LibraryHandle {
  LibraryHandle(const char* filename) {}
  ~LibraryHandle() {}

  void* GetSymbol(const char* name) { return nullptr; }

  operator bool() { return false; }
};
#endif

OrtGlobals::~OrtGlobals() {
  // Teardown is the reverse of construction: destroy everything that uses env-owned resources
  // (the trivial-session allocators and registered EP libraries) BEFORE the env that owns them.
  // Ending all allocator usage before the env is destroyed keeps this correct even if a future
  // interface or buffer dereferences a cached allocator during its own destruction — we do not
  // rely on "nothing happens to deref it today". Shutdown is single-threaded, so no locks.

  // 1. Sessions that hold env / EP state directly. Models (which own these indirectly) are already
  //    gone per the lifetime contract; drop the genai-side session caches here.
  graph_session_cache_.sessions_.clear();

  // 2. Device interfaces + the CUDA add-on library. Interfaces cache the trivial-session allocator
  //    (via device_allocators_), and the CUDA add-on interface lives inside cuda_library_. Destroy
  //    them here so all allocator usage ends before the env. device_interfaces_ is only a
  //    non-owning index (cleared first); owned_interfaces_ and cuda_library_ are the real owners.
  device_interfaces_.clear();
  owned_interfaces_.clear();
  if (cuda_library_ && *cuda_library_) {
    using ShutdownInterfaceFn = void (*)();
    if (auto shutdown_interface = reinterpret_cast<ShutdownInterfaceFn>(cuda_library_->GetSymbol("ShutdownInterface"))) {
      shutdown_interface();
    }
  }
  cuda_library_.reset();
  // The elastic KV/MoE coordinators are keyed by the interfaces destroyed above; retire them with them. The floor of
  // pages abandoned in the still-live CUDA context is kept for the interfaces of a later reinitialization.
  ElasticKvMoeCoordinator::ForgetAllDevices();

  // 3. The trivial-session env-derived allocators, now unreferenced by any interface. Within each
  //    entry session_ is declared before allocator_, so ~allocator_ runs first.
  for (auto& a : device_allocators_) a = {};

  // 3.5 Release a genai-owned AMDGPU umbrella-EP registration while env_ is still valid, in case a host
  //     retains the env past step 4 (then ORT's auto-unregister never fires) or a Model ctor threw
  //     before ~Model could release. Passed by reference to avoid re-locking g_ort_globals_mutex; no-op
  //     unless genai owns it. Skipped at process exit (env_ released; __cxa_finalize teardown can abort).
  if (!g_process_exiting && env_)
    AMDGPUExecutionProvider::ReleaseOwnedUmbrellaEp(*env_, amdgpu_owns_ep_registration_);

  // 4. Finally the env. If genai held the last reference, ORT destroys the environment here,
  //    unregistering / unloading any still-registered EP libraries — by now nothing references them.
  env_.reset();
}

DeviceInterface* OrtGlobals::LoadCudaInterface(DeviceType type) {
  assert(type == DeviceType::NvTensorRtRtx || type == DeviceType::CUDA);
  try {
    if (!cuda_library_) {
#if defined(_WIN32)
      cuda_library_ = std::make_unique<LibraryHandle>("onnxruntime-genai-cuda.dll");
#elif defined(__linux__) && !defined(__ANDROID__)
      cuda_library_ = std::make_unique<LibraryHandle>("libonnxruntime-genai-cuda.so");
#else
      cuda_library_ = std::make_unique<LibraryHandle>("");
#endif
    }
    if (!*cuda_library_)
      throw std::runtime_error("Shared library load failure (see first error)");

    using GetInterfaceVersionFn = uint32_t (*)();
    auto get_interface_version = reinterpret_cast<GetInterfaceVersionFn>(cuda_library_->GetSymbol("GetInterfaceVersion"));
    if (!get_interface_version)
      throw std::runtime_error(
          "CUDA add-on library does not export GetInterfaceVersion; install a matching onnxruntime-genai-cuda package");
    CheckDeviceInterfaceVersion(get_interface_version());

    Generators::DeviceInterface* GetInterface(GenaiInterface * p_genai, const char* deviceType, const OrtApi* ort_api);
    auto get_interface = reinterpret_cast<decltype(&GetInterface)>(cuda_library_->GetSymbol("GetInterface"));
    if (!get_interface)
      throw std::runtime_error("CUDA add-on library does not export GetInterface");

    return get_interface(&g_genai, to_string(type).c_str(), Ort::api);
  } catch (const std::exception& e) {
    throw std::runtime_error("Cuda interface not available: " + std::string(e.what()));
  }
}

DeviceInterface* OrtGlobals::GetDeviceInterface(DeviceType type) {
  std::scoped_lock lock{device_interfaces_mutex_};

#if USE_DML
  // DML is deliberately NOT cached in device_interfaces_. Its interface (g_dml_device) is created
  // lazily by dml/session_options.cpp (it needs the LUID / device_index from the model's provider
  // options) and destroyed per-Model in Model::~Model via CloseDmlInterface() to release DML's
  // background-thread hardware resources promptly. Caching the pointer here would dangle after a
  // DML model is freed (a later DML model would get the stale pointer), so always fetch the current
  // instance instead.
  if (type == DeviceType::DML)
    return GetDmlInterface();
#endif

  // AMDGPU, like DML, is NOT cached: g_amdgpu_device is destroyed per-Model in CloseAMDGPUInterface(),
  // so a cached pointer would dangle. Always fetch the current instance.
  if (type == DeviceType::AMDGPU)
    return GetAMDGPUInterface();

  auto& slot = device_interfaces_[type];
  if (slot)
    return slot;

  switch (type) {
    case DeviceType::CUDA:
    case DeviceType::NvTensorRtRtx:
      slot = LoadCudaInterface(type);  // Non-owning; the interface is owned by cuda_library_.
      break;
    case DeviceType::WEBGPU:
      owned_interfaces_.push_back(CreateWebGPUInterface());
      slot = owned_interfaces_.back().get();
      break;
    case DeviceType::QnnHtp:
    case DeviceType::QnnGpu:
      owned_interfaces_.push_back(CreateQNNInterface(type));
      slot = owned_interfaces_.back().get();
      break;
    case DeviceType::OpenVINO:
      owned_interfaces_.push_back(CreateOpenVINOInterface());
      slot = owned_interfaces_.back().get();
      break;
    case DeviceType::RyzenAI:
      owned_interfaces_.push_back(CreateRyzenAIInterface(*env_));
      slot = owned_interfaces_.back().get();
      break;
    // DeviceType::AMDGPU is handled by the early return above (not cached).
    case DeviceType::VitisAI:
      owned_interfaces_.push_back(CreateVitisAIInterface(*env_));
      slot = owned_interfaces_.back().get();
      break;
    case DeviceType::CPU:
    default:
      owned_interfaces_.push_back(CreateCpuInterface());
      slot = owned_interfaces_.back().get();
      break;
  }
  return slot;
}

std::string to_string(DeviceType device_type) {
  switch (device_type) {
    case DeviceType::CPU:
      return "CPU";
    case DeviceType::CUDA:
      return "CUDA";
    case DeviceType::DML:
      return "DirectML";
    case DeviceType::WEBGPU:
      return "WebGPU";
    case DeviceType::QnnHtp:
    case DeviceType::QnnGpu:
      return "QnnWithSharedMemory";
    case DeviceType::OpenVINO:
      return "OpenVINO";
    case DeviceType::NvTensorRtRtx:
      return "NvTensorRtRtx";
    case DeviceType::RyzenAI:
      return "RyzenAI";
    case DeviceType::AMDGPU:
      return "AMDGPU";
    case DeviceType::VitisAI:
      return "VitisAI";
    default:
      throw std::runtime_error("Unknown device type");
  }
}

DeviceInterface* GetDeviceInterface(DeviceType type) {
  return GetOrtGlobals()->GetDeviceInterface(type);
}

GeneratorParams::GeneratorParams(const Config& config)
    : config{config},
      p_device{GetDeviceInterface(DeviceType::CPU)} {
}

GeneratorParams::GeneratorParams(const Model& model)
    : model_{model.shared_from_this()},
      config{*model_->config_.get()},
      use_graph_capture{IsGraphCaptureEnabled(model.config_->model.decoder.session_options)},
      use_multi_profile{IsMultiProfileEnabled(model.config_->model.decoder.session_options)},
      p_device{model.p_device_scoring_} {
  if (use_graph_capture) {
    max_batch_size = 1;  // set it to 1 by default
  }
}

void GeneratorParams::SetGuidance(std::string_view type, std::string_view data, bool enable_ff_tokens = false) {
  guidance_type = type;
  guidance_data = data;
  guidance_ff_tokens_enabled = enable_ff_tokens;
}

bool GeneratorParams::IsPastPresentShareBufferEnabled(const std::string& model_type) const {
  // past_present_share_buffer is only actually enabled when:
  // 1. The config option is set to true, AND
  // 2. Either num_beams == 1 OR the model is Whisper
  return search.past_present_share_buffer &&
         (search.num_beams == 1 || model_type == "whisper");
}

double GeneratorParams::GetSearchNumber(std::string_view name) const {
  if (name == "batch_size") {
    return static_cast<double>(search.batch_size);
  } else if (name == "chunk_size") {
    return static_cast<double>(search.chunk_size.value_or(0));
  } else if (name == "diversity_penalty") {
    return search.diversity_penalty;
  } else if (name == "length_penalty") {
    return search.length_penalty;
  } else if (name == "max_length") {
    return static_cast<double>(search.max_length);
  } else if (name == "min_length") {
    return static_cast<double>(search.min_length);
  } else if (name == "no_repeat_ngram_size") {
    return static_cast<double>(search.no_repeat_ngram_size);
  } else if (name == "num_beams") {
    return static_cast<double>(search.num_beams);
  } else if (name == "num_return_sequences") {
    return static_cast<double>(search.num_return_sequences);
  } else if (name == "random_seed") {
    return static_cast<double>(search.random_seed);
  } else if (name == "repetition_penalty") {
    return search.repetition_penalty;
  } else if (name == "temperature") {
    return search.temperature;
  } else if (name == "top_k") {
    return static_cast<double>(search.top_k);
  } else if (name == "top_p") {
    return search.top_p;
  } else {
    throw std::runtime_error(std::string(name) + " is an invalid name for GetSearchNumber.");
  }
}

bool GeneratorParams::GetSearchBool(std::string_view name) const {
  if (name == "do_sample") {
    return search.do_sample;
  } else if (name == "early_stopping") {
    return search.early_stopping;
  } else if (name == "past_present_share_buffer") {
    return search.past_present_share_buffer;
  } else {
    throw std::runtime_error(std::string(name) + " is an invalid name for GetSearchBool.");
  }
}

void GeneratorParams::SetSpeculativeNumber(std::string_view name, double value) {
  // Bolt uses zero for target-only decoding. Accept it in the public setter
  // before shared validation rejects it for other models.
  if (config.model.type == "nemotron_bolt" && name == "max_draft_tokens" && value == 0) {
    speculative.max_draft_tokens = 0;
    return;
  }
  Generators::SetSpeculativeNumber(speculative, name, value);
}

double GeneratorParams::GetSpeculativeNumber(std::string_view name) const {
  if (name == "max_draft_tokens")
    return static_cast<double>(speculative.max_draft_tokens);
  if (name == "ngram_size")
    return static_cast<double>(speculative.ngram_size);
  if (name == "min_adaptive_k")
    return static_cast<double>(speculative.min_adaptive_k);
  throw std::runtime_error(std::string(name) + " is an invalid name for GetSpeculativeNumber.");
}

void GeneratorParams::SetSpeculativeBool(std::string_view name, bool value) {
  Generators::SetSpeculativeBool(speculative, name, value);
}

bool GeneratorParams::GetSpeculativeBool(std::string_view name) const {
  if (name == "ngram_chained_lookup")
    return speculative.ngram_chained_lookup;
  if (name == "cooldown")
    return speculative.cooldown;
  throw std::runtime_error(std::string(name) + " is an invalid name for GetSpeculativeBool.");
}

std::unique_ptr<Generator> CreateGenerator(const Model& model, const GeneratorParams& params) {
  return std::make_unique<Generator>(model, params);
}

std::unique_ptr<Search> CreateSearch(const GeneratorParams& params) {
  if (params.config.model.vocab_size < 1)
    throw std::runtime_error("vocab_size must be 1 or greater, is " + std::to_string(params.config.model.vocab_size));

  for (auto eos_token_id : params.config.model.eos_token_id) {
    if (eos_token_id < 0 || eos_token_id >= params.config.model.vocab_size)
      throw std::runtime_error("eos_token_id (" + std::to_string(eos_token_id) + ") must be in range [0, " + std::to_string(params.config.model.vocab_size) + ") (vocab_size)");
  }

  if (params.config.model.type == "nemotron_bolt")
    return CreateNemotronBoltSearch(params);
  if (params.search.num_beams > 1)
    return params.p_device->CreateBeam(params);
  auto* logits_device = params.model_ ? params.model_->p_device_logits_ : nullptr;
  if (logits_device && logits_device->GetType() == DeviceType::WEBGPU)
    return logits_device->CreateGreedy(params);
  return params.p_device->CreateGreedy(params);
}

std::mt19937 CreateRandomGenerator(int random_seed) {
  if (random_seed >= 0)
    return std::mt19937{static_cast<uint32_t>(random_seed)};

  std::random_device random_device;
  std::array<uint32_t, std::mt19937::state_size> seed_data;
  for (uint32_t& value : seed_data)
    value = random_device();
  std::seed_seq seed_sequence(seed_data.begin(), seed_data.end());
  return std::mt19937{seed_sequence};
}

Generator::Generator(const Model& model, const GeneratorParams& params)
    : model_{model.shared_from_this()},
      generation_telemetry_{model.telemetry_session_id_, ModelType::IsTransducer(model.config_->model.type)},
      rng_{CreateRandomGenerator(params.search.random_seed)} {
  ValidateStandaloneSpeculativeWidths(model.config_->model, params.speculative);
  if (params.speculative.ngram_chained_lookup && params.speculative.ngram_size == 0)
    throw std::runtime_error(
        "speculative.ngram_chained_lookup requires speculative.ngram_size to enable "
        "n-gram decoding.");
  if (params.speculative.ngram_size > 0)
    ValidateNGramDecoding(model, params);

  // RNNT/TDT/streaming-enc-dec-ASR models don't use the traditional
  // search/logits pipeline; skip the standard validations and create the
  // TransducerState-derived state directly.
  const auto& model_type = model.config_->model.type;
  if (model_type == "nemotron_bolt")
    ValidateNemotronBoltSearch(params);
  if (ModelType::IsTransducer(model_type) || ModelType::IsStreamingEncDecASR(model_type)) {
    state_ = model.CreateState({}, params);
    transducer_state_ = dynamic_cast<TransducerState*>(state_.get());
    strategy_ = MakeDecodingStrategy(*this);
    LogGeneratorCreate(params);
    return;
  }

  if (params.search.max_length == 0)
    throw std::runtime_error("search max_length is 0");
  if (params.search.max_length > model.config_->model.context_length)
    throw std::runtime_error("max_length (" + std::to_string(params.search.max_length) + ") cannot be greater than model context_length (" + std::to_string(model.config_->model.context_length) + ")");

  constexpr int kMaxBatchSize = 32;
  constexpr int kMaxNumBeams = 32;
  constexpr int kMaxNumBeamsCuda = 32;

  if (params.search.batch_size < 1 || params.search.batch_size > kMaxBatchSize)
    throw std::runtime_error("batch_size (" + std::to_string(params.search.batch_size) + ") must be in [1, " + std::to_string(kMaxBatchSize) + "]");

  const int max_num_beams = (params.search.num_beams > 1 &&
                             (params.p_device->GetType() == DeviceType::CUDA || params.p_device->GetType() == DeviceType::NvTensorRtRtx))
                                ? kMaxNumBeamsCuda
                                : kMaxNumBeams;
  if (params.search.num_beams < 1 || params.search.num_beams > max_num_beams)
    throw std::runtime_error("num_beams (" + std::to_string(params.search.num_beams) + ") must be in [1, " + std::to_string(max_num_beams) + "]");
  if (params.search.num_return_sequences < 1 || params.search.num_return_sequences > params.search.num_beams)
    throw std::runtime_error("num_return_sequences (" + std::to_string(params.search.num_return_sequences) + ") must be in [1, " + std::to_string(params.search.num_beams) + "]");
  // Beam search selects the top 2*num_beams (beam, token) candidates out of
  // num_beams*vocab_size entries in BeamSearch_Cpu::SelectTop, which requires
  // num_beams*vocab_size >= 2*num_beams, i.e. vocab_size >= 2. A smaller
  // vocabulary would drive an out-of-bounds partial_sort.
  if (params.search.num_beams > 1 && params.config.model.vocab_size < 2)
    throw std::runtime_error("vocab_size (" + std::to_string(params.config.model.vocab_size) + ") must be 2 or greater when using beam search (num_beams=" + std::to_string(params.search.num_beams) + ")");

  search_ = CreateSearch(params);
  state_ = model.CreateState(search_->GetSequenceLengths(), params);    // Search sequence lengths set when creating state
  guidance_logits_processor_ = CreateGuidanceLogitsProcessor(*state_);  // Could be nullptr if use_guidance (constrained decoding) is not used

  InitializePhi3RopeThreshold(params);
  InitializeSamplingMethod(params);
  strategy_ = MakeDecodingStrategy(*this);
  LogGeneratorCreate(params);
}

void Generator::LogGeneratorCreate(const GeneratorParams& params) {
  generation_telemetry_.LogGeneratorCreate(
      params.search.batch_size,
      params.search.num_beams,
      params.search.max_length,
      params.search.top_k,
      params.search.top_p,
      params.search.temperature,
      params.search.do_sample,
      params.use_graph_capture,
      !params.guidance_type.empty());
}

void Generator::InitializePhi3RopeThreshold(const GeneratorParams& params) {
  const auto* decoder = dynamic_cast<const DecoderOnly_Model*>(model_.get());
  if (decoder && !decoder->rope_context_input_.empty()) {
    if (params.speculative.ngram_size > 0)
      throw std::runtime_error("N-gram decoding does not support the explicit LongRoPE context contract");
    if (params.BatchBeamSize() != 1)
      throw std::runtime_error("LongRoPE context selection currently requires batch_size=1 and num_beams=1");
    rope_context_threshold_ = decoder->original_context_length_ + 1;
    return;
  }

  // Phi3 ROPE factor rewind threshold: 4097 for phi3/phimoe, 8193 for phi3small, 0 otherwise
  // TODO: Extend to support batch size > 1, num beams > 1, and multimodal models
  const auto& model_type = model_->config_->model.type;
  if (params.BatchBeamSize() == 1 && model_->p_device_->SupportsPhi3RopeRewind(*model_->config_)) {
    if (model_type == "phi3" || model_type == "phimoe")
      phi3_rope_threshold_ = 4097;
    else if (model_type == "phi3small")
      phi3_rope_threshold_ = 8193;
  }
}

bool Generator::IsGreedySampling() const {
  return sampling_method_ == SamplingMethod::kGreedy;
}

void Generator::InitializeSamplingMethod(const GeneratorParams& params) {
  const auto& search = params.search;
  if (params.IsGreedySampling()) {
    sampling_method_ = SamplingMethod::kGreedy;
  } else {
    if (search.num_beams != 1)
      throw std::runtime_error("TopK and TopP cannot be used with a beam search");
    if (search.top_p < 0.0f || search.top_p > 1.0f)
      throw std::runtime_error("top_p must be between 0.0 and 1.0");
    if (search.top_k < 0)
      throw std::runtime_error("top_k must be 0 or greater");
    if (search.top_k > params.config.model.vocab_size)
      throw std::runtime_error("top_k (" + std::to_string(search.top_k) + ") must be less than or equal to vocab_size (" + std::to_string(params.config.model.vocab_size) + ")");
    if (search.top_p > 0.0f && search.top_p < 1.0f && search.top_k > 1) {
      sampling_method_ = SamplingMethod::kTopKTopP;
    } else if (search.top_k > 1) {
      sampling_method_ = SamplingMethod::kTopK;
    } else {
      sampling_method_ = SamplingMethod::kTopP;
    }
  }
}

Generator::~Generator() = default;

// With slide_inputs, input ids are padded to whole windows for the model, and the sequence keeps the padding.
size_t Generator::PaddedInputIdsSize(size_t input_ids_count) const {
  const auto& sliding_window = model_->config_->model.decoder.sliding_window;
  if (!sliding_window.has_value() || !sliding_window->slide_inputs)
    return input_ids_count;
  const auto window_size = static_cast<size_t>(sliding_window->window_size);
  return (input_ids_count + window_size - 1) / window_size * window_size;
}

DeviceSpan<int32_t> Generator::AllocateInputIdsOnDevice(cpu_span<const int32_t> input_ids, bool pad_to_window) {
  const size_t padded_input_ids_size = pad_to_window ? PaddedInputIdsSize(input_ids.size()) : input_ids.size();
  auto input_ids_device = state_->params_->p_device->Allocate<int32_t>(padded_input_ids_size);
  auto cpu_span = input_ids_device.CpuSpan();
  auto padding_begin = cpu_span.begin();
  auto data_end = cpu_span.end();
  if (model_->config_->model.decoder.sliding_window.has_value() && model_->config_->model.decoder.sliding_window->alignment == "left") {
    padding_begin = cpu_span.begin() + input_ids.size();
    data_end = padding_begin;
  }
  std::fill_n(padding_begin, padded_input_ids_size - input_ids.size(), model_->config_->model.pad_token_id);
  std::copy_backward(input_ids.begin(), input_ids.end(), data_end);
  input_ids_device.CopyCpuToDevice();
  return input_ids_device;
}

ValidTokenRange Generator::MakeSlidingPrefillValidRange(size_t unpadded_count, size_t padded_count) const {
  const auto& sliding_window = model_->config_->model.decoder.sliding_window;
  assert(sliding_window.has_value() && sliding_window->slide_inputs);
  assert(unpadded_count <= padded_count);
  if (sliding_window->alignment == "left") {
    return {0, unpadded_count};
  }
  return {padded_count - unpadded_count, padded_count};
}

void Generator::ThrowIfAppendExceedsMaxLength(size_t input_ids_count) {
  if ((input_ids_count / state_->params_->search.batch_size) + search_->GetSequenceLength() > state_->params_->search.max_length)
    throw std::runtime_error("input_ids size (" + std::to_string(input_ids_count) + ") + current sequence length (" + std::to_string(search_->GetSequenceLength()) + ") exceeds max length (" + std::to_string(state_->params_->search.max_length) + ")");
}

void Generator::AppendTokensImpl(cpu_span<const int32_t> input_ids,
                                 bool is_prefill,
                                 bool pad_to_window,
                                 size_t telemetry_token_count,
                                 std::optional<ValidTokenRange> explicit_valid_range,
                                 std::vector<size_t> explicit_row_valid_lengths) {
  DurationTrace trace{"Generator::AppendTokens"};

  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (input_ids.size() == 0)
    throw std::runtime_error("input_ids is empty");
  ThrowIfAppendExceedsMaxLength(pad_to_window ? PaddedInputIdsSize(input_ids.size()) : input_ids.size());
  if (search_->GetSequenceLength() != 0 && state_->params_->search.batch_size > 1)
    throw std::runtime_error("AppendTokens can only be called once for batch_size > 1. To call AppendTokens again, use RewindToLength(0)");

  if (search_->GetSequenceLength() != 0 &&
      !SupportsContinuousDecoding(state_->model_.p_device_kvcache_->GetType()))
    // Support for continuous decoding should be based on the type of device used for KV cache
    throw std::runtime_error("Continuous decoding is not supported on the selected device type (" + to_string(state_->model_.p_device_kvcache_->GetType()) +
                             "). Please recreate the generator instance to avoid using continuous decoding.");

  std::string_view append_input_modality = transducer_state_ ? "audio" : "text";
  if (generation_telemetry_.BeginAppend()) {
    bool used_vision = false, used_audio = false;
    for (const auto& extra : extra_inputs_) {
      std::string name = extra.name;
      std::transform(name.begin(), name.end(), name.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (name.find("image") != std::string::npos || name.find("pixel") != std::string::npos ||
          name.find("vision") != std::string::npos)
        used_vision = true;
      else if (name.find("audio") != std::string::npos)
        used_audio = true;
    }

    append_input_modality = (used_vision && used_audio) ? "multimodal"
                            : used_vision               ? "vision"
                            : used_audio                ? "audio"
                                                        : "text";
  }

  // Set any extra inputs (those defined in extra_inputs and those defined in the PresetExtraInputs registry)
  if (set_extra_inputs_) {
    state_->SetExtraInputs(extra_inputs_);
    set_extra_inputs_ = false;
  }

  // Continuous decoding - let the decoding strategy realign any deferred per-round state with the
  // committed sequence before we append on top (nothing for standard decoding + initial
  // prefill; speculative -> reconcile two inner KV caches).
  strategy_->PrepareForAppend(*this);
  RunGeneratedToken();
  // Running the last generated token can append the tokens the grammar forces after it.
  const size_t padded_input_ids_size = pad_to_window ? PaddedInputIdsSize(input_ids.size()) : input_ids.size();
  ThrowIfAppendExceedsMaxLength(padded_input_ids_size);
  state_->StartTurn();
  if (is_prefill) {
    if (!explicit_row_valid_lengths.empty()) {
      state_->PreparePrefillBatch(std::move(explicit_row_valid_lengths));
    } else if (explicit_valid_range.has_value()) {
      state_->PreparePrefill(*explicit_valid_range);
    } else {
      state_->PreparePrefill(std::nullopt);
    }
  }

  auto input_ids_device = AllocateInputIdsOnDevice(input_ids, pad_to_window);
  computed_logits_ = false;
  if (auto* bolt = dynamic_cast<NemotronBoltState*>(state_.get())) {
    const auto bolt_tokens = explicit_valid_range.has_value()
                                 ? input_ids.subspan(explicit_valid_range->begin, explicit_valid_range->size())
                                 : input_ids;
    bolt->Prefill(bolt_tokens);
    search_->AppendTokens(input_ids_device);
  } else {
    search_->AppendTokens(input_ids_device);
    ComputeLogits(input_ids_device, CanGenerateGreedyBlock());
  }

  generation_telemetry_.CompleteAppend(
      telemetry_token_count, state_->params_->search.num_beams, append_input_modality);
}

void Generator::AppendTokens(cpu_span<const int32_t> input_ids, bool is_prefill) {
  AppendTokensImpl(input_ids, is_prefill, /*pad_to_window=*/is_prefill,
                   input_ids.size(), std::nullopt, {});
}

void Generator::AppendTokens(cpu_span<const int32_t> padded_input_ids, ValidTokenRange valid_token_range) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (padded_input_ids.size() == 0)
    throw std::runtime_error("input_ids is empty");
  const auto& sliding_window = model_->config_->model.decoder.sliding_window;
  if (!sliding_window.has_value() || !sliding_window->slide_inputs) {
    throw std::runtime_error("AppendTokens with ValidTokenRange requires sliding_window.slide_inputs");
  }
  if (state_->params_->BatchBeamSize() != 1)
    throw std::runtime_error("AppendTokens with ValidTokenRange requires BatchBeamSize() == 1");
  if (!state_->SupportsExplicitPrefillLengths()) {
    throw std::runtime_error("Explicit valid token bounds are not supported for model type " +
                             model_->config_->model.type);
  }
  valid_token_range.ValidateForInputSize(padded_input_ids.size());
  const auto window_size = static_cast<size_t>(sliding_window->window_size);
  if (padded_input_ids.size() % window_size != 0) {
    throw std::runtime_error("Caller-padded sliding-window input_ids size must be a multiple of window_size");
  }
  AppendTokensImpl(padded_input_ids, /*is_prefill=*/true, /*pad_to_window=*/false,
                   valid_token_range.size(), valid_token_range, {});
}

void Generator::AppendTokenSequences(std::span<std::span<const int32_t>> sequences) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (sequences.empty())
    throw std::runtime_error("input sequences are empty");
  if (sequences.size() != static_cast<size_t>(state_->params_->search.batch_size))
    throw std::runtime_error("input sequences count does not match batch size");

  if (sequences.size() == 1) {
    AppendTokens(cpu_span<const int32_t>{sequences[0].data(), sequences[0].size()},
                 /*is_prefill=*/true);
    return;
  }

  auto input_ids = PadInputs(sequences, model_->config_->model.pad_token_id);
  AppendTokensImpl(cpu_span<const int32_t>{input_ids}, /*is_prefill=*/true,
                   /*pad_to_window=*/false, input_ids.size(), std::nullopt, {});
}

void Generator::AppendTokenSequences(std::span<std::span<const int32_t>> sequences,
                                     std::span<const size_t> valid_lengths) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (sequences.empty())
    throw std::runtime_error("input sequences are empty");
  if (sequences.size() != static_cast<size_t>(state_->params_->search.batch_size))
    throw std::runtime_error("input sequences count does not match batch size");
  if (valid_lengths.size() != sequences.size())
    throw std::runtime_error("valid_lengths count does not match input sequences count");
  if (!state_->SupportsExplicitPrefillLengths()) {
    throw std::runtime_error("Explicit valid token lengths are not supported for model type " +
                             model_->config_->model.type);
  }

  size_t max_seq_len = 0;
  size_t max_valid_len = 0;
  size_t total_valid_tokens = 0;
  for (size_t i = 0; i < sequences.size(); ++i) {
    if (valid_lengths[i] > sequences[i].size()) {
      throw std::runtime_error("valid_lengths[" + std::to_string(i) + "] (" +
                               std::to_string(valid_lengths[i]) + ") exceeds sequence length (" +
                               std::to_string(sequences[i].size()) + ")");
    }
    max_seq_len = std::max(max_seq_len, sequences[i].size());
    max_valid_len = std::max(max_valid_len, valid_lengths[i]);
    if (valid_lengths[i] > std::numeric_limits<size_t>::max() - total_valid_tokens) {
      throw std::overflow_error("valid_lengths sum overflows size_t");
    }
    total_valid_tokens += valid_lengths[i];
  }
  if (max_seq_len == 0)
    throw std::runtime_error("input_ids is empty");

  if (sequences.size() == 1) {
    const auto& seq = sequences[0];
    const size_t valid_len = valid_lengths[0];
    const auto& sliding_window = model_->config_->model.decoder.sliding_window;
    const bool slide_inputs = sliding_window.has_value() && sliding_window->slide_inputs;
    if (valid_len == 0) {
      if (!slide_inputs) {
        throw std::runtime_error("input_ids is empty");
      }
      const size_t padded_size = PaddedInputIdsSize(seq.size());
      std::vector<int32_t> pad_window(padded_size, model_->config_->model.pad_token_id);
      AppendTokensImpl(cpu_span<const int32_t>{pad_window}, /*is_prefill=*/true,
                       /*pad_to_window=*/false, /*telemetry_token_count=*/0,
                       ValidTokenRange{0, 0}, {});
      return;
    }

    cpu_span<const int32_t> seq_span{seq.data(), valid_len};
    if (slide_inputs) {
      const size_t padded_size = PaddedInputIdsSize(valid_len);
      AppendTokensImpl(seq_span, /*is_prefill=*/true, /*pad_to_window=*/true,
                       valid_len, MakeSlidingPrefillValidRange(valid_len, padded_size), {});
    } else if (state_->params_->BatchBeamSize() == 1) {
      AppendTokensImpl(seq_span, /*is_prefill=*/true, /*pad_to_window=*/false,
                       valid_len, ValidTokenRange{0, valid_len}, {});
    } else {
      AppendTokensImpl(seq_span, /*is_prefill=*/true, /*pad_to_window=*/false,
                       valid_len, std::nullopt, std::vector<size_t>{valid_len});
    }
    return;
  }

  std::vector<int32_t> input_ids;
  if (max_valid_len > 0) {
    std::vector<std::span<const int32_t>> trimmed_sequences(sequences.size());
    for (size_t i = 0; i < sequences.size(); ++i) {
      trimmed_sequences[i] = sequences[i].subspan(0, valid_lengths[i]);
    }
    input_ids = PadInputs(trimmed_sequences, model_->config_->model.pad_token_id);
  } else {
    input_ids.assign(sequences.size(), model_->config_->model.pad_token_id);
  }
  std::vector<size_t> row_valid_lengths(valid_lengths.begin(), valid_lengths.end());
  AppendTokensImpl(cpu_span<const int32_t>{input_ids}, /*is_prefill=*/true,
                   /*pad_to_window=*/false, total_valid_tokens, std::nullopt,
                   std::move(row_valid_lengths));
}

void Generator::AppendTokens(DeviceSpan<int32_t> input_ids) {
  DurationTrace trace{"Generator::AppendTokensDevice"};

  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (input_ids.empty())
    throw std::runtime_error("input_ids is empty");
  ThrowIfAppendExceedsMaxLength(input_ids.size());
  if (model_->config_->model.type == "nemotron_bolt") {
    auto cpu = input_ids.CopyDeviceToCpu();
    AppendTokens(cpu_span<const int32_t>{cpu.data(), cpu.size()});
    return;
  }
  if (search_->GetSequenceLength() != 0 && state_->params_->search.batch_size > 1)
    throw std::runtime_error("AppendTokens can only be called once for batch_size > 1. To call AppendTokens again, use RewindToLength(0)");

  if (set_extra_inputs_) {
    state_->SetExtraInputs(extra_inputs_);
    set_extra_inputs_ = false;
  }

  strategy_->PrepareForAppend(*this);
  RunGeneratedToken();
  // Running the last generated token can append the tokens the grammar forces after it.
  ThrowIfAppendExceedsMaxLength(input_ids.size());
  state_->StartTurn();
  if (!model_->config_->model.engram.filename.empty()) {
    input_ids.CopyDeviceToCpu();
  }
  search_->AppendTokens(input_ids);
  computed_logits_ = false;
  ComputeLogits(input_ids, CanGenerateGreedyBlock());
}

void Generator::RunGeneratedToken() {
  // GenerateNextToken adds its token to the sequence but runs the model on it only in the next
  // step, so an append right after it has to run that token first. A stop token that ended the
  // search was never added, so there is nothing to run.
  if (last_action_ != Action::generated || computed_logits_ || search_->IsDone())
    return;
  state_->DiscardNextLogits();
  ComputeLogits(search_->GetNextTokens());
  // Forced tokens that fill the sequence end the generation, as in GenerateNextToken.
  if (search_->GetSequenceLength() >= state_->params_->search.max_length) {
    computed_logits_ = false;
    return;
  }
  // Keep committing the appended tokens to the guidance grammar, as before.
  last_action_ = Action::generated;
}

void Generator::SetInputs(const NamedTensors& named_tensors) {
  const auto& model_type = model_->config_->model.type;
  if (ModelType::IsLLM(model_type) ||
      (ModelType::IsPipe(model_type) && !ModelType::IsVLM(model_type) && !ModelType::IsMMM(model_type))) {
    throw std::runtime_error("Please use generator.AppendTokens for " + model_->config_->model.type + ". SetInputs is not supported for this model type.");
  }

  // Multimodal states take extra inputs only once, so later images or audio would be dropped while
  // their placeholder tokens stay in input_ids. Processors that emit neither num_image_tokens nor
  // audio_sizes (Whisper, Parakeet, Nemotron Parse, streaming ASR) are not checked.
  if (!set_extra_inputs_) {
    const auto& audio_sizes_name = model_->config_->model.speech.inputs.audio_sizes;
    for (const auto& [name, tensor] : named_tensors) {
      const auto graph_name = model_->config_->GetGraphName(name).first;
      if (graph_name != Config::Defaults::NumImageTokens && graph_name != audio_sizes_name)
        continue;
      // A nonzero count has a nonzero byte whatever its integer type, so the bytes are read as they are.
      const auto* bytes = static_cast<const uint8_t*>(tensor->GetRawData());
      const size_t size = tensor->GetElementCount() * Ort::SizeOf(tensor->GetType());
      if (std::any_of(bytes, bytes + size, [](uint8_t byte) { return byte != 0; }))
        throw std::runtime_error(
            "SetInputs got images or audio after this generator already received inputs. Only a generator's first "
            "inputs can carry images or audio; pass later turns as text, or create a new generator for a prompt "
            "with new images or audio.");
    }
  }

  const Tensor* input_ids_tensor = nullptr;
  cpu_span<const int32_t> input_ids;
  const auto previous_extra_count = extra_inputs_.size();
  try {
    for (const auto& [name, tensor] : named_tensors) {
      if (name == Config::Defaults::InputIdsName) {
        if (tensor->GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ||
            tensor->ort_tensor_->GetTensorMemoryInfo().GetDeviceType() != OrtMemoryInfoDeviceType_CPU)
          throw std::runtime_error("SetInputs requires a CPU int32 input_ids tensor");
        input_ids_tensor = tensor.get();
        input_ids = {tensor->ort_tensor_->GetTensorData<int32_t>(), tensor->GetElementCount()};
      } else {
        // If the nominal name is found in the map, use the graph name.
        // Else, use the nominal name as the graph name.
        [[maybe_unused]] const auto [graph_name, found] = model_->config_->GetGraphName(name);
        extra_inputs_.push_back({graph_name, tensor});
      }
    }

    if (state_->BindNamedInputs(input_ids_tensor, extra_inputs_))
      set_extra_inputs_ = false;
  } catch (...) {
    // Drop references added by the rejected call so a retry binds only its own inputs.
    extra_inputs_.resize(previous_extra_count);
    throw;
  }

  // Set any extra inputs (those defined in extra_inputs and those defined in the PresetExtraInputs registry).
  if (set_extra_inputs_) {
    state_->SetExtraInputs(extra_inputs_);
    set_extra_inputs_ = false;
  }

  // Append tokens and run ComputeLogits after setting all other possible inputs
  if (input_ids.size() > 0) {
    AppendTokens(input_ids);
  }
}

void Generator::ComputeLogits(DeviceSpan<int32_t> next_tokens, bool select_greedy_on_device) {
  if (computed_logits_)
    throw std::runtime_error("ComputeLogits called again without calling AppendTokens or GenerateNextToken first");

  if (guidance_logits_processor_ && last_action_ == Action::generated) {
    auto next_tokens_span = next_tokens.CopyDeviceToCpu();
    guidance_logits_processor_->CommitTokens(next_tokens_span);
  }

  auto logits = RunWithRopeCache(next_tokens);
  if (g_log.enabled && g_log.model_logits) {
    auto& stream = Log("model_logits");
    DumpValues(stream, Ort::TypeToTensorType<float>, logits.CopyDeviceToCpu().data(), logits.size());
    stream << std::endl;
  }
  if (select_greedy_on_device && !(g_log.enabled && g_log.model_logits) &&
      TrySetWebGPUGreedyLogits(*search_, logits)) {
    // Device-resident greedy selection retains logits on WebGPU until SelectTop or GenerateGreedyBlock.
  } else {
    SetLogits(logits);
  }

  if (guidance_logits_processor_ && last_action_ == Action::generated) {
    auto ff_tokens = guidance_logits_processor_->GetFFTokens(0);
    const size_t forced_count = ff_tokens.size();
    // The sequence holds max_length tokens, padding included, so forced tokens past it are dropped.
    const int room = std::max(0, state_->params_->search.max_length - search_->GetSequenceLength());
    while (PaddedInputIdsSize(ff_tokens.size()) > static_cast<size_t>(room))
      ff_tokens.pop_back();
    if (!ff_tokens.empty()) {
      // process fast-forward tokens
      std::span<int32_t> forced_tokens_span{ff_tokens};
      auto forced_tokens = AllocateInputIdsOnDevice(forced_tokens_span);
      search_->AppendTokens(forced_tokens);

      std::span<int32_t> new_next_token_span{ff_tokens};
      const auto& sliding_window = model_->config_->model.decoder.sliding_window;
      if (sliding_window.has_value() && sliding_window->slide_inputs) {
        const size_t padded_ff_size = PaddedInputIdsSize(new_next_token_span.size());
        state_->PreparePrefill(
            MakeSlidingPrefillValidRange(new_next_token_span.size(), padded_ff_size));
      } else if (sliding_window.has_value() && sliding_window->slide_key_value_cache &&
                 new_next_token_span.size() > 1) {
        state_->PreparePrefill(
            state_->params_->BatchBeamSize() == 1
                ? std::optional<ValidTokenRange>{ValidTokenRange{0, new_next_token_span.size()}}
                : std::nullopt);
      }
      auto new_next_token = AllocateInputIdsOnDevice(new_next_token_span);
      logits = RunWithRopeCache(new_next_token);
      if (g_log.enabled && g_log.model_logits) {
        auto& stream_ = Log("model_logits");
        DumpValues(stream_, Ort::TypeToTensorType<float>, logits.CopyDeviceToCpu().data(), logits.size());
        stream_ << std::endl;
      }
      SetLogits(logits);
      generation_telemetry_.OnTokenGenerated(static_cast<int64_t>(ff_tokens.size()));
    }
    // The grammar has accepted the dropped tokens, so end the search like a stop token rather than skip them.
    if (ff_tokens.size() < forced_count)
      search_->MarkDone();
  }

  last_action_ = Action::standard;
  computed_logits_ = true;
}

DeviceSpan<float> Generator::RunWithRopeCache(DeviceSpan<int32_t> next_tokens) {
  const int length = search_->GetSequenceLength();
  const bool replay = rope_context_threshold_ != 0 && rope_cache_length_ > 0 &&
                      (rope_cache_length_ >= rope_context_threshold_) != (length >= rope_context_threshold_);
  if (replay) {
    // Rebuild only model state: search, sampling, guidance and usage already contain these tokens.
    state_->RewindTo(0);
    next_tokens = search_->GetSequence(0);
    next_tokens.CopyDeviceToCpu();
    state_->PreparePrefill(ValidTokenRange{0, next_tokens.size()});
  }

  auto logits = replay ? static_cast<DecoderOnly_State&>(*state_).Run(length, next_tokens, search_->GetNextIndices(), true)
                       : state_->Run(length, next_tokens, search_->GetNextIndices());
  rope_cache_length_ = length;
  return logits;
}

void Generator::SetRuntimeOption(const char* key, const char* value) {
  // Nemotron speech models support per-generator "lang_id" override so that
  // a single loaded model can serve generators in different languages.
  if (ModelType::IsRNNT(model_->config_->model.type) && key != nullptr && std::strcmp(key, "lang_id") == 0) {
    if (value == nullptr) {
      throw std::runtime_error("SetRuntimeOption(\"lang_id\"): value must not be null.");
    }
    size_t pos = 0;
    int lang_id = std::stoi(value, &pos);
    if (pos != std::strlen(value)) {
      throw std::runtime_error(std::string("SetRuntimeOption(\"lang_id\"): invalid integer value \"") + value + "\".");
    }
    static_cast<NemotronSpeechState*>(state_.get())->SetLangId(lang_id);
    return;
  }
  state_->SetRunOption(key, value);
}

size_t Generator::TokenCount() const {
  if (transducer_state_)
    return transducer_state_->TokenCount();
  return static_cast<size_t>(search_->GetSequenceLength());
}

bool Generator::IsDone() {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);

  if (transducer_state_) {
    // Pending mel input means we haven't started processing this chunk yet
    if (!extra_inputs_.empty()) return false;
    return transducer_state_->IsChunkDone();
  }

  // A full sequence is done even when its logits are computed, as no generated token fits.
  if (computed_logits_ && search_->GetSequenceLength() < state_->params_->search.max_length) {
    return false;
  }

  bool is_done = search_->IsDone();
  if (is_done) {
    state_->Finalize(search_->GetSequenceLength());
    if (guidance_logits_processor_) {
      guidance_logits_processor_->Reset();
      last_action_ = Action::standard;
    }
  }

  return is_done;
}

bool Generator::IsSessionTerminated() const {
  return state_->session_terminated_;
}

void Generator::SetLogits(DeviceSpan<float> logits) {
  if (model_->config_->model.type == "nemotron_bolt")
    throw std::runtime_error("nemotron_bolt: SetLogits is unsupported");
  search_->SetLogits(logits);
  computed_logits_ = true;
}

void Generator::PrepareForSetLogits() {
  strategy_->PrepareForSetLogits(*this);
}

void Generator::GenerateNextToken() {
  DurationTrace trace{"Generator::GenerateNextToken"};
  ThrowErrorIfSessionTerminated(state_->session_terminated_);

  if (!transducer_state_ &&
      search_->GetSequenceLength() >= state_->params_->search.max_length)
    throw std::runtime_error(
        "GenerateNextToken called with sequence length already at max_length (" +
        std::to_string(state_->params_->search.max_length) + ")");

  strategy_->Step(*this);

  const int64_t active_token_count = transducer_state_
                                         ? static_cast<int64_t>(transducer_state_->GetStepTokens().size())
                                         : static_cast<int64_t>(search_->params_->BatchBeamSize());
  generation_telemetry_.OnTokenGenerated(active_token_count);
}

bool Generator::CanGenerateGreedyBlock() const {
  if (!search_ || !SupportsWebGPUGreedyBlock(*search_) || !IsGreedySampling() || guidance_logits_processor_ ||
      phi3_rope_threshold_ || rope_context_threshold_ || g_log.enabled)
    return false;
  const auto& options = search_->params_->search;
  const auto* decoder = dynamic_cast<const DecoderOnly_State*>(state_.get());
  return decoder && decoder->SupportsGreedyBlock() &&
         options.repetition_penalty == 1.0f && options.no_repeat_ngram_size <= 0 &&
         search_->GetSequenceLength() >= options.min_length &&
         dynamic_cast<const StandardDecodingStrategy*>(strategy_.get());
}

size_t Generator::GenerateGreedyBlock(size_t max_tokens) {
  DurationTrace trace{"Generator::GenerateGreedyBlock"};
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (max_tokens == 0 || max_tokens > 64)
    throw std::invalid_argument("Greedy block size must be between 1 and 64");
  if (!CanGenerateGreedyBlock() || search_->GetSequenceLength() == 0 || last_action_ == Action::rewound)
    throw std::runtime_error("Greedy block generation requires eligible WebGPU decoder state");
  if (IsDone())
    return 0;

  const int start_length = search_->GetSequenceLength();
  const int count = std::min(static_cast<int>(max_tokens), search_->params_->search.max_length - start_length);
  if (count == 0)
    return 0;
  const auto initial_logits = computed_logits_ ? GetWebGPUGreedyLogits(*search_) : DeviceSpan<float>{};
  if (computed_logits_ && initial_logits.empty())
    throw std::runtime_error("Greedy block generation does not accept external or host logits");

  auto* decoder = static_cast<DecoderOnly_State*>(state_.get());
  ONNXTensorElementDataType input_ids_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  OrtValue* next_input_ids = nullptr;

  std::span<const int32_t> ids;
  bool decoder_advanced = false;
  try {
    ids = SelectWebGPUGreedyBlock(*search_, count, [&](int step) -> WebGPUGreedyBlockRawStep {
      ThrowErrorIfSessionTerminated(state_->session_terminated_);
      ONNXTensorElementDataType logits_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      if (step == 0) {
        if (!initial_logits.empty()) {
          next_input_ids = decoder->PrepareGreedyBlockInputIds(input_ids_type);
          // Use the pre-computed FP32 device span so chunked prefill with a padded final chunk
          // matches GenerateNextToken (which consumes saved_logits rather than the last chunk's raw output).
          return {nullptr, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, next_input_ids, input_ids_type};
        }
        decoder_advanced = true;
        auto previous = search_->GetNextTokens();
        OrtValue* raw_logits = decoder->RunGreedyBlockFirstStep(start_length, previous, logits_type);
        next_input_ids = decoder->PrepareGreedyBlockInputIds(input_ids_type);
        return {raw_logits, logits_type, next_input_ids, input_ids_type};
      }
      decoder_advanced = true;
      OrtValue* raw_logits = decoder->RunGreedyBlockStep(start_length + step, logits_type);
      return {raw_logits, logits_type, next_input_ids, input_ids_type};
    });
    ThrowErrorIfSessionTerminated(state_->session_terminated_);
  } catch (...) {
    if (decoder_advanced) {
      computed_logits_ = false;
      state_->RewindTo(start_length - 1);
      last_action_ = Action::generated;
    }
    throw;
  }

  int selected = 0;
  for (const auto token : ids) {
    search_->CommitToken(token);
    ++selected;
    if (search_->IsDone())
      break;
  }
  const int committed_length = search_->GetSequenceLength();
  if (selected < count)
    state_->RewindTo(start_length + selected - 1);
  computed_logits_ = false;
  last_action_ = Action::generated;
  generation_telemetry_.OnTokenGenerated(selected);
  return static_cast<size_t>(committed_length - start_length);
}

TokenOutputs Generator::GetTokenOutputs() const {
  if (const auto* transducer = dynamic_cast<const TransducerState*>(state_.get())) {
    const auto tokens = transducer->GetStepTokens();
    if (model_->config_->model.timestamp_level != Config::TimestampLevel::Off) {
      const auto intervals = transducer->GetStepTokenIntervals();
      if (intervals.size() != tokens.size())
        throw std::runtime_error("Generator timing count does not match emitted tokens");
      return TokenOutputs{tokens, intervals};
    }
    return TokenOutputs{tokens};
  }
  return TokenOutputs{search_->GetNextTokens().CopyDeviceToCpu()};
}

SpeculativeStats Generator::GetSpeculativeStats() const {
  return strategy_->GetStats();
}

void Generator::RewindToLength(size_t new_length) {
  const auto& model_type = model_->config_->model.type;
  if (model_type == "nemotron_bolt" && new_length != 0)
    throw std::runtime_error("nemotron_bolt: only reset-to-zero rewind is supported");
  // RNNT/TDT/streaming-enc-dec-ASR models (e.g. Moonshine) take the
  // TransducerState path and never create search_, so rewind is unsupported.
  // Fail clearly here before search_ is dereferenced below.
  if (ModelType::IsTransducer(model_type) || ModelType::IsStreamingEncDecASR(model_type))
    throw std::runtime_error("RewindTo is not supported for streaming ASR models (" + model_type + ").");
  if (!state_->SupportsRewind())
    throw std::runtime_error("RewindTo is not supported for " + model_type + ".");
  if (model_type == "whisper" || model_type == "phi3v" || model_type == "decoder-pipeline" ||
      ModelType::IsLFM2(model_type) || model_type == "lfm2_vl" || model_type == "lfm3_vl" ||
      model_type == "lfm2_audio" || model_type == "lfm3_audio")
    throw std::runtime_error("RewindTo is currently not supported for " + model_type + ".");
  const size_t current_length = search_->GetSequenceLength();
  if (new_length > current_length)
    throw std::runtime_error("Cannot rewind to a length greater than the current sequence length");
  if (new_length == current_length)
    return;
  size_t batch_size = search_->params_->search.batch_size;
  if (batch_size > 1 && new_length != 0)
    throw std::runtime_error("RewindToLength must be called with new_length=0 when batch_size > 1");
  if (search_->params_->search.num_beams > 1)
    throw std::runtime_error("RewindToLength is not supported with beam search");
  const int64_t rewound_token_count =
      static_cast<int64_t>(current_length - new_length) *
      static_cast<int64_t>(search_->params_->BatchBeamSize());
  state_->ValidateRewindTo(new_length);
  search_->RewindTo(new_length);
  state_->RewindTo(new_length);
  if (new_length == 0)
    rope_cache_length_ = 0;
  if (guidance_logits_processor_) {
    guidance_logits_processor_->Reset();
  }
  strategy_->Reset();
  computed_logits_ = false;
  last_action_ = Action::rewound;
  generation_telemetry_.OnRewind(rewound_token_count);
}

DeviceSpan<float> Generator::GetLogits() {
  DeviceSpan<float> strategy_logits;
  if (strategy_->TryGetExternalLogits(*this, strategy_logits)) {
    return strategy_logits;
  }
  if (!computed_logits_) {
    auto next_tokens = search_->GetNextTokens();
    if (last_action_ == Action::rewound) {
      if (search_->GetSequenceLength() == 0)
        throw std::runtime_error(
            "GetLogits called with no prior state. Please call AppendTokens, SetLogits, or SetInputs "
            "before calling GetLogits.");
      search_->AppendTokens(next_tokens);
    }
    ComputeLogits(next_tokens, CanGenerateGreedyBlock());
  }
  return search_->GetLogits();
}

void Generator::SnapshotState() {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  state_->SnapshotState(search_->GetSequenceLength());
}

bool Generator::CanCropRecurrentState() const {
  return state_->HasCroppableRecurrentState();
}

int64_t Generator::RecurrentStateWindow() const {
  return state_->RecurrentStateWindow();
}

void Generator::CropToAccepted(size_t new_length, size_t recurrent_position) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  if (new_length > search_->GetSequenceLength())
    throw std::runtime_error("CropToAccepted: new_length exceeds current sequence length");
  state_->ValidateCropToAccepted(new_length, recurrent_position);
  search_->RewindTo(new_length);
  state_->CropToAccepted(new_length, recurrent_position);
  if (guidance_logits_processor_) {
    guidance_logits_processor_->Reset();
  }
  computed_logits_ = false;
  last_action_ = Action::rewound;
}

void Generator::SetHiddenStates(std::shared_ptr<Tensor> hidden_states) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  hidden_states_input_ = std::move(hidden_states);  // keep alive until the feeder copies it
  state_->SetHiddenStates(hidden_states_input_ ? hidden_states_input_->GetOrtTensor() : nullptr);
}

DeviceSpan<int32_t> Generator::GetSequence(size_t index) const {
  return search_->GetSequence(index);
}

}  // namespace Generators
