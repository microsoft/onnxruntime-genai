// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "generator/generators.h"
#include "config_utils.h"
#include "dll_load_error.h"
#include "search.h"
#include "models/model.h"
#include "models/io/kv_cache.h"
#include "models/session_options.h"
#include "interface.h"
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <system_error>
#include <unordered_map>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace Generators {
namespace VitisAI {

static constexpr auto ep_name_ = "VitisAIExecutionProvider";
#if defined(_WIN32)
static constexpr auto ep_filename_ = "onnxruntime_vitisai_ep.dll";
#else
static constexpr auto ep_filename_ = "libonnxruntime_vitisai_ep.so";
#endif

// RMM memory from the RyzenAI-mode allocator (host accessible), or memory this buffer wraps without owning it.
struct Memory : DeviceBuffer {
  // live counts the RMM allocations that are out, so the allocator is never released under one.
  Memory(size_t size, Ort::Allocator& allocator, std::atomic<size_t>& live) : allocator_{&allocator}, live_{&live} {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = static_cast<uint8_t*>(allocator_->Alloc(size_in_bytes_));
    if (p_device_)
      ++*live_;
  }

  Memory(void* p, size_t size) {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = static_cast<uint8_t*>(p);
  }

  ~Memory() override {
    if (allocator_ && p_device_) {
      allocator_->Free(p_device_);
      --*live_;
    }
  }

  const char* GetType() const override { return "VitisAI"; }

  void AllocateCpu() override {}
  void CopyDeviceToCpu() override {}
  void CopyCpuToDevice() override {}

  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    CopyThroughCpu(*this, begin_dest, source, begin_source, size_in_bytes);
  }

  void Zero() override {
    memset(p_device_, 0, size_in_bytes_);
  }

  Ort::Allocator* allocator_{};  // Owns p_device_; null if this buffer wraps memory it does not own.
  std::atomic<size_t>* live_{};  // The interface's count of RMM allocations out; set with allocator_.
};

// The RMM allocator with its tensors labeled CPU memory, as on the RyzenAI device. Labeled NPU, any output bound to
// one (present KV) would be written by ONNX Runtime to a temporary and copied over it after the run, undoing the EP's
// in-place KV-cache update. Counts its allocations in live, as Memory does.
struct CpuLabeledAllocator : OrtAllocator {
  CpuLabeledAllocator(Ort::Allocator& rmm_allocator, std::atomic<size_t>& live)
      : OrtAllocator{}, rmm_allocator_{rmm_allocator}, live_{live} {
    version = ORT_API_VERSION;
    OrtAllocator::Alloc = [](OrtAllocator* this_, size_t size) {
      auto& self = *static_cast<CpuLabeledAllocator*>(this_);
      void* p = self.rmm_allocator_.Alloc(size);
      if (p)
        ++self.live_;
      return p;
    };
    OrtAllocator::Free = [](OrtAllocator* this_, void* p) {
      auto& self = *static_cast<CpuLabeledAllocator*>(this_);
      if (!p)
        return;
      self.rmm_allocator_.Free(p);
      --self.live_;
    };
    OrtAllocator::Info = [](const OrtAllocator* this_) -> const OrtMemoryInfo* {
      return static_cast<const CpuLabeledAllocator*>(this_)->info_.get();
    };
  }

  Ort::Allocator& rmm_allocator_;
  std::atomic<size_t>& live_;
  std::unique_ptr<OrtMemoryInfo> info_{OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)};
};

struct Interface : VitisAIInterface {
  Interface(OrtEnv& env) : env_{env} {}

  bool HasNpuDevices() override {
    std::scoped_lock lock{mutex_};
    return !FindNpuDevices().empty();
  }

  std::shared_ptr<void> SetupProvider(OrtSessionOptions& session_options,
                                      const Config::ProviderOptions& provider_options) override {
    std::vector<const OrtEpDevice*> devices;
    {
      // One lock covers finding the NPUs, checking the selection and making the allocator, so loads on several threads
      // register the EP library and make the allocator once.
      std::scoped_lock lock{mutex_};
      devices = FindNpuDevices();
      if (devices.empty())
        return nullptr;

      // Honor device_filtering_options (hardware device id, vendor id, device type), as the plugin path does. A filter
      // that matches no NPU throws here rather than falling back.
      devices = ApplyDeviceFiltering(provider_options, devices);

      // Every RyzenAI-mode session allocates through one RMM allocator, made with the first such session on its NPUs.
      // A later session, whether a pipeline stage or another model, must select the same NPUs, as AMDGPU rejects a
      // second device.
      if (!allocator_)
        CreateAllocator(devices);
      else if (devices != allocator_devices_)
        throw std::runtime_error{"VitisAI: RyzenAI mode is already set up on other NPUs in this process; all RyzenAI-mode sessions must select the same NPUs"};

      // Counted under the lock UnregisterLibrary takes, so the library cannot go between this setup and the session
      // these options create.
      ++live_users_;
    }
    // Uncounts it when released, or right away if making the handle throws.
    std::shared_ptr<void> lifetime{this, [](Interface* self) { self->RemoveUser(); }};

    // this call merges provider_options into session_options
    std::unordered_map<std::string, std::string> ep_options;
    for (const auto& option : provider_options.options)
      ep_options.emplace(option.first, option.second);
    session_options.AppendExecutionProvider_V2(env_, devices, ep_options);
    return lifetime;
  }

  DeviceType GetType() const override { return DeviceType::VitisAI; }

  // SetupProvider makes this device's allocator, so EnsureDeviceOrtInit makes none (UsesInitSessionAllocator) and
  // never calls InitOrt.
  bool UsesInitSessionAllocator() const override { return false; }
  void InitOrt(const OrtApi& /*api*/, Ort::Allocator& /*allocator*/) override {}

  // The RMM memory is host accessible, so the model's inputs live on this device and the CPU updates them in place.
  DeviceInterface* GetHostAccessibleDevice() override { return this; }

  // The host-accessible NPU memory the Vitis AI EP registers, on the device id the EP reported for the selected NPU.
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    OrtMemoryInfo* p = nullptr;
    Ort::ThrowOnError(Ort::api->CreateMemoryInfo_V2("VitisAINpuAllocator", OrtMemoryInfoDeviceType_NPU,
                                                    /*vendor_id*/ 0x1022, allocator_device_id_,
                                                    OrtDeviceMemoryType_HOST_ACCESSIBLE, /*alignment*/ 4096,
                                                    OrtDeviceAllocator, &p));
    return std::unique_ptr<OrtMemoryInfo>{p};
  }

  Ort::Allocator& GetAllocator() override {
    if (!cpu_labeled_allocator_)
      throw std::runtime_error{"VitisAI: no RyzenAI-mode session is set up"};
    // DeviceInterface hands out Ort::Allocator, GenAI's method-only view of an OrtAllocator (it cannot be constructed;
    // every allocator from ONNX Runtime is viewed the same way). Tensor creation takes it back as an OrtAllocator&.
    return *static_cast<Ort::Allocator*>(static_cast<OrtAllocator*>(cpu_labeled_allocator_.get()));
  }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    if (!allocator_)
      throw std::runtime_error{"VitisAI: no RyzenAI-mode session is set up"};
    return std::make_shared<Memory>(size, *allocator_, live_allocations_);
  }

  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
    return std::make_shared<Memory>(p, size);
  }

  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override { return std::make_unique<GreedySearch_Cpu>(params); }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override { return std::make_unique<BeamSearch_Cpu>(params); }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return CreateStandardKeyValueCache(state);
  }

  int GetKeyValueCacheQuantizationBits(const Config::SessionOptions& session_options) const override {
    return GetKvCacheQuantizationBits(session_options, to_string(GetType()));
  }

  // kv_cache_block_size from the VitisAI provider options, as the RyzenAI device reads it from its own.
  size_t GetKeyValueCacheBlockSize(const Config::SessionOptions& session_options) const override {
    return GetKvCacheBlockSize(session_options, to_string(GetType()));
  }

  void Synchronize() override {}

  void UnregisterLibrary(const std::function<void()>& unregister) override {
    std::scoped_lock lock{mutex_};
    if (live_users_ > 0 || live_allocations_ > 0)
      throw std::runtime_error{std::string{"VitisAI: the execution provider library \""} + ep_name_ +
                               "\" is still in use by RyzenAI-mode sessions or their tensors, so it stays "
                               "registered. Destroy the models using it, then unregister it."};
    ReleaseAllocator();
    unregister();
  }

 private:
  // Releases a handle from SetupProvider.
  void RemoveUser() {
    std::scoped_lock lock{mutex_};
    --live_users_;
  }

  // Releases the RMM allocator and then the session that owns it, while their library is still loaded, and forgets the
  // NPUs, so the next RyzenAI-mode session makes them again. Callers hold mutex_.
  void ReleaseAllocator() {
    cpu_labeled_allocator_.reset();
    allocator_.reset();
    allocator_session_.reset();
    allocator_devices_.clear();
    allocator_device_id_ = 0;
  }

  // The registered Vitis AI NPU devices, whether the host or genai registered the EP library. With none, first registers
  // the library if genai finds it. This runs for every RyzenAI-mode session, so a load that found no device does not
  // keep a later one from finding it. Callers hold mutex_.
  std::vector<const OrtEpDevice*> FindNpuDevices() {
    auto devices = RegisteredNpuDevices();
    if (devices.empty() && RegisterEpLibrary())
      devices = RegisteredNpuDevices();
    return devices;
  }

  std::vector<const OrtEpDevice*> RegisteredNpuDevices() const {
    const OrtEpDevice* const* devices = nullptr;
    size_t ndevices = 0;

    Ort::GetEpDevices(&env_, &devices, &ndevices);

    std::vector<const OrtEpDevice*> npu_devices;
    for (const auto& device : std::span{devices, ndevices})
      if (std::string_view{ep_name_} == device->Name() &&
          OrtHardwareDeviceType_NPU == device->Device()->Type())
        npu_devices.push_back(device);
    return npu_devices;
  }

  // Registers the EP library on env_ under its standard name if genai finds it: next to onnxruntime-genai, onnxruntime
  // or the executable, or in the working directory. Returns false if it finds none.
  bool RegisterEpLibrary() {
    std::error_code ec;
    std::filesystem::path ep_path;

#if defined(_WIN32)
    const auto get_hmod_for_method = [](LPCVOID func) -> HMODULE {
      MEMORY_BASIC_INFORMATION mbi;

      if (VirtualQuery(func, &mbi, sizeof(mbi)) && mbi.AllocationBase)
        return (HMODULE)mbi.AllocationBase;

      return nullptr;
    };

    const auto find_next_to_module = [&](HMODULE hmod) -> std::filesystem::path {
      wchar_t buffer[MAX_PATH + 1] = {0};
      const auto len = sizeof(buffer) / sizeof(buffer[0]);

      if (GetModuleFileNameW(hmod, buffer, len))
        if (const auto dir = std::filesystem::path{buffer}.remove_filename(); !dir.empty())
          if (auto path = dir / ep_filename_; std::filesystem::exists(path, ec))
            return path;

      return {};
    };

    // check next to onnxruntime-genai.dll (use CreateVitisAIInterface as module-address marker)
    if (const auto hmod = get_hmod_for_method(CreateVitisAIInterface))
      ep_path = find_next_to_module(hmod);

    if (ep_path.empty())
      // check next to onnxruntime.dll
      if (const auto hmod = get_hmod_for_method(Ort::api->RegisterExecutionProviderLibrary))
        ep_path = find_next_to_module(hmod);

    if (ep_path.empty())
      // check next to current executable
      if (const auto hmod = GetModuleHandleA(NULL))
        ep_path = find_next_to_module(hmod);
#else
    // dladdr gives the file of the module that holds an address, as the CUDA EP uses it to find its plugin
    const auto find_next_to_module_of = [&](const void* address) -> std::filesystem::path {
      Dl_info info{};
      if (dladdr(address, &info) == 0 || info.dli_fname == nullptr)
        return {};
      auto path = std::filesystem::path{info.dli_fname}.parent_path() / ep_filename_;
      return std::filesystem::exists(path, ec) ? path : std::filesystem::path{};
    };

    // check next to libonnxruntime-genai (use CreateVitisAIInterface as module-address marker)
    ep_path = find_next_to_module_of(reinterpret_cast<const void*>(&CreateVitisAIInterface));

    if (ep_path.empty())
      // check next to libonnxruntime
      ep_path = find_next_to_module_of(reinterpret_cast<const void*>(Ort::api->RegisterExecutionProviderLibrary));

    if (ep_path.empty()) {
      // check next to the current executable (where /proc/self/exe exists)
      const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
      if (!ec) {
        auto path = exe.parent_path() / ep_filename_;
        if (std::filesystem::exists(path, ec))
          ep_path = std::move(path);
      }
    }
#endif  // _WIN32

    if (ep_path.empty())
      // fallback to current working directory
      ep_path = std::filesystem::current_path(ec) / ep_filename_;

    if (!std::filesystem::exists(ep_path, ec))
      return false;

    // Load the library once before registering it, as OgaRegisterExecutionProviderLibrary does (see CanLoadLibrary),
    // so one that cannot load or initialize fails here instead of in ONNX Runtime's registration, which can leave a
    // half-registered library that crashes at environment teardown. CanLoadLibrary takes a narrow path; a path the
    // narrow encoding cannot represent is registered without this check, as before.
    std::string library;
    try {
      library = ep_path.string();
    } catch (const std::system_error&) {
    }
    if (!library.empty() && !CanLoadLibrary(library.c_str()))
      throw std::runtime_error("Failed to register Vitis AI execution provider library: " +
                               DetermineLoadLibraryError(library.c_str()));

    try {
      Ort::RegisterExecutionProviderLibrary(&env_, ep_name_, ep_path.native().c_str());
    } catch (const Ort::Exception& e) {
      const std::string message = e.what();
      if (message.find("already registered") == std::string::npos)
        throw std::runtime_error("Failed to register Vitis AI execution provider library: " + message);
    }
    return true;
  }

  // Makes the RMM allocator on these NPUs. The EP gives RMM-backed NPU memory only to sessions with enable_rmm=1, so a
  // trivial session with that option owns it, and the allocator uses the memory the EP registered for the first NPU.
  void CreateAllocator(const std::vector<const OrtEpDevice*>& devices) {
    const OrtMemoryInfo* memory_info = devices.front()->GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
    if (!memory_info)
      throw std::runtime_error{"VitisAI: the Vitis AI EP registers no host-accessible NPU memory for RyzenAI mode"};

    auto session_options = OrtSessionOptions::Create();
    session_options->SetLogSeverityLevel(ORT_LOGGING_LEVEL_ERROR);  // Errors only, as for Model's other init sessions
    session_options->AppendExecutionProvider_V2(env_, devices, {{"enable_rmm", "1"}});
    const auto trivial_model = GetTrivialModel();
    auto session = OrtSession::Create(env_, trivial_model.data(), trivial_model.size(), session_options.get());
    auto allocator = Ort::Allocator::Create(*session, *memory_info);
    if (!allocator)
      throw std::runtime_error{"VitisAI: failed to create the RMM allocator"};
    auto cpu_labeled_allocator = std::make_unique<CpuLabeledAllocator>(*allocator, live_allocations_);
    auto allocator_devices = devices;

    // Stored only once everything above succeeded, so a failure leaves nothing behind and the next session retries.
    allocator_devices_ = std::move(allocator_devices);
    allocator_device_id_ = memory_info->GetDeviceId();
    allocator_session_ = std::move(session);
    allocator_ = std::move(allocator);
    cpu_labeled_allocator_ = std::move(cpu_labeled_allocator);
  }

  OrtEnv& env_;  // The env this interface belongs to; valid until OrtGlobals tears this interface down.

  // RyzenAI-mode state, set once by CreateAllocator under mutex_, which also serializes finding the NPUs. The session is
  // declared before the allocators that use it, so they are destroyed first.
  std::mutex mutex_;
  std::vector<const OrtEpDevice*> allocator_devices_;  // The NPUs the allocator was made on.
  int allocator_device_id_{};                          // The device id the EP reported for the allocator's memory.
  std::unique_ptr<OrtSession> allocator_session_;      // The session whose EP owns the RMM memory.
  std::unique_ptr<Ort::Allocator> allocator_;          // The EP's RMM allocator.
  // What GetAllocator() returns: allocator_, with its tensors labeled CPU memory.
  std::unique_ptr<CpuLabeledAllocator> cpu_labeled_allocator_;
  int live_users_{};                        // Handles from SetupProvider not yet released, under mutex_.
  std::atomic<size_t> live_allocations_{};  // RMM allocations out, through Memory or cpu_labeled_allocator_.
};

}  // namespace VitisAI

std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env) {
  return std::make_unique<VitisAI::Interface>(env);
}

}  // namespace Generators
