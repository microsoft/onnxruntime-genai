// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include "generator/generators.h"
#include "config_utils.h"
#include "search.h"
#include "models/model.h"
#include "models/io/kv_cache.h"
#include "models/session_options.h"
#include "interface.h"
#include <filesystem>
#include <memory>
#include <span>
#include <unordered_map>

namespace Generators {
namespace VitisAI {

static constexpr auto ep_name_ = "VitisAIExecutionProvider";
#if defined(_WIN32)
static constexpr auto ep_filename_ = "onnxruntime_vitisai_ep.dll";
#else
static constexpr auto ep_filename_ = "libonnxruntime_vitisai_ep.so";
#endif

static Ort::Allocator* ort_allocator_{};

struct Memory : DeviceBuffer {
  Memory(size_t size) : owned_{true} {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = static_cast<uint8_t*>(ort_allocator_->Alloc(size_in_bytes_));
  }

  Memory(void* p, size_t size) : owned_{false} {
    size_in_bytes_ = size;
    p_cpu_ = p_device_ = static_cast<uint8_t*>(p);
  }

  ~Memory() override {
    if (owned_)
      ort_allocator_->Free(p_device_);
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

  bool owned_;
};

// Tensors on this RMM (host) memory are labeled CPU memory, as on the RyzenAI device. Labeled NPU, any output bound
// to one (present KV) would be written by ONNX Runtime to a temporary and copied over it after the run, undoing the
// EP's in-place KV-cache update.
struct CpuLabeledAllocator : OrtAllocator {
  CpuLabeledAllocator() : OrtAllocator{} {
    version = ORT_API_VERSION;
    OrtAllocator::Alloc = [](OrtAllocator* /*this_*/, size_t size) { return ort_allocator_->Alloc(size); };
    OrtAllocator::Free = [](OrtAllocator* /*this_*/, void* p) { ort_allocator_->Free(p); };
    OrtAllocator::Info = [](const OrtAllocator* this_) -> const OrtMemoryInfo* {
      return static_cast<const CpuLabeledAllocator*>(this_)->info_.get();
    };
  }

  std::unique_ptr<OrtMemoryInfo> info_{OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault)};
};

struct Interface : VitisAIInterface {
  Interface(OrtEnv& env) : env_{env} {
    // Register the EP library on env_ under its standard name: the host may not have registered it, or did so under
    // another name. ORT keys EP-library registration per OrtEnv, so a fresh env needs it registered as well.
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
#endif  // _WIN32

    if (ep_path.empty())
      // fallback to current working directory
      ep_path = std::filesystem::current_path(ec) / ep_filename_;

    // Not found: rely on the host's registration under the standard name; SetupProvider reports if there is none.
    if (!std::filesystem::exists(ep_path, ec))
      return;

    try {
      Ort::RegisterExecutionProviderLibrary(&env_, ep_name_, ep_path.native().c_str());
    } catch (const Ort::Exception& e) {
      const std::string message = e.what();
      if (message.find("already registered") == std::string::npos)
        throw std::runtime_error("Failed to register Vitis AI execution provider library: " + message);
    }
  }

  ~Interface() override {
    // Clear the process-global allocator pointer so a subsequent re-init (new interface on a fresh
    // env) starts from a clean state.
    ort_allocator_ = nullptr;
  }

  void SetupProvider(OrtSessionOptions& session_options, const Config::ProviderOptions& provider_options) override {
    std::vector<const OrtEpDevice*> supported_devices;

    {
      const OrtEpDevice* const* devices = nullptr;
      size_t ndevices = 0;

      Ort::GetEpDevices(&env_, &devices, &ndevices);

      for (const auto& device : std::span{devices, ndevices})
        if (std::string_view{ep_name_} == device->Name() &&
            OrtHardwareDeviceType_NPU == device->Device()->Type())
          supported_devices.push_back(device);
    }

    if (supported_devices.empty())
      throw std::runtime_error{"No Vitis AI devices detected"};

    // Honor device_filtering_options (hardware device id, vendor id, device type), as the plugin path does.
    supported_devices = ApplyDeviceFiltering(provider_options, supported_devices);

    // Model makes the RMM allocator once (EnsureDeviceOrtInit), on the NPUs selected by then, and every later
    // RyzenAI-mode model allocates through it. So once it exists, reject other NPUs, as AMDGPU rejects a second device.
    if (!ort_allocator_)
      allocator_devices_ = supported_devices;
    else if (supported_devices != allocator_devices_)
      throw std::runtime_error{"VitisAI: RyzenAI mode is already set up on other NPUs in this process; all RyzenAI-mode models must select the same NPUs"};

    // this call merges provider_options into session_options
    std::unordered_map<std::string, std::string> ep_options;
    for (const auto& option : provider_options.options)
      ep_options.emplace(option.first, option.second);
    session_options.AppendExecutionProvider_V2(env_, supported_devices, ep_options);
  }

  // The device allocator comes from a session with these options. The Vitis AI EP gives RMM-backed NPU memory only
  // to sessions with enable_rmm=1, so pass that option on.
  void ShapeInitSessionProviderOptions(Config::ProviderOptions& init_options,
                                       const Config::ProviderOptions* user_options) const override {
    if (user_options) {
      for (const auto& opt : user_options->options) {
        if (opt.first == "enable_rmm") {
          init_options.options.emplace_back(opt);
        }
      }
    }
  }

  DeviceType GetType() const override { return DeviceType::VitisAI; }

  void InitOrt(const OrtApi& /*api*/, Ort::Allocator& allocator) override {
    assert(!ort_allocator_);
    ort_allocator_ = &allocator;
  }

  Ort::Allocator& GetAllocator() override {
    return *reinterpret_cast<Ort::Allocator*>(&cpu_labeled_allocator_);
  }

  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return std::make_shared<Memory>(size);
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

  void Synchronize() override {}

 private:
  OrtEnv& env_;                                // The env this interface belongs to; valid until OrtGlobals tears this interface down.
  CpuLabeledAllocator cpu_labeled_allocator_;  // What GetAllocator() returns: the EP's RMM allocator, labeled CPU.
  // The NPUs selected when the RMM allocator was made; see SetupProvider.
  std::vector<const OrtEpDevice*> allocator_devices_;
};

}  // namespace VitisAI

std::unique_ptr<DeviceInterface> CreateVitisAIInterface(OrtEnv& env) {
  return std::make_unique<VitisAI::Interface>(env);
}

}  // namespace Generators
