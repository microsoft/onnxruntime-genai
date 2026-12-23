// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "session_options.h"
#include "interface.h"

#include "models/session_options.h"

#include <string>

namespace Generators::VitisAIExecutionProvider {

namespace {

#if defined(_WIN32)
constexpr const char* kEpLibrary = "onnxruntime_vitisai_ep.dll";
#else
constexpr const char* kEpLibrary = "libonnxruntime_vitisai_ep.so";
#endif

}  // namespace

bool IsRyzenAIMode(const Config::ProviderOptions& provider_options) {
  for (const auto& [key, value] : provider_options.options) {
    if (key == "enable_rmm")
      return value == "1" || value == "true";
  }
  return false;
}

bool IsRyzenAIMode(const Config::SessionOptions& session_options) {
  for (const auto& provider_options : session_options.provider_options) {
    if (NormalizeProviderName(provider_options.name) == "VitisAI")
      return IsRyzenAIMode(provider_options);
  }
  return false;
}

DeviceInterface* ResolveDevice(const Config::SessionOptions& session_options) {
  if (!IsRyzenAIMode(session_options))
    return nullptr;
  auto* device = static_cast<VitisAIInterface*>(GetDeviceInterface(DeviceType::VitisAI));
  return device->HasNpuDevices() ? device : nullptr;
}

void UnregisterExecutionProviderLibrary(const std::function<void()>& unregister) {
  static_cast<VitisAIInterface*>(GetDeviceInterface(DeviceType::VitisAI))->UnregisterLibrary(unregister);
}

DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool /*disable_graph_capture*/,
                                         std::vector<std::shared_ptr<void>>& provider_lifetimes) {
  // These session config entries need to be in place before the EP is appended
  // so both the plugin and legacy append paths see the same configuration.
  session_options.AddConfigEntry("session.inter_op.allow_spinning", "0");
  session_options.AddConfigEntry("session.intra_op.allow_spinning", "0");
  session_options.AddConfigEntry("model_root", config.config_path.string().c_str());

  // RyzenAI mode (enable_rmm=1) on a registered Vitis AI NPU: the VitisAI device appends the EP and allocates from its
  // NPU memory. Without such an NPU, RyzenAI mode keeps the path every Vitis AI session took before: the EP on the CPU
  // device, through the plugin if it is registered, otherwise the built-in provider.
  const bool ryzenai_mode = IsRyzenAIMode(provider_options);
  bool set_up = false;  // RyzenAI mode appended the EP on a Vitis AI NPU.
  DeviceInterface* device = nullptr;
  if (ryzenai_mode) {
    if (g_log.enabled)
      Log("info", "VitisAI: setting up RyzenAI mode");
    auto* vitisai = static_cast<VitisAIInterface*>(GetDeviceInterface(DeviceType::VitisAI));
    if (auto lifetime = vitisai->SetupProvider(session_options, provider_options)) {
      // The sessions these options create use the EP library: their owner keeps the handle while they live.
      provider_lifetimes.push_back(std::move(lifetime));
      set_up = true;
      // A decoder pipeline keeps the CPU as its primary device, as before the VitisAI device: GenAI's pipeline code
      // shares the managed inputs and outputs with the stages only from the CPU, QNN or CUDA device. Its sessions in
      // RyzenAI mode still run the EP on the NPU.
      if (config.model.decoder.pipeline.empty())
        device = vitisai;
    }
    if (g_log.enabled)
      Log("info", set_up ? "VitisAI: RyzenAI mode is set up on the Vitis AI NPU"
                         : "VitisAI: RyzenAI mode found no Vitis AI NPU device");
  }

  // VitisAI does not have a device type specific allocator, so we use CPU
  // as the device type.
  if (!set_up && !AppendExecutionProviderV2(session_options, provider_options,
                                            DeviceType::CPU, "VitisAIExecutionProvider")) {
    try {
      AppendExecutionProviderV1(session_options, provider_options);
    } catch (const std::exception& e) {
      if (!ryzenai_mode)
        throw;
      std::string message = "VitisAI: RyzenAI mode (enable_rmm) found no Vitis AI NPU device. Put ";
      message += kEpLibrary;
      message +=
          " next to onnxruntime-genai, onnxruntime or the application, or register it as \"VitisAIExecutionProvider\" "
          "with OgaRegisterExecutionProviderLibrary (og.register_execution_provider_library in Python). "
          "Adding the built-in Vitis AI EP instead failed: ";
      message += e.what();
      throw std::runtime_error{message};
    }
  }

#if defined(_WIN32)
  if (const auto opt_it = std::find_if(provider_options.options.begin(), provider_options.options.end(),
                                       [](const auto& pair) { return pair.first == "external_ep_libray"; });
      opt_it != provider_options.options.end()) {
    auto lib_name = opt_it->second;
    HMODULE lib = LoadLibrary(lib_name.c_str());
    if (!lib) {
      throw std::runtime_error("Failed to load external EP library: " + lib_name);
    }
    // The library must remain loaded for the lifetime of the process since it
    // provides the EP factory and custom ops used by the ORT session.
    using CreateEpFactoriesFunc = void (*)(void*, const OrtApiBase*, void*, OrtEpFactory**, size_t, size_t*);
    if (const auto func = reinterpret_cast<CreateEpFactoriesFunc>(
            GetProcAddress(lib, "CreateEpFactories"))) {
      OrtEpFactory* factory = nullptr;
      size_t num = 1;

      func(nullptr, OrtGetApiBase(), nullptr, &factory, num, &num);
    }
    fs::path custom_ops_lib_path(lib_name);
    session_options.RegisterCustomOpsLibrary(custom_ops_lib_path.c_str());
  }
#endif  // WIN32

  return device;
}

}  // namespace Generators::VitisAIExecutionProvider
