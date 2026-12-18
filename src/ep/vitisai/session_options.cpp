// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "session_options.h"
#include "interface.h"

#include "models/session_options.h"

namespace Generators::VitisAIExecutionProvider {

bool IsRyzenAIMode(const Config::ProviderOptions& provider_options) {
  for (const auto& [key, value] : provider_options.options) {
    if (key == "enable_rmm" && (value == "1" || value == "true"))
      return true;
  }
  return false;
}

bool IsRyzenAIMode(const Config::SessionOptions& session_options) {
  for (const auto& provider_options : session_options.provider_options) {
    if (NormalizeProviderName(provider_options.name) == "VitisAI" && IsRyzenAIMode(provider_options))
      return true;
  }
  return false;
}

DeviceInterface* AppendExecutionProvider(OrtSessionOptions& session_options,
                                         const Config::ProviderOptions& provider_options,
                                         const Config& config,
                                         bool /*disable_graph_capture*/) {
  // These session config entries need to be in place before the EP is appended
  // so both the plugin and legacy append paths see the same configuration.
  session_options.AddConfigEntry("session.inter_op.allow_spinning", "0");
  session_options.AddConfigEntry("session.intra_op.allow_spinning", "0");
  session_options.AddConfigEntry("model_root", config.config_path.string().c_str());

  // RyzenAI mode (enable_rmm=1): the VitisAI device registers the EP and allocates from its NPU memory.
  DeviceInterface* device = nullptr;
  if (IsRyzenAIMode(provider_options)) {
    device = GetDeviceInterface(DeviceType::VitisAI);
    static_cast<VitisAIInterface*>(device)->SetupProvider(session_options, provider_options);
  }

  // VitisAI does not have a device type specific allocator, so we use CPU
  // as the device type.
  if (!device && !AppendExecutionProviderV2(session_options, provider_options,
                                            DeviceType::CPU, "VitisAIExecutionProvider")) {
    AppendExecutionProviderV1(session_options, provider_options);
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
