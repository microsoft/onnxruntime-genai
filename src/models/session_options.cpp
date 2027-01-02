// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "session_options.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <unordered_map>

#include "ep/cuda/session_options.h"
#include "ep/dml/session_options.h"
#include "ep/nvtensorrtrtx/session_options.h"
#include "ep/openvino/session_options.h"
#include "ep/qnn/session_options.h"
#include "ep/ryzenai/session_options.h"
#include "ep/amdgpu/session_options.h"
#include "ep/vitisai/session_options.h"
#include "ep/webgpu/session_options.h"

namespace Generators {

// Each execution provider has a dedicated AppendExecutionProvider function in its
// own src/<provider>/session_options.cpp file. The dispatch table in
// SetProviderSessionOptions (below) maps provider names to these functions.
// Providers that are not in the dispatch table are treated as generic and
// attempted via V2 (plugin) then V1 (legacy) API paths.

bool HasDeviceFiltering(const Config::ProviderOptions& provider_options) {
  const auto& filtering_options = provider_options.device_filtering_options;
  return filtering_options &&
         (filtering_options->hardware_device_id ||
          filtering_options->hardware_vendor_id ||
          filtering_options->hardware_device_type);
}

std::vector<const OrtEpDevice*> ApplyDeviceFiltering(const Config::ProviderOptions& provider_options,
                                                     const std::vector<const OrtEpDevice*>& devices) {
  if (!HasDeviceFiltering(provider_options)) {
    return devices;
  }
  const auto& filtering_options = provider_options.device_filtering_options;

  std::vector<const OrtEpDevice*> filtered_devices;

  for (const auto* device : devices) {
    bool match = true;
    auto* ort_device = device->Device();

    if (filtering_options->hardware_device_id &&
        ort_device->DeviceId() != *filtering_options->hardware_device_id) {
      match = false;
    }

    if (filtering_options->hardware_vendor_id &&
        ort_device->VendorId() != *filtering_options->hardware_vendor_id) {
      match = false;
    }

    if (filtering_options->hardware_device_type &&
        ort_device->Type() != *filtering_options->hardware_device_type) {
      match = false;
    }

    if (match) {
      filtered_devices.push_back(device);
    }
  }

  if (filtered_devices.empty()) {
    std::string error_msg = "No devices matched the filtering criteria specified in provider options. Filter criteria:";
    if (filtering_options->hardware_device_id) {
      error_msg += " hardware_device_id=" + std::to_string(*filtering_options->hardware_device_id);
    }
    if (filtering_options->hardware_vendor_id) {
      error_msg += " hardware_vendor_id=" + std::to_string(*filtering_options->hardware_vendor_id);
    }
    if (filtering_options->hardware_device_type) {
      error_msg += " hardware_device_type=" + std::to_string(static_cast<int>(*filtering_options->hardware_device_type));
    }
    error_msg += ". Available devices:";
    for (const auto* device : devices) {
      auto* ort_device = device->Device();
      error_msg += " [device_id=" + std::to_string(ort_device->DeviceId()) +
                   ", vendor_id=" + std::to_string(ort_device->VendorId()) +
                   ", type=" + std::to_string(static_cast<int>(ort_device->Type())) + "]";
    }
    error_msg += ". Verify that the device filtering options in genai_config.json match an available device.";
    throw std::runtime_error(error_msg);
  }
  return filtered_devices;
}

// Helper to check if a provider is registered and get all matching EP devices
std::vector<const OrtEpDevice*> FindRegisteredEpDevices(const std::string& ep_name) {
  auto device_ptrs = GetOrtEnv().GetEpDevices();
  std::vector<const OrtEpDevice*> ep_devices_ptrs;
  for (auto* device : device_ptrs) {
    if (device->Name() == ep_name) {
      ep_devices_ptrs.push_back(device);
    }
  }
  return ep_devices_ptrs;
}

std::string GetCudaDeviceIdMetadata(const OrtEpDevice* device) {
  const auto read_id = [](const OrtKeyValuePairs* kv, std::string_view name) -> std::string {
    if (!kv) return {};
    const char* const* keys = nullptr;
    const char* const* vals = nullptr;
    size_t n = 0;
    Ort::GetKeyValuePairs(kv, &keys, &vals, &n);
    for (size_t i = 0; i < n; ++i) {
      if (keys[i] && vals[i] && std::string_view(keys[i]) == name) return vals[i];
    }
    return {};
  };
  auto id = read_id(Ort::GetEpDeviceMetadata(device), "cuda_device_id");
  if (!id.empty()) return id;
  return read_id(Ort::api->EpDevice_EpOptions(device), "device_id");
}

size_t SelectCudaDeviceIndex(const std::vector<std::string>& cuda_device_ids,
                             const std::optional<std::string>& requested_id,
                             bool hardware_filtered) {
  if (cuda_device_ids.empty()) {
    throw std::runtime_error("No CUDA execution provider device is available.");
  }

  const std::string wanted = requested_id ? *requested_id : std::string("0");
  for (size_t i = 0; i < cuda_device_ids.size(); ++i) {
    if (cuda_device_ids[i] == wanted) return i;
  }
  if (!requested_id) {
    // No explicit device_id: CUDA's default device 0 is not among the candidates (a hardware filter excluded it, or the
    // plugin reports no cuda_device_id), so the first device that survived filtering is the one to use.
    return 0;
  }

  std::string available = "[";
  for (size_t i = 0; i < cuda_device_ids.size(); ++i) {
    if (i > 0) available += ", ";
    available += cuda_device_ids[i].empty() ? "<not reported>" : cuda_device_ids[i];
  }
  available += "]";
  throw std::runtime_error(
      "CUDA execution provider device_id=" + *requested_id + " does not match any available device; available cuda_device_id values: " +
      available + (hardware_filtered ? " (after applying device_filtering_options, which takes precedence over device_id)" : "") +
      ". Set device_id to one of the available values" +
      (hardware_filtered ? " or adjust the device filtering options" : "") + ".");
}

// If an execution provider is plugged-in via the registered plugin mechanism,
// this function appends the provider using the V2 API.
// Returns true if the provider was appended via the plugin path, false if the
// provider is not registered.
bool AppendExecutionProviderV2(
    OrtSessionOptions& session_options,
    const Config::ProviderOptions& provider_options,
    DeviceType device_type,
    const std::string& ep_name) {
  auto ep_devices_ptrs = FindRegisteredEpDevices(ep_name);
  if (ep_devices_ptrs.empty()) return false;  // Not registered

  std::unordered_map<std::string, std::string> options;
  for (auto& option : provider_options.options) {
    options.insert(option);
  }

  auto filtered_ep_device_ptrs = ApplyDeviceFiltering(provider_options, ep_devices_ptrs);
  if (device_type == DeviceType::CUDA) {
    // Match the requested CUDA device_id against the plugin's CUDA ordinal because GetEpDevices() enumerates
    // multi-GPU cards in sysfs order rather than CUDA device_id order.
    std::optional<std::string> requested_id;
    if (auto it = options.find("device_id"); it != options.end() && !it->second.empty()) {
      requested_id = it->second;
    }
    std::vector<std::string> cuda_device_ids;
    cuda_device_ids.reserve(filtered_ep_device_ptrs.size());
    for (const auto* dev : filtered_ep_device_ptrs) {
      cuda_device_ids.push_back(GetCudaDeviceIdMetadata(dev));
    }
    const size_t selected = SelectCudaDeviceIndex(cuda_device_ids, requested_id, HasDeviceFiltering(provider_options));
    filtered_ep_device_ptrs = {filtered_ep_device_ptrs[selected]};
  } else if (device_type == DeviceType::WEBGPU ||
             device_type == DeviceType::NvTensorRtRtx) {
    // WebGPU and NvTensorRtRtx EP factories currently only support one device at a time.
    filtered_ep_device_ptrs = {filtered_ep_device_ptrs.front()};
  }

  session_options.AppendExecutionProvider_V2(GetOrtEnv(), filtered_ep_device_ptrs, options);
  return true;
}

void AppendExecutionProviderV1(OrtSessionOptions& session_options,
                               const Config::ProviderOptions& provider_options) {
  std::vector<const char*> keys, values;
  for (auto& option : provider_options.options) {
    keys.emplace_back(option.first.c_str());
    values.emplace_back(option.second.c_str());
  }
  session_options.AppendExecutionProvider(provider_options.name.c_str(), keys.data(),
                                          values.data(), keys.size());
}

void NormalizeSessionOptionsProviderNames(Config::SessionOptions& session_options) {
  for (auto& provider : session_options.providers) {
    provider = std::string(NormalizeProviderName(provider));
  }
  for (auto& provider_options : session_options.provider_options) {
    provider_options.name = std::string(NormalizeProviderName(provider_options.name));
  }
}

const Config::ProviderOptions* FindInitSessionProviderOptions(const Config& config,
                                                              std::string_view provider_name) {
  const auto normalized_provider = NormalizeProviderName(provider_name);
  auto find_in_session_options = [&normalized_provider](
                                     const Config::SessionOptions& options,
                                     bool require_active_provider) -> const Config::ProviderOptions* {
    if (require_active_provider) {
      const bool is_active = std::any_of(
          options.providers.begin(), options.providers.end(),
          [&normalized_provider](const std::string& p) {
            return NormalizeProviderName(p) == normalized_provider;
          });
      if (!is_active) {
        return nullptr;
      }
    }
    const auto it = std::find_if(
        options.provider_options.begin(), options.provider_options.end(),
        [&normalized_provider](const Config::ProviderOptions& po) {
          return NormalizeProviderName(po.name) == normalized_provider;
        });
    return it != options.provider_options.end() ? &*it : nullptr;
  };

  if (const auto* decoder_options = find_in_session_options(
          config.model.decoder.session_options, /*require_active_provider=*/true)) {
    return decoder_options;
  }
  if (config.model.encoder.session_options.has_value()) {
    return find_in_session_options(*config.model.encoder.session_options,
                                   /*require_active_provider=*/false);
  }
  return nullptr;
}

DeviceInterface* ResolveSessionDevice(const Config::SessionOptions& session_options,
                                      bool is_primary_session_options) {
  std::vector<std::string> providers_list;
  providers_list.reserve(session_options.providers.size() +
                         (is_primary_session_options ? 0 : session_options.provider_options.size()));
  for (const auto& provider : session_options.providers) {
    providers_list.emplace_back(NormalizeProviderName(provider));
  }
  if (!is_primary_session_options) {
    for (const auto& provider_options : session_options.provider_options) {
      std::string normalized(NormalizeProviderName(provider_options.name));
      if (std::find(providers_list.begin(), providers_list.end(), normalized) == providers_list.end()) {
        providers_list.push_back(std::move(normalized));
      }
    }
  }

  DeviceInterface* device{};
  for (const auto& provider : providers_list) {
    DeviceInterface* candidate{};
    if (provider == "AMDGPU") {
      candidate = GetDeviceInterface(DeviceType::AMDGPU);
    } else if (provider == "cuda") {
      candidate = GetDeviceInterface(DeviceType::CUDA);
    } else if (provider == "DML") {
      candidate = GetDeviceInterface(DeviceType::DML);
    } else if (provider == "NvTensorRtRtx") {
      candidate = GetDeviceInterface(DeviceType::NvTensorRtRtx);
    } else if (provider == "OpenVINO") {
      candidate = GetDeviceInterface(DeviceType::OpenVINO);
    } else if (provider == "RyzenAI") {
      candidate = GetDeviceInterface(DeviceType::RyzenAI);
    } else if (provider == "VitisAI") {
      // The VitisAI device in RyzenAI mode on a registered Vitis AI NPU, else the CPU device (see ResolveDevice).
      candidate = VitisAIExecutionProvider::ResolveDevice(session_options);
    } else if (provider == "WebGPU") {
      candidate = GetDeviceInterface(DeviceType::WEBGPU);
    }
    device = SelectPrimarySessionDevice(device, candidate);
  }
  return device ? device : GetDeviceInterface(DeviceType::CPU);
}

DeviceInterface* SelectPrimarySessionDevice(DeviceInterface* selected_device,
                                            DeviceInterface* candidate_device) {
  return selected_device ? selected_device : candidate_device;
}

namespace {

using AppendExecutionProviderFn = DeviceInterface* (*)(OrtSessionOptions&,
                                                       const Config::ProviderOptions&,
                                                       const Config&,
                                                       bool,
                                                       std::vector<std::shared_ptr<void>>&);

// The dispatch table entry for a provider's AppendExecutionProvider that keeps nothing alive for its sessions.
template <DeviceInterface* (*AppendExecutionProvider)(OrtSessionOptions&, const Config::ProviderOptions&,
                                                      const Config&, bool)>
DeviceInterface* AppendWithoutLifetime(OrtSessionOptions& session_options,
                                       const Config::ProviderOptions& provider_options,
                                       const Config& config,
                                       bool disable_graph_capture,
                                       std::vector<std::shared_ptr<void>>& /*provider_lifetimes*/) {
  return AppendExecutionProvider(session_options, provider_options, config, disable_graph_capture);
}

}  // namespace

DeviceInterface* SetProviderSessionOptions(OrtSessionOptions& session_options,
                                           const std::vector<std::string>& providers,
                                           const std::vector<Config::ProviderOptions>& provider_options_list,
                                           bool is_primary_session_options,
                                           const Config& config,
                                           bool disable_graph_capture,
                                           std::vector<std::shared_ptr<void>>* provider_lifetimes) {
  // CPU EP is always implicitly registered — no action needed.
  // Throws if users attempt to set provider options (which would be silently lost).
  static auto CPUAppendExecutionProvider = [](OrtSessionOptions&,
                                              const Config::ProviderOptions& provider_options,
                                              const Config&,
                                              bool,
                                              std::vector<std::shared_ptr<void>>&) -> DeviceInterface* {
    if (!provider_options.options.empty()) {
      throw std::runtime_error(
          "CPU execution provider does not support provider options. "
          "CPU is always available as the default fallback and does not need to be explicitly registered. "
          "Remove the CPU provider entry and its options from your configuration.");
    }
    return nullptr;
  };

  // Dispatch table: maps provider name (as it appears in genai_config.json) to
  // the corresponding provider-specific AppendExecutionProvider function.
  static const std::unordered_map<std::string, AppendExecutionProviderFn> append_execution_provider{
      {"AMDGPU", AppendWithoutLifetime<AMDGPUExecutionProvider::AppendExecutionProvider>},
      {"CPU", CPUAppendExecutionProvider},
      {"cuda", AppendWithoutLifetime<CUDAExecutionProvider::AppendExecutionProvider>},
      {"DML", AppendWithoutLifetime<DMLExecutionProvider::AppendExecutionProvider>},
      {"NvTensorRtRtx", AppendWithoutLifetime<NvTensorRtRtxExecutionProvider::AppendExecutionProvider>},
      {"OpenVINO", AppendWithoutLifetime<OpenVINOExecutionProvider::AppendExecutionProvider>},
      {"RyzenAI", AppendWithoutLifetime<RyzenAIExecutionProvider::AppendExecutionProvider>},
      {"QNN", AppendWithoutLifetime<QNNExecutionProvider::AppendExecutionProvider>},
      {"VitisAI", VitisAIExecutionProvider::AppendExecutionProvider},
      {"WebGPU", AppendWithoutLifetime<WebGPUExecutionProvider::AppendExecutionProvider>},
  };

  // Where the providers add their lifetime handles: the caller's, or one released on return.
  std::vector<std::shared_ptr<void>> released_lifetimes;
  auto& lifetimes = provider_lifetimes ? *provider_lifetimes : released_lifetimes;

  DeviceInterface* device{};

  auto providers_list = providers;
  if (!is_primary_session_options) {
    // Providers specified in a non-primary provider options list are added
    // to the primary providers. They are considered immutable and implicitly
    // added as providers.
    for (const auto& provider_options : provider_options_list) {
      if (std::find(providers_list.begin(), providers_list.end(), provider_options.name) == providers_list.end()) {
        providers_list.push_back(provider_options.name);
      }
    }
  }

  for (const auto& provider : providers_list) {
    auto provider_options_it = std::find_if(provider_options_list.begin(), provider_options_list.end(),
                                            [&provider](const Config::ProviderOptions& po) { return po.name == provider; });

    if (provider_options_it == provider_options_list.end()) {
      throw std::runtime_error("Provider options not found for provider: " + provider);
    }
    const auto& provider_options = *provider_options_it;

    const auto append_provider_it = append_execution_provider.find(provider_options.name);
    if (append_provider_it != append_execution_provider.end()) {
      auto session_device =
          append_provider_it->second(session_options, provider_options, config, disable_graph_capture, lifetimes);
      if (is_primary_session_options) {
        device = SelectPrimarySessionDevice(device, session_device);
      }
    } else {
      if (!AppendExecutionProviderV2(session_options, provider_options,
                                     DeviceType::CPU, provider_options.name)) {
        AppendExecutionProviderV1(session_options, provider_options);
      }
    }
  }

  return device;
}

void UnregisterExecutionProviderLibrary(const char* registration_name) {
  using UnregisterHookFn = void (*)(const std::function<void()>& unregister);

  // The unregister hooks of providers that keep something from their EP library, by the name it is registered under.
  static const std::unordered_map<std::string_view, UnregisterHookFn> unregister_hooks{
      {"VitisAIExecutionProvider", VitisAIExecutionProvider::UnregisterExecutionProviderLibrary},
  };

  // Before first use or after OgaShutdown GenAI keeps nothing from any EP library, so skip the provider hooks (they
  // would re-create GenAI's globals) and unregister from ONNX Runtime's process-wide environment, which a host may
  // still hold.
  auto* env = TryGetOrtEnv();
  if (!env) {
    auto transient_env = CreateTransientOrtEnv();
    Ort::UnregisterExecutionProviderLibrary(transient_env.get(), registration_name);
    return;
  }

  const auto unregister = [&] { Ort::UnregisterExecutionProviderLibrary(env, registration_name); };
  const auto hook = registration_name ? unregister_hooks.find(registration_name) : unregister_hooks.end();
  if (hook != unregister_hooks.end())
    hook->second(unregister);
  else
    unregister();
}

std::string ClampMoeOffloadCpuThreads(std::string_view value, unsigned int max_cpu_threads) {
  if (max_cpu_threads == 0) {
    return std::string{value};
  }
  auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  size_t begin = 0;
  size_t end = value.size();
  while (begin < end && is_ws(value[begin])) ++begin;
  while (end > begin && is_ws(value[end - 1])) --end;
  if (begin == end) {
    return std::string{value};
  }
  int64_t requested = 0;
  const char* first = value.data() + begin;
  const char* last = value.data() + end;
  const auto [ptr, ec] = std::from_chars(first, last, requested);
  if (ec != std::errc{} || ptr != last || requested <= 0) {
    return std::string{value};
  }
  if (static_cast<uint64_t>(requested) > static_cast<uint64_t>(max_cpu_threads)) {
    return std::to_string(max_cpu_threads);
  }
  return std::string{value};
}

}  // namespace Generators
