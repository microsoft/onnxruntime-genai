// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "generator/generators.h"

namespace Generators {

// Filters a list of EP devices according to the device_filtering_options specified
// in provider_options (hardware_device_id, hardware_vendor_id, hardware_device_type).
// Returns the full list unchanged if no filtering criteria are set.
// Throws std::runtime_error if criteria are set but no devices match.
std::vector<const OrtEpDevice*> ApplyDeviceFiltering(const Config::ProviderOptions& provider_options,
                                                     const std::vector<const OrtEpDevice*>& devices);

// True when provider_options sets at least one hardware filtering criterion.
bool HasDeviceFiltering(const Config::ProviderOptions& provider_options);

// Returns EpMetadata["cuda_device_id"], falling back to the plugin's EpOptions["device_id"].
// Returns an empty string when neither reports the CUDA ordinal.
std::string GetCudaDeviceIdMetadata(const OrtEpDevice* device);

// Returns the index of the CUDA EP device a session must use. |cuda_device_ids| lists the CUDA ordinals of the
// devices that survived hardware filtering, in enumeration order (which need not be CUDA device_id order).
// Hardware filtering takes precedence: an explicit |requested_id| selects only among the surviving devices and throws
// std::runtime_error, naming the requested and the available ids, when none matches. Without a requested id the CUDA
// default device "0" is used when it survived, otherwise the first surviving device.
size_t SelectCudaDeviceIndex(const std::vector<std::string>& cuda_device_ids,
                             const std::optional<std::string>& requested_id,
                             bool hardware_filtered);

// Returns all OrtEpDevice instances whose EP name matches |ep_name|.
// Returns an empty vector if the provider is not registered as a plugin.
std::vector<const OrtEpDevice*> FindRegisteredEpDevices(const std::string& ep_name);

// Attempts to append an execution provider via the V2 plugin API.
// Discovers registered EP devices for |ep_name|, applies device filtering, and
// calls AppendExecutionProvider_V2. Returns true on success, false if the
// provider is not registered (caller should fall back to V1).
bool AppendExecutionProviderV2(OrtSessionOptions& session_options,
                               const Config::ProviderOptions& provider_options,
                               DeviceType device_type,
                               const std::string& ep_name);

// Appends an execution provider using the legacy V1 API (key/value string pairs).
void AppendExecutionProviderV1(OrtSessionOptions& session_options,
                               const Config::ProviderOptions& provider_options);

// Normalizes provider names in both providers and provider_options to their canonical
// dispatch-table casing (for example, "webgpu" -> "WebGPU").
void NormalizeSessionOptionsProviderNames(Config::SessionOptions& session_options);

// Looks up user-supplied provider options for |provider_name| (matched case-insensitively),
// preferring decoder.session_options only while that provider is active there and otherwise
// falling back to encoder.session_options.
const Config::ProviderOptions* FindInitSessionProviderOptions(const Config& config,
                                                              std::string_view provider_name);

// Resolves the execution device for a session using the same provider-selection order
// as SetProviderSessionOptions (falling back to CPU when no device-backed EP is named).
DeviceInterface* ResolveSessionDevice(const Config::SessionOptions& session_options,
                                      bool is_primary_session_options);

// Keeps the first provider-specific device selected for the primary session.
DeviceInterface* SelectPrimarySessionDevice(DeviceInterface* selected_device,
                                            DeviceInterface* candidate_device);

// Clamps a positive integer value for "session.moe.offload.cpu_threads" to |max_cpu_threads| when
// |max_cpu_threads| > 0 so model/profile configs cannot oversubscribe smaller host CPUs.
// Returns |value| unchanged when |max_cpu_threads| == 0 or when |value| is not a positive integer exceeding the cap.
std::string ClampMoeOffloadCpuThreads(std::string_view value, unsigned int max_cpu_threads);

// Iterates over the requested providers, dispatches to provider-specific
// AppendExecutionProvider implementations, and returns the DeviceInterface
// for the first provider that supplies one (or nullptr if none do).
// A provider that must stay set up while the sessions created with these options live adds a handle for that to
// provider_lifetimes as it is appended (the Vitis AI EP in RyzenAI mode keeps its EP library in use). The owner of
// those sessions (Model, ComponentSession) keeps the handles until the sessions and these options are destroyed.
// Without provider_lifetimes, the handles are released on return.
DeviceInterface* SetProviderSessionOptions(OrtSessionOptions& session_options,
                                           const std::vector<std::string>& providers,
                                           const std::vector<Config::ProviderOptions>& provider_options_list,
                                           bool is_primary_session_options,
                                           const Config& config,
                                           bool disable_graph_capture = false,
                                           std::vector<std::shared_ptr<void>>* provider_lifetimes = nullptr);

// OgaUnregisterExecutionProviderLibrary: unregisters the EP library registered under this name. If a provider keeps
// something from the library, its unregister hook releases that first, or throws, leaving the library registered,
// while it is in use (the Vitis AI EP's, for RyzenAI mode). Other libraries are unregistered directly. Without GenAI's
// globals (before first use or after OgaShutdown) it unregisters from ONNX Runtime's environment without creating them.
void UnregisterExecutionProviderLibrary(const char* registration_name);

// Gets a trivial ONNX model that just returns a single float constant.
inline auto GetTrivialModel() {
  static constexpr std::array<uint8_t, 96> trivial_model{
      0x08, 0x0a, 0x12, 0x01, 0x61, 0x3a, 0x53, 0x0a, 0x38, 0x12, 0x06, 0x76, 0x61, 0x6c, 0x75, 0x65,
      0x73, 0x22, 0x08, 0x43, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x2a, 0x24, 0x0a, 0x05, 0x76,
      0x61, 0x6c, 0x75, 0x65, 0x2a, 0x18, 0x08, 0x01, 0x10, 0x01, 0x42, 0x0c, 0x63, 0x6f, 0x6e, 0x73,
      0x74, 0x5f, 0x74, 0x65, 0x6e, 0x73, 0x6f, 0x72, 0x4a, 0x04, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x01,
      0x04, 0x12, 0x01, 0x62, 0x62, 0x14, 0x0a, 0x06, 0x76, 0x61, 0x6c, 0x75, 0x65, 0x73, 0x12, 0x0a,
      0x0a, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0a, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x15};

  return std::span<const uint8_t>{trivial_model};
}

}  // namespace Generators
