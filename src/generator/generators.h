// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <algorithm>
#include <array>
#include <assert.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include "filesystem.h"
#include <functional>
#include <iostream>
#include "span.h"
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "leakcheck.h"
#include "make_string.h"
#include "models/onnxruntime_api.h"
#include "smartptrs.h"
#include "models/debugging.h"
#include "config.h"
#include "decoding/decoding_strategy.h"
#include "logging.h"
#include "runtime_settings.h"
#include "decoding/speculative_stats.h"
#include "telemetry/generation_telemetry.h"
#include "tensor.h"

void ThrowErrorIfSessionTerminated(bool is_session_terminated);

namespace Generators {
struct Model;
struct State;
struct TransducerState;
struct Search;
struct Tokenizer;
struct ConstrainedLogitsProcessor;
struct GuidanceCacheState;

struct ExtraInput {  // Extra inputs provided via SetInputs()
  std::string name;
  std::shared_ptr<Tensor> tensor;
};

template <typename T, typename V>
bool contains(const T& t, V&& v) {
  return std::find(t.begin(), t.end(), v) != t.end();
}

template <typename T>
DeviceSpan<T> WrapTensor(DeviceInterface& device, OrtValue& value) {
  auto info = value.GetTensorTypeAndShapeInfo();
  assert(info->GetElementType() == Ort::TypeToTensorType<std::remove_const_t<T>>);
  return device.WrapMemory(std::span<T>{value.GetTensorMutableData<T>(), info->GetElementCount()});
}

DeviceSpan<uint8_t> ByteWrapTensor(DeviceInterface& device, OrtValue& value);

// The interface that matches where a tensor's memory actually is. A model that runs on a device does
// not necessarily keep its tensors there: WebGPU without graph capture leaves them host-side, and ORT
// places some outputs on the CPU whatever the EP. Wrapping such a tensor with the device interface
// hands a host pointer to the EP's copy, which crashes inside it.
DeviceInterface& DeviceForTensor(const OrtValue& value, DeviceInterface& device);

// OgaSequences are a vector of int32 vectors
using TokenSequences = std::vector<std::vector<int32_t>>;
struct KvBuffer;

std::string to_string(DeviceType device_type);
DeviceInterface* GetDeviceInterface(DeviceType type);
bool SupportsContinuousDecoding(DeviceType device_type) noexcept;

struct GeneratorParams : std::enable_shared_from_this<GeneratorParams>, LeakChecked<GeneratorParams>, ExternalRefCounted<GeneratorParams> {
  GeneratorParams(const Config& config);  // This constructor is only used for internal generator benchmarks
  GeneratorParams(const Model& model);

  // Co-owns the model so the aliased Config below cannot be freed while this
  // params object is alive. Null for the benchmark-only Config constructor.
  std::shared_ptr<const Model> model_;
  const Config& config;                                 // Aliases model-owned Config; kept alive by model_
  Config::Search search{config.search};                 // Copy of the search parameters from the config
  Config::Speculative speculative{config.speculative};  // Runtime copy; overrides config default

  // Query the params to get the value set for a param
  double GetSearchNumber(std::string_view name) const;
  bool GetSearchBool(std::string_view name) const;
  void SetSpeculativeNumber(std::string_view name, double value);
  double GetSpeculativeNumber(std::string_view name) const;
  void SetSpeculativeBool(std::string_view name, bool value);
  bool GetSpeculativeBool(std::string_view name) const;

  int max_batch_size{0};
  bool use_graph_capture{};
  // Largest per-step input length captured as a CUDA graph. Defaults to 1 (single-token decode).
  // MTP speculative decoding sets this to 2 so the 2-token verify shape is also graph-captured.
  int max_graph_capture_length{1};
  bool use_multi_profile{};
  int BatchBeamSize() const { return search.num_beams * search.batch_size; }
  bool IsGreedySampling() const { return !search.do_sample || search.top_k == 1 || search.temperature == 0; }

  DeviceInterface* p_device{};  // Scoring device (usually CPU, but can be CUDA)

  std::string guidance_type;               // e.g. json_schema or regex
  std::string guidance_data;               // e.g. rules data in json_schema or regex
  bool guidance_ff_tokens_enabled{false};  // Whether to enable ff_tokens during constrained decoding
  void SetGuidance(std::string_view type, std::string_view data, bool enable_ff_tokens);

  // Determines if past_present_share_buffer is actually enabled based on config and runtime conditions
  // Returns true only if config option is true AND (num_beams == 1 OR model is Whisper)
  bool IsPastPresentShareBufferEnabled(const std::string& model_type) const;
  bool HasEncoderPromptTokens() const {
    return config.model.type == "marian-ssru";
  }

  // Optional backing storage for the decode generator's KV cache.
  std::shared_ptr<KvBuffer> kv_buffer;
};

class TokenOutputs;
class ASRPostProcessor;

struct Generator : LeakChecked<Generator> {
  enum class Action {
    standard,   // Default, set in any other case
    generated,  // Set after GenerateNextToken
    rewound,    // Set after RewindToLength
  };

  Generator(const Model& model, const GeneratorParams& params);
  ~Generator();

  bool IsDone();
  size_t TokenCount() const;
  void AppendTokens(cpu_span<const int32_t> input_ids, bool is_prefill = true);
  // Explicitly caller-padded single-sequence prefill input with known valid-token bounds.
  void AppendTokens(cpu_span<const int32_t> padded_input_ids, ValidTokenRange valid_token_range);
  // Appends per-row sequences using pad_token_id inference when explicit lengths are not provided.
  void AppendTokenSequences(std::span<std::span<const int32_t>> sequences);
  // Opt-in exact per-row valid lengths for real BOS/EOS tokens that share pad_token_id.
  void AppendTokenSequences(std::span<std::span<const int32_t>> sequences,
                            std::span<const size_t> valid_lengths);
  // Internal continuous-decoding path for tokens already resident on the model device.
  void AppendTokens(DeviceSpan<int32_t> input_ids);
  void GenerateNextToken();
  void RewindToLength(size_t new_length);  // Rewind state to new_length
  void SnapshotState();                    // Snapshot recurrent state for speculative rollback (e.g. MTP)
  // Lossless multi-token MTP: commit the accepted prefix without a replay forward by cropping the
  // KV cache + position to new_length and the recurrent state to that position's window slot.
  bool CanCropRecurrentState() const;
  int64_t RecurrentStateWindow() const;
  void CropToAccepted(size_t new_length, size_t recurrent_position);
  void SetHiddenStates(std::shared_ptr<Tensor> hidden_states);  // Stage hidden_states input for next step (MTP head)
  DeviceSpan<float> GetLogits();
  void SetLogits(DeviceSpan<float> logits);
  void PrepareForSetLogits();
  void SetRuntimeOption(const char* key, const char* value);
  bool IsSessionTerminated() const;

  // Mirror until the next successful export. Pass nullptr to stop earlier.
  void SetKvMirror(std::shared_ptr<KvBuffer> buffer);
  // Export after AppendTokens, before sampling. An active mirror must cover the entire prompt.
  void ExportStateToKvBuffer(KvBuffer& buffer);
  // Replace the current request. A generator backed by this buffer reads the KV rows in place.
  void ImportStateFromKvBuffer(KvBuffer& buffer);

  void LogAdapterActivated() { generation_telemetry_.LogAdapterActivated(); }

  DeviceSpan<int32_t> GetSequence(size_t index) const;

  // A list of extra model inputs that will be matched at runtime based on name
  std::vector<ExtraInput> extra_inputs_;
  void SetInputs(const NamedTensors& inputs);
  std::shared_ptr<const Model> model_;
  std::unique_ptr<State> state_;
  std::unique_ptr<Search> search_;
  std::unique_ptr<ConstrainedLogitsProcessor> guidance_logits_processor_;

  bool computed_logits_{};                       // Set to true in ComputeLogits() and false after appending a token to ensure a 1 to 1 call ratio
  bool set_extra_inputs_{true};                  // Set to false once SetExtraInputs() is called once
  bool model_io_stale_{};                        // KV import restores search logits, not the last forward's raw tensors.
  std::shared_ptr<Tensor> hidden_states_input_;  // Kept alive while staged for the model's hidden_states input (MTP head)

  // Returns zero-filled stats when the model is not speculative.
  SpeculativeStats GetSpeculativeStats() const;

  // True when sampling reduces to greedy/argmax selection (do_sample off, top_k == 1, or
  // temperature == 0). Computed once at construction so callers don't re-derive it.
  bool IsGreedySampling() const;

 private:
  friend class ASRPostProcessor;
  TokenOutputs GetTokenOutputs() const;
#if defined(_MSC_VER)
  [[msvc::no_unique_address]]
#else
  [[no_unique_address]]
#endif
  GenerationTelemetry generation_telemetry_;
  void LogGeneratorCreate(const GeneratorParams& params);
  size_t PaddedInputIdsSize(size_t input_ids_count) const;
  ValidTokenRange MakeSlidingPrefillValidRange(size_t unpadded_count, size_t padded_count) const;
  void AppendTokensImpl(cpu_span<const int32_t> input_ids,
                        bool is_prefill,
                        bool pad_to_window,
                        size_t telemetry_token_count,
                        std::optional<ValidTokenRange> explicit_valid_range,
                        std::vector<size_t> explicit_row_valid_lengths);
  DeviceSpan<int32_t> AllocateInputIdsOnDevice(cpu_span<const int32_t> input_ids, bool pad_to_window = true);
  void ComputeLogits(DeviceSpan<int32_t> next_tokens);
  void RunGeneratedToken();
  DeviceSpan<float> RunWithRopeCache(DeviceSpan<int32_t> next_tokens);
  int rope_cache_length_{};
  int rope_context_threshold_{};
  void ThrowIfAppendExceedsMaxLength(size_t input_ids_count);
  void ValidateKvHandoff(const KvBuffer& buffer, const char* operation) const;
  Action last_action_{Action::standard};

  // Pre-computed per-token decisions: avoid repeated checks each token
  // Non-null when the model is a transducer (RNNT, TDT); points into state_.
  TransducerState* transducer_state_{nullptr};
  int phi3_rope_threshold_{};  // 0 means no ROPE rewind needed
  enum class SamplingMethod { kGreedy,
                              kTopK,
                              kTopP,
                              kTopKTopP };
  SamplingMethod sampling_method_{SamplingMethod::kGreedy};
  std::mt19937 rng_;
  void InitializeSamplingMethod(const GeneratorParams& params);
  void InitializePhi3RopeThreshold(const GeneratorParams& params);

  std::unique_ptr<DecodingStrategy> strategy_;
  friend struct StandardDecodingStrategy;
  friend struct TransducerDecodingStrategy;
  friend struct SpeculativeDecodingStrategy;
  friend struct BaseSpeculativeStrategy;
  friend void RunStandardDecodingStep(Generator& g);
};

// Defined in generators.cpp; owned by OrtGlobals so genai add-on libraries (e.g. the CUDA
// add-on) are unloaded on teardown.
struct LibraryHandle;

struct OrtGlobals {
  OrtGlobals();
  ~OrtGlobals();

  std::unique_ptr<OrtEnv> env_;

  // True when genai (not a host) registered the AMDGPU umbrella EP library on env_. Scoped to this
  // OrtGlobals so it is cleared whenever the env is torn down (Shutdown / re-init), keeping ownership
  // tied to the registration's lifetime. Read/written by the AMDGPU session-options teardown gate.
  bool amdgpu_owns_ep_registration_ = false;

  // Get-or-create the DeviceInterface for a device type. The interface is owned by this
  // OrtGlobals instance (in-process EPs) or by a genai add-on library it holds (CUDA), so every
  // interface is rebuilt on re-initialization after a shutdown. Thread-safe.
  DeviceInterface* GetDeviceInterface(DeviceType type);

  struct Allocator {
    // Field order matters here. The OrtAllocator returned by OrtApi::CreateAllocator (called via
    // Ort::Allocator::Create) "wraps the internal allocator from the OrtSession and becomes invalid when the session
    // does" -- see
    // https://github.com/microsoft/onnxruntime/blob/3c8c46029735a89c8d1ea0aa6c1812db5b78ad72/include/onnxruntime/core/session/onnxruntime_c_api.h#L2852-L2862
    // Members are destroyed in reverse declaration order, so session_ must be declared BEFORE allocator_ so that
    // ~allocator_ runs first.
    // Retained for WebGPU/AMDGPU replay helpers, including the selected provider/device factory.
    std::unique_ptr<OrtSessionOptions> session_options_;
    std::unique_ptr<OrtSession> session_;
    std::unique_ptr<Ort::Allocator> allocator_;
    // Optional host-accessible allocator for decode inputs, owned by the OrtEnv (do not free).
    // Null if unavailable, in which case inputs stay on the default device allocator.
    Ort::Allocator* host_accessible_allocator_{};
    int device_id_{};  // Device this allocator is bound to (0 unless a specific device was selected).
  };
  Allocator device_allocators_[static_cast<int>(DeviceType::MAX)];

  // Cache for dynamically built graph sessions (e.g., Cast, TopK operations)
  // Destroyed before env_ to ensure proper cleanup order
  struct SessionCache {
    std::unordered_map<uint64_t, std::unique_ptr<OrtSession>> sessions_;
    std::mutex mutex_;
  };
  SessionCache graph_session_cache_;

 private:
  OrtGlobals(const OrtGlobals&) = delete;
  void operator=(const OrtGlobals&) = delete;

  DeviceInterface* LoadCudaInterface(DeviceType type);

  std::mutex device_interfaces_mutex_;
  // Non-owning cache: values point into owned_interfaces_, the CUDA add-on library, or a
  // module-owned interface (DML). Rebuilt each env cycle.
  std::unordered_map<DeviceType, DeviceInterface*> device_interfaces_;
  // In-process interfaces owned directly by genai (CPU / WebGPU / QNN / OpenVINO / RyzenAI / VitisAI).
  std::vector<std::unique_ptr<DeviceInterface>> owned_interfaces_;
  // The genai CUDA add-on library (onnxruntime-genai-cuda). Holds the loaded library so that
  // unloading it (on teardown) runs the add-on's static destructors. The interface pointer it
  // provides is non-owning and lives in device_interfaces_.
  std::unique_ptr<LibraryHandle> cuda_library_;
};

std::unique_ptr<OrtGlobals>& GetOrtGlobals();
void Shutdown();  // Do this once at exit, Ort code will fail after this call
OrtEnv& GetOrtEnv();

std::shared_ptr<Model> CreateModel(OrtEnv& ort_env, const char* config_path, const RuntimeSettings* settings = nullptr);
std::shared_ptr<Model> CreateModel(OrtEnv& ort_env, std::unique_ptr<Config> config);

// Constructs a Config from `config_path`. For a model package, a variant is selected
// (auto-detected when `ep` is null/empty). For a flat directory `ep` must be null/empty.
std::unique_ptr<Config> CreateConfig(OrtEnv& ort_env, const char* config_path,
                                     const char* ep = nullptr,
                                     std::string_view json_overlay = {});

std::shared_ptr<GeneratorParams> CreateGeneratorParams(const Model& model);
std::shared_ptr<GeneratorParams> CreateGeneratorParams(const Config& config);  // For benchmarking purposes only
std::unique_ptr<Generator> CreateGenerator(const Model& model, const GeneratorParams& params);

// Fallback to copy between two separate device buffers by going through CPU memory (slow unless we're the CPU device)
void CopyThroughCpu(DeviceBuffer& dest, size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes);

float Float16ToFloat32(uint16_t v);  // v is a IEEE 752-2008 binary16 format, 1 sign bit, 5 bit exponent, 10 bit fraction

std::unique_ptr<Search> CreateSearch(const GeneratorParams& params);
std::mt19937 CreateRandomGenerator(int random_seed);

}  // namespace Generators
