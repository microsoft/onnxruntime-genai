// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
#pragma once
#include "model_state_manifest.h"
#include "model_type.h"
#include "generator/generators.h"
#include "engine/graph_annotation_ids.h"
#include "paged_cache_graph.h"
#include "utils.h"
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include "models/io/adapters.h"
#include "models/io/extra_outputs.h"

namespace Generators {

struct Tokenizer;
struct MultiModalProcessor;
struct KvBuffer;
struct KvMirror;
struct KvMirrorSource;
struct KeyValueCache;
struct RecurrentState;
struct DefaultInputIDs;
class ThreadPool;

// The decoder components that belong to one request, shared by decoder-only
// models and the text path of a multimodal pipeline.
struct KvHandoff {
  KeyValueCache& cache;
  PositionInputs& positions;
  RecurrentState* recurrent;
  DefaultInputIDs* input_ids;

  std::vector<KvMirrorSource> CollectSources() const;
  void PrepareImport(DeviceSpan<int32_t> tokens, size_t valid_tokens, size_t position_prefix) const;
};

void Cast(OrtValue& input, std::unique_ptr<OrtValue>& output, DeviceInterface& device, ONNXTensorElementDataType type);
void CheckResult(extError_t error);
void EnsureDeviceOrtInit(DeviceInterface& device, const Config& config);
void ApplyRunOption(OrtRunOptions& run_options, const char* key, const char* value);
ValidTokenRange InferPrefillValidTokenRangeFromPadId(const Model& model,
                                                     DeviceSpan<int32_t>& next_tokens);
void ApplySessionOptionsFromConfig(
    const Config& config,
    const Config::SessionOptions& config_session_options,
    OrtSessionOptions& session_options, bool cloned_from_parent = false);

// True when a session running on `session_device` may be handed a tensor whose memory lives on
// `buffer_device`. ORT moves tensor data between host memory and the devices the session has an EP
// for; for memory on any other device it neither copies nor rejects the binding but treats the
// device pointer as host memory, which is only right when the memory is host-accessible (CPU,
// OpenVINO, QNN shared memory). Tensors that fail this test must be staged through a copy.
inline bool SessionCanAccess(const DeviceInterface& session_device, const DeviceInterface& buffer_device) {
  return buffer_device.IsHostAccessible() || buffer_device.GetType() == session_device.GetType();
}

struct State {
  // `session_device` is the device the ORT session this state drives runs on. Null means the
  // model's own device, which is the case for every state that drives the decoder session.
  State(const GeneratorParams& params, const Model& model_, DeviceInterface* session_device = nullptr);
  virtual ~State();

  virtual DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens, DeviceSpan<int32_t> next_indices = {}) = 0;
  virtual void Finalize(int current_length) {}

  virtual bool SupportsRewind() const { return true; }
  virtual void RewindTo(size_t index) { (void)index; };
  virtual void ValidateRewindTo(size_t index) const { (void)index; }

  // Snapshot/restore the model's recurrent state for speculative decoding. Default no-op
  // for models without recurrent state. SnapshotState() captures the conv/linear-attention
  // state at the current length; a later RewindTo(length) restores it (the attention KV
  // cache is rolled back the usual way). Used by MTP self-speculative decoding to undo a
  // rejected draft, since recurrent state cannot be partially cropped like KV cache.
  virtual void SnapshotState(size_t position) { (void)position; }

  // Lossless multi-token MTP crop: when the model carries a window of per-position recurrent
  // state (state_window > 1), the accepted prefix can be committed WITHOUT a replay
  // forward. HasCroppableRecurrentState() reports availability; CropToAccepted() rolls the
  // attention KV cache + position to `new_length` and crops the recurrent state to the state
  // AFTER verify token `recurrent_position` (that token's window slot).
  virtual bool HasCroppableRecurrentState() const { return false; }
  virtual bool CropRequiresSnapshot() const { return false; }
  // Width of that window, i.e. the longest forward whose per-token states all stay addressable.
  // 1 when the model carries no window.
  virtual int64_t RecurrentStateWindow() const { return 1; }
  virtual void CropToAccepted(size_t new_length, size_t recurrent_position) {
    (void)new_length;
    (void)recurrent_position;
  }
  virtual void ValidateCropToAccepted(size_t new_length, size_t recurrent_position) const {
    (void)new_length;
    (void)recurrent_position;
  }

  // Stage a hidden_states input value for the next Run (models with a hidden_states input,
  // e.g. the MTP self-speculative head). Default no-op.
  virtual void SetHiddenStates(OrtValue* hidden_states) { (void)hidden_states; }

  // Validate support before changing the request. A pipeline delegates to its decoder.
  void RejectIfKvHandoffActive(const char* feature);
  virtual void SetKvMirror(std::shared_ptr<KvBuffer> buffer);
  virtual KvMirror* GetKvMirror();
  virtual KvHandoff GetKvHandoff() {
    throw std::runtime_error("KV handoff buffers are not supported for this model type.");
  }

  virtual OrtValue* GetRotaryPositionIds() { return nullptr; }
  virtual void SetRotaryPositionIds(OrtValue* positions) { (void)positions; }

  virtual OrtValue* GetInput(const char* name);
  virtual OrtValue* GetOutput(const char* name);

  void ClearIO();  // Clear all inputs/outputs

  virtual void SetActiveAdapter(Adapters* adapters, const std::string& adapter_name);
  virtual void SetRunOption(const char* key, const char* value);
  void SetRunOptions(const Config::RunOptions& config_run_options);
  virtual void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {}
  // Return true when the state binds named inputs instead of using SetExtraInputs.
  // On failure, do not retain pointers to the new inputs.
  virtual bool BindNamedInputs(const Tensor*, const std::vector<ExtraInput>&) { return false; }

  // Generator::AppendTokens calls DiscardNextLogits before it runs the last generated token only to bring
  // the state up to date, and StartTurn before it runs the appended tokens. Default no-op.
  virtual void DiscardNextLogits() {}
  virtual void StartTurn() {}
  virtual bool SupportsExplicitPrefillLengths() const { return false; }
  virtual void PreparePrefill(std::optional<ValidTokenRange> valid_range = std::nullopt) {
    prefill_pending_ = true;
    prefill_valid_range_ = valid_range;
    prefill_row_valid_lengths_.clear();
  }
  virtual void PreparePrefillBatch(std::vector<size_t> row_valid_lengths) {
    prefill_pending_ = true;
    prefill_valid_range_.reset();
    prefill_row_valid_lengths_ = std::move(row_valid_lengths);
  }

  void DumpInputs();
  void DumpOutputs();

  const Model& model_;
  bool session_terminated_{};
  std::shared_ptr<const GeneratorParams> params_;
  // Wrapped cache tensors borrow this allocation even if the caller reuses params.
  const std::shared_ptr<KvBuffer> kv_buffer_;

  // Devices to allocate this state's tensors from. They mirror Model::p_device_ /
  // Model::p_device_inputs_ unless this state drives a sub-model session (vision, speech,
  // embedding) that the config placed on a different execution provider. Bound outputs must come
  // from p_session_device_ (see SessionCanAccess).
  DeviceInterface* p_session_device_{};
  DeviceInterface* p_session_device_inputs_{};

  std::vector<const char*> input_names_, output_names_;
  std::vector<std::string> adapter_names_;
  std::vector<OrtValue*> inputs_, outputs_;

  std::vector<std::pair<std::string, std::string>> ep_dynamic_options_next_run_;

 protected:
  void Run(OrtSession& session, bool graph_capture_this_run = false, int graph_capture_length = 1,
           int graph_capture_variant = 0, OrtIoBinding* binding = nullptr);
  int GraphIdForLength(int graph_capture_length, int graph_capture_variant);
  bool first_run_{true};
  bool prefill_pending_{false};
  std::optional<ValidTokenRange> prefill_valid_range_{};
  std::vector<size_t> prefill_row_valid_lengths_{};

  std::unique_ptr<OrtRunOptions> run_options_;
  std::unique_ptr<KvMirror> kv_mirror_;

 private:
  // Capture identity includes input length, execution variant, and active adapters.
  // IDs are unique across states sharing a session and stay owned until destruction.
  GraphAnnotationIds graph_ids_;
  bool graph_capture_fallback_logged_{};
  // Session used for graph capture; not owned. Lifetime invariant: the OrtSession
  // outlives this State because State is owned by Generator, and Generator is
  // destroyed before the Model (and its session) that produced it.
  OrtSession* graph_capture_session_{nullptr};
  std::shared_ptr<Adapters> adapters_;
  ExtraOutputs extra_outputs_;
};

struct SessionInfo : ModelStateMetadata {
  SessionInfo() = default;

  void Add(OrtSession& session);

  bool HasInput(const std::string& name) const override;
  bool HasOutput(const std::string& name) const override;

  ONNXTensorElementDataType GetInputDataType(const std::string& name) const override;
  ONNXTensorElementDataType GetOutputDataType(const std::string& name) const override;

  std::vector<std::string> GetInputNames() const;

  std::vector<int64_t> GetInputShape(const std::string& name) const override;
  std::vector<int64_t> GetOutputShape(const std::string& name) const override;

  std::vector<const char*> GetInputSymbolicShape(const std::string& name) const;
  std::vector<const char*> GetOutputSymbolicShape(const std::string& name) const;

 private:
  std::unordered_map<std::string, std::unique_ptr<OrtTypeInfo>> inputs_, outputs_;
};

struct Model : std::enable_shared_from_this<Model>, LeakChecked<Model>, ExternalRefCounted<Model> {
  Model(std::unique_ptr<Config> config);
  virtual ~Model();

  std::shared_ptr<Tokenizer> CreateTokenizer() const;

  std::shared_ptr<MultiModalProcessor> CreateMultiModalProcessor() const;

  virtual std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const = 0;
  virtual OrtSession* GetVisionSession() const { return nullptr; }

  std::unique_ptr<OrtValue> ExpandInputs(std::unique_ptr<OrtValue>& input, int num_beams) const;

  OrtSessionOptions* GetSessionOptions(const std::string& model_id) const;

  // Recreated legacy sessions use files: graph-only buffer registrations need
  // not outlive model construction.
  std::unique_ptr<OrtSession> CreateSession(OrtEnv& ort_env, const std::string& model_filename,
                                            OrtSessionOptions* session_options, bool is_session_recreation = false);

  bool IsPruned() const;
  bool RequestedPagedHostViews() const { return paged_host_view_config_.enabled; }
  PagedHostViewMode RequestedPagedHostViewMode() const { return paged_host_view_config_.mode; }
  bool HasCertifiedPagedHostViews() const { return certified_paged_host_views_; }
  const std::string& PagedHostViewFallbackReason() const { return paged_host_view_fallback_reason_; }

  // What the providers of this model's sessions keep alive for them (SetProviderSessionOptions), added as each
  // session's options are set up. Declared first, so they are released after every other member and after a derived
  // model's sessions and options, including when construction fails.
  std::vector<std::shared_ptr<void>> provider_lifetimes_;

  std::unique_ptr<Config> config_;
  std::unique_ptr<OrtSessionOptions> session_options_;
  // The shared allocations this model holds: one per shared initializer descriptor, in the order the sessions add
  // them (the decoder's first), each shared with every model naming the same file range; and GGUF files and tensors.
  std::vector<std::shared_ptr<void>> shared_initializer_entries_;
  // Each descriptor's and shared GGUF mapping's view of its allocation, with the shape its own session declares (ORT
  // keeps a pointer to it).
  std::vector<std::unique_ptr<OrtValue>> shared_initializer_views_;
  std::vector<std::unique_ptr<OrtValue>> gguf_external_values_;
  // Device allocations of GGUF tensors registered with "share": true. Models on the same device that map the same
  // tensor bytes as the same data type hold the same allocation, as do shared initializer descriptors of those bytes.
  std::vector<DeviceSpan<uint8_t>> gguf_shared_device_data_;
  std::optional<size_t> device_memory_budget_initial_free_bytes_;

  DeviceInterface* p_device_{};          // The device we're running on (matches device_type_) used for things that work the same on all devices
  DeviceInterface* p_device_inputs_{};   // For some model inputs, the device might be the CPU device (all but KV cache currently for WebGPU and DML)
  DeviceInterface* p_device_logits_{};   // Matches p_device_inputs_ unless the device reads logits back on the CPU
  DeviceInterface* p_device_scoring_{};  // Device for search/scoring (sequences, token allocation).
  DeviceInterface* p_device_kvcache_{};  // The kvcache is always allocated in device memory  (TODO: Remove in favor of just p_device_?)

  uint32_t telemetry_session_id_{0};  // Session ID for telemetry event correlation

  Ort::Allocator& allocator_cpu_{GetDeviceInterface(DeviceType::CPU)->GetAllocator()};

  SessionInfo session_info_;
  mutable std::once_flag preprocessing_thread_pool_once_;
  mutable std::shared_ptr<ThreadPool> preprocessing_thread_pool_;

  // Lazily initialized, model-local constrained-decoding assets. The concrete state lives in
  // constrained_logits_processor.cpp so builds without llguidance do not depend on its types.
  mutable std::mutex guidance_cache_mutex_;
  mutable std::shared_ptr<GuidanceCacheState> guidance_cache_;

  /// Create session options from config. Public so components like VAD can create
  /// properly configured sessions using the GenAI infrastructure.
  /// Returns the device a session created from these options will run on, or null when
  /// `append_providers` is false and the providers (and therefore the device) are not yet known.
  /// Do not pass that null to State: there it means "the decoder's device", not "unknown".
  /// Non-primary options report CPU even when they append a device-backed provider.
  DeviceInterface* CreateSessionOptionsFromConfig(const Config::SessionOptions& config_session_options,
                                                  OrtSessionOptions& session_options,
                                                  bool is_primary_session_options,
                                                  bool disable_graph_capture = false,
                                                  bool cloned_from_parent = false,
                                                  bool append_providers = true);

 protected:
  std::shared_ptr<ThreadPool> GetOrCreatePreprocessingThreadPool() const;
  void CreateSessionOptions();
  void AddSharedInitializers();  // The decoder's, on the model's device
  // Points the named initializers of the session built from `session_options` at one copy of their bytes on
  // `device`, shared by every session (of any model in the process) that names the same file range.
  void AddSharedInitializers(const std::vector<Config::Model::SharedInitializer>& initializers,
                             OrtSessionOptions& session_options, DeviceInterface& device);
  void AddGgufInitializers(OrtSessionOptions& session_options,
                           const std::unordered_set<std::string>* filter_onnx_names = nullptr);
  std::unordered_map<std::string, uint64_t> GetGgufInitializerByteSizes() const;

  std::map<std::string, std::unique_ptr<OrtSessionOptions>> pipeline_session_options_;

 private:
  PagedHostViewConfig paged_host_view_config_{};
  bool certified_paged_host_views_{};
  std::string paged_host_view_fallback_reason_;
};

}  // namespace Generators
