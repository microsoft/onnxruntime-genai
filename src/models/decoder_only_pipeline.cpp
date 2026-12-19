// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <atomic>
#include <exception>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "generator/generators.h"
#include "../engine/kv_cache_plan.h"
#include "../logging.h"
#include "../tracing.h"
#include "decoder_only_pipeline.h"
#include "io/qwen_vl_position_inputs.h"
#include "io/windowed_kv_cache.h"

namespace Generators {

namespace {

bool IsIndependentCpuPipelineStage(const Config::Model::Decoder::PipelineModel& stage) {
  return stage.session_options.has_value() &&
         !stage.inherit_session_options &&
         stage.session_options->providers.empty() &&
         stage.session_options->provider_options.empty();
}

bool HasConfiguredExecutionProviders(const Config::SessionOptions& options) {
  return !options.providers.empty() || !options.provider_options.empty();
}

bool StageUsesConfiguredExecutionProvider(const Config::Model::Decoder& decoder,
                                          const Config::Model::Decoder::PipelineModel& stage) {
  if (!stage.session_options.has_value()) {
    return HasConfiguredExecutionProviders(decoder.session_options);
  }
  if (HasConfiguredExecutionProviders(*stage.session_options)) {
    return true;
  }
  return stage.inherit_session_options && HasConfiguredExecutionProviders(decoder.session_options);
}

bool HasUniquePipelineModelIds(const std::vector<Config::Model::Decoder::PipelineModel>& pipeline) {
  std::unordered_set<std::string_view> seen_ids;
  seen_ids.reserve(pipeline.size());
  for (const auto& stage : pipeline) {
    if (stage.model_id.empty() || !seen_ids.insert(stage.model_id).second) {
      return false;
    }
  }
  return true;
}

#ifdef _WIN32
struct Win32TokenCloser {
  void operator()(HANDLE handle) const noexcept {
    if (handle) {
      ::CloseHandle(handle);
    }
  }
};
using UniqueWin32Token = std::unique_ptr<void, Win32TokenCloser>;

struct CapturedThreadImpersonation {
  UniqueWin32Token token;
  bool fallback_to_sequential{false};
};

CapturedThreadImpersonation CaptureCurrentThreadImpersonationToken() noexcept {
  HANDLE caller_token = nullptr;
  constexpr DWORD kDesiredAccess = TOKEN_DUPLICATE | TOKEN_IMPERSONATE | TOKEN_QUERY;
  if (!::OpenThreadToken(::GetCurrentThread(), kDesiredAccess, FALSE, &caller_token)) {
    const DWORD err = ::GetLastError();
    if (err == ERROR_NO_TOKEN) {
      return {nullptr, false};
    }
    if (err != ERROR_ACCESS_DENIED ||
        !::OpenThreadToken(::GetCurrentThread(), kDesiredAccess, TRUE, &caller_token)) {
      return {nullptr, true};
    }
  }
  HANDLE duplicated = nullptr;
  const BOOL ok = ::DuplicateToken(caller_token, SecurityImpersonation, &duplicated);
  ::CloseHandle(caller_token);
  if (!ok || !duplicated) {
    return {nullptr, true};
  }
  return {UniqueWin32Token{duplicated}, false};
}

struct ScopedWin32ThreadImpersonation {
  ScopedWin32ThreadImpersonation() = default;
  ~ScopedWin32ThreadImpersonation() {
    if (applied_) {
      ::RevertToSelf();
    }
  }
  ScopedWin32ThreadImpersonation(const ScopedWin32ThreadImpersonation&) = delete;
  ScopedWin32ThreadImpersonation& operator=(const ScopedWin32ThreadImpersonation&) = delete;

  // Applies `token` and verifies via OpenThreadToken that the kernel installed it on this thread
  // (sandboxed Windows hosts that intercept NtSetInformationThread(ThreadImpersonationToken) before
  // lockdown can return STATUS_SUCCESS without applying the token).
  bool ApplyAndVerify(HANDLE token) noexcept {
    if (!::SetThreadToken(nullptr, token)) {
      return false;
    }
    HANDLE verify_token = nullptr;
    if (!::OpenThreadToken(::GetCurrentThread(), TOKEN_QUERY, FALSE, &verify_token) &&
        (::GetLastError() != ERROR_ACCESS_DENIED ||
         !::OpenThreadToken(::GetCurrentThread(), TOKEN_QUERY, TRUE, &verify_token))) {
      return false;
    }
    ::CloseHandle(verify_token);
    applied_ = true;
    return true;
  }

  bool applied_{false};
};
#endif

// Collects graph inputs and overridable initializers omitted from `stage.inputs`.
// A pipeline stage accepts an OrtLoraAdapter iff every parameter in that adapter is an unbound input of the stage.
std::unordered_set<std::string> CollectStageUnboundInputs(const Config::Model::Decoder::PipelineModel& stage,
                                                          const OrtSession& session,
                                                          const std::vector<std::string>& session_inputs) {
  const std::unordered_set<std::string> configured_inputs(stage.inputs.begin(), stage.inputs.end());
  std::unordered_set<std::string> unbound_inputs;
  for (const auto& name : session.GetOverridableInitializerNames()) {
    if (configured_inputs.find(name) == configured_inputs.end()) {
      unbound_inputs.insert(name);
    }
  }
  for (const auto& name : session_inputs) {
    if (configured_inputs.find(name) == configured_inputs.end()) {
      unbound_inputs.insert(name);
    }
  }
  return unbound_inputs;
}

enum class StageAdapterMatch {
  kNone,
  kPartial,
  kFull,
};

StageAdapterMatch ClassifyStageAdapterMatch(const std::unordered_set<std::string>& stage_unbound_inputs,
                                            const std::unordered_set<std::string>& adapter_params) {
  if (adapter_params.empty()) {
    return StageAdapterMatch::kNone;
  }
  size_t matched = 0;
  for (const auto& param : adapter_params) {
    if (stage_unbound_inputs.find(param) != stage_unbound_inputs.end()) {
      ++matched;
    }
  }
  if (matched == 0) {
    return StageAdapterMatch::kNone;
  }
  if (matched == adapter_params.size()) {
    return StageAdapterMatch::kFull;
  }
  return StageAdapterMatch::kPartial;
}

}  // namespace

void DecoderOnlyPipelineModel::ValidateStageKvCacheLayout(const Config::Model::Decoder::PipelineModel& stage,
                                                          OrtSession& session) const {
  OrtSessionOptions* options = GetSessionOptions(stage.model_id);
  if (!options) return;
  SessionInfo stage_info;
  stage_info.Add(session);
  const auto& decoder = config_->model.decoder;
  std::vector<int> owned_layers;
  for (const int lid : PagedKeyValueLayerIds(*config_)) {
    const auto past_k = ComposeKeyValueName(decoder.inputs.past_key_names, lid);
    const auto past_v = ComposeKeyValueName(decoder.inputs.past_value_names, lid);
    if (stage_info.HasInput(past_k) || stage_info.HasInput(past_v)) {
      owned_layers.push_back(lid);
    }
  }
  if (owned_layers.empty()) return;
  ValidateEffectiveKvCacheLayouts(*config_, stage_info, owned_layers, *options);
}

DecoderOnlyPipelineModel::DecoderOnlyPipelineModel(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{std::move(config)}, ort_env_{ort_env} {
  const auto& pipeline = config_->model.decoder.pipeline;
  const bool has_reset_stage = std::any_of(
      pipeline.begin(), pipeline.end(), [](const auto& stage) { return stage.reset_session_idx > -1; });
  std::vector<size_t> cpu_stage_indices;
  std::vector<size_t> primary_stage_indices;
  cpu_stage_indices.reserve(pipeline.size());
  primary_stage_indices.reserve(pipeline.size());
  for (size_t i = 0; i < pipeline.size(); ++i) {
    if (IsIndependentCpuPipelineStage(pipeline[i])) {
      cpu_stage_indices.push_back(i);
    } else {
      primary_stage_indices.push_back(i);
    }
  }

  const bool has_provider_stage =
      std::any_of(primary_stage_indices.begin(), primary_stage_indices.end(), [&](size_t idx) {
        return StageUsesConfiguredExecutionProvider(config_->model.decoder, pipeline[idx]);
      });

  bool can_overlap = !has_reset_stage && has_provider_stage && !cpu_stage_indices.empty() &&
                     !primary_stage_indices.empty() && HasUniquePipelineModelIds(pipeline);
#ifdef _WIN32
  UniqueWin32Token worker_impersonation_token;
  if (can_overlap) {
    auto captured = CaptureCurrentThreadImpersonationToken();
    if (captured.fallback_to_sequential) {
      can_overlap = false;
    } else {
      worker_impersonation_token = std::move(captured.token);
    }
  }
#endif

  if (can_overlap) {
    sessions_.resize(pipeline.size());
    std::exception_ptr cpu_stage_error;
    std::atomic<bool> abort_load{false};
    std::atomic<bool> worker_impersonation_blocked{false};
    std::thread cpu_worker([&
#ifdef _WIN32
                            ,
                            token = std::move(worker_impersonation_token)
#endif
    ]() mutable {
      try {
#ifdef _WIN32
        ScopedWin32ThreadImpersonation impersonation;
        if (token && !impersonation.ApplyAndVerify(token.get())) {
          worker_impersonation_blocked.store(true, std::memory_order_relaxed);
          return;
        }
#endif
        for (size_t idx : cpu_stage_indices) {
          if (abort_load.load(std::memory_order_relaxed)) {
            return;
          }
          const auto& stage = pipeline[idx];
          sessions_[idx] = CreateSession(ort_env, stage.filename, GetSessionOptions(stage.model_id));
        }
      } catch (...) {
        cpu_stage_error = std::current_exception();
        abort_load.store(true, std::memory_order_release);
      }
    });

    struct ThreadJoinGuard {
      std::thread& thread;
      std::atomic<bool>& abort_flag;
      ~ThreadJoinGuard() {
        if (thread.joinable()) {
          abort_flag.store(true, std::memory_order_relaxed);
          thread.join();
        }
      }
    } join_guard{cpu_worker, abort_load};

    for (size_t idx : primary_stage_indices) {
      if (abort_load.load(std::memory_order_relaxed)) {
        break;
      }
      const auto& stage = pipeline[idx];
      sessions_[idx] = CreateSession(ort_env, stage.filename, GetSessionOptions(stage.model_id));
    }

    cpu_worker.join();
    if (cpu_stage_error) {
      std::rethrow_exception(cpu_stage_error);
    }
    if (worker_impersonation_blocked.load(std::memory_order_relaxed)) {
      for (size_t idx : cpu_stage_indices) {
        const auto& stage = pipeline[idx];
        sessions_[idx] = CreateSession(ort_env, stage.filename, GetSessionOptions(stage.model_id));
      }
    }
  } else {
    sessions_.reserve(pipeline.size());
    for (const auto& stage : pipeline) {
      sessions_.emplace_back(CreateSession(ort_env, stage.filename, GetSessionOptions(stage.model_id)));
    }
  }

  stage_unbound_inputs_.reserve(pipeline.size());
  std::unordered_set<std::string> seen_decoder_inputs;
  for (size_t i = 0; i < pipeline.size(); ++i) {
    auto& session = *sessions_[i];
    ValidateStageKvCacheLayout(pipeline[i], session);
    auto stage_inputs = session.GetInputNames();
    stage_unbound_inputs_.push_back(CollectStageUnboundInputs(pipeline[i], session, stage_inputs));
    for (auto& input_name : stage_inputs) {
      if (seen_decoder_inputs.insert(input_name).second) {
        decoder_input_names_.push_back(std::move(input_name));
      }
    }
    session_info_.Add(session);
  }
  if (config_->model.decoder.state_groups) {
    ModelStateManifest{config_->model.decoder}.ValidateSession(session_info_);
  }
  if (config_->model.decoder.kv_cache.has_value() && config_->model.decoder.kv_cache->format.strict) {
    const auto& decoder = config_->model.decoder;
    for (const auto& ov : decoder.kv_cache->format.overrides) {
      for (const int lid : ov.layers) {
        const auto past_k = ComposeKeyValueName(decoder.inputs.past_key_names, lid);
        const auto past_v = ComposeKeyValueName(decoder.inputs.past_value_names, lid);
        const std::string layer_key = "session.kv_cache.layer_format." + past_k;
        const bool any_strict_stage_requests_layer = std::any_of(
            decoder.pipeline.begin(), decoder.pipeline.end(),
            [&](const Config::Model::Decoder::PipelineModel& stage) {
              OrtSessionOptions* opts = GetSessionOptions(stage.model_id);
              return opts != nullptr && HasStrictKvCacheSessionEntry(*opts, layer_key);
            });
        if (!any_strict_stage_requests_layer) continue;
        if (!session_info_.HasInput(past_k)) {
          throw std::runtime_error("kv_cache.format.overrides selects layer " + std::to_string(lid) +
                                   ", but the decoder pipeline has no KV cache input '" + past_k + "'");
        }
        if (!session_info_.HasInput(past_v)) {
          throw std::runtime_error("kv_cache.format.overrides selects layer " + std::to_string(lid) +
                                   ", but the decoder pipeline has no KV cache input '" + past_v + "'");
        }
      }
    }
  }
}

std::unique_ptr<State> DecoderOnlyPipelineModel::CreateState(DeviceSpan<int32_t> sequence_lengths,
                                                             const GeneratorParams& params) const {
  return std::make_unique<DecoderOnlyPipelineState>(*this, sequence_lengths, params);
}

IntermediatePipelineState::IntermediatePipelineState(const DecoderOnlyPipelineModel& model, const GeneratorParams& params,
                                                     size_t pipeline_state_index)
    : State{params, model},
      id_{pipeline_state_index},
      model_{model} {}

bool IntermediatePipelineState::HasInput(std::string_view name) const {
  return std::any_of(model_.config_->model.decoder.pipeline[id_].inputs.begin(),
                     model_.config_->model.decoder.pipeline[id_].inputs.end(),
                     [&name](const std::string& elem) { return elem == name; });
}

bool IntermediatePipelineState::HasOutput(std::string_view name) const {
  return std::any_of(model_.config_->model.decoder.pipeline[id_].outputs.begin(),
                     model_.config_->model.decoder.pipeline[id_].outputs.end(),
                     [&name](const std::string& elem) { return elem == name; });
}

bool IntermediatePipelineState::SupportsPrimaryDevice() const {
  if (model_.p_device_->GetType() == DeviceType::CPU ||
      model_.p_device_->GetType() == DeviceType::QnnHtp ||
      model_.p_device_->GetType() == DeviceType::QnnGpu) {
    return true;
  } else if (model_.p_device_->GetType() == DeviceType::CUDA) {
    if (!model_.config_->model.decoder.pipeline[id_].session_options.has_value()) {
      // No session options, so this session uses the default session options.
      // Default session options supports the cuda device type.
      return true;
    } else if (auto& provider_options = (*model_.config_->model.decoder.pipeline[id_].session_options).provider_options;
               std::any_of(provider_options.begin(), provider_options.end(),
                           [](const Config::ProviderOptions& elem) { return elem.name == "cuda"; })) {
      // cuda is listed as one of the providers. This session supports the cuda device type.
      return true;
    } else {
      // cuda is not listed as one of the providers. This session does not support the cuda device type.
      return false;
    }
  }

  return false;
}

DeviceSpan<float> IntermediatePipelineState::Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                                                 DeviceSpan<int32_t> next_indices) {
  if (!model_.sessions_[id_]) {
    auto* model = const_cast<DecoderOnlyPipelineModel*>(&model_);
    const auto& stage = model_.config_->model.decoder.pipeline[id_];
    auto session =
        model->CreateSession(model_.ort_env_, stage.filename, model_.GetSessionOptions(stage.model_id),
                             /*is_session_recreation=*/true);
    model->ValidateStageKvCacheLayout(stage, *session);
    model->sessions_[id_] = std::move(session);
  }

  if (model_.config_->model.decoder.pipeline[id_].run_options.has_value()) {
    State::SetRunOptions(model_.config_->model.decoder.pipeline[id_].run_options.value());
  }
  State::Run(*model_.sessions_[id_]);
  return {};
}

using NameToLayerIdxMap = std::unordered_map<std::string, size_t>;

static NameToLayerIdxMap GeneratePastKeyNameToLayerIdxMap(const Config& config) {
  const size_t num_layers = config.model.decoder.num_hidden_layers;
  const std::string& past_key_name_template = config.model.decoder.inputs.past_key_names;
  NameToLayerIdxMap m{};
  for (size_t i = 0; i < num_layers; ++i) {
    m.emplace(ComposeKeyValueName(past_key_name_template, static_cast<int>(i)), i);
  }
  return m;
}

static std::vector<size_t> GetLayerIndicesSetFromPastKeyNameInputs(
    const NameToLayerIdxMap& past_key_name_to_layer_idx, std::span<const std::string> inputs) {
  std::vector<size_t> layer_indices{};
  for (const auto& input_name : inputs) {
    const auto it = past_key_name_to_layer_idx.find(input_name);
    if (it != past_key_name_to_layer_idx.end()) {
      layer_indices.push_back(it->second);
    }
  }
  // sort and remove duplicates
  std::sort(layer_indices.begin(), layer_indices.end());
  layer_indices.erase(std::unique(layer_indices.begin(), layer_indices.end()),
                      layer_indices.end());
  return layer_indices;
}

DecoderOnlyPipelineState::DecoderOnlyPipelineState(const DecoderOnlyPipelineModel& model,
                                                   DeviceSpan<int32_t> sequence_lengths,
                                                   const GeneratorParams& params)
    : State{params, model},
      input_ids_{CreateInputIDs(*this)},
      model_{model},
      key_value_cache_{model_.p_device_kvcache_->CreateKeyValueCache(*this)},
      do_key_value_cache_partial_update_{key_value_cache_ && key_value_cache_->IsPartialUpdateSupported()},
      // Pipeline stages currently run without graph capture, so do not alternate recurrent-state
      // graph variants that the stage runner never selects.
      recurrent_state_{CreateRecurrentState(*this, /*graph_capture_variants_supported=*/false)},
      position_inputs_{model_.p_device_inputs_->CreatePositionInputs(*this, sequence_lengths, model_.config_->model.decoder.inputs.attention_mask)} {
  input_ids_->Add();
  position_inputs_->Add();
  logits_.Add();
  if (key_value_cache_) {
    key_value_cache_->Add();
  }
  if (recurrent_state_) {
    recurrent_state_->Add();
  }

  const auto& config_pipeline = model_.config_->model.decoder.pipeline;

  for (size_t i = 0; i < config_pipeline.size(); ++i) {
    auto pipeline_model_state = std::make_unique<IntermediatePipelineState>(model_, params, pipeline_states_.size());
    pipeline_states_.emplace_back(std::move(pipeline_model_state));
  }

  if (do_key_value_cache_partial_update_) {
    const auto past_key_name_to_layer_idx = GeneratePastKeyNameToLayerIdxMap(*model_.config_);

    std::map<std::vector<size_t>, size_t> layer_indices_to_update_record_idx{};
    std::unordered_set<size_t> layer_indices_encountered{};

    for (size_t i = 0; i < config_pipeline.size(); ++i) {
      const auto& pipeline_model = config_pipeline[i];

      const auto layer_indices = GetLayerIndicesSetFromPastKeyNameInputs(past_key_name_to_layer_idx,
                                                                         pipeline_model.inputs);

      if (layer_indices.empty()) {
        continue;
      }

      size_t record_idx{};

      if (auto layer_indices_to_update_record_it = layer_indices_to_update_record_idx.find(layer_indices);
          layer_indices_to_update_record_it != layer_indices_to_update_record_idx.end()) {
        // we have seen this exact set of layer indices before. reuse the existing record.
        record_idx = layer_indices_to_update_record_it->second;
      } else {
        // verify that the new set of layer indices is valid.
        // i.e., it is disjoint with the set of all layer indices we've seen so far.
        const bool layer_indices_valid =
            std::all_of(layer_indices.begin(), layer_indices.end(),
                        [&layer_indices_encountered](size_t layer_idx) {
                          return layer_indices_encountered.find(layer_idx) == layer_indices_encountered.end();
                        });

        if (!layer_indices_valid) {
          throw std::runtime_error(
              "Invalid layer indices. Layer index sets for partial key value cache update must be either an exact "
              "match with another set or disjoint with all other sets.");
        }

        // add a new record
        auto record = PartialKeyValueCacheUpdateRecord{};
        record.layer_indices = layer_indices;

        partial_kv_cache_update_records_.emplace_back(std::move(record));
        record_idx = partial_kv_cache_update_records_.size() - 1;

        // add layer_indices to what we've seen so far
        layer_indices_encountered.insert(layer_indices.begin(), layer_indices.end());
        layer_indices_to_update_record_idx.emplace(layer_indices, record_idx);
      }

      pipeline_state_id_to_partial_kv_cache_update_record_idx_.emplace(i, record_idx);
    }

    if (!partial_kv_cache_update_records_.empty()) {
      key_value_cache_update_worker_thread_.emplace();
    }
  }
}

void DecoderOnlyPipelineState::SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) {
  extra_inputs_.Add(extra_inputs, model_.decoder_input_names_);
}

bool DecoderOnlyPipelineState::SupportsExplicitPrefillLengths() const {
  return dynamic_cast<const Qwen2VLPositionInputs*>(position_inputs_.get()) == nullptr;
}

bool DecoderOnlyPipelineState::CanSkipLmHeadStage(size_t stage_id) const {
  const auto& stage = model_.config_->model.decoder.pipeline[stage_id];
  if (!stage.is_lm_head || stage.reset_session_idx > -1) {
    return false;
  }
  if (pipeline_state_id_to_partial_kv_cache_update_record_idx_.find(stage_id) !=
      pipeline_state_id_to_partial_kv_cache_update_record_idx_.end()) {
    return false;
  }
  const auto& logits_name = model_.config_->model.decoder.outputs.logits;
  if (logits_name.empty() || stage.outputs.empty() ||
      stage.output_names_forwarder.find(logits_name) != stage.output_names_forwarder.end()) {
    return false;
  }
  if (!std::all_of(stage.outputs.begin(), stage.outputs.end(),
                   [&logits_name](const std::string& output) { return output == logits_name; })) {
    return false;
  }
  if (model_.sessions_[stage_id]) {
    const auto session_outputs = model_.sessions_[stage_id]->GetOutputNames();
    if (session_outputs.empty() ||
        !std::all_of(session_outputs.begin(), session_outputs.end(),
                     [&logits_name](const std::string& output) { return output == logits_name; })) {
      return false;
    }
  }
  return true;
}

void DecoderOnlyPipelineState::SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) {
  if (!adapters) {
    throw std::runtime_error("Adapters container must not be null.");
  }
  if (active_adapters_ && active_adapters_.get() != adapters) {
    throw std::runtime_error("Generator state can only register a single Adapters container.");
  }

  // Acquire a temporary pin reference together with the parameter names under one lock so
  // another thread cannot unload and reload a different adapter under `adapter_name` before
  // per-stage references are acquired below.
  auto [pinned_adapter, adapter_params] = adapters->AcquireAdapterWithParameterNames(adapter_name);
  (void)pinned_adapter;
  struct ScopedAdapterPin {
    Adapters* adapters;
    const std::string& adapter_name;
    ~ScopedAdapterPin() {
      try {
        adapters->ReleaseAdapter(adapter_name);
      } catch (...) {
      }
    }
  } pin{adapters, adapter_name};

  const auto& pipeline_cfg = model_.config_->model.decoder.pipeline;
  std::vector<size_t> target_stage_indices;
  for (size_t i = 0; i < pipeline_states_.size(); ++i) {
    if (i >= model_.stage_unbound_inputs_.size() || i >= pipeline_cfg.size()) {
      continue;
    }
    const auto& stage_cfg = pipeline_cfg[i];
    if (!stage_cfg.run_on_prompt && !stage_cfg.run_on_token_gen) {
      continue;
    }
    const StageAdapterMatch match = ClassifyStageAdapterMatch(model_.stage_unbound_inputs_[i], adapter_params);
    if (match == StageAdapterMatch::kPartial) {
      throw std::runtime_error("Pipeline stage " + stage_cfg.model_id +
                               " exposes only a subset of parameters for LoRA adapter: " + adapter_name);
    }
    if (match == StageAdapterMatch::kFull) {
      target_stage_indices.push_back(i);
    }
  }
  if (target_stage_indices.empty()) {
    throw std::runtime_error("No pipeline stage in decoder-pipeline model accepts LoRA adapter: " + adapter_name);
  }

  struct PreparedStageActivation {
    IntermediatePipelineState* state{};
    std::shared_ptr<Adapters> adapters_ref;
    std::unique_ptr<OrtRunOptions> run_options;
    std::string name_copy;
  };

  auto outer_adapters_ref = active_adapters_ ? active_adapters_ : adapters->shared_from_this();
  std::vector<PreparedStageActivation> prepared;
  prepared.reserve(target_stage_indices.size());

  size_t acquired_refs = 0;
  bool committed = false;
  struct ScopedAcquireRollback {
    Adapters* adapters;
    const std::string& adapter_name;
    size_t& count;
    bool& committed;
    ~ScopedAcquireRollback() {
      if (!committed) {
        for (size_t i = 0; i < count; ++i) {
          try {
            adapters->ReleaseAdapter(adapter_name);
          } catch (...) {
          }
        }
      }
    }
  } rollback{adapters, adapter_name, acquired_refs, committed};

  // Prepare replacement OrtRunOptions and string storage for every target stage before mutating live state.
  for (size_t stage_idx : target_stage_indices) {
    auto* state = pipeline_states_[stage_idx].get();
    const auto& stage_cfg = pipeline_cfg[stage_idx];
    const auto& existing_container = state->GetActiveAdaptersContainer();
    if (existing_container && existing_container.get() != adapters) {
      throw std::runtime_error("Generator state can only register a single Adapters container.");
    }
    adapters->ValidateNoParameterOverlap(state->adapter_names_, adapter_name, adapter_params);

    auto staged_run_options = OrtRunOptions::Create();
    if (stage_cfg.run_options.has_value()) {
      for (const auto& [key, value] : *stage_cfg.run_options) {
        ApplyRunOption(*staged_run_options, key.c_str(), value.c_str());
      }
    }
    if (state->session_terminated_) {
      staged_run_options->SetTerminate();
    }
    for (const auto& existing_name : state->adapter_names_) {
      staged_run_options->AddActiveLoraAdapter(*adapters->GetAdapter(existing_name));
    }

    const OrtLoraAdapter* lora_adapter = adapters->AcquireAdapter(adapter_name);
    ++acquired_refs;
    staged_run_options->AddActiveLoraAdapter(*lora_adapter);

    std::string name_copy{adapter_name};
    auto stage_adapters_ref = existing_container ? existing_container : adapters->shared_from_this();
    state->adapter_names_.reserve(state->adapter_names_.size() + 1);

    prepared.push_back(PreparedStageActivation{
        state, std::move(stage_adapters_ref), std::move(staged_run_options), std::move(name_copy)});
  }

  // Commit all prepared stage updates with non-throwing moves; each IntermediatePipelineState
  // owns and releases its acquired adapter references in ~State().
  committed = true;
  for (auto& item : prepared) {
    item.state->CommitPreparedAdapter(
        std::move(item.adapters_ref), std::move(item.run_options), std::move(item.name_copy));
  }
  active_adapters_ = std::move(outer_adapters_ref);
}

void DecoderOnlyPipelineState::RunPipeline(int total_length, DeviceSpan<int32_t>& next_tokens,
                                           DeviceSpan<int32_t> next_indices, bool run_lm_head,
                                           size_t post_chunk_kv_width) {
  for (auto& pipeline_state : pipeline_states_) {
    if (first_run_ && !model_.config_->model.decoder.pipeline[pipeline_state->id_].run_on_prompt) {
      continue;
    } else if (first_run_ && !run_lm_head && CanSkipLmHeadStage(pipeline_state->id_)) {
      continue;
    } else if (!first_run_ && !model_.config_->model.decoder.pipeline[pipeline_state->id_].run_on_token_gen) {
      continue;
    }

    DurationTrace trace{MakeString("DecoderOnlyPipelineState::RunPipeline[", pipeline_state->id_, "]")};

    if (model_.config_->model.decoder.pipeline[pipeline_state->id_].reset_session_idx > -1) {
      if (model_.config_->model.decoder.pipeline[pipeline_state->id_].reset_session_idx >=
          static_cast<int>(model_.sessions_.size())) {
        throw std::runtime_error(
            MakeString("Invalid reset_session_idx ", model_.config_->model.decoder.pipeline[pipeline_state->id_].reset_session_idx,
                       " for pipeline model ", model_.config_->model.decoder.pipeline[pipeline_state->id_].model_id));
      }
      (const_cast<DecoderOnlyPipelineModel*>(&model_))->sessions_[model_.config_->model.decoder.pipeline[pipeline_state->id_].reset_session_idx].reset();
    }

    auto* const partial_kv_cache_update_record = [&]() -> PartialKeyValueCacheUpdateRecord* {
      auto it = pipeline_state_id_to_partial_kv_cache_update_record_idx_.find(pipeline_state->id_);
      if (it != pipeline_state_id_to_partial_kv_cache_update_record_idx_.end()) {
        return &partial_kv_cache_update_records_[it->second];
      }
      return nullptr;
    }();

    // If there is any outstanding partial KV cache update, wait for it to finish.
    // It is important to synchronize at this point, before setting input/output tensors for this pipeline state run,
    // because a KV cache update may replace the KV cache input/output tensors.
    if (partial_kv_cache_update_record) {
      if (partial_kv_cache_update_record->outstanding_update.valid()) {
        partial_kv_cache_update_record->outstanding_update.get();
      }
    }

    // Clear the intermediate pipeline state outputs from the previous runs.
    // These outputs will be replaced by the outputs from the current run.
    for (const auto& output_name : pipeline_state->output_names_) {
      if (auto iter = ortvalue_store_.find(output_name); iter != ortvalue_store_.end()) {
        ortvalue_store_.erase(iter);
      }
    }
    pipeline_state->ClearIO();

    OnStageStart(pipeline_state->id_);

    // Managed inputs and outputs are those inputs and outputs that the
    // Model knows how to create and update from one run to the next.

    // Add all the managed inputs to the intermediate pipeline state
    for (const auto& input_name : input_names_) {
      if (pipeline_state->HasInput(input_name)) {
        if (!pipeline_state->SupportsPrimaryDevice()) {
          throw std::runtime_error(
              MakeString("Managed input ", input_name, " resides on the primary device type (",
                         static_cast<int>(model_.p_device_->GetType()), "). But the pipeline model ",
                         model_.config_->model.decoder.pipeline[pipeline_state->id_].model_id,
                         " is expecting it to reside elsewhere."));
        }
        pipeline_state->input_names_.push_back(input_name);
        pipeline_state->inputs_.push_back(State::GetInput(input_name));
      }
    }

    // Add outputs from the previous pipeline states to the current pipeline state
    for (auto& [name, ortvalue] : ortvalue_store_) {
      if (pipeline_state->HasInput(name)) {
        pipeline_state->input_names_.push_back(name.c_str());
        pipeline_state->inputs_.push_back(ortvalue.get());
      }
    }

    // Add all the managed outputs to the intermediate pipeline state
    for (const auto& output_name : output_names_) {
      if (pipeline_state->HasOutput(output_name)) {
        if (!pipeline_state->SupportsPrimaryDevice()) {
          throw std::runtime_error(
              MakeString("Managed output ", output_name, " resides on the primary device type (",
                         static_cast<int>(model_.p_device_->GetType()), "). But the pipeline model ",
                         model_.config_->model.decoder.pipeline[pipeline_state->id_].model_id,
                         " is expecting it to reside elsewhere."));
        }
        pipeline_state->output_names_.push_back(output_name);
        pipeline_state->outputs_.push_back(State::GetOutput(output_name));
      }
    }

    // Output of pipeline models could also be managed inputs.
    // For example, the output of a pipeline model could be the key-value cache.
    // In such cases, use the managed output buffers and register them with the pipeline model as outputs.
    for (const auto& input_name : input_names_) {
      if (pipeline_state->HasOutput(input_name)) {
        if (!pipeline_state->SupportsPrimaryDevice()) {
          throw std::runtime_error(
              MakeString("Managed input ", input_name, " resides on the primary device type (",
                         static_cast<int>(model_.p_device_->GetType()), "). But the pipeline model ",
                         model_.config_->model.decoder.pipeline[pipeline_state->id_].model_id,
                         " is expecting it to reside elsewhere."));
        }
        pipeline_state->output_names_.push_back(input_name);
        pipeline_state->outputs_.push_back(State::GetInput(input_name));
      }
    }

    // Add all the remaining outputs for the intermediate pipeline state
    for (const auto& output_name : model_.config_->model.decoder.pipeline[pipeline_state->id_].outputs) {
      if (std::none_of(pipeline_state->output_names_.begin(), pipeline_state->output_names_.end(),
                       [&](const std::string& elem) { return elem == output_name; })) {
        pipeline_state->output_names_.push_back(output_name.c_str());
        pipeline_state->outputs_.push_back(nullptr);
      }
    }

    // Run the intermediate pipeline state
    pipeline_state->Run(total_length, next_tokens, next_indices);

    // Commit this stage's KV cache outputs asynchronously on the worker thread.
    if (partial_kv_cache_update_record) {
      assert(key_value_cache_update_worker_thread_.has_value());
      auto commit_fn = [&key_value_cache = *key_value_cache_.get(),
                        layer_indices = partial_kv_cache_update_record->layer_indices,
                        post_chunk_kv_width]() {
        key_value_cache.CommitLayers(layer_indices, post_chunk_kv_width);
      };
      partial_kv_cache_update_record->outstanding_update = key_value_cache_update_worker_thread_->Enqueue(commit_fn);
    }

    // Transfer ownership of all the non-managed outputs from the current pipeline state to the ortvalue store.
    // All non managed outputs are assumed to be on CPU
    for (size_t i = 0; i < pipeline_state->output_names_.size(); ++i) {
      if (std::none_of(output_names_.begin(), output_names_.end(),
                       [&](const std::string& elem) { return elem == pipeline_state->output_names_[i]; }) &&
          std::none_of(input_names_.begin(), input_names_.end(),
                       [&](const std::string& elem) { return elem == pipeline_state->output_names_[i]; })) {
        auto forwarded_output = model_.config_->model.decoder.pipeline[pipeline_state->id_].output_names_forwarder.find(pipeline_state->output_names_[i]);
        if (forwarded_output != model_.config_->model.decoder.pipeline[pipeline_state->id_].output_names_forwarder.end()) {
          ortvalue_store_[forwarded_output->second] = std::unique_ptr<OrtValue>(pipeline_state->outputs_[i]);
        } else {
          ortvalue_store_[pipeline_state->output_names_[i]] = std::unique_ptr<OrtValue>(pipeline_state->outputs_[i]);
        }
      }
    }

    // Notify derived classes that this pipeline stage has completed.
    // This allows e.g. Qwen VL to inject vision embeddings after the embeddings stage.
    OnStageComplete(pipeline_state->id_);
  }

  if (key_value_cache_ && !do_key_value_cache_partial_update_) {
    key_value_cache_->OnRunComplete();
  }
}

void DecoderOnlyPipelineState::WaitForPendingKeyValueCacheUpdates() {
  for (auto& record : partial_kv_cache_update_records_) {
    if (record.outstanding_update.valid()) {
      record.outstanding_update.get();
    }
  }
}

DeviceSpan<float> DecoderOnlyPipelineState::Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                                                DeviceSpan<int32_t> next_indices) {
  DurationTrace trace{"DecoderOnlyPipelineState::Run"};

  const size_t num_tokens = next_tokens.size();
  const auto explicit_valid_range = std::exchange(prefill_valid_range_, std::nullopt);
  auto row_valid_lengths = std::exchange(prefill_row_valid_lengths_, {});
  const bool is_prefill = std::exchange(prefill_pending_, false);
  const auto& sliding_window = model_.config_->model.decoder.sliding_window;
  const bool has_sliding_window =
      sliding_window.has_value() &&
      (sliding_window->slide_inputs || sliding_window->slide_key_value_cache);
  first_run_ = has_sliding_window ? (is_prefill || num_tokens > 1) : (num_tokens > 1);

  std::optional<ValidTokenRange> valid_range;
  if (params_->BatchBeamSize() == 1) {
    if (!is_prefill) {
      valid_range = ValidTokenRange{0, num_tokens};
    } else if (explicit_valid_range.has_value()) {
      explicit_valid_range->ValidateForInputSize(num_tokens);
      valid_range = *explicit_valid_range;
    } else {
      valid_range = InferPrefillValidTokenRangeFromPadId(model_, next_tokens);
    }
  } else if (!row_valid_lengths.empty()) {
    position_inputs_->PreparePrefillBatch(row_valid_lengths);
  }

  const bool slide_inputs = sliding_window.has_value() && sliding_window->slide_inputs;
  const bool slide_prefill = is_prefill && slide_inputs;
  size_t chunk_size = num_tokens;
  size_t num_chunks = 1;
  size_t logits_chunk_index = 0;
  if (slide_prefill) {
    chunk_size = static_cast<size_t>(sliding_window->window_size);
    num_chunks = (num_tokens + chunk_size - 1) / chunk_size;
    logits_chunk_index = num_chunks - 1;
    if (valid_range.has_value()) {
      if (!valid_range->empty()) {
        logits_chunk_index = (valid_range->end - 1) / chunk_size;
      } else if (sliding_window->alignment == "left") {
        logits_chunk_index = 0;
      }
    }
    input_ids_->PreparePrefill(num_tokens, valid_range);
    if (valid_range.has_value()) {
      position_inputs_->PreparePrefill(num_tokens, *valid_range);
    }
  }

  const bool prepare_kv_upfront = is_prefill || num_tokens != 1;
  if (prepare_kv_upfront) {
    WaitForPendingKeyValueCacheUpdates();
  }
  const bool has_pending_kv_updates =
      do_key_value_cache_partial_update_ &&
      std::any_of(partial_kv_cache_update_records_.begin(),
                  partial_kv_cache_update_records_.end(),
                  [](const PartialKeyValueCacheUpdateRecord& record) {
                    return record.outstanding_update.valid();
                  });
  if (recurrent_state_) {
    recurrent_state_->Update();
  }

  DeviceSpan<float> saved_logits{};
  int chunk_end_length = total_length - static_cast<int>(num_tokens);
  for (size_t i = 0; i < num_chunks; ++i) {
    const size_t chunk_offset = i * chunk_size;
    const size_t current_chunk_size = std::min(chunk_size, num_tokens - chunk_offset);
    auto chunk_tokens = next_tokens.subspan(chunk_offset, current_chunk_size);
    const std::optional<ValidTokenRange> chunk_valid =
        valid_range.has_value()
            ? std::optional<ValidTokenRange>{valid_range->Slice(chunk_offset, current_chunk_size)}
            : std::nullopt;
    chunk_end_length += static_cast<int>(current_chunk_size);

    input_ids_->Update(chunk_tokens, chunk_valid);
    const size_t new_length = static_cast<size_t>(input_ids_->GetShape()[1]);
    if (slide_prefill && chunk_valid.has_value()) {
      position_inputs_->UpdatePrefillWindow(chunk_tokens, *chunk_valid, chunk_end_length, static_cast<int>(new_length));
    } else {
      position_inputs_->Update(chunk_tokens, chunk_end_length, static_cast<int>(new_length));
    }
    if (key_value_cache_ &&
        (!do_key_value_cache_partial_update_ || (i == 0 && !has_pending_kv_updates))) {
      const size_t next_kv_width = ResolveKeyValueCacheSlotWidth(
          model_.config_->model.decoder, is_prefill, new_length);
      key_value_cache_->Prepare(next_indices, chunk_end_length, next_kv_width);
    }

    auto next_windowed_tokens = WrapTensor<int32_t>(*model_.p_device_inputs_, *input_ids_->Get());
    logits_.Update(next_windowed_tokens, new_length, chunk_valid, row_valid_lengths);

    const size_t post_chunk_kv_width = (slide_prefill && i + 1 < num_chunks) ? chunk_size : size_t{1};
    RunPipeline(chunk_end_length, next_tokens, next_indices,
                /*run_lm_head=*/(i == logits_chunk_index),
                post_chunk_kv_width);

    if (i == logits_chunk_index && logits_chunk_index + 1 < num_chunks) {
      auto chunk_logits = logits_.Get();
      saved_logits = model_.p_device_logits_->Allocate<float>(chunk_logits.size());
      saved_logits.CopyFrom(chunk_logits);
    }
  }

  // Clear the outputs of the pipeline models that are only run on prompt since this cannot happen earlier.
  if (!first_run_) {
    for (auto& pipeline_state : pipeline_states_) {
      if (!model_.config_->model.decoder.pipeline[pipeline_state->id_].run_on_token_gen) {
        for (const auto& output_name : pipeline_state->output_names_) {
          if (auto iter = ortvalue_store_.find(output_name); iter != ortvalue_store_.end()) {
            ortvalue_store_.erase(iter);
          }
        }
      }
    }
  }

  first_run_ = false;

  return saved_logits.empty() ? logits_.Get() : saved_logits;
}

OrtValue* DecoderOnlyPipelineState::GetOutput(const char* name) {
  // Check the ortvalue store to search if name is one of the non-managed output.
  auto it = ortvalue_store_.find(name);
  if (it != ortvalue_store_.end()) {
    return it->second.get();
  }

  // Search managed outputs saved in this State.
  return State::GetOutput(name);
}

}  // namespace Generators
