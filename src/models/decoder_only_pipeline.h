// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <future>
#include <optional>

#include "../worker_thread.h"
#include "model.h"
#include "models/io/input_ids.h"
#include "models/io/logits.h"
#include "io/kv_cache.h"
#include "io/windowed_kv_cache.h"
#include "models/io/position_inputs.h"
#include "models/io/extra_inputs.h"
#include "models/io/recurrent_state.h"

namespace Generators {

struct DecoderOnlyPipelineModel : Model {
  DecoderOnlyPipelineModel(std::unique_ptr<Config> config, OrtEnv& ort_env);

  DecoderOnlyPipelineModel(const DecoderOnlyPipelineModel&) = delete;
  DecoderOnlyPipelineModel& operator=(const DecoderOnlyPipelineModel&) = delete;

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths,
                                     const GeneratorParams& params) const override;

  void ValidateStageKvCacheLayout(OrtSession& session) const;

  std::vector<std::unique_ptr<OrtSession>> sessions_;
  // Cached at model load so SetExtraInputs, SetActiveAdapter, and stage recreation checks remain valid
  // after reset_session_idx unloads a stage, without mixing non-decoder sessions (e.g., vision_session_).
  std::vector<std::string> decoder_input_names_;
  std::vector<std::vector<std::string>> stage_input_names_;
  std::vector<std::unordered_set<std::string>> stage_unbound_inputs_;
  OrtEnv& ort_env_;
};

struct IntermediatePipelineState : State {
  IntermediatePipelineState(const DecoderOnlyPipelineModel& model, const GeneratorParams& params,
                            size_t pipeline_state_index);

  IntermediatePipelineState(const IntermediatePipelineState&) = delete;
  IntermediatePipelineState& operator=(const IntermediatePipelineState&) = delete;

  DeviceSpan<float> Run(int current_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices) override;

  bool HasInput(std::string_view name) const;

  bool HasOutput(std::string_view name) const;

  bool SupportsPrimaryDevice() const;

  using State::CommitPreparedAdapter;
  using State::GetActiveAdaptersContainer;

  size_t id_;

 private:
  const DecoderOnlyPipelineModel& model_;
};

struct DecoderOnlyPipelineState : State {
  DecoderOnlyPipelineState(const DecoderOnlyPipelineModel& model, DeviceSpan<int32_t> sequence_lengths,
                           const GeneratorParams& params);

  DecoderOnlyPipelineState(const DecoderOnlyPipelineState&) = delete;
  DecoderOnlyPipelineState& operator=(const DecoderOnlyPipelineState&) = delete;

  void SetExtraInputs(const std::vector<ExtraInput>& extra_inputs) override;
  bool SupportsExplicitPrefillLengths() const override;
  void SetActiveAdapter(Adapters* adapters, const std::string& adapter_name) override;
  void SetRunOption(const char* key, const char* value) override;

  DeviceSpan<float> Run(int total_length, DeviceSpan<int32_t>& next_tokens,
                        DeviceSpan<int32_t> next_indices) override;

  OrtValue* GetOutput(const char* name) override;

  void RunPipeline(int total_length, DeviceSpan<int32_t>& next_tokens,
                   DeviceSpan<int32_t> next_indices, bool run_lm_head,
                   size_t post_chunk_kv_width);

 protected:
  // Virtual hook called before a pipeline stage gathers its inputs.
  // Allows derived classes to update managed inputs for the stage about to run.
  virtual void OnStageStart(size_t stage_id) {}

  // Virtual hook called after each pipeline stage completes, before next stage starts.
  // Allows derived classes to modify stage outputs (e.g., inject vision embeddings).
  // stage_id: ID of the stage that just completed
  virtual void OnStageComplete(size_t stage_id) {}

  // Stores all the outputs from the previous pipeline state(s)
  std::unordered_map<std::string, std::unique_ptr<OrtValue>> ortvalue_store_;
  std::unique_ptr<InputIDs> input_ids_;  // Made protected for derived class access

 private:
  bool CanSkipLmHeadStage(size_t stage_id) const;
  void WaitForPendingKeyValueCacheUpdates();

  const DecoderOnlyPipelineModel& model_;
  std::vector<std::unique_ptr<IntermediatePipelineState>> pipeline_states_;

  struct PartialKeyValueCacheUpdateRecord {
    std::vector<size_t> layer_indices{};     // indicates which layers of the KV cache are to be updated
    std::future<void> outstanding_update{};  // future for an outstanding update task
  };

  std::map<size_t, size_t> pipeline_state_id_to_partial_kv_cache_update_record_idx_;
  std::vector<PartialKeyValueCacheUpdateRecord> partial_kv_cache_update_records_;

  Logits logits_{*this};
  std::shared_ptr<Adapters> active_adapters_;
  std::vector<std::pair<std::string, std::string>> runtime_run_options_;

  std::unique_ptr<KeyValueCache> key_value_cache_;
  const bool do_key_value_cache_partial_update_;
  std::optional<WorkerThread> key_value_cache_update_worker_thread_{};

  std::unique_ptr<RecurrentState> recurrent_state_;
  std::unique_ptr<PositionInputs> position_inputs_;
  ExtraInputs extra_inputs_{*this};
};

}  // namespace Generators
