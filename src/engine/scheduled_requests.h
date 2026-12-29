// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <random>

#include "execution_context.h"
#include "executor_result.h"
#include "request.h"

namespace Generators {

struct DecoderIO;

enum class BatchedGuidanceMaskStatus {
  NoEligibleGuidance,
  Ready,
  FallbackRequired,
};

TargetTokenSelection BuildTopKTargetSelection(
    std::span<const int32_t> tokens, std::span<const float> scores,
    const EffectiveTurnPolicy& policy);

int32_t HostVerificationArgMax(std::span<const float> scores);
int32_t HostVerificationArgMaxFp16(std::span<const uint16_t> scores);

BatchedGuidanceMaskStatus CollectBatchedGuidanceMasks(
    std::span<const std::shared_ptr<Request>> requests,
    size_t words_per_row,
    std::vector<uint32_t>& masks);

// Returns the base pointer of the packed logits block when every entry is a full vocabulary row
// laid out back to back, or nullptr otherwise. A sampled request that verified drafts contributes
// an empty row, which has no backing buffer at all, so every row must be proven before any pointer
// is taken from one.
float* PackedLogitsRowBase(std::vector<DeviceSpan<float>>& logits, size_t vocab_size);

struct BatchedSamplingPlan {
  void Reserve(size_t capacity, size_t verification_capacity) {
    requests.reserve(capacity);
    result_indices.reserve(capacity);
    logits.reserve(capacity);
    params.reserve(capacity);
    states.reserve(capacity);
    verification_tokens.reserve(verification_capacity);
  }

  void Clear() {
    requests.clear();
    result_indices.clear();
    logits.clear();
    params.clear();
    states.clear();
  }

  std::vector<Request*> requests;
  std::vector<size_t> result_indices;
  std::vector<DeviceSpan<float>> logits;
  std::vector<BatchedSamplingParams> params;
  std::vector<BatchedSamplerState*> states;
  std::vector<uint32_t> guidance_masks;
  DeviceSpan<uint32_t> guidance_device_masks;
  std::vector<int32_t> verification_tokens;
};

struct ScheduledRequests {
  ~ScheduledRequests();
  ScheduledRequests(ScheduledRequests&&) noexcept;
  ScheduledRequests& operator=(ScheduledRequests&&) noexcept;
  ScheduledRequests(const ScheduledRequests&) = delete;
  ScheduledRequests& operator=(const ScheduledRequests&) = delete;
  ScheduledRequests(std::vector<std::shared_ptr<Request>> requests,
                    std::shared_ptr<Model> model,
                    BatchedSampler* batched_sampler,
                    BatchedSamplingPlan* sampling_plan);

  ScheduledRequests(const StepPlan& plan,
                    std::shared_ptr<Model> model,
                    BatchedSampler* batched_sampler,
                    BatchedSamplingPlan* sampling_plan);

  ExecutionContext& CreateExecutionContext();

  std::shared_ptr<GeneratorParams> Params();

  auto begin() const {
    return requests_.begin();
  }

  auto end() const {
    return requests_.end();
  }

  size_t size() const {
    return requests_.size();
  }

  explicit operator bool() const { return !requests_.empty(); };

  auto operator[](size_t idx) const {
    assert(idx < requests_.size());
    return requests_[idx];
  }

  const std::vector<std::shared_ptr<Request>>& Requests() const { return requests_; }

  void AddDecoderState(std::unique_ptr<DecoderIO> decoder_state);

  Tensor* HiddenStates() const;
  Tensor* AuxHiddenStates() const;

  std::vector<DeviceSpan<float>> ProcessLogits();

  void GenerateNextTokens(std::vector<RequestStepResult>& results);
  // For a ModelExecutor that selects its own tokens (ModelExecutor::SelectsOwnTokens): BeginBackendStep declares the
  // rows of the step and StageBackendRow hands over each row's result. GenerateNextTokens validates the whole batch
  // and commits the selected tokens through Request::CommitExternalTokens instead of sampling logits.
  void BeginBackendStep(std::vector<BackendPlannedRow> plan);
  void StageBackendRow(size_t request_row, BackendRowResult result);
  void SetBackendLimits(size_t max_slots, size_t max_result_tokens) {
    backend_max_slots_ = max_slots;
    backend_max_result_tokens_ = max_result_tokens;
  }
  StepOutputKind OutputKind() const { return output_kind_; }
  const std::vector<BackendRowResult>& BackendRows() const { return backend_rows_; }
  const std::vector<TokenCommitAck>& CommitAcks() const { return commit_acks_; }
  void ScheduleGuidanceMasks() noexcept;
  void BeginTransaction();
  void GenerateNextTokensForTransaction(
      const StepPlan& plan,
      std::vector<RequestStepResult>& results);
  void RestoreStateForTransaction();
  void CommitStateForTransaction();

 private:
  friend struct test::EngineRunTestAccess;

  // Whether a request without drafts samples on the host with the noise that its drafter has seen (Request::SamplesWithSharedNoise).
  bool SamplesDraftFreeWithNoise(size_t request_index) const;

  bool PrepareBatchedSamplingPlan(bool require_transaction_support);
  void ValidateBackendRows() const;
  bool TryGenerateNextTokensBatched(std::vector<DeviceSpan<float>>& logits,
                                    bool guidance_applied,
                                    std::vector<RequestStepResult>* results = nullptr);
  bool TryApplyBatchedGuidanceMasks(std::vector<DeviceSpan<float>>& logits);
  // Verifies each drafted request's proposal against the target model's own rows, rewinds the
  // rejected tail, and returns the one row per request that the sampler must select from. For a
  // randomly sampled request, selected_tokens holds the accepted deterministic proposal prefix
  // plus the target-distributed correction or bonus token to commit; confirmed_draft_counts[i] is
  // that same request's confirmed prefix length alone (excluding the trailing correction/bonus),
  // used by the caller to tell a confirmed final draft apart from a replacement/bonus token when a
  // stop match or the turn/context limit ends verification on the request's last staged token. For a
  // greedy drafted request, greedy_tokens[i] is the target's argmax on the row after the accepted
  // prefix (the correction or bonus token); it is -1 for every other request. Sampled trees
  // also record cumulative evaluated sibling counts at each output for stop truncation.
  std::vector<DeviceSpan<float>> SelectSampledRows(
      std::vector<DeviceSpan<float>>& verify_rows,
      std::vector<std::vector<int32_t>>& selected_tokens,
      std::vector<size_t>& confirmed_draft_counts,
      std::vector<std::vector<size_t>>& sampled_tree_evaluated,
      std::vector<std::vector<std::mt19937>>& rng_checkpoints,
      std::vector<int32_t>& greedy_tokens);

  std::vector<std::shared_ptr<Request>> requests_;
  // Drafts the transaction stages onto each request's sequence, in scheduled row order. Empty
  // outside a dynamic step plan.
  std::vector<size_t> draft_token_counts_;
  StepOutputKind output_kind_{StepOutputKind::DecoderOutputs};
  std::vector<BackendPlannedRow> backend_plan_;
  std::vector<BackendRowResult> backend_rows_;
  std::vector<size_t> backend_request_rows_;
  std::vector<TokenCommitAck> commit_acks_;
  size_t backend_max_slots_{std::numeric_limits<size_t>::max()};
  size_t backend_max_result_tokens_{kMaxGeneratedTokensPerStep};
  bool backend_committed_{};
  std::shared_ptr<Model> model_;
  std::unique_ptr<DecoderIO> decoder_state_;
  std::unique_ptr<ExecutionContext> execution_context_;
  std::shared_ptr<GeneratorParams> params_;
  BatchedSampler* batched_sampler_{};
  BatchedSamplingPlan* sampling_plan_{};
  // Every device RNG state this transaction checkpointed: the batched sampling plan's states plus
  // the states of any request whose pending turn reseed is about to overwrite one. Only a state in
  // here may be reseeded inside the transaction, because only these can be rolled back.
  std::vector<BatchedSamplerState*> checkpointed_sampler_states_;
  size_t transaction_checkpoint_count_{};
  bool transaction_uses_batched_sampler_{};
  bool sampler_checkpoint_active_{};
};

}  // namespace Generators
