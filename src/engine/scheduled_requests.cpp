// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "request.h"

#include "engine.h"
#include "request_index.h"
#include "../constrained_logits_processor.h"
#include "../decoding/speculative_sampling.h"
#include "../models/env_utils.h"
#include "../search.h"
#include "../shared_noise.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_set>

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace Generators {

ScheduledRequests::~ScheduledRequests() = default;
ScheduledRequests::ScheduledRequests(ScheduledRequests&&) noexcept = default;
ScheduledRequests& ScheduledRequests::operator=(ScheduledRequests&&) noexcept = default;

int32_t HostVerificationArgMax(std::span<const float> scores) {
  if (scores.empty()) {
    return 0;
  }
#if defined(__APPLE__) && defined(__aarch64__)
  if (scores.size() >= 16) {
    // Keep the first maximum, including signed-zero ties, and match the scalar `best < x` NaN
    // rules: if scores[0] is NaN then no subsequent comparison is true, so index 0 wins.
    if (std::isnan(scores[0])) {
      return 0;
    }
    const float32x4_t initial = vdupq_n_f32(scores[0]);
    float32x4_t a = initial, b = initial, c = initial, d = initial;
    const auto select_larger = [](float32x4_t best, const float* values) {
      const auto next = vld1q_f32(values);
      return vbslq_f32(vcgtq_f32(next, best), next, best);
    };
    const size_t vector_end = (scores.size() / 16) * 16;
    for (size_t i = 0; i < vector_end; i += 16) {
      a = select_larger(a, scores.data() + i);
      b = select_larger(b, scores.data() + i + 4);
      c = select_larger(c, scores.data() + i + 8);
      d = select_larger(d, scores.data() + i + 12);
    }
    float maximum = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a, b), vmaxnmq_f32(c, d)));
    for (size_t i = vector_end; i < scores.size(); ++i) {
      if (scores[i] > maximum) {
        maximum = scores[i];
      }
    }
    const float32x4_t broadcast = vdupq_n_f32(maximum);
    for (size_t i = 0; i < vector_end; i += 4) {
      const auto equal = vceqq_f32(vld1q_f32(scores.data() + i), broadcast);
      if (vmaxvq_u32(equal) != 0) {
        for (size_t lane = 0; lane < 4; ++lane) {
          if (scores[i + lane] == maximum) {
            return static_cast<int32_t>(i + lane);
          }
        }
      }
    }
    return static_cast<int32_t>(
        std::find(scores.begin() + static_cast<std::ptrdiff_t>(vector_end), scores.end(), maximum) -
        scores.begin());
  }
#endif
  // Explicit `best < x` scan rather than std::max_element so NaN inputs have well-defined
  // behavior across all STL implementations (strict weak ordering is violated by NaN).
  size_t best_index = 0;
  float best_value = scores[0];
  for (size_t i = 1; i < scores.size(); ++i) {
    if (best_value < scores[i]) {
      best_value = scores[i];
      best_index = i;
    }
  }
  return static_cast<int32_t>(best_index);
}

int32_t HostVerificationArgMaxFp16(std::span<const uint16_t> scores) {
  if (scores.empty()) {
    return 0;
  }
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  const auto* fp16 = reinterpret_cast<const __fp16*>(scores.data());
  if (scores.size() >= 32) {
    // IEEE-754 binary16 ordering is strictly identical to FP32 for all non-NaN values (including
    // signed-zero ties). Match HostVerificationArgMax's `best < x` NaN and first-maximum rules.
    if (std::isnan(static_cast<float>(fp16[0]))) {
      return 0;
    }
    const float16x8_t initial = vdupq_n_f16(fp16[0]);
    float16x8_t a = initial, b = initial, c = initial, d = initial;
    const auto select_larger = [](float16x8_t best, const __fp16* values) {
      const float16x8_t next = vld1q_f16(values);
      return vbslq_f16(vcgtq_f16(next, best), next, best);
    };
    const size_t vector_end = (scores.size() / 32) * 32;
    for (size_t i = 0; i < vector_end; i += 32) {
      a = select_larger(a, fp16 + i);
      b = select_larger(b, fp16 + i + 8);
      c = select_larger(c, fp16 + i + 16);
      d = select_larger(d, fp16 + i + 24);
    }
    __fp16 maximum = vmaxnmvq_f16(vmaxnmq_f16(vmaxnmq_f16(a, b), vmaxnmq_f16(c, d)));
    float maximum_f32 = static_cast<float>(maximum);
    for (size_t i = vector_end; i < scores.size(); ++i) {
      const float v = static_cast<float>(fp16[i]);
      if (v > maximum_f32) {
        maximum_f32 = v;
        maximum = fp16[i];
      }
    }
    const float16x8_t broadcast = vdupq_n_f16(maximum);
    for (size_t i = 0; i < vector_end; i += 8) {
      const uint16x8_t equal = vceqq_f16(vld1q_f16(fp16 + i), broadcast);
      if (vmaxvq_u16(equal) != 0) {
        for (size_t lane = 0; lane < 8; ++lane) {
          if (static_cast<float>(fp16[i + lane]) == maximum_f32) {
            return static_cast<int32_t>(i + lane);
          }
        }
      }
    }
    for (size_t i = vector_end; i < scores.size(); ++i) {
      if (static_cast<float>(fp16[i]) == maximum_f32) {
        return static_cast<int32_t>(i);
      }
    }
    return 0;
  }
#endif
  static const bool cpu_cast_is_ieee = []() {
    const uint16_t pos_inf = 0x7C00u;
    float out = 0.0f;
    ConvertFloat16ToFloat32(&pos_inf, &out, 1);
    return std::isinf(out);
  }();
  const auto to_float = cpu_cast_is_ieee ? Float16ToFloat32 : FastFloat16ToFloat32;
  size_t best_index = 0;
  float best_value = to_float(scores[0]);
  for (size_t i = 1; i < scores.size(); ++i) {
    const float v = to_float(scores[i]);
    if (best_value < v) {
      best_value = v;
      best_index = i;
    }
  }
  return static_cast<int32_t>(best_index);
}

TargetTokenSelection BuildTopKTargetSelection(
    std::span<const int32_t> tokens, std::span<const float> scores,
    const EffectiveTurnPolicy& policy) {
  TargetTokenSelection selection;
  const float max_score = scores[0];
  const float inverse_temperature = 1.0f / policy.temperature;
  std::vector<float> probabilities(scores.size());
  float sum = 0.0f;
  for (size_t i = 0; i < scores.size(); ++i) {
    probabilities[i] = std::exp((scores[i] - max_score) * inverse_temperature);
    sum += probabilities[i];
  }
  for (float& probability : probabilities)
    probability /= sum;

  float cumulative = 0.0f;
  for (size_t i = 0; i < scores.size(); ++i) {
    const float probability = probabilities[i];
    const bool keep_top_p = !(policy.top_p > 0.0f && policy.top_p < 1.0f) ||
                            cumulative < policy.top_p;
    cumulative += probability;
    if (keep_top_p) {
      selection.indices.push_back(tokens[i]);
      selection.probs.push_back(probability);
    }
  }
  const float retained_mass = std::accumulate(selection.probs.begin(), selection.probs.end(), 0.0f);
  for (float& probability : selection.probs)
    probability /= retained_mass;
  return selection;
}

namespace {

void TraceUbTreeTargetRow(const Request& request, int64_t position, int32_t node,
                          std::span<const float> scores, int32_t target) {
  int32_t runner_up = -1;
  for (size_t i = 0; i < scores.size(); ++i) {
    const auto token = static_cast<int32_t>(i);
    if (token != target && !std::isnan(scores[i]) &&
        (runner_up < 0 || scores[i] > scores[static_cast<size_t>(runner_up)])) {
      runner_up = token;
    }
  }
  std::ostringstream record;
  record << std::setprecision(9)
         << "{\"event\":\"ubtree_target_row\",\"request\":" << reinterpret_cast<uintptr_t>(&request)
         << ",\"turn\":" << request.CurrentTurnId() << ",\"position\":" << position
         << ",\"past\":" << request.ProcessedSequenceLength() << ",\"node\":" << node
         << ",\"target\":" << target << ",\"target_logit\":";
  const auto write_logit = [&](int32_t token) {
    if (token >= 0 && static_cast<size_t>(token) < scores.size() && std::isfinite(scores[static_cast<size_t>(token)])) {
      record << scores[static_cast<size_t>(token)];
    } else {
      record << "null";
    }
  };
  write_logit(target);
  record << ",\"runner_up\":" << runner_up << ",\"runner_up_logit\":";
  write_logit(runner_up);
  std::cout << "SpeculativeTrace " << record.str() << "}" << std::endl;
}

// Collapses Request::SelectNextToken's dispatch into the single (k, p, temperature) triple that
// each branch ends up handing to the sampler on CUDA, where SelectTop() is SampleTopKTopP(1, 0, 1),
// SampleTopK(k, t) is SampleTopKTopP(k, 1, t) and SampleTopP(p, t) is SampleTopKTopP(-1, p, t).
BatchedSamplingParams ResolveSampleArgs(const EffectiveTurnPolicy& policy) {
  if (policy.IsGreedy())
    return BatchedSamplingParams{1, 0.0f, 1.0f};

  if (policy.top_p > 0.0f && policy.top_p < 1.0f && policy.top_k > 1)
    return BatchedSamplingParams{policy.top_k, policy.top_p, policy.temperature};
  if (policy.top_k > 1)
    return BatchedSamplingParams{policy.top_k, 1.0f, policy.temperature};
  return BatchedSamplingParams{-1, policy.top_p, policy.temperature};
}

// Greedy token for every row, computed on the device so that the full vocabulary never crosses the
// bus. Returns nothing when the rows are not one contiguous block (the decoder only guarantees that
// when it converts the batch in a single launch) or when the device has no top-1 kernel, leaving the
// caller on its host fallback.
std::vector<int32_t> TryDeviceArgmaxPerRow(DeviceInterface& device,
                                           std::vector<DeviceSpan<float>>& rows) {
  if (rows.empty())
    return {};

  const size_t vocab_size = rows[0].size();
  const float* base = rows[0].Span().data();
  for (size_t i = 1; i < rows.size(); ++i) {
    if (rows[i].size() != vocab_size || rows[i].Span().data() != base + i * vocab_size)
      return {};
  }

  std::vector<int32_t> tokens(rows.size());
  if (!device.ArgMax(base, Ort::TypeToTensorType<float>, static_cast<int>(rows.size()),
                     static_cast<int>(vocab_size), tokens.data()))
    return {};
  return tokens;
}

struct TopKScores {
  int k{};
  std::vector<int32_t> tokens;
  std::vector<float> scores;
};

TopKScores TryDeviceTopKScoresPerRow(DeviceInterface& device,
                                     std::vector<DeviceSpan<float>>& rows,
                                     int k) {
  if (rows.empty() || k <= 1)
    return {};

  const size_t vocab_size = rows[0].size();
  const float* base = rows[0].Span().data();
  for (size_t i = 1; i < rows.size(); ++i) {
    if (rows[i].size() != vocab_size || rows[i].Span().data() != base + i * vocab_size)
      return {};
  }

  TopKScores result;
  result.k = std::min(k, static_cast<int>(vocab_size));
  const size_t value_count = rows.size() * static_cast<size_t>(result.k);
  result.tokens.resize(value_count);
  result.scores.resize(value_count);
  if (!device.TopKScores(base, Ort::TypeToTensorType<float>, static_cast<int>(rows.size()),
                         static_cast<int>(vocab_size), result.k,
                         result.tokens.data(), result.scores.data())) {
    return {};
  }
  return result;
}

TargetTokenSelection BuildTargetSelection(
    size_t row, DeviceSpan<float> logits, const EffectiveTurnPolicy& policy,
    const TopKScores& topk, SampledCategorical& scratch, std::unordered_set<DeviceBuffer*>& downloaded) {
  TargetTokenSelection selection;
  if (topk.k == 0 || policy.top_k <= 0 || policy.top_k > topk.k) {
    const auto cpu_logits =
        downloaded.insert(&logits.GetBuffer()).second ? logits.CopyDeviceToCpu() : logits.CpuSpan();
    ComputeSampledCategorical(cpu_logits, policy.top_k, policy.top_p,
                              policy.temperature, scratch);
    selection.indices = scratch.indices;
    selection.probs = scratch.probs;
    return selection;
  }

  const int k = std::min(policy.top_k, topk.k);
  const size_t offset = row * static_cast<size_t>(topk.k);
  return BuildTopKTargetSelection(
      std::span<const int32_t>{topk.tokens}.subspan(offset, static_cast<size_t>(k)),
      std::span<const float>{topk.scores}.subspan(offset, static_cast<size_t>(k)), policy);
}

}  // namespace

ScheduledRequests::ScheduledRequests(std::vector<std::shared_ptr<Request>> requests,
                                     std::shared_ptr<Model> model,
                                     BatchedSampler* batched_sampler,
                                     BatchedSamplingPlan* sampling_plan)
    : requests_{std::move(requests)}, model_{std::move(model)}, batched_sampler_{batched_sampler}, sampling_plan_{sampling_plan} {
  // Fixes what each request contributes to this step before anything reads UnprocessedTokens().
  for (auto& request : requests_) {
    request->ScheduleTokens();
  }
}

ScheduledRequests::ScheduledRequests(const StepPlan& plan,
                                     std::shared_ptr<Model> model,
                                     BatchedSampler* batched_sampler,
                                     BatchedSamplingPlan* sampling_plan)
    : model_{std::move(model)}, batched_sampler_{batched_sampler}, sampling_plan_{sampling_plan} {
  requests_.reserve(plan.requests.size());
  draft_token_counts_.reserve(plan.requests.size());
  RequestIndex request_ids{plan.requests.size()};
  for (const auto& entry : plan.requests) {
    if (!entry.request || entry.request_id != entry.request.get() ||
        !request_ids.Insert(entry.request_id, request_ids.Size())) {
      throw std::runtime_error("The dynamic step plan contains an invalid request.");
    }
    if (!IsExecutable(entry.request->status_)) {
      throw std::runtime_error("The dynamic step plan contains a request that is not executable.");
    }
    if (entry.draft_token_count > entry.request->PendingDraftTokenCount()) {
      throw std::runtime_error("The dynamic step plan verifies drafts the request never proposed.");
    }
    // A verify step sends the request's last committed token plus every draft, so the drafts the
    // transaction is about to stage count towards what this step is allowed to schedule.
    const int64_t remaining =
        entry.request->CurrentSequenceLength() -
        entry.request->ProcessedSequenceLength() +
        static_cast<int64_t>(entry.draft_token_count);
    if (remaining <= 0 || entry.unprocessed_token_count == 0 ||
        entry.unprocessed_token_count > static_cast<size_t>(remaining)) {
      throw std::runtime_error(
          "The dynamic step token count (" +
          std::to_string(entry.unprocessed_token_count) +
          ") must be positive and no greater than the remaining token count (" +
          std::to_string(remaining) + ").");
    }
  }
  for (const auto& entry : plan.requests) {
    entry.request->BindScheduledTokenCount(
        entry.unprocessed_token_count);
    requests_.push_back(entry.request);
    draft_token_counts_.push_back(entry.draft_token_count);
  }
}

ExecutionContext& ScheduledRequests::CreateExecutionContext() {
  execution_context_ = std::make_unique<ExecutionContext>();
  return *execution_context_;
}

std::shared_ptr<GeneratorParams> ScheduledRequests::Params() {
  if (!params_) {
    params_ = std::make_shared<GeneratorParams>(*model_);
  }
  return params_;
}

void ScheduledRequests::AddDecoderState(std::unique_ptr<DecoderIO> decoder_state) {
  decoder_state_ = std::move(decoder_state);
}

Tensor* ScheduledRequests::HiddenStates() const {
  return decoder_state_ ? decoder_state_->HiddenStates() : nullptr;
}

void ScheduledRequests::BeginBackendStep(std::vector<BackendPlannedRow> plan) {
  if (output_kind_ != StepOutputKind::DecoderOutputs || decoder_state_)
    throw std::logic_error("An executor step can select its output protocol only once.");
  if (plan.empty() && std::any_of(requests_.begin(), requests_.end(),
                                  [](const auto& request) { return IsExecuting(request->status_); }))
    throw std::logic_error("Executable backend work requires a nonempty plan; defer idle work in the scheduler.");
  for (size_t i = 0; i < plan.size(); ++i) {
    const auto& row = plan[i];
    if (row.request_row >= requests_.size() || !IsExecuting(requests_[row.request_row]->status_) ||
        row.key.turn_id != requests_[row.request_row]->CurrentTurnId() ||
        row.key.context_id == 0 || row.key.lease_epoch == 0 || row.key.slot.epoch == 0 ||
        row.key.submission_id == 0 || row.key.slot.index >= backend_max_slots_)
      throw std::logic_error("A backend plan contains an invalid live row identity.");
    for (size_t j = 0; j < i; ++j) {
      if (plan[j].request_row == row.request_row || plan[j].key.slot.index == row.key.slot.index ||
          plan[j].key.context_id != row.key.context_id || plan[j].key.lease_epoch != row.key.lease_epoch)
        throw std::logic_error("A backend plan schedules the same request or slot twice.");
    }
  }
  output_kind_ = StepOutputKind::BackendRows;
  backend_plan_ = std::move(plan);
  backend_rows_.reserve(backend_plan_.size());
  backend_request_rows_.reserve(backend_plan_.size());
  commit_acks_.reserve(backend_plan_.size());
}

void ScheduledRequests::StageBackendRow(size_t request_row, BackendRowResult result) {
  if (output_kind_ != StepOutputKind::BackendRows)
    throw std::logic_error("Backend rows require an explicit backend step plan.");
  for (size_t row : backend_request_rows_) {
    if (row == request_row)
      throw std::logic_error("A backend returned duplicate completion rows.");
  }
  backend_request_rows_.push_back(request_row);
  backend_rows_.push_back(std::move(result));
}

void ScheduledRequests::ValidateBackendRows() const {
  if (backend_rows_.size() != backend_plan_.size())
    throw std::logic_error("Backend completion coverage does not match its submitted plan.");
  for (size_t i = 0; i < backend_rows_.size(); ++i) {
    const auto& row = backend_rows_[i];
    const size_t request_row = backend_request_rows_[i];
    const auto planned = std::find_if(backend_plan_.begin(), backend_plan_.end(),
                                      [request_row](const BackendPlannedRow& p) { return p.request_row == request_row; });
    if (planned == backend_plan_.end() || !(planned->key == row.key) ||
        !IsExecuting(requests_[request_row]->status_) ||
        requests_[request_row]->CurrentTurnId() != row.key.turn_id)
      throw std::logic_error("Backend completion does not belong to the planned live request.");
    if (!row.prefill && !row.selected_tokens && !row.guidance_dead_end)
      throw std::logic_error("A backend row must report progress or selected tokens.");
    if (row.guidance_dead_end && (row.selected_tokens || !requests_[request_row]->HasGuidance()))
      throw std::logic_error("A guidance dead end must belong to a guided row without selected tokens.");
    if (row.prefill) {
      const auto& progress = *row.prefill;
      if (progress.prompt_tokens_processed_this_step > planned->max_prompt_tokens ||
          progress.cached_prefix_tokens > progress.prompt_tokens_processed_this_step ||
          progress.cached_prefix_tokens > requests_[request_row]->TokensCpu().size() ||
          (progress.prompt_tokens_processed_this_step == 0 &&
           !(planned->allow_phase_completion && progress.prompt_complete)))
        throw std::logic_error("Backend prefill progress is outside its planned prompt range.");
    }
    if (row.selected_tokens) {
      const auto& block = *row.selected_tokens;
      if (block.candidate_count == 0 || block.candidate_count > kMaxGeneratedTokensPerStep ||
          block.candidate_count > backend_max_result_tokens_ ||
          block.speculation.accepted > block.speculation.proposed)
        throw std::logic_error("A backend returned an invalid selected-token block.");
      for (size_t j = 0; j < block.candidate_count; ++j) {
        if (block.candidates[j] < 0 || block.candidates[j] >= model_->config_->model.vocab_size)
          throw std::logic_error("A backend returned a token outside the configured vocabulary.");
      }
    }
  }
}

void ScheduledRequests::GenerateNextTokens(std::vector<RequestStepResult>& results) {
  if (output_kind_ == StepOutputKind::BackendRows) {
    ValidateBackendRows();  // The entire batch is checked before the first Request changes.
    if (backend_committed_)
      throw std::logic_error("A backend completion batch was committed more than once.");
    backend_committed_ = true;  // A partially failed Request commit must never be retried.
    results.assign(requests_.size(), RequestStepResult{});
    for (size_t i = 0; i < backend_rows_.size(); ++i) {
      const auto& row = backend_rows_[i];
      const size_t request_row = backend_request_rows_[i];
      auto& request = requests_[request_row];
      auto& result = results[request_row];
      if (row.prefill && row.prefill->cached_prefix_tokens != 0) {
        const size_t turn_start = request->TokensCpu().size() - request->TurnPromptTokens();
        request->turn_cached_prompt_tokens_ =
            row.prefill->cached_prefix_tokens > turn_start ? row.prefill->cached_prefix_tokens - turn_start : 0;
      }
      if (row.selected_tokens) {
        const auto& block = *row.selected_tokens;
        result = request->CommitExternalTokens({block.candidates.data(), block.candidate_count});
      } else if (row.guidance_dead_end) {
        result.done = true;
        result.finish_reason = GenerationFinishReason::Failed;
      }
      TokenCommitAck ack;
      ack.key = row.key;
      ack.candidates_consumed = result.candidates_consumed;
      ack.tokens_appended = result.tokens_appended;
      ack.tokens_staged_for_events = result.visible_token_count;
      ack.request_sequence_length_after = static_cast<uint64_t>(request->CurrentSequenceLength());
      ack.turn_finished = result.done;
      ack.finish_reason = result.finish_reason;
      ack.disposition = row.guidance_dead_end ? ContinuationDisposition::Release
                        : result.done         ? ContinuationDisposition::Invalidate
                                              : ContinuationDisposition::Continue;
      commit_acks_.push_back(std::move(ack));
    }
    return;
  }
  if (!decoder_state_) {
    throw std::runtime_error("Cannot generate next tokens without the decoder state.");
  }

  try {
    auto logits = ProcessLogits();
    const bool guidance_applied = TryApplyBatchedGuidanceMasks(logits);
    results.assign(requests_.size(), RequestStepResult{});

    if (TryGenerateNextTokensBatched(logits, guidance_applied, &results))
      return;

    // Every request owns an independent single-sequence search, so token selection runs once per
    // request. Completing each one inline would block the host on the device once per request and
    // serialize the whole batch; launching all of them first means only the first completion below
    // actually waits for the device.
    for (size_t request_idx = 0; request_idx < requests_.size(); ++request_idx) {
      if (IsExecuting(requests_[request_idx]->status_) &&
          requests_[request_idx]->IsChunkComplete()) {
        requests_[request_idx]->GenerateNextTokens(logits[request_idx], guidance_applied);
      }
    }

    for (size_t request_idx = 0; request_idx < requests_.size(); ++request_idx) {
      if (IsExecuting(requests_[request_idx]->status_) &&
          requests_[request_idx]->IsChunkComplete()) {
        results[request_idx] = requests_[request_idx]->CompleteGeneration();
      }
    }

    ScheduleGuidanceMasks();
    for (const auto& request : requests_) {
      if (IsExecuting(request->status_) &&
          !request->IsChunkComplete())
        request->AdvanceChunk();
    }
  } catch (...) {
    const auto error = std::current_exception();
    try {
      model_->p_device_scoring_->Synchronize();
    } catch (...) {
    }
    std::rethrow_exception(error);
  }
}

std::vector<DeviceSpan<float>> ScheduledRequests::ProcessLogits() {
  if (!decoder_state_) {
    throw std::runtime_error("Cannot process logits without the decoder state.");
  }

  // A verify step gets one row per draft on top of the row that predicts the request's next token.
  // Keep one slot per request, including an incomplete prefill chunk whose row is not sampled
  // and may be represented by an empty span.
  size_t expected_rows = requests_.size();
  for (size_t draft_count : draft_token_counts_) {
    expected_rows += draft_count;
  }

  std::vector<DeviceSpan<float>> logits = decoder_state_->ProcessLogits();
  if (logits.size() != expected_rows) {
    throw std::runtime_error(
        "Logits row count does not match the packed step: expected " +
        std::to_string(expected_rows) + ", got " + std::to_string(logits.size()) + ".");
  }

  return logits;
}

Tensor* ScheduledRequests::AuxHiddenStates() const {
  return decoder_state_ ? decoder_state_->AuxHiddenStates() : nullptr;
}

bool ScheduledRequests::SamplesDraftFreeWithNoise(size_t request_index) const {
  const auto& request = requests_[request_index];
  return (request_index >= draft_token_counts_.size() || draft_token_counts_[request_index] == 0) &&
         request->SamplesWithSharedNoise() && request->IsChunkComplete() && !request->PublishesForcedTokens();
}

std::vector<DeviceSpan<float>> ScheduledRequests::SelectSampledRows(
    std::vector<DeviceSpan<float>>& verify_rows,
    std::vector<std::vector<int32_t>>& selected_tokens,
    std::vector<size_t>& confirmed_draft_counts,
    std::vector<std::vector<size_t>>& sampled_tree_evaluated,
    std::vector<std::vector<std::mt19937>>& rng_checkpoints,
    std::vector<int32_t>& greedy_tokens) {
  std::vector<DeviceSpan<float>> sampled_rows;
  sampled_rows.reserve(requests_.size());
  selected_tokens.resize(requests_.size());
  greedy_tokens.assign(requests_.size(), -1);
  confirmed_draft_counts.assign(requests_.size(), 0);
  // Left completely empty (no allocation at all) unless the pre-scan below finds at least one
  // random-sampled drafted request with an active stop controller; only then is it sized once, to
  // requests_.size() so per-request indexing below stays simple. A step with no drafts, no random
  // sampling, or no stop-enabled request among them never allocates or grows this at all.
  rng_checkpoints.clear();

  // Greedy verification only needs each draft row's argmax. Reading a whole vocabulary row back to the host
  // costs about a megabyte and a stream synchronization per draft, which on a large-vocabulary model
  // is comparable to the step itself, so ask the device for the token ids in one launch instead.
  const bool step_has_drafts = std::any_of(draft_token_counts_.begin(), draft_token_counts_.end(),
                                           [](size_t count) { return count != 0; });
  bool step_samples_with_noise = false;
  for (size_t i = 0; i < requests_.size(); ++i) step_samples_with_noise |= SamplesDraftFreeWithNoise(i);
  bool step_has_greedy_drafts = false;
  if (step_has_drafts || step_samples_with_noise) {
    size_t first_row = 0;
    for (size_t i = 0; i < requests_.size(); ++i) {
      const size_t draft_count = i < draft_token_counts_.size() ? draft_token_counts_[i] : 0;
      auto& request = requests_[i];
      if (draft_count != 0 || SamplesDraftFreeWithNoise(i)) {
        step_has_greedy_drafts |= request->TurnPolicy().IsGreedy();
        const int eos_floor = request->TurnEosFloor();
        const int64_t committed_length = request->CommittedSequenceLength();
        const bool is_tree = request->HasDraftTree();
        const auto tree_depths = request->DraftTreeDepths();
        for (size_t offset = 0; offset <= draft_count; ++offset) {
          const int64_t row_length =
              committed_length + (is_tree && offset < tree_depths.size()
                                      ? static_cast<int64_t>(tree_depths[offset])
                                      : static_cast<int64_t>(offset));
          if (!is_tree && row_length >= eos_floor) {
            break;
          }
          if (row_length >= eos_floor) {
            continue;
          }
          // Staged drafts already extend Search's sequence; each verification row needs its
          // own logical length, including the correction/bonus row, before argmax or top-k.
          request->search_->SetLogits(verify_rows[first_row + offset]);
          request->search_->ApplyMinLength(eos_floor, static_cast<int>(row_length));
          if (model_->p_device_scoring_->GetType() == DeviceType::CPU) {
            // SetLogits downloads the shared buffer again for the next row, so persist this
            // host-side mask first. Device scorers already modify the device buffer in place.
            verify_rows[first_row + offset].CopyCpuToDevice();
          }
        }
      }
      first_row += draft_count + 1;
    }
  }
  std::vector<int32_t> row_argmax =
      step_has_greedy_drafts ? TryDeviceArgmaxPerRow(*model_->p_device_inputs_, verify_rows)
                             : std::vector<int32_t>{};
  bool verification_rows_downloaded = false;
  std::unordered_set<DeviceBuffer*> downloaded_logits;
  if (step_has_greedy_drafts && row_argmax.empty()) {
    row_argmax.resize(verify_rows.size());
    for (size_t row = 0; row < verify_rows.size(); ++row) {
      auto& logits = verify_rows[row];
      const auto row_values =
          downloaded_logits.insert(&logits.GetBuffer()).second ? logits.CopyDeviceToCpu() : logits.CpuSpan();
      row_argmax[row] = HostVerificationArgMax(row_values);
    }
    verification_rows_downloaded = true;
  }
  int max_sampling_top_k = 0;
  bool any_checkpoint_needed = false;
  for (size_t i = 0; i < requests_.size(); ++i) {
    if (draft_token_counts_[i] != 0 && !requests_[i]->TurnPolicy().IsGreedy()) {
      max_sampling_top_k = std::max(max_sampling_top_k, requests_[i]->TurnPolicy().top_k);
      any_checkpoint_needed = any_checkpoint_needed || requests_[i]->stop_controller_ != nullptr;
    } else if (SamplesDraftFreeWithNoise(i)) {
      max_sampling_top_k = std::max(max_sampling_top_k, requests_[i]->TurnPolicy().top_k);
    }
  }
  if (any_checkpoint_needed) {
    rng_checkpoints.resize(requests_.size());
  }
  const TopKScores topk = TryDeviceTopKScoresPerRow(
      *model_->p_device_inputs_, verify_rows, max_sampling_top_k);
  SampledCategorical sampling_scratch;
  std::vector<DeviceSpan<float>> traced_buffers;
  const auto tree_trace = model_->config_->model.decoder.inputs.tree_parent_ids.empty()
                              ? std::string{}
                              : GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
  const bool trace_tree_rows = !tree_trace.empty() && tree_trace.front() == '1';
  const auto trace_scores = [&](DeviceSpan<float>& logits) -> std::span<const float> {
    return downloaded_logits.insert(&logits.GetBuffer()).second ? logits.CopyDeviceToCpu() : logits.CpuSpan();
  };
  size_t row = 0;
  for (size_t i = 0; i < requests_.size(); ++i) {
    const size_t draft_count =
        i < draft_token_counts_.size() ? draft_token_counts_[i] : 0;
    if (SamplesDraftFreeWithNoise(i)) {
      const auto selection = BuildTargetSelection(row, verify_rows[row], requests_[i]->TurnPolicy(), topk,
                                                  sampling_scratch, downloaded_logits);
      const int32_t token = SampleWithSharedNoise(selection.indices, selection.probs, requests_[i]->SharedNoiseKey(),
                                                  requests_[i]->CommittedSequenceLength());
      selected_tokens[i].push_back(token >= 0 ? token : SampleTargetToken(selection, requests_[i]->rng_));
      sampled_rows.push_back({});
      ++row;
      continue;
    }
    if (draft_count == 0) {
      if (trace_tree_rows && !verify_rows[row].empty() && requests_[i]->IsChunkComplete() &&
          requests_[i]->TurnPolicy().IsGreedy()) {
        const auto scores = trace_scores(verify_rows[row]);
        TraceUbTreeTargetRow(*requests_[i], requests_[i]->CommittedSequenceLength(),
                             -1, scores, HostVerificationArgMax(scores));
      }
      sampled_rows.push_back(verify_rows[row++]);
      continue;
    }

    if (requests_[i]->HasDraftTree()) {
      const auto parent_ids_span = requests_[i]->DraftTreeParentIds();
      std::vector<int32_t> parent_ids(parent_ids_span.begin(), parent_ids_span.end());
      const auto drafts_span = requests_[i]->StagedDraftTokens();
      std::vector<int32_t> drafts_copy(drafts_span.begin(), drafts_span.end());
      size_t evaluated = 0;
      const auto match_child = [&](int32_t parent, int32_t token) -> int32_t {
        for (size_t node = static_cast<size_t>(parent) + 1; node <= draft_count; ++node) {
          if (parent_ids[node] == parent) {
            ++evaluated;
            if (drafts_copy[node - 1] == token) {
              return static_cast<int32_t>(node);
            }
          }
        }
        return -1;
      };
      if (!requests_[i]->TurnPolicy().IsGreedy()) {
        if (sampled_tree_evaluated.empty()) {
          sampled_tree_evaluated.resize(requests_.size());
        }
        auto& evaluated_per_token = sampled_tree_evaluated[i];
        evaluated_per_token.reserve(draft_count + 1);
        const bool checkpoint_rng = requests_[i]->stop_controller_ != nullptr;
        if (checkpoint_rng) {
          rng_checkpoints[i].reserve(draft_count + 1);
        }
        const auto draft_distributions = requests_[i]->StagedDraftTokenDistributions();
        const bool ratio_verification = draft_distributions.size() == draft_count;
        const size_t token_budget = requests_[i]->RemainingTurnTokenBudget();
        requests_[i]->RewindDraftsForTransaction(0);
        std::vector<int32_t> accepted_drafts;
        std::vector<int32_t> accepted_nodes{0};
        int32_t cur = 0;
        if (ratio_verification) {
          std::vector<float> residual_probs;
          std::vector<size_t> target_slots_by_token;
          std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
          while (selected_tokens[i].size() < token_budget) {
            const size_t target_row = row + static_cast<size_t>(cur);
            const auto selection = BuildTargetSelection(
                target_row, verify_rows[target_row],
                requests_[i]->TurnPolicy(), topk, sampling_scratch, downloaded_logits);
            residual_probs = selection.probs;
            target_slots_by_token.clear();

            int32_t matched_child = -1;
            int32_t accepted_token = -1;
            for (size_t node = static_cast<size_t>(cur) + 1; node <= draft_count; ++node) {
              if (parent_ids[node] != cur) {
                continue;
              }
              ++evaluated;
              const int32_t draft_token = drafts_copy[node - 1];
              const auto& draft_dist = draft_distributions[node - 1];
              const float p_tok =
                  GetSparseTokenProbability(selection.indices, residual_probs, draft_token);
              const float q_tok =
                  GetSparseTokenProbability(draft_dist.indices, draft_dist.probs, draft_token);
              if (uniform(requests_[i]->rng_) < ComputeAcceptProb(p_tok, q_tok)) {
                matched_child = static_cast<int32_t>(node);
                accepted_token = draft_token;
                break;
              }
              float sum_res = 0.0f;
              if (selection.indices.size() == verify_rows[target_row].size()) {
                // Index the full vocabulary once per target row so each rejection only subtracts
                // the proposal's support before summing the residual in the original order.
                if (target_slots_by_token.empty()) {
                  target_slots_by_token.resize(selection.indices.size());
                  for (size_t k = 0; k < selection.indices.size(); ++k) {
                    target_slots_by_token[static_cast<size_t>(selection.indices[k])] = k;
                  }
                }
                for (size_t k = 0; k < draft_dist.indices.size(); ++k) {
                  const auto token = static_cast<size_t>(draft_dist.indices[k]);
                  if (token < target_slots_by_token.size()) {
                    float& probability = residual_probs[target_slots_by_token[token]];
                    const float diff = probability - draft_dist.probs[k];
                    probability = diff > 0.0f ? diff : 0.0f;
                  }
                }
                sum_res = std::accumulate(residual_probs.begin(), residual_probs.end(), 0.0f);
              } else {
                for (size_t k = 0; k < selection.indices.size(); ++k) {
                  const float q_yk = GetSparseTokenProbability(
                      draft_dist.indices, draft_dist.probs, selection.indices[k]);
                  const float diff = residual_probs[k] - q_yk;
                  residual_probs[k] = diff > 0.0f ? diff : 0.0f;
                  sum_res += residual_probs[k];
                }
              }
              if (sum_res > 0.0f && std::isfinite(sum_res)) {
                for (float& v : residual_probs) {
                  v /= sum_res;
                }
              } else {
                matched_child = static_cast<int32_t>(node);
                accepted_token = draft_token;
                break;
              }
            }

            evaluated_per_token.push_back(evaluated);
            if (matched_child >= 0) {
              selected_tokens[i].push_back(accepted_token);
              if (checkpoint_rng) {
                rng_checkpoints[i].push_back(requests_[i]->rng_);
              }
              if (requests_[i]->IsStopToken(accepted_token)) {
                break;
              }
              accepted_drafts.push_back(accepted_token);
              accepted_nodes.push_back(matched_child);
              cur = matched_child;
              continue;
            }

            const int32_t corr_token =
                SampleSparseToken(selection.indices, residual_probs, requests_[i]->rng_);
            selected_tokens[i].push_back(corr_token);
            if (checkpoint_rng) {
              rng_checkpoints[i].push_back(requests_[i]->rng_);
            }
            break;
          }
        } else {
          const bool shared_noise = model_->config_->model.dflash2.sampled_proposal ==
                                    Config::Model::Dflash2::SampledProposal::SharedNoise;
          const uint64_t noise_key = shared_noise ? requests_[i]->SharedNoiseKey() : 0;
          const int64_t committed_length = requests_[i]->CommittedSequenceLength();
          while (selected_tokens[i].size() < token_budget) {
            const auto selection = BuildTargetSelection(
                row + static_cast<size_t>(cur), verify_rows[row + static_cast<size_t>(cur)],
                requests_[i]->TurnPolicy(), topk, sampling_scratch, downloaded_logits);
            int32_t token = -1;
            if (shared_noise) {
              token = SampleWithSharedNoise(selection.indices, selection.probs, noise_key,
                                            committed_length + static_cast<int64_t>(selected_tokens[i].size()));
            }
            if (token < 0) token = SampleTargetToken(selection, requests_[i]->rng_);
            const int32_t matched_child = match_child(cur, token);
            evaluated_per_token.push_back(evaluated);
            selected_tokens[i].push_back(token);
            if (checkpoint_rng) {
              rng_checkpoints[i].push_back(requests_[i]->rng_);
            }
            if (requests_[i]->IsStopToken(token)) {
              break;
            }
            if (matched_child < 0) {
              break;
            }
            accepted_drafts.push_back(token);
            accepted_nodes.push_back(matched_child);
            cur = matched_child;
          }
        }
        requests_[i]->StageAcceptedTreePath(accepted_drafts, accepted_nodes);
        confirmed_draft_counts[i] = accepted_drafts.size();
        sampled_rows.push_back({});
        row += draft_count + 1;
        continue;
      }

      std::vector<int32_t> accepted_drafts;
      std::vector<int32_t> accepted_nodes{0};
      std::vector<size_t> evaluated_per_token;
      evaluated_per_token.reserve(draft_count + 1);
      int32_t cur = 0;
      const int64_t committed_length = requests_[i]->CommittedSequenceLength();
      while (true) {
        const size_t target_row = row + static_cast<size_t>(cur);
        const int32_t pred = row_argmax[target_row];
        if (trace_tree_rows) {
          TraceUbTreeTargetRow(*requests_[i], committed_length + static_cast<int64_t>(accepted_drafts.size()),
                               cur, trace_scores(verify_rows[target_row]), pred);
        }
        const int32_t matched_child = match_child(cur, pred);
        evaluated_per_token.push_back(evaluated);
        if (matched_child < 0) {
          break;
        }
        accepted_drafts.push_back(pred);
        accepted_nodes.push_back(matched_child);
        cur = matched_child;
      }
      requests_[i]->StageAcceptedTreePath(accepted_drafts, accepted_nodes);
      requests_[i]->CommitAcceptedDraftsForTransaction(accepted_drafts.size(), evaluated_per_token);
      greedy_tokens[i] = row_argmax[row + static_cast<size_t>(cur)];
      sampled_rows.push_back(verify_rows[row + static_cast<size_t>(cur)]);
      row += draft_count + 1;
      continue;
    }

    if (!requests_[i]->TurnPolicy().IsGreedy()) {
      // Draft acceptance is sequential: each row is drawn only if the previous draw matched its
      // draft, which the batched device sampler cannot express. These draws therefore come from
      // the Request's own host stream (checkpointed with the transaction) rather than its device
      // BatchedSamplerState. The turn seed consequently reproduces a given decode path, not
      // output across decode paths, because whether drafts are admitted depends on batch
      // composition. See "Seeded sampling" in docs/paged_attention_engine.md.
      //
      // A stop-enabled request additionally checkpoints rng_ right after every draw here (a plain
      // copy of the fixed-size std::mt19937 state, intentionally allocated/copied). The outer
      // rng_checkpoints vector itself is left completely empty (see above) unless at least one
      // random-sampled drafted request in this whole step needs it, and each such request's own
      // inner vector is reserved once up front for this call's exact upper bound, draft_count + 1,
      // so growing it below never reallocates or re-copies already-captured checkpoints. If a
      // later stop match truncates this round before its natural end, the caller restores rng_ to
      // the checkpoint captured after the retained match, undoing every draw made for a now-
      // discarded, never-visible token so those candidates do not advance the host verification
      // RNG beyond the retained prefix. A
      // request with no active stop controller never checkpoints (no reservation, no copies, no
      // vector growth) and a step with no such request at all never even allocates the outer
      // vector, so this adds no cost to the existing no-stop/greedy/non-drafted paths.
      const bool checkpoint_rng = requests_[i]->stop_controller_ != nullptr;
      if (checkpoint_rng) {
        rng_checkpoints[i].reserve(draft_count + 1);
      }
      const auto drafts = requests_[i]->StagedDraftTokens();
      const auto draft_distributions = requests_[i]->StagedDraftTokenDistributions();
      const bool ratio_verification = draft_distributions.size() == draft_count;
      const size_t token_budget = requests_[i]->RemainingTurnTokenBudget();
      requests_[i]->RewindDraftsForTransaction(0);
      size_t accepted_count = 0;
      while (accepted_count < draft_count &&
             selected_tokens[i].size() < token_budget) {
        const auto selection = BuildTargetSelection(
            row + accepted_count, verify_rows[row + accepted_count],
            requests_[i]->TurnPolicy(), topk, sampling_scratch, downloaded_logits);
        int32_t token;
        bool accepted = false;
        if (ratio_verification) {
          const int32_t draft_token = drafts[accepted_count];
          const auto& draft_distribution = draft_distributions[accepted_count];
          const float target_probability = GetTargetTokenProbability(selection, draft_token);
          const float draft_probability = GetSparseTokenProbability(
              draft_distribution.indices, draft_distribution.probs, draft_token);
          std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
          accepted = uniform(requests_[i]->rng_) <
                     ComputeAcceptProb(target_probability, draft_probability);
          token = accepted
                      ? draft_token
                      : SampleCorrectionToken(
                            selection.indices, selection.probs,
                            draft_distribution.indices, draft_distribution.probs,
                            requests_[i]->rng_);
        } else {
          token = SampleTargetToken(selection, requests_[i]->rng_);
          accepted = token == drafts[accepted_count];
        }
        selected_tokens[i].push_back(token);
        if (checkpoint_rng) {
          rng_checkpoints[i].push_back(requests_[i]->rng_);
        }
        if (!accepted || requests_[i]->IsStopToken(token))
          break;
        ++accepted_count;
      }
      if (accepted_count == draft_count &&
          selected_tokens[i].size() < token_budget) {
        const auto selection = BuildTargetSelection(
            row + draft_count, verify_rows[row + draft_count],
            requests_[i]->TurnPolicy(), topk, sampling_scratch, downloaded_logits);
        selected_tokens[i].push_back(
            SampleTargetToken(selection, requests_[i]->rng_));
        if (checkpoint_rng) {
          rng_checkpoints[i].push_back(requests_[i]->rng_);
        }
      }
      confirmed_draft_counts[i] = accepted_count;
      sampled_rows.push_back({});
      row += draft_count + 1;
      continue;
    }

    // Row j predicts the token at committed_length + j, which is exactly where draft j sits. Accept
    // the longest prefix of the proposal the target model would have produced on its own; the row
    // after it holds the token that replaces the first rejected draft, or the bonus token.
    const auto drafts = requests_[i]->StagedDraftTokens();
    size_t accepted_count = 0;
    while (accepted_count < draft_count) {
      if (row_argmax[row + accepted_count] != drafts[accepted_count]) {
        break;
      }
      ++accepted_count;
    }
    const auto trace = GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
    const bool trace_greedy = !trace.empty() && trace.front() == '1';
    const int64_t verification_position = trace_greedy ? requests_[i]->CurrentSequenceLength() - static_cast<int64_t>(draft_count) : 0;
    const int64_t verification_past = trace_greedy ? requests_[i]->ProcessedSequenceLength() : 0;
    requests_[i]->CommitAcceptedDraftsForTransaction(accepted_count);
    if (trace_greedy) {
      std::ostringstream record;
      record << std::setprecision(9)
             << "{\"event\":\"verify\",\"request\":" << reinterpret_cast<uintptr_t>(requests_[i].get())
             << ",\"turn\":" << requests_[i]->CurrentTurnId()
             << ",\"base\":" << verification_position << ",\"past\":" << verification_past
             << ",\"row_begin\":" << row << ",\"proposed\":" << draft_count
             << ",\"argmax_prefix\":" << accepted_count << ",\"next_target\":" << row_argmax[row + accepted_count]
             << ",\"accepted\":" << requests_[i]->AcceptedDraftTokenCount()
             << ",\"evaluated\":" << requests_[i]->EvaluatedDraftTokenCount()
             << ",\"draft_ids\":[";
      for (size_t offset = 0; offset < draft_count; ++offset) {
        record << (offset == 0 ? "" : ",") << drafts[offset];
      }
      record << "],\"rows\":[";
      for (size_t offset = 0; offset < requests_[i]->EvaluatedDraftTokenCount(); ++offset) {
        auto& score_row = verify_rows[row + offset];
        if (!verification_rows_downloaded &&
            std::none_of(traced_buffers.begin(), traced_buffers.end(), [&score_row](const auto& downloaded) {
              return downloaded.SameBufferAs(score_row);
            })) {
          score_row.CopyDeviceToCpu();
          traced_buffers.push_back(score_row);
        }
        const auto scores = score_row.CpuSpan();
        const int32_t draft = drafts[offset];
        const int32_t target = row_argmax[row + offset];
        const bool valid_draft = draft >= 0 && static_cast<size_t>(draft) < scores.size();
        const bool valid_target = target >= 0 && static_cast<size_t>(target) < scores.size();
        const float draft_score = valid_draft ? scores[draft] : -std::numeric_limits<float>::infinity();
        const size_t rank = 1 + std::count_if(scores.begin(), scores.end(), [draft_score](float value) { return value > draft_score; });
        std::vector<size_t> top(scores.size());
        std::iota(top.begin(), top.end(), 0);
        const size_t top_count = std::min<size_t>(8, top.size());
        std::partial_sort(top.begin(), top.begin() + top_count, top.end(), [&scores](size_t left, size_t right) {
          const bool left_nan = std::isnan(scores[left]);
          const bool right_nan = std::isnan(scores[right]);
          if (left_nan != right_nan)
            return !left_nan;
          if (left_nan)
            return left < right;
          return scores[left] > scores[right] || (scores[left] == scores[right] && left < right);
        });
        const auto write_score = [&record](float value) {
          if (std::isfinite(value))
            record << value;
          else
            record << "null";
        };
        record << (offset == 0 ? "" : ",") << "{\"offset\":" << offset << ",\"draft\":" << draft
               << ",\"target\":" << target << ",\"draft_rank\":" << rank << ",\"draft_logit\":";
        write_score(draft_score);
        record << ",\"target_logit\":";
        write_score(valid_target ? scores[target] : std::numeric_limits<float>::quiet_NaN());
        record << ",\"top\":[";
        for (size_t index = 0; index < top_count; ++index) {
          record << (index == 0 ? "" : ",") << "[" << top[index] << ",";
          write_score(scores[top[index]]);
          record << "]";
        }
        record << "]}";
      }
      record << "]}";
      std::cout << "SpeculativeTrace " << record.str() << std::endl;
    }
    greedy_tokens[i] = row_argmax[row + accepted_count];
    sampled_rows.push_back(verify_rows[row + accepted_count]);
    row += draft_count + 1;
  }
  return sampled_rows;
}

// Samples all active requests through the scheduler-owned sampler. It owns the reusable workspace
// and groups rows by resolved sampling parameters, while each Request owns its persistent RNG state.
bool ScheduledRequests::TryGenerateNextTokensBatched(
    std::vector<DeviceSpan<float>>& logits,
    bool guidance_applied,
    std::vector<RequestStepResult>* results) {
  if (!PrepareBatchedSamplingPlan(false))
    return false;

  for (size_t request_idx = 0; request_idx < requests_.size(); ++request_idx) {
    if (IsExecuting(requests_[request_idx]->status_) &&
        requests_[request_idx]->IsChunkComplete())
      sampling_plan_->logits.push_back(logits[request_idx]);
  }

  if (sampling_plan_->requests.empty())
    return true;

  for (size_t request_idx = 0; request_idx < sampling_plan_->requests.size(); ++request_idx) {
    sampling_plan_->requests[request_idx]->PrepareGeneration(
        sampling_plan_->logits[request_idx], guidance_applied);
  }

  auto next_tokens = batched_sampler_->Sample(sampling_plan_->logits, sampling_plan_->params,
                                              sampling_plan_->states,
                                              model_->config_->model.vocab_size);

  for (size_t request_idx = 0; request_idx < sampling_plan_->requests.size(); ++request_idx) {
    if (!sampling_plan_->requests[request_idx]->BindNextTokensSlot(next_tokens.subspan(request_idx, 1)))
      throw std::runtime_error("The scoring device supports batched sampling but the request search does not.");
    sampling_plan_->requests[request_idx]->OnNextTokensSampled();
  }

  next_tokens.CopyDeviceToCpu();

  for (size_t sampling_index = 0;
       sampling_index < sampling_plan_->requests.size();
       ++sampling_index) {
    const auto result =
        sampling_plan_->requests[sampling_index]->CompleteGeneration();
    if (results) {
      (*results)[sampling_plan_->result_indices[sampling_index]] = result;
    }
  }
  ScheduleGuidanceMasks();
  for (const auto& request : requests_) {
    if (IsExecuting(request->status_) &&
        !request->IsChunkComplete())
      request->AdvanceChunk();
  }

  return true;
}

void ScheduledRequests::ScheduleGuidanceMasks() noexcept {
  try {
    std::vector<ConstrainedLogitsProcessor*> processors;
    processors.reserve(requests_.size());
    for (const auto& request : requests_) {
      if (request->HasGuidance() &&
          !request->IsTurnComplete()) {
        processors.push_back(request->guidance_logits_processor_.get());
      }
    }
    ScheduleGuidanceMaskComputation(processors);
  } catch (const std::logic_error& error) {
    if (g_log.enabled) {
      Log("error") << "Guidance mask precomputation invariant violated: "
                   << error.what() << std::endl;
    }
  } catch (const std::exception& error) {
    if (g_log.enabled && g_log.warning) {
      Log("warning") << "Guidance mask precomputation was deferred: "
                     << error.what() << std::endl;
    }
  } catch (...) {
    if (g_log.enabled && g_log.warning) {
      Log("warning",
          "Guidance mask precomputation was deferred after a non-standard exception.");
    }
  }
}

BatchedGuidanceMaskStatus CollectBatchedGuidanceMasks(
    std::span<const std::shared_ptr<Request>> requests,
    size_t words_per_row,
    std::vector<uint32_t>& masks) {
  masks.assign(requests.size() * words_per_row,
               std::numeric_limits<uint32_t>::max());
  bool has_guidance = false;
  for (size_t row = 0; row < requests.size(); ++row) {
    const auto& request = requests[row];
    if (!request->HasGuidance() || !request->IsChunkComplete()) {
      continue;
    }
    if (request->ScheduledTokenCount() == 0) {
      return BatchedGuidanceMaskStatus::FallbackRequired;
    }
    const auto mask = request->GetReadyGuidanceMask();
    if (mask.size() != words_per_row) {
      return BatchedGuidanceMaskStatus::FallbackRequired;
    }
    std::copy(mask.begin(), mask.end(),
              masks.begin() +
                  static_cast<std::ptrdiff_t>(row * words_per_row));
    has_guidance = true;
  }
  return has_guidance ? BatchedGuidanceMaskStatus::Ready
                      : BatchedGuidanceMaskStatus::NoEligibleGuidance;
}

float* PackedLogitsRowBase(std::vector<DeviceSpan<float>>& logits, size_t vocab_size) {
  if (logits.empty() || vocab_size == 0) {
    return nullptr;
  }
  // Span() dereferences the row's backing buffer, and an empty row has none, so every row must be
  // proven to be a full vocabulary row before any pointer is taken.
  for (const auto& row : logits) {
    if (row.size() != vocab_size) {
      return nullptr;
    }
  }
  float* const first_row = logits.front().Span().data();
  for (size_t i = 0; i < logits.size(); ++i) {
    if (logits[i].Span().data() != first_row + i * vocab_size) {
      return nullptr;
    }
  }
  return first_row;
}

bool ScheduledRequests::TryApplyBatchedGuidanceMasks(std::vector<DeviceSpan<float>>& logits) {
  if (!sampling_plan_ || logits.empty()) {
    return false;
  }
  const auto device_type = model_->p_device_scoring_->GetType();
  if (device_type != DeviceType::CUDA && device_type != DeviceType::NvTensorRtRtx) {
    return false;
  }
  if (std::none_of(
          requests_.begin(), requests_.end(),
          [](const auto& request) { return request->HasGuidance(); })) {
    return false;
  }

  const size_t vocab_size = static_cast<size_t>(model_->config_->model.vocab_size);
  const size_t words_per_row = (vocab_size + 31) / 32;
  float* const first_row = PackedLogitsRowBase(logits, vocab_size);
  if (!first_row) {
    return false;
  }

  if (CollectBatchedGuidanceMasks(
          requests_, words_per_row,
          sampling_plan_->guidance_masks) !=
      BatchedGuidanceMaskStatus::Ready) {
    return false;
  }

  if (sampling_plan_->guidance_device_masks.size() !=
      sampling_plan_->guidance_masks.size()) {
    sampling_plan_->guidance_device_masks =
        model_->p_device_scoring_->Allocate<uint32_t>(sampling_plan_->guidance_masks.size());
  }
  copy(std::span<const uint32_t>{sampling_plan_->guidance_masks},
       sampling_plan_->guidance_device_masks.CpuSpan());
  sampling_plan_->guidance_device_masks.CopyCpuToDevice();
  model_->p_device_scoring_->LaunchAddLogitsMask(
      first_row, static_cast<int>(logits.size()), static_cast<int>(vocab_size),
      sampling_plan_->guidance_device_masks.Span().data());
  return true;
}

bool ScheduledRequests::PrepareBatchedSamplingPlan(
    bool require_transaction_support) {
  if (!batched_sampler_ || !sampling_plan_ ||
      (require_transaction_support && !batched_sampler_->SupportsTransactions())) {
    return false;
  }

  sampling_plan_->Clear();
  for (size_t request_index = 0;
       request_index < requests_.size();
       ++request_index) {
    const auto& request = requests_[request_index];
    // Dynamic transactions keep newly admitted and continued requests Queued until commit, while
    // the static scheduler moves every executable row to Active before constructing the batch.
    const bool status_is_executable =
        require_transaction_support ? IsExecutable(request->status_)
                                    : IsExecuting(request->status_);
    if (!status_is_executable ||
        !request->IsChunkComplete())
      continue;
    // Drafted requests select every committed token during verification: a sampled request draws
    // on its host stream, and a greedy request takes the verification argmax.
    if (require_transaction_support &&
        (draft_token_counts_[request_index] != 0 || SamplesDraftFreeWithNoise(request_index))) {
      continue;
    }

    if (!request->SupportsBatchedSampling()) {
      sampling_plan_->Clear();
      return false;
    }
    sampling_plan_->requests.push_back(request.get());
    sampling_plan_->result_indices.push_back(request_index);
    sampling_plan_->params.push_back(ResolveSampleArgs(request->TurnPolicy()));
    sampling_plan_->states.push_back(&request->SamplingState(*batched_sampler_));
  }
  return !sampling_plan_->requests.empty();
}

void ScheduledRequests::BeginTransaction() {
  if (transaction_checkpoint_count_ != 0 || sampler_checkpoint_active_)
    throw std::logic_error("Scheduled request transaction is already active.");

  transaction_uses_batched_sampler_ = PrepareBatchedSamplingPlan(true);
  checkpointed_sampler_states_.clear();
  try {
    std::vector<size_t> external_commit_rows;
    for (size_t i = 0; i < requests_.size(); ++i) {
      const auto& request = requests_[i];
      const bool uses_batched_sampler =
          transaction_uses_batched_sampler_ &&
          std::find(sampling_plan_->requests.begin(), sampling_plan_->requests.end(),
                    request.get()) != sampling_plan_->requests.end();
      // A greedy drafted request selects its tokens from the verification argmax, and a request
      // publishing forced tokens commits them without sampling. Either commits into a slot this
      // transaction owns (bound below), so like a batched-sampled request its Search owns no RNG or
      // next-token scratch worth checkpointing.
      const bool commits_external_tokens =
          request->SupportsBatchedSampling() &&
          ((i < draft_token_counts_.size() && draft_token_counts_[i] != 0 &&
            request->TurnPolicy().IsGreedy()) ||
           request->PublishesForcedTokens());
      if (uses_batched_sampler || commits_external_tokens)
        request->SaveStateForExternalSamplingTransaction();
      else
        request->SaveStateForTransaction();
      ++transaction_checkpoint_count_;
      if (commits_external_tokens)
        external_commit_rows.push_back(i);
    }
    // Such a Search may still be bound to a batched-sampler slot from an earlier step, which the
    // sampler now hands to another request. Give it a private slot before it commits any token.
    if (!external_commit_rows.empty()) {
      auto slots = model_->p_device_->Allocate<int32_t>(external_commit_rows.size());
      for (size_t row = 0; row < external_commit_rows.size(); ++row) {
        if (!requests_[external_commit_rows[row]]->BindNextTokensSlot(slots.subspan(row, 1)))
          throw std::logic_error("A request committing its own tokens lost batched-search support.");
      }
    }
    // Drafts join the sequence only after every checkpoint exists, so an abort rewinds them for
    // free through the same restore path as a sampled token.
    for (size_t i = 0; i < draft_token_counts_.size(); ++i) {
      requests_[i]->AppendDraftsForTransaction(draft_token_counts_[i]);
    }
    if (batched_sampler_ && batched_sampler_->SupportsTransactions()) {
      if (transaction_uses_batched_sampler_) {
        checkpointed_sampler_states_ = sampling_plan_->states;
      }
      // A pending turn reseed overwrites a device stream in place, so its state has to be
      // checkpointed even when this step does not sample that request through the batched sampler
      // (a sampled draft verification draws on the host, and a plan can be abandoned entirely).
      // Without this the reseed would be an unrecoverable mutation inside the transaction.
      for (const auto& request : requests_) {
        if (!request->HasPendingTurnSeed() || !request->IsChunkComplete())
          continue;
        auto* state = request->ExistingSamplingState(*batched_sampler_);
        if (!state)
          continue;
        if (std::find(checkpointed_sampler_states_.begin(),
                      checkpointed_sampler_states_.end(),
                      state) == checkpointed_sampler_states_.end()) {
          checkpointed_sampler_states_.push_back(state);
        }
      }
      if (!checkpointed_sampler_states_.empty()) {
        batched_sampler_->SaveStateForTransaction(checkpointed_sampler_states_);
        sampler_checkpoint_active_ = true;
      }
    }
  } catch (...) {
    const auto error = std::current_exception();
    try {
      RestoreStateForTransaction();
    } catch (...) {
    }
    std::rethrow_exception(error);
  }
}

void ScheduledRequests::GenerateNextTokensForTransaction(
    const StepPlan& plan,
    std::vector<RequestStepResult>& results) {
  if (plan.requests.size() != requests_.size() ||
      transaction_checkpoint_count_ != requests_.size()) {
    throw std::logic_error("Scheduled request transaction does not match the step plan.");
  }

  // Strictly after every Request and sampler checkpoint taken in BeginTransaction() and strictly
  // before the first host or device RNG consumer below, so a rolled back step restores both streams
  // and leaves the reseed pending for the retry. A device state is reseeded only when this step
  // checkpointed it; BeginTransaction() checkpoints every state a pending reseed targets.
  for (const auto& request : requests_) {
    if (!request->HasPendingTurnSeed() || !request->IsChunkComplete()) {
      continue;
    }
    const bool device_state_checkpointed =
        sampler_checkpoint_active_ && batched_sampler_ &&
        std::find(checkpointed_sampler_states_.begin(),
                  checkpointed_sampler_states_.end(),
                  request->ExistingSamplingState(*batched_sampler_)) !=
            checkpointed_sampler_states_.end();
    request->ApplyPendingSeedForTransaction(batched_sampler_,
                                            device_state_checkpointed);
  }

  std::vector<std::vector<int32_t>> selected_tokens;
  std::vector<size_t> confirmed_draft_counts;
  std::vector<std::vector<size_t>> sampled_tree_evaluated;
  std::vector<std::vector<std::mt19937>> rng_checkpoints;
  std::vector<int32_t> greedy_tokens;
  std::vector<DeviceSpan<float>> logits;
  bool guidance_applied = false;

  // Fast path: when every request in the step is a greedy drafted verification with no EOS-floor
  // masking, guidance, forced tokens, draft tree, or speculative trace, evaluate argmax directly
  // on CPU FP16 logits and short-circuit on the first mismatched draft row. This avoids
  // allocating/casting the full [total_verify_rows, vocab_size] FP32 buffer and scanning rejected
  // tail rows. Gate to the vectorized Apple/Arm64 implementation so other CPUs (e.g. x86/F16C) do
  // not replace their vectorized FP16->FP32 conversion with scalar Float16ToFloat32.
  bool used_fp16_greedy_fast_path = false;
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  if (!requests_.empty() && !transaction_uses_batched_sampler_ && decoder_state_ != nullptr) {
    const auto trace = GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
    const bool trace_greedy = !trace.empty() && trace.front() == '1';
    bool all_eligible = !trace_greedy;
    size_t expected_rows = requests_.size();
    for (size_t i = 0; i < requests_.size() && all_eligible; ++i) {
      const size_t draft_count = i < draft_token_counts_.size() ? draft_token_counts_[i] : 0;
      expected_rows += draft_count;
      const auto& req = requests_[i];
      all_eligible = draft_count > 0 && req->IsChunkComplete() && req->TurnPolicy().IsGreedy() &&
                     !req->HasDraftTree() && !req->HasGuidance() && !req->PublishesForcedTokens() &&
                     req->CommittedSequenceLength() >= req->TurnEosFloor();
    }
    std::vector<std::span<const uint16_t>> fp16_rows;
    if (all_eligible && decoder_state_->TryGetCpuFp16LogitsRows(fp16_rows) &&
        fp16_rows.size() == expected_rows) {
      selected_tokens.resize(requests_.size());
      confirmed_draft_counts.assign(requests_.size(), 0);
      greedy_tokens.assign(requests_.size(), -1);
      size_t row = 0;
      for (size_t i = 0; i < requests_.size(); ++i) {
        const size_t draft_count = draft_token_counts_[i];
        const auto drafts = requests_[i]->StagedDraftTokens();
        size_t accepted_count = 0;
        int32_t next_token = 0;
        while (true) {
          next_token = HostVerificationArgMaxFp16(fp16_rows[row + accepted_count]);
          if (accepted_count >= draft_count || next_token != drafts[accepted_count]) {
            break;
          }
          ++accepted_count;
        }
        requests_[i]->CommitAcceptedDraftsForTransaction(accepted_count);
        greedy_tokens[i] = next_token;
        row += draft_count + 1;
      }
      used_fp16_greedy_fast_path = true;
    }
  }
#endif

  if (!used_fp16_greedy_fast_path) {
    auto verify_rows = ProcessLogits();
    logits = SelectSampledRows(verify_rows, selected_tokens, confirmed_draft_counts,
                               sampled_tree_evaluated, rng_checkpoints, greedy_tokens);
    guidance_applied = TryApplyBatchedGuidanceMasks(logits);
  }
  results.assign(requests_.size(), RequestStepResult{});
  std::vector<bool> sampled_by_batched_sampler(requests_.size(), false);
  if (transaction_uses_batched_sampler_) {
    sampling_plan_->logits.clear();
    const size_t original_sampling_count = sampling_plan_->requests.size();
    size_t source_sampling_index = 0;
    size_t active_sampling_count = 0;
    for (; source_sampling_index < original_sampling_count;
         ++source_sampling_index) {
      const size_t i = sampling_plan_->result_indices[source_sampling_index];
      if (i >= requests_.size() ||
          sampling_plan_->requests[source_sampling_index] != requests_[i].get() ||
          !requests_[i]->IsChunkComplete()) {
        throw std::logic_error("Batched sampling plan does not match the scheduled requests.");
      }
      if (requests_[i]->DraftVerificationCompletedGeneration()) {
        results[i] =
            requests_[i]->StageDraftCompletionForTransaction();
      } else {
        if (active_sampling_count != source_sampling_index) {
          sampling_plan_->requests[active_sampling_count] =
              sampling_plan_->requests[source_sampling_index];
          sampling_plan_->params[active_sampling_count] =
              sampling_plan_->params[source_sampling_index];
          sampling_plan_->states[active_sampling_count] =
              sampling_plan_->states[source_sampling_index];
          sampling_plan_->result_indices[active_sampling_count] = i;
        }
        sampling_plan_->logits.push_back(logits[i]);
        requests_[i]->PrepareGenerationForTransaction(logits[i], guidance_applied);
        sampled_by_batched_sampler[i] = true;
        ++active_sampling_count;
      }
    }
    sampling_plan_->requests.resize(active_sampling_count);
    sampling_plan_->result_indices.resize(active_sampling_count);
    sampling_plan_->params.resize(active_sampling_count);
    sampling_plan_->states.resize(active_sampling_count);

    if (active_sampling_count != 0) {
      auto next_tokens = batched_sampler_->Sample(
          sampling_plan_->logits, sampling_plan_->params,
          sampling_plan_->states, model_->config_->model.vocab_size);
      for (size_t i = 0; i < sampling_plan_->requests.size(); ++i) {
        if (!sampling_plan_->requests[i]->BindNextTokensSlot(next_tokens.subspan(i, 1)))
          throw std::runtime_error("The request search rejected the batched sampler output.");
        sampling_plan_->requests[i]->OnNextTokensSampled();
      }
      next_tokens.CopyDeviceToCpu();
      for (size_t i = 0; i < requests_.size(); ++i) {
        if (sampled_by_batched_sampler[i]) {
          results[i] = requests_[i]->StageGenerationForTransaction(plan.requests[i]);
        }
      }
    }
  }

  size_t sampled_request_count = 0;
  size_t max_selected_tokens = 0;
  for (const auto& tokens : selected_tokens) {
    if (!tokens.empty()) {
      ++sampled_request_count;
      max_selected_tokens = std::max(max_selected_tokens, tokens.size());
    }
  }
  if (sampled_request_count != 0) {
    bool can_batch_commits = true;
    for (size_t i = 0; i < requests_.size(); ++i) {
      if (!selected_tokens[i].empty() && !requests_[i]->SupportsBatchedSampling()) {
        can_batch_commits = false;
        break;
      }
    }
    DeviceSpan<int32_t> committed_tokens;
    if (can_batch_commits)
      committed_tokens = model_->p_device_->Allocate<int32_t>(sampled_request_count);

    const auto commit_sampled_stage = [&](size_t request_index, size_t stage) {
      auto& request = requests_[request_index];
      const bool tree = !sampled_tree_evaluated.empty() &&
                        !sampled_tree_evaluated[request_index].empty();
      // The plan's original sequence_length_before, plus accepted_draft_count_ (prior stages
      // only -- never this one), always equals CurrentSequenceLength() just before this stage's
      // own append. Every earlier stage advanced Search and accepted_draft_count_ by exactly one,
      // so the unmodified plan works for every stage.
      const auto& stage_plan = plan.requests[request_index];
      const auto stage_result = request->StageGenerationForTransaction(stage_plan);
      const bool is_natural_last_stage =
          stage + 1 == selected_tokens[request_index].size();
      const bool stopped =
          stage_result.finish_reason == GenerationFinishReason::StopString;
      if (stopped || is_natural_last_stage) {
        if (stopped && !is_natural_last_stage &&
            (request_index >= rng_checkpoints.size() ||
             stage >= rng_checkpoints[request_index].size())) {
          throw std::logic_error(
              "A stop-truncated sampled round is missing its RNG checkpoint.");
        }
        auto final_result = stage_result;
        // A target-confirmed final draft contributes to both the accepted and evaluated counts.
        // A final stage within the proposed range but beyond the confirmed prefix is evaluated
        // but not accepted. A trailing bonus token was never proposed and contributes to neither.
        if (stage < confirmed_draft_counts[request_index]) {
          request->PromoteFinalStageAsAcceptedDraft(final_result);
        } else if (!tree && stage < stage_plan.draft_token_count) {
          request->MarkFinalStageAsEvaluatedNonAcceptedDraft();
        }
        results[request_index] = final_result;
        if (stopped && !is_natural_last_stage) {
          // Later selected tokens are never committed. Restore the RNG checkpoint immediately
          // after the retained token so discarded samples do not affect future decoding.
          selected_tokens[request_index].resize(stage + 1);
          request->rng_ = rng_checkpoints[request_index][stage];
        }
      } else if (!stage_result.token_appended || stage_result.done) {
        throw std::logic_error("An accepted sampled draft unexpectedly ended the request.");
      } else {
        request->AppendAcceptedSampledToken(stage_result.token);
      }
      if (tree) {
        request->evaluated_draft_count_ = sampled_tree_evaluated[request_index][stage];
      }
    };

    for (size_t stage = 0; stage < max_selected_tokens; ++stage) {
      std::vector<size_t> active;
      active.reserve(sampled_request_count);
      for (size_t i = 0; i < selected_tokens.size(); ++i) {
        if (stage < selected_tokens[i].size())
          active.push_back(i);
      }
      // Every request that had selected_tokens this round has already finalized (a stop match or
      // its own natural end) by the time none remain active for a later stage: skip the batched
      // buffer round-trip entirely rather than transferring and synchronizing an empty span.
      if (active.empty()) {
        break;
      }

      if (can_batch_commits) {
        auto stage_tokens = committed_tokens.subspan(0, active.size());
        auto cpu_tokens = stage_tokens.CpuSpan();
        for (size_t row = 0; row < active.size(); ++row)
          cpu_tokens[row] = selected_tokens[active[row]][stage];
        stage_tokens.CopyCpuToDevice();
        for (size_t row = 0; row < active.size(); ++row) {
          auto& request = requests_[active[row]];
          if (!request->BindNextTokensSlot(stage_tokens.subspan(row, 1)))
            throw std::logic_error("Sampled draft commit lost batched-search support.");
          request->OnNextTokensSampled();
        }
        stage_tokens.CopyDeviceToCpu();
        for (size_t row = 0; row < active.size(); ++row) {
          commit_sampled_stage(active[row], stage);
        }
      } else {
        for (size_t request_index : active) {
          requests_[request_index]->search_->CommitToken(selected_tokens[request_index][stage]);
          commit_sampled_stage(request_index, stage);
        }
      }
    }
  }

  for (size_t i = 0; i < requests_.size(); ++i) {
    if (requests_[i]->DraftVerificationCompletedGeneration()) {
      results[i] =
          requests_[i]->StageDraftCompletionForTransaction();
    } else if (requests_[i]->IsChunkComplete() && selected_tokens[i].empty() &&
               !sampled_by_batched_sampler[i]) {
      if (greedy_tokens[i] >= 0) {
        // Verification rows already have the applicable EOS floor applied, and other logits
        // processors are excluded by DraftTokenValidationError, so this is the greedy token.
        // Committing it directly skips a second vocabulary pass and its device round trip.
        requests_[i]->search_->CommitToken(greedy_tokens[i]);
        results[i] = requests_[i]->StageGenerationForTransaction(plan.requests[i]);
      } else {
        results[i] = requests_[i]->ApplyLogitsForTransaction(logits[i], guidance_applied);
      }
    } else if (requests_[i]->PublishesForcedTokens()) {
      // The grammar already forced what follows, so this row's logits are not sampled.
      results[i] = requests_[i]->StageForcedTokensForTransaction();
    }
  }
}

void ScheduledRequests::RestoreStateForTransaction() {
  std::exception_ptr error;
  try {
    model_->p_device_scoring_->Synchronize();
  } catch (...) {
    error = std::current_exception();
  }

  if (sampler_checkpoint_active_) {
    try {
      batched_sampler_->RestoreStateForTransaction();
    } catch (...) {
      error = std::current_exception();
    }
    sampler_checkpoint_active_ = false;
  }
  checkpointed_sampler_states_.clear();

  std::vector<Request*> pending_restore_completion;
  pending_restore_completion.reserve(transaction_checkpoint_count_);
  while (transaction_checkpoint_count_ > 0) {
    auto* request = requests_[--transaction_checkpoint_count_].get();
    try {
      request->QueueStateRestoreForTransaction();
      pending_restore_completion.push_back(request);
    } catch (...) {
      if (!error)
        error = std::current_exception();
    }
  }
  transaction_uses_batched_sampler_ = false;

  try {
    model_->p_device_scoring_->Synchronize();
  } catch (...) {
    if (!error)
      error = std::current_exception();
  }
  for (auto* request : pending_restore_completion) {
    try {
      request->CompleteStateRestoreForTransaction();
    } catch (...) {
      if (!error)
        error = std::current_exception();
    }
  }
  if (error)
    std::rethrow_exception(error);
}

void ScheduledRequests::CommitStateForTransaction() {
  if (transaction_checkpoint_count_ != requests_.size())
    throw std::logic_error("Scheduled request transaction is not active.");

  for (const auto& request : requests_) {
    request->CommitStateForTransaction();
  }
  transaction_checkpoint_count_ = 0;
  if (sampler_checkpoint_active_) {
    batched_sampler_->CommitStateForTransaction();
    sampler_checkpoint_active_ = false;
  }
  checkpointed_sampler_states_.clear();
  transaction_uses_batched_sampler_ = false;
}

}  // namespace Generators
