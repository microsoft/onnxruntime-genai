// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Verify steps whose rows the host knows (see HostRows in qwen4_graph.h).
#include "generator/generators.h"
#include "model.h"
#include "qwen4_graph.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace Generators {

int BestQwen4SampledChainRows(std::span<const std::vector<float>> draft_probs, size_t drafts, float row_cost) {
  if (drafts == 0) return 1;
  if (draft_probs.size() != drafts) return static_cast<int>(drafts) + 1;
  // (largest probability of the distribution, acceptance)
  constexpr std::array<std::pair<float, float>, 11> kAcceptance{{{0.0f, 0.10f},
                                                                 {0.25f, 0.24f},
                                                                 {0.35f, 0.30f},
                                                                 {0.45f, 0.365f},
                                                                 {0.55f, 0.42f},
                                                                 {0.65f, 0.49f},
                                                                 {0.75f, 0.575f},
                                                                 {0.85f, 0.655f},
                                                                 {0.925f, 0.76f},
                                                                 {0.97f, 0.815f},
                                                                 {1.0f, 0.96f}}};
  // The probability that the target accepts the drafts up to this one, and the expected tokens of the rows before it.
  float reached = 1.0f, expected = 1.0f;
  for (size_t i = 0; i < drafts; ++i) {
    if (draft_probs[i].empty()) return static_cast<int>(drafts) + 1;
    const float p = std::clamp(*std::max_element(draft_probs[i].begin(), draft_probs[i].end()), 0.0f, 1.0f);
    size_t k = 1;
    while (k + 1 < kAcceptance.size() && kAcceptance[k].first < p) ++k;
    const auto [x0, y0] = kAcceptance[k - 1];
    const auto [x1, y1] = kAcceptance[k];
    reached *= y0 + (y1 - y0) * (p - x0) / (x1 - x0);
    // The later drafts are accepted even less often, so none of them is worth its row when this one is not.
    if (i > 0 && reached * (1.0f + row_cost * static_cast<float>(i)) <= row_cost * expected) return static_cast<int>(i) + 1;
    expected += reached;
  }
  return static_cast<int>(drafts) + 1;
}

void Qwen4GraphEngine::ReadHostContext() {
  plane_.Check(plane_.memcpy_d2h(stage_host_, ctx_commit_slot(0), 2 * sizeof(int64_t), stream_),
               "read the context of the prompt");
  SyncStream();
  host_context_ = {stage_host_[0], stage_host_[1]};
  host_pending_updates_ = 0;
  host_state_ahead_ = true;
}

bool Qwen4GraphEngine::PrepHostRows(const HostRows& rows) {
  if (max_batch_ != 1 || !plane_.prep_tree || !plane_.publish_tree) return false;
  if (rows.device && !plane_.prep_tree_rows) return false;
  if (rows.drafted && !plane_.prep_drafted_tree) return false;
  if (!host_result_.data())
    host_result_ = PlaneHostBuffer(plane_, (2 + static_cast<size_t>(verify_rows_)) * sizeof(int64_t));
  const RowInputs& in = inputs_[verify_rows_ - 1];
  Qwen4TreeStep step{};
  step.length = static_cast<int64_t>(ledger_.Length());
  std::copy(host_context_.begin(), host_context_.end(), step.context);
  step.rows = verify_rows_;
  step.active_rows = rows.active_rows;
  step.pending_updates = host_pending_updates_;
  if (rows.drafted) {
    step.tokens[0] = rows.tokens.front();
  } else if (!rows.device) {
    std::copy_n(rows.tokens.begin(), verify_rows_, step.tokens);
    std::copy_n(rows.parents.begin(), verify_rows_, step.parents);
    std::copy_n(rows.depths.begin(), verify_rows_, step.depths);
  }
  const auto words = [](uint8_t* p) { return reinterpret_cast<int64_t*>(p); };
  const auto ints = [](uint8_t* p) { return reinterpret_cast<int32_t*>(p); };
  Qwen4TreeStepBuffers buffers{};
  buffers.state = words(ctl_slot(0));
  buffers.ctx_commit = words(ctx_commit_slot(0));
  buffers.ctx_out = words(ctx_a_slot(0));
  buffers.input_ids = words(in.input_ids);
  buffers.position_ids = words(in.position_ids);
  buffers.tree_parents = ints(in.tree_parents);
  buffers.committed = ints(in.committed);
  buffers.past_pos = static_cast<int64_t*>(static_cast<void*>(past_pos_));
  buffers.ple_out = in.ple;
  buffers.pending_updates = deferral_active_ ? ints(pending_counts_.data()) : nullptr;
  const int status =
      rows.device    ? plane_.prep_tree_rows(stream_, params_dev_.data(), &step, rows.device, &buffers)
      : rows.drafted ? plane_.prep_drafted_tree(stream_, params_dev_.data(), &step, rows.drafted, &buffers)
                     : plane_.prep_tree(stream_, params_dev_.data(), &step, &buffers);
  constexpr int kCudaErrorNotSupported = 801;
  if (status == kCudaErrorNotSupported) return false;
  plane_.Check(status, "prepare the rows of a verify step");
  if (in.inputs_embeds) plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, verify_rows_);
  host_state_ahead_ = false;
  return true;
}

void Qwen4GraphEngine::PublishHostRows(const Direction& direction, int sampled_rows) {
  host_direction_ = &direction;
  host_top_logits_ = 0;
  step_tokens_ = direction.tokens;
  sampled_on_device_ = sampled_rows > 0 && SharedNoiseOnDevice();
  if (sampled_on_device_) {
    SampleRowsOnDevice(direction);
  } else if (sampled_rows > 0) {
    const auto type = model_.session_info_.GetOutputDataType("logits");
    const int top_k = sampled_draft_callbacks_[0].top_k;
    if (plane_.top_logits && type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 && top_k > 1 &&
        top_k <= QWEN4_PLANE_MAX_TOP_LOGITS) {
      if (!top_logits_.data()) {
        const size_t rows = static_cast<size_t>(verify_rows_);
        top_logits_ = PlaneHostBuffer(plane_, rows * sizeof(Qwen4TopLogits));
        top_logits_workspace_ = PlaneBuffer(plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(rows), stream_);
      }
      host_top_logits_ = top_k;
      plane_.Check(plane_.top_logits(stream_, direction.logits, sampled_rows, vocab_, top_k, top_logits_workspace_.data(),
                                     reinterpret_cast<Qwen4TopLogits*>(top_logits_.data())),
                   "select the largest logits of a verify step");
    } else {
      const size_t row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(type);
      const size_t bytes = static_cast<size_t>(sampled_rows) * row_bytes;
      plane_.Check(plane_.memcpy_d2h(EnsureLogitsHost(static_cast<size_t>(sampled_rows), row_bytes), direction.logits,
                                     bytes, stream_),
                   "read the logits of a verify step");
    }
  }
  plane_.Check(plane_.publish_tree(stream_, direction.status, static_cast<int>(direction.status_count), ctl_slot(0),
                                   step_tokens_, verify_rows_, host_result_.data(), ++host_sequence_),
               "publish the result of a verify step");
}

bool Qwen4GraphEngine::SharedNoiseOnDevice(int slot) const {
  const int top_k = sampled_draft_callbacks_[slot].top_k;
  return SharedNoiseActive(slot) && plane_.top_logits && (max_batch_ == 1 ? plane_.sample_rows != nullptr : plane_.sample_pass != nullptr) &&
         top_k > 1 && top_k <= QWEN4_PLANE_MAX_TOP_LOGITS &&
         model_.session_info_.GetOutputDataType("logits") == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
}

void Qwen4GraphEngine::SampleRowsOnDevice(const Direction& direction) {
  const size_t rows = static_cast<size_t>(verify_rows_);
  if (!top_logits_workspace_.data())
    top_logits_workspace_ = PlaneBuffer(plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(rows), stream_);
  if (!sampled_rows_.data()) {
    sampled_rows_ = PlaneBuffer(plane_, rows * sizeof(int64_t), stream_);
    sampled_row_logits_ = PlaneBuffer(plane_, rows * sizeof(Qwen4TopLogits), stream_);
  }
  const auto& sampling = sampled_draft_callbacks_[0];
  auto* const logits = reinterpret_cast<Qwen4TopLogits*>(sampled_row_logits_.data());
  plane_.Check(plane_.top_logits(stream_, direction.logits, verify_rows_, vocab_, sampling.top_k, top_logits_workspace_.data(),
                                 logits),
               "select the largest logits of a verify step");
  Qwen4RowSampler sampler{};
  sampler.noise_key = sample_noise_key_;
  sampler.root_position = static_cast<int64_t>(ledger_.Length());
  sampler.temperature = sampling.temperature;
  sampler.top_p = sampling.top_p;
  sampler.top_k = sampling.top_k;
  sampler.rows = verify_rows_;
  const bool device_tree = device_tree_inflight_ != 0 || tree_on_device_;
  if (!device_tree) std::copy_n(tree_depths_.begin(), rows, sampler.depths);
  plane_.Check(plane_.sample_rows(stream_, &sampler,
                                  device_tree ? reinterpret_cast<const Qwen4TreeRows*>(device_tree_rows_.data()) : nullptr,
                                  logits, reinterpret_cast<int64_t*>(sampled_rows_.data())),
               "sample the rows of a verify step");
  step_tokens_ = sampled_rows_.data();
}

void Qwen4GraphEngine::SamplePassOnDevice(const Direction& direction, int first, int end) {
  std::vector<Qwen4RowSampler> samplers;
  std::vector<int32_t> first_rows;
  int pass_rows = 0, top_k = 0;
  for (int s = first; s < end; ++s) {
    auto& tree = batch_trees_[s];
    pass_rows += tree.rows_per_slot;
    tree.sampled_on_device = SharedNoiseOnDevice(s);
    if (!tree.sampled_on_device) continue;
    const auto& sampling = sampled_draft_callbacks_[s];
    Qwen4RowSampler sampler{};
    sampler.noise_key = tree.noise_key;
    sampler.root_position = static_cast<int64_t>(slot_ledgers_[s].Length());
    sampler.temperature = sampling.temperature;
    sampler.top_p = sampling.top_p;
    sampler.top_k = sampling.top_k;
    sampler.rows = tree.rows_per_slot;
    std::copy_n(tree.rows.depths, tree.rows_per_slot, sampler.depths);
    samplers.push_back(sampler);
    first_rows.push_back(tree.row_offset);
    top_k = std::max(top_k, sampling.top_k);
  }
  if (samplers.empty()) return;
  if (!sampled_rows_.data()) {
    constexpr size_t kRows = QWEN4_PLANE_MAX_PASS_ROWS;
    top_logits_workspace_ = PlaneBuffer(plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(kRows), stream_);
    sampled_rows_ = PlaneBuffer(plane_, kRows * sizeof(int64_t), stream_);
    sampled_row_logits_ = PlaneBuffer(plane_, kRows * sizeof(Qwen4TopLogits), stream_);
  }
  auto* const logits = reinterpret_cast<Qwen4TopLogits*>(sampled_row_logits_.data());
  plane_.Check(plane_.top_logits(stream_, direction.logits, pass_rows, vocab_, top_k, top_logits_workspace_.data(), logits),
               "select the largest logits of a target pass");
  plane_.Check(plane_.sample_pass(stream_, samplers.data(), first_rows.data(), static_cast<int>(samplers.size()), logits,
                                  reinterpret_cast<int64_t*>(sampled_rows_.data())),
               "sample the rows of a target pass");
}

const int64_t* Qwen4GraphEngine::WaitHostRows() {
  const int64_t* result = host_result_.data();
  WaitForSequence(result, host_sequence_, 0);
  if (result[1] != 0) CheckDeviceStatus("decode", host_direction_);
  return result + 2;
}

Qwen4DecodeDevice::LogitsRow Qwen4GraphEngine::HostRowLogits(int row) {
  const auto type = model_.session_info_.GetOutputDataType("logits");
  const size_t row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(type);
  std::vector<float>& logits = sampling_logits_[0];
  if (host_top_logits_ == 0) {
    ConvertLogitsRow(reinterpret_cast<const uint8_t*>(logits_host_.data()) + static_cast<size_t>(row) * row_bytes, type,
                     logits);
    return logits;
  }
  const Qwen4TopLogits& top = reinterpret_cast<const Qwen4TopLogits*>(top_logits_.data())[row];
  if (top.count > QWEN4_PLANE_TOP_LOGITS_CAPACITY) {
    // More values tie than the device can list.
    logits = ReadLogits(host_direction_->logits, type, static_cast<size_t>(row));
    return logits;
  }
  row_candidates_.clear();
  for (int i = 0; i < top.count; ++i) row_candidates_.emplace_back(top.entries[i].logit, top.entries[i].token);
  const size_t count = std::min(row_candidates_.size(), static_cast<size_t>(host_top_logits_));
  std::partial_sort(row_candidates_.begin(), row_candidates_.begin() + static_cast<std::ptrdiff_t>(count),
                    row_candidates_.end(),
                    [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  logits.resize(count);
  row_tokens_.resize(count);
  for (size_t i = 0; i < count; ++i) {
    logits[i] = row_candidates_[i].first;
    row_tokens_[i] = row_candidates_[i].second;
  }
  return {logits, row_tokens_};
}

void Qwen4GraphEngine::CommitHostTokens(std::span<const int32_t> tokens) {
  for (const int32_t token : tokens) host_context_ = {host_context_[1], token};
  host_state_ahead_ = true;
}

void Qwen4GraphEngine::WriteHostState() {
  const int64_t state[2] = {pending_, static_cast<int64_t>(ledger_.Length())};
  WriteCtlSlot(0, 0, {state, 2});
  std::copy(host_context_.begin(), host_context_.end(), stage_host_);
  plane_.Check(plane_.memcpy_h2d(ctx_commit_slot(0), stage_host_, 2 * sizeof(int64_t), stream_), "commit the context");
  SyncStream();
  if (deferral_active_) SetPendingStateUpdates(host_pending_updates_);
  host_state_ahead_ = false;
}

}  // namespace Generators
