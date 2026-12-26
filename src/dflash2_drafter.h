// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Compatibility aliases forwarding DFlash 2 names to the shared BlockDrafter / DSpark runtime.

#pragma once

#include "block_drafter.h"

namespace Generators {

using Dflash2PrefixCheckpoint = BlockDrafterPrefixCheckpoint;
using Dflash2Lattice = BlockDrafterLattice;
using Dflash2Model = BlockDrafterModel;
using Dflash2Drafter = BlockDrafter;

inline size_t Dflash2DraftWidth(size_t capability_limit, size_t configured_limit,
                                size_t sequence_length_after_step, size_t sequence_limit,
                                size_t remaining_turn_tokens_after_step) {
  return BlockDrafterDraftWidth(capability_limit, configured_limit,
                                sequence_length_after_step, sequence_limit,
                                remaining_turn_tokens_after_step);
}

inline size_t Dflash2GraphBlockTableColumnLimit(size_t context_length, size_t paged_block_size,
                                                size_t query_block_size) {
  return BlockDrafterGraphBlockTableColumnLimit(context_length, paged_block_size, query_block_size);
}

inline bool Dflash2GraphCaptureAllowed(bool enabled, bool uniform_ingest,
                                       size_t max_blocks, size_t max_columns) noexcept {
  return BlockDrafterGraphCaptureAllowed(enabled, uniform_ingest, max_blocks, max_columns);
}

inline bool Dflash2PinsBlockTableWidth(bool capture_enabled, bool windowed, bool pinned_policy,
                                       bool device_selection) noexcept {
  return BlockDrafterPinsBlockTableWidth(capture_enabled, windowed, pinned_policy, device_selection);
}

inline bool Dflash2CapturesPinnedStep(bool drafts_wanted, size_t num_ctx_rows, size_t block_size,
                                      size_t served, bool device_selection, bool padded_batch = false) noexcept {
  return BlockDrafterCapturesPinnedStep(drafts_wanted, num_ctx_rows, block_size, served, device_selection,
                                        padded_batch);
}

inline Tensor& Dflash2StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                                 ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                                 bool* reallocated = nullptr,
                                 std::unique_ptr<Tensor>* displaced = nullptr) {
  return BlockDrafterStepTensor(slot, device, type, shape, reallocated, displaced);
}

inline bool Dflash2CanJoin(bool draft_eligible, size_t first_position, size_t context_window = 0) noexcept {
  return BlockDrafterCanJoin(draft_eligible, first_position, context_window);
}

inline TargetTokenSelection Dflash2IndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p) {
  return BlockDrafterIndependentDraftDistribution(
      candidate_ids, logits, top_k, temperature, top_p, min_p);
}

inline void Dflash2SampleLatticePath(const Dflash2Lattice& lattice, size_t steps, float temperature,
                                     int top_k, float top_p, std::mt19937& rng,
                                     std::vector<int32_t>& tokens,
                                     std::vector<TargetTokenSelection>& distributions) {
  BlockDrafterSampleLatticePath(lattice, steps, temperature, top_k, top_p, rng, tokens, distributions);
}

inline void Dflash2LatticeGreedyConfidence(const Dflash2Lattice& lattice, size_t steps,
                                           std::vector<float>& confidence) {
  BlockDrafterLatticeGreedyConfidence(lattice, steps, confidence);
}

inline std::unique_ptr<Config> CreateDflash2Config(const Config& config) {
  return CreateBlockDrafterConfig(config);
}

inline ONNXTensorElementDataType ValidateDflash2ModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size) {
  return ValidateBlockDrafterModelCompatibility(config, target_metadata, drafter_metadata, paged_block_size);
}

}  // namespace Generators
