// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "engine.h"

namespace Generators {

struct NemotronBoltModel;
struct NemotronBoltExecutionState {
  virtual ~NemotronBoltExecutionState() = default;
  virtual bool PrefixCachingEnabled() const = 0;
  virtual size_t Prefill(std::span<const int32_t> tokens, int max_length, PrefixCacheMetrics& events) = 0;
  virtual int32_t NextToken(size_t public_length) = 0;
  virtual void Reset() = 0;
  virtual SpeculativeStats Stats() const = 0;
};

EngineDependencies CreateNemotronBoltDependencies(std::shared_ptr<NemotronBoltModel> model);
EngineDependencies CreateNemotronBoltDependencies(std::shared_ptr<Model> model,
                                                  std::unique_ptr<NemotronBoltExecutionState> state);

// One resident row competing for a multi-slot PagedAttention step.
struct NemotronBoltAdmissionCandidate {
  size_t sequence_length{};   // Public length, including an emitted anchor that is not yet in KV.
  size_t remaining_budget{};  // Tokens the current turn may still emit.
  size_t native_length{};     // Positions already resident in the slot's KV blocks.
  size_t remaining_prompt{};  // Prompt tokens still to prefill; zero for decode rows.
  size_t owned_blocks{};
  size_t reserved_blocks{};  // Zero until the slot's current turn is first admitted.
  bool is_decode{};
};

struct NemotronBoltAdmission {
  size_t candidate{};
  size_t prefill_tokens{};
  size_t reserved_blocks{};
};

// Decode-first admission. A turn reserves its worst-case KV blocks when its prefill is first admitted,
// so resident requests can always finish; later turns wait until enough unreserved blocks exist.
// Decode rows (eight each) and prefill rows share `token_budget`; prefill is also capped by
// `prefill_chunk_rows`. The first admitted row may exceed the token budget to guarantee progress.
// Callers pass candidates in turn-arrival order.
std::vector<NemotronBoltAdmission> PlanNemotronBoltAdmission(
    std::span<const NemotronBoltAdmissionCandidate> candidates, size_t total_blocks, size_t free_blocks,
    size_t reserved_blocks, size_t token_budget, size_t prefill_chunk_rows);

}  // namespace Generators
