// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <functional>

#include "generator/generators.h"
#include "fixed_state_pool.h"
#include "step_plan.h"

namespace Generators {

class PagedCacheReservation;

// A verify step that is launched before the draft tree it verifies is known. The request has a placeholder tree of the same
// size, and a decoder that can queues the step behind a HostExchange gate. Any other decoder resolves the tree first.
struct DeferredDraftTree {
  HostExchange* exchange{};
  uint32_t ticket{};
  size_t input_ids_offset{};   // of the step's int64 token ids in exchange->Host()
  size_t parent_ids_offset{};  // of its int32 tree_parent_ids
  // Waits for the drafter and gives the request its tree. Does not throw.
  std::function<void()> resolve;
  bool gated{};  // set by the decoder
};

struct ExecutionContext {
  explicit ExecutionContext(const StepPlan* plan = nullptr)
      : plan{plan},
        run_options{OrtRunOptions::Create()} {}

  const StepPlan* plan{};
  PagedCacheReservation* cache_reservation{};
  // Fixed decoder-state resources for this step, in scheduled request row order. Empty when the
  // model has no fixed groups. HybridDecoderIO binds them alongside packed inputs. The reservation
  // owns the handles, bindings, names, and OrtValue objects; these views remain valid only for this
  // synchronous transaction.
  std::span<const FixedStateSlotHandle> fixed_state_slots;
  std::span<const FixedStateBinding> fixed_state_bindings;
  size_t fixed_state_staging_bytes{};
  // Identifies the device addresses behind `fixed_state_bindings` for this step. A captured CUDA
  // graph records those pointers, so it may only be replayed for steps reporting the same key.
  size_t fixed_state_binding_key{};
  size_t fixed_state_binding_domain{};
  // Optional packed int32 token ids already resident on the model device. VarlenDecoderIO casts
  // these directly into its int64 input tensor without reading a request's host token mirror.
  DeviceSpan<int32_t> input_ids;
  // Optional packed [token_count, hidden_size] input supplied by an auxiliary decoder driver.
  // Ordinary decoder steps leave this null.
  OrtValue* hidden_states_input{};
  OrtSession* decoder_session{};
  bool indexshare_decode{};
  std::span<const char* const> extra_input_names;
  std::span<OrtValue* const> extra_inputs;
  std::span<const char* const> extra_output_names;
  std::span<OrtValue* const> extra_outputs;
  // Nonzero only for an immutable, owner-lifetime layout of extra bindings (names, types, shapes,
  // addresses, and any fixed-state/control tensors not already covered by fixed_state_binding_key).
  // The owner assigns this identity when creating the persistent views; unknown layouts run eager.
  size_t extra_binding_layout_key{};
  std::unique_ptr<OrtRunOptions> run_options;
  size_t block_table_columns{};
  bool target_graph_warmup{};
  DeferredDraftTree* deferred_tree{};
};

}  // namespace Generators
