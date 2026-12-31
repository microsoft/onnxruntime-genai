// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "qwen4_replay_geometry.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "qwen4_plane/qwen4_plane_abi.h"

namespace Generators {

namespace {

constexpr int64_t kMaxDimension = std::numeric_limits<int32_t>::max();

std::string ShapeText(const std::vector<int64_t>& shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) text += ", ";
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

std::string Describe(const Qwen4ReplayTensor& tensor) {
  return tensor.name + " " + ShapeText(tensor.shape);
}

[[noreturn]] void Reject(const Qwen4ReplayRequest& request, const std::string& rule) {
  throw std::runtime_error("qwen4_graph: the compact replay of " + request.update.name + " into " + request.state.name +
                           " is not possible: " + rule);
}

uint64_t Dimension(const Qwen4ReplayTensor& tensor, size_t index) {
  return static_cast<uint64_t>(tensor.shape[index]);
}

// `layout` names the dimensions of the tensor's shape for the diagnostic.
void RequireShape(const Qwen4ReplayRequest& request, const Qwen4ReplayTensor& tensor, size_t rank, const char* layout) {
  if (tensor.shape.size() != rank) {
    Reject(request, Describe(tensor) + " must have rank " + std::to_string(rank) + ": " + layout);
  }
  for (const int64_t dimension : tensor.shape) {
    if (dimension < 1 || dimension > kMaxDimension) {
      Reject(request, Describe(tensor) + " must have dimensions in [1, " + std::to_string(kMaxDimension) + "]: " + layout);
    }
  }
  if (tensor.shape[0] != 1) {
    Reject(request, Describe(tensor) + " must have a batch of 1, the replay handles one sequence: " + layout);
  }
}

void RequireCapacity(const Qwen4ReplayRequest& request) {
  if (request.capacity < 1 || request.capacity > QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) {
    Reject(request, "the replay capacity is " + std::to_string(request.capacity) + " but the kernels replay 1 to " +
                        std::to_string(QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) + " transitions");
  }
}

// The update of a convolution or of an indexer carries one row per transition: [batch, capacity, ...].
void RequireTransitions(const Qwen4ReplayRequest& request) {
  if (request.update.shape[1] != request.capacity) {
    Reject(request, Describe(request.update) + " carries " + std::to_string(request.update.shape[1]) +
                        " transitions but the replay capacity is " + std::to_string(request.capacity));
  }
}

void RequireFloat32(const Qwen4ReplayRequest& request, const Qwen4ReplayTensor& tensor) {
  if (tensor.element_size != sizeof(float)) {
    Reject(request, tensor.name + " has " + std::to_string(tensor.element_size) +
                        "-byte elements but the GatedDeltaNet replay reads and writes float32");
  }
}

// k_replay_generic copies 16- or 32-bit elements and does nothing for any other size, which would leave the state stale.
void RequireCopyableElements(const Qwen4ReplayRequest& request) {
  const size_t size = request.state.element_size;
  if (size != 2 && size != 4) {
    Reject(request, request.state.name + " has " + std::to_string(size) +
                        "-byte elements but the replay copies 2- or 4-byte elements and would leave any other state stale");
  }
  if (request.update.element_size != size) {
    Reject(request, request.update.name + " has " + std::to_string(request.update.element_size) + "-byte elements but " +
                        request.state.name + " has " + std::to_string(size) + "-byte elements");
  }
}

Qwen4ReplayGeometry ValidateGatedDeltaNet(const Qwen4ReplayRequest& request) {
  const Qwen4ReplayTensor& state = request.state;
  const Qwen4ReplayTensor& capsule = request.update;
  RequireShape(request, state, 4, "[batch, value heads, value width, key width]");
  RequireShape(request, capsule, 2, "[batch, capsule width]");
  RequireFloat32(request, state);
  RequireFloat32(request, capsule);
  RequireCapacity(request);

  const uint64_t heads_v = Dimension(state, 1);
  const uint64_t width_v = Dimension(state, 2);
  const uint64_t width_k = Dimension(state, 3);
  if (width_k > QWEN4_PLANE_MAX_REPLAY_KEY_WIDTH) {
    Reject(request, "the key width " + std::to_string(width_k) + " of " + Describe(state) + " exceeds the " +
                        std::to_string(QWEN4_PLANE_MAX_REPLAY_KEY_WIDTH) + " that the replay kernel holds in its shared tile");
  }
  if (width_k % 4 != 0) {
    Reject(request, "the key width " + std::to_string(width_k) + " of " + Describe(state) +
                        " is not a multiple of 4, the replay kernel loads float4 along it");
  }

  const uint64_t capacity = static_cast<uint64_t>(request.capacity);
  const uint64_t capsule_width = Dimension(capsule, 1);
  if (capsule_width % capacity != 0) {
    Reject(request, "the capsule width " + std::to_string(capsule_width) + " of " + Describe(capsule) +
                        " is not a multiple of the " + std::to_string(capacity) + " transitions it holds");
  }
  // Per transition: the decays [heads_v], the keys [heads_k, key width] and the deltas [heads_v, value width].
  const uint64_t per_transition = capsule_width / capacity;
  const uint64_t decays_and_deltas = heads_v + heads_v * width_v;
  if (per_transition <= decays_and_deltas) {
    Reject(request, "a transition of " + Describe(capsule) + " holds " + std::to_string(per_transition) +
                        " values, no more than the " + std::to_string(decays_and_deltas) + " that its " +
                        std::to_string(heads_v) + " decays and " + std::to_string(heads_v) + " x " + std::to_string(width_v) +
                        " deltas take, so no key is left");
  }
  const uint64_t key_values = per_transition - decays_and_deltas;
  if (key_values % width_k != 0) {
    Reject(request, "the " + std::to_string(key_values) + " key values of a transition of " + Describe(capsule) +
                        " are not a whole number of keys of the key width " + std::to_string(width_k) + " of " +
                        Describe(state));
  }
  const uint64_t heads_k = key_values / width_k;  // at least 1: key_values is positive
  if (heads_v % heads_k != 0) {
    Reject(request, "the " + std::to_string(heads_v) + " value heads of " + Describe(state) +
                        " are not a multiple of the " + std::to_string(heads_k) + " key heads that " + Describe(capsule) +
                        " implies");
  }

  const uint64_t blocks = heads_v * QWEN4_PLANE_REPLAY_BLOCKS_PER_HEAD(width_v);
  if (blocks > static_cast<uint64_t>(kMaxDimension)) {
    Reject(request, Describe(state) + " needs " + std::to_string(blocks) + " thread blocks, more than a launch holds");
  }

  Qwen4ReplayGeometry geometry;
  geometry.channel_count = heads_v;
  geometry.state_width = width_v;
  geometry.key_width = width_k;
  geometry.key_head_count = heads_k;
  geometry.element_size = static_cast<uint32_t>(state.element_size);
  geometry.blocks = static_cast<int>(blocks);
  return geometry;
}

Qwen4ReplayGeometry ValidateConvolution(const Qwen4ReplayRequest& request) {
  const Qwen4ReplayTensor& state = request.state;
  const Qwen4ReplayTensor& value = request.update;
  RequireShape(request, state, 3, "[batch, channels, history] or [batch, history, channels]");
  RequireShape(request, value, 3, "[batch, capacity, channels]");
  RequireCopyableElements(request);
  RequireCapacity(request);
  RequireTransitions(request);

  // The channel count is the last dimension of the update. The state has it in its second dimension (channel-first,
  // [channels, history]: what the exporter writes) or in its third (history-first, [history, channels]); the plane reads the
  // layout from the descriptor, so both replay correctly. When history == channels the layouts cannot be told apart and the
  // state is taken as channel-first.
  const int64_t channels = value.shape[2];
  Qwen4ReplayGeometry geometry;
  if (state.shape[1] == channels) {
    geometry.layout = QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST;
    geometry.state_width = Dimension(state, 2);
  } else if (state.shape[2] == channels) {
    geometry.layout = QWEN4_PLANE_CONV_STATE_HISTORY_FIRST;
    geometry.state_width = Dimension(state, 1);
  } else {
    Reject(request, "neither the second nor the third dimension of " + Describe(state) + " is the " +
                        std::to_string(channels) + " channels of " + Describe(value) + ", expected [batch, " +
                        std::to_string(channels) + " channels, history] or [batch, history, " + std::to_string(channels) +
                        " channels]");
  }
  geometry.channel_count = static_cast<uint64_t>(channels);
  geometry.element_size = static_cast<uint32_t>(state.element_size);
  return geometry;
}

Qwen4ReplayGeometry ValidateIndexer(const Qwen4ReplayRequest& request) {
  const Qwen4ReplayTensor& buffer = request.state;
  const Qwen4ReplayTensor& value = request.update;
  RequireShape(request, buffer, 3, "[batch, entries, width]");
  RequireShape(request, value, 3, "[batch, capacity, width]");
  RequireCopyableElements(request);
  RequireCapacity(request);
  RequireTransitions(request);
  if (value.shape[2] != buffer.shape[2]) {
    Reject(request, Describe(value) + " has rows of " + std::to_string(value.shape[2]) + " values but the entries of " +
                        Describe(buffer) + " have " + std::to_string(buffer.shape[2]));
  }
  if (request.compress_ratio < 1) {
    Reject(request, "the compression ratio is " + std::to_string(request.compress_ratio));
  }
  if (buffer.shape[1] < request.compress_ratio - 1) {
    Reject(request, Describe(buffer) + " holds fewer than the " + std::to_string(request.compress_ratio - 1) +
                        " entries of a partly filled block of a compression ratio of " +
                        std::to_string(request.compress_ratio));
  }

  const Qwen4ReplayTensor& lengths = request.lengths;
  if (lengths.element_size != sizeof(int32_t)) {
    Reject(request, lengths.name + " has " + std::to_string(lengths.element_size) + "-byte elements but the lengths are int32");
  }
  uint64_t length_words = lengths.shape.empty() ? 0 : 1;
  for (const int64_t dimension : lengths.shape) {
    if (dimension < 1 || dimension > kMaxDimension) {
      Reject(request, Describe(lengths) + " must have dimensions in [1, " + std::to_string(kMaxDimension) + "]");
    }
    length_words = length_words < 2 ? length_words * static_cast<uint64_t>(dimension) : length_words;
  }
  if (length_words < 2) {
    Reject(request, Describe(lengths) + " must hold at least two words: the compressed keys and the entries in the buffer");
  }

  Qwen4ReplayGeometry geometry;
  geometry.state_width = Dimension(buffer, 2);
  geometry.aux_capacity = Dimension(buffer, 1);
  geometry.element_size = static_cast<uint32_t>(buffer.element_size);
  return geometry;
}

}  // namespace

Qwen4ReplayGeometry ValidateQwen4ReplayDescriptor(const Qwen4ReplayRequest& request) {
  switch (request.kind) {
    case Qwen4ReplayKind::kGatedDeltaNet:
      return ValidateGatedDeltaNet(request);
    case Qwen4ReplayKind::kConvolution:
      return ValidateConvolution(request);
    case Qwen4ReplayKind::kIndexer:
      return ValidateIndexer(request);
  }
  Reject(request, "unknown replay kind " + std::to_string(static_cast<int>(request.kind)));
}

std::string DescribeMissingQwen4ReplayTensor(const std::string& name, const std::string& layer, const std::string& where) {
  return "qwen4_graph: the state replay of layer " + layer + " needs the tensor " + name + " in " + where +
         ", which the target graph does not declare";
}

void RequireQwen4ReplayCoverage(const std::vector<std::string>& bank_names,
                                const std::vector<std::string>& state_update_names) {
  constexpr const char* kPrefix = "past_key_values.";
  constexpr size_t kPrefixLen = 16;
  for (const std::string& bank_name : bank_names) {
    if (bank_name.rfind(kPrefix, 0) != 0) {
      throw std::runtime_error("qwen4_graph: banked state " + bank_name + " has no compact replay rule");
    }
    const size_t dot = bank_name.find('.', kPrefixLen);
    if (dot == std::string::npos) {
      throw std::runtime_error("qwen4_graph: banked state " + bank_name + " has no compact replay rule");
    }
    const std::string layer = bank_name.substr(kPrefixLen, dot - kPrefixLen);
    const std::string suffix = bank_name.substr(dot + 1);
    std::string expected_update;
    if (suffix == "recurrent_state") {
      expected_update = "state_update." + layer + ".recurrent_capsule";
    } else if (suffix == "conv_state") {
      expected_update = "state_update." + layer + ".conv_value";
    } else if (suffix == "ple_conv_state") {
      expected_update = "state_update." + layer + ".ple_conv_value";
    } else if (suffix == "index_buffer" || suffix == "index_lengths") {
      expected_update = "state_update." + layer + ".indexer_value";
    } else if (suffix == "ple_context") {
      // In folded targets with ple_embeddings.<layer> and com.microsoft::SpeculativePrefixCommit, the plane gathers PLE rows
      // from fold.ctx_commit / fold.ctx_a before the graph runs and SpeculativePrefixCommit writes the accepted n-gram
      // context to fold.ctx_commit_out, so past_key_values.<layer>.ple_context is an unused pass-through binding and does not
      // emit or require a state_update output on partial acceptance.
      continue;
    } else {
      throw std::runtime_error("qwen4_graph: banked state " + bank_name + " has no compact replay rule");
    }
    if (std::find(state_update_names.begin(), state_update_names.end(), expected_update) == state_update_names.end()) {
      throw std::runtime_error("qwen4_graph: the compact state replay of layer " + layer + " needs the output " +
                               expected_update + " to replay " + bank_name +
                               ", which the target graph does not declare");
    }
  }
}

void RequireQwen4DeferredRecurrentStates(const std::vector<std::string>& state_update_names,
                                         const std::vector<std::string>& deferred_names) {
  const std::string suffix = ".recurrent_capsule";
  for (const std::string& name : state_update_names) {
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0 &&
        std::find(deferred_names.begin(), deferred_names.end(), name) == deferred_names.end()) {
      throw std::runtime_error("qwen4_graph: the target graph defers recurrent state updates but has no input pending_" +
                               name);
    }
  }
}

Qwen4StateUpdatePlan ResolveQwen4StateUpdatePlan(const std::vector<Qwen4StateUpdateSpec>& specs, bool tree_mode) {
  if (specs.empty()) {
    throw std::runtime_error("qwen4_graph: compact state replay has no state_update outputs");
  }
  Qwen4StateUpdatePlan plan;
  int full_row_cap = 0;
  std::string full_row_name;
  std::vector<std::pair<std::string, int>> replay_caps;
  std::vector<const Qwen4StateUpdateSpec*> capsules;
  for (const Qwen4StateUpdateSpec& spec : specs) {
    const size_t dot1 = spec.name.find('.');
    const size_t dot2 = dot1 == std::string::npos ? std::string::npos : spec.name.find('.', dot1 + 1);
    const std::string kind = dot2 == std::string::npos ? std::string{} : spec.name.substr(dot2 + 1);
    if (kind == "conv_value" || kind == "ple_conv_value" || kind == "indexer_value") {
      if (spec.shape.size() < 2 || spec.shape[1] <= 0 || spec.shape[1] > QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) {
        throw std::runtime_error("qwen4_graph: invalid compact state_update capacity for " + spec.name + " " +
                                 ShapeText(spec.shape));
      }
      const int cap = static_cast<int>(spec.shape[1]);
      plan.capacities[spec.name] = cap;
      if (tree_mode || spec.deferred) {
        if (full_row_cap == 0) {
          full_row_cap = cap;
          full_row_name = spec.name;
        } else if (full_row_cap != cap) {
          throw std::runtime_error("qwen4_graph: state_update capture capacity mismatch: " + spec.name + " has " +
                                   std::to_string(cap) + " but " + full_row_name + " has " +
                                   std::to_string(full_row_cap));
        }
      } else {
        replay_caps.emplace_back(spec.name, cap);
      }
    } else if (kind == "recurrent_capsule") {
      capsules.push_back(&spec);
    }
  }
  if (full_row_cap > 0) {
    plan.verify_rows = full_row_cap;
    for (const auto& [name, cap] : replay_caps) {
      if (cap != plan.verify_rows - 1 && cap != plan.verify_rows) {
        throw std::runtime_error("qwen4_graph: " + name + " has capture capacity " + std::to_string(cap) +
                                 ", expected " + std::to_string(plan.verify_rows - 1) + " or " +
                                 std::to_string(plan.verify_rows) + " for " + std::to_string(plan.verify_rows) +
                                 " verify rows (from " + full_row_name + ")");
      }
    }
  } else {
    if (replay_caps.empty()) {
      throw std::runtime_error("qwen4_graph: invalid compact state_update_capacity 0");
    }
    const int base_cap = replay_caps[0].second;
    for (size_t i = 1; i < replay_caps.size(); ++i) {
      if (replay_caps[i].second != base_cap) {
        throw std::runtime_error("qwen4_graph: state_update capture capacity mismatch: " + replay_caps[i].first +
                                 " has " + std::to_string(replay_caps[i].second) + " but " + replay_caps[0].first +
                                 " has " + std::to_string(base_cap));
      }
    }
    plan.verify_rows = base_cap + 1;
  }
  if (plan.verify_rows <= 0 || plan.verify_rows > QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) {
    throw std::runtime_error("qwen4_graph: invalid compact verify_rows " + std::to_string(plan.verify_rows));
  }
  for (const Qwen4StateUpdateSpec* spec : capsules) {
    const int cap = (tree_mode || spec->deferred) ? plan.verify_rows : plan.verify_rows - 1;
    if (cap <= 0 || cap > QWEN4_PLANE_MAX_REPLAY_TRANSITIONS) {
      throw std::runtime_error("qwen4_graph: invalid compact state_update capacity " + std::to_string(cap) + " for " +
                               spec->name);
    }
    plan.capacities[spec->name] = cap;
  }
  return plan;
}

void RequireQwen4CompactReplayExecution(bool fold, int state_update_capacity) {
  if (!fold) {
    throw std::runtime_error(
        "qwen4_graph: the target graph exports compact state_update outputs (capacity " +
        std::to_string(state_update_capacity) +
        ") but model.qwen4_graph.fold.enabled is false; the non-fold path verifies at most 2 rows, so the compact replay "
        "would read transitions that were never captured");
  }
}

size_t RequireQwen4TensorFits(const std::string& name, const std::vector<int64_t>& shape, size_t element_size,
                              size_t available_bytes) {
  size_t count = 1;
  for (int64_t dim : shape) {
    if (dim <= 0) {
      throw std::runtime_error("qwen4_graph: " + name + " has the shape " + ShapeText(shape) +
                               ", which is not static and positive");
    }
    const size_t extent = static_cast<size_t>(dim);
    if (count > std::numeric_limits<size_t>::max() / extent) {
      throw std::runtime_error("qwen4_graph: the shape " + ShapeText(shape) + " of " + name + " overflows");
    }
    count *= extent;
  }
  if (element_size == 0 || count > available_bytes / element_size) {
    throw std::runtime_error("qwen4_graph: " + name + " declares the shape " + ShapeText(shape) + " (" +
                             std::to_string(count) + " elements of " + std::to_string(element_size) +
                             " bytes), which does not fit its buffer of " + std::to_string(available_bytes) + " bytes");
  }
  return count;
}

}  // namespace Generators
