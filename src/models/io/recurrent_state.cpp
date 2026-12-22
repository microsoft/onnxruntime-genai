// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "generator/generators.h"
#include "models/env_utils.h"
#include "models/model.h"
#include "kv_cache.h"  // For ComposeKeyValueName
#include "models/io/recurrent_state.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include "models/kv_mirror.h"

namespace Generators {

std::string ComposeCacheName(const std::string& template_string, int index) {
  constexpr int32_t CacheNameLength = 64;
  char cache_name[CacheNameLength];
  if (auto length = snprintf(cache_name, std::size(cache_name), template_string.c_str(), index);
      length < 0 || length >= CacheNameLength) {
    throw std::runtime_error("Unable to compose cache name from the provided template " + template_string +
                             ". This could be either due to an encoding error or the name being too long.");
  }
  return std::string(cache_name);
}

RecurrentState::RecurrentState(State& state, bool graph_capture_variants_supported)
    : state_{state} {
  // Discover recurrent layer indices by scanning all session input names
  const auto& past_recurrent_template = model_.config_->model.decoder.inputs.past_recurrent_names;
  const auto placeholder_pos = past_recurrent_template.find("%d");
  if (placeholder_pos == std::string::npos) return;

  const auto prefix = past_recurrent_template.substr(0, placeholder_pos);
  const auto suffix = past_recurrent_template.substr(placeholder_pos + 2);

  for (const auto& name : model_.session_info_.GetInputNames()) {
    // Try to match against the recurrent state template (e.g. "past.%d.recurrent")
    // Extract the layer index from names that match
    if (name.size() > prefix.size() + suffix.size() &&
        name.compare(0, prefix.size(), prefix) == 0 &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      auto idx_str = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
      int idx = std::stoi(idx_str);
      layer_indices_.push_back(idx);
    }
  }
  std::sort(layer_indices_.begin(), layer_indices_.end());

  if (layer_indices_.empty()) return;

  if (g_log.enabled)
    Log("info", "RecurrentState: Auto-discovered " + std::to_string(layer_indices_.size()) + " recurrent layers (indices: " + [&]() {
                      std::string s;
                      for (size_t i = 0; i < layer_indices_.size(); ++i) {
                        if (i) s += ",";
                        s += std::to_string(layer_indices_[i]);
                      }
                      return s; }() + ")");

  for (int idx : layer_indices_) {
    input_name_strings_.push_back(ComposeCacheName(model_.config_->model.decoder.inputs.past_conv_names, idx));
    input_name_strings_.push_back(ComposeCacheName(model_.config_->model.decoder.inputs.past_recurrent_names, idx));
    output_name_strings_.push_back(ComposeCacheName(model_.config_->model.decoder.outputs.present_conv_names, idx));
    output_name_strings_.push_back(ComposeCacheName(model_.config_->model.decoder.outputs.present_recurrent_names, idx));
  }

  conv_type_ = model_.session_info_.GetInputDataType(input_name_strings_[0]);
  recurrent_type_ = model_.session_info_.GetInputDataType(input_name_strings_[1]);

  // The window axis (when present) leads the batch axis, so the dynamic batch dim is at axis 1 for
  // a windowed shape (conv_state rank 4, recurrent_state rank 5) and at axis 0 otherwise.
  auto fix_batch_dim = [&](std::vector<int64_t> shape, size_t unwindowed_rank) -> std::vector<int64_t> {
    const size_t batch_axis = shape.size() > unwindowed_rank ? 1 : 0;
    if (shape.size() > batch_axis && shape[batch_axis] <= 0) {
      shape[batch_axis] = state_.params_->BatchBeamSize();
    }
    return shape;
  };

  conv_shape_ = fix_batch_dim(model_.session_info_.GetInputShape(input_name_strings_[0]), 3);
  recurrent_shape_ = fix_batch_dim(model_.session_info_.GetInputShape(input_name_strings_[1]), 4);

  // Validate all dims are positive (only batch dim is expected to be dynamic)
  auto validate_shape = [](const std::vector<int64_t>& shape, const std::string& name) {
    for (size_t i = 0; i < shape.size(); ++i) {
      if (shape[i] <= 0)
        throw std::runtime_error("RecurrentState: " + name + " has unsupported dynamic dim " +
                                 std::to_string(shape[i]) + " at axis " + std::to_string(i));
    }
  };
  validate_shape(conv_shape_, "conv");
  validate_shape(recurrent_shape_, "recurrent");

  // A model built with `state_window=W` carries a LEADING window axis (conv_state
  // becomes rank 4 and recurrent_state rank 5). Only the last W per-token states are kept, which
  // is what lets the MTP loop crop to an accepted prefix without a replay forward. The window axis
  // leads the batch axis so each slot is one contiguous block, which makes CropToPosition a single
  // copy for any batch size. Both node types must agree on W. Rank-3 / rank-4 shapes are the
  // legacy unwindowed layout (W == 1).
  const bool conv_windowed = conv_shape_.size() == 4;
  const bool recurrent_windowed = recurrent_shape_.size() == 5;
  if (recurrent_windowed && (!conv_windowed || conv_shape_[0] != recurrent_shape_[0]))
    throw std::runtime_error("RecurrentState: convolution and recurrent windows must agree");
  if (conv_windowed) {
    state_window_ = conv_shape_[0];
  }

  const int num_layers = static_cast<int>(layer_indices_.size());

  const bool share_buffers_configured =
      state_.params_->IsPastPresentShareBufferEnabled(model_.config_->model.type);

  // WebGPU prohibits binding the same buffer as both read-only (input) and
  // read-write (output) storage in the same compute pass, so it must use
  // separate past/present buffers with swap. All other EPs share buffers
  // for stable addresses (required by TRT-RTX graph replay, beneficial elsewhere).
  // TODO: Remove WebGPU special case once the ORT WebGPU EP adds a
  // LinearAttention kernel with native past/present buffer sharing support.
  const bool is_webgpu = model_.p_device_kvcache_->GetType() == DeviceType::WEBGPU;

  // With graph capture, each graph must keep stable recurrent-state buffer addresses. CUDA
  // normally aliases past and present, using one graph variant; save/restore around its first
  // capture prevents ORT's capture-time replay from advancing the state more than once. When
  // separate past/present buffers are required (always on WebGPU, or by the CUDA diagnostic
  // override), capture one graph for each direction of the per-step buffer swap.
  bool share_under_graph_capture = true;
  GetEnv("ORTGENAI_SHARE_RECURRENT_STATE_UNDER_GRAPH_CAPTURE", share_under_graph_capture);
  const bool graph_capture_enabled = state_.params_->use_graph_capture;
  share_buffers_ = !is_webgpu &&
                   (graph_capture_enabled ? share_under_graph_capture : share_buffers_configured);
  graph_double_buffer_ = graph_capture_variants_supported && graph_capture_enabled && !share_buffers_;

  if (!share_buffers_) {
    pasts_.resize(num_layers * 2);
  }
  presents_.reserve(num_layers * 2);

  auto& allocator = model_.p_device_kvcache_->GetAllocator();

  for (int i = 0; i < num_layers; ++i) {
    if (!share_buffers_) {
      pasts_[i * 2] = OrtValue::CreateTensor(allocator, conv_shape_, conv_type_);
      pasts_[i * 2 + 1] = OrtValue::CreateTensor(allocator, recurrent_shape_, recurrent_type_);
    }
    presents_.push_back(OrtValue::CreateTensor(allocator, conv_shape_, conv_type_));
    presents_.push_back(OrtValue::CreateTensor(allocator, recurrent_shape_, recurrent_type_));
  }

  const auto& capsule_template =
      model_.config_->model.decoder.outputs.state_update_recurrent_capsule_names;
  if (model_.config_->model.decoder.state_update_capacity > 0) {
    if (!conv_windowed || recurrent_shape_.size() != 4 ||
        recurrent_shape_[0] != 1) {
      throw std::runtime_error(
          "RecurrentState compact updates require batch size 1 and windowed convolution state");
    }
    state_update_capacity_ =
        static_cast<size_t>(model_.config_->model.decoder.state_update_capacity);
    if (state_update_capacity_ + 1 != static_cast<size_t>(state_window_)) {
      throw std::runtime_error(
          "RecurrentState compact update capacity must be one less than the convolution state window");
    }
    const std::array<int64_t, 1> capture_shape{1};
    state_update_capture_count_ = OrtValue::CreateTensor(
        allocator, capture_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    auto capture_count =
        WrapTensor<int32_t>(*model_.p_device_kvcache_, *state_update_capture_count_);
    capture_count.CpuSpan()[0] = static_cast<int32_t>(state_update_capacity_);
    capture_count.CopyCpuToDevice();
    state_update_active_ = OrtValue::CreateTensor(
        model_.allocator_cpu_, capture_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    state_update_active_->GetTensorMutableData<int32_t>()[0] = 0;

    for (int layer_id : layer_indices_) {
      const auto name = ComposeCacheName(capsule_template, layer_id);
      output_name_strings_.push_back(name);
      auto shape = model_.session_info_.GetOutputShape(name);
      if (shape.size() == 2 && shape[0] <= 0) {
        shape[0] = state_.params_->BatchBeamSize();
      }
      if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
        throw std::runtime_error("RecurrentState compact update capsule has an invalid shape");
      }
      state_update_capsules_.push_back(OrtValue::CreateTensor(
          allocator, shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
      const size_t channels = static_cast<size_t>(recurrent_shape_[1]);
      const size_t state_width = static_cast<size_t>(recurrent_shape_[2]);
      const size_t key_width = static_cast<size_t>(recurrent_shape_[3]);
      const size_t capsule_width = static_cast<size_t>(shape[1]);
      if (capsule_width % state_update_capacity_ != 0) {
        throw std::runtime_error(
            "RecurrentState compact update capsule width is not divisible by its capacity");
      }
      const size_t transition_width = capsule_width / state_update_capacity_;
      const size_t fixed_width = channels + channels * state_width;
      if (transition_width <= fixed_width ||
          (transition_width - fixed_width) % key_width != 0) {
        throw std::runtime_error("RecurrentState compact update capsule width is inconsistent with state shape");
      }
      state_update_key_head_counts_.push_back(
          (transition_width - fixed_width) / key_width);
    }
  }

  if (!share_buffers_) {
    ZeroStates(pasts_);
  }
  ZeroStates(presents_);
}

void RecurrentState::Add() {
  if (layer_indices_.empty()) return;

  input_index_ = state_.inputs_.size();
  output_index_ = state_.outputs_.size();

  const int num_layers = static_cast<int>(layer_indices_.size());
  for (int i = 0; i < num_layers * 2; ++i) {
    // Shared buffers: alias input=output for stable addresses (required for graph capture).
    // Separate buffers: use distinct past/present allocations with per-step pointer swap.
    state_.inputs_.push_back(share_buffers_ ? presents_[i].get() : pasts_[i].get());
    state_.input_names_.push_back(input_name_strings_[i].c_str());
    state_.outputs_.push_back(presents_[i].get());
    state_.output_names_.push_back(output_name_strings_[i].c_str());
  }
  if (!state_update_capsules_.empty()) {
    const auto& inputs = model_.config_->model.decoder.inputs;
    state_.inputs_.push_back(state_update_capture_count_.get());
    state_.input_names_.push_back(inputs.state_update_capture_count.c_str());
    state_.inputs_.push_back(state_update_active_.get());
    state_.input_names_.push_back(inputs.state_update_active.c_str());
    for (size_t index = 0; index < state_update_capsules_.size(); ++index) {
      state_.outputs_.push_back(state_update_capsules_[index].get());
      state_.output_names_.push_back(output_name_strings_[num_layers * 2 + index].c_str());
    }
  }
}

void RecurrentState::SetForwardLength(int sequence_length) {
  forward_length_ = sequence_length;
}

void RecurrentState::ValidateCropPosition(size_t position) const {
  if (!IsWindowed())
    throw std::runtime_error(
        "RecurrentState::CropToPosition requires the model exported with state_window > 1");
  // The live state is in presents_ (the buffers the last forward wrote; Update()/the swap has not
  // run yet at this point). Window slot j holds the state AFTER token (seq_len - W + j), so token
  // `position` lives in slot position + W - seq_len. Promote it to slot W-1, which is the slot the
  // ops read back as past_state on the next forward -- that alone commits the accepted prefix.
  const int64_t signed_slot = static_cast<int64_t>(position) + state_window_ - forward_length_;
  if (signed_slot < 0)
    throw std::runtime_error(
        "RecurrentState::CropToPosition(" + std::to_string(position) + ") is outside the state window of " +
        std::to_string(state_window_) + " for a forward of length " + std::to_string(forward_length_) +
        "; rebuild the model with a larger state_window");
  if (signed_slot >= state_window_)
    throw std::runtime_error(
        "RecurrentState::CropToPosition(" + std::to_string(position) + ") is past the last position of a forward of length " +
        std::to_string(forward_length_));
  if (!state_update_capsules_.empty() &&
      (forward_length_ < 2 || position + 1 >= static_cast<size_t>(forward_length_) ||
       position + 1 > state_update_capacity_ || !snapshot_valid_)) {
    throw std::runtime_error("RecurrentState compact commit position is outside the captured verify prefix");
  }
}

void RecurrentState::CropToPosition(size_t position) {
  ValidateCropPosition(position);
  const int64_t signed_slot = static_cast<int64_t>(position) + state_window_ - forward_length_;
  const size_t slot = static_cast<size_t>(signed_slot);
  auto& device = *model_.p_device_kvcache_;
  // Fast path: one kernel for all 2*num_layers tensors. The per-tensor loop below issues one
  // cudaMemcpyAsync each, and at 30 layers that is 60 host-side driver calls on a step that is
  // already GPU-idle-bound.
  if (slot + 1 != static_cast<size_t>(state_window_) &&
      !TryBatchedSlotPromote(slot)) {
    const size_t increment = recurrent_shape_.size() == 5 ? 1 : 2;
    for (size_t index = 0; index < presents_.size(); index += increment) {
      auto& present = presents_[index];
      auto window = ByteWrapTensor(device, *present);
      const size_t slot_bytes = window.size() / static_cast<size_t>(state_window_);
      window.subspan((static_cast<size_t>(state_window_) - 1) * slot_bytes, slot_bytes)
          .CopyFrom(window.subspan(slot * slot_bytes, slot_bytes));
    }
  }

  const size_t kept_count = position + 1;
  if (state_update_capsules_.empty()) return;
  std::vector<StateUpdateReplayDesc> descriptors;
  descriptors.reserve(layer_indices_.size());
  for (size_t layer = 0; layer < layer_indices_.size(); ++layer) {
    auto capsule = ByteWrapTensor(device, *state_update_capsules_[layer]);
    const size_t channels = static_cast<size_t>(recurrent_shape_[1]);
    const size_t state_width = static_cast<size_t>(recurrent_shape_[2]);
    const size_t key_width = static_cast<size_t>(recurrent_shape_[3]);
    const size_t key_heads = state_update_key_head_counts_[layer];
    const size_t decay_bytes = state_update_capacity_ * channels * sizeof(float);
    const size_t key_bytes = state_update_capacity_ * key_heads * key_width * sizeof(float);
    descriptors.push_back(StateUpdateReplayDesc{
        ByteWrapTensor(device, *snapshot_[layer * 2 + 1]),
        ByteWrapTensor(device, *presents_[layer * 2 + 1]),
        {},
        capsule.subspan(0, decay_bytes),
        capsule.subspan(decay_bytes, key_bytes),
        capsule.subspan(decay_bytes + key_bytes,
                        state_update_capacity_ * channels * state_width * sizeof(float)),
        static_cast<uint64_t>(channels),
        static_cast<uint64_t>(state_width),
        static_cast<uint64_t>(key_width),
        static_cast<uint64_t>(key_heads),
        static_cast<uint32_t>(state_update_capacity_),
        static_cast<uint32_t>(kept_count),
        static_cast<uint32_t>(sizeof(float)),
        StateUpdateReplayKind::GatedDeltaNet,
    });
  }
  device.ReplayStateUpdates(descriptors.data(), descriptors.size());
}

bool RecurrentState::TryBatchedSlotPromote(size_t slot) {
  auto& device = *model_.p_device_kvcache_;

  // The state buffers are stable across steps when inputs alias outputs (which graph capture
  // requires), but re-derive the descriptors and compare so a reallocation cannot go unnoticed.
  const size_t stride = recurrent_shape_.size() == 5 ? 1 : 2;
  const size_t tensor_count = presents_.size() / stride;
  bool descriptors_changed = slot_descs_cpu_.size() != tensor_count;
  slot_descs_cpu_.resize(tensor_count);
  for (size_t i = 0; i < tensor_count; ++i) {
    auto& present = presents_[i * stride];
    auto window = ByteWrapTensor(device, *present);
    auto bytes = window.Span();
    const StateSlotDesc desc{reinterpret_cast<uint8_t*>(bytes.data()),
                             static_cast<uint64_t>(bytes.size()) / static_cast<uint64_t>(state_window_)};
    descriptors_changed |= slot_descs_cpu_[i] != desc;
    slot_descs_cpu_[i] = desc;
  }

  if (descriptors_changed) {
    if (slot_descs_.size() != slot_descs_cpu_.size())
      slot_descs_ = device.Allocate<StateSlotDesc>(slot_descs_cpu_.size());
    std::copy(slot_descs_cpu_.begin(), slot_descs_cpu_.end(), slot_descs_.CpuSpan().begin());
    slot_descs_.CopyCpuToDevice();
  }

  return device.CopyStateSlots(slot_descs_.Span().data(), static_cast<int>(slot_descs_.size()),
                               static_cast<int>(slot), static_cast<int>(state_window_) - 1);
}

void RecurrentState::CollectKvMirrorSources(std::vector<KvMirrorSource>& sources) {
  if (graph_double_buffer_)
    throw std::runtime_error("KV handoff buffers do not support double-buffered graph-capture recurrent state.");
  // presents_ holds the newest state either way: aliased with the inputs, or swapped in by Update().
  for (size_t i = 0; i < presents_.size(); ++i) {
    const bool recurrent = i % 2 == 1;
    const auto& shape = recurrent ? recurrent_shape_ : conv_shape_;
    const size_t bytes = static_cast<size_t>(std::accumulate(shape.begin(), shape.end(), int64_t{1},
                                                             std::multiplies<int64_t>())) *
                         Ort::SizeOf(recurrent ? recurrent_type_ : conv_type_);
    if (shape.size() != (recurrent ? 4u : 3u))
      throw std::runtime_error("KV handoff buffers do not support windowed recurrent state.");
    sources.push_back({input_name_strings_[i], presents_[i].get(), KvBufferRegion::Kind::State, 1, 1, bytes});
  }
}

void RecurrentState::Update() {
  if (layer_indices_.empty() || share_buffers_) return;

  const int num_layers = static_cast<int>(layer_indices_.size());
  for (int i = 0; i < num_layers * 2; ++i) {
    std::swap(pasts_[i], presents_[i]);
    state_.inputs_[input_index_ + i] = pasts_[i].get();
    state_.outputs_[output_index_ + i] = presents_[i].get();
  }
  if (graph_double_buffer_) graph_buffer_variant_ ^= 1;
}

void RecurrentState::ValidateRewindTo(size_t index) const {
  if (layer_indices_.empty() || index == 0) return;
  if (snapshot_valid_ && index != snapshot_position_) {
    throw std::runtime_error(
        "RecurrentState::RewindTo(" + std::to_string(index) + ") cannot restore snapshot at length " +
        std::to_string(snapshot_position_));
  }
  if (!snapshot_valid_) {
    throw std::runtime_error(
        "RecurrentState::RewindTo(" + std::to_string(index) +
        ") is not supported without a snapshot. Recurrent states cannot be partially rewound; "
        "call Snapshot() at the target length first (e.g. for speculative decoding).");
  }
}

void RecurrentState::InvalidateSnapshot() {
  snapshot_valid_ = false;
  snapshot_position_ = 0;
  if (state_update_active_)
    state_update_active_->GetTensorMutableData<int32_t>()[0] = 0;
}

void RecurrentState::RewindTo(size_t index) {
  ValidateRewindTo(index);
  if (layer_indices_.empty()) return;

  if (index != 0) {
    // The recurrent (conv + linear-attention) state cannot be cropped like the
    // attention KV cache. A partial rewind is only possible by restoring a
    // snapshot captured at the target length (used by speculative decoding to
    // roll back a rejected draft). The caller (e.g. the MTP orchestrator)
    // guarantees the snapshot was taken at exactly `index`.
    RestoreSnapshot();
    return;
  }
  // Full reset to length 0.
  InvalidateSnapshot();
  if (share_buffers_) {
    // Shared buffers: zero in place, addresses stay stable.
    ZeroStates(presents_);
  } else {
    // Zero and rebind all state buffers.
    ZeroStates(pasts_);
    ZeroStates(presents_);
    const int num_layers = static_cast<int>(layer_indices_.size());
    // Restore the canonical allocation direction together with its graph variant. Update() swaps
    // the owning pointers, so resetting only graph_buffer_variant_ after an odd number of forwards
    // would select a graph captured with the opposite input/output bindings.
    if (graph_double_buffer_ && graph_buffer_variant_ != 0) {
      for (int i = 0; i < num_layers * 2; ++i) {
        std::swap(pasts_[i], presents_[i]);
      }
    }
    graph_buffer_variant_ = 0;
    for (int i = 0; i < num_layers * 2; ++i) {
      state_.inputs_[input_index_ + i] = pasts_[i].get();
      state_.outputs_[output_index_ + i] = presents_[i].get();
    }
  }
}

void RecurrentState::ZeroStates(std::vector<std::unique_ptr<OrtValue>>& states) {
  auto& device = *model_.p_device_kvcache_;
  for (auto& val : states) {
    ByteWrapTensor(device, *val).Zero();
  }
}

void RecurrentState::CopyStates(const std::vector<std::unique_ptr<OrtValue>>& src,
                                std::vector<std::unique_ptr<OrtValue>>& dst) {
  auto& device = *model_.p_device_kvcache_;
  for (size_t i = 0; i < src.size(); ++i) {
    ByteWrapTensor(device, *dst[i]).CopyFrom(ByteWrapTensor(device, *src[i]));
  }
}

void RecurrentState::Snapshot(size_t position) {
  if (layer_indices_.empty()) return;

  // The live state is in presents_ (shared-buffer EPs alias input==output to it;
  // non-shared EPs keep the latest in presents_ after Update()'s swap).
  if (snapshot_.empty()) {
    auto& allocator = model_.p_device_kvcache_->GetAllocator();
    const int num_layers = static_cast<int>(layer_indices_.size());
    snapshot_.reserve(num_layers * 2);
    for (int i = 0; i < num_layers; ++i) {
      snapshot_.push_back(OrtValue::CreateTensor(allocator, conv_shape_, conv_type_));
      snapshot_.push_back(OrtValue::CreateTensor(allocator, recurrent_shape_, recurrent_type_));
    }
  }
  CopyStates(presents_, snapshot_);
  if (state_update_active_) {
    state_update_active_->GetTensorMutableData<int32_t>()[0] = 1;
  }
  snapshot_position_ = position;
  snapshot_valid_ = true;
}

void RecurrentState::RestoreSnapshot() {
  if (layer_indices_.empty()) return;
  if (!snapshot_valid_) {
    throw std::runtime_error("RecurrentState::RestoreSnapshot called before Snapshot");
  }
  // Copy back into the live buffers in place so their addresses stay stable
  // (required by CUDA-graph replay, which captures fixed buffer pointers).
  CopyStates(snapshot_, presents_);
  if (state_update_active_) {
    state_update_active_->GetTensorMutableData<int32_t>()[0] = 0;
  }
}

bool RecurrentState::ShouldFixUpGraphCapture(int graph_id) const {
  if (layer_indices_.empty() || !share_buffers_ || !state_.params_->use_graph_capture)
    return false;
  return std::find(graph_capture_fixed_up_.begin(), graph_capture_fixed_up_.end(), graph_id) ==
         graph_capture_fixed_up_.end();
}

void RecurrentState::SaveForGraphCapture() {
  auto& device = *model_.p_device_kvcache_;
  graph_capture_backup_.clear();
  graph_capture_backup_.reserve(presents_.size());
  for (auto& present : presents_) {
    auto span = ByteWrapTensor(device, *present);
    span.CopyDeviceToCpu();
    graph_capture_backup_.push_back(std::move(span));
  }
}

void RecurrentState::RestoreAfterGraphCapture(int graph_id) {
  auto& device = *model_.p_device_kvcache_;
  for (auto& span : graph_capture_backup_) {
    span.CopyCpuToDevice();
  }
  device.Synchronize();
  graph_capture_backup_.clear();
  graph_capture_fixed_up_.push_back(graph_id);
}

std::unique_ptr<RecurrentState> CreateRecurrentState(State& state, bool graph_capture_variants_supported) {
  auto recurrent_state = std::make_unique<RecurrentState>(state, graph_capture_variants_supported);
  if (recurrent_state->IsEmpty()) {
    return nullptr;
  }
  return recurrent_state;
}

}  // namespace Generators
