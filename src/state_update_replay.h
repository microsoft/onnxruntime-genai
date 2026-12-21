// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#if defined(__APPLE__) && defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "smartptrs.h"
#include <unordered_map>

namespace Generators {

// Applies compact fixed-state transitions to descriptors whose views are CPU-addressable.
// Device implementations may stage their views to CPU, call this helper, and copy the completed
// destination rows back.
inline void ReplayStateUpdatesOnCpu(
    const StateUpdateReplayDesc* descriptors, size_t count) {
  for (size_t descriptor_index = 0; descriptor_index < count; ++descriptor_index) {
    const auto& descriptor = descriptors[descriptor_index];
    if (descriptor.kind == StateUpdateReplayKind::Snapshot) {
      std::memcpy(
          descriptor.destination_state.Span().data(),
          descriptor.value.Span().data() +
              static_cast<uint64_t>(descriptor.kept_count - 1) * descriptor.state_width *
                  descriptor.element_size,
          descriptor.state_width * descriptor.element_size);
      continue;
    }
    if (descriptor.kind == StateUpdateReplayKind::Indexer) {
      const auto* source_lengths =
          reinterpret_cast<const int32_t*>(descriptor.source_lengths.Span().data());
      auto* destination_lengths =
          reinterpret_cast<int32_t*>(descriptor.destination_lengths.Span().data());
      const int32_t old_key_length = source_lengths[0];
      const int32_t old_buffer_length = source_lengths[1];
      if (descriptor.compress_ratio == 0 ||
          descriptor.compress_ratio - 1 > descriptor.aux_capacity ||
          old_key_length < 0 || old_buffer_length < 0 ||
          static_cast<uint64_t>(old_key_length) > descriptor.state_capacity ||
          static_cast<uint32_t>(old_buffer_length) >= descriptor.compress_ratio ||
          static_cast<uint64_t>(old_buffer_length) > descriptor.aux_capacity) {
        throw std::runtime_error("Indexer state_update has invalid committed lengths.");
      }
      const uint64_t retained = static_cast<uint64_t>(old_buffer_length) + descriptor.kept_count;
      if (retained / descriptor.compress_ratio >
              descriptor.state_capacity - static_cast<uint64_t>(old_key_length) ||
          retained % descriptor.compress_ratio > descriptor.aux_capacity ||
          retained / descriptor.compress_ratio > static_cast<uint64_t>(INT32_MAX - old_key_length)) {
        throw std::runtime_error("Indexer state_update replay exceeds state capacity.");
      }
      const auto* source = descriptor.source_state.Span().data();
      auto* destination = descriptor.destination_state.Span().data();
      const auto* source_aux = descriptor.source_aux_state.Span().data();
      auto* destination_aux = descriptor.destination_aux_state.Span().data();
      const uint64_t key_row_bytes = descriptor.state_width * descriptor.element_size;
      if (destination != source) {
        std::memcpy(destination, source, descriptor.state_capacity * key_row_bytes);
      }
      if (destination_aux != source_aux) {
        std::memcpy(destination_aux, source_aux, descriptor.aux_capacity * key_row_bytes);
      }
      int32_t key_length = old_key_length;
      int32_t buffer_length = old_buffer_length;
      for (uint32_t token = 0; token < descriptor.kept_count; ++token) {
        const auto* payload = descriptor.value.Span().data() +
                              static_cast<uint64_t>(token) * key_row_bytes;
        if (++buffer_length == static_cast<int32_t>(descriptor.compress_ratio)) {
          std::memcpy(destination + static_cast<uint64_t>(key_length++) * key_row_bytes,
                      payload, key_row_bytes);
          buffer_length = 0;
        } else {
          std::memcpy(destination_aux + static_cast<uint64_t>(buffer_length - 1) * key_row_bytes,
                      payload, key_row_bytes);
        }
      }
      destination_lengths[0] = key_length;
      destination_lengths[1] = buffer_length;
      continue;
    }
    if (descriptor.kind == StateUpdateReplayKind::CausalConv) {
      const auto* source = descriptor.source_state.Span().data();
      auto* destination = descriptor.destination_state.Span().data();
      const auto* values = descriptor.value.Span().data();
      for (uint64_t channel = 0; channel < descriptor.channel_count; ++channel) {
        for (uint64_t position = 0; position < descriptor.state_width; ++position) {
          const uint64_t shifted_position = position + descriptor.kept_count;
          const uint8_t* source_element{};
          if (shifted_position < descriptor.state_width) {
            source_element = source +
                             (channel * descriptor.state_width + shifted_position) *
                                 descriptor.element_size;
          } else {
            const uint64_t update_slot = shifted_position - descriptor.state_width;
            const uint64_t update_index =
                descriptor.use_accepted_indices && update_slot < descriptor.accepted_indices.size()
                    ? static_cast<uint64_t>(descriptor.accepted_indices[update_slot])
                    : update_slot;
            source_element = values +
                             (update_index * descriptor.channel_count + channel) *
                                 descriptor.element_size;
          }
          std::memcpy(
              destination + (channel * descriptor.state_width + position) * descriptor.element_size,
              source_element, descriptor.element_size);
        }
      }
      continue;
    }

    const auto* source = reinterpret_cast<const float*>(descriptor.source_state.Span().data());
    auto* destination = reinterpret_cast<float*>(descriptor.destination_state.Span().data());
    const auto* decay = reinterpret_cast<const float*>(descriptor.decay.Span().data());
    const auto* key = reinterpret_cast<const float*>(descriptor.key.Span().data());
    const auto* delta = reinterpret_cast<const float*>(descriptor.delta.Span().data());
    for (uint64_t value_head = 0; value_head < descriptor.channel_count; ++value_head) {
      const uint64_t key_head =
          value_head * descriptor.key_head_count / descriptor.channel_count;
      for (uint64_t value_index = 0; value_index < descriptor.state_width; ++value_index) {
        const uint64_t state_row =
            (value_head * descriptor.state_width + value_index) * descriptor.key_width;
        uint64_t key_index = 0;
#if defined(__APPLE__) && defined(__aarch64__)
        const uint64_t vector_end = descriptor.key_width & ~uint64_t{15};
        for (; key_index < vector_end; key_index += 16) {
          auto state = vld1q_f32_x4(source + state_row + key_index);
          for (uint32_t transition = 0; transition < descriptor.kept_count; ++transition) {
            const uint64_t mapped =
                descriptor.use_accepted_indices && transition < descriptor.accepted_indices.size()
                    ? static_cast<uint64_t>(descriptor.accepted_indices[transition])
                    : static_cast<uint64_t>(transition);
            const uint64_t transition_head = mapped * descriptor.channel_count + value_head;
            const float d = decay[transition_head];
            const float dv = delta[transition_head * descriptor.state_width + value_index];
            const uint64_t key_row =
                (mapped * descriptor.key_head_count + key_head) * descriptor.key_width;
            const auto keys = vld1q_f32_x4(key + key_row + key_index);
            for (size_t lane_group = 0; lane_group < 4; ++lane_group) {
              state.val[lane_group] =
                  vfmaq_n_f32(vmulq_n_f32(state.val[lane_group], d), keys.val[lane_group], dv);
            }
          }
          vst1q_f32_x4(destination + state_row + key_index, state);
        }
#endif
        for (; key_index < descriptor.key_width; ++key_index) {
          const uint64_t state_index = state_row + key_index;
          float state = source[state_index];
          for (uint32_t transition = 0; transition < descriptor.kept_count; ++transition) {
            const uint64_t mapped =
                descriptor.use_accepted_indices && transition < descriptor.accepted_indices.size()
                    ? static_cast<uint64_t>(descriptor.accepted_indices[transition])
                    : static_cast<uint64_t>(transition);
            state *= decay[mapped * descriptor.channel_count + value_head];
            state = std::fma(
                key[(mapped * descriptor.key_head_count + key_head) *
                        descriptor.key_width +
                    key_index],
                delta[(mapped * descriptor.channel_count + value_head) *
                          descriptor.state_width +
                      value_index],
                state);
          }
          destination[state_index] = state;
        }
      }
    }
  }
}

inline void ReplayStateUpdatesOnCpuStaged(
    DeviceInterface& cpu, const StateUpdateReplayDesc* descriptors, size_t count) {
  struct StagedBacking {
    DeviceSpan<uint8_t> bytes;
    bool modified{};
  };
  std::unordered_map<DeviceBuffer*, StagedBacking> backings;
  std::vector<DeviceBuffer*> uploads;
  std::vector<StateUpdateReplayDesc> staged;
  staged.reserve(count);
  const auto stage_view = [&](DeviceSpan<const uint8_t> view, bool modified = false) {
    if (view.empty()) return DeviceSpan<uint8_t>{};
    auto& buffer = view.GetBuffer();
    const size_t offset = view.ByteOffset();
    if (offset > buffer.size_in_bytes_ || view.size() > buffer.size_in_bytes_ - offset)
      throw std::out_of_range("State replay view exceeds its backing buffer.");
    auto entry = backings.find(&buffer);
    if (entry == backings.end()) {
      // CopyTensors cannot address subranges; preserve untouched rows in each owner.
      buffer.CopyDeviceToCpu();
      auto bytes = cpu.WrapMemory<uint8_t>({buffer.p_cpu_, buffer.size_in_bytes_});
      entry = backings.emplace(&buffer, StagedBacking{bytes}).first;
    }
    if (modified && !entry->second.modified) {
      uploads.push_back(&buffer);
      entry->second.modified = true;
    }
    return entry->second.bytes.subspan(offset, view.size());
  };
  for (size_t index = 0; index < count; ++index) {
    const auto& source = descriptors[index];
    staged.push_back(StateUpdateReplayDesc{
        stage_view(source.source_state), stage_view(source.destination_state, true),
        stage_view(source.value), stage_view(source.decay), stage_view(source.key),
        stage_view(source.delta), source.channel_count, source.state_width,
        source.key_width, source.key_head_count, source.capacity, source.kept_count,
        source.element_size, source.kind, stage_view(source.source_aux_state),
        stage_view(source.destination_aux_state, true), stage_view(source.source_lengths),
        stage_view(source.destination_lengths, true), source.state_capacity,
        source.aux_capacity, source.compress_ratio});
  }
  ReplayStateUpdatesOnCpu(staged.data(), staged.size());
  for (auto* buffer : uploads) buffer->CopyCpuToDevice();
}

}  // namespace Generators
