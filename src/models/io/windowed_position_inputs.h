#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "position_inputs.h"

namespace Generators {

inline void AppendWindowChunkToKvMapping(std::vector<int32_t>& seq_to_kv_len,
                                         int32_t base_kv_len,
                                         size_t chunk_size,
                                         ValidTokenRange window_valid) {
  const size_t needed = seq_to_kv_len.size() + chunk_size;
  if (needed > seq_to_kv_len.capacity()) {
    seq_to_kv_len.reserve(std::max(needed, seq_to_kv_len.capacity() * 2));
  }
  int32_t current_kv = base_kv_len;
  for (size_t i = 0; i < chunk_size; ++i) {
    if (i >= window_valid.begin && i < window_valid.end) {
      ++current_kv;
    }
    seq_to_kv_len.push_back(current_kv);
  }
}

// Certain models can only process a fixed number of tokens at a time.
struct WindowedPositionInputs : PositionInputs {
  WindowedPositionInputs(State& state);
  WindowedPositionInputs(const WindowedPositionInputs&) = delete;
  WindowedPositionInputs& operator=(const WindowedPositionInputs&) = delete;

  void Add() override;
  void SetUsesCompactedSharedKv(bool enabled, bool rewind_supported = true) {
    uses_compacted_shared_kv_ = enabled;
    rewind_supported_ = enabled && rewind_supported;
  }
  void PreparePrefill(size_t num_tokens, ValidTokenRange valid_range) override;
  void UpdatePrefillWindow(DeviceSpan<int32_t> window_tokens,
                           ValidTokenRange window_valid,
                           int total_length,
                           int new_length) override;
  void Update(DeviceSpan<int32_t> next_tokens, int total_length, int new_length) override;
  void ValidateRewindTo(size_t index) const;
  void ValidateRewindReplay() const;
  void RewindTo(size_t index) override;

 private:
  void ApplyPrefillWindow(ValidTokenRange window_valid, bool clear_mask_prefix);

  State& state_;
  const Model& model_{state_.model_};
  bool has_mask_input_{};
  bool has_posid_input_{};
  bool is_first_update_{true};
  bool prefill_prepared_{false};
  bool uses_compacted_shared_kv_{false};
  bool rewind_supported_{false};
  bool rewound_before_pad_slot_{false};
  std::array<int64_t, 2> position_ids_shape_{};
  ONNXTensorElementDataType position_ids_type_{};
  std::unique_ptr<OrtValue> position_ids_;
  std::array<int64_t, 2> attention_mask_shape_{};
  ONNXTensorElementDataType attention_mask_type_{};
  std::unique_ptr<OrtValue> attention_mask_;
  int64_t next_position_id_{};
  int32_t committed_kv_len_{};
  size_t attention_mask_index_{~0U};
  size_t position_ids_index_{~0U};
  size_t window_size_{};
  size_t num_windows_{};
  size_t window_index_{};
  ValidTokenRange valid_range_{};
  std::vector<int32_t> seq_to_kv_len_{0};
};

}  // namespace Generators
