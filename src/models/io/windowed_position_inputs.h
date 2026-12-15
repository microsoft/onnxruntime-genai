#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "../../span.h"
#include "position_inputs.h"

namespace Generators {

inline int32_t CountWindowUnpaddedTokens(std::span<const int32_t> tokens,
                                         int32_t pad_token_id,
                                         bool left_aligned) {
  if (left_aligned) {
    size_t count = tokens.size();
    while (count > 0 && tokens[count - 1] == pad_token_id) {
      --count;
    }
    return static_cast<int32_t>(count);
  }

  size_t pad_prefix = 0;
  while (pad_prefix < tokens.size() && tokens[pad_prefix] == pad_token_id) {
    ++pad_prefix;
  }
  return static_cast<int32_t>(tokens.size() - pad_prefix);
}

inline bool IsWindowPadSlot(size_t prompt_offset,
                            size_t padded_count,
                            int32_t unpadded_count,
                            bool left_aligned) {
  const size_t real_count = static_cast<size_t>(std::max<int32_t>(0, unpadded_count));
  const size_t pad_count = padded_count >= real_count ? padded_count - real_count : 0;
  return left_aligned ? (prompt_offset >= real_count) : (prompt_offset < pad_count);
}

inline void AppendWindowSequenceToKvMapping(std::vector<int32_t>& seq_to_kv_len,
                                            int32_t base_kv_len,
                                            size_t padded_count,
                                            int32_t unpadded_count,
                                            bool left_aligned) {
  const size_t target_size = seq_to_kv_len.size() + padded_count;
  if (target_size > seq_to_kv_len.capacity()) {
    seq_to_kv_len.reserve(std::max(target_size, seq_to_kv_len.capacity() * 2));
  }
  const size_t real_count = static_cast<size_t>(std::max<int32_t>(0, unpadded_count));
  const size_t pad_count = padded_count >= real_count ? padded_count - real_count : 0;
  if (left_aligned) {
    for (size_t i = 1; i <= real_count; ++i) {
      seq_to_kv_len.push_back(base_kv_len + static_cast<int32_t>(i));
    }
    seq_to_kv_len.insert(seq_to_kv_len.end(), pad_count, base_kv_len + unpadded_count);
  } else {
    seq_to_kv_len.insert(seq_to_kv_len.end(), pad_count, base_kv_len);
    for (size_t i = 1; i <= real_count; ++i) {
      seq_to_kv_len.push_back(base_kv_len + static_cast<int32_t>(i));
    }
  }
}

// Certain models can only process a fixed number of tokens at a time.
struct WindowedPositionInputs : PositionInputs {
  WindowedPositionInputs(State& state);
  WindowedPositionInputs(const WindowedPositionInputs&) = delete;
  WindowedPositionInputs& operator=(const WindowedPositionInputs&) = delete;

  void Add() override;
  void Update(DeviceSpan<int32_t> next_tokens, int total_length, int new_length) override;
  void StartTurn() override {
    rewound_before_pad_slot_ = false;
    is_prompt_turn_ = true;
  }
  void RewindTo(size_t index) override;
  void ValidateRewindTo(size_t index) const override;
  void ValidateRewindReplay() const override;

 private:
  State& state_;
  const Model& model_{state_.model_};
  bool has_mask_input_{};
  bool has_posid_input_{};
  std::array<int64_t, 2> position_ids_shape_{};
  ONNXTensorElementDataType position_ids_type_{};
  std::unique_ptr<OrtValue> position_ids_;
  std::array<int64_t, 2> attention_mask_shape_{};
  ONNXTensorElementDataType attention_mask_type_{};
  std::unique_ptr<OrtValue> attention_mask_;
  std::optional<size_t> attention_mask_write_end_;
  size_t attention_mask_index_{~0U};
  size_t position_ids_index_{~0U};
  size_t window_size_{};
  size_t num_windows_{};
  size_t window_index_{};
  size_t prompt_padded_len_{};
  int32_t prompt_unpadded_len_{};
  int32_t committed_kv_len_{};
  int32_t next_position_id_{};
  std::vector<int32_t> seq_to_kv_len_{0};
  bool is_prompt_turn_{false};
  bool rewound_before_pad_slot_{false};
  bool uses_compacted_shared_kv_{false};
};

}  // namespace Generators
