// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "model.h"
#include "span.h"

namespace Generators {

inline constexpr std::string_view kMarianShortlistPrewarmPrefixConfigKey{
    "marian.shortlist_prewarm_prefix"};

struct MarianShortlistPrepackedState {
  std::unique_ptr<OrtSession> full_shortlisted_decoder_session;
  std::vector<float> bias_slice;
  std::mutex session_mutex;
};

struct MarianShortlistEntry {
  int32_t prefix_token_id{-1};
  std::vector<uint8_t> bitset;
  std::vector<int32_t> sorted_token_ids;
  // Pre-warmed or lazily built ORT MatMulNBits session prepacked for `sorted_token_ids`.
  std::shared_ptr<MarianShortlistPrepackedState> runtime{
      std::make_shared<MarianShortlistPrepackedState>()};
};

struct MarianVocabShortlist {
  int64_t vocab_size{0};
  bool include_source_input_ids{true};
  std::optional<MarianShortlistEntry> default_entry;
  std::unordered_map<int32_t, MarianShortlistEntry> by_prefix_token;
  std::unordered_map<std::string, int32_t> prefix_tag_to_token_id;

  bool HasAnyShortlist() const {
    return default_entry.has_value() || !by_prefix_token.empty();
  }
};

// Resolves the shortlist entry to pre-warm during `MarianModel` initialization:
//   1. Explicit `marian.shortlist_prewarm_prefix` in `decoder_config_entries` (e.g. `"<target_language=CHS>"`),
//      falling back to `default_entry` when no prefix-specific override matches.
//   2. Automatic pre-warm when the model has a single unambiguous shortlist (`default_entry` with empty
//      `by_prefix_token`, or a single `by_prefix_token` entry with no `default_entry`).
const MarianShortlistEntry* ResolveMarianShortlistPrewarmEntry(
    const MarianVocabShortlist& shortlist,
    const std::vector<Config::NamedString>& decoder_config_entries);

struct MarianExtractedLmHead {
  std::string hidden_state_name;
  std::vector<uint8_t> model_other_fields_raw;
  std::vector<uint8_t> stripped_graph_body_raw;
  std::vector<std::pair<std::string, std::vector<uint8_t>>> original_outputs_raw;
  int64_t hidden_size{0};
  int64_t vocab_size{0};
  int64_t bits{4};
  int64_t block_size{32};
  int64_t accuracy_level{4};
  int64_t onnx_opset{21};
  int64_t ms_opset{1};
  int64_t ir_version{9};
  // Contiguous `[vocab_size, num_blocks, bytes_per_block]` uint8 Q4 weights and
  // `[vocab_size, num_blocks]` float32 scales extracted once per MarianModel.
  std::vector<uint8_t> weight_q4;
  std::vector<float> scales;
  std::vector<float> bias;  // Empty when the decoder graph has no final_logits_bias Add.

  size_t NumBlocks() const { return static_cast<size_t>(hidden_size / block_size); }
  size_t Q4RowBytes() const { return NumBlocks() * static_cast<size_t>((block_size * bits) / 8); }
};

// Parses and validates `vocab_shortlist.json` from `json_text`. Throws `std::runtime_error` on schema/bounds errors.
MarianVocabShortlist ParseMarianVocabShortlist(std::string_view json_text, int64_t expected_vocab_size);

// Attempts to load `config_path / "vocab_shortlist.json"`. Returns `std::nullopt` when absent or empty no-op.
std::optional<MarianVocabShortlist> TryLoadMarianVocabShortlist(const Config& config);

// Inspects serialized `decoder.onnx` bytes and extracts a stripped decoder ONNX buffer (emitting `hidden_state_name`
// instead of `logits`) plus the full `lm_head` Q4 weights, scales, and optional bias. Returns `std::nullopt` cleanly
// if `decoder.onnx` does not end with a `com.microsoft::MatMulNBits` (+ optional `Add` bias) tail.
std::optional<MarianExtractedLmHead> TryExtractMarianShortlistLmHead(
    const Config& config,
    std::span<const uint8_t> decoder_onnx_bytes);

// Ensures the fused shortlisted decoder `OrtSession` (exposing auxiliary `hidden_state_name` output) is
// initialized once and returns a reference to it.
OrtSession& EnsureMarianShortlistEntrySession(
    const MarianShortlistEntry& entry,
    const MarianExtractedLmHead& lm_head,
    const Config& config,
    OrtEnv& ort_env,
    const OrtSessionOptions& decoder_session_options);

// Probes ORT's CPU `com.microsoft::MatMulNBits` using a clone of `decoder_session_options` (with
// `intra_op_num_threads = 1`) to determine whether this model's session configuration actually executes
// INT8 activation quantization or falls back to FP32.
bool DetectMarianMatMulNBitsInt8Support(OrtEnv& ort_env, const OrtSessionOptions& decoder_session_options);

// Synthesizes a full-vocabulary decoder `OrtSession` from owned `lm_head` buffers.
// Used to lazily construct the fallback decoder session when a shortlisted session was pre-warmed.
std::unique_ptr<OrtSession> CreateMarianFullDecoderSessionFromLmHead(
    const MarianExtractedLmHead& lm_head,
    const Config& config,
    OrtEnv& ort_env,
    const OrtSessionOptions& decoder_session_options);

// Reusable single-row activation quantization buffers so decode steps avoid per-step heap allocations.
struct MarianShortlistEvalScratch {
  std::vector<int8_t> q_a;
  std::vector<float> scale_a;
};

// Evaluates exact `com.microsoft::MatMulNBits` (`bits=4, block_size=32`, matching ORT's effective compute mode)
// for a small list of source-copy `extra_token_ids` not already in `entry.bitset`, scattering results into
// `logits_out` `[batch, vocab]`.
void EvaluateMarianExtraShortlistRowsCpu(
    const float* hidden_states,
    size_t batch_size,
    const MarianExtractedLmHead& lm_head,
    std::span<const int32_t> extra_token_ids,
    float* logits_out,
    std::optional<bool> use_int8_activations = std::nullopt);

// Evaluates exact `com.microsoft::MatMulNBits` (`bits=4, block_size=32`, matching ORT's effective compute mode)
// for per-batch-row CSR `extra_token_ids[row_offsets[b] .. row_offsets[b + 1])`, skipping rows with empty extra
// sets and isolating source-copy vocabulary per row inside `logits_out` `[batch_size, vocab_size]`.
void EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
    const float* hidden_states,
    size_t batch_size,
    const MarianExtractedLmHead& lm_head,
    std::span<const int32_t> extra_token_ids,
    std::span<const size_t> row_offsets,
    float* logits_out,
    MarianShortlistEvalScratch& scratch,
    std::optional<bool> use_int8_activations = std::nullopt);

}  // namespace Generators
