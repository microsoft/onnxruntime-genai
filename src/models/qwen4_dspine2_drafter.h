// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The DSpine2 drafter of the qwen4_graph engine (package section model.dspine2).
//
// One ONNX session proposes a block of seven draft tokens, a greedy chain or a best-first tree, from the last verify rows of
// the target's auxiliary hidden states, the committed recurrent state of two GatedDeltaNet layers and the target's INT8 KV
// cache of five QSA layers. It keeps no cache of its own: the KV cache and the states are the target's, bound in place, and
// the only state it carries between calls is a history of three GatedDeltaNet tap rows. Every input and output has a fixed
// device address, so the session captures one CUDA graph; the drafter shares the engine's stream and Run() returns once the
// work is enqueued.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../block_drafter.h"
#include "../engine/graph_annotation_ids.h"
#include "qwen4_graph_plane.h"

namespace Generators {

// The session configuration of the drafter: the target's resolved configuration with model.dspine2 as the decoder.
std::unique_ptr<Config> CreateDspine2DrafterConfig(const Config& config);

class Dspine2Drafter {
 public:
  // Auxiliary row layout of the target graph, in bfloat16 columns: the feature taps, the two GatedDeltaNet taps, the lm_head
  // input of the row and the QSA block ids of the five QSA layers.
  static constexpr size_t kGdnTapColumn = 10240;
  static constexpr size_t kTapWidth = 2048;
  static constexpr size_t kAuxWidth = 21504;
  static constexpr size_t kBlockRows = 8;  // rows of the auxiliary input; the graph reads the first num_rows of them
  static constexpr size_t kDrafts = 7;
  static constexpr size_t kHistoryRows = 3;  // GatedDeltaNet tap rows carried from one call to the next
  static constexpr std::array<int, 5> kQsaLayers{23, 27, 31, 35, 39};
  static constexpr std::array<int, 2> kGdnLayers{34, 38};
  // [1, 32, 128, 128] fp32: the layout of past_key_values.<layer>.recurrent_state in the target's banks
  static constexpr size_t kStateBytes = size_t{32} * 128 * 128 * sizeof(float);

  // `kv_cache` holds the target's INT8 key and value tensor of every kQsaLayers entry (key, value, key, value, ...), each
  // [1, 2, capacity, 256] at a fixed address that outlives the drafter. `stream` is the engine's CUDA stream.
  Dspine2Drafter(std::shared_ptr<BlockDrafterModel> model, Qwen4Plane& plane, void* stream,
                 const OrtMemoryInfo& memory_info, std::span<OrtValue* const> kv_cache);
  ~Dspine2Drafter();
  Dspine2Drafter(const Dspine2Drafter&) = delete;
  Dspine2Drafter& operator=(const Dspine2Drafter&) = delete;

  // Width and element type of the auxiliary rows the target has to produce.
  static constexpr size_t AuxWidth() noexcept { return kAuxWidth; }
  static constexpr ONNXTensorElementDataType AuxType() noexcept { return ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16; }
  bool GraphCaptureEnabled() const noexcept { return annotation_id_ >= 0; }

  // A new request: the tap history is empty.
  void Reset();

  // The rows of a prompt chunk that does not end the prompt: only the last kHistoryRows rows reach the tap history.
  // `aux_rows` is device memory of `rows` rows of AuxWidth() values.
  void IngestChunk(const uint8_t* aux_rows, size_t rows);

  // The device buffer the caller fills with the committed GatedDeltaNet state of kGdnLayers[tap] before Propose().
  uint8_t* StateBuffer(size_t tap) const { return states_.at(tap).data(); }

  // Enqueues one draft on the stream: `aux_rows` (device memory) holds the auxiliary rows of the tokens the step committed,
  // `anchor_token` is the token after them and `committed_length` the number of positions the target's KV cache and states
  // hold, which is the position of the anchor token. The graph takes the last kBlockRows rows; of the ones before them, the
  // last kHistoryRows join the tap history. With a noise_scale, the drafts are ranked for a target that samples with the noise
  // of qwen4_sample_noise.h: a candidate's score is logit * edge_scale + noise_scale * noise(key, position, token).
  struct Noise {
    uint64_t key{};
    float edge_scale{1.0f};
    float noise_scale{};
  };
  void Propose(const uint8_t* aux_rows, size_t rows, int32_t anchor_token, int64_t committed_length, const Noise& noise);
  bool AcceptsNoise() const noexcept { return accepts_noise_; }

  // Device pointers to the kDrafts candidate ids and parents (int32, a tree's only) and their scores (fp32) the last Propose()
  // enqueued.
  const uint8_t* CandidateIds() const { return proposal_.data(); }
  const uint8_t* Parents() const { return proposal_.data() + kParentsOffset; }
  const uint8_t* Scores() const { return proposal_.data() + kScoresOffset; }

  // The drafts of the last Propose() as the nodes of a tree: node 0 is the anchor, draft i is node i + 1 and `parents[i]` is
  // the node before it (i for a chain). The drafts of a tree come best first: the first n of them are the best tree of n
  // nodes, and exp(log_probs[i]) estimates the probability that the target follows the path to draft i.
  struct Proposal {
    std::array<int32_t, kDrafts> tokens;
    std::array<int32_t, kDrafts> parents;
    std::array<float, kDrafts> log_probs;  // zeros for a chain
  };
  bool DraftsTrees() const noexcept { return drafts_trees_; }

  // Copies the proposal to the host after the stream has drained.
  Proposal ReadProposal();

  // Releases the CUDA graph ORT captured (before the buffers go) and the session itself.
  void Release() noexcept;

 private:
  static constexpr size_t kParentsOffset = 64;  // of the parts of proposal_
  static constexpr size_t kScoresOffset = 128;
  static constexpr size_t kProposalBytes = 192;

  std::shared_ptr<BlockDrafterModel> model_;
  Qwen4Plane& plane_;
  void* stream_{};
  const OrtMemoryInfo& memory_info_;
  int annotation_id_{-1};
  bool drafts_trees_{false};
  bool accepts_noise_{false};
  size_t history_count_{};  // history rows holding data: the oldest 3 - history_count_ are masked by the valid flags

  PlaneBuffer aux_;
  PlaneBuffer scalars_;
  PlaneBuffer history_;
  PlaneBuffer history_scratch_;
  PlaneBuffer history_out_;
  std::array<PlaneBuffer, 2> states_;
  PlaneBuffer proposal_;  // candidate ids, parents (int32) and scores (fp32), read back with one copy
  std::deque<PlaneBuffer> extra_outputs_;
  PlaneHostBuffer staging_ring_;
  PlaneHostBuffer proposal_host_;
  size_t staging_index_{};

  std::vector<std::unique_ptr<OrtValue>> values_;
  std::unique_ptr<OrtRunOptions> run_options_;
  std::unique_ptr<OrtIoBinding> binding_;
  GraphAnnotationIds graph_ids_;
};

}  // namespace Generators
