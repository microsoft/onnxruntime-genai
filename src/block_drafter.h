// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared Engine block-drafter runtime supporting both windowed ring drafters (DFlash 2 / LiLiCorr)
// and full-attention drafters with demand-paged VMM KV caches and Markov heads (DSpark).

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "block_drafter_staging.h"
#include "decoding/speculative_sampling.h"
#include "dspark_drafter.h"
#include "engine/graph_annotation_ids.h"
#include "engine/paged-prefix-checkpoint.h"
#include "engine/prefix_snapshot_cache.h"
#include "models/cpu_embedding.h"
#include "span.h"
#include "models/model.h"

namespace Generators {

namespace test {
struct BlockDrafterTestAccess;
}

struct Request;
struct Block;

struct BlockDrafterPrefixCheckpoint : PrefixSnapshotCache::Entry {
  size_t token_count{};
  size_t ring_blocks{};
  bool target_mapped{};
  std::weak_ptr<const void> target_generation;
  std::shared_ptr<const PagedWindowPrefixCheckpoint> target_window;

  bool IsResident() const noexcept {
    return (target_mapped ? !target_generation.expired() : state == PrefixSnapshotCache::State::Resident) &&
           (!target_window || target_window->state == PrefixSnapshotCache::State::Resident);
  }
};

size_t BlockDrafterDraftWidth(size_t capability_limit, size_t configured_limit,
                              size_t sequence_length_after_step, size_t sequence_limit,
                              size_t remaining_turn_tokens_after_step);

// Rows of the draft block that a causal drafter computes for at most `max_drafts` draft tokens: the first 4, 6, 8 or 12 rows
// if they hold the anchor and these tokens, else all `block_size` rows. Every length has its own captured graphs.
size_t BlockDrafterBlockRows(size_t block_size, size_t max_drafts) noexcept;

size_t BlockDrafterGraphBlockTableColumnLimit(size_t context_length, size_t paged_block_size,
                                              size_t query_block_size);

bool BlockDrafterGraphCaptureAllowed(bool enabled, bool uniform_ingest,
                                     size_t max_blocks, size_t max_columns) noexcept;

bool BlockDrafterPinsBlockTableWidth(bool capture_enabled, bool windowed, bool pinned_policy,
                                     bool device_selection) noexcept;

bool BlockDrafterCapturesPinnedStep(bool drafts_wanted, size_t num_ctx_rows, size_t block_size,
                                    size_t served, bool device_selection, bool padded_batch = false) noexcept;

Tensor& BlockDrafterStepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                               ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                               bool* reallocated = nullptr,
                               std::unique_ptr<Tensor>* displaced = nullptr);

bool BlockDrafterCanJoin(bool draft_eligible, size_t first_position, size_t context_window = 0) noexcept;

// Invalid scores yield an empty proposal row; committed-feature ingestion and other request slots remain valid.
TargetTokenSelection BlockDrafterIndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p);

struct BlockDrafterLattice {
  size_t top_k{};
  std::vector<int32_t> candidate_ids;  // [steps, top_k]
  std::vector<float> scores;           // [steps, top_k, top_k]

  size_t Steps() const noexcept { return top_k == 0 ? 0 : candidate_ids.size() / top_k; }
};

void BlockDrafterSampleLatticePath(const BlockDrafterLattice& lattice, size_t steps, float temperature,
                                   int top_k, float top_p, std::mt19937& rng,
                                   std::vector<int32_t>& tokens,
                                   std::vector<TargetTokenSelection>& distributions);

// Edge scores are divided by `temperature` before each predecessor's log-softmax ranks the paths; a temperature above
// 1 flattens the drafter's confidence and spends more of the budget on siblings near the root. `out_log_probs`, when
// given, receives each draft's cumulative log-probability at temperature 1, and `out_scores` the score that selected
// it, in the order of `out_tokens`.
void BuildUbTreeProposal(const BlockDrafterLattice& lattice, int32_t anchor_token, size_t budget,
                         size_t supertree_width, float depth_bonus,
                         std::vector<int32_t>& out_tokens,
                         std::vector<int32_t>& out_parent_ids,
                         std::vector<int32_t>& out_depths,
                         float temperature = 1.0f,
                         std::vector<float>* out_log_probs = nullptr,
                         std::vector<float>* out_scores = nullptr);

// One plus the summed path probabilities of a tree's drafts (BuildUbTreeProposal's out_log_probs): the tokens a
// verification round is expected to yield if the drafter's probabilities are calibrated.
float UbTreeExpectedTokens(std::span<const float> log_probs) noexcept;

// Cuts a BuildUbTreeProposal tree, with its out_log_probs and out_scores, to the `budget` nodes the builder would have
// selected for that budget.
void TrimUbTreeProposal(size_t budget, std::vector<int32_t>& tokens, std::vector<int32_t>& parent_ids,
                        std::vector<int32_t>& depths, std::vector<float>& log_probs, std::vector<float>& scores);

// The order in which the nodes of several requests' trees go into a common budget, as pairs of tree and node, given
// BuildUbTreeProposal's scores of each: first the best node of every tree, then all others by score. The nodes that a tree has
// among the first ones of this order are those that TrimUbTreeProposal keeps.
void RankUbTreeNodes(std::span<const std::vector<float>> scores, std::vector<std::pair<size_t, size_t>>& ranking);

size_t EffectiveUbTreeDraftCap(const Config& config, size_t batch_size, int64_t committed_seq_len);

// Whether a step of `tokens_per_request` rows is the smaller tree of an adaptive UBTree (adaptive_tree_budget) whose
// full tree takes `steady_verify_tokens` rows; such steps replay a captured graph like the full ones.
bool IsAdaptiveUbTreeStep(const Config::Model::Dflash2& config, size_t request_count, size_t steady_verify_tokens,
                          size_t tokens_per_request) noexcept;

// Recursive rejection over one tree node's children (SpecInfer): child i, proposed from children_q[i], is accepted
// with min(1, p(x_i) / q_i(x_i)); otherwise p becomes norm(max(0, p - q_i)) and the next child is tested. Returns the
// accepted child's token (`accepted_child` = its index) or, after rejecting every child, a draw from the final
// residual (`accepted_child` = -1); either way the token is distributed as the target p. `uniform` draws in [0, 1).
int32_t VerifyTreeNodeChildren(std::span<const int32_t> target_ids, std::span<const float> target_probs,
                               std::span<const int32_t> child_tokens,
                               std::span<const TargetTokenSelection* const> children_q,
                               const std::function<float()>& uniform, int& accepted_child);

void SampleUbTreeProposal(const BlockDrafterLattice& lattice, int32_t anchor_token, size_t budget,
                          size_t supertree_width, float depth_bonus,
                          float temperature, int top_k, float top_p,
                          std::mt19937& rng,
                          std::vector<int32_t>& out_tokens,
                          std::vector<int32_t>& out_parent_ids,
                          std::vector<int32_t>& out_depths,
                          std::vector<TargetTokenSelection>& out_distributions,
                          float tree_temperature = 1.0f,
                          float tail_temperature = 1.0f);

// Each step's top-candidate probability (raw scores, temperature 1) along the lattice's greedy walk: the adaptive
// verify width's confidence signal for a sampled turn. It depends on the lattice alone, so a width chosen from it
// keeps speculative sampling exact; a width chosen from the sampled path would select drafts by their own values.
void BlockDrafterLatticeGreedyConfidence(const BlockDrafterLattice& lattice, size_t steps,
                                         std::vector<float>& confidence);

/**
 * @brief Hosts a DFlash 2 or DSpark block-drafter ONNX session.
 */
struct BlockDrafterModel : Model {
  BlockDrafterModel(std::unique_ptr<Config> config, OrtEnv& ort_env,
                    std::shared_ptr<CpuEmbedding> cpu_embedding = nullptr,
                    const std::function<void(OrtSessionOptions&)>& configure_session_options = {},
                    bool is_session_recreation = false);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const override;

  std::unique_ptr<OrtSession> session_;
  bool UsesAmdgpuKvCache() const;
  std::shared_ptr<CpuEmbedding> cpu_embedding_;
};

std::unique_ptr<Config> CreateBlockDrafterConfig(const Config& config);

ONNXTensorElementDataType ValidateBlockDrafterModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size);

/**
 * @brief Runs the configured block drafter (DFlash 2 / LiLiCorr / DSpark) for one engine step.
 *
 * Full-attention VMM KV cache paging and single-request packed decode views are delegated to
 * `DsparkVmmCachePool` and `DsparkPackedDecodeViews` in `dspark_drafter.{h,cpp}`.
 */
struct BlockDrafter {
  struct CacheDescription {
    enum class Layout { None,
                        Ring,
                        TargetSized };
    enum class PrefixReuse { None,
                             Snapshot,
                             TargetBlocks };
    Layout layout{Layout::None};
    PrefixReuse prefix_reuse{PrefixReuse::None};
    const char* unsupported_prefix_reason{};
  };

  static CacheDescription DescribeCache(const Config& config);

  struct Feed {
    Request* request{};
    std::shared_ptr<const BlockDrafterPrefixCheckpoint> prefix_checkpoint;
    std::span<const std::shared_ptr<Block>> target_blocks;
    size_t aux_row_begin{};
    size_t aux_row_count{};
    size_t first_position{};
    int32_t anchor_token{};
    bool draft_eligible{};
    bool wants_drafts{};
    bool wants_independent_sampling{};
    bool wants_lattice{};
    // Callers that verify adaptive-width proposals (AdaptiveDraftBuckets) opt in; others always receive the full
    // greedy path.
    bool adaptive_draft_width{};
    // The most tokens the caller verifies, or 0 for no limit. A drafter whose graph takes blocks of any length then computes
    // a short one and proposes fewer tokens than num_draft_tokens.
    size_t max_drafts{};
  };

  BlockDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size, size_t num_blocks,
               size_t max_requests, bool fixed_single_request = false);
  ~BlockDrafter();

  void InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> snapshot_cache);
  void SetElasticSessionKey(const void* session_key);
  void SetPaddedDecodeSteps(bool padded);
  void NoteDisabled() noexcept;
  void UseTargetBlockTables(size_t target_pool_blocks, const void* target_key = nullptr);
  bool UsesTargetBlockTables() const noexcept { return target_pool_blocks_ != 0; }
  void ShrinkTargetMappedPrefixIfIdle() noexcept;

  void SetPinnedBlockTableWidth(bool pinned) noexcept { pin_block_table_width_ = pinned; }

  // The layers of the target whose paged KV cache the drafter reads: its graph has the inputs target_key.<layer> and
  // target_value.<layer>, and target_past_sequence_lengths, target_cumulative_sequence_lengths, target_block_table and
  // target_attention_metadata, which describe one sequence per draft block.
  std::vector<int> TargetCacheLayers() const;
  // Must be called before the first step if TargetCacheLayers() is not empty. A block's rows are appended behind the
  // request's committed ones: into its last cache block, whose free rows the next verify step overwrites, and from there into
  // one of `scratch_blocks` (one per request of a step), which belong to no request. Feeds then need `target_blocks`.
  void UseTargetCache(std::vector<std::pair<std::string, OrtValue*>> tensors, std::vector<int32_t> scratch_blocks,
                      size_t max_block_table_columns);
  bool ReadsTargetCache() const noexcept { return !target_scratch_blocks_.empty(); }

  // Inputs that every step binds as they are, such as the KV cache of the target for layers that read it. The values stay at
  // their addresses and outlive the drafter. Call this before the first step.
  void SetExternalInputs(std::vector<std::pair<std::string, OrtValue*>> inputs) { external_inputs_ = std::move(inputs); }

  static size_t BytesPerBlock(const Config& config, size_t paged_block_size,
                              ONNXTensorElementDataType cache_type);
  static size_t PoolBlocks(const Config& config, size_t paged_block_size, size_t max_batch_size,
                           bool uses_amdgpu_kv_cache = false);
  static size_t PoolBytes(const Config& config, size_t paged_block_size, size_t pool_blocks,
                          ONNXTensorElementDataType cache_type);
  static size_t FullAttentionPoolBlocks(size_t target_blocks, size_t paged_block_size,
                                        size_t query_block_size, size_t max_batch_size);
  static size_t FullAttentionReservedBytes(size_t paged_block_size, size_t query_block_size,
                                           size_t max_batch_size, size_t bytes_per_block);
  static size_t EmbeddingReservedBytes(size_t max_batch_size, size_t query_block_size,
                                       size_t hidden_size, ONNXTensorElementDataType type);

  size_t NumDraftTokens() const {
    return config_.tree_budget > 0 ? static_cast<size_t>(config_.tree_budget)
                                   : static_cast<size_t>(config_.num_draft_tokens);
  }
  size_t AuxHiddenSize() const { return aux_hidden_size_; }
  ONNXTensorElementDataType AuxType() const { return aux_type_; }
  void SetFreshStagingMirrors(bool fresh) noexcept { staging_.SetFreshMirrorPerUpload(fresh); }
  size_t AdmissionMisses() const { return admission_misses_; }
  size_t ContextWindow() const noexcept { return context_window_; }
  // Window from which a new or released request may join at a non-zero position; 0 when every
  // request must ingest its context from position 0 (full-attention and DSpark drafters).
  size_t RejoinContextWindow() const noexcept {
    // A full-attention UBTree drafter needs the whole context; a windowed one (a DFlash 2 backbone) rejoins from its
    // window.
    return (config_.is_dspark || (config_.is_ubtree && config_.sliding_window <= 0)) ? 0 : context_window_;
  }

  static size_t PrefixCheckpointBytes(const Config& config, size_t paged_block_size,
                                      ONNXTensorElementDataType cache_type,
                                      bool uses_amdgpu_kv_cache = false);
  bool CanCapturePrefix(const Request* request, size_t token_count) const;
  std::shared_ptr<const BlockDrafterPrefixCheckpoint> CapturePrefix(
      const Request* request, size_t token_count,
      std::shared_ptr<const PagedWindowPrefixCheckpoint> target_window = {});

  bool Propose(Tensor& aux_hidden_states, std::span<const Feed> feeds,
               std::vector<std::vector<int32_t>>& drafts,
               std::vector<std::vector<TargetTokenSelection>>* draft_distributions = nullptr,
               std::vector<BlockDrafterLattice>* lattices = nullptr,
               bool device_selection = false);
  const Tensor& CandidateIds() const {
    return (!fixed_single_request_ && step_tensors_.last_used_packed_outputs)
               ? *step_tensors_.packed_views.fixed_candidate_ids
               : *step_tensors_.candidate_ids;
  }
  const Tensor& Scores() const {
    return (!fixed_single_request_ && step_tensors_.last_used_packed_outputs)
               ? *step_tensors_.packed_views.fixed_scores
               : *step_tensors_.scores;
  }

  int LastGraphAnnotationId() const noexcept { return last_graph_annotation_id_; }
  size_t CapturedGraphCount() const noexcept { return graph_ids_.size(); }

  struct AdaptiveProposal {
    size_t context_length{};  // Processed tokens plus the anchor, excluding draft tokens.
    size_t draft_width{};
  };
  AdaptiveProposal LastAdaptiveProposal(const Request* request) const noexcept;
  bool LastRunWasGraphWarmup() const noexcept { return last_run_was_graph_warmup_; }
  void RecordDsparkVerifyStepLatency(size_t verify_tokens, float step_ms) noexcept;
  void RecordDflash2VerifyStepLatency(size_t verify_tokens, float step_ms, size_t verify_context_length,
                                      size_t next_context_length, bool graph_warmup) noexcept;
  // Draft widths an adaptive proposal is cut to, so the target's CUDA graphs stay bounded to three verify widths:
  // {2, 4, 7} for 7-draft blocks and {3, 7, 15} for 15-draft blocks (verify rows 4 / 8 / 16: rows up to 8 run the
  // projections' cheaper single-n8-tile path). Empty for other block geometries.
  static std::span<const size_t> AdaptiveDraftBuckets(size_t num_draft_tokens) noexcept;
  // Greedy turns adapt 7- and 15-draft blocks; sampled turns of a lattice proposal adapt 15-draft blocks.
  static bool IsAdaptiveDraftEnabled(const Config::Model::Dflash2& config, size_t request_count,
                                     bool greedy, size_t max_draft_tokens) noexcept;
  // Proposals run inside the Engine's catch-all step handlers, so they only record that the
  // ORTGENAI_DFLASH2_ADAPTIVE_GAMMA override could not be read. The owning Engine takes the
  // observation and logs it with LogUnreadableGammaWarning() after the step.
  bool TakeUnreadableGammaObservation() noexcept { return std::exchange(gamma_unreadable_observed_, false); }
  // Logs the unreadable-override warning at most once per process.
  static void LogUnreadableGammaWarning();
  static size_t SelectAdaptiveDraftWidth(std::span<const float> step_conf, bool is_dspark,
                                         const std::array<float, 3>& cost_ratio,
                                         size_t context_length, float dflash2_gamma_override = 0.0f,
                                         std::span<const size_t> buckets = {}) noexcept;
  // The bucket width with the best expected tokens per unit of measured (or prior) step cost for these per-step
  // confidences of the request's proposal, recorded for LastAdaptiveProposal. `sampled` selects the sampled-turn
  // calibration.
  size_t SelectAdaptiveDraftWidth(const Request* request, std::span<const float> step_conf, bool sampled);

  void Release(const Request* request);
  // Forgets every request and resets the cache. Throws if the cache could not be returned to a known
  // state, after which the drafter refuses further proposals.
  void ReleaseAll();
  bool CacheUsable() const noexcept { return cache_usable_; }

 private:
  friend struct test::BlockDrafterTestAccess;
  bool fixed_single_request_{};
  bool fixed_padding_enabled_{};
  // Steps without drafts skip the query block (Config::Model::Dflash2::context_only_steps).
  bool context_only_steps_{};
  bool cache_usable_{true};
  bool gamma_unreadable_observed_{};
  bool pad_decode_steps_{};
  struct RequestState {
    std::vector<int32_t> blocks;
    std::vector<int32_t> spill_blocks;
    size_t cached_positions{};
    size_t context_start{};
    AdaptiveProposal adaptive_proposal;
  };

  bool HasContext(const RequestState& state, size_t end_position) const noexcept;
  bool Admit(const Feed& feed);
  bool RestorePrefix(const Feed& feed);
  std::shared_ptr<PrefixSnapshotCache> prefix_snapshot_cache_;
  void EnsureBlocks(RequestState& state, size_t positions,
                    std::span<const std::shared_ptr<Block>> target_blocks = {});
  void AllocateCache();
  void EnsureVmmBlocksMapped(size_t end_block);
  Tensor& StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                     ONNXTensorElementDataType type, const std::vector<int64_t>& shape);
  void Upload(std::unique_ptr<Tensor>& slot, const std::vector<int64_t>& shape, std::span<const int32_t> values);
  void FillTargetBlockTable(std::span<const Feed> feeds, std::span<const size_t> block_feed_indices, size_t block_rows,
                            size_t columns, std::vector<int32_t>& table) const;
  DeviceSpan<uint8_t> Staging(Tensor& tensor);
  void ReleaseCapturedGraphs() noexcept;

  std::shared_ptr<BlockDrafterModel> model_;
  const Config::Model::Dflash2& config_;
  size_t paged_block_size_{};
  size_t num_blocks_{};
  size_t context_window_{};
  bool has_q_row_map_{true};
  bool any_block_rows_{};  // the graph takes draft blocks of any length, as input_ids of rank 2
  size_t ring_blocks_{};
  size_t max_requests_{};
  size_t query_spill_blocks_{};
  size_t target_pool_blocks_{};
  std::shared_ptr<const void> target_generation_;
  size_t aux_hidden_size_{};
  ONNXTensorElementDataType aux_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  ONNXTensorElementDataType cache_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};

  DsparkVmmCachePool vmm_pool_;
  std::vector<std::unique_ptr<Tensor>> caches_;
  std::vector<std::string> cache_input_names_, cache_output_names_;

  struct StepTensors {
    std::unique_ptr<Tensor> packed_aux;
    std::unique_ptr<Tensor> input_ids;
    std::unique_ptr<Tensor> embeddings;
    CpuEmbedding::Workspace embedding_workspace;
    std::unique_ptr<Tensor> q_row_map;
    std::unique_ptr<Tensor> qkv_row_map;
    std::unique_ptr<Tensor> block_row_index;
    std::unique_ptr<Tensor> anchor_row_index;
    std::unique_ptr<Tensor> cumulative_sequence_lengths;
    std::unique_ptr<Tensor> past_sequence_lengths;
    std::unique_ptr<Tensor> block_table;
    std::unique_ptr<Tensor> attention_metadata;
    std::unique_ptr<Tensor> target_cumulative_sequence_lengths;
    std::unique_ptr<Tensor> target_past_sequence_lengths;
    std::unique_ptr<Tensor> target_block_table;
    std::unique_ptr<Tensor> target_attention_metadata;
    std::vector<int32_t> last_target_block_table;
    size_t last_target_block_table_columns{};
    size_t last_target_block_table_generation{};
    std::unique_ptr<Tensor> candidate_ids;
    std::unique_ptr<Tensor> scores;
    DsparkPackedDecodeViews packed_views;
    bool last_used_packed_outputs{false};
    std::unique_ptr<OrtIoBinding> fixed_binding;
    size_t fixed_binding_generation{};
    size_t fixed_binding_block_cols{};
    std::vector<int32_t> last_block_table_ring;
    std::vector<std::vector<int32_t>> last_block_table_rings;
    size_t last_block_table_columns{};
  } step_tensors_;

  size_t max_block_table_columns_{};
  bool graph_capture_enabled_{};
  bool pin_block_table_width_{false};
  int last_graph_annotation_id_{-1};
  bool last_run_was_graph_warmup_{};
  GraphAnnotationIds graph_ids_;
  size_t buffer_generation_{};
  std::vector<std::pair<std::string, OrtValue*>> external_inputs_;
  std::vector<int32_t> target_scratch_blocks_;
  size_t max_target_block_table_columns_{};
  std::vector<int32_t> free_blocks_;
  std::unordered_map<const Request*, RequestState> requests_;
  size_t admission_misses_{};

  BlockDrafterHostStaging staging_;
  std::unique_ptr<OrtRunOptions> run_options_;
  // DFlash2 separates contexts; DSpark keeps its original shared costs and per-width warmup.
  std::array<std::array<float, 3>, 2> adaptive_verify_ema_ms_{};
  std::array<uint8_t, 3> dspark_verify_warmup_{};
  // Relative step cost of each AdaptiveDraftBuckets width, used until the width is measured.
  std::array<float, 3> AdaptiveCostPriors() const noexcept;
  std::array<float, 3> AdaptiveVerifyCosts(size_t context_length) const noexcept;
};

// DSpark block-drafter type aliases over the shared BlockDrafter runtime.
using DsparkDrafter = BlockDrafter;
using DsparkModel = BlockDrafterModel;
using DsparkLattice = BlockDrafterLattice;
using DsparkPrefixCheckpoint = BlockDrafterPrefixCheckpoint;

}  // namespace Generators
