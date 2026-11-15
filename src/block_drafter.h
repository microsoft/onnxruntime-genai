// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "dflash2_staging.h"
#include "decoding/speculative_sampling.h"
#include "engine/graph_annotation_ids.h"
#include "engine/paged-prefix-checkpoint.h"
#include "engine/prefix_snapshot_cache.h"
#include "models/cpu_embedding.h"
#include "models/model.h"

namespace Generators {

struct Request;
struct Block;

struct Dflash2PrefixCheckpoint : PrefixSnapshotCache::Entry {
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
using BlockDrafterPrefixCheckpoint = Dflash2PrefixCheckpoint;

size_t Dflash2DraftWidth(size_t capability_limit, size_t configured_limit,
                         size_t sequence_length_after_step, size_t sequence_limit,
                         size_t remaining_turn_tokens_after_step);

size_t Dflash2GraphBlockTableColumnLimit(size_t context_length, size_t paged_block_size,
                                         size_t query_block_size);

bool Dflash2GraphCaptureAllowed(bool enabled, bool uniform_ingest,
                                size_t max_blocks, size_t max_columns) noexcept;

bool Dflash2PinsBlockTableWidth(bool capture_enabled, bool windowed, bool pinned_policy,
                                bool device_selection) noexcept;

bool Dflash2CapturesPinnedStep(bool drafts_wanted, size_t num_ctx_rows, size_t block_size,
                               size_t served, bool device_selection) noexcept;

Tensor& Dflash2StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                          ONNXTensorElementDataType type, const std::vector<int64_t>& shape,
                          bool* reallocated = nullptr,
                          std::unique_ptr<Tensor>* displaced = nullptr);

bool Dflash2CanJoin(bool draft_eligible, size_t first_position, size_t context_window = 0) noexcept;

TargetTokenSelection Dflash2IndependentDraftDistribution(
    const int32_t* candidate_ids, const float* logits, size_t top_k,
    float temperature, float top_p, float min_p);

// One request's drafted lattice: `top_k` candidates per step and, per step, a [top_k, top_k] edge
// matrix whose row i scores this step's candidates given the previous step's candidate i.
struct BlockDrafterLattice {
  size_t top_k{};
  std::vector<int32_t> candidate_ids;  // [steps, top_k]
  std::vector<float> scores;           // [steps, top_k, top_k]

  size_t Steps() const noexcept { return top_k == 0 ? 0 : candidate_ids.size() / top_k; }
};
using Dflash2Lattice = BlockDrafterLattice;

void Dflash2SampleLatticePath(const BlockDrafterLattice& lattice, size_t steps, float temperature,
                              int top_k, float top_p, std::mt19937& rng,
                              std::vector<int32_t>& tokens,
                              std::vector<TargetTokenSelection>& distributions);

/**
 * @brief Hosts a block-drafter ONNX session (DFlash 2 or DSpark).
 *
 * The drafter graph is not decoder-shaped, so this borrows Model only for its session options,
 * shared initializers, and device interfaces. It never produces a State.
 */
struct BlockDrafterModel : Model {
  BlockDrafterModel(std::unique_ptr<Config> config, OrtEnv& ort_env,
                    std::shared_ptr<CpuEmbedding> cpu_embedding = nullptr,
                    const std::function<void(OrtSessionOptions&)>& configure_session_options = {},
                    bool is_session_recreation = false);

  std::unique_ptr<State> CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const override;

  std::unique_ptr<OrtSession> session_;
  std::shared_ptr<CpuEmbedding> cpu_embedding_;
};
using Dflash2Model = BlockDrafterModel;

// Decoder-shaped view of the configured block drafter so Model's session-option and
// shared-initializer plumbing applies unchanged.
std::unique_ptr<Config> CreateBlockDrafterConfig(const Config& config);
inline std::unique_ptr<Config> CreateDflash2Config(const Config& config) {
  return CreateBlockDrafterConfig(config);
}

// Validates the target/drafter tensor contract and returns the shared cache element type.
ONNXTensorElementDataType ValidateBlockDrafterModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size);
inline ONNXTensorElementDataType ValidateDflash2ModelCompatibility(
    const Config& config,
    const ModelStateMetadata& target_metadata,
    const ModelStateMetadata& drafter_metadata,
    size_t paged_block_size) {
  return ValidateBlockDrafterModelCompatibility(
      config, target_metadata, drafter_metadata, paged_block_size);
}

/**
 * @brief Abstract base class for Engine-hosted block drafters (DFlash 2, DSpark).
 *
 * Each step ingests the target decoder's committed auxiliary hidden states into the drafter's
 * paged/ring K/V cache, attends a block of `block_size` query rows over that cache, and produces a
 * `[batch, num_draft_tokens, top_k, top_k]` candidate lattice walked greedily or sampled by Engine.
 * Concrete subclasses (`Dflash2Drafter`, `DSparkDrafter`) specify their block-row
 * geometry, sliding-window constraints, and prefix-join semantics.
 */
class BlockDrafter {
 public:
  using Kind = Config::Model::BlockDrafterKind;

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
    std::shared_ptr<const Dflash2PrefixCheckpoint> prefix_checkpoint;
    std::span<const std::shared_ptr<Block>> target_blocks;
    size_t aux_row_begin{};
    size_t aux_row_count{};
    size_t first_position{};
    int32_t anchor_token{};
    bool draft_eligible{};
    bool wants_drafts{};
    bool wants_independent_sampling{};
    bool wants_lattice{};
  };

  virtual ~BlockDrafter();

  virtual Kind DrafterKind() const noexcept = 0;
  virtual std::string_view DisplayName() const noexcept = 0;
  virtual std::string_view ConfigSection() const noexcept = 0;
  virtual int ExpectedDraftTokens(int block_size) const noexcept = 0;
  virtual bool UsesContextWindowForJoin() const noexcept = 0;

  void InitializeSnapshotCache(std::shared_ptr<PrefixSnapshotCache> snapshot_cache);
  void UseTargetBlockTables(size_t target_pool_blocks);
  bool UsesTargetBlockTables() const noexcept { return target_pool_blocks_ != 0; }

  void SetPinnedBlockTableWidth(bool pinned) noexcept { pin_block_table_width_ = pinned; }

  static size_t BytesPerBlock(const Config& config, size_t paged_block_size,
                              ONNXTensorElementDataType cache_type);
  static size_t PoolBlocks(const Config& config, size_t paged_block_size, size_t max_batch_size);
  static size_t PoolBytes(const Config& config, size_t paged_block_size, size_t pool_blocks,
                          ONNXTensorElementDataType cache_type);
  static size_t FullAttentionPoolBlocks(size_t target_blocks, size_t paged_block_size,
                                        size_t query_block_size, size_t max_batch_size);
  static size_t FullAttentionReservedBytes(size_t paged_block_size, size_t query_block_size,
                                           size_t max_batch_size, size_t bytes_per_block);
  static size_t EmbeddingReservedBytes(size_t max_batch_size, size_t query_block_size,
                                       size_t hidden_size, ONNXTensorElementDataType type);
  static size_t PrefixCheckpointBytes(const Config& config, size_t paged_block_size,
                                      ONNXTensorElementDataType cache_type);

  size_t NumDraftTokens() const noexcept { return static_cast<size_t>(config_.num_draft_tokens); }
  size_t AuxHiddenSize() const noexcept { return aux_hidden_size_; }
  ONNXTensorElementDataType AuxType() const noexcept { return aux_type_; }
  void SetFreshStagingMirrors(bool fresh) noexcept { staging_.SetFreshMirrorPerUpload(fresh); }
  size_t AdmissionMisses() const noexcept { return admission_misses_; }
  size_t ContextWindow() const noexcept { return context_window_; }

  bool CanCapturePrefix(const Request* request, size_t token_count) const;
  std::shared_ptr<const Dflash2PrefixCheckpoint> CapturePrefix(
      const Request* request, size_t token_count,
      std::shared_ptr<const PagedWindowPrefixCheckpoint> target_window = {});

  bool Propose(Tensor& aux_hidden_states, std::span<const Feed> feeds,
               std::vector<std::vector<int32_t>>& drafts,
               std::vector<std::vector<TargetTokenSelection>>* draft_distributions = nullptr,
               std::vector<BlockDrafterLattice>* lattices = nullptr,
               bool device_selection = false);

  const Tensor& CandidateIds() const { return *step_tensors_.candidate_ids; }
  const Tensor& Scores() const { return *step_tensors_.scores; }

  void Release(const Request* request);
  void ReleaseAll();

 protected:
  BlockDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size, size_t num_blocks,
               size_t max_requests, bool fixed_single_request);

 private:
  bool fixed_single_request_{};
  bool fixed_padding_enabled_{};
  struct RequestState {
    std::vector<int32_t> blocks;
    std::vector<int32_t> spill_blocks;
    size_t cached_positions{};
    size_t context_start{};
  };

  bool HasContext(const RequestState& state, size_t end_position) const noexcept;
  bool Admit(const Feed& feed);
  bool RestorePrefix(const Feed& feed);
  std::shared_ptr<PrefixSnapshotCache> prefix_snapshot_cache_;
  void EnsureBlocks(RequestState& state, size_t positions,
                    std::span<const std::shared_ptr<Block>> target_blocks = {});
  void AllocateCache();
  Tensor& StepTensor(std::unique_ptr<Tensor>& slot, DeviceInterface* device,
                     ONNXTensorElementDataType type, const std::vector<int64_t>& shape);
  DeviceSpan<uint8_t> Staging(Tensor& tensor);
  void ReleaseCapturedGraphs() noexcept;

  std::shared_ptr<BlockDrafterModel> model_;
  const Config::Model::BlockDrafter& config_;
  size_t paged_block_size_{};
  size_t num_blocks_{};
  size_t context_window_{};
  bool has_q_row_map_{true};
  size_t ring_blocks_{};
  size_t max_requests_{};
  size_t query_spill_blocks_{};
  size_t target_pool_blocks_{};
  std::shared_ptr<const void> target_generation_;
  size_t aux_hidden_size_{};
  ONNXTensorElementDataType aux_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  ONNXTensorElementDataType cache_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};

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
    std::unique_ptr<Tensor> candidate_ids;
    std::unique_ptr<Tensor> scores;
    DeviceSpan<int32_t> fixed_inputs_span;
    std::unique_ptr<Tensor> fixed_input_ids;
    std::unique_ptr<Tensor> fixed_block_row_index;
    std::unique_ptr<Tensor> fixed_anchor_row_index;
    std::unique_ptr<Tensor> fixed_cumulative_sequence_lengths;
    std::unique_ptr<Tensor> fixed_past_sequence_lengths;
    std::unique_ptr<Tensor> fixed_q_row_map;
    std::unique_ptr<Tensor> fixed_qkv_row_map;
    DeviceSpan<uint32_t> fixed_outputs_span;
    std::vector<uint8_t> cached_mask_embedding;
    std::vector<uint8_t> anchor_embedding_scratch;
    std::vector<int64_t> anchor_id_scratch;
    std::vector<std::vector<int32_t>> last_block_table_rings;
    size_t last_block_table_columns{};
  } step_tensors_;

  size_t max_block_table_columns_{};
  bool graph_capture_enabled_{};
  bool pin_block_table_width_{false};
  GraphAnnotationIds graph_ids_;
  size_t buffer_generation_{};
  std::vector<int32_t> free_blocks_;
  std::unordered_map<const Request*, RequestState> requests_;
  size_t admission_misses_{};

  Dflash2HostStaging staging_;
  std::unique_ptr<OrtRunOptions> run_options_;
};

/** @brief Concrete block drafter for DFlash 2 (`model.dflash2`). */
class Dflash2Drafter final : public BlockDrafter {
 public:
  Dflash2Drafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                 size_t num_blocks, size_t max_requests, bool fixed_single_request = false);

  Kind DrafterKind() const noexcept override { return Kind::Dflash2; }
  std::string_view DisplayName() const noexcept override { return "DFlash 2"; }
  std::string_view ConfigSection() const noexcept override { return "dflash2"; }
  int ExpectedDraftTokens(int block_size) const noexcept override { return block_size - 1; }
  bool UsesContextWindowForJoin() const noexcept override { return true; }
};

/** @brief Concrete block drafter for DSpark (`model.dspark`). */
class DSparkDrafter final : public BlockDrafter {
 public:
  DSparkDrafter(std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size,
                size_t num_blocks, size_t max_requests, bool fixed_single_request = false);

  Kind DrafterKind() const noexcept override { return Kind::DSpark; }
  std::string_view DisplayName() const noexcept override { return "DSpark"; }
  std::string_view ConfigSection() const noexcept override { return "dspark"; }
  int ExpectedDraftTokens(int block_size) const noexcept override { return block_size; }
  bool UsesContextWindowForJoin() const noexcept override { return false; }
};

/** @brief Instantiates the concrete `BlockDrafter` subclass matching `model->config_->model.dflash2.kind`. */
std::unique_ptr<BlockDrafter> CreateBlockDrafter(
    std::shared_ptr<BlockDrafterModel> model, size_t paged_block_size, size_t num_blocks,
    size_t max_requests, bool fixed_single_request = false);

}  // namespace Generators
