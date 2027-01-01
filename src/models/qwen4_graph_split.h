// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dynamic VRAM-proportional two-GPU layer partitioner and wire-format ONNX graph splitter for Qwen3.8-Flash-Next
// (`model.type = "qwen4_graph"`). Partitions a unified `model.onnx` / `model_int8kv.onnx` into Stage 0
// (`layers 0 .. split_layer - 1`) and Stage 1 (`layers split_layer .. num_layers - 1` + head + SpeculativePrefixCommit)
// either in memory or as two `.onnx` files on disk before session creation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../span.h"

namespace Generators {

struct Qwen4GpuDeviceSpec {
  int device_id{0};
  uint64_t free_vram_bytes{0};
  uint64_t total_vram_bytes{0};
  int sm_count{0};
  int clock_khz{1800000};
  int compute_major{8};
  int compute_minor{0};
  std::string name;
};

struct Qwen4BridgeTensorSpec {
  std::string name;
  int32_t elem_type{16};       // ONNX TensorProto::DataType (16 = BFLOAT16, 6 = INT32, 1 = FLOAT)
  bool sequence_scaled{true};  // true: [batch, sequence_length, last_dim]; false: [last_dim]
  int64_t last_dim{2560};

  size_t ElementBytes() const noexcept;
  std::vector<int64_t> ShapeFor(int batch, int64_t seq_len) const;
  size_t BytesFor(int batch, int64_t seq_len) const noexcept;
};

struct Qwen4ModelLayerFootprint {
  int num_layers{0};
  int hidden_size{2560};
  int num_branches{4};
  std::vector<uint64_t> dense_weight_bytes;  // per layer [0 .. num_layers-1]
  std::vector<uint64_t> moe_expert_bytes;    // total MoE expert weight bytes per layer
  std::vector<uint64_t> moe_base_bytes;      // mandatory GPU lookup/base bytes per layer
  std::vector<int32_t> moe_num_experts;      // experts per layer (e.g. 256)
  std::vector<uint64_t> kv_state_bytes;      // KV + index_key + recurrent/conv bank bytes per layer
  uint64_t pre_layer_dense_bytes{0};         // embed_tokens if inside graph
  uint64_t post_layer_dense_bytes{0};        // final norm + lm_head
  int num_qmoe_nodes{0};
  int num_moe_packed_nodes{0};

  bool HasOnlyQMoE() const noexcept { return num_qmoe_nodes > 0 && num_moe_packed_nodes == 0; }
  uint64_t KvStateBytes() const noexcept {
    uint64_t total = 0;
    for (uint64_t bytes : kv_state_bytes) total += bytes;
    return total;
  }
  // What a KV cache of `capacity` positions still needs when `mapped` of them have memory. A graph can declare a fixed
  // capacity, so this is a share of its state and not the difference to the footprint of a shorter one. The recurrent
  // states count too, which makes it a little too large.
  uint64_t ElasticKvGrowthBytes(int capacity, int mapped) const noexcept {
    if (capacity <= mapped) return 0;
    return KvStateBytes() / static_cast<uint64_t>(capacity) * static_cast<uint64_t>(capacity - mapped);
  }
};

struct Qwen4DualGpuSplitPlan {
  int stage0_device_id{0};
  int stage1_device_id{0};
  int split_layer{24};
  int num_layers{48};
  uint64_t stage0_non_moe_bytes{0};
  uint64_t stage1_non_moe_bytes{0};
  uint64_t stage0_device_expert_bytes{0};
  uint64_t stage1_device_expert_bytes{0};
  uint64_t stage0_reserve_device_bytes{0};
  uint64_t stage1_reserve_device_bytes{0};
  uint64_t stage0_working_bytes{0};
  uint64_t stage1_working_bytes{0};
  int64_t estimated_stage0_slots{0};
  int64_t estimated_stage1_slots{0};
  double estimated_held_mass{0.0};
};

struct Qwen4SplitOnnxModels {
  int split_layer{0};
  int num_layers{0};
  std::vector<std::byte> stage0_model_bytes;
  std::vector<std::byte> stage1_model_bytes;
  std::vector<Qwen4BridgeTensorSpec> bridge_tensors;
  std::unordered_set<std::string> stage0_initializers;
  std::unordered_set<std::string> stage1_initializers;
};

// Parses a pipeline device specification ("1,0", "0,1", or "auto"). Returns std::nullopt when empty or single-GPU.
// For "auto", chooses the higher-VRAM / higher-bandwidth GPU as stage 1 (hosts lm_head + dflash2 + upper layers) and
// the other Ampere+ GPU as stage 0 (hosts lower layers).
std::optional<std::pair<int, int>> ResolveQwen4PipelineDevices(
    const std::string& spec,
    const std::vector<Qwen4GpuDeviceSpec>& visible_devices);

inline constexpr size_t kQwen4MaxParallelDevices = 8;

// Parses a parallel co-execution device specification ("0,1", "0,1,2,3", ..., up to 8 GPUs, or "auto"). Returns an
// empty vector when empty or single-GPU ("off", "none", "single"). For "auto", selects up to 8 Ampere+ GPUs (>= 6 GiB)
// ordered by descending VRAM and SM throughput: `[0]` is `primary_device_id` (backbone + lm_head + dflash2 + Tier-0
// MoE) and `[1..N-1]` are `peer_device_ids` (co-executing disjoint Tier-1..N MoE + parallel prefill waves).
std::vector<int> ResolveQwen4ParallelDevices(
    const std::string& spec,
    const std::vector<Qwen4GpuDeviceSpec>& visible_devices);

// The multi-GPU layout of a qwen4_graph model: a Stage 0 pipeline (Stage 0, Stage 1) or a parallel device list
// (primary first), at most one of them.
struct Qwen4MultiGpuLayout {
  std::optional<std::pair<int, int>> pipeline;
  std::vector<int> parallel;  // empty or 2..8 devices
};

// Resolves the pipeline / parallel specifications (the environment overrides or the package values) over `visible_devices`
// and stores the result in `pipeline_devices` / `parallel_devices` as explicit device lists ("d0,d1", "d0,d1[,...]"), or
// empty for an inactive specification ("", "off", an "auto" that finds fewer than two eligible GPUs). Every later consumer
// of those fields (the KV cache policy, the session creation, the runtime profiles) then sees the layout that runs. Throws
// std::invalid_argument when both resolve to a layout.
Qwen4MultiGpuLayout StoreResolvedQwen4MultiGpuLayout(const std::string& pipeline_spec, const std::string& parallel_spec,
                                                     const std::vector<Qwen4GpuDeviceSpec>& visible_devices,
                                                     std::string& pipeline_devices, std::string& parallel_devices);

// The layout StoreResolvedQwen4MultiGpuLayout stored. It reads the explicit lists only: it never resolves "auto" against
// the GPUs or rereads the environment, so it cannot disagree with the preflight.
Qwen4MultiGpuLayout ReadResolvedQwen4MultiGpuLayout(const std::string& pipeline_devices,
                                                    const std::string& parallel_devices);

// Parses an explicit split-layer override string (e.g. from ORT_QWEN4_SPLIT_LAYER): "", "0", or "auto" -> 0;
// positive integers -> split_layer; negative or malformed strings throw std::invalid_argument.
int ParseQwen4SplitLayerOverride(std::string_view raw);

// Inspects the ONNX graph's per-layer dense weights, MoE expert weights, and KV/GDN state footprint without reading
// external weight payloads from disk. Optional `external_tensor_bytes` supplies external byte sizes (e.g. GGUF tensors)
// for initializers whose byte size is not stored in `TensorProto.external_data`.
Qwen4ModelLayerFootprint InspectQwen4OnnxLayerFootprint(
    std::span<const std::byte> model_bytes,
    int kv_capacity,
    int max_batch = 1,
    int num_banks = 2,
    const std::unordered_map<std::string, uint64_t>* external_tensor_bytes = nullptr);

Qwen4ModelLayerFootprint InspectQwen4OnnxLayerFootprintFile(
    const std::filesystem::path& model_file,
    int kv_capacity,
    int max_batch = 1,
    int num_banks = 2,
    const std::unordered_map<std::string, uint64_t>* external_tensor_bytes = nullptr);

// Dynamically selects `split_layer` (or honors `explicit_split_layer > 0`) and sizes per-stage MoE offload VRAM budgets
// from each GPU's live VRAM, per-layer dense/KV footprints, and optional STRP `expert-profile.bin` popularity ranking.
Qwen4DualGpuSplitPlan PlanQwen4DualGpuSplit(
    const Qwen4GpuDeviceSpec& stage0_gpu,
    const Qwen4GpuDeviceSpec& stage1_gpu,
    const Qwen4ModelLayerFootprint& footprint,
    bool has_dflash,
    int prefill_chunk,
    const std::filesystem::path& popularity_file = {},
    int explicit_split_layer = 0,
    uint64_t stage1_already_allocated_dense_bytes = 0);

// Partitions `model_bytes` at `split_layer` into two valid self-contained ONNX `ModelProto` byte buffers (`stage0` for
// layers `0 .. split_layer - 1`, `stage1` for layers `split_layer .. num_layers - 1` + post-layer head/fold ops).
Qwen4SplitOnnxModels SplitQwen4OnnxModel(
    std::span<const std::byte> model_bytes,
    int split_layer,
    int hidden_size = 2560,
    int num_branches = 4);

Qwen4SplitOnnxModels SplitQwen4OnnxModelFile(
    const std::filesystem::path& model_file,
    int split_layer,
    int hidden_size = 2560,
    int num_branches = 4);

// The directory ORT_QWEN4_SPLIT_MODEL_DIR (`env_value`) names for the diagnostic dump of the partitioned Stage 0 / Stage 1
// models, or an empty path when it is unset or empty. Dumping is a host-side opt-in only (no genai_config.json key selects
// it), and the path must be absolute so it never resolves into the model package; throws std::invalid_argument otherwise.
std::filesystem::path ResolveQwen4SplitModelDumpDir(std::string_view env_value);

// The folder the split Stage 0 / Stage 1 sessions resolve external initializers from: the selected graph's own
// directory, so a nested decoder such as `decoder/model.onnx` finds the data its locations are relative to.
std::filesystem::path Qwen4SplitExternalInitializersFolder(const std::filesystem::path& package_root,
                                                           const std::string& target_filename);

// Writes `model_stage0.onnx`, `model_stage1.onnx`, and `split_manifest.json` into `output_dir` (created when missing),
// validating I/O completion so partial artifacts are never left silently on disk. Throws std::runtime_error, before writing
// anything, when any of the three files already exists: a diagnostic dump never overwrites files.
void WriteQwen4SplitModelsToDirectory(
    const Qwen4SplitOnnxModels& split_models,
    const Qwen4DualGpuSplitPlan& plan,
    const std::filesystem::path& output_dir,
    std::string_view source_model_name = {});

}  // namespace Generators
