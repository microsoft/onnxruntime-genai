// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Qwen3.8-Flash-Next NVFP4: CUDA-graph decode stack + MTP(1) self-speculative loop (model.type "qwen4_graph").
//
// Qwen4GraphModel owns the ORT sessions (target and MTP head) and the CUDA data plane; Qwen4GraphEngine owns every
// device-side object built on them (recurrent bank ring, in-place KV store, control block, PLE table, IO bindings of the
// captured graphs) and implements Qwen4DecodeDevice, the interface the Engine executor drives
// (src/engine/qwen4_graph_executor.h). The model is served by the Engine API only; there is no Generator state.
#pragma once
#include "engine/native-device-memory-budget.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "engine/backend_capabilities.h"
#include "engine/prefix_snapshot_cache.h"
#include "state-checkpoint.h"
#include "model.h"
#include "../dflash2_drafter.h"
#include "qwen4_decode_device.h"
#include "qwen4_dflash_prompt.h"
#include "qwen4_dspine2_drafter.h"
#include "qwen4_graph_plane.h"
#include "qwen4_graph_split.h"
#include "qwen4_ort_env.h"
#include "span.h"

namespace Generators {

struct Qwen4GraphModel;

std::shared_ptr<PrefixSnapshotCache> CreateQwen4PrefixSnapshotCache(const Config& config);

bool Qwen4PrefixCheckpointEligible(bool dflash, const std::optional<Qwen4DflashPromptFeatures::Chunk>& saved,
                                   size_t context_window);
bool ShouldCaptureQwen4Prefix(size_t remaining, size_t chunk_tokens, bool dflash,
                              const std::optional<Qwen4DflashPromptFeatures::Chunk>& saved, size_t context_window);

// A fixed-address device tensor plus the OrtValue that names it in IO bindings.
struct DevTensor {
  uint8_t* ptr{};
  std::vector<int64_t> shape;
  ONNXTensorElementDataType type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  StateCheckpointLayout checkpoint_layout;
  PlaneVmmTensor vmm;
  std::unique_ptr<OrtValue> value;
  size_t Bytes() const;
};

using Qwen4OrtSetElasticReclaimFn = uint64_t (*)(int device_id, uint64_t reclaim_bytes);

// Device copy of every initializer that several sessions of the stack have in common (decode/fold, head, dense prefill,
// head KV prefill): loaded once from the files of a text manifest (weights_pool.txt, written by the package builders in
// tools/qwen4_graph/, e.g. build_package_engine_v12b.py), handed to each session through AddInitializer (ORT uses a
// user supplied initializer in place when it is on the session's device).
struct Qwen4WeightPool {
  Qwen4WeightPool(Qwen4Plane& plane, const std::filesystem::path& manifest_path, const std::filesystem::path& root,
                  const OrtMemoryInfo& memory_info, int threads = 8, bool host_map_embed = false);
  ~Qwen4WeightPool();
  Qwen4WeightPool(const Qwen4WeightPool&) = delete;
  Qwen4WeightPool& operator=(const Qwen4WeightPool&) = delete;

  // Adds the shared initializers of one session label ("target", "head_r2", "dense", "head_kv", ...) to its options.
  size_t AddTo(OrtSessionOptions& options, const std::string& label) const;
  // Whether some session takes the initializer `name` from the pool instead of its graph.
  bool Supplies(const std::string& name) const;
  size_t bytes{};
  size_t cpu_bytes{};
  size_t host_mapped_bytes{};
  double seconds{};

 private:
  void Cleanup() noexcept;
  struct Entry {
    int dtype{};
    uint64_t offset{};
    uint64_t length{};
    std::vector<int64_t> shape;
    std::filesystem::path file;
    std::string placement{"device"};
    bool host_mapped{false};
    bool auto_host_mapped{false};
    // The entry's whole page-aligned range was added to the ranges to register with CUDA. A CPU entry left out of them (a
    // large one under the bounded host cache) is not pinned even when the page it starts on belongs to the range of a
    // neighbour in the same file, so it must not get a device alias: the alias would reach past that range.
    bool pinned{false};
    bool owns_device_ptr{false};
    uint8_t* ptr{};
    std::unique_ptr<OrtValue> value;
    std::unique_ptr<OrtValue> gpu_mapped_value;
  };
  Qwen4Plane& plane_;
  std::unique_ptr<OrtMemoryInfo> cpu_memory_info_;
  std::map<std::pair<std::filesystem::path, bool>, std::unique_ptr<Qwen4FileMapping>> file_mappings_;
  std::vector<void*> registered_ranges_;
  std::vector<Entry> entries_;
  std::map<std::string, std::vector<std::pair<std::string, int>>> sessions_;
};

// Resolves auxiliary session options for head/prefill sessions; when `inherit` is false (dense, head_kv), inherits the
// parent's provider selection and device options while stripping graph-capture options.
Config::SessionOptions ResolveQwen4AuxiliarySessionOptions(const Config::SessionOptions& parent,
                                                           const std::optional<Config::SessionOptions>& configured,
                                                           bool inherit);

// Returns the effective prompt chunk size of a Qwen4Graph configuration: prefill.chunk, or when that is 0 the default
// of the prompt path in use (2048 tokens per Engine step through the decode graphs, 8192 per dense chunk when
// prefill.enabled).
size_t EffectiveQwen4PrefillChunkTokens(const Config::Model::Qwen4Graph& q);

// Resolves the per-call prompt chunk of the fast prefill path (prefill.enabled), shared by the unified target graph and the
// separate dense/head-KV sessions so that prefill.max_chunk bounds the buffers sized from the chunk and the chunk each call
// runs on both. Unified prefill takes an explicit prefill.chunk (else min(effective chunk, 2048)) and clamps it to
// [1, min(kv_capacity, cap)], where cap is prefill.max_chunk or, when unset, 2048 under elastic MoE offload, 4096 when
// kv_capacity > 65536 and 8192 otherwise; a positive env_chunk (ORT_QWEN4_PREFILL_CHUNK) replaces the request and lifts the
// cap to it. Separate prefill takes an explicit prefill.chunk (else min(effective chunk, kv_capacity)) and caps it only by
// prefill.max_chunk, leaving a chunk above kv_capacity for the caller to reject.
int ResolveQwen4FastPrefillChunk(const Config::Model::Qwen4Graph& q, int kv_capacity, bool unified,
                                 bool offload_elastic, int env_chunk);

// The device memory that the buffers of a prompt chunk take.
struct Qwen4PromptBuffers {
  uint64_t fixed_bytes{};
  uint64_t bytes_per_token{};
  uint64_t Bytes(int chunk) const noexcept { return fixed_bytes + static_cast<uint64_t>(chunk) * bytes_per_token; }
};

// The buffers of any chunk from those measured for two chunks. The result is exact for the larger chunk.
Qwen4PromptBuffers FitQwen4PromptBuffers(int small_chunk, uint64_t small_bytes, int large_chunk, uint64_t large_bytes);

// The device memory around a prompt chunk: what is free, what must be free besides the buffers (for the KV pages of the
// prompt and as a reserve), and what the arena of the target session still holds of earlier buffers.
struct Qwen4PromptMemory {
  uint64_t free_bytes{};
  uint64_t needed_bytes{};
  uint64_t held_bytes{};
};

struct Qwen4PromptChunkChoice {
  int chunk{};
  bool release{};  // the arena has to give the buffers it holds back
};

// The largest of chunk, chunk / 2, ... whose buffers fit into the memory, at least min_chunk.
Qwen4PromptChunkChoice ChooseQwen4PromptChunk(int chunk, int min_chunk, const Qwen4PromptBuffers& buffers,
                                              const Qwen4PromptMemory& memory);

// Throws a std::runtime_error unless the effective prompt chunk lies in [1, kv_capacity] (dense prefill) or, when the
// prompt is ingested by the decode graphs (prefill.enabled false), is even so that S=2 pairs stay aligned. The model calls it
// with the kv_capacity of its configuration, before it has loaded its graph.
void ValidateQwen4PrefillChunk(const Config::Model::Qwen4Graph& q);

// The part of ValidateQwen4PrefillChunk that does not look at kv_capacity: the chunk is not negative and, when the decode
// graphs ingest the prompt, even. Once the graph is loaded, kv_capacity is that graph's capacity, which a context tier can
// leave below the chunk of the package; the device clamps the chunk to it, so the Engine's dependencies check only this part.
void ValidateQwen4PrefillChunkShape(const Config::Model::Qwen4Graph& q);

// Throws std::invalid_argument naming the first prompt id outside [0, vocab_size). The ids are row indices of the
// embedding gather on the device. embed_gather clamps an id outside the table to row 0, so the model would silently embed
// the wrong token; the legacy embed_rows of a library without embed_gather has no bound at all and reads past the mapped
// file (a sticky CUDA error that takes the whole context down, or another row's data). The engine rejects such ids before
// it touches any state.
void ValidateQwen4PromptTokens(std::span<const int32_t> tokens, int vocab_size);

// Whether the session of the standalone R=2 head captures CUDA graphs. That session is created from the decoder's
// options merged into model.qwen4_graph.fold.head_r2.session_options (which may name only a few settings), so the
// answer comes from the merged options, not from the configured ones: Warmup() runs the head the number of times a
// captured graph needs, and a capture that lands in a live request stalls it.
bool Qwen4HeadR2CapturesGraph(const Config::SessionOptions& decoder, const std::optional<Config::SessionOptions>& head_r2);

// The number of request slots the device hosts: engine.dynamic_batching.max_batch_size, else
// model.qwen4_graph.max_batch_size, else search.batch_size, else the ORT_QWEN4_MAX_BATCH_SIZE test hook (the first of
// them that is set, or that asks for more than one slot, where 1 is the default); 1 when none is.
// engine.static_batching is not consulted: it configures the Engine's static path in general, which the single-slot
// backend always ignored, so a package that carries it (with the Engine's default of four or a value of its own) keeps
// its single slot and keeps loading on a stack that cannot serve several. Throws std::out_of_range naming the setting
// unless the value lies in [1, Config::Model::Qwen4Graph::kMaxBatchSize]: the device never clamps a request silently.
// The test hook is held to the same rule: text that is not an integer ("4x", "abc") is refused too, only an empty value
// is unset.
size_t ResolveQwen4MaxBatchSize(const Config& config);

// True when prefill.enabled names a dense prefill graph other than the decoder (model.qwen4_graph.prefill.dense.filename):
// the prompt then runs through sessions of its own. Otherwise the fold target ingests the prompt itself (unified prefill).
bool Qwen4HasSeparatePrefillSessions(const Config& config);

// Throws a std::runtime_error at model creation, before the plane library is loaded and before any weight is uploaded, for a
// configuration that asks for several request slots (ResolveQwen4MaxBatchSize > 1) on a decode stack that cannot serve
// them: slots are decoded by the batched fold target (model.qwen4_graph.fold.enabled) and their prompts are ingested chunk by
// chunk through it (unified fast prefill: prefill.enabled without a separate dense graph). A single slot has no restriction.
struct Qwen4KvFormatFeatures {
  bool disables_host_streaming{false};  // true for dynamic/rotated/packed/windowed KV formats (k8v4, nvfp4, CPTC)
  bool uses_cptc_or_window{false};      // true for CPTC or KvRecentWindow (kernel-private sink/ring state)
  int resolved_elem_bytes{0};           // non-zero when a uniform native/static format overrides storage element width
};

// How a graph stores one side of a KV cache layer: the element type and last dimension of the cache input (0 when the
// graph declares none, -1 for a symbolic dimension), and the k|v_cache_dtype / k|v_quant_type attributes that describe
// a quantized cache of a graph without format attributes. A format with static scales (PER_TENSOR / PER_CHANNEL) keeps
// them in an FP32 initializer that the attention nodes take as their k_scale / v_scale input, stored inline or as
// external data; `static_scales` holds its values in row-major order, or is empty and `scale_error` says why.
struct Qwen4KvCacheSideStorage {
  int elem_type{0};
  int64_t head_extent{0};
  std::string cache_dtype;
  std::string quant_type;
  std::vector<std::string> scale_inputs;  // the distinct scale inputs of the attention nodes that read the cache
  std::vector<float> static_scales;
  std::string scale_error;
};

// One KV cache layer of an exported graph: its past key input, the k_cache_format / v_cache_format attributes of the
// nodes that read it (empty when the graph sets none), and how its caches are stored. These are the formats ORT runs.
struct Qwen4KvCacheLayerFormat {
  std::string key_input;  // e.g. "past_key_values.3.key" or "head.past_key_values.0.key"
  std::string k_cache_format;
  std::string v_cache_format;
  Qwen4KvCacheSideStorage k_storage{};
  Qwen4KvCacheSideStorage v_storage{};
};

// Fills `bytes` from `offset` of the external data file an initializer names; false when they cannot be read.
using Qwen4ExternalDataReader =
    std::function<bool(const std::string& location, uint64_t offset, std::span<std::byte> bytes)>;

// The KV cache layers of a graph (top-level nodes consuming a "*past_key_values.N.key|value" input), or nullopt when the
// model cannot be read. External data is read from the folder of `model_file`, or through `external_data`.
std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadQwen4OnnxKvCacheLayerFormats(const std::filesystem::path& model_file);
std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadQwen4OnnxKvCacheLayerFormats(
    std::span<const std::byte> model_bytes, const Qwen4ExternalDataReader& external_data = {});

// The KV cache layers of a graph as ReadQwen4OnnxKvCacheLayerFormats reads them: nullopt when the graph cannot be
// read, and an empty span when it was read and has no KV cache layer.
using Qwen4KvCacheLayers = std::optional<std::span<const Qwen4KvCacheLayerFormat>>;

// Classifies the KV format of every cache layer from the graph's own k_cache_format / v_cache_format attributes. Without
// `layers` (graph unread) it uses the formats decoder.kv_cache.format declares for the paged layers; a relaxed
// declaration need not match the graph, so it counts as possibly CPTC. A graph read with no KV cache layer keeps no
// kernel-private cache state.
Qwen4KvFormatFeatures ResolveQwen4KvFormatFeatures(const Config& config, Qwen4KvCacheLayers layers = std::nullopt);

// Whether a graph that runs in place of the configured decoder graph (a context tier, an MTP draft count, or an offload
// target) must store the decoder graph's KV cache formats, so that a format variant the config or a runtime profile
// selected stays in effect: when the decoder graph has format attributes or stores a quantized cache (an INT8 graph
// exported without them), when the config declares a format, or when the decoder graph cannot be read (nullopt).
bool Qwen4GraphChoiceKeepsKvFormats(const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& decoder_layers,
                                    bool format_declared);

// Whether two graphs store the same KV cache formats on the same cache inputs: equal storage types, head extents, and
// formats. A side without a format attribute has the format its storage type and quantization attributes imply, as in
// ORT. False when a format cannot be determined. The values of static scales are not compared: a graph that runs in
// place of another one writes and reads its caches with its own scales. Graphs that share a cache need equal ones too.
bool SameQwen4KvFormats(std::span<const Qwen4KvCacheLayerFormat> a, std::span<const Qwen4KvCacheLayerFormat> b);

// A graph whose session binds the shared MTP head KV cache. `layers` holds only its head cache layers (nullopt when the
// graph cannot be read).
struct Qwen4HeadKvGraph {
  std::string label;
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> layers;
};

// Throws a std::runtime_error naming both graphs unless they store the head KV cache in the same format and, for a
// format with static scales, with the same key scales and the same value scales. ORT checks the types and shapes of the
// bound tensors only, so graphs that disagree on the codec (for example on rotation) or on the scales would silently
// misread each other's rows. Scales that cannot be verified are refused. A graph that cannot be read is accepted only
// when neither can; RequireReadableQwen4SharedKvScales then checks the sessions.
void ValidateQwen4SharedHeadKvFormats(const Qwen4HeadKvGraph& a, const Qwen4HeadKvGraph& b);

void ValidateQwen4MultiSlotConfig(const Config& config, Qwen4KvCacheLayers layers = std::nullopt);

// Number of ORT sessions that read and write the MTP head KV cache: the S=1 and S=2 head sessions without the fold stack;
// with it the fold target plus head_r2 and the separate head-KV prefill graph when they are used. 0 without MTP.
int Qwen4MtpHeadKvSessionCount(const Config& config);

// Throws when the MTP head KV cache uses CPTC / a recent window while several sessions share it: each ORT session keeps the
// sink/ring state of a CPTC cache privately, so a session that did not write the history would read it missing or stale.
void ValidateQwen4MtpHeadKvFormat(const Config& config, bool head_kv_uses_cptc_or_window);

// Throws a std::runtime_error unless a target graph with these outputs can be run for `request_slots` slots at once: every slot
// keeps its own accepted prefix of the verify rows, which the batched run restores per slot from the compact state_update.*
// outputs, so a ring-bank target (present_mid* outputs, one bank per row count for the whole batch) is refused with a
// diagnostic naming the output. A single slot has no restriction. The model constructor runs it twice: on the outputs read
// from the model file before any weight is uploaded (ValidateQwen4TargetModelFile), and, authoritatively, on the outputs of
// the target session as soon as that exists, before the other sessions are created and any device state is allocated.
void ValidateQwen4BatchedTargetOutputs(size_t request_slots, const std::vector<std::string>& output_names);

// Throws a std::runtime_error when `request_slots` slots are asked of a target that verifies only `verify_rows` <= 2 rows per
// step. The engine sizes the batched fold.ctl / fold.ctx_a inputs of such a target like the single-slot ones (8 and 2 words
// per slot), but the plane prepares the slots 16 control words and 2 * rows context words apart: from the second slot on the
// graph would read the control words of another slot. A single slot has no restriction. The engine constructor runs it once
// the verify width is known, the only place the exported state_update.* shapes are read.
void ValidateQwen4BatchedVerifyRows(size_t request_slots, int verify_rows);

// The length of validation.aggregate when the target runs `batch` slots at once. The aggregate concatenates, per QSA layer,
// one DynamicSparseAttention status word and one indexer state status word per slot, so every slot past the first adds one
// word per QSA layer of the selected graph (12 for Qwen3.8, 10 for the 40-layer Qwen4-35B-A3B) to the single-slot count.
size_t Qwen4BatchedTargetStatusCount(size_t single_slot_status_count, size_t qsa_layer_count, int batch);

// The names of the outputs of the graph of the ONNX model file `model_file`, in order, read from its protobuf encoding
// (ModelProto.graph, GraphProto.output, ValueInfoProto.name) without reading a single initializer, so that they are known
// before any weight is uploaded. nullopt when the file cannot be opened, is not a protobuf ONNX model (an ORT-format model,
// say) or has no output: the caller then relies on the outputs of the session.
std::optional<std::vector<std::string>> ReadQwen4OnnxOutputNames(const std::filesystem::path& model_file);

// Reads the `head_rows` integer attribute of the `SpeculativePrefixCommit` node from the ONNX model file `model_file` without
// reading any initializer. Returns nullopt when the file cannot be read or contains no `SpeculativePrefixCommit` node with an
// integer `head_rows` attribute.
std::optional<int64_t> ReadQwen4OnnxSpeculativePrefixCommitHeadRows(const std::filesystem::path& model_file);
bool Qwen4OnnxPrefixCommitUsesActiveRows(const std::filesystem::path& model_file);
bool Qwen4OnnxPrefixCommitUsesActiveRows(std::span<const std::byte> model_bytes);
// Runs `load`, which creates a session from `model_file` by path, and returns the graph's
// SpeculativePrefixCommit `use_active_verify_rows` opt-in. The opt-in, size and modification time are read
// before and after `load`; a file replaced while the session was loading is rejected with std::runtime_error.
bool LoadQwen4TargetGraphByPath(const std::filesystem::path& model_file, const std::function<void()>& load);

// Throws std::runtime_error if a fold target's `SpeculativePrefixCommit` node declares a `head_rows` attribute that does not
// match the target's inferred `verify_rows`.
void ValidateQwen4FoldHeadRows(std::optional<int64_t> head_rows, int verify_rows);

// ValidateQwen4BatchedTargetOutputs on the outputs of `model_file`, for several slots only (a single slot reads nothing). A
// file whose outputs cannot be read is accepted here and left to the check against the session.
void ValidateQwen4TargetModelFile(size_t request_slots, const std::filesystem::path& model_file);

// The context tier an ORT_QWEN4_CONTEXT_LENGTH request names ("2k", "8k", "16k", "32k", "64k", "128k", "256k" or a token
// count): the request lower-cased, with the counts 2048, 8192, 16384, 32768, 65536, 131072 and 262144 folded to the tier of
// that size. Empty when nothing is requested. Throws std::invalid_argument for a value that cannot be part of a graph's file
// name (anything but letters and digits).
std::string NormalizeQwen4ContextTier(const std::string& request);

// Chooses the target graph of a package once, as a file name relative to the model folder. The model constructor hands the
// result to the pre-upload reader of the graph's output names (ValidateQwen4TargetModelFile) and to CreateSession, so both
// inspect the same file. `exists` tells whether a folder-relative file can be loaded (a file of the package, or a graph supplied
// from memory). Every candidate lies next to the decoder (model.decoder.filename, which may sit in a sub-folder such as target/):
//  - `context_request` (ORT_QWEN4_CONTEXT_LENGTH, see NormalizeQwen4ContextTier) takes model_<tier>.onnx, else
//    model_dynamic_ctx.onnx, else the decoder itself. The graph of a package is the 32K one, so the 32k tier tries
//    model_32k.onnx, then the decoder, then model_dynamic_ctx.onnx. The first candidate that exists wins; when none does, a
//    std::runtime_error names every path that was tried. Because the decoder is one of the candidates, a tier that has no graph
//    of its own is not an error: the model constructor logs the graph it took, with the kv_capacity, context_length and
//    max_length that graph gave, when logging is enabled.
//  - Without a context request, `mtp_drafts` (ORT_QWEN4_MTP_DRAFTS, 1..3; any other value selects nothing) takes
//    model_s<drafts + 1>.onnx next to the decoder, else under target/, else the decoder.
// With neither, the decoder is returned as configured and nothing is looked up. A constrained expert offload may then prefer
// another graph: see SelectQwen4OffloadTargetGraph.
std::string ResolveQwen4TargetGraphFilename(const std::string& decoder_filename, const std::string& context_request,
                                            const std::string& mtp_drafts,
                                            const std::function<bool(const std::string&)>& exists);

// Resolves a context-tier variant for an auxiliary head graph (e.g. fold.head_r2.filename or head.filename_s1 / filename_s2)
// using the same <stem>_<tier><ext> / <stem>_dynamic_ctx<ext> / configured fallback chain as the target graph.
std::string ResolveQwen4AuxiliaryGraphFilename(const std::string& configured_filename, const std::string& context_request,
                                               const std::function<bool(const std::string&)>& exists);

// The context settings of a package once its target graph is known: model.qwen4_graph.kv_capacity, model.context_length and
// search.max_length, the default generation budget of a request (Engine::CreateRequest takes the smaller of it and the engine's
// own ceiling).
struct Qwen4GraphContext {
  int kv_capacity{};
  int context_length{};
  int max_length{};
};

// Follows the capacity of a target graph whose past_position_ids input holds `graph_positions` positions: kv_capacity is that
// count and context_length what is left of it after the rows of the widest verify step. The capacity is always synchronized,
// the generation budget only when the context asks for it. A request for a context tier (`context_requested`) takes the whole
// context, search.max_length = context_length. Without one the configured `configured_max_length` stays: a smaller limit is
// retained, a limit beyond the graph's context is clamped to it, and only a missing limit (<= 0) takes the whole context.
// Throws std::invalid_argument for graph_positions <= 0.
Qwen4GraphContext SyncQwen4GraphContext(int64_t graph_positions, int configured_max_length, bool context_requested);

// Checks a model package against the plane library it names, when the model is loaded, before its weights are uploaded and
// before any session is created: an INT8 PLE table (model.qwen4_graph.ple_table with `format int8`, or a negative scale
// and no format line) needs the int8_ple plane capability, an IQ4_NL or Q8_0 one (`format iq4_nl`, `format q8_0`) needs
// iq4_nl_ple or q8_0_ple, an INT8 embedding table (<model.embedding.filename>.data of vocab_size x hidden_size INT8 rows and
// one float scale per row) needs int8_embedding, the folded MTP verify path (model.qwen4_graph.fold.enabled), which
// prepares all the rows of a verify step with one call, needs negative_pos_add_batch, and a configuration with several request
// slots (ResolveQwen4MaxBatchSize > 1), which prepares the rows of every slot with one call too, needs batched_prep and
// ctx_slot_stride (qwen4_graph_plane.h). Throws a std::runtime_error naming the missing capability, what required it and the
// library when the library lacks one; BF16 and FP8 packages without the fold path or with one slot need no capability.
// Returns the layout of the embedding table the model maps from that file: kNone when the package has no table of that shape.
Qwen4EmbeddingFormat RequireQwen4PackageSupportedByPlane(const Qwen4Plane& plane, const Config& config,
                                                         const std::filesystem::path& model_folder);

// The CUDA graphs of the decode stack. ORT keeps one captured graph per annotation id in a session, so every run that
// binds different buffers needs an id of its own: one per (row count, ring phase) for the target (decode graphs or the
// fold model), one per (row count, ring phase, number of request slots, first slot) for the batched fold target, one per
// (row count, ping-pong direction) for the S=1/S=2 head sessions and one per ring phase for the standalone R=2 head. The ids
// are derived from the role of the run, they are not configurable, and they are distinct across the sessions of a model.
// 0 is ORT's default annotation and -1 means "do not capture"; neither is produced.
// The DFlash2 drafter is a session of its own that numbers the shapes it captures itself (engine/graph_annotation_ids.h),
// so it takes none of these ids; the S=8 (seven drafts) target of its folded pipeline is a kTarget run of 8 rows.
enum class Qwen4GraphRun { kTarget,
                           kHead,
                           kHeadR2 };
inline constexpr int kQwen4GraphRunCount = 3;     // the enumerators above
inline constexpr int kQwen4GraphIdMaxRows = 8;    // verify rows of the target (S=1 .. S=8)
inline constexpr int kQwen4GraphIdMaxPhases = 8;  // ring banks / ping-pong directions of any decode mode
inline constexpr int kQwen4GraphIdMaxBatch = 8;   // request slots of one batched target run (B = 1 .. 8)
static_assert(static_cast<int>(Qwen4GraphRun::kHeadR2) + 1 == kQwen4GraphRunCount,
              "kQwen4GraphRunCount must count every Qwen4GraphRun");
// `batch` is the number of request slots the run serves: only the fold target runs batched (batch > 1), every other run is
// one slot. `first_slot` offsets the interval in the physical store (zero for non-target runs). Throws std::out_of_range
// for a run, row count, phase or batch beyond the limits above, an out-of-range slot interval, or a batched/offset non-target run.
int Qwen4GraphAnnotationId(Qwen4GraphRun run, int rows, int phase, int batch = 1, int first_slot = 0);

// ORT captures a graph after a few eager runs of it: the warm-up of a graph runs it this many times, to be safe.
inline constexpr int kQwen4WarmupRunsPerGraph = 6;

// The runs the warm-up gives one graph of a session: kQwen4WarmupRunsPerGraph when the session captures CUDA graphs (a single
// run never captures a graph, so the capture would land in the first live request that reaches it), else one, which still pays
// the first-use costs of the graph.
inline constexpr int Qwen4WarmupRuns(bool session_captures_graph) noexcept {
  return session_captures_graph ? kQwen4WarmupRunsPerGraph : 1;
}

// What the DFlash engine runs while its model is created. model.qwen4_graph.warmup=false opts out of all of it, as for the
// other paths: no forward, hence no CUDA graph captured and no startup cost, for the drafter or for the target. With
// warmup=true the drafter ingests a warm-up prompt and drafts every row width (`drafter`; a drafter that pads its decode steps,
// see Qwen4DflashPadsDecodeSteps, replays one graph for all of them and drafts the first only) and `target_tokens` dummy prompt
// tokens step through the S=verify_rows target graphs, enough runs of every (rows, ring bank) graph to capture it unless
// the target offloads experts (its warmup stays eager; see CreateQwen4OffloadWarmupRunOptions).
struct Qwen4DflashWarmupPlan {
  bool drafter{};
  size_t target_tokens{};
};
Qwen4DflashWarmupPlan PlanQwen4DflashWarmup(bool warmup, int verify_rows, int num_banks) noexcept;

// Whether the DFlash warmup actually steps `plan.target_tokens` through the target graphs: it is skipped when the KV
// capacity, less one verify window, cannot hold one rotation of every ring bank, which leaves the target uncaptured.
bool Qwen4DflashWarmupRunsTarget(const Qwen4DflashWarmupPlan& plan, int capacity, int verify_rows,
                                 int num_banks) noexcept;

// Whether the DFlash drafter session skips the input sanitizer of ORT's paged attention, which it does by default: the
// engine hands the drafter well-formed inputs. ORT_PAGED_ATTENTION_SKIP_SANITIZER=0 (or false) keeps the sanitizer and
// =1 (or true) skips it; any other non-empty value throws std::invalid_argument, as for every boolean switch of
// models/env_utils.h.
bool Qwen4DflashSkipsInputSanitizer();

// Records `skip_sanitizer` as session.paged_attention.skip_input_sanitizer in the decoder session options of the DFlash
// drafter's projected config, replacing any value the package set: the drafter session is created from these entries, and
// Dflash2Drafter reads the policy back from them to decide whether it may pad a decode step to its fixed shape.
void SetQwen4DflashSanitizerPolicy(Config& drafter_config, bool skip_sanitizer);

// Whether the DFlash drafter of an engine with `max_batch` slots runs Dflash2Drafter's fixed single-request mode, which pads
// every decode step of 1..block_size committed rows into one captured graph. Padding needs a single slot, a windowed drafter
// (`sliding_window` > 0) and an ONNX Runtime that keeps the drafter's logical lengths: API 32 or later with the paged attention
// input sanitizer skipped. Otherwise a fixed drafter would run every step short of a full block eagerly, so the drafter keeps
// one captured graph per row count instead.
bool Qwen4DflashPadsDecodeSteps(int max_batch, int sliding_window, bool skip_sanitizer,
                                uint32_t runtime_api_version) noexcept;

// The rows of target features the engine hands the DFlash drafter (the auxiliary hidden states of the target, five layers of
// 2560 values) are this many bfloat16 values wide.
inline constexpr size_t kQwen4DflashFeatureWidth = 12800;

void ValidateQwen4DflashFeatureLayout(size_t aux_width, ONNXTensorElementDataType aux_type,
                                      size_t expected_width = kQwen4DflashFeatureWidth);

// The tokens one page of the DFlash drafter's cache holds: the second dimension of the past key input of its first
// layer, which the drafter graph names by `past_key_names` (model.dflash2.inputs.past_key_names, a layer template) and
// not necessarily "past_key_values.0.key". Throws std::runtime_error, naming the input, unless it is a 4-D cache of
// pages of 16, 128 or 256 tokens (std::runtime_error from the metadata when the graph has no such input).
size_t Qwen4DflashCachePageSize(const ModelStateMetadata& drafter, const std::string& past_key_names);

// Rows of the DFlash prompt-feature buffer that one request slot owns: a prompt chunk of `chunk` rows, but at least the
// `verify_rows` of a verification step, because the warm-up of the drafter views that many rows from the same buffer
// (a prefill.chunk below the verify width would otherwise make it read past the allocation). Throws std::invalid_argument
// unless both are positive.
size_t Qwen4DflashPromptSlotRows(int chunk, int verify_rows);

// Tokens of a prompt that stay allocated once its request is over: a longer prompt gives its buffer back.
inline constexpr size_t kQwen4RetainedPromptTokens = 8192;

// Forgets the prompt a request slot ingested, as the slot starts its next request (Reset and ResetSlot of slot 0 both call
// it). The tokens are only kept for the head prefill of that request, so a long-lived engine holds at most the prompt of the
// request in flight, never those it served before; the buffer of a prompt beyond kQwen4RetainedPromptTokens is released.
void Qwen4ForgetPromptTokens(std::vector<int32_t>& tokens) noexcept;

// The decode status of a device with several slots. The validation bits of a decode accumulate in the ctl[5] word of the slot
// that ran it, so every slot that started a decode (`started[slot]`) is read through `read_bits(slot)`, the slots beyond
// slot 0 included; a slot that never started is not read. Throws a std::runtime_error naming every slot with bits set (a
// device with a single slot keeps the message without a slot).
void CheckQwen4DecodeStatus(std::span<const bool> started, const std::function<int64_t(size_t)>& read_bits);

// The packed QSA indexer pools kQwen4IndexKeyRatio tokens into one compressed index key.
inline constexpr int kQwen4IndexKeyRatio = 4;

// KV positions that the elastic KV store maps at creation.
inline constexpr int kQwen4ElasticKvInitialPositions = 18432;

// Whether elastic CUDA VMM KV allocation should be used. Elastic KV trades unmapped KV pages with expert VRAM, so
// non-offloaded sessions keep full upfront KV allocation (preventing VRAM prefix snapshots from consuming space needed by
// later KV growth).
bool ShouldUseQwen4ElasticKv(bool moe_offload_enabled, bool separate_prefill_sessions, int kv_capacity,
                             bool supports_elastic_kv) noexcept;

// Adds the noise of qwen4_sample_noise.h to the scores of a lattice whose predecessor has the position `root_position`, as
// build_tree does with a noise_scale: score * edge_scale + noise_scale * noise.
void ApplyQwen4SharedNoise(BlockDrafterLattice& lattice, uint64_t key, int64_t root_position, float edge_scale, float noise_scale);

// Turns the sampled DFlash2 proposal of one slot (the drafter output that `proposal` selects: `drafts` for the greedy path,
// `distributions` for independent sampling, `lattices` for the lattice walk) into `num_spec` drafts through the slot's
// Request `callbacks`, writing the draft tokens and, for the lattice and independent proposals, their draft distributions.
// Returns false, with every output cleared and the reason in `failure`, for a recoverable proposal failure: an incomplete or
// malformed proposal, or a Qwen4DraftProposalError of a callback. The caller then runs the slot's next step target-only.
// Draws a failed proposal took from the Request's draft random stream stay consumed (they are never replayed) and its
// target random stream is untouched, so the target-only step samples exactly as a step without drafts. Any other exception
// (a Request that no longer runs a sampled turn) propagates.
bool SampleQwen4DraftProposal(Config::Model::Dflash2::SampledProposal proposal, size_t num_spec,
                              std::span<const std::vector<int32_t>> drafts,
                              std::span<const std::vector<TargetTokenSelection>> distributions,
                              std::span<const Dflash2Lattice> lattices,
                              const Qwen4DecodeDevice::SampledDraftCallbacks& callbacks,
                              std::vector<int32_t>& out_tokens, std::vector<std::vector<int32_t>>& out_indices,
                              std::vector<std::vector<float>>& out_probs, std::string& failure);

// The verify rows (2 .. drafts + 1) that a chain of drafts is worth when every row costs `row_cost` of a step with one row:
// the most expected tokens per time. `draft_probs` holds the distribution that each draft was sampled from. The more certain
// it is, the likelier the target accepts the draft; how likely was measured with DFlash2 for temperature 1, top-k 20 and
// top-p 0.95. Whether a draft gets a row depends on its distribution and on the drafts before it, never on its own token or
// a later one: dropping a draft because of its token would change the distribution of the output. Drafts without a
// distribution are not judged: all rows.
int BestQwen4SampledChainRows(std::span<const std::vector<float>> draft_probs, size_t drafts, float row_cost);

// Whether the loaded plane library implements the word-14 active verify row protocol (dflash_select + capability bit).
bool Qwen4PlaneSupportsActiveVerifyRows(const Qwen4Plane& plane) noexcept;

// Whether verification may be trimmed for a target whose SpeculativePrefixCommit does not set use_active_verify_rows=1.
// Such a commit honors the active-row count only through the pointer a captured CUDA graph holds (onnxruntime#34551),
// so every live verify run must replay a graph captured during warmup (`cuda_graph`, and `warmup`: the warmup steps
// through the target graphs, see Qwen4DflashWarmupRunsTarget), and the CUDA EP must contain that fix. The EP is loaded
// independently of the ONNX Runtime core and exposes no capability for the fix, so neither the core version nor the
// active-row run config key proves it; only `provider_override` == "1" (ORT_QWEN4_VERIFY_ACTIVE_ROWS_PROVIDER_COMMIT)
// declares it. Without that declaration verification stays at full width.
bool Qwen4TrimsVerifyRowsWithoutCommitAttribute(std::string_view provider_override, bool cuda_graph, bool warmup);

// Defaults the CUDA EP prefill fast paths (ep.cuda.matmul_nbits_w8a8_prefill, ep.cuda.hyper_connection_hc8_fused_up,
// ep.cuda.hyper_connection_hc8_w8a8_down_prefill and ep.cuda.router_gate_up_w8a8_prefill) to "1" on a target or Stage 0
// session's options; each applies only where the EP supports it, and an entry already present (such as "0") is kept.
// hyper_connection_hc8_fused_up is left to the EP on SM 9.x (`compute_major` == 9), where it slows the prefill down.
// `compute_major` is that session's device, or 0 when unknown.
void ApplyQwen4CudaPrefillDefaults(OrtSessionOptions& options, int compute_major);

// Where the target session runs its routed experts, resolved after the peer (parallel_devices) and Stage 0 pipeline
// (pipeline_devices) layouts add their own offload session options. kUnknown is a model that never resolved a layout.
// kAutoOffload is a single-GPU target whose unconstrained "auto" offload lets the CUDA EP keep every expert resident
// when they fit in the free VRAM it measures at session creation; the EP does not report that outcome, so the
// placement stays unresolved.
enum class Qwen4ExpertPlacement {
  kUnknown,
  kFullGpu,
  kOffload,
  kAutoOffload,
  kPeer,
  kSplit,
};
const char* Qwen4ExpertPlacementName(Qwen4ExpertPlacement placement) noexcept;

// The DFlash2 active verify row rules of the device selector (request bits 28..30 of dflash_select_req).
enum class Qwen4DflashRule {
  kRawRate = 0,
  kCalRate = 1,
  kCalCurve = 2,
};
const char* Qwen4DflashRuleName(Qwen4DflashRule rule) noexcept;

// Default per-row verify costs, in thousandths of a single-row target step, that the rate rules trade acceptance
// against: raw_rate or cal_rate under expert offload (every extra row adds cold experts), raw_rate on a full GPU, and
// cal_rate on a full GPU. cal_curve defaults to a curve scale of 1.0 (1000).
inline constexpr int kQwen4OffloadVerifyRowCostMilli = 120;
inline constexpr int kQwen4FullGpuVerifyRowCostMilli = 50;
inline constexpr int kQwen4CalibratedFullGpuVerifyRowCostMilli = 30;
// Trees of DSpine2 on a full GPU: their paths carry calibrated probabilities, so the last nodes pay for a row's real cost.
inline constexpr int kQwen4Dspine2TreeVerifyRowCostMilli = 10;
inline constexpr int kQwen4DefaultCurveScaleMilli = 1000;

// What ConfigureActiveVerifyRows reads. The strings are the raw environment values (empty when unset):
// ORT_QWEN4_VERIFY_ACTIVE_ROWS, ORT_QWEN4_DFLASH_RULE, ORT_QWEN4_VERIFY_ROW_COST, ORT_QWEN4_DFLASH_CURVE_SCALE and
// ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN.
struct Qwen4ActiveVerifyRowsInputs {
  Qwen4ExpertPlacement placement{Qwen4ExpertPlacement::kUnknown};
  bool package_offload_enabled{};  // the decoder's configured offload; decides only for peer, split and unknown layouts
  bool supports_rule_mode{};       // QWEN4_PLANE_CAP_DFLASH_RULE_MODE
  bool selector_is_top16{};        // model.dflash2.selector_top_k == 16
  bool has_select_req{};           // the plane exports dflash_select_req
  bool tree{};                     // tree verification: the host sizes the tree, so the chain rules do not apply
  bool dspine2{};                  // the drafter is DSpine2
  int verify_rows{};
  std::optional<int> configured_margin;  // model.qwen4_graph.verify_active_rows_margin
  std::optional<float> configured_cost;  // model.qwen4_graph.verify_row_cost
  std::string active_rows;
  std::string rule;
  std::string row_cost;
  std::string curve_scale;
  std::string margin;
};

// The active verify row settings a run uses. param_milli is in thousandths and never 0 (0 asks the device selector for
// its built-in default): for raw_rate and cal_rate it is the cost of each verify row past the first, as a fraction of a
// single-row target step; for cal_curve it scales the measured full-GPU latency curve T(t) / T(2) - 1.
struct Qwen4ActiveVerifyRowsPolicy {
  bool enabled{};
  // An environment setting asked for a row floor, a rule, a row cost or a curve scale: a run that cannot honor it fails
  // instead of silently verifying every row.
  bool explicit_request{};
  int floor_rows{};
  int margin{};
  int initial_rows{};
  Qwen4DflashRule rule{Qwen4DflashRule::kRawRate};
  int param_milli{};
};

// Whether any of the active verify row environment settings is an explicit request (see explicit_request above).
bool IsExplicitQwen4ActiveVerifyRowsRequest(const Qwen4ActiveVerifyRowsInputs& inputs);

// Validates the inputs and resolves the policy. Throws std::invalid_argument for an unknown rule, a malformed or
// out-of-range row floor, margin, row cost or curve scale, a row cost given to cal_curve, a curve scale given to a rate
// rule, and a rule or cost given while trimming is off. Throws std::runtime_error for an explicit calibrated rule that
// the plane library or the drafter's top-k cannot run. The calibrated cal_rate rule is the default only for a resolved
// full-GPU placement; peer, split and unknown placements keep raw_rate and the package-offload cost choice.
Qwen4ActiveVerifyRowsPolicy ResolveQwen4ActiveVerifyRowsPolicy(const Qwen4ActiveVerifyRowsInputs& inputs);

// Computes the next cycle's active verify row cap from the number of committed tokens (1 + accepted drafts) and the actual
// row count selected for the cycle that just completed.
int NextQwen4ActiveVerifyRows(int committed_tokens, int selected_rows, int margin, int floor_rows,
                              int verify_rows) noexcept;

// A cache input of an exported graph as the graph declares it (dimensions <= 0 are symbolic).
struct Qwen4CacheInput {
  std::string name;
  std::vector<int64_t> shape;
  int elem_type{0};
};

// What a session and its graph promise about the caches they bind: the KV cache layers of the graph (nullopt when it
// cannot be read), and the cache inputs and outputs of the session.
struct Qwen4KvCacheContract {
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> layers;
  std::vector<Qwen4CacheInput> tensors;
};

// Throws a std::runtime_error naming `graph` unless a recreated session keeps the cache contract of the session it
// replaces, the values of static scales included: other sessions and the prefill constants were checked against the
// original ones. The recreated session opens the package file, which can differ from the bytes the caller supplied for
// the first session. Scales that are unknown in both graphs are accepted, because a cache that is shared was refused at
// model creation in that case and no other cache outlives its session.
void RequireSameQwen4KvCacheContract(const std::string& graph, const Qwen4KvCacheContract& original,
                                     const Qwen4KvCacheContract& reopened);

// Throws a std::runtime_error when `graph`, whose KV caches another writer shares, could not be read and its session
// binds a quantized cache without a side plane: such a cache has static scales, which only the graph can show.
void RequireReadableQwen4SharedKvScales(const std::string& graph, const Qwen4KvCacheContract& contract);

// The engine allocates every KV / position / index-key buffer from the shapes the graphs declare (materializing symbolic
// cache-length dimensions from model.qwen4_graph.kv_capacity via ResolveQwen4CacheSlotShape), and its ledger and the
// strides of the dense hand-off and of the head KV prefill come from model.qwen4_graph.kv_capacity. Throws a
// std::runtime_error naming the offending input of `graph` ("target", "head", ...) unless the declared shapes agree:
//   past_key_values.<n>.key|value (also head.past_key_values.<n>.*)  [batch, 2, kv_capacity (or symbolic), 256]
//   past_position_ids                                                [batch, >= kv_capacity (or symbolic)]
//   past_key_values.<n>.index_key                                    [batch, >= kv_capacity / ratio (or symbolic), 128]
// where ratio is kQwen4IndexKeyRatio. Other inputs (recurrent state, index buffers, ...) do not depend on the
// capacity and are ignored. With more than one request slot the position ids of the slots are kv_capacity apart in the
// buffer the plane fills, so a static past_position_ids must then be exactly [batch, kv_capacity]: a longer row would be
// read at the wrong offset for every slot but the first, without any error.
void ValidateQwen4CacheShapes(const std::vector<Qwen4CacheInput>& inputs, int kv_capacity, const std::string& graph,
                              size_t request_slots = 1);

// Materializes the single-slot tensor shape of a target or head cache input (`past_position_ids`,
// `[head.]past_key_values.<n>.key|value|index_key`) from its declared ONNX shape and `kv_capacity`. Static positive
// cache-length dimensions are preserved (including padded `past_position_ids` or exact `kv_capacity / 4` `index_key`
// lengths); symbolic dimensions (<= 0) are materialized to `kv_capacity` for `past_position_ids` and `key`/`value`, and to
// `(kv_capacity / kQwen4IndexKeyRatio) + 1` for `index_key`. The leading batch dimension and any remaining symbolic
// dimension become 1.
std::vector<int64_t> ResolveQwen4CacheSlotShape(const std::string& name, std::vector<int64_t> shape, int kv_capacity);

// The shape to bind for the index_key buffer of one request in a prompt run that ends at position `end`: the leading
// blocks of the slot, which hold every key of the run. The indexer scores each token against the whole capacity it is
// given, so its scratch and time grow with it. The capacity doubles from 16384 blocks (64K positions) up to that of the
// slot, so the runs of a growing context use few different scratch sizes.
std::vector<int64_t> Qwen4PromptIndexKeyShape(std::vector<int64_t> slot_shape, size_t end);

// How the target graphs (Stage 1 and the Stage 0 of a two-GPU split alike) hold a past_key_values.<n>.<tail> input:
// key / value and the key_side / value_side planes of a runtime KV format are in-place stores, bound as both input and
// present output over one buffer; index_key is shared; every other state lives in the ring banks.
enum class Qwen4CacheStateKind { kStore,
                                 kShared,
                                 kBank };
Qwen4CacheStateKind ClassifyQwen4CacheState(const std::string& name);

// The non-unified dense prefill hand-off (FastHandoff) reads 256-channel bfloat16 rows of the dense session's cache
// `name` (`dense_type` / `dense_shape`) and writes them as bfloat16 / int8 / float8e4m3fn rows of 256 channels into the
// decode store (`store_type` / `store_slot_shape`); it has no side-plane path. Throws a std::runtime_error at load time
// for any other cache (a packed 4-bit cache or a side plane of a runtime KV format) instead of at the first hand-off.
void RequireQwen4DenseHandoffStore(const std::string& name, ONNXTensorElementDataType store_type,
                                   const std::vector<int64_t>& store_slot_shape, ONNXTensorElementDataType dense_type,
                                   const std::vector<int64_t>& dense_shape);

// The head cache of the separate prefill (FastHeadKvPrefill), and the types of the head-KV session's outputs.
struct Qwen4HeadPrefillStore {
  ONNXTensorElementDataType key_type{};
  ONNXTensorElementDataType value_type{};
  std::vector<int64_t> key_shape;
  std::vector<int64_t> value_shape;
  bool has_side_plane{};
  ONNXTensorElementDataType source_key_type{};
  ONNXTensorElementDataType source_value_type{};
};

// FastHeadKvPrefill writes K and V rows of 256 channels with one element width and no side planes: it copies 16-bit
// rows as they are, or quantizes bfloat16 rows to int8 / float8e4m3fn. Throws a std::runtime_error at load time for any
// other head cache instead of writing past its buffers.
void RequireQwen4HeadPrefillStore(const Qwen4HeadPrefillStore& store);

// Target-cache-equivalent blocks reserved out of `engine.dynamic_batching.num_blocks` for the DFlash 2 drafter's paged KV
// rings, optional prefix snapshot rings, and embedding scratch across `max_batch` request slots at `block_size` tokens per
// target block. Returns 0 when `model.dflash2.filename` is empty.
size_t ResolveQwen4DflashReservedBlocks(const Config& config, size_t block_size, size_t max_batch);

// Maps `engine.dynamic_batching` (`block_size`, `num_blocks`, `max_batch_size`, `max_scheduled_tokens`,
// `dflash2_max_snapshots`) and `search.chunk_size` onto `model.qwen4_graph.kv_capacity`, `model.context_length`,
// `search.max_length`, and `model.qwen4_graph.prefill.chunk` (capping oversized dense-prefill chunks when
// `max_scheduled_tokens <= 2048`). When `dynamic_batching` resolves to a single slot, records
// that authoritative choice in `model.qwen4_graph.resolved_max_batch_size` before clearing `engine.dynamic_batching` for the
// static Engine path. Returns true when `dynamic_batching.num_blocks` configured the KV capacity and context length.
bool ApplyQwen4DynamicBatchingConfig(Config& config);

// Size in bytes of one element of the dense prefill `logits` output. Only BFLOAT16 and FLOAT are supported; any other
// type throws a std::runtime_error, so an exported graph with another logits type fails when the prefill is built
// instead of producing a wrong first token.
size_t Qwen4DenseLogitsElementBytes(ONNXTensorElementDataType type);

// Index of the largest of the `count` logits at `row` (smallest index on ties, like the device argmax), reading them as
// `type` (see Qwen4DenseLogitsElementBytes).
int Qwen4ArgmaxLogits(const void* row, ONNXTensorElementDataType type, size_t count);

// Reads the cache inputs (`past_key_values.*` and `past_position_ids`) and their declared tensor shapes from the ONNX
// protobuf of `model_file` or `model_bytes` without reading any initializer. Symbolic (`dim_param` or unset) dimensions
// become -1, matching SessionInfo::GetInputShape. Returns nullopt when the model cannot be opened or is not a valid
// protobuf ONNX graph (for example an ORT-format model), in which case the caller falls back to the configured capacity
// before session creation and to the session's inputs afterwards.
std::optional<std::vector<Qwen4CacheInput>> ReadQwen4OnnxCacheInputs(const std::filesystem::path& model_file);
std::optional<std::vector<Qwen4CacheInput>> ReadQwen4OnnxCacheInputs(std::span<const std::byte> model_bytes);

// What a target graph was exported to serve, read like ReadQwen4OnnxCacheInputs without touching initializer data:
// `exported_kv_capacity` is the `experiment.fixed_kv_capacity` model metadata (the DSA total sequence the graph was built
// for) and `rotary_positions` is the row count of the `model.rotary_emb.cos_cache` initializer. A value the graph does not
// declare stays 0. Returns nullopt when the model cannot be opened or is not a valid protobuf ONNX graph.
struct Qwen4GraphLimits {
  int64_t exported_kv_capacity{0};
  int64_t rotary_positions{0};
};
std::optional<Qwen4GraphLimits> ReadQwen4OnnxGraphLimits(const std::filesystem::path& model_file);
std::optional<Qwen4GraphLimits> ReadQwen4OnnxGraphLimits(std::span<const std::byte> model_bytes);

// Resolves the maximum usable request length (prompt + generated tokens) for a loaded qwen4_graph model.
// Each decode verify step evaluates `verify_rows` consecutive positions starting at the committed length, so
// when the target graph declares `rotary_positions` rows (`model.rotary_emb.cos_cache`), capping the request
// ceiling to `rotary_positions - verify_rows` prevents the final verify step's speculative rows from indexing
// past the rotary table.
uint64_t ResolveQwen4MaxRequestLength(uint64_t kv_limit, int context_length,
                                      const std::optional<Qwen4GraphLimits>& target_limits,
                                      int verify_rows) noexcept;

// Derives the KV capacity of a loaded target graph from its static past_key_values.<n>.key|value cache length (shape[2]),
// falling back to past_position_ids (shape[1]) only when no static key/value cache input is present. Single-slot graphs may
// pad past_position_ids beyond the KV cache (e.g. 33040 positions for 33028 KV rows), so using the KV cache length preserves
// compatibility with ValidateQwen4CacheShapes.
int64_t ResolveQwen4GraphKvCapacity(const std::vector<Qwen4CacheInput>& inputs);

// True when `inputs` declares no static KV capacity (`ResolveQwen4GraphKvCapacity(inputs) <= 0`) and has at least one
// `past_key_values.<n>.key|value` input with symbolic cache length (`shape[2] < 0`) or `past_position_ids` with symbolic
// sequence length (`shape[1] < 0`).
bool HasQwen4SymbolicKvCapacity(const std::vector<Qwen4CacheInput>& inputs);

// MoE expert offload (ORT QMoE offload v4) as requested by the decoder's "session.moe.offload.*" config entries. A key
// that is configured more than once counts with its last value, the one the session options end up with. The mode and
// the value "auto" are read without regard to case, and the byte counts the way the runtime reads them: decimal digits
// only (no sign, white space or trailing text), not empty, within 64 bits.
//
// Only mode=required/auto/1/on enables offload, matching ORT. A missing mode or an explicit disabled (0, off) mode leaves
// offload disabled regardless of the budgets. An unrecognized mode stays configured for ORT to reject.
//
// device_expert_bytes: "auto" leaves the size of the expert cache to the runtime (the free device memory less its reserve
// and working bytes). An explicit 0 is a zero budget, not "the runtime's call": under mode=required the runtime raises it to
// the overhead of its fixed tables, under any other mode it refuses the session. It is the smallest cache there is, so it
// stays as configured (nothing to adapt) and does not make an auto offload constrained.
// reserve_device_bytes: the runtime reads it only when device_expert_bytes is "auto", so next to an explicit budget it is
// inert, and lowering the budget is what frees device memory. Its "auto" is a reserve of 0 for the runtime; here it takes
// kDefaultReserveDeviceBytes, like an entry that is not there.
struct Qwen4MoeOffloadSettings {
  static constexpr uint64_t kDefaultReserveDeviceBytes = 6442450944ULL;  // 6 GiB

  bool enabled{false};      // mode is required/auto/1/on
  bool constrained{false};  // enabled, and mode is required/1/on or device_expert_bytes is explicit and not 0
  bool has_source_root{false};
  bool has_reserve_device_bytes{false};  // a valid byte count is configured, reserve_device_bytes holds it
  bool has_device_expert_bytes{false};   // the same for device_expert_bytes, unless it is "auto" or 0 (see above)
  // The entry is there but is not a byte count (for the reserve: nor "auto"). It is left as configured, so that the
  // runtime rejects it by name; it is never replaced by a default or an adapted budget. The byte count of the
  // setting is not meaningful then.
  bool malformed_device_expert_bytes{false};
  bool malformed_reserve_device_bytes{false};
  uint64_t device_expert_bytes{0};
  uint64_t reserve_device_bytes{kDefaultReserveDeviceBytes};
};

Qwen4MoeOffloadSettings ParseQwen4MoeOffloadSettings(const std::vector<Config::NamedString>& config_entries);

// The expert placement of a single-GPU target session from the offload settings it was created with: disabled keeps
// every expert on the GPU, a constrained offload (required/1/on, or an explicit device_expert_bytes) offloads, and an
// unconstrained "auto" is kAutoOffload because only the CUDA EP knows whether the experts fit.
Qwen4ExpertPlacement ResolveQwen4SingleGpuExpertPlacement(const Qwen4MoeOffloadSettings& settings) noexcept;

// Offloaded target warmup must stay eager after the first capture pass: CUDA graph replays bypass ORT's per-run warmup
// control. Live runs reuse the graph ids captured during warmup on their execution thread. Null when offload is disabled,
// so other packages keep capturing during warmup.
std::unique_ptr<OrtRunOptions> CreateQwen4OffloadWarmupRunOptions(const Qwen4MoeOffloadSettings& settings);

// Selects and stamps the OrtRunOptions for one target Run of a Direction:
//  - On the first warmup run of an offloaded target direction (`hints.InWarmup()`, `offload_warmup_options != nullptr`,
//    `!warmup_captured`), marks `warmup_captured = true` and uses `direction_options` so ORT captures the direction's
//    CUDA graph while warmup (`ep.cuda.qmoe_in_warmup=1` and `MutedPrefill(true)`) is active instead of deferring
//    capture to the first live decode step.
//  - On subsequent warmup runs of that direction (`warmup_captured` already true), uses `offload_warmup_options`
//    (`gpu_graph_id=-1`) so synthetic warmup iterations run eagerly without replaying a captured graph.
//  - On live runs or non-offloaded targets, uses `direction_options` and stamps the current warmup flag (0 on live runs).
OrtRunOptions* SelectQwen4TargetRunOptions(const Qwen4OrtRunHints& hints, OrtRunOptions* direction_options,
                                           OrtRunOptions* offload_warmup_options, bool& warmup_captured);

// Estimated KV capacity of the Flash-Next package's tier-named target graphs (2k, 8k, 16k, 32k, 64k, 128k, 256k, 512k,
// 1m), available before the session exists. These fixed padded capacities are not read from the graph. Other file names
// fall back to ResolveQwen4TargetBudget for budget estimation. SyncQwen4GraphContext derives the actual capacity, context
// length and generation budget from the loaded graph; model logging reports a capacity mismatch when adaptive offload is
// enabled.
struct Qwen4ContextTier {
  std::string_view name;  // "2k", "8k", "16k", "32k", "64k", "128k", "256k", "512k", "1m"
  int kv_capacity{};
};
std::optional<Qwen4ContextTier> Qwen4ContextTierForTarget(const std::string& target_filename);

// Resolves the pre-session context tier and KV capacity budget for `target_filename`:
//  - A tier-named graph (`model_<tier>.onnx`) takes that tier and its padded capacity.
//  - A graph with symbolic KV cache dimensions (`HasQwen4SymbolicKvCapacity` on `target_cache_inputs`) adopts an explicit
//    `ORT_QWEN4_CONTEXT_LENGTH` tier only when the graph can serve it: the tier's KV capacity must not exceed the graph's
//    exported capacity and its context length must not exceed the graph's rotary rows (`target_limits`). Without
//    `target_limits` the exported capacity is the graph's own tier, or 262,152 (the 256K tier, the largest that symbolic
//    graphs declaring no limits were exported for). A tier the graph cannot serve throws std::runtime_error instead of
//    budgeting a context the graph's rotary tables and DSA capacity cannot reach (e.g. `1m` falling back to a 256K
//    `model.onnx` when `model_1m.onnx` is absent).
//  - Fixed-graph fallbacks (e.g. `ORT_QWEN4_CONTEXT_LENGTH=2k` falling back to a static 32K `model.onnx`) retain the
//    graph's actual static capacity when `target_cache_inputs` provides one, or `configured_kv_capacity` otherwise.
struct Qwen4TargetBudget {
  std::optional<Qwen4ContextTier> context_tier;
  int kv_capacity{};
};
Qwen4TargetBudget ResolveQwen4TargetBudget(
    const std::string& target_filename, bool explicit_context_env, const std::string& context_request,
    int configured_kv_capacity, const std::optional<std::vector<Qwen4CacheInput>>& target_cache_inputs,
    bool has_dynamic_batching_kv = false, const std::optional<Qwen4GraphLimits>& target_limits = std::nullopt);

// The fold head graph that matches a 64k target: a head still named mtp.onnx becomes mtp_64k.onnx when the package has it,
// because the head's cache capacity must equal the target's. Any other head, or another tier, is returned unchanged. The
// caller applies it both to the config field and to the filename the head session is created from.
std::string SelectQwen4TierHeadR2Filename(const std::string& head_r2_filename,
                                          const std::optional<Qwen4ContextTier>& target_tier,
                                          const std::function<bool(const std::string&)>& exists);

// "session.moe.offload.*" entries added before target-session creation using an estimated KV capacity:
// the model folder as the default source_root, and the reserve (and explicit expert) budgets. With
// `adaptive_context_budget` the budgets follow the KV cache relative to the 32K-context reference (one slot of 33032
// positions): memory a longer context needs is taken from the expert cache, memory a shorter context frees is given to it.
// The fixed 16 KiB per position assumes the Flash-Next NVFP4 package's cache layout, not arbitrary graph shapes or dtypes;
// this estimate does not account for all graph allocations and does not guarantee that the session fits device memory.
// Every one of the `request_slots` slots (1..8, anything else is clamped to that range) holds `kv_capacity` positions, so
// the cache grows with the product. The budgets are 64-bit and saturate instead of wrapping. The floors (1 GB for the
// experts, 2 GiB for the reserve) only keep the adaptation from shrinking a budget too far: a budget that is configured
// below its floor is never lifted by it. Empty unless offload is enabled. A budget that is configured but malformed gets
// no entry in any case, so it stays as configured and the runtime rejects it: a configuration error is never turned
// into a valid default or adapted value. The same goes for an expert budget of 0, see Qwen4MoeOffloadSettings.
std::vector<Config::NamedString> Qwen4MoeOffloadSessionEntries(const Qwen4MoeOffloadSettings& settings,
                                                               const std::filesystem::path& model_root, int kv_capacity,
                                                               bool adaptive_context_budget, size_t request_slots = 1,
                                                               bool elastic_kv = false, int kv_hot_cache_tokens = 0,
                                                               int streamed_qsa_layers = 12, int kv_elem_bytes = 1,
                                                               int total_qsa_layers = 12);

// Computes the effective MoE offload admission KV capacity and adjusts `settings` for 2 MiB VMM physical page alignment
// when VMM demand-paged KV coordination (`elastic_offload_coord`) is active. Even when `budget_kv_capacity` is at or
// below `vmm_initial_kv_tokens` (e.g. `ORT_QWEN4_CONTEXT_LENGTH=8k`), `vmm_kv_enabled_` still allocates 2 MiB-aligned
// `VmmPagedTensor` KV and sparse-indexer slices while `Qwen4MoeOffloadSessionEntries` credits the reduced KV footprint
// into `device_expert_bytes`, so the 256 MiB VMM page-alignment reserve must still be held back to avoid OOM.
Qwen4MoeOffloadSettings AdjustQwen4MoeOffloadForVmmKv(Qwen4MoeOffloadSettings settings, int budget_kv_capacity,
                                                      size_t vmm_initial_kv_tokens, bool elastic_offload_coord,
                                                      int* out_admission_kv_capacity);

// Resolves the per-layer VRAM hot-cache window (in tokens) for streamed QSA K/V caches; returns 0 when full K/V stays
// in VRAM. Precedence: explicit `ep.cuda.dsa_kv_hot_cache_tokens` session option > `ORT_QWEN4_KV_STREAMING` /
// `ORT_DSA_KV_HOT_CACHE_TOKENS` / `ORT_QWEN4_KV_RESIDENT` environment overrides > automatic activation from 64K
// context (`kv_capacity >= 65536`) when MoE offload is enabled on single-slot unified targets without elastic VMM KV
// or active prefix caching. Uses cgroup-aware effective host memory when `effective_host_bytes` is unset.
int ResolveQwen4KvHotCacheTokens(const Config& config, const Qwen4MoeOffloadSettings& offload, int kv_capacity,
                                 size_t request_slots, bool elastic_kv = false, bool prefix_cache_enabled = false,
                                 std::optional<uint64_t> effective_host_bytes = std::nullopt);

// Resolves how many of the 12 QSA layers place their authoritative K/V in pinned host RAM (0..12) when KV streaming is
// active; bounds pinned host KV to ~1/18 of cgroup-aware effective host memory by default on <48 GiB hosts so cold MoE
// experts retain OS standby cache headroom while >=48 GiB RAM hosts stream all 12 layers.
int ResolveQwen4StreamedQsaLayers(int kv_capacity, int kv_hot_cache_tokens, int kv_elem_bytes = 1,
                                  std::optional<uint64_t> effective_host_bytes = std::nullopt,
                                  int total_qsa_layers = 12,
                                  std::optional<int> configured_stream_layers = std::nullopt);

// The target graph of a package whose decoder offloads experts under a budget (`offload.constrained`), given the graph
// `target_filename` that ResolveQwen4TargetGraphFilename chose. Every step of such a session reads experts from the host,
// so a step that commits more tokens pays off more: where the resolver kept the default decoder (model.onnx) and the package
// ships the S=4 multi-draft graph model_s4.onnx beside it, that graph is taken. Shipping the file is the package's opt-in.
// The result is `target_filename` itself when
//  - the offload is not constrained;
//  - `target_filename` is not the default decoder model.onnx: a context-tier graph, the MTP-drafts graph, or a decoder the
//    package names differently stays as it is;
//  - the environment chose the graph: `context_request` (ORT_QWEN4_CONTEXT_LENGTH) or `mtp_drafts` (ORT_QWEN4_MTP_DRAFTS)
//    is not empty. That holds for any value, also "0" or one the resolver ignores, which is how to opt out of the preference
//    without removing the file;
//  - the package drives a DFlash2 drafter (`dflash2`): it verifies as many rows as its draft count asks for (7 drafts, 8 rows),
//    which the 4-row graph cannot serve;
//  - there are several request slots: they need a graph with compact state replay (state_update.* outputs), which the ring-bank
//    form of the S=4 graph lacks (ValidateQwen4BatchedTargetOutputs), so the decoder the package named stays;
//  - `exists` (as for ResolveQwen4TargetGraphFilename) does not know model_s4.onnx.
std::string SelectQwen4OffloadTargetGraph(const std::string& target_filename, const Qwen4MoeOffloadSettings& offload,
                                          const std::string& context_request, const std::string& mtp_drafts, bool dflash2,
                                          size_t request_slots, const std::function<bool(const std::string&)>& exists);

// Constants of the PackedQSAIndexer state conversion (key-norm weights, leading-RoPE tables) for the dense -> packed hand-off.
struct Qwen4QsaConstants {
  // fp32 scales per quantized-KV layer: one per channel of the 2 KV heads x 256 channels.
  static constexpr size_t kKvScaleCount = 512;
  struct Set {
    std::map<int, const uint8_t*> knorm;   // per QSA layer (bf16 [128])
    std::map<int, const uint8_t*> kscale;  // per QSA layer (fp32 [kKvScaleCount], optional for INT8/FP8 KV)
    std::map<int, const uint8_t*> vscale;  // per QSA layer (fp32 [kKvScaleCount], optional for INT8/FP8 KV)
    const uint8_t* cos{};                  // bf16 [max_pos, width]
    const uint8_t* sin{};
    size_t cos_rows{};
    size_t sin_rows{};
    int width{};
    // The values of kscale and vscale.
    std::map<int, std::vector<float>> host_kscale;
    std::map<int, std::vector<float>> host_vscale;
    void RequireRopePositions(size_t blocks, const char* set_name) const;
  };
  Qwen4QsaConstants(Qwen4Plane& plane, const std::filesystem::path& index_path, const std::filesystem::path& root,
                    void* stream);
  Set target, head;
  float epsilon{};

 private:
  PlaneBuffer buffer_;
};

// Throws a std::runtime_error naming `graph` unless the separate prefill quantizes the rows it hands off with the
// scales the target graph reads them with: `target` for its own caches, `head` for its "head." caches. A layer without
// a scale in the constants is left to the hand-off, which refuses it.
void ValidateQwen4PrefillKvScales(const std::string& graph, std::span<const Qwen4KvCacheLayerFormat> layers,
                                  const Qwen4QsaConstants::Set& target, const Qwen4QsaConstants::Set& head);

// Prompt & output n-gram suffix lookup drafter for multi-draft / hybrid DFlash2+lookup & MTP+lookup speculation.
struct Qwen4SuffixDrafter {
  static constexpr size_t kTableSize = 32768;
  static constexpr size_t kTableMask = kTableSize - 1;

  Qwen4SuffixDrafter() { Reset(); }

  void Reset() noexcept {
    tokens_.clear();
    std::fill(ngram5_pos_.begin(), ngram5_pos_.end(), -1);
    std::fill(ngram5_key_.begin(), ngram5_key_.end(), uint64_t{0});
    std::fill(ngram4_pos_.begin(), ngram4_pos_.end(), -1);
    std::fill(ngram4_key_.begin(), ngram4_key_.end(), uint64_t{0});
    std::fill(ngram3_pos_.begin(), ngram3_pos_.end(), -1);
    std::fill(ngram3_key_.begin(), ngram3_key_.end(), uint64_t{0});
    std::fill(ngram2_pos_.begin(), ngram2_pos_.end(), -1);
    std::fill(ngram2_key_.begin(), ngram2_key_.end(), uint64_t{0});
  }

  void AppendToken(int32_t tok) {
    const int32_t next_pos = static_cast<int32_t>(tokens_.size());
    const size_t n = tokens_.size();
    if (n >= 2) {
      const uint64_t k2 = Pack2(tokens_[n - 2], tokens_[n - 1]);
      const size_t slot2 = Hash64(k2) & kTableMask;
      ngram2_key_[slot2] = k2;
      ngram2_pos_[slot2] = next_pos;
    }
    if (n >= 3) {
      const uint64_t k3 = Pack3(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]);
      const size_t slot3 = Hash64(k3) & kTableMask;
      ngram3_key_[slot3] = k3;
      ngram3_pos_[slot3] = next_pos;
    }
    if (n >= 4) {
      const uint64_t k4 = Pack4(tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]);
      const size_t slot4 = Hash64(k4) & kTableMask;
      ngram4_key_[slot4] = k4;
      ngram4_pos_[slot4] = next_pos;
    }
    if (n >= 5) {
      const uint64_t k5 = Pack5(tokens_[n - 5], tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1]);
      const size_t slot5 = Hash64(k5) & kTableMask;
      ngram5_key_[slot5] = k5;
      ngram5_pos_[slot5] = next_pos;
    }
    tokens_.push_back(tok);
  }

  void AppendSpan(std::span<const int32_t> span) {
    tokens_.reserve(tokens_.size() + span.size());
    for (int32_t t : span) AppendToken(t);
  }

  int ProposeDrafts(int32_t pending_token, int max_drafts, int32_t* out_drafts, int min_ngram = 3) const noexcept {
    if (max_drafts <= 0 || out_drafts == nullptr || tokens_.empty()) return 0;
    const size_t n = tokens_.size();
    int32_t match_pos = -1;
    if (n >= 4) {
      const uint64_t k5 = Pack5(tokens_[n - 4], tokens_[n - 3], tokens_[n - 2], tokens_[n - 1], pending_token);
      const size_t slot5 = Hash64(k5) & kTableMask;
      if (ngram5_pos_[slot5] >= 0 && ngram5_key_[slot5] == k5) {
        match_pos = ngram5_pos_[slot5];
      }
    }
    if (match_pos < 0 && min_ngram <= 4 && n >= 3) {
      const uint64_t k4 = Pack4(tokens_[n - 3], tokens_[n - 2], tokens_[n - 1], pending_token);
      const size_t slot4 = Hash64(k4) & kTableMask;
      if (ngram4_pos_[slot4] >= 0 && ngram4_key_[slot4] == k4) {
        match_pos = ngram4_pos_[slot4];
      }
    }
    if (match_pos < 0 && min_ngram <= 3 && n >= 2) {
      const uint64_t k3 = Pack3(tokens_[n - 2], tokens_[n - 1], pending_token);
      const size_t slot3 = Hash64(k3) & kTableMask;
      if (ngram3_pos_[slot3] >= 0 && ngram3_key_[slot3] == k3) {
        match_pos = ngram3_pos_[slot3];
      }
    }
    if (match_pos < 0 && min_ngram <= 2 && !tokens_.empty()) {
      const uint64_t k2 = Pack2(tokens_[n - 1], pending_token);
      const size_t slot2 = Hash64(k2) & kTableMask;
      if (ngram2_pos_[slot2] >= 0 && ngram2_key_[slot2] == k2) {
        match_pos = ngram2_pos_[slot2];
      }
    }
    if (match_pos < 0 || static_cast<size_t>(match_pos) >= n) return 0;
    int count = 0;
    while (count < max_drafts && static_cast<size_t>(match_pos + count) < n) {
      out_drafts[count] = tokens_[match_pos + count];
      ++count;
    }
    return count;
  }

 private:
  static uint64_t Mix64(uint64_t h, int32_t v) noexcept {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
  static uint64_t Pack2(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
  }
  static uint64_t Pack3(int32_t a, int32_t b, int32_t c) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a) & 0x1FFFFFu) << 42) |
           (static_cast<uint64_t>(static_cast<uint32_t>(b) & 0x1FFFFFu) << 21) |
           static_cast<uint64_t>(static_cast<uint32_t>(c) & 0x1FFFFFu);
  }
  static uint64_t Pack4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    return Mix64(Mix64(Pack2(a, b), c), d);
  }
  static uint64_t Pack5(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) noexcept {
    return Mix64(Pack4(a, b, c, d), e);
  }
  static size_t Hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<size_t>(x);
  }

  std::vector<int32_t> tokens_;
  // Heap-backed so the drafter (about 1.5 MiB of tables) can live anywhere, including on a thread's stack.
  std::vector<int32_t> ngram5_pos_ = std::vector<int32_t>(kTableSize);
  std::vector<uint64_t> ngram5_key_ = std::vector<uint64_t>(kTableSize);
  std::vector<int32_t> ngram4_pos_ = std::vector<int32_t>(kTableSize);
  std::vector<uint64_t> ngram4_key_ = std::vector<uint64_t>(kTableSize);
  std::vector<int32_t> ngram3_pos_ = std::vector<int32_t>(kTableSize);
  std::vector<uint64_t> ngram3_key_ = std::vector<uint64_t>(kTableSize);
  std::vector<int32_t> ngram2_pos_ = std::vector<int32_t>(kTableSize);
  std::vector<uint64_t> ngram2_key_ = std::vector<uint64_t>(kTableSize);
};

// Owns every device-side object of one model. Graphs stay captured across Engines (see Qwen4GraphModel::AcquireDevice).
struct Qwen4GraphEngine final : Qwen4DecodeDevice {
  explicit Qwen4GraphEngine(Qwen4GraphModel& model);
  ~Qwen4GraphEngine() override;
  void Initialize(bool is_session_recreation);
  void ReleaseBindings();

  int Capacity() const override { return capacity_; }
  int ReservedTail() const override { return std::max(verify_rows_, kReservedTail); }
  int VerifyRows() const noexcept { return verify_rows_; }
  bool MtpEnabled() const override { return mtp_enabled_; }
  size_t MaxBatchSize() const override { return static_cast<size_t>(max_batch_); }
  void Reset() override;
  void Drain() noexcept override;
  void MarkContextFailed() noexcept override;
  bool ContextIsHealthy() const noexcept override;
  bool PrefixCachingEnabled() const override;
  bool ShouldCapturePrefix(size_t remaining) const override;
  std::shared_ptr<const Qwen4PrefixState> CapturePrefix() override;
  void RestorePrefix(const Qwen4PrefixState& state, std::span<const int32_t> tokens) override;

  // Ingests prompt tokens: by the dense chunked prefill session when prefill.enabled (FastAppend: the dense state continues
  // across chunks and is handed over to the decode state in BeginDecode), otherwise by S=2 graph steps (StepPrefill; the
  // fold graph runs muted, an odd tail commits one row). Per chunk both leave the prompt tokens in d_tokens_ /
  // prompt_tokens_, the target hidden row of every token in d_prompt_hidden_ (the head is prefilled from it), the hidden row
  // of the last token in d_last_hidden_ and its argmax in PendingToken().
  void PrefillChunk(std::span<const int32_t> tokens) override;
  int32_t PendingToken() const override { return pending_; }
  bool SupportsSampling() const override { return true; }
  void SetTokenSampler(size_t slot, TokenSampler sampler) override;
  void SetSampledDraftCallbacks(size_t slot, SampledDraftCallbacks callbacks) override;
  void SetTokenBudget(size_t slot, size_t tokens) override;
  int32_t SelectPendingToken(size_t slot) override;
  size_t PrefillChunkTokens() const override;
  void ExpectPrefillTokens(size_t total_tokens) override { run_hints_.ExpectPrefillTokens(total_tokens); }
  // The prompt length of the turn of `slot`, kept as the slot's own state and handed to ORT only by the Runs that ingest
  // that slot's prompt chunks (qwen4_ort_env.h).
  void ExpectPrefillTokensSlot(size_t slot, size_t total_tokens) override;
  void HintNextPrefillPle(std::span<const int32_t> next_tokens, int32_t ctx0, int32_t ctx1) override {
    pending_prefill_ple_tokens_.assign(next_tokens.begin(), next_tokens.end());
    pending_prefill_ple_ctx0_ = static_cast<int64_t>(ctx0);
    pending_prefill_ple_ctx1_ = static_cast<int64_t>(ctx1);
  }

  void BeginDecode(bool run_cycle) override;
  Qwen4CycleRecord WaitCycle() override;
  void Advance(const Qwen4CycleRecord& record, bool want_more) override;
  void CheckDecodeStatus() override;

  void ResetSlot(size_t slot) override;
  void PrefillChunkSlot(size_t slot, std::span<const int32_t> tokens) override;
  void PrefillChunksContiguous(size_t first_slot,
                               std::span<const std::span<const int32_t>> chunks) override;
  int32_t PendingTokenSlot(size_t slot) const override;
  void BeginDecodeSlot(size_t slot, bool want_more) override;
  void EnqueueBatchDecode(std::span<const size_t> active_slots) override;
  void WaitBatchDecode(std::span<const size_t> active_slots,
                       std::span<Qwen4CycleRecord> records) override;
  void AdvanceBatchDecode(std::span<const size_t> active_slots,
                          std::span<const Qwen4CycleRecord> records,
                          std::span<const Qwen4DecodeContinuation> continuation,
                          bool defer_next_cycle = false) override;

  double warmup_seconds{};
  double ple_register_seconds{};

 private:
  friend struct Qwen4GraphEngineTestPeer;
  struct PrefixState;
  static constexpr int kMaxBatch = Config::Model::Qwen4Graph::kMaxBatchSize;
  // The int64 control words of one request slot in ctl_ (the `state` of the plane's prep): the slots lie this far apart for
  // the plane, for the batched fold.ctl views and for every host access.
  static constexpr size_t kCtlWordsPerSlot = QWEN4_PLANE_CTL_WORDS_PER_SLOT;
  struct Bank {
    PlaneBuffer arena;
    std::map<std::string, std::unique_ptr<DevTensor>> tensors;  // keyed by input name (past_key_values.*)
  };
  struct Direction {
    std::unique_ptr<OrtIoBinding> binding;
    std::unique_ptr<OrtRunOptions> run_options;
    uint8_t* logits{};
    uint8_t* status{};
    uint8_t* tokens{};
    uint8_t* hidden{};
    size_t status_count{};
    uint8_t* auxiliary{};
    bool warmup_captured{};
  };
  struct RowInputs {  // fixed-address per-row-count inputs of the target
    std::map<std::string, std::unique_ptr<DevTensor>> tensors;
    uint8_t* input_ids{};
    uint8_t* inputs_embeds{};
    uint8_t* position_ids{};
    uint8_t* committed{};
    uint8_t* ple{};
    uint8_t* tree_parents{};  // int32 [rows] of a tree-capable target
    // Several slots: int32 row offsets [batch + 1], rows less one [batch] and rows [batch] of the slots, and what they hold.
    uint8_t* row_layout{};
    std::vector<int32_t> uploaded_layout;
  };
  struct HeadSession {
    int rows{};
    OrtSession* session{};
    SessionInfo info;
    std::map<std::string, std::unique_ptr<DevTensor>> tensors;  // own inputs/outputs
    uint8_t* tokens{};
    uint8_t* positions{};
    uint8_t* hidden{};
    uint8_t* committed{};
    uint8_t* next_token{};
    uint8_t* status{};
    size_t status_count{};
    Direction dirs[2];
  };

  void BuildTarget();
  void ConfigureActiveVerifyRows();
  void ClearActiveVerifyRowsAsync();
  void BuildStage0Target();
  void BuildHead();
  void BuildHeadState();
  void BuildHeadR2();
  void BuildFastPrefill();
  void ShutdownFastPrefillPipeline() noexcept;
  void EnsureKvPhysicalCapacity(size_t required_positions);
  void EnsureSlotKvPhysicalCapacity(int slot, size_t required_positions);
  // The same for positions that are not needed yet. Returns false and maps nothing if they do not fit.
  bool TryEnsureSlotKvPhysicalCapacity(int slot, size_t positions);
  // Maps the KV pages for the prompt chunk that ends at token `end` before it is launched. Every growth stalls the GPU
  // unless GrowKvForNextPromptChunk() hides it (grows_ahead). Without that, the whole announced prompt is mapped if it fits.
  void MapKvForPromptChunk(int slot, size_t end, size_t total_expected, bool grows_ahead);
  // Maps the KV pages of the prompt chunk after `ingested` tokens. Called while the GPU still computes the chunk before it,
  // which would otherwise have to finish first. Pages that do not fit are left to the next chunk.
  void GrowKvForNextPromptChunk(int slot, size_t ingested, size_t total_expected);
  // After a reset: gives back the pages that nothing uses. ShrinkKvPhysicalCapacity() keeps those of `kept_positions` in
  // every slot, and those that a slot uses.
  void ReleaseIdleKvPages();
  void ShrinkKvPhysicalCapacity(size_t kept_positions);
  // The positions of a slot that have pages once `positions` of them are needed.
  size_t KvWatermark(size_t positions) const;
  // Zeroes a tensor, or of a KV cache with pages only the first `positions` of every slot (of one slot).
  void ClearTensorData(DevTensor& tensor, size_t positions, void* stream);
  void ClearSlotTensorData(DevTensor& tensor, size_t slot, size_t slot_bytes, size_t positions, void* stream);

  // ---- prompt chunks that fit into the free device memory (prefill.min_chunk) ----
  // Larger chunks are faster but need more buffers, which the arena of the target session keeps. A long context needs that
  // memory for its KV pages, and the driver may page memory out instead of refusing an allocation, which makes every step many
  // times slower. So the engine measures the buffers at the start, chooses the chunk for each call by the memory that is
  // free, and lets a run of the target give the buffers back when the KV pages need them. For experts that all stay on the
  // one GPU; the offload has budgets of its own.
  struct PromptMemory {
    bool enabled{};
    Qwen4PromptBuffers buffers;
    size_t arena_bytes{};  // of the arena without the buffers of prompts
    bool release{};        // the next run of the target gives the buffers back
    std::unique_ptr<OrtRunOptions> release_run_options;
  } prompt_memory_;
  void MeasurePromptMemory();
  // The tokens of a target run for a prompt call, before which the slot must have the KV pages of `positions`.
  size_t PromptChunkTokens(int slot, size_t positions);
  // After KV pages were mapped for an answer.
  void KeepDeviceMemoryReserve();
  // The positions that need pages for a prompt call that ends at token `end` and the one after it, whose pages are mapped
  // while this one computes.
  size_t NextPromptPositions(size_t end, size_t total_expected) const;
  // The options for a target run that has to give the buffers back, or null.
  OrtRunOptions* TakeReleaseRunOptions();
  OrtRunOptions* PromptRunOptions();
  size_t FreeDeviceMemory() const;
  size_t TargetArenaBytes() const;  // 0: unknown
  size_t HeldPromptBytes() const;
  // The pages that a slot still lacks for `positions`.
  size_t KvBytesToMap(int slot, size_t positions) const;
  bool CanUseDevicePrefillEmbedding() const noexcept;
  void StepPrefill(std::span<const int32_t> tokens);
  std::vector<float> ReadLogits(const void* logits, ONNXTensorElementDataType type, size_t row);
  const uint8_t* CopyLogitsRowsToHost(const void* logits, size_t rows, size_t row_bytes, const char* what);
  uint8_t* EnsureLogitsHost(size_t rows, size_t row_bytes);
  void ConvertLogitsRow(const uint8_t* raw_row, ONNXTensorElementDataType type, std::vector<float>& out) const;
  void SaveSamplingLogits(OrtIoBinding& binding, size_t slot, size_t row);
  bool SampledDflashActive(int slot) const;
  void ClearSampledDraftState(int slot);
  void DraftSampledSlot(int slot, const uint8_t* features, size_t rows, size_t position, int32_t anchor);
  void EnqueueSampledStep(int slot);
  Qwen4CycleRecord WaitSampledStep(int slot);
  std::array<TokenSampler, kMaxBatch> token_samplers_;
  std::array<SampledDraftCallbacks, kMaxBatch> sampled_draft_callbacks_;
  std::array<std::vector<int32_t>, kMaxBatch> sampled_draft_tokens_;
  std::array<std::vector<std::vector<int32_t>>, kMaxBatch> sampled_draft_dist_indices_;
  std::array<std::vector<std::vector<float>>, kMaxBatch> sampled_draft_dist_probs_;
  std::array<bool, kMaxBatch> sampled_inflight_{};
  // ---- verify steps whose rows the host knows: trees, and chains of drafts sampled from their distributions ----
  // The plane takes the rows as kernel arguments and stores the results in host memory, so a step needs none of the small
  // copies and synchronizations that writing and reading control words takes. One request slot.
  struct HostRows {
    std::span<const int32_t> tokens, parents, depths;  // verify_rows_ entries each
    int active_rows{};                                 // for the active-row control word; 0: all rows count
    const Qwen4TreeRows* device{};                     // if set, the rows are there and the fields above are not used
    // A tree in device memory instead: tokens holds the root's token alone and the plane counts the active rows.
    const Qwen4DraftedTree* drafted{};
  };
  // At the start of decoding: reads the context of the prompt.
  void ReadHostContext();
  // Prepares the rows and brings the state that the host committed to the device. False when the plane cannot, because
  // its PLE table is staged: the caller then calls WriteHostState() and prepares the rows itself.
  bool PrepHostRows(const HostRows& rows);
  // After the target run: requests its status, the argmax tokens and, for a sampler, the logits of the first rows.
  void PublishHostRows(const Direction& direction, int sampled_rows);
  void SampleRowsOnDevice(const Direction& direction);
  // Waits for them and returns the argmax token of every row.
  const int64_t* WaitHostRows();
  // The logits of a row for the turn's sampler; they stay valid until the next call.
  LogitsRow HostRowLogits(int row);
  // Advances the context by the accepted tokens. The state on the device follows with the next step or WriteHostState().
  void CommitHostTokens(std::span<const int32_t> tokens);
  void WriteHostState();
  std::array<int64_t, 2> host_context_{};  // the two committed tokens before the pending one, the older one first
  int host_pending_updates_{0};            // accepted transitions the next step applies first (deferred updates)
  bool host_state_ahead_{false};           // of the control words, the context and the pending count on the device
  int64_t host_sequence_{0};               // of the step in flight (see Qwen4PlanePublishTreeFn)
  bool host_chain_inflight_{false};        // that step is a chain
  int host_top_logits_{0};                 // logits per row the device selects for it; 0: it copies whole rows
  const Direction* host_direction_{};
  PlaneHostBuffer host_result_;
  PlaneHostBuffer top_logits_;  // Qwen4TopLogits [verify_rows_]
  PlaneBuffer top_logits_workspace_;
  std::vector<std::pair<float, int32_t>> row_candidates_;
  std::vector<int32_t> row_tokens_;
  // ---- speculative tree (UBTree) verification: model.dflash2.tree_budget > 0, a target with tree_parent_ids ----
  // One request slot. Every step verifies the root (pending token) plus up to verify_rows_ - 1 tree nodes in
  // topological rows, walks the tree on the host (greedy: argmax rows; sampled: the request's sampler at each visited
  // node), compacts the accepted rows into a prefix (captures, QSA KV rows, drafter features), re-pools the QSA index
  // blocks the path closed and replays the path's transitions from the pre-step bank.
  uint8_t* TreeLinearParents(int64_t rows);
  int TreeDraftBudget() const;
  struct TreeProposal {
    std::vector<int32_t> tokens, parents, depths;
    std::vector<TargetTokenSelection> distributions;
    std::vector<float> log_probs, scores;  // of a deterministic tree (BuildUbTreeProposal)
  };
  TreeProposal BuildTreeProposal(Dflash2Lattice& lattice, int slot, int32_t anchor, size_t budget,
                                 uint64_t noise_key, size_t position);
  void DraftTreeSlot(const uint8_t* features, size_t rows, size_t position, int32_t anchor);
  // Leaves the tree in device memory: EnqueueTreeStep has the plane prepare its rows there (PrepDraftedTree, false when the
  // plane cannot) and WaitTreeStep takes it from host memory with the results (TakeDraftedTree). ReadDraftedTree reads it back
  // before the step instead.
  void DraftDspine2Tree(const uint8_t* features, size_t rows, int32_t anchor);
  bool PrepDraftedTree();
  void TakeDraftedTree();
  void ReadDraftedTree();
  void SetTreeRows(int32_t anchor, std::span<const int32_t> tokens, std::span<const int32_t> parents,
                   std::span<const int32_t> depths);
  // Drafts the tree below the pending token from its committed features and verifies it.
  void EnqueueNextTreeStep(const uint8_t* features, size_t rows, size_t position);
  // Verifies the tree of SetTreeRows or, with device_rows, the one that DraftTreeAhead built.
  void EnqueueTreeStep(bool device_rows = false);
  // Prepares the rows and the control words of a tree step; active_rows is 0 when all of them count. False when the
  // host had to help, because the PLE table is staged.
  bool PrepTreeRows(int active_rows);
  // Queues the state words, the context and the parents of a tree step whose n-gram rows the host gathers.
  void QueueStagedTreeState(int active_rows, void* parents_out);
  Qwen4CycleRecord WaitTreeStep();
  // Greedy steps: queues the walk of the step in flight, the drafter on the path that it accepts and the next tree, so
  // the device does not wait for the host at either end of the drafter. The host repeats the walk on its copy of the
  // tree.
  void DraftTreeAhead();
  void ReadDeviceTreeRows();
  // One node of a hybrid tree walk: returns the token after it and sets `child`, the index of the confirmed one (or -1).
  int32_t HybridTreeNodeStep(int slot, const LogitsRow& logits, std::span<const int32_t> tokens,
                             std::span<const TargetTokenSelection> distributions, std::span<const int> children,
                             int& child);
  // The sample of a row of the tree with the noise of its position.
  int32_t SampleWithSharedNoise(int row);
  int32_t SampleWithSharedNoise(int slot, const LogitsRow& logits, uint64_t key, int64_t position);
  // with_features: the drafter still needs the features of the path.
  void CommitTreePath(int source_bank, size_t committed_length, bool with_features);
  void BuildTreeCommitDescs();
  void CommitTreePath(int bank, int slot, size_t length, std::span<const int32_t> path, bool with_features);
  Qwen4TreeRowsDesc TreeKvRows(const std::string& name, const DevTensor& tensor, int slot) const;
  void BeginBatchTreeSlot(int slot);
  void DraftBatchTrees(std::span<const size_t> active_slots);
  // Gives the rows of every target pass to the best nodes of the trees of its slots.
  void ShareTreeRows(std::span<const size_t> active_slots, std::array<TreeProposal, kMaxBatch>& proposals);
  // Writes the rows of the slots first .. end - 1 where their target pass reads them.
  void SetRowLayout(RowInputs& in, int first, int end);
  void EnqueueBatchTrees(std::span<const size_t> active_slots);
  Qwen4CycleRecord WaitBatchTree(int slot);
  struct BatchTreeSlot {
    Qwen4TreeRows rows{};
    std::array<int64_t, 2> context{};
    std::vector<TargetTokenSelection> distributions;
    std::vector<int32_t> path;
    uint64_t noise_key{};
    size_t feature_rows{}, feature_position{};
    size_t step_row{};    // its first row in d_dflash_step_aux_
    int rows_per_slot{};  // its rows in the pass it joins
    int row_offset{};     // its first row there
    size_t token_budget{kMaxVerifyRows};
    int64_t sequence{};
    bool prompt_features{}, drafted{};
    bool sampled_on_device{};  // the step's result holds sampled tokens
  };
  std::array<BatchTreeSlot, kMaxBatch> batch_trees_;
  PlaneHostBuffer batch_tree_results_;
  bool tree_mode_{false};
  bool tree_inflight_{false};
  // sampled_proposal shared_noise: the noise of the running turn, drawn from its sampling generator.
  bool SharedNoiseActive(int slot = 0) const;
  // Whether the device samples the rows, so that the next tree can follow without the host.
  bool SharedNoiseOnDevice(int slot = 0) const;
  // Samples the rows of a target pass over the slots first .. end - 1 on the device, for the slots that SharedNoiseOnDevice allows.
  void SamplePassOnDevice(const Direction& direction, int first, int end);
  uint64_t sample_noise_key_{0};
  // The next tokens of the rows of the step in flight, on the device: argmax or sampled tokens.
  const void* step_tokens_{};
  bool sampled_on_device_{false};
  PlaneBuffer sampled_rows_;        // int64 [verify_rows_]
  PlaneBuffer sampled_row_logits_;  // Qwen4TopLogits [verify_rows_]
  bool tree_on_device_{false};      // the drafter's proposal is the tree of the step; tree_nodes_ is the most it can have
  PlaneHostBuffer tree_result_;     // Qwen4DraftedTree::result of the step
  int tree_nodes_{0};
  std::vector<int32_t> tree_tokens_;   // rows: [0] root, then the nodes; padding rows repeat the root token
  std::vector<int32_t> tree_parents_;  // rows: -1 for the root, padding rows hang off the root
  std::vector<int32_t> tree_depths_;
  // Accepted rows of the step to commit, root first; empty when that step was linear (a guided turn).
  std::vector<int32_t> tree_path_;
  bool tree_path_complete_{false};  // the walk ended where the target leaves the tree, not at a stop or the budget
  // The last tree that DraftTreeAhead built (Qwen4TreeRows) and its root, the pending token (int64). The host reads its
  // copy of a tree while the device may write the next one: a copy for even and one for odd sequence numbers.
  PlaneBuffer device_tree_rows_, device_tree_pending_;
  PlaneHostBuffer device_tree_copies_;
  int64_t device_tree_sequence_{0};
  int64_t device_tree_inflight_{0};           // the tree that the step in flight verifies; 0: one of SetTreeRows
  size_t tree_token_budget_{kMaxVerifyRows};  // SetTokenBudget: tokens the next walk may produce
  // Sampled turns: each node's proposal distribution (point mass for a deterministic child, the renormalized tail for
  // the sampled one), indexed by row - 1; empty when the tree is deterministic.
  std::vector<TargetTokenSelection> tree_distributions_;
  PlaneBuffer tree_linear_parents_;
  PlaneHostBuffer tree_desc_host_;  // uploads of tree_rows_descs_
  PlaneHostBuffer staged_tree_state_;  // uploads of QueueStagedTreeState
  // Per source bank: the captures of the target, the row sets that move with an accepted path (the captures, the KV rows
  // and the drafter features), as the device has them, and the QSA blocks to pool.
  std::vector<Qwen4TreeRowsDesc> tree_capture_descs_[2][kMaxBatch];
  std::vector<Qwen4TreeRowsDesc> tree_rows_descs_[2][kMaxBatch];
  PlaneBuffer tree_rows_descs_dev_[2][kMaxBatch];
  PlaneBuffer tree_pool_descs_dev_[2][kMaxBatch];
  size_t tree_desc_stride_{0};
  int tree_pool_count_{0};
  PlaneBuffer tree_qsa_constants_;  // float32: QSA key norms, then the indexer cos / sin rows (tree_qsa_constants.txt)
  uint64_t tree_steps_{0}, tree_accepted_{0}, tree_rows_{0};
  bool tree_shares_rows_{false};  // the slots of a target pass may have different numbers of rows
  bool tree_trims_rows_{false};  // drafts whose expected gain is below active_rows_cost_milli_ are not verified
  // ORT_QWEN4_TREE_PROFILE=1: host seconds of the tree phases (draft, enqueue, wait, commit), printed on Reset.
  bool tree_profile_{false};
  bool tree_profile_verbose_{false};
  double tree_seconds_[6]{};  // draft, enqueue, wait, commit | draft split: propose, build
  std::array<std::vector<float>, kMaxBatch> sampling_logits_;
  std::array<PlaneBuffer, kMaxBatch> sampled_logits_device_;
  PlaneHostBuffer logits_host_;  // pinned: see CopyLogitsRowsToHost
  size_t logits_host_bytes_{};
  void FastAppend(std::span<const int32_t> tokens);
  void FastAppendSlot(int slot, std::span<const int32_t> tokens);
  void FastAppendSlotsBatched(int first_slot, std::span<const std::span<const int32_t>> chunks);
  void FastHandoff(size_t slot_idx = 0);
  void FastHeadKvPrefill();
  void FastReset();
  void MutedPrefill(bool muted);
  void MutedPrefillSlot(int slot, bool muted);
  void MuteSlot(int slot);
  void ResetSlotIndexLengths(int slot);
  void CallHeadR2(const int64_t tokens[2], const int64_t positions[2], const uint8_t* hidden0, const uint8_t* hidden1,
                  int commit_rows);
  void HeadPrefillFold();
  void FoldFirstDraft();
  void ForceRejectDraft();
  void EnqueueFold();
  std::unique_ptr<DevTensor> MakeTensor(void* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type);
  DevTensor* NewDeviceTensor(std::map<std::string, std::unique_ptr<DevTensor>>& owner, const std::string& name,
                             std::vector<int64_t> shape, ONNXTensorElementDataType type);
  DevTensor* NewVmmOrDeviceTensor(std::map<std::string, std::unique_ptr<DevTensor>>& owner, const std::string& name,
                                  std::vector<int64_t> shape, ONNXTensorElementDataType type, size_t seq_axis,
                                  size_t seq_ratio, OrtMemoryInfo& mem_info, void* stream, int device,
                                  std::deque<PlaneBuffer>& fallback_owned);
  void Warmup();
  void Draft(const uint8_t* features, size_t rows, size_t position, int32_t anchor, bool propose);
  // True when the drafter reads the target's aux rows (DFlash2 or DSpine2).
  bool DraftsFromAux() const noexcept { return dflash_ != nullptr || dspine2_ != nullptr; }
  // DSpine2: ingests the committed aux rows of a chunk (propose == false) or drafts the next block from them. A
  // proposal reads two committed recurrent states, so the state updates have to be committed or deferred first.
  // `sampled`: the proposal goes to the host (the greedy path of a sampled step) rather than to the control words.
  void DraftDspine2(const uint8_t* features, size_t rows, int32_t anchor, bool propose, bool sampled);
  void CreateDspine2Drafter(bool is_session_recreation);
  void BindTargetCacheReaders();
  void ResetDraftKvRows();
  void WarmupDspine2();
  // `ahead`: the cycle in flight decides how many of the rows are committed and the anchor (see DraftAhead).
  void DraftSlot(int slot, const uint8_t* features, size_t rows, size_t position, int32_t anchor, bool propose,
                 bool ahead = false);
  // Queues the drafter step of the next cycle behind the greedy DFlash2 cycle in flight, before its result is known, so
  // that the device does not wait for the host in between. Advance() adopts the drafts; a caller that stops leaves them
  // unused.
  void DraftAhead();
  // Whether the next draft can be queued behind the step in flight: a greedy turn of one slot with captured graphs.
  bool CanDraftAhead() const;
  // Describes the start of a drafter step behind the step in flight, which has `rows` rows of features.
  Qwen4DraftStart PrepareDraftStart(int32_t* destination, std::span<const int32_t> templates, void* draft_features,
                                    const void* features, size_t rows);
  // Hands the queued work to the GPU. The sessions leave that to the engine (ep.cuda.defer_graph_submission), because
  // on Windows a step of several submissions waits for the scheduler at most of them: queue all of it, then submit
  // once.
  void SubmitQueuedWork() noexcept {
    if (plane_.submit) static_cast<void>(plane_.submit(stream_));  // an error shows up at the next checked call
  }
  // Submits when the scope ends: what a step has queued must not wait until the caller asks for its result.
  struct SubmitScope {
    Qwen4GraphEngine& engine;
    ~SubmitScope() { engine.SubmitQueuedWork(); }
  };
  // Drafts, one slot after the other, the slots whose previous cycle left aux rows behind (EnqueueBatchDecode).
  void DraftDeferredSlots(std::span<const size_t> active_slots);

  void PrepRow(int rows, int row, const void* tok, const void* pos, int add, const void* ctx_in, void* ctx_out);
  void PrepBatch(int batch, int first_slot = 0);
  Direction& BatchDirection(int first_slot, int batch, int phase);
  int BatchVerifyRows(int batch) const;  // verify rows per slot of a target pass over `batch` slots
  void RunTarget(int rows, int phase, const Qwen4PromptRunHints* prompt = nullptr);
  void RunTarget(Direction& direction, const Qwen4PromptRunHints* prompt = nullptr,
                 Qwen4SlotMask participants = Qwen4SlotBit(0));
  // Every ORT Run of the engine goes through here: it publishes the QMoE hints of run_hints_ for exactly this Run
  // (qwen4_ort_env.h) and attaches its per-run config entries (the warm-up flag) to `run_options`, which the Run may
  // share with the other Runs of its graph. `participants` are the slots the Run serves: only their notices are
  // published and consumed.
  void RunSession(OrtSession& session, OrtRunOptions* run_options, const OrtIoBinding& binding,
                  const Qwen4PromptRunHints* prompt = nullptr, Qwen4SlotMask participants = Qwen4SlotBit(0));
  void EnqueueVerify();
  void EnqueueStep();
  void EnqueueHead(int rows, const uint8_t* hidden_src);
  void HeadPrefill();
  void RunHeadOnce(HeadSession& head, int rows);
  void ClearHead();
  void ReplayStateUpdates(int src_bank, size_t kept_count);
  // Keeps the first kept_count rows of the verify step that read src_bank: replays them, or leaves the deferred ones to
  // the next step. A step of HostRows brings their count along itself (host_rows_follow).
  void CommitStateUpdates(int src_bank, size_t kept_count, bool host_rows_follow = false);
  // count: the pending rows of the next target run; -1 turns deferral off for it.
  void SetPendingStateUpdates(int count);
  // The same for one of several tree slots, whose verify passes always defer when the target can.
  bool DefersTreeSlots() const { return tree_mode_ && max_batch_ > 1 && deferred_state_updates_; }
  void SetSlotPendingStateUpdates(int slot, int count);
  DevTensor& StateUpdateTensor(const std::string& name, int bank) const;
  // Binds a pending_state_update* input for slots [first_slot, first_slot + batch) of a run that reads `bank`. Prompt
  // runs and batched chain decoding never defer. Returns false for any other input.
  bool BindPendingStateUpdateInput(OrtIoBinding& binding, const std::string& name, int first_slot, int batch, int bank,
                                   bool may_defer);
  void ReplayStateUpdatesSlot(int src_bank, int slot, size_t kept_count);
  Qwen4CycleRecord WaitCycleSlot(int slot);
  // Spins until the device has stored `sequence`, the last word of a result, in host memory.
  void WaitForSequence(volatile const int64_t* word, int64_t sequence, int slot);
  void CheckDeviceStatus(const char* where, const Direction* dir);
  int64_t ReadCtl(int index);
  void WriteCtl(int first, std::span<const int64_t> values);
  int64_t ReadCtlSlot(int slot, int index);
  void WriteCtlSlot(int slot, int first, std::span<const int64_t> values);
  void EnsureStoreKvCapacity(size_t needed_positions);
  void ShrinkStoreKvCapacityToFloor();
  // Makes offloaded experts leave the GPU until `new_bytes` for the elastic KV store and a headroom for the buffers of
  // prompts are free.
  void EnsureExpertFreeVram(uint64_t new_bytes, uint64_t headroom);
  void NoteReleasedQMoEBytes(uint64_t bytes);
  void SyncStream();

  uint8_t* ctl_slot(int slot) const { return ctl_.data() + static_cast<size_t>(slot) * kCtlWordsPerSlot * sizeof(int64_t); }
  uint8_t* ctx_commit_slot(int slot) const { return ctx_commit_.data() + static_cast<size_t>(slot) * 2 * sizeof(int64_t); }
  uint8_t* ctx_a_slot(int slot) const { return ctx_a_.data() + static_cast<size_t>(slot) * kFoldCtxAWords * sizeof(int64_t); }
  uint8_t* ctx_b_slot(int slot) const { return ctx_b_.data() + static_cast<size_t>(slot) * 2 * sizeof(int64_t); }
  int64_t* result_ring_slot(int slot) const { return result_host_ + static_cast<size_t>(slot) * kRing * 8; }
  uint8_t* d_tokens_slot(int slot) const { return d_tokens_.data() + static_cast<size_t>(slot) * token_slots_ * sizeof(int64_t); }
  uint8_t* d_dflash_prompt_slot(int slot) const {
    return d_dflash_prompt_.data() + static_cast<size_t>(slot) * dflash_prompt_slot_rows_ * dflash_width_ * 2;
  }
  uint8_t* d_dflash_step_aux_slot(int slot) const {
    return d_dflash_step_aux_.data() + static_cast<size_t>(slot) * verify_rows_ * dflash_width_ * 2;
  }
  uint8_t* past_pos_slot(int slot) const { return past_pos_ + static_cast<size_t>(slot) * static_cast<size_t>(capacity_) * sizeof(int64_t); }
  static const Request* SlotRequestKey(int slot) { return reinterpret_cast<const Request*>(static_cast<uintptr_t>(slot + 1)); }

  Qwen4GraphModel& model_;
  Qwen4Plane& plane_;
  void* stream_{};
  std::unique_ptr<OrtMemoryInfo> memory_info_;
  const int capacity_;
  const int vocab_;
  int max_batch_{1};
  size_t token_slots_{};
  int hidden_width_{};
  int ple_width_{};
  int ple_layer_{};
  bool ple_staged_{false};
  size_t status_count_{};
  std::vector<std::string> status_labels_;
  bool mtp_enabled_{};
  bool prefill_head_{};
  bool fold_{};
  bool force_reject_{};  // test hook (ORT_QWEN4_FORCE_REJECT): every draft is replaced before its verify
  bool compact_state_updates_{false};
  int state_update_capacity_{0};
  int verify_rows_{2};  // rows verified per target forward pass (2 = 1 draft, 3 = 2 drafts, 4 = 3 drafts, 8 = 7 drafts)
  int active_verify_rows_{0};
  int active_rows_floor_{0};
  int active_rows_margin_{0};
  int active_rows_cost_milli_{0};  // Qwen4ActiveVerifyRowsPolicy::param_milli
  int active_rows_rule_mode_{0};   // Qwen4DflashRule: 0 = raw_rate, 1 = cal_rate, 2 = cal_curve
  bool active_rows_inflight_{false};
  // Whether the cycle in flight copies its selected row count to stage_host_[16]: only the margin feedback and the
  // opt-in statistics read it, so the default full-GPU policy (margin 0) queues no extra device-to-host copy.
  bool active_rows_readback_inflight_{false};
  // Opt-in (tests): count the cycles below. Enabling it reads back the selected row count of every trimmed cycle.
  bool active_rows_stats_enabled_{false};
  // Cycles that ran with a device-selected verify window while the statistics were enabled: how many, how many computed
  // fewer than verify_rows_ rows, the selected rows summed, and how many committed fewer tokens than they selected.
  struct ActiveVerifyRowsStats {
    size_t cycles{};
    size_t trimmed_cycles{};
    size_t selected_rows{};
    size_t rejected_cycles{};
  };
  ActiveVerifyRowsStats active_rows_stats_;
  bool log_live_batch_runs_{false};
  using RegisterHostReadyFn = int (*)(const void* input, const uint32_t* ready);
  struct UnregisterHostReady {
    RegisterHostReadyFn set{};
    void operator()(const void* input) const noexcept { set(input, nullptr); }
  };
  PlaneHostBuffer mapped_verify_ple_;
  std::unique_ptr<const void, UnregisterHostReady> verify_ple_registration_{nullptr, UnregisterHostReady{}};
  uint32_t* verify_ple_ready_{};
  int num_banks_{Qwen4DecodeLedger::kBanks};
  static constexpr int kBanks = Qwen4DecodeLedger::kBanks;
  static constexpr int kMaxBanks = 5;
  static constexpr int kMaxVerifyRows = 8;
  static_assert(kMaxBanks <= kQwen4GraphIdMaxPhases && kMaxVerifyRows <= kQwen4GraphIdMaxRows &&
                    kMaxBatch <= kQwen4GraphIdMaxBatch,
                "every (row count, ring phase, request slots) of the decode graphs needs a CUDA graph id");
  static_assert(kMaxBatch <= QWEN4_PLANE_MAX_PREP_BATCH && kMaxVerifyRows <= QWEN4_PLANE_MAX_PREP_ROWS,
                "the plane prepares every slot and row of a step in one call");
  static_assert(static_cast<size_t>(kMaxBatch) <= Qwen4OrtRunHints::kMaxSlots,
                "every request slot needs a bit in the slot mask of a Run");
  static constexpr int kFoldCtlWords = static_cast<int>(kCtlWordsPerSlot);  // int64 words of ctl_ per slot
  static constexpr int kFoldCtxCommitWords = 2;                             // int64 words of ctx_commit_ per slot
  // int64 words of ctx_a_ per slot (the n-gram contexts of the verify rows, 2 per row): always the room of the largest row
  // count, so that the stride does not depend on verify_rows_. It is the stride that the plane's batched prep writes slot
  // s at, that ctx_a_slot() and the per-slot views use, and that SpeculativePrefixCommit derives from the size of its
  // prefixes input (words / slots), which is why the batched view of fold.ctx_a spans every slot at this width.
  static constexpr int kFoldCtxAWords = 2 * kMaxVerifyRows;
  static_assert(kFoldCtxAWords == QWEN4_PLANE_CTX_WORDS_PER_SLOT,
                "the prep kernels write the contexts of slot s at s * QWEN4_PLANE_CTX_WORDS_PER_SLOT");
  static constexpr int kRing = 64;
  static constexpr int kArgmaxBlocks = 16;

  std::unique_ptr<StateCheckpointDescription> state_description_;
  void DescribeState();
  struct MappedStoreBuffer {
    Qwen4Plane* plane{};
    void* host_ptr{};
    uint8_t* dev_ptr{};
    size_t bytes{};
    MappedStoreBuffer() = default;
    ~MappedStoreBuffer() {
      if (plane && host_ptr) plane->host_free(host_ptr);
    }
    MappedStoreBuffer(MappedStoreBuffer&& o) noexcept
        : plane{o.plane}, host_ptr{o.host_ptr}, dev_ptr{o.dev_ptr}, bytes{o.bytes} {
      o.plane = nullptr;
      o.host_ptr = nullptr;
      o.dev_ptr = nullptr;
      o.bytes = 0;
    }
    MappedStoreBuffer& operator=(MappedStoreBuffer&& o) noexcept {
      if (this != &o) {
        if (plane && host_ptr) plane->host_free(host_ptr);
        plane = o.plane;
        host_ptr = o.host_ptr;
        dev_ptr = o.dev_ptr;
        bytes = o.bytes;
        o.plane = nullptr;
        o.host_ptr = nullptr;
        o.dev_ptr = nullptr;
        o.bytes = 0;
      }
      return *this;
    }
    MappedStoreBuffer(const MappedStoreBuffer&) = delete;
    MappedStoreBuffer& operator=(const MappedStoreBuffer&) = delete;
  };
  // Declared before `store_` so `DevTensor` views release before the pinned host allocations they alias.
  std::map<std::string, MappedStoreBuffer> store_host_;
  bool kv_streaming_{false};
  // target state
  std::map<std::string, std::unique_ptr<DevTensor>> store_;                 // in-place KV / positions
  std::map<std::string, std::unique_ptr<DevTensor>> shared_;                // index_key buffers
  std::map<std::string, std::unique_ptr<DevTensor>> state_update_tensors_;  // compact state_update.* outputs
  // Deferred state updates: a target with the inputs pending_state_update.<layer>.* and pending_state_update_count
  // applies the accepted transitions of a verify step at the start of the next one instead of having the plane replay
  // them. The captures of these states alternate between two buffers (state_update_tensors_ for bank 0, these for bank
  // 1).
  std::map<std::string, std::unique_ptr<DevTensor>> state_update_alternate_tensors_;
  // int32 words: the count the decode graph reads, -1, 0, 1, .., kMaxVerifyRows, then -1 for every slot.
  PlaneBuffer pending_counts_;
  bool deferred_state_updates_{false};    // the target has the pending inputs
  bool deferral_active_{false};           // the running decode defers its updates
  int replay_deferred_generic_count_{0};  // trailing generic descriptors that deferral makes unnecessary
  std::map<std::string, size_t> store_slot_bytes_;
  std::map<std::string, size_t> shared_slot_bytes_;
  std::map<std::string, size_t> bank_slot_bytes_;
  std::map<std::string, size_t> su_slot_bytes_;
  std::map<std::string, std::vector<int64_t>> store_slot_shape_;
  std::map<std::string, std::vector<int64_t>> shared_slot_shape_;
  bool symbolic_index_capacity_{true};  // the target graph accepts index_key buffers of any capacity
  // Two-GPU prompts keep the capacity of the slot.
  std::vector<int64_t> PromptIndexKeyShape(const std::string& name, size_t end) const;
  std::map<std::string, std::vector<int64_t>> bank_slot_shape_;
  std::map<std::string, std::vector<int64_t>> su_slot_shape_;
  PlaneBuffer replay_descs_dev_[2];
  PlaneBuffer slot_replay_descs_dev_[2][kMaxBatch];
  // The (source, destination) lengths of every indexer layer of a slot, as bank 0 -> bank 1 replays them.
  std::vector<int32_t*> slot_index_lengths_[kMaxBatch];
  int replay_fast_count_{0};
  int replay_generic_count_{0};
  int replay_fast_blocks_{0};
  std::map<int, Qwen4StateReplayDesc> recurrent_replay_descs_[2];  // per source bank and layer, of slot 0
  Bank banks_[kMaxBanks + 1];                                      // last = scratch sink for S=1 present_mid
  RowInputs inputs_[kMaxVerifyRows];
  Direction dirs_[kMaxVerifyRows][kMaxBanks];  // [rows-1][phase]
  RowInputs batch_inputs_[kMaxBatch];
  Direction batch_dirs_[kMaxBatch][kMaxBatch][kMaxBanks];  // [first slot][batch size - 1][phase]
  std::vector<std::unique_ptr<DevTensor>> output_tensors_;
  std::vector<std::unique_ptr<DevTensor>> head_views_;
  std::deque<PlaneBuffer> owned_;  // individually allocated tensors
  std::map<std::string, PlaneElasticKvBuffer> elastic_store_kv_;
  std::map<std::string, PlaneElasticKvBuffer> elastic_shared_index_;
  size_t elastic_store_heads_per_slot_{0};
  size_t initial_kv_positions_{0};
  size_t mapped_kv_positions_{0};
  size_t mapped_index_positions_{0};
  uint64_t released_qmoe_bytes_{0};
  size_t max_dirty_kv_positions_{0};
  size_t max_warmed_prefill_chunk_{0};
  const Direction* slot_inflight_dirs_[kMaxBatch]{};
  size_t slot_target_group_[kMaxBatch]{};

  // control block / plane buffers
  PlaneBuffer ctl_, ctx_commit_, ctx_a_, ctx_b_, scratch_i32_, part_v_, part_i_, params_dev_;
  PlaneBuffer d_tokens_, d_arange64_, d_arange32_, d_prompt_hidden_, d_last_hidden_;
  PlaneHostBuffer result_ring_;  // pinned: the device publishes one 8-word record per cycle, the host spins on word 0
  PlaneHostBuffer stage_;        // pinned staging words for control-block reads/writes
  int64_t* result_host_{};
  int64_t* stage_host_{};
  static constexpr size_t kDraftInputBuffers = 4;  // more than the drafter steps that can be in flight
  PlaneHostBuffer draft_inputs_;                   // pinned: the input templates of DraftAhead, used in turn
  size_t draft_input_index_{};
  PlaneBuffer draft_kv_rows_;  // Qwen4DraftStart::kv_rows, when the drafter reads the target's KV cache
  PlaneHostBuffer draft_kv_rows_host_;
  std::unique_ptr<OrtValue> draft_kv_rows_value_;
  bool draft_kv_rows_in_order_{};
  bool drafted_ahead_{};
  std::unique_ptr<Qwen4PleTable> ple_;
  std::vector<int64_t> pending_prefill_ple_tokens_;
  int64_t pending_prefill_ple_ctx0_{0};
  int64_t pending_prefill_ple_ctx1_{0};
  uint8_t* past_pos_{};

  // head
  HeadSession head_[2];  // [0] = S=1, [1] = S=2
  std::map<std::string, std::unique_ptr<DevTensor>> head_store_;
  struct HeadBank {
    PlaneBuffer arena;
    std::map<std::string, std::unique_ptr<DevTensor>> tensors;
  } head_banks_[kMaxBanks];  // two ping-pong banks (S=1/S=2 head sessions) or the ring phases (fold)
  int head_length_{};
  int head_turn_{};
  int head_cur_{};  // fold: head ring phase

  // fold: the decoder session is the fold model (verify + head + glue, one graph launch per cycle); the standalone R=2 head
  // session serves the prompt context (pair calls) and the first draft
  struct HeadR2Session {
    OrtSession* session{};
    SessionInfo info;
    std::map<std::string, std::unique_ptr<DevTensor>> tensors;
    uint8_t* tokens{};
    uint8_t* positions{};
    uint8_t* hidden{};
    uint8_t* committed{};
    uint8_t* next_token{};
    uint8_t* status{};
    size_t status_count{};
    Direction dirs[kMaxBanks];
  } head_r2_;
  std::map<std::string, std::unique_ptr<DevTensor>> fold_tensors_;  // fold.* inputs (device control block); the state outputs bind to the same tensors
  PlaneBuffer fold_ptrs_;

  // fast prefill (dense session + hand-off + batched head KV prefill, or unified target/head_r2 prefill); null when not configured
  struct FastPrefillState {
    bool unified{};
    OrtSession* dense{};
    SessionInfo dense_info;
    std::vector<std::string> dense_inputs, dense_outputs;
    OrtSession* head_kv{};
    SessionInfo head_kv_info;
    int chunk{8192};
    int min_chunk{8192};  // equal to chunk unless chunks adapt to the free memory (see PromptMemory)
    Qwen4QsaConstants* consts{};

    PlaneBuffer ones, idx, ples, raw_keys, scratch;  // ones: attention mask; idx: logits_indices; ples: PLE rows of a chunk
    PlaneBuffer batch_ids, batch_pos, batch_aux;     // contiguous [B_p, m] inputs & aux buffer for multi-slot prefill
    PlaneHostBuffer batch_stage;                     // pinned host staging buffer for batched metadata & next_tokens
    PlaneBuffer embeds;                              // device buffer for embedding output [B_p, m, hidden_width_]
    PlaneHostBuffer embeds_host;                     // pinned host staging buffer when CPU embedding.onnx fallback is used
    std::deque<PlaneBuffer> zero_buffers;
    std::map<std::string, std::unique_ptr<OrtValue>> initial;  // zero-length / zero initial states of the dense model
    std::map<std::string, std::unique_ptr<OrtValue>> states;   // dense `past` inputs (outputs of the previous chunk)
    size_t dense_length{};
    std::unique_ptr<OrtValue> logits;  // logits row of the last chunk
    std::unique_ptr<OrtRunOptions> run_options;
    std::unique_ptr<OrtRunOptions> no_wait_run_options;  // returns once the chunk is launched
    // Two-GPU unified prefill stage-0 buffers & bridge
    OrtSession* stage0_dense{};
    SessionInfo stage0_dense_info;
    std::vector<std::string> stage0_inputs, stage0_outputs;
    PlaneBuffer stage0_tokens, stage0_arange64, stage0_ones, stage0_idx, stage0_ples, stage0_embeds, stage0_scratch;
    PlaneBuffer stage0_bridge_out, stage1_bridge_in;
    std::vector<size_t> prefill_bridge_offsets;
    size_t prefill_bridge_total_bytes{};
    // Double-buffered inter-chunk two-GPU prefill overlap state (Stage 0 chunk c+1 || Stage 1 chunk c)
    PlaneBuffer pipe_ple_ctx;
    PlaneBuffer pipe_idx[2], pipe_ples[2], pipe_embeds[2];
    PlaneBuffer pipe_stage0_tokens[2], pipe_stage0_idx[2], pipe_stage0_ples[2], pipe_stage0_embeds[2];
    PlaneBuffer pipe_stage0_bridge_out[2], pipe_stage1_bridge_in[2];
    PlaneEvent ev_s0_inputs_ready[2];
    PlaneEvent ev_s0_bridge_ready[2];
    // embeds_host is read by the asynchronous Stage 0 embedding upload: it is refilled only after that upload ran.
    PlaneEvent ev_s0_embeds_uploaded;
    Qwen4PinnedUploadFence embeds_host_fence;
    std::unique_ptr<OrtRunOptions> stage0_run_options;
    std::mutex s0_worker_mu;
    std::condition_variable s0_worker_cv;
    std::condition_variable s0_done_cv;
    std::function<void()> s0_task;
    std::exception_ptr s0_error;
    bool s0_busy{false};
    bool s0_stop{false};
    std::thread s0_worker;

    // Joins the Stage 0 worker, so a state that is dropped (also while an exception unwinds setup) never destroys a
    // joinable std::thread.
    void StopWorker() noexcept {
      if (!s0_worker.joinable()) return;
      {
        std::lock_guard<std::mutex> lk(s0_worker_mu);
        s0_stop = true;
      }
      s0_worker_cv.notify_all();
      s0_worker.join();
    }
    FastPrefillState() = default;
    FastPrefillState(const FastPrefillState&) = delete;
    FastPrefillState& operator=(const FastPrefillState&) = delete;
    ~FastPrefillState() { StopWorker(); }
  };
  std::unique_ptr<FastPrefillState> fast_;

  // Optional Stage 0 (first-part GPU) state when model_.dual_gpu_ is enabled.
  struct Stage0TargetState {
    int device_id{-1};
    void* stream{};
    OrtMemoryInfo* memory_info{};
    PlaneEvent ev_inputs_ready;
    PlaneEvent ev_stage0_done;
    std::map<std::string, std::unique_ptr<DevTensor>> store;
    std::map<std::string, std::unique_ptr<DevTensor>> shared;
    std::map<std::string, std::unique_ptr<DevTensor>> state_update_tensors;
    std::map<std::string, size_t> store_slot_bytes;
    std::map<std::string, size_t> shared_slot_bytes;
    std::map<std::string, size_t> bank_slot_bytes;
    std::map<std::string, size_t> su_slot_bytes;
    std::map<std::string, std::vector<int64_t>> store_slot_shape;
    std::map<std::string, std::vector<int64_t>> shared_slot_shape;
    std::map<std::string, std::vector<int64_t>> bank_slot_shape;
    std::map<std::string, std::vector<int64_t>> su_slot_shape;
    PlaneBuffer slot_replay_descs_dev[2][kMaxBatch];
    std::vector<int32_t*> slot_index_lengths[kMaxBatch];
    int replay_fast_count{0};
    int replay_generic_count{0};
    int replay_fast_blocks{0};
    Bank banks[kMaxBanks + 1];
    RowInputs inputs[kMaxVerifyRows];
    Direction dirs[kMaxVerifyRows][kMaxBanks];
    PlaneBuffer row_dyn_arena[kMaxVerifyRows];
    PlaneBuffer bridge_out_arena[kMaxVerifyRows];
    PlaneBuffer bridge_in_arena[kMaxVerifyRows];  // allocated on Stage 1 GPU
    size_t row_dyn_bytes[kMaxVerifyRows]{};
    size_t bridge_bytes[kMaxVerifyRows]{};
    std::vector<std::unique_ptr<DevTensor>> output_tensors;
    std::deque<PlaneBuffer> owned;
  };
  std::unique_ptr<Stage0TargetState> stage0_;
  PlaneBuffer stage1_row_dyn_arena_[kMaxVerifyRows];
  int stage1_device_id_{0};
  int active_target_rows_{0};
  int active_target_phase_{0};
  std::shared_ptr<Dflash2Model> dflash_model_;
  std::unique_ptr<Dflash2Drafter> dflash_;
  std::unique_ptr<Dspine2Drafter> dspine2_;  // set instead of dflash_ by a model.dspine2 package
  // [bank][GatedDeltaNet tap]: the recurrent state of Dspine2Drafter::kGdnLayers in the banks of the target
  std::array<std::array<const uint8_t*, Dspine2Drafter::kGdnLayers.size()>, 2> dspine2_states_{};
  // A step that defers its state updates commits these two states for the drafter alone: per source bank the replay into the
  // drafter's buffers, and the accepted transitions of the last step (0: the bank holds the committed states).
  PlaneBuffer dspine2_replay_descs_[2];
  int dspine2_deferred_updates_{0};
  PlaneBuffer d_dflash_prompt_;
  size_t dflash_prompt_slot_rows_{};  // rows one slot's slice of d_dflash_prompt_ holds (Qwen4DflashPromptSlotRows)
  PlaneBuffer d_dflash_step_aux_;     // aux rows of the verify steps, verify_rows_ per slot
  // Which prompt chunks the drafter ingests, one per slot (slot 0 serves the single-slot calls); the window is set with dflash_
  Qwen4DflashPromptFeatures slot_dflash_prompt_[kMaxBatch];
  size_t dflash_width_{kQwen4DflashFeatureWidth};

  // host state
  Qwen4DecodeLedger ledger_;
  std::vector<Qwen4DecodeLedger> slot_ledgers_;
  int bank_phase_{0};
  bool slot_draft_shared_[kMaxBatch]{};
  uint64_t slot_seq_[kMaxBatch]{};
  int32_t slot_pending_[kMaxBatch]{};
  size_t slot_deferred_aux_rows_[kMaxBatch]{};
  size_t slot_deferred_aux_pos_[kMaxBatch]{};
  bool slot_decode_started_[kMaxBatch]{};
  bool slot_muted_[kMaxBatch]{};
  Qwen4SuffixDrafter suffix_drafter_;
  int suffix_lookup_mode_{0};  // 0=off, 1=always prefer suffix match, 2=fallback on prior draft reject, 3=hybrid with DFlash2
  bool vmm_kv_enabled_{false};
  size_t vmm_initial_kv_tokens_{8456};
  size_t mapped_kv_watermark_{0};
  std::vector<size_t> slot_mapped_kv_watermarks_;
  bool grow_kv_ahead_{false};  // unified prompt runs map the pages of the next chunk
  size_t baseline_stage1_vmm_bytes_{0};
  size_t baseline_stage0_vmm_bytes_{0};
  uint64_t seq_{};
  bool inflight_{};
  bool decode_started_{};
  bool keep_hidden_{};
  int32_t pending_{};
  std::vector<int32_t> prompt_tokens_;
  const uint8_t* last_hidden_ptr_{};  // hidden output of the last cycle (rows h0, h1)
  Qwen4OrtRunHints run_hints_;        // per slot: what the ORT QMoE kernels are told with each Run (qwen4_ort_env.h)
  std::unique_ptr<OrtRunOptions> offload_warmup_run_options_;
};

struct Qwen4GraphModel : Model {
  Qwen4GraphModel(std::unique_ptr<Config> config, OrtEnv& ort_env);
  ~Qwen4GraphModel() override;

  // The Engine API is the only way to run this model.
  std::unique_ptr<State> CreateState(DeviceSpan<int32_t> sequence_lengths, const GeneratorParams& params) const override;

  // Leases the device engine to one Engine at a time (it owns the captured graphs, the KV store and the bank ring). The
  // lease drains the device when released and keeps the model alive. Throws when another Engine holds it.
  std::shared_ptr<Qwen4DecodeDevice> AcquireDevice();
  void PoisonExecutionContext() noexcept { context_healthy_.store(false); }
  bool IsExecutionContextHealthy() const noexcept { return context_healthy_.load(); }
  const BackendCapabilities& ResolvedBackendCapabilities() const noexcept { return resolved_capabilities_; }
  bool TargetCommitUsesActiveRows() const noexcept { return target_commit_uses_active_rows_; }

  // The CPU embedding table that PrepRow gathers rows from (data is null when the model has none; see embed_mapping_).
  Qwen4EmbeddingTable EmbeddingTable() const;

  // Declaration order = reverse destruction order: the engine and the sessions go first, then the shared weights / constants
  // they were given, then the plane library.
  NativeDeviceMemoryBudget memory_budget_;
  std::unique_ptr<Qwen4Plane> plane_;
  bool vmm_kv_enabled_{false};
  size_t vmm_initial_kv_tokens_{8456};
  uint64_t single_gpu_elastic_reclaim_bytes_{0};
  bool qmoe_yields_to_kv_{false};  // QMoE experts release memory when the elastic KV store grows
  Qwen4OrtSetElasticReclaimFn ort_set_elastic_reclaim_fn_{nullptr};
  bool dual_gpu_{false};
  Qwen4ExpertPlacement expert_placement_{Qwen4ExpertPlacement::kUnknown};
  std::optional<Qwen4GraphLimits> target_limits_;  // declared by the target graph
  int stage0_device_id_{-1};
  int stage1_device_id_{0};
  // Destroyed after the Stage 0 session (declared below), also when the constructor throws after creating it.
  PlaneStream stage0_stream_;
  std::unique_ptr<OrtMemoryInfo> stage0_memory_info_;
  std::unique_ptr<OrtSessionOptions> stage0_session_options_;
  Qwen4DualGpuSplitPlan split_plan_{};
  std::vector<Qwen4BridgeTensorSpec> bridge_specs_;
  std::vector<std::byte> stage0_model_bytes_, stage1_model_bytes_;
  std::unique_ptr<Qwen4WeightPool> pool_;
  std::unique_ptr<Qwen4FileMapping> embed_mapping_;
  bool embed_is_int8_{false};
  std::vector<std::unique_ptr<OrtValue>> embed_values_;
  std::vector<std::unique_ptr<OrtValue>> stage0_embed_values_;
  std::unique_ptr<OrtSessionOptions> embedding_session_options_;
  std::unique_ptr<OrtSession> session_embedding_;
  std::unique_ptr<OrtRunOptions> embedding_run_options_;
  std::unique_ptr<Qwen4QsaConstants> qsa_constants_;
  std::unique_ptr<OrtSession> session_target_stage0_;
  SessionInfo stage0_session_info_;
  std::unique_ptr<OrtSession> session_target_;
  std::unique_ptr<OrtSessionOptions> head_session_options_;
  std::unique_ptr<OrtSession> session_head_s1_, session_head_s2_;
  std::unique_ptr<OrtSessionOptions> head_r2_session_options_, dense_session_options_, head_kv_session_options_;
  std::unique_ptr<OrtSession> session_head_r2_, session_dense_, session_head_kv_;
  std::optional<int64_t> target_head_rows_;
  int kv_hot_cache_tokens_{0};
  int streamed_qsa_layers_{0};
  bool cptc_kv_cache_{false};
  std::unique_ptr<Qwen4GraphEngine> engine_;
  std::shared_ptr<PrefixSnapshotCache> prefix_snapshot_cache_;
  std::shared_ptr<const std::thread::id> engine_thread_;

  void RunCpuEmbedding(const int64_t* ids_host, size_t num_tokens, void* dst_host) const;

 private:
  void DestroyDecodeState();
  void InitializeDecodeState(bool is_session_recreation = false);
  void RecreateCapturedSessions();
  void ValidateTargetKvCacheLayouts() const;
  // The KV cache layers of a package graph (nullopt when it cannot be read). A recreated session opens the package
  // file, because the bytes a caller supplied for the first session need not outlive model construction. `options` are
  // those of the session that runs the graph: they can name the external data folder of caller-supplied bytes.
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadKvCacheLayers(const std::string& filename,
                                                                        bool is_session_recreation,
                                                                        const Config::SessionOptions& options) const;
  // Marks static scales as unknown when the weight pool or a GGUF mapping replaces the initializer the graph stores.
  void ForgetReplacedKvScales(std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) const;
  static Qwen4KvCacheContract KvCacheContractOf(OrtSession& session,
                                                std::optional<std::vector<Qwen4KvCacheLayerFormat>> layers);
  // Creates the single-GPU target session from the package path and records the SpeculativePrefixCommit opt-in of the
  // graph it loaded.
  std::unique_ptr<OrtSession> CreateTargetSession(OrtEnv& ort_env, const std::string& filename,
                                                  bool is_session_recreation);
  bool target_commit_uses_active_rows_{false};
  std::string target_filename_, head_s1_filename_, head_s2_filename_, head_r2_filename_;
  std::map<std::string, Qwen4KvCacheContract> kv_cache_contracts_;  // of the sessions a thread handoff recreates
  std::atomic<bool> leased_{false};
  std::atomic<bool> context_healthy_{true};
  BackendCapabilities resolved_capabilities_;
};

}  // namespace Generators
