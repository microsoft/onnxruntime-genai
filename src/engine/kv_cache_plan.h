// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Pure, unit-testable planner for runtime KV cache format selection (P0) and host-tiered
// streaming (P1, Mode B). Produces the exact block-rounded pool dimensions and ORT session
// config entries consumed by PagedKeyValueCache / TieredLayerPool / Qwen38GraphEngine.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "../config.h"
#include "kv_cache_format.h"

namespace Generators {

using KvFormat = onnxruntime::kv_cache::KvFormat;
using KvCacheFormatPair = onnxruntime::kv_cache::KvCacheFormatPair;

struct KvSideGeometry {
  int kv_heads = 0;
  int head_size = 0;
  size_t payload_bytes_per_token = 0;  // per layer for this side (kv_heads * data_extent * elem_bytes)
  size_t side_bytes_per_token = 0;     // per layer for this side (kv_heads * side_extent * side_elem_bytes)
};

struct KvLayerGeometry {
  enum class Kind { kFull,
                    kSliding,
                    kRecurrent,
                    kIndexer };
  enum class Op { kPaged,
                  kSparsePaged,
                  kDsaContiguous };

  int layer_id = 0;
  std::string key_input_name;  // e.g. "past_key_values.0.key"
  Kind kind = Kind::kFull;
  Op op = Op::kPaged;
  KvSideGeometry k;
  KvSideGeometry v;
  int32_t local_window_size = -1;

  size_t BytesPerToken() const noexcept {
    return k.payload_bytes_per_token + k.side_bytes_per_token +
           v.payload_bytes_per_token + v.side_bytes_per_token;
  }
};

struct KvHostInfo {
  uint64_t total_physical_ram_bytes = 0;
};

KvHostInfo QueryKvHostInfo() noexcept;

struct KvCachePlan {
  bool streaming = false;
  enum class Flavour { kDense,
                       kSelective } flavour = Flavour::kDense;
  std::vector<int> streamed_layers;              // ascending
  std::vector<std::string> streamed_key_inputs;  // parallel to streamed_layers
  int64_t device_resident_tokens = 0;            // N (block-rounded)
  int64_t rewind_slack_tokens = 0;               // R (block-rounded)
  int64_t hot_cache_tokens = 0;                  // selective ops
  size_t device_blocks_per_layer = 0;            // devB(N)
  size_t host_blocks_per_layer = 0;              // hostB
  uint64_t device_kv_bytes = 0;                  // total device bytes across streamed layers (excl. stage)
  uint64_t host_pinned_bytes = 0;                // total pinned host bytes across streamed layers
  uint64_t stage_bytes = 0;                      // device staging budget for dense streaming
  std::vector<Config::NamedString> session_entries;
};

// Resolves the global K/V format pair from config with the same semantics as ORT's
// ParseKvCacheLayoutConfig (shared parser: kv_cache_format.h). Throws std::invalid_argument on bad specs.
KvCacheFormatPair ResolveGlobalKvFormat(const Config& config);

// First matching kv_cache.format.overrides entry for a layer (nullptr if none).
const Config::Model::Decoder::KvCache::FormatOverride* FindKvFormatOverride(const Config& config, int layer_id,
                                                                            bool is_sliding);

// Per-layer pair: the first matching override applied on top of `global`; sides the override does not
// name keep the global format.
KvCacheFormatPair ResolveLayerKvFormat(const Config& config, int layer_id, bool is_sliding,
                                       const KvCacheFormatPair& global);

// Exact per-token bytes of one side from KvFormat::Layout (the same layout ORT allocates).
void FillKvSideGeometry(const KvFormat& fmt, int kv_heads, int head_size, int32_t io_type, KvSideGeometry& out);

// Layer ids of the paged KV state group (all decoder layers when no state groups are configured).
std::vector<int> PagedKeyValueLayerIds(const Config& config);

// Planner geometry for every paged KV layer, sized from the resolved per-layer format.
std::vector<KvLayerGeometry> BuildKvLayerGeometries(const Config& config,
                                                    int32_t io_type = onnxruntime::kv_cache::kDataTypeFloat16);

// Offload settings after applying the legacy ORT_QWEN38_* / ORT_DSA_* environment aliases.
Config::Model::Decoder::KvCache::Offload EffectiveKvOffload(const Config& config, bool read_env_aliases = true);

// Produces only the P0 format-related ORT session entries from config (usable even before
// full offload geometry is known).
std::vector<Config::NamedString> BuildKvCacheFormatSessionEntries(const Config& config);

// Full P0 + P1 planner. Throws std::invalid_argument on invalid explicit budgets/constraints.
KvCachePlan PlanKvCache(const Config& config,
                        std::span<const KvLayerGeometry> layers,
                        int64_t capacity,
                        int max_batch,
                        int64_t block_size,
                        int64_t chunk_size,
                        const KvHostInfo& host_info,
                        bool read_env_aliases = true);

}  // namespace Generators
