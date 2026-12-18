// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Runtime KV cache format selection: resolves decoder.kv_cache.format into the ORT session config
// entries that drive the KvCacheLayoutTransformer, and checks the layout the created session declares.

#pragma once

#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "../config.h"
#include "../models/model_state_manifest.h"
#include "kv_cache_format.h"

namespace Generators {

using KvFormat = onnxruntime::kv_cache::KvFormat;
using KvCacheFormatPair = onnxruntime::kv_cache::KvCacheFormatPair;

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

// Layer ids of the paged KV state group (all decoder layers when no state groups are configured).
std::vector<int> PagedKeyValueLayerIds(const Config& config);

// ORT session entries for decoder.kv_cache.format. Throws std::invalid_argument on bad specs and, when the format
// is strict, on overrides whose selectors match no paged KV layer.
std::vector<Config::NamedString> BuildKvCacheFormatSessionEntries(const Config& config);

// The per-layer `session.kv_cache.layer_format.*` entries BuildKvCacheFormatSessionEntries writes for layers matched
// only by an override's `kind` (not named in its `layers`), mapped to the values it writes for them.
std::unordered_map<std::string, std::string> KindOnlyKvCacheLayerFormatEntries(const Config& config);

// Checks the KV cache layout the decoder session actually declares against the strict runtime format: storage dtype
// and head extent of every paged past key/value input, and the dtype and extent of its "<cache>_side" plane. An ORT
// build without runtime KV formats ignores the session entries and keeps the exported layout, so this is where a
// strict request with an incompatible layout is rejected. This does not prove codec semantics (for example rotation):
// ORT exposes tensor metadata here, not the effective attention codec. Layers whose cache the session does not declare
// are skipped unless an override names them explicitly. Throws std::runtime_error naming the first mismatch.
void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata);

// Validates only the paged layers owned by a decoder partition.
void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids);

// Validates `layer_ids` against the effective `session.kv_cache.*` entries on `session_options`
// (for example, a decoder pipeline stage's inherited, overridden, or independent session options).
// `kind_only_layer_entries` holds the layer entries GenAI generated solely from a `kind` rule (see
// KindOnlyKvCacheLayerFormatEntries); a layer whose entry is one of those, with the generated value, was not named, so
// a session without its cache inputs stays valid. Any other layer entry selects that layer explicitly.
void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids,
                                     const OrtSessionOptions& session_options,
                                     const std::unordered_map<std::string, std::string>& kind_only_layer_entries);

// Returns true when `session_options` carries `layer_format_key` without disabling strict KV format checks.
bool HasStrictKvCacheSessionEntry(const OrtSessionOptions& session_options, const std::string& key);

// The paged layers a decoder pipeline stage is validated for: those whose cache inputs `metadata` declares, plus every
// layer that the stage's own `stage_entries` name with a non-empty `session.kv_cache.layer_format.*` entry, so such an
// entry for a layer the stage lacks is rejected rather than ignored. Entries inherited from the decoder name no stage.
std::vector<int> PipelineStageKvCacheLayers(const Config& config, const ModelStateMetadata& metadata,
                                            std::span<const Config::NamedString> stage_entries);

}  // namespace Generators
