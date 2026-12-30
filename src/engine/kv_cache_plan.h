// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// KV cache formats of the decoder. The format is part of the model: the k_cache_format / v_cache_format attributes of
// its attention nodes, the cache storage types, and the side planes. decoder.kv_cache.format declares the format the
// decoder graph stores, so a runtime profile that selects a graph variant (written by
// python -m onnxruntime.tools.kv_cache_format_variant) declares the variant's format with it. GenAI sizes caches from
// the declaration and checks it against the layout the created session declares.

#pragma once

#include <span>
#include <string>
#include <vector>

#include "../config.h"
#include "../models/model_state_manifest.h"
#include "kv_cache_format.h"

namespace Generators {

using KvFormat = onnxruntime::kv_cache::KvFormat;
using KvCacheFormatPair = onnxruntime::kv_cache::KvCacheFormatPair;

// Resolves the global K/V format pair from config with the shared parser (kv_cache_format.h): configured sides and
// granularities apply on top of the preset. Throws std::invalid_argument on bad specs.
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

// The K/V pair decoder.kv_cache.format declares for each paged KV layer, in PagedKeyValueLayerIds order; empty without
// decoder.kv_cache. Throws std::invalid_argument on bad specs.
std::vector<KvCacheFormatPair> ResolvePagedLayerKvFormats(const Config& config);

// Checks the KV cache layout the decoder session declares against decoder.kv_cache.format when the format is strict:
// storage dtype and head extent of every paged past key/value input, and the dtype and extent of the side plane the
// paged cache binds for it (ResolvePagedKeyValueSideBinding, PagedSideExtent). It also checks that every
// kv_cache.format.overrides selector takes effect. This does not prove codec
// semantics (for example rotation): ORT exposes tensor metadata here, not the effective attention codec. Layers whose
// cache the session does not declare are skipped unless an override names them explicitly. Throws
// std::invalid_argument on bad specs or selectors and std::runtime_error naming the first layout mismatch.
void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata);

// Validates only the paged layers owned by a decoder partition.
void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids);

}  // namespace Generators
