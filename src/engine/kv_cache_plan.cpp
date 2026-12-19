// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "kv_cache_plan.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <set>
#include <stdexcept>

#include "../models/onnxruntime_api.h"

namespace Generators {

namespace {

std::string ToLower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::string FormatKeyInputName(const std::string& tmpl, int layer_id) {
  const auto pos = tmpl.find("%d");
  if (pos == std::string::npos) return tmpl;
  return tmpl.substr(0, pos) + std::to_string(layer_id) + tmpl.substr(pos + 2);
}

std::set<int> SlidingLayers(const Config& config) {
  std::set<int> sliding;
  if (config.model.decoder.sliding_window.has_value()) {
    sliding.insert(config.model.decoder.sliding_window->layers.begin(),
                   config.model.decoder.sliding_window->layers.end());
  }
  return sliding;
}

std::string SideValue(const Config::Model::Decoder::KvCache::SideFormat& sf) {
  return !sf.spec.empty() ? sf.spec : sf.dtype;
}

// Applies one configured side on top of `base` with the same rules as ORT ParseKvCacheLayoutConfig:
// an explicit dtype/spec replaces the side (granularity applies to it); a granularity alone re-scales base.
void ApplySide(const Config::Model::Decoder::KvCache::SideFormat& sf, const char* what, KvFormat& base) {
  std::string err;
  const std::string value = SideValue(sf);
  if (!value.empty() && ToLower(value) != "auto") {
    if (!onnxruntime::kv_cache::ParseKvFormat(value, base, err, sf.granularity)) {
      throw std::invalid_argument(std::string("Invalid kv_cache.format.") + what + ": " + err);
    }
  } else if (!value.empty()) {
    base = KvFormat{};
  } else if (!sf.granularity.empty()) {
    if (!onnxruntime::kv_cache::ApplyKvGranularityOverride(base, sf.granularity, err)) {
      throw std::invalid_argument(std::string("Invalid kv_cache.format.") + what + ".granularity: " + err);
    }
  }
}

bool SideConfigured(const Config::Model::Decoder::KvCache::SideFormat& sf) {
  return !sf.dtype.empty() || !sf.spec.empty() || !sf.granularity.empty();
}

std::string OverrideLabel(size_t index) {
  return "kv_cache.format.overrides[" + std::to_string(index) + "]";
}

// A selector that names an unknown kind is always an error. Under strict selection an override must also take
// effect: every layer id it lists must be a paged KV layer, and it must be the first match of at least one of them,
// so a typo or a shadowed override fails instead of silently leaving those layers at the global format.
void ValidateKvFormatOverrideSelectors(const Config& config) {
  const auto& fmt = config.model.decoder.kv_cache->format;
  const std::vector<int> paged = PagedKeyValueLayerIds(config);
  const std::set<int> paged_set(paged.begin(), paged.end());
  const std::set<int> sliding = SlidingLayers(config);
  for (size_t i = 0; i < fmt.overrides.size(); ++i) {
    const auto& ov = fmt.overrides[i];
    if (!ov.kind.empty() && ov.kind != "full" && ov.kind != "sliding") {
      throw std::invalid_argument(OverrideLabel(i) + ".kind must be 'full' or 'sliding', got '" + ov.kind + "'");
    }
    if (ov.layers.empty() && ov.kind.empty()) {
      throw std::invalid_argument(OverrideLabel(i) + " needs 'layers' or 'kind' to select the layers it applies to");
    }
    if (!fmt.strict) continue;
    for (const int layer : ov.layers) {
      if (paged_set.count(layer) == 0) {
        throw std::invalid_argument(OverrideLabel(i) + " selects layer " + std::to_string(layer) +
                                    ", which is not a paged KV cache layer of the decoder");
      }
    }
    const bool selects_any = std::any_of(paged.begin(), paged.end(), [&](int layer) {
      return FindKvFormatOverride(config, layer, sliding.count(layer) > 0) == &ov;
    });
    if (!selects_any) {
      throw std::invalid_argument(OverrideLabel(i) +
                                  " matches no paged KV cache layer (its kind matches none, or earlier overrides "
                                  "already select every layer it names); set kv_cache.format.strict=false to allow it");
    }
  }
}

std::string ElementTypeName(int32_t type) {
  switch (type) {
    case onnxruntime::kv_cache::kDataTypeFloat:
      return "float32";
    case onnxruntime::kv_cache::kDataTypeUint8:
      return "uint8";
    case onnxruntime::kv_cache::kDataTypeInt8:
      return "int8";
    case onnxruntime::kv_cache::kDataTypeFloat16:
      return "float16";
    case onnxruntime::kv_cache::kDataTypeBFloat16:
      return "bfloat16";
    case onnxruntime::kv_cache::kDataTypeFloat8E4M3FN:
      return "float8e4m3fn";
    case onnxruntime::kv_cache::kDataTypeFloat8E5M2:
      return "float8e5m2";
    default:
      return "element type " + std::to_string(type);
  }
}

void ValidateEffectiveSide(const KvFormat& fmt, const std::string& name, int64_t head_size,
                           const ModelStateMetadata& metadata) {
  const auto actual_type = static_cast<int32_t>(metadata.GetInputDataType(name));
  // A side the format leaves at the model's activation type keeps the session's own dtype.
  const auto expected = fmt.Layout(head_size, actual_type);
  const auto fail = [&](const std::string& what) {
    throw std::runtime_error(
        "decoder.kv_cache.format requested '" + onnxruntime::kv_cache::KvFormatToString(fmt) + "' for '" + name +
        "', but the session " + what +
        ". The ONNX Runtime build may not support runtime KV cache formats for this model; set "
        "kv_cache.format.strict=false to accept the exported layout.");
  };
  const auto shape = metadata.GetInputShape(name);
  if (actual_type != expected.data_type) {
    fail("declares " + ElementTypeName(actual_type) + " storage instead of " + ElementTypeName(expected.data_type));
  }
  if (!shape.empty() && shape.back() >= 0 && shape.back() != expected.data_extent) {
    fail("declares head extent " + std::to_string(shape.back()) + " instead of " +
         std::to_string(expected.data_extent));
  }
  const std::string side_name = name + "_side";
  const bool has_side = metadata.HasInput(side_name);
  if (!expected.HasSidePlane()) {
    if (has_side) fail("declares an unexpected side plane '" + side_name + "'");
    return;
  }
  if (!has_side) fail("has no side plane input '" + side_name + "'");
  const auto side_type = static_cast<int32_t>(metadata.GetInputDataType(side_name));
  if (side_type != expected.side_type) {
    fail("declares side plane '" + side_name + "' as " + ElementTypeName(side_type) + " instead of " +
         ElementTypeName(expected.side_type));
  }
  const auto side_shape = metadata.GetInputShape(side_name);
  if (side_shape.empty() || (side_shape.back() >= 0 && side_shape.back() != expected.side_extent)) {
    fail("declares side plane '" + side_name + "' extent " +
         (side_shape.empty() ? std::string{"<scalar>"} : std::to_string(side_shape.back())) + " instead of " +
         std::to_string(expected.side_extent));
  }
}

}  // namespace

KvCacheFormatPair ResolveGlobalKvFormat(const Config& config) {
  KvCacheFormatPair pair;
  if (!config.model.decoder.kv_cache.has_value()) return pair;
  const auto& fmt = config.model.decoder.kv_cache->format;
  std::string err;
  if (!fmt.preset.empty() && !onnxruntime::kv_cache::ParseKvFormatPair(fmt.preset, pair, err)) {
    throw std::invalid_argument("Invalid kv_cache.format.preset '" + fmt.preset + "': " + err);
  }
  ApplySide(fmt.k, "k", pair.k);
  ApplySide(fmt.v, "v", pair.v);
  if (pair.window.has_value() &&
      (pair.k.encoding != onnxruntime::kv_cache::KvEncoding::kCptc ||
       pair.v.encoding != onnxruntime::kv_cache::KvEncoding::kCptc)) {
    pair.window.reset();
  }
  return pair;
}

const Config::Model::Decoder::KvCache::FormatOverride* FindKvFormatOverride(const Config& config, int layer_id,
                                                                            bool is_sliding) {
  if (!config.model.decoder.kv_cache.has_value()) return nullptr;
  for (const auto& ov : config.model.decoder.kv_cache->format.overrides) {
    const bool match_layer = std::find(ov.layers.begin(), ov.layers.end(), layer_id) != ov.layers.end();
    const bool match_kind = (ov.kind == "sliding" && is_sliding) || (ov.kind == "full" && !is_sliding);
    if (match_layer || match_kind) return &ov;  // first match wins
  }
  return nullptr;
}

KvCacheFormatPair ResolveLayerKvFormat(const Config& config, int layer_id, bool is_sliding,
                                       const KvCacheFormatPair& global) {
  const auto* ov = FindKvFormatOverride(config, layer_id, is_sliding);
  if (ov == nullptr) return global;
  KvCacheFormatPair pair = global;  // unnamed sides inherit the global format
  std::string err;
  if (!ov->preset.empty()) {
    if (!onnxruntime::kv_cache::ParseKvFormatPair(ov->preset, pair, err)) {
      throw std::invalid_argument("Invalid kv_cache.format.overrides preset '" + ov->preset + "': " + err);
    }
  }
  if (SideConfigured(ov->k)) ApplySide(ov->k, "overrides.k", pair.k);
  if (SideConfigured(ov->v)) ApplySide(ov->v, "overrides.v", pair.v);
  if (pair.window.has_value() &&
      (pair.k.encoding != onnxruntime::kv_cache::KvEncoding::kCptc ||
       pair.v.encoding != onnxruntime::kv_cache::KvEncoding::kCptc)) {
    pair.window.reset();
  }
  return pair;
}

std::vector<int> PagedKeyValueLayerIds(const Config& config) {
  const auto& dec = config.model.decoder;
  std::vector<int> ids;
  if (dec.state_groups.has_value()) {
    for (const auto& g : *dec.state_groups) {
      if (g.kind == Config::Model::Decoder::StateGroupKind::PagedKeyValue) {
        ids.insert(ids.end(), g.layer_ids.begin(), g.layer_ids.end());
      }
    }
    return ids;
  }
  for (int l = 0; l < dec.num_hidden_layers; ++l) ids.push_back(l);
  return ids;
}

std::vector<Config::NamedString> BuildKvCacheFormatSessionEntries(const Config& config) {
  std::vector<Config::NamedString> entries;
  if (!config.model.decoder.kv_cache.has_value()) {
    return entries;
  }
  const auto& fmt = config.model.decoder.kv_cache->format;
  auto push = [&](std::string k, std::string v) {
    if (!v.empty()) entries.push_back({std::move(k), std::move(v)});
  };

  // Validate the global request up front (throws with a precise message) so ORT and GenAI never disagree.
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  KvCacheFormatPair preset_pair;
  std::string preset_err;
  onnxruntime::kv_cache::ParseKvFormatPair(fmt.preset, preset_pair, preset_err);
  if (preset_pair.window.has_value() && !global.window.has_value()) {
    // Side overrides dropped the preset's CPTC window. ORT would keep it, so send the resolved pair instead.
    push("session.kv_cache.preset", onnxruntime::kv_cache::KvFormatPairToString(global));
  } else {
    push("session.kv_cache.preset", fmt.preset);
  }
  push("session.kv_cache.format_k", SideValue(fmt.k));
  push("session.kv_cache.format_v", SideValue(fmt.v));
  push("session.kv_cache.granularity_k", fmt.k.granularity);
  push("session.kv_cache.granularity_v", fmt.v.granularity);
  if (!fmt.strict) {
    entries.push_back({"session.kv_cache.strict", "0"});
  }

  // Per-layer overrides: one key per layer holding the fully resolved canonical pair, so canonical specs
  // (which contain ';') round-trip and a one-sided override keeps the other side's global format.
  if (!fmt.overrides.empty()) {
    ValidateKvFormatOverrideSelectors(config);
    const std::set<int> sliding = SlidingLayers(config);
    for (int lid : PagedKeyValueLayerIds(config)) {
      const bool is_sliding = sliding.count(lid) > 0;
      if (FindKvFormatOverride(config, lid, is_sliding) == nullptr) continue;
      const KvCacheFormatPair pair = ResolveLayerKvFormat(config, lid, is_sliding, global);
      entries.push_back({"session.kv_cache.layer_format." +
                             FormatKeyInputName(config.model.decoder.inputs.past_key_names, lid),
                         onnxruntime::kv_cache::KvFormatPairToString(pair)});
    }
  }

  return entries;
}

std::unordered_map<std::string, std::string> KindOnlyKvCacheLayerFormatEntries(const Config& config) {
  std::unordered_map<std::string, std::string> entries;
  if (!config.model.decoder.kv_cache.has_value() || config.model.decoder.kv_cache->format.overrides.empty()) {
    return entries;
  }
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  const std::set<int> sliding = SlidingLayers(config);
  for (int lid : PagedKeyValueLayerIds(config)) {
    const bool is_sliding = sliding.count(lid) > 0;
    const auto* ov = FindKvFormatOverride(config, lid, is_sliding);
    if (ov == nullptr || std::find(ov->layers.begin(), ov->layers.end(), lid) != ov->layers.end()) continue;
    entries.emplace("session.kv_cache.layer_format." + FormatKeyInputName(config.model.decoder.inputs.past_key_names, lid),
                    onnxruntime::kv_cache::KvFormatPairToString(ResolveLayerKvFormat(config, lid, is_sliding, global)));
  }
  return entries;
}

void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata) {
  ValidateEffectiveKvCacheLayouts(config, metadata, PagedKeyValueLayerIds(config));
}

void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids) {
  const auto& decoder = config.model.decoder;
  if (!decoder.kv_cache.has_value() || !decoder.kv_cache->format.strict) return;
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  const std::set<int> sliding = SlidingLayers(config);
  for (const int lid : layer_ids) {
    const bool is_sliding = sliding.count(lid) > 0;
    const auto* ov = FindKvFormatOverride(config, lid, is_sliding);
    const bool explicitly_selected = ov != nullptr && std::find(ov->layers.begin(), ov->layers.end(), lid) != ov->layers.end();
    const KvCacheFormatPair pair = ResolveLayerKvFormat(config, lid, is_sliding, global);
    const auto validate = [&](const KvFormat& fmt, const std::string& name_template) {
      const std::string name = FormatKeyInputName(name_template, lid);
      if (!metadata.HasInput(name)) {
        if (explicitly_selected) {
          throw std::runtime_error("kv_cache.format.overrides selects layer " + std::to_string(lid) +
                                   ", but the decoder session has no KV cache input '" + name + "'");
        }
        return;
      }
      if (fmt.IsAuto()) return;
      if (decoder.head_size <= 0) {
        throw std::runtime_error("decoder.kv_cache.format needs decoder.head_size to check the layout of '" + name + "'");
      }
      ValidateEffectiveSide(fmt, name, decoder.head_size, metadata);
    };
    validate(pair.k, decoder.inputs.past_key_names);
    validate(pair.v, decoder.inputs.past_value_names);
  }
}

namespace {

std::optional<std::string> TryGetSessionConfigEntry(const OrtSessionOptions& options, const std::string& key) {
  if (!options.HasConfigEntry(key.c_str())) return std::nullopt;
  size_t size = 0;
  Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key.c_str(), nullptr, &size));
  std::string value(size, '\0');
  Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(&options, key.c_str(), value.data(), &size));
  if (!value.empty() && value.back() == '\0') value.pop_back();
  return value;
}

bool IsStrictKvCacheEnabled(const OrtSessionOptions& options) {
  const auto strict_entry = TryGetSessionConfigEntry(options, "session.kv_cache.strict");
  if (!strict_entry.has_value()) return true;
  const std::string lower = ToLower(*strict_entry);
  return lower != "0" && lower != "false" && lower != "off" && lower != "no";
}

}  // namespace

bool HasStrictKvCacheSessionEntry(const OrtSessionOptions& session_options, const std::string& key) {
  if (!IsStrictKvCacheEnabled(session_options)) return false;
  const auto value = TryGetSessionConfigEntry(session_options, key);
  return value.has_value() && !value->empty();
}

std::vector<int> PipelineStageKvCacheLayers(const Config& config, const ModelStateMetadata& metadata,
                                            std::span<const Config::NamedString> stage_entries) {
  const auto& decoder = config.model.decoder;
  std::vector<int> layers;
  for (const int lid : PagedKeyValueLayerIds(config)) {
    const std::string key_name = FormatKeyInputName(decoder.inputs.past_key_names, lid);
    const std::string layer_key = "session.kv_cache.layer_format." + key_name;
    const bool named_by_stage = std::any_of(stage_entries.begin(), stage_entries.end(), [&](const auto& entry) {
      return entry.first == layer_key && !entry.second.empty();
    });
    if (named_by_stage || metadata.HasInput(key_name) ||
        metadata.HasInput(FormatKeyInputName(decoder.inputs.past_value_names, lid))) {
      layers.push_back(lid);
    }
  }
  return layers;
}

void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids,
                                     const OrtSessionOptions& session_options,
                                     const std::unordered_map<std::string, std::string>& kind_only_layer_entries) {
  if (!IsStrictKvCacheEnabled(session_options)) return;

  KvCacheFormatPair global;
  std::string err;
  if (const auto preset = TryGetSessionConfigEntry(session_options, "session.kv_cache.preset");
      preset.has_value() && !preset->empty()) {
    if (!onnxruntime::kv_cache::ParseKvFormatPair(*preset, global, err)) {
      throw std::invalid_argument("Invalid session.kv_cache.preset '" + *preset + "': " + err);
    }
  }
  Config::Model::Decoder::KvCache::SideFormat k_side;
  if (const auto fk = TryGetSessionConfigEntry(session_options, "session.kv_cache.format_k"); fk.has_value()) {
    k_side.dtype = *fk;
  }
  if (const auto gk = TryGetSessionConfigEntry(session_options, "session.kv_cache.granularity_k"); gk.has_value()) {
    k_side.granularity = *gk;
  }
  ApplySide(k_side, "k", global.k);

  Config::Model::Decoder::KvCache::SideFormat v_side;
  if (const auto fv = TryGetSessionConfigEntry(session_options, "session.kv_cache.format_v"); fv.has_value()) {
    v_side.dtype = *fv;
  }
  if (const auto gv = TryGetSessionConfigEntry(session_options, "session.kv_cache.granularity_v"); gv.has_value()) {
    v_side.granularity = *gv;
  }
  ApplySide(v_side, "v", global.v);

  const auto& decoder = config.model.decoder;
  for (const int lid : layer_ids) {
    const std::string key_name = FormatKeyInputName(decoder.inputs.past_key_names, lid);
    const std::string val_name = FormatKeyInputName(decoder.inputs.past_value_names, lid);
    KvCacheFormatPair pair = global;
    const std::string layer_key = "session.kv_cache.layer_format." + key_name;
    const auto layer_entry = TryGetSessionConfigEntry(session_options, layer_key);
    const bool has_layer_entry = layer_entry.has_value() && !layer_entry->empty();
    // BuildKvCacheFormatSessionEntries also writes per-layer entries for layers matched only by a `kind` rule; those
    // layers were not named, so a session without their cache inputs stays valid. A layer entry the config supplied
    // directly (or with another value) names its layer, even when a `kind` rule also matches it.
    const auto generated = kind_only_layer_entries.find(layer_key);
    const bool selected_by_kind_only = generated != kind_only_layer_entries.end() && has_layer_entry &&
                                       *layer_entry == generated->second;
    const bool explicitly_selected = has_layer_entry && !selected_by_kind_only;
    if (has_layer_entry) {
      if (!onnxruntime::kv_cache::ParseKvFormatPair(*layer_entry, pair, err)) {
        throw std::invalid_argument("Invalid session.kv_cache.layer_format." + key_name + " '" + *layer_entry +
                                    "': " + err);
      }
    }
    const auto validate = [&](const KvFormat& fmt, const std::string& name) {
      if (!metadata.HasInput(name)) {
        if (explicitly_selected) {
          throw std::runtime_error("kv_cache.format.overrides selects layer " + std::to_string(lid) +
                                   ", but the decoder session has no KV cache input '" + name + "'");
        }
        return;
      }
      if (fmt.IsAuto()) return;
      if (decoder.head_size <= 0) {
        throw std::runtime_error("decoder.kv_cache.format needs decoder.head_size to check the layout of '" + name + "'");
      }
      ValidateEffectiveSide(fmt, name, decoder.head_size, metadata);
    };
    validate(pair.k, key_name);
    validate(pair.v, val_name);
  }
}

}  // namespace Generators
