// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "kv_cache_plan.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "paged_key_value_cache.h"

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

// Preset names earlier configs used that the vendored grammar parks (it keeps one name per format): mapped to the
// spelling it accepts, so those configs keep declaring the same formats.
std::string NormalizeLegacyPreset(const std::string& preset) {
  static constexpr std::pair<std::string_view, std::string_view> kLegacyPresets[] = {
      {"bf16k_fp16v", "k=bf16|v=fp16"},
      {"int8_token_head", "int8"},
      {"int4_token_head", "int4"},
      {"sealkv_k4v4", "k4v4_cptc"},
      {"sealkv_k4v2", "k4v2_cptc"},
      {"sealkv_k2v2", "k2v2_cptc"},
  };
  const std::string lower = ToLower(preset);
  for (const auto& [legacy, current] : kLegacyPresets) {
    if (lower == legacy) return std::string(current);
  }
  return preset;
}

// Applies a config granularity ("per_token_head", "g64", ...) to a resolved side by re-parsing its canonical spec with
// that scale and no explicit scale dtype. The shared parser then selects the scale dtype of the implemented codec, as
// for a spec written that way, so "fp8" with "per_token_head" is fp8_token_head whether "fp8" came from a preset or a
// side. FP4 sides keep their scale dtype: the parser infers NVFP4's FP8 scales for groups of 16 only.
bool ApplyGranularity(KvFormat& f, std::string_view granularity, std::string& err) {
  const std::string g = ToLower(granularity);
  if (g.empty() || g == "auto") return true;
  const bool keep_scale_type = f.element == onnxruntime::kv_cache::KvLogicalType::kFloat4E2M1;
  const std::string canonical = onnxruntime::kv_cache::KvFormatToString(f);
  std::string spec;
  size_t begin = 0;
  while (begin <= canonical.size()) {
    const size_t end = std::min(canonical.find(';', begin), canonical.size());
    const std::string_view part = std::string_view(canonical).substr(begin, end - begin);
    if (!part.empty() && part.rfind("scale=", 0) != 0 && (keep_scale_type || part.rfind("st=", 0) != 0)) {
      if (!spec.empty()) spec += ';';
      spec += part;
    }
    begin = end + 1;
  }
  spec += ";scale=" + g;
  KvFormat updated;
  if (!onnxruntime::kv_cache::ParseKvFormat(spec, updated, err)) return false;
  f = updated;
  return true;
}

// Applies one configured side on top of `base`: an explicit dtype/spec replaces the side (granularity applies to
// it); a granularity alone re-scales base.
void ApplySide(const Config::Model::Decoder::KvCache::SideFormat& sf, const char* what, KvFormat& base) {
  std::string err;
  const std::string value = SideValue(sf);
  if (!value.empty() && ToLower(value) != "auto") {
    if (!onnxruntime::kv_cache::ParseKvFormat(value, base, err) || !ApplyGranularity(base, sf.granularity, err)) {
      throw std::invalid_argument(std::string("Invalid kv_cache.format.") + what + ": " + err);
    }
  } else if (!value.empty()) {
    base = KvFormat{};
  } else if (!sf.granularity.empty()) {
    if (!ApplyGranularity(base, sf.granularity, err)) {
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

// A selector that names an unknown kind, or an override whose format does not parse, is always an error. Under strict
// selection an override must also take effect: every layer id it lists must be a paged KV layer, and it must be the
// first match of at least one of them, so a typo or a shadowed override fails instead of silently leaving those layers
// at the global format.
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
    KvCacheFormatPair parsed;
    std::string err;
    if (!ov.preset.empty() && !onnxruntime::kv_cache::ParseKvFormatPair(NormalizeLegacyPreset(ov.preset), parsed, err)) {
      throw std::invalid_argument("Invalid kv_cache.format.overrides preset '" + ov.preset + "': " + err);
    }
    if (SideConfigured(ov.k)) ApplySide(ov.k, "overrides.k", parsed.k);
    if (SideConfigured(ov.v)) ApplySide(ov.v, "overrides.v", parsed.v);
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

void ValidateEffectiveSide(const KvFormat& fmt, const std::string& name, const Config::Model::Decoder& decoder,
                           const ModelStateMetadata& metadata, int layer_id, bool is_key) {
  const auto actual_type = static_cast<int32_t>(metadata.GetInputDataType(name));
  // A side the format leaves at the model's activation type keeps the session's own dtype.
  const auto expected = fmt.Layout(decoder.head_size, actual_type);
  const auto fail = [&](const std::string& what) {
    throw std::runtime_error(
        "decoder.kv_cache.format declares '" + onnxruntime::kv_cache::KvFormatToString(fmt) + "' for '" + name +
        "', but the session " + what +
        ". Select the model variant that stores this format (python -m onnxruntime.tools.kv_cache_format_variant "
        "writes one), or set kv_cache.format.strict=false to accept the model's layout.");
  };
  const auto shape = metadata.GetInputShape(name);
  if (actual_type != expected.data_type) {
    fail("declares " + ElementTypeName(actual_type) + " storage instead of " + ElementTypeName(expected.data_type));
  }
  if (!shape.empty() && shape.back() >= 0 && shape.back() != expected.data_extent) {
    fail("declares head extent " + std::to_string(shape.back()) + " instead of " +
         std::to_string(expected.data_extent));
  }
  // The plane is the one the paged cache binds: "<cache>_side", or the configured scale cache, whose original name and
  // rank a variant can keep.
  const std::string auto_side_name = name + "_side";
  if (!expected.HasSidePlane()) {
    if (metadata.HasInput(auto_side_name)) fail("declares an unexpected side plane '" + auto_side_name + "'");
    return;
  }
  const auto binding = ResolvePagedKeyValueSideBinding(decoder, metadata, layer_id, is_key);
  if (!binding.present) fail("has no side plane input '" + auto_side_name + "'");
  const std::string& side_name = binding.input_name;
  const auto side_type = static_cast<int32_t>(metadata.GetInputDataType(side_name));
  if (side_type != expected.side_type) {
    fail("declares side plane '" + side_name + "' as " + ElementTypeName(side_type) + " instead of " +
         ElementTypeName(expected.side_type));
  }
  const int64_t side_extent = PagedSideExtent(metadata.GetInputShape(side_name), side_name);
  if (side_extent != expected.side_extent) {
    fail("declares side plane '" + side_name + "' extent " + std::to_string(side_extent) + " instead of " +
         std::to_string(expected.side_extent));
  }
}

}  // namespace

KvCacheFormatPair ResolveGlobalKvFormat(const Config& config) {
  KvCacheFormatPair pair;
  if (!config.model.decoder.kv_cache.has_value()) return pair;
  const auto& fmt = config.model.decoder.kv_cache->format;
  std::string err;
  if (!fmt.preset.empty() && !onnxruntime::kv_cache::ParseKvFormatPair(NormalizeLegacyPreset(fmt.preset), pair, err)) {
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
    if (!onnxruntime::kv_cache::ParseKvFormatPair(NormalizeLegacyPreset(ov->preset), pair, err)) {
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

std::vector<KvCacheFormatPair> ResolvePagedLayerKvFormats(const Config& config) {
  std::vector<KvCacheFormatPair> pairs;
  if (!config.model.decoder.kv_cache.has_value()) return pairs;
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  const std::set<int> sliding = SlidingLayers(config);
  for (const int lid : PagedKeyValueLayerIds(config)) {
    pairs.push_back(ResolveLayerKvFormat(config, lid, sliding.count(lid) > 0, global));
  }
  return pairs;
}

void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata) {
  ValidateEffectiveKvCacheLayouts(config, metadata, PagedKeyValueLayerIds(config));
}

void ValidateEffectiveKvCacheLayouts(const Config& config, const ModelStateMetadata& metadata,
                                     std::span<const int> layer_ids) {
  const auto& decoder = config.model.decoder;
  if (!decoder.kv_cache.has_value()) return;
  // Malformed specs and selectors fail even when the layout check is relaxed.
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  ValidateKvFormatOverrideSelectors(config);
  if (!decoder.kv_cache->format.strict) return;
  const std::set<int> sliding = SlidingLayers(config);
  for (const int lid : layer_ids) {
    const bool is_sliding = sliding.count(lid) > 0;
    const auto* ov = FindKvFormatOverride(config, lid, is_sliding);
    const bool explicitly_selected = ov != nullptr && std::find(ov->layers.begin(), ov->layers.end(), lid) != ov->layers.end();
    const KvCacheFormatPair pair = ResolveLayerKvFormat(config, lid, is_sliding, global);
    const auto validate = [&](const KvFormat& fmt, const std::string& name_template, bool is_key) {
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
      ValidateEffectiveSide(fmt, name, decoder, metadata, lid, is_key);
    };
    validate(pair.k, decoder.inputs.past_key_names, /*is_key=*/true);
    validate(pair.v, decoder.inputs.past_value_names, /*is_key=*/false);
  }
}

}  // namespace Generators
