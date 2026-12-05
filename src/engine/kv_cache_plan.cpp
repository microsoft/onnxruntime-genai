// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "kv_cache_plan.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace Generators {

namespace {

std::string ToLower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::string GetEnvString(const char* name) {
#if defined(_WIN32)
  char* buf = nullptr;
  size_t len = 0;
  if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
    std::string val(buf);
    free(buf);
    return val;
  }
  return {};
#else
  const char* v = std::getenv(name);
  return v ? std::string(v) : std::string{};
#endif
}

int64_t CeilDiv(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

int64_t RoundUp(int64_t v, int64_t align) {
  return align > 0 ? CeilDiv(v, align) * align : v;
}

std::string FormatKeyInputName(const std::string& tmpl, int layer_id) {
  const auto pos = tmpl.find("%d");
  if (pos == std::string::npos) return tmpl;
  return tmpl.substr(0, pos) + std::to_string(layer_id) + tmpl.substr(pos + 2);
}

}  // namespace

KvHostInfo QueryKvHostInfo() noexcept {
  KvHostInfo info;
#if defined(_WIN32)
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    info.total_physical_ram_bytes = ms.ullTotalPhys;
  }
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page_size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    info.total_physical_ram_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
  }
#endif
  return info;
}

namespace {

std::string SideValue(const Config::Model::Decoder::KvCache::SideFormat& sf) {
  return !sf.spec.empty() ? sf.spec : sf.dtype;
}

// ORT opens the scales file relative to the process working directory, so anchor relative paths at the model folder
// like the other package files.
std::string ResolveScalesFile(const Config& config, const std::string& file) {
  if (file.empty() || config.config_path.string().empty() || std::filesystem::path(fs::path(file).c_str()).is_absolute()) {
    return file;
  }
  return config.ResolvePath(file).string();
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
  return pair;
}

void FillKvSideGeometry(const KvFormat& fmt, int kv_heads, int head_size, int32_t io_type, KvSideGeometry& out) {
  const auto row = fmt.Layout(head_size, io_type);
  out.kv_heads = kv_heads;
  out.head_size = head_size;
  out.payload_bytes_per_token = static_cast<size_t>(kv_heads) * static_cast<size_t>(row.data_extent) *
                                onnxruntime::kv_cache::KvTensorDataTypeSize(row.data_type);
  out.side_bytes_per_token = row.HasSidePlane()
                                 ? static_cast<size_t>(kv_heads) * static_cast<size_t>(row.side_extent) *
                                       onnxruntime::kv_cache::KvTensorDataTypeSize(row.side_type)
                                 : 0;
  if (out.payload_bytes_per_token == 0) {
    throw std::invalid_argument("KV cache format '" + onnxruntime::kv_cache::KvFormatToString(fmt) +
                                "' has no byte size for io type " + std::to_string(io_type));
  }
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

std::vector<KvLayerGeometry> BuildKvLayerGeometries(const Config& config, int32_t io_type) {
  const auto& dec = config.model.decoder;
  std::set<int> sliding;
  if (dec.sliding_window.has_value()) {
    sliding.insert(dec.sliding_window->layers.begin(), dec.sliding_window->layers.end());
  }
  const int kvh = dec.num_key_value_heads > 0 ? dec.num_key_value_heads : dec.num_attention_heads;
  // The decoder config has a single head width; models with a different V width (MLA) are not paged-format targets.
  const int hd = dec.head_size;
  const KvCacheFormatPair global = ResolveGlobalKvFormat(config);
  std::vector<KvLayerGeometry> geoms;
  for (int l : PagedKeyValueLayerIds(config)) {
    KvLayerGeometry g;
    g.layer_id = l;
    g.key_input_name = FormatKeyInputName(dec.inputs.past_key_names, l);
    const bool is_sliding = sliding.count(l) > 0;
    g.kind = is_sliding ? KvLayerGeometry::Kind::kSliding : KvLayerGeometry::Kind::kFull;
    g.op = KvLayerGeometry::Op::kPaged;
    const KvCacheFormatPair pair = ResolveLayerKvFormat(config, l, is_sliding, global);
    FillKvSideGeometry(pair.k, kvh, hd, io_type, g.k);
    FillKvSideGeometry(pair.v, kvh, hd, io_type, g.v);
    geoms.push_back(std::move(g));
  }
  return geoms;
}

Config::Model::Decoder::KvCache::Offload EffectiveKvOffload(const Config& config, bool read_env_aliases) {
  Config::Model::Decoder::KvCache::Offload off;
  if (config.model.decoder.kv_cache.has_value()) {
    off = config.model.decoder.kv_cache->offload;
  }
  // Legacy environment aliases apply only where config left the default.
  if (read_env_aliases) {
    if (off.mode == "off") {
      const std::string env_mode = ToLower(GetEnvString("ORT_QWEN38_KV_STREAMING"));
      if (env_mode == "1" || env_mode == "on" || env_mode == "true") {
        off.mode = "on";
      } else if (env_mode == "auto") {
        off.mode = "auto";
      }
    }
    if (off.device_resident_tokens == 0) {
      std::string env_res = GetEnvString("ORT_DSA_KV_HOT_CACHE_TOKENS");
      if (env_res.empty()) env_res = GetEnvString("ORT_QWEN38_KV_RESIDENT");
      if (!env_res.empty()) {
        const int64_t v = std::atoll(env_res.c_str());
        if (v > 0) {
          off.device_resident_tokens = v;
          off.hot_cache_tokens = v;
        }
      }
    }
    if (off.streamed_layers == "auto") {
      const std::string env_layers = GetEnvString("ORT_QWEN38_KV_STREAM_LAYERS");
      if (!env_layers.empty()) off.streamed_layers = env_layers;
    }
  }
  return off;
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
  push("session.kv_cache.preset", fmt.preset);
  push("session.kv_cache.format_k", SideValue(fmt.k));
  push("session.kv_cache.format_v", SideValue(fmt.v));
  push("session.kv_cache.granularity_k", fmt.k.granularity);
  push("session.kv_cache.granularity_v", fmt.v.granularity);
  push("session.kv_cache.scales_file", ResolveScalesFile(config, fmt.scales_file));
  if (!fmt.strict) {
    entries.push_back({"session.kv_cache.strict", "0"});
  }

  // Per-layer overrides: one key per layer holding the fully resolved canonical pair, so canonical specs
  // (which contain ';') round-trip and a one-sided override keeps the other side's global format.
  if (!fmt.overrides.empty()) {
    std::set<int> sliding;
    if (config.model.decoder.sliding_window.has_value()) {
      sliding.insert(config.model.decoder.sliding_window->layers.begin(),
                     config.model.decoder.sliding_window->layers.end());
    }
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

KvCachePlan PlanKvCache(const Config& config,
                        std::span<const KvLayerGeometry> layers,
                        int64_t capacity,
                        int max_batch,
                        int64_t block_size,
                        int64_t chunk_size,
                        const KvHostInfo& host_info,
                        bool read_env_aliases) {
  KvCachePlan plan;
  plan.session_entries = BuildKvCacheFormatSessionEntries(config);

  const Config::Model::Decoder::KvCache::Offload off = EffectiveKvOffload(config, read_env_aliases);

  const std::string mode = ToLower(off.mode);
  if (mode == "off" || mode == "0" || mode == "false" || capacity <= 0 || max_batch <= 0 || block_size <= 0) {
    return plan;
  }
  if (mode == "auto" && capacity < off.min_context_tokens) {
    return plan;
  }

  // Step 2: collect candidate full-attention layers.
  std::vector<const KvLayerGeometry*> candidates;
  for (const auto& l : layers) {
    if (l.kind != KvLayerGeometry::Kind::kFull) continue;
    if (l.op == KvLayerGeometry::Op::kDsaContiguous && max_batch > 1) continue;  // Q5
    candidates.push_back(&l);
  }
  if (candidates.empty()) return plan;

  std::sort(candidates.begin(), candidates.end(),
            [](const KvLayerGeometry* a, const KvLayerGeometry* b) { return a->layer_id < b->layer_id; });

  const int64_t bs = block_size;
  const int64_t C = std::max<int64_t>(1, chunk_size);
  const int64_t R = off.rewind_slack_tokens > 0 ? RoundUp(off.rewind_slack_tokens, bs) : bs;
  const int64_t host_blocks_per_layer = static_cast<int64_t>(max_batch) * CeilDiv(capacity, bs);

  // Step 3: resolve host budget H and pick streamed layer subset S (later layers first).
  uint64_t host_budget = 0;
  const bool explicit_host_budget = off.host_pinned_bytes.has_value();
  if (explicit_host_budget) {
    host_budget = *off.host_pinned_bytes;
  } else if (host_info.total_physical_ram_bytes > 0) {
    host_budget = (host_info.total_physical_ram_bytes < (48ULL << 30))
                      ? (host_info.total_physical_ram_bytes / 18ULL)
                      : (host_info.total_physical_ram_bytes / 4ULL);
  } else {
    host_budget = UINT64_MAX;
  }

  auto layer_host_bytes = [&](const KvLayerGeometry* l) -> uint64_t {
    return static_cast<uint64_t>(host_blocks_per_layer) * static_cast<uint64_t>(bs) *
           static_cast<uint64_t>(l->BytesPerToken());
  };

  std::vector<const KvLayerGeometry*> selected;
  uint64_t used_host_bytes = 0;
  if (off.streamed_layers == "explicit" && !off.streamed_layer_ids.empty()) {
    std::unordered_set<int> want(off.streamed_layer_ids.begin(), off.streamed_layer_ids.end());
    for (const auto* l : candidates) {
      if (want.count(l->layer_id) > 0) {
        selected.push_back(l);
        used_host_bytes += layer_host_bytes(l);
      }
    }
    if (used_host_bytes > host_budget) {
      throw std::invalid_argument("Explicit streamed_layers require " + std::to_string(used_host_bytes) +
                                  " pinned host bytes, exceeding host_pinned_bytes budget of " +
                                  std::to_string(host_budget));
    }
  } else {
    size_t max_count = candidates.size();
    if (off.streamed_layers != "auto" && !off.streamed_layers.empty()) {
      const int parsed = std::atoi(off.streamed_layers.c_str());
      if (parsed <= 0) return plan;
      max_count = std::min(max_count, static_cast<size_t>(parsed));
    }
    // Later layers first (preserving early layers in VRAM).
    for (auto it = candidates.rbegin(); it != candidates.rend() && selected.size() < max_count; ++it) {
      const uint64_t b = layer_host_bytes(*it);
      if (used_host_bytes + b <= host_budget) {
        selected.push_back(*it);
        used_host_bytes += b;
      }
    }
    std::sort(selected.begin(), selected.end(),
              [](const KvLayerGeometry* a, const KvLayerGeometry* b) { return a->layer_id < b->layer_id; });
  }

  if (selected.empty()) {
    if (mode == "on") {
      throw std::invalid_argument("KV cache offload mode='on' but host_pinned_bytes budget (" +
                                  std::to_string(host_budget) + ") cannot fit even one streamed layer.");
    }
    return plan;
  }

  const bool has_dense = std::any_of(selected.begin(), selected.end(), [](const KvLayerGeometry* l) {
    return l->op == KvLayerGeometry::Op::kPaged;
  });
  plan.flavour = has_dense ? KvCachePlan::Flavour::kDense : KvCachePlan::Flavour::kSelective;

  auto calc_dev_blocks = [&](int64_t N) -> int64_t {
    return static_cast<int64_t>(max_batch) * (CeilDiv(N + R, bs) + CeilDiv(C, bs) + 1);
  };
  auto calc_dev_bytes = [&](int64_t N) -> uint64_t {
    const int64_t devB = calc_dev_blocks(N);
    uint64_t total = 0;
    for (const auto* l : selected) {
      total += static_cast<uint64_t>(devB) * static_cast<uint64_t>(bs) * static_cast<uint64_t>(l->BytesPerToken());
    }
    return total;
  };
  auto calc_stage_bytes = [&](int64_t N) -> uint64_t {
    if (!has_dense) return 0;
    size_t max_bpt = 0;
    for (const auto* l : selected) {
      if (l->op == KvLayerGeometry::Op::kPaged) max_bpt = std::max(max_bpt, l->BytesPerToken());
    }
    const int64_t host_prefix = std::max<int64_t>(0, capacity - N);
    return 2ULL * static_cast<uint64_t>(max_batch) * static_cast<uint64_t>(host_prefix) *
           static_cast<uint64_t>(max_bpt);
  };

  // Step 4: resolve N (Q4: device_resident_tokens takes precedence over device_kv_bytes).
  int64_t min_N = std::max<int64_t>(C, 2 * bs);
  for (const auto* l : selected) {
    if (l->local_window_size > 0) min_N = std::max<int64_t>(min_N, l->local_window_size);
  }
  min_N = RoundUp(min_N, bs);

  int64_t N = 0;
  if (off.device_resident_tokens > 0) {
    N = RoundUp(off.device_resident_tokens, bs);
  } else if (off.device_kv_bytes > 0) {
    // Scan from largest block-multiple N < capacity - R down to min_N: exact even when |S| <= 2
    // (where double-buffered stage_bytes shrinks faster than or equal to dev_bytes growth).
    if (min_N + R >= capacity) {
      return plan;  // the minimum resident window already covers the whole context; no streaming needed
    }
    const int64_t lo = min_N / bs;
    const int64_t hi = std::max<int64_t>(lo, (capacity - R - 1) / bs);
    int64_t best = -1;
    for (int64_t blk = hi; blk >= lo; --blk) {
      const int64_t cand_N = blk * bs;
      if (cand_N + R >= capacity) continue;
      const uint64_t stage = off.stage_bytes > 0 ? off.stage_bytes : calc_stage_bytes(cand_N);
      if (calc_dev_bytes(cand_N) + stage <= off.device_kv_bytes) {
        best = cand_N;
        break;
      }
    }
    if (best < 0) {
      throw std::invalid_argument("device_kv_bytes (" + std::to_string(off.device_kv_bytes) +
                                  ") is too small to hold minimum resident window (" +
                                  std::to_string(min_N) + " tokens) plus staging buffer.");
    }
    N = best;
  } else {
    N = has_dense ? RoundUp(32768, bs) : RoundUp(off.hot_cache_tokens > 0 ? off.hot_cache_tokens : 32768, bs);
  }

  // Step 5: validate constraints.
  if (N < min_N) {
    throw std::invalid_argument("device_resident_tokens (" + std::to_string(N) +
                                ") must be >= " + std::to_string(min_N) +
                                " (max of chunk_size, local_window_size).");
  }
  if (N + R >= capacity) {
    return plan;  // entire context already fits on device; no streaming needed
  }

  const uint64_t default_stage = calc_stage_bytes(N);
  const uint64_t min_stage = default_stage / 2ULL;  // single-buffered minimum
  const uint64_t stage_bytes = off.stage_bytes > 0 ? off.stage_bytes : default_stage;
  if (has_dense && stage_bytes < min_stage) {
    throw std::invalid_argument("stage_bytes (" + std::to_string(stage_bytes) +
                                ") is smaller than one layer's host prefix (" +
                                std::to_string(min_stage) + " bytes).");
  }

  // Step 6: populate plan and session entries.
  plan.streaming = true;
  plan.device_resident_tokens = N;
  plan.rewind_slack_tokens = R;
  plan.hot_cache_tokens = has_dense ? 0 : (off.hot_cache_tokens > 0 ? off.hot_cache_tokens : N);
  plan.device_blocks_per_layer = static_cast<size_t>(calc_dev_blocks(N));
  plan.host_blocks_per_layer = static_cast<size_t>(host_blocks_per_layer);
  plan.device_kv_bytes = calc_dev_bytes(N);
  plan.host_pinned_bytes = used_host_bytes;
  plan.stage_bytes = stage_bytes;

  std::ostringstream streamed_csv;
  for (size_t i = 0; i < selected.size(); ++i) {
    plan.streamed_layers.push_back(selected[i]->layer_id);
    plan.streamed_key_inputs.push_back(selected[i]->key_input_name);
    if (i > 0) streamed_csv << ",";
    streamed_csv << selected[i]->key_input_name;
  }

  plan.session_entries.push_back({"session.kv_cache.streamed_inputs", streamed_csv.str()});
  plan.session_entries.push_back({"session.kv_cache.host_pinned_bytes", std::to_string(plan.host_pinned_bytes)});
  plan.session_entries.push_back({"session.kv_cache.dense_mode", off.dense_mode});
  plan.session_entries.push_back(
      {"session.kv_cache.zero_copy_max_query_tokens", std::to_string(off.zero_copy_max_query_tokens)});
  if (stage_bytes > 0) {
    plan.session_entries.push_back({"session.kv_cache.stage_bytes", std::to_string(stage_bytes)});
  }
  if (plan.hot_cache_tokens > 0) {
    plan.session_entries.push_back({"session.kv_cache.hot_cache_tokens", std::to_string(plan.hot_cache_tokens)});
    plan.session_entries.push_back({"ep.cuda.dsa_kv_hot_cache_tokens", std::to_string(plan.hot_cache_tokens)});
  }
  if (off.log) {
    plan.session_entries.push_back({"session.kv_cache.log", "1"});
  }

  return plan;
}

}  // namespace Generators
