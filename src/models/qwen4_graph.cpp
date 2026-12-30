// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Qwen3.8-Flash-Next NVFP4 CUDA-graph decode + MTP(1): model and device engine. See qwen4_graph.h.
#include "engine/kv_cache_format.h"
#include "engine/kv_cache_plan.h"
#include "engine/step_plan.h"
#include "env_utils.h"
#include "generator/generators.h"
#include "io/kv_cache.h"
#include "logging.h"
#include "onnx_proto_field_reader.h"
#include "qwen4_graph.h"
#include "qwen4_replay_geometry.h"
#include "runtime_profiles.h"
#include "session_options.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <system_error>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <iostream>

namespace Generators {

namespace {

using Clock = std::chrono::steady_clock;

const std::shared_ptr<const std::thread::id>& ExecutionThreadToken() {
  // Retaining the allocation distinguishes thread lifetimes even when an ID is reused.
  thread_local const auto token = std::make_shared<const std::thread::id>(std::this_thread::get_id());
  return token;
}

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

bool StartsWith(const std::string& value, const char* prefix) {
  return value.rfind(prefix, 0) == 0;
}

struct WarmupFlag {
  explicit WarmupFlag(Qwen4OrtRunHints& hints) : hints_{hints} { hints_.SetWarmup(true); }
  ~WarmupFlag() { hints_.SetWarmup(false); }
  WarmupFlag(const WarmupFlag&) = delete;
  WarmupFlag& operator=(const WarmupFlag&) = delete;
  Qwen4OrtRunHints& hints_;
};

size_t Elements(const std::vector<int64_t>& shape) {
  size_t count = 1;
  for (int64_t dim : shape) count *= static_cast<size_t>(dim);
  return count;
}

size_t AlignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// Symbolic / dynamic dimensions of the exported graphs are the batch (1) here.
std::vector<int64_t> FixedShape(std::vector<int64_t> shape) {
  for (int64_t& dim : shape) {
    if (dim <= 0) dim = 1;
  }
  return shape;
}

constexpr int kStatusRingSpinCheck = 1 << 16;
constexpr const char* kExternalInitializersFolderKey = "session.model_external_initializers_file_folder_path";
// Leaves submitting the replays of a session's captured graphs to this engine (Qwen4GraphEngine::SubmitQueuedWork).
constexpr const char* kQwen4DeferGraphSubmission = "ep.cuda.defer_graph_submission";

// What the replay validation reads of a tensor: its name, shape and element size. `slot_shape` is the shape of one slot (the
// tensor itself carries the slot dimension of a multi-slot device).
Qwen4ReplayTensor ReplayTensorOf(const std::string& name, const std::vector<int64_t>& slot_shape, const DevTensor& tensor) {
  return {name, slot_shape, Ort::SizeOf(tensor.type)};
}
// The cache inputs of `info` that depend on the KV capacity: every input under `prefix` (and past_position_ids).
std::vector<Qwen4CacheInput> CacheInputsOf(const SessionInfo& info, const char* prefix, bool with_positions) {
  std::vector<Qwen4CacheInput> inputs;
  for (const auto& name : info.GetInputNames()) {
    if (StartsWith(name, prefix) || (with_positions && name == "past_position_ids"))
      inputs.push_back({name, info.GetInputShape(name)});
  }
  return inputs;
}

}  // namespace

void ValidateQwen4CacheShapes(const std::vector<Qwen4CacheInput>& inputs, int kv_capacity, const std::string& graph,
                              size_t request_slots) {
  const auto fail = [&](const Qwen4CacheInput& input, const std::string& requirement) {
    std::ostringstream message;
    message << "qwen4_graph: model.qwen4_graph.kv_capacity (" << kv_capacity << ") does not match the " << graph
            << " input \"" << input.name << "\", declared as [";
    for (size_t i = 0; i < input.shape.size(); ++i) message << (i ? ", " : "") << input.shape[i];
    message << "]: " << requirement << ". Set kv_capacity to the capacity the graphs were exported with.";
    throw std::runtime_error(message.str());
  };
  for (const auto& input : inputs) {
    const auto& shape = input.shape;
    const size_t dot = input.name.rfind('.');
    const std::string tail = dot == std::string::npos ? input.name : input.name.substr(dot + 1);
    const bool is_cache = input.name.find("past_key_values.") != std::string::npos;
    if (input.name == "past_position_ids") {
      if (shape.size() != 2) fail(input, "expected [batch, kv_capacity]");
      if (shape[1] >= 0 && shape[1] < kv_capacity) fail(input, "dimension 1 must be static and at least kv_capacity");
      // The plane fills the position ids of slot b at b * kv_capacity, ORT reads them at b * dimension 1.
      if (request_slots > 1 && shape[1] >= 0 && shape[1] != kv_capacity) {
        fail(input, "with " + std::to_string(request_slots) +
                        " request slots dimension 1 must be exactly kv_capacity: the slots' rows lie kv_capacity apart");
      }
    } else if (is_cache && (tail == "key" || tail == "value")) {
      if (shape.size() != 4) fail(input, "expected [batch, 2, kv_capacity, 256|128|64]");
      if (shape[1] != 2 || (shape[3] != 256 && shape[3] != 128 && shape[3] != 64))
        fail(input, "the hand-off copies 2 KV heads of 256 channels (or 128 packed 4-bit / 64 packed 2-bit bytes)");
      if (shape[2] >= 0 && shape[2] != kv_capacity)
        fail(input, "dimension 2 (the cache length) must be static and kv_capacity long");
    } else if (is_cache && (tail == "key_side" || tail == "value_side")) {
      if (shape.size() != 4) fail(input, "expected [batch, 2, kv_capacity, side_extent]");
      if (shape[1] != 2 || shape[3] <= 0)
        fail(input, "side plane must have 2 KV heads and positive side extent");
      if (shape[2] >= 0 && shape[2] != kv_capacity)
        fail(input, "dimension 2 (the cache length) must be static and kv_capacity long");
    } else if (is_cache && tail == "index_key") {
      if (shape.size() != 3) fail(input, "expected [batch, kv_capacity / 4, 128]");
      if (shape[2] != 128) fail(input, "dimension 2 (the index-key width) must be 128");
      if (shape[1] >= 0 && shape[1] < kv_capacity / kQwen4IndexKeyRatio)
        fail(input, "dimension 1 must be static and hold one key per 4 positions");
    }
  }
}

std::vector<int64_t> ResolveQwen4CacheSlotShape(const std::string& name, std::vector<int64_t> shape, int kv_capacity) {
  const size_t dot = name.rfind('.');
  const std::string tail = dot == std::string::npos ? name : name.substr(dot + 1);
  const bool is_cache = name.find("past_key_values.") != std::string::npos;
  if (name == "past_position_ids" && shape.size() == 2) {
    if (shape[1] <= 0) shape[1] = kv_capacity;
  } else if (is_cache && (tail == "key" || tail == "value" || tail == "key_side" || tail == "value_side") &&
             shape.size() == 4) {
    if (shape[2] <= 0) shape[2] = kv_capacity;
  } else if (is_cache && tail == "index_key" && shape.size() == 3) {
    if (shape[1] <= 0) shape[1] = (kv_capacity / kQwen4IndexKeyRatio) + 1;
  }
  return FixedShape(std::move(shape));
}

std::vector<int64_t> Qwen4PromptIndexKeyShape(std::vector<int64_t> slot_shape, size_t end) {
  size_t blocks = 16384;
  while (blocks < end / kQwen4IndexKeyRatio + 1) blocks *= 2;
  slot_shape.at(1) = std::min(slot_shape.at(1), static_cast<int64_t>(blocks));
  return slot_shape;
}

Qwen4CacheStateKind ClassifyQwen4CacheState(const std::string& name) {
  const size_t dot = name.find('.', 16);
  const std::string suffix = dot == std::string::npos ? std::string{} : name.substr(dot + 1);
  if (suffix == "key" || suffix == "value" || suffix == "key_side" || suffix == "value_side") {
    return Qwen4CacheStateKind::kStore;
  }
  if (suffix == "index_key") return Qwen4CacheStateKind::kShared;
  return Qwen4CacheStateKind::kBank;
}

void RequireQwen4DenseHandoffStore(const std::string& name, ONNXTensorElementDataType store_type,
                                   const std::vector<int64_t>& store_slot_shape, ONNXTensorElementDataType dense_type,
                                   const std::vector<int64_t>& dense_shape) {
  if (name == "past_position_ids" || ClassifyQwen4CacheState(name) != Qwen4CacheStateKind::kStore) return;
  const auto reject = [&](const std::string& why) {
    throw std::runtime_error(
        "qwen4_graph: the dense prefill hand-off (prefill.enabled with a dense session) cannot "
        "move \"" +
        name + "\" into the decode store: " + why +
        ". Runtime KV cache formats with packed or side-plane storage need the unified prefill "
        "(no dense session) or prefill.enabled=false.");
  };
  const std::string suffix = name.substr(name.find('.', 16) + 1);
  if (suffix == "key_side" || suffix == "value_side") reject("it has no side-plane path");
  if (store_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 && store_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 &&
      store_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) {
    reject("it writes bfloat16, int8 or float8e4m3fn decode rows only");
  }
  if (store_slot_shape.size() != 4 || store_slot_shape[3] != 256) reject("it writes 256-channel decode rows only");
  if (dense_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 || dense_shape.size() != 4 ||
      (dense_shape[3] >= 0 && dense_shape[3] != 256)) {
    reject("it reads 256-channel bfloat16 dense rows only");
  }
}

void RequireQwen4HeadPrefillStore(const Qwen4HeadPrefillStore& store) {
  const auto reject = [](const std::string& why) {
    throw std::runtime_error(
        "qwen4_graph: the separate head-KV prefill (prefill.head_kv) cannot write the MTP head KV cache: " + why +
        ". Head caches with packed, side-plane or mixed-width storage need the unified prefill (no dense session) or "
        "prefill.enabled=false.");
  };
  if (store.has_side_plane) reject("it has no side-plane path");
  if (store.key_type != store.value_type) reject("it writes one storage type for both K and V");
  for (const auto* shape : {&store.key_shape, &store.value_shape}) {
    if (shape->size() != 4 || (*shape)[1] != 2 || (*shape)[3] != 256) {
      reject("it writes rows of 2 KV heads of 256 channels only");
    }
  }
  const bool quantized = store.key_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ||
                         store.key_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
  if (!quantized && store.key_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 &&
      store.key_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    reject("it writes bfloat16, float16, int8 or float8e4m3fn rows only");
  }
  const auto source = quantized ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 : store.key_type;
  if (store.source_key_type != source || store.source_value_type != source) {
    reject(quantized ? "it quantizes bfloat16 rows only"
                     : "it copies rows as they are, but the head-KV graph outputs another type than the cache");
  }
}

size_t ResolveQwen4MaxBatchSize(const Config& config) {
  constexpr long long kMaxSlots = Config::Model::Qwen4Graph::kMaxBatchSize;
  const auto checked = [&](long long requested, const char* setting) {
    if (requested < 1 || requested > kMaxSlots) {
      throw std::out_of_range(std::string(setting) + " must be in [1, " + std::to_string(kMaxSlots) +
                              "] for qwen4_graph, got " + std::to_string(requested));
    }
    return static_cast<size_t>(requested);
  };
  if (config.engine.dynamic_batching) {
    return checked(static_cast<long long>(config.engine.dynamic_batching->max_batch_size),
                   "engine.dynamic_batching.max_batch_size");
  }
  if (config.model.qwen4_graph.resolved_max_batch_size.has_value()) {
    return checked(static_cast<long long>(*config.model.qwen4_graph.resolved_max_batch_size),
                   "engine.dynamic_batching.max_batch_size");
  }
  // engine.static_batching is not read: it configures the Engine's static path in general, which the single-slot
  // backend always ignored, so a package may carry it with the Engine's default of four or a value of its own. Taking
  // that for a request for slots would turn such a package into a multi-slot one, or make it fail to load on a stack
  // that cannot serve several. engine.dynamic_batching above is no regression only because the single-slot backend
  // refused it.
  // 1 is the default, which leaves the choice to the settings below; any other value is the one asked for (the parser
  // refuses what lies outside [1, kMaxBatchSize], a programmatically built Config is checked here).
  if (config.model.qwen4_graph.max_batch_size != 1) {
    return checked(config.model.qwen4_graph.max_batch_size, "model.qwen4_graph.max_batch_size");
  }
  // search.batch_size defaults to 1 as well. The generic path refuses a batch_size below 1, so 0 or a negative value is not
  // mapped to one slot here either.
  if (config.search.batch_size != 1) {
    return checked(config.search.batch_size, "search.batch_size");
  }
  // The test hook is read as strictly as the settings above: a value that is not an integer in range is refused, not mapped
  // to one slot (an empty value counts as unset). GetEnv reads the process environment: on Windows getenv works on a copy
  // that SetEnvironmentVariable does not update, so a hook set after startup would not be seen.
  if (const std::string env = GetQwen4Env("MAX_BATCH_SIZE"); !env.empty()) {
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(env.c_str(), &end, 10);
    if (end == env.c_str() || *end != '\0' || errno == ERANGE) {
      throw std::out_of_range(std::string("ORT_QWEN4_MAX_BATCH_SIZE must be an integer in [1, ") + std::to_string(kMaxSlots) +
                              "] for qwen4_graph, got \"" + env + "\"");
    }
    return checked(parsed, "ORT_QWEN4_MAX_BATCH_SIZE");
  }
  return 1;
}

bool Qwen4HasSeparatePrefillSessions(const Config& config) {
  const auto& q = config.model.qwen4_graph;
  return q.prefill.enabled && !q.prefill.dense.filename.empty() && q.prefill.dense.filename != config.model.decoder.filename;
}

namespace {

Qwen4KvCacheLayers Qwen4KvLayersOf(const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) {
  if (!layers.has_value()) return std::nullopt;
  return std::span<const Qwen4KvCacheLayerFormat>(*layers);
}

}  // namespace

Qwen4KvFormatFeatures ResolveQwen4KvFormatFeatures(const Config& config, Qwen4KvCacheLayers layers) {
  namespace kvc = onnxruntime::kv_cache;
  Qwen4KvFormatFeatures out;
  std::vector<kvc::KvCacheFormatPair> pairs;

  // The storage width overrides the constructor's estimate only when every side of every cache layer has one.
  bool widths_resolved = true;
  if (!layers.has_value()) {
    // The graph is unread: the formats decoder.kv_cache.format declares. A relaxed declaration may not match the graph,
    // which may then keep kernel-private state (CPTC / recent window), so it fails closed. A layer the declaration
    // leaves on auto keeps a width of its own.
    const auto& kv_cache = config.model.decoder.kv_cache;
    if (!kv_cache.has_value() || !kv_cache->format.strict) widths_resolved = false;
    if (kv_cache.has_value() && !kv_cache->format.strict) {
      out.uses_cptc_or_window = true;
      out.disables_host_streaming = true;
    }
    try {
      for (const auto& p : ResolvePagedLayerKvFormats(config)) {
        if (p.k.IsAuto() || p.v.IsAuto()) widths_resolved = false;
        if (!p.IsAuto()) pairs.push_back(p);
      }
    } catch (...) {
      // Malformed specs are reported with full diagnostics by ValidateEffectiveKvCacheLayouts.
      out.disables_host_streaming = true;
    }
  } else {
    // The graph's own k_cache_format / v_cache_format attributes: a side without one stores the activation type or a
    // legacy static format of its own.
    for (const auto& layer : *layers) {
      kvc::KvCacheFormatPair p;
      const auto graph_side = [&](const std::string& spec, kvc::KvFormat& side) {
        if (spec.empty()) return;
        std::string err;
        if (!kvc::ParseKvFormat(spec, side, err)) {
          // ORT rejects the graph; until it does, assume the format keeps kernel-private state.
          out.disables_host_streaming = true;
          out.uses_cptc_or_window = true;
        }
      };
      graph_side(layer.k_cache_format, p.k);
      graph_side(layer.v_cache_format, p.v);
      if (p.k.IsAuto() || p.v.IsAuto()) widths_resolved = false;
      if (!p.IsAuto()) pairs.push_back(p);
    }
  }

  auto side_is_streamable = [](const kvc::KvFormat& f, int& elem_bytes_out) -> bool {
    if (f.IsAuto()) return true;
    const auto c = kvc::ClassifyKvSideCodec(f, kvc::kDataTypeBFloat16);
    if (c.kind == kvc::KvSideCodecKind::kUnsupported || c.rotate_hadamard || c.rotate_rht) return false;
    if (c.kind == kvc::KvSideCodecKind::kFp16 || c.kind == kvc::KvSideCodecKind::kBf16) {
      elem_bytes_out = 2;
      return true;
    }
    if (c.kind == kvc::KvSideCodecKind::kInt8StaticFp32 && c.static_per_channel) {
      elem_bytes_out = 1;
      return true;
    }
    return false;
  };

  int uniform_bytes = 0;
  bool uniform_valid = true;
  for (const auto& p : pairs) {
    if (p.window.has_value() || p.k.encoding == kvc::KvEncoding::kCptc || p.v.encoding == kvc::KvEncoding::kCptc) {
      out.uses_cptc_or_window = true;
      out.disables_host_streaming = true;
    }
    int kb = 0, vb = 0;
    if (!side_is_streamable(p.k, kb) || !side_is_streamable(p.v, vb)) {
      out.disables_host_streaming = true;
      uniform_valid = false;
    } else {
      for (int b : {kb, vb}) {
        if (b <= 0) {
          uniform_valid = false;
          continue;
        }
        if (uniform_bytes == 0)
          uniform_bytes = b;
        else if (uniform_bytes != b)
          uniform_valid = false;
      }
    }
  }
  if (!out.disables_host_streaming && widths_resolved && uniform_valid && uniform_bytes > 0) {
    out.resolved_elem_bytes = uniform_bytes;
  }
  return out;
}

namespace {

bool IsQuantizedKvStorage(int elem_type) {
  return elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN ||
         elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2;
}

// The format one side of a cache layer stores, or nullopt when it cannot be determined. A side without a format
// attribute gets the format ORT's KvCacheLayoutTransformer assumes for it: native for a 16/32-bit cache, else static
// scales unless k|v_quant_type says otherwise (DynamicSparseAttention has no such attribute and uses PER_CHANNEL).
std::optional<onnxruntime::kv_cache::KvFormat> StoredKvFormat(const std::string& spec,
                                                              const Qwen4KvCacheSideStorage& storage) {
  namespace kvc = onnxruntime::kv_cache;
  kvc::KvFormat format;
  if (!spec.empty()) {
    std::string err;
    if (!kvc::ParseKvFormat(spec, format, err)) return std::nullopt;
  }
  if (!format.IsAuto()) return format;
  switch (storage.elem_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      format.element = kvc::KvLogicalType::kFloat16;
      return format;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
      format.element = kvc::KvLogicalType::kBFloat16;
      return format;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return format;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      format.element = kvc::KvLogicalType::kInt8;
      format.bits_per_value = 8;
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
      format.element = kvc::KvLogicalType::kFloat8E4M3FN;
      format.bits_per_value = 8;
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      format.element = kvc::detail::ToLowerCopy(storage.cache_dtype) == "float4e2m1" ? kvc::KvLogicalType::kFloat4E2M1
                                                                                     : kvc::KvLogicalType::kInt4;
      format.bits_per_value = 4;
      break;
    default:
      return std::nullopt;
  }
  format.encoding = kvc::KvEncoding::kScalarLinear;
  format.scale.type = kvc::kDataTypeFloat;
  const std::string quant = kvc::detail::ToLowerCopy(storage.quant_type);
  if (quant.empty() || quant == "per_channel") {
    format.scale.granularity = kvc::KvQuantGranularity::kPerChannel;
  } else if (quant == "per_token_head") {
    format.scale.granularity = kvc::KvQuantGranularity::kPerTokenHead;
  } else {
    format.scale.granularity = kvc::KvQuantGranularity::kPerTensor;
  }
  return format;
}

bool SameStoredKvSide(const std::string& a_spec, const Qwen4KvCacheSideStorage& a, const std::string& b_spec,
                      const Qwen4KvCacheSideStorage& b) {
  if (a.elem_type != b.elem_type) return false;
  if (a.head_extent > 0 && b.head_extent > 0 && a.head_extent != b.head_extent) return false;
  const auto a_format = StoredKvFormat(a_spec, a);
  const auto b_format = StoredKvFormat(b_spec, b);
  return a_format.has_value() && b_format.has_value() && *a_format == *b_format;
}

bool StoresStaticKvScales(const std::string& spec, const Qwen4KvCacheSideStorage& storage) {
  const auto format = StoredKvFormat(spec, storage);
  return format.has_value() && format->NeedsStaticScale();
}

std::string ValueInputOf(const std::string& key_input) {
  return key_input.substr(0, key_input.size() - std::string_view("key").size()) + "value";
}

// One side of a KV cache layer that has static scales.
struct StaticKvSide {
  std::string cache_input;
  const char* scales;  // "key scales" or "value scales"
  const Qwen4KvCacheSideStorage* storage;
};

std::vector<StaticKvSide> StaticKvSides(std::span<const Qwen4KvCacheLayerFormat> layers) {
  std::vector<StaticKvSide> sides;
  for (const auto& layer : layers) {
    if (StoresStaticKvScales(layer.k_cache_format, layer.k_storage)) {
      sides.push_back({layer.key_input, "key scales", &layer.k_storage});
    }
    if (StoresStaticKvScales(layer.v_cache_format, layer.v_storage)) {
      sides.push_back({ValueInputOf(layer.key_input), "value scales", &layer.v_storage});
    }
  }
  return sides;
}

// Pairs the static sides of two graphs that store the same KV formats (SameQwen4KvFormats).
std::vector<std::pair<StaticKvSide, StaticKvSide>> PairStaticKvSides(std::span<const Qwen4KvCacheLayerFormat> a,
                                                                     std::span<const Qwen4KvCacheLayerFormat> b) {
  std::map<std::string, StaticKvSide> b_sides;
  for (auto& side : StaticKvSides(b)) b_sides.emplace(side.cache_input, side);
  std::vector<std::pair<StaticKvSide, StaticKvSide>> pairs;
  for (auto& side : StaticKvSides(a)) pairs.emplace_back(side, b_sides.at(side.cache_input));
  return pairs;
}

std::string UnverifiedKvScales(const std::string& graph, const StaticKvSide& side) {
  return "the static " + std::string(side.scales) + " of " + graph + " for '" + side.cache_input +
         "' cannot be verified: " + side.storage->scale_error;
}

}  // namespace

bool Qwen4GraphChoiceKeepsKvFormats(const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& decoder_layers,
                                    bool format_declared) {
  if (format_declared || !decoder_layers.has_value()) return true;
  return std::any_of(decoder_layers->begin(), decoder_layers->end(), [](const Qwen4KvCacheLayerFormat& layer) {
    return !layer.k_cache_format.empty() || !layer.v_cache_format.empty() ||
           IsQuantizedKvStorage(layer.k_storage.elem_type) || IsQuantizedKvStorage(layer.v_storage.elem_type);
  });
}

bool SameQwen4KvFormats(std::span<const Qwen4KvCacheLayerFormat> a, std::span<const Qwen4KvCacheLayerFormat> b) {
  const auto by_input = [](std::span<const Qwen4KvCacheLayerFormat> layers) {
    std::map<std::string, const Qwen4KvCacheLayerFormat*> formats;
    for (const auto& layer : layers) formats[layer.key_input] = &layer;
    return formats;
  };
  const auto a_layers = by_input(a);
  const auto b_layers = by_input(b);
  const auto same_layer = [](const auto& x, const auto& y) {
    const Qwen4KvCacheLayerFormat& l = *x.second;
    const Qwen4KvCacheLayerFormat& r = *y.second;
    return x.first == y.first && SameStoredKvSide(l.k_cache_format, l.k_storage, r.k_cache_format, r.k_storage) &&
           SameStoredKvSide(l.v_cache_format, l.v_storage, r.v_cache_format, r.v_storage);
  };
  return std::equal(a_layers.begin(), a_layers.end(), b_layers.begin(), b_layers.end(), same_layer);
}

void ValidateQwen4SharedHeadKvFormats(const Qwen4HeadKvGraph& a, const Qwen4HeadKvGraph& b) {
  if (!a.layers.has_value() && !b.layers.has_value()) return;
  const std::string pair = "qwen4_graph: " + a.label + " and " + b.label + " share the MTP head KV cache, but ";
  if (a.layers.has_value() != b.layers.has_value()) {
    throw std::runtime_error(pair + "the KV cache format of " + (a.layers.has_value() ? b.label : a.label) +
                             " cannot be read, so the formats cannot be compared. Use ONNX graphs for both.");
  }
  // The fold target prefixes the head's cache inputs with "head."; the standalone head graphs do not.
  const auto head_layers = [](const Qwen4HeadKvGraph& graph) {
    auto layers = *graph.layers;
    for (auto& layer : layers) {
      if (StartsWith(layer.key_input, "head.")) layer.key_input.erase(0, std::string_view("head.").size());
    }
    return layers;
  };
  const auto a_layers = head_layers(a);
  const auto b_layers = head_layers(b);
  if (!SameQwen4KvFormats(a_layers, b_layers)) {
    throw std::runtime_error(pair +
                             "they store it in different formats (storage type, codec, scale granularity or rotation). "
                             "Write the same KV cache format into every graph that binds the head cache.");
  }
  for (const auto& [a_side, b_side] : PairStaticKvSides(a_layers, b_layers)) {
    for (const auto& [graph, side] : {std::pair(&a, &a_side), std::pair(&b, &b_side)}) {
      if (side->storage->static_scales.empty()) {
        throw std::runtime_error(pair + UnverifiedKvScales(graph->label, *side) +
                                 ". Store the scales as an FP32 initializer in every graph that binds the head cache.");
      }
    }
    if (a_side.storage->static_scales != b_side.storage->static_scales) {
      throw std::runtime_error(pair + "their static " + a_side.scales + " for '" + a_side.cache_input +
                               "' differ, so each would misread the rows the other wrote. Export every graph that "
                               "binds the head cache with the same scales.");
    }
  }
}

void RequireSameQwen4KvCacheContract(const std::string& graph, const Qwen4KvCacheContract& original,
                                     const Qwen4KvCacheContract& reopened) {
  const auto fail = [&](const std::string& what) {
    throw std::runtime_error("qwen4_graph: " + graph +
                             " was reopened from the model folder for another Engine thread, but " + what +
                             ". The file must be the graph the model was created with; reload the model.");
  };
  if (original.layers.has_value() != reopened.layers.has_value()) {
    fail("its KV cache formats cannot be compared with those of the original graph");
  }
  if (original.layers.has_value() && !SameQwen4KvFormats(*original.layers, *reopened.layers)) {
    fail("it stores other KV cache formats than the original graph");
  }
  if (original.layers.has_value()) {
    for (const auto& [before, after] : PairStaticKvSides(*original.layers, *reopened.layers)) {
      if (before.storage->static_scales == after.storage->static_scales) continue;
      if (after.storage->static_scales.empty()) fail(UnverifiedKvScales("the reopened graph", after));
      if (before.storage->static_scales.empty()) fail(UnverifiedKvScales("the original graph", before));
      fail("it has other static " + std::string(after.scales) + " for '" + after.cache_input +
           "' than the original graph");
    }
  }
  const auto by_name = [](const Qwen4KvCacheContract& contract) {
    std::map<std::string, std::pair<int, std::vector<int64_t>>> tensors;
    for (const auto& tensor : contract.tensors) tensors[tensor.name] = {tensor.elem_type, tensor.shape};
    return tensors;
  };
  const auto expected = by_name(original);
  const auto actual = by_name(reopened);
  for (const auto& [name, tensor] : expected) {
    const auto it = actual.find(name);
    if (it == actual.end()) {
      fail("it has no '" + name + "'");
    } else if (it->second != tensor) {
      fail("'" + name + "' has another type or shape");
    }
  }
  for (const auto& entry : actual) {
    if (expected.count(entry.first) == 0) fail("it adds '" + entry.first + "'");
  }
}

void RequireReadableQwen4SharedKvScales(const std::string& graph, const Qwen4KvCacheContract& contract) {
  if (contract.layers.has_value()) return;
  std::set<std::string> names;
  for (const auto& tensor : contract.tensors) names.insert(tensor.name);
  for (const auto& tensor : contract.tensors) {
    if (tensor.name.find("past_key_values.") == std::string::npos || !IsQuantizedKvStorage(tensor.elem_type)) continue;
    const std::string tail = tensor.name.substr(tensor.name.rfind('.') + 1);
    if ((tail != "key" && tail != "value") || names.count(tensor.name + "_side") != 0) continue;
    throw std::runtime_error("qwen4_graph: " + graph + " shares the quantized KV cache '" + tensor.name +
                             "' with another writer, but the graph cannot be read, so the static scales of the cache "
                             "cannot be verified. Use an ONNX graph.");
  }
}

void ValidateQwen4PrefillKvScales(const std::string& graph, std::span<const Qwen4KvCacheLayerFormat> layers,
                                  const Qwen4QsaConstants::Set& target, const Qwen4QsaConstants::Set& head) {
  for (const auto& side : StaticKvSides(layers)) {
    const bool is_head = StartsWith(side.cache_input, "head.");
    const Qwen4QsaConstants::Set& set = is_head ? head : target;
    const auto& constants = side.scales[0] == 'k' ? set.host_kscale : set.host_vscale;
    const size_t layer_begin = side.cache_input.find("past_key_values.") + std::string_view("past_key_values.").size();
    int layer = -1;
    std::from_chars(side.cache_input.data() + layer_begin, side.cache_input.data() + side.cache_input.size(), layer);
    const auto written = constants.find(layer);
    if (written == constants.end()) continue;
    const std::string pair = "qwen4_graph: the separate prefill (prefill.constants) writes the KV cache " + graph +
                             " reads, but ";
    const std::vector<float>& read = side.storage->static_scales;
    if (read.empty()) {
      throw std::runtime_error(pair + UnverifiedKvScales(graph, side) +
                               ". Store the scales as an FP32 initializer in the graph.");
    }
    // The constants hold one scale per channel, also for a PER_TENSOR cache.
    const bool same = read.size() == 1 ? std::all_of(written->second.begin(), written->second.end(),
                                                     [&](float scale) { return scale == read.front(); })
                                       : written->second == read;
    if (!same) {
      throw std::runtime_error(pair + "their static " + side.scales + " for '" + side.cache_input +
                               "' differ, so the graph would misread the rows the prefill quantized. Export the "
                               "constants with the scales of the graph, or use the unified prefill.");
    }
  }
}

void ValidateQwen4MultiSlotConfig(const Config& config, Qwen4KvCacheLayers layers) {
  const size_t slots = ResolveQwen4MaxBatchSize(config);
  if (slots <= 1) return;
  const auto& q = config.model.qwen4_graph;
  const std::string needs = "qwen4_graph: " + std::to_string(slots) +
                            " request slots (model.qwen4_graph.max_batch_size, engine.dynamic_batching.max_batch_size "
                            "or search.batch_size) need ";
  if (ResolveQwen4KvFormatFeatures(config, layers).uses_cptc_or_window) {
    throw std::runtime_error(
        "qwen4_graph: " + std::to_string(slots) +
        " request slots are not supported with CPTC / recent-window KV cache formats (k4v4_cptc, k4v2_cptc): "
        "ORT's DynamicSparseAttention keeps sink/ring state per local batch index, which cannot be sliced across "
        "independent request slots. Set max_batch_size to 1 or use a stateless KV format (fp16, int8, k8v4, nvfp4_g16).");
  }
  if (!q.fold.enabled) {
    throw std::runtime_error(needs +
                             "the folded verify path (model.qwen4_graph.fold.enabled): every other decode path runs one "
                             "request slot. Set max_batch_size to 1 or enable the fold stack.");
  }
  if (!q.prefill.enabled || Qwen4HasSeparatePrefillSessions(config)) {
    throw std::runtime_error(needs +
                             "the unified fast prefill (model.qwen4_graph.prefill.enabled with the fold model as the dense "
                             "graph, that is without a separate prefill.dense.filename): the prompt of a slot is ingested "
                             "chunk by chunk through the fold target, the only prompt path that addresses one slot. Neither "
                             "the decode-graph prompt path (prefill.enabled=false) nor a separate dense prefill graph can. "
                             "Set max_batch_size to 1 or enable the unified prefill.");
  }
  if (!q.fold.head_r2.filename.empty() && config.model.dflash2.filename.empty()) {
    throw std::runtime_error(needs +
                             "the DFlash2 drafter (model.dflash2.filename) when the folded stack has an internal MTP head "
                             "(model.qwen4_graph.fold.head_r2.filename): the head state and its drafting are not "
                             "slot-addressed, so only the DFlash2 drafter proposes drafts for several slots. Set "
                             "max_batch_size to 1 or configure model.dflash2.");
  }
}

int Qwen4MtpHeadKvSessionCount(const Config& config) {
  const auto& q = config.model.qwen4_graph;
  if (!q.mtp.enabled) return 0;
  if (!q.fold.enabled) return 2;  // the S=1 and S=2 head sessions
  int sessions = 1;               // the fold target binds the head state
  if (!q.fold.head_r2.filename.empty() && config.model.dflash2.filename.empty()) ++sessions;
  if (Qwen4HasSeparatePrefillSessions(config) && !q.prefill.head_kv.filename.empty()) ++sessions;
  return sessions;
}

void ValidateQwen4MtpHeadKvFormat(const Config& config, bool head_kv_uses_cptc_or_window) {
  const int sessions = Qwen4MtpHeadKvSessionCount(config);
  if (!head_kv_uses_cptc_or_window || sessions <= 1) return;
  throw std::runtime_error(
      "qwen4_graph: the MTP head KV cache is shared by " + std::to_string(sessions) +
      " ORT sessions (" + (config.model.qwen4_graph.fold.enabled ? std::string("the fold target with fold.head_r2 and/or the separate prefill.head_kv graph") : std::string("the S=1 and S=2 head sessions")) +
      "), which is not supported with CPTC / recent-window KV cache formats (k4v4_cptc, k4v2_cptc): each session keeps "
      "the cache's sink/ring state privately, so a session that did not write the head history would read it missing or "
      "stale. Give the head caches a stateless KV format (head graphs that store one, declared by a "
      "kv_cache.format.overrides entry for them or a stateless global preset), or use the fold stack with a unified "
      "prefill and no fold.head_r2.");
}

void ValidateQwen4BatchedTargetOutputs(size_t request_slots, const std::vector<std::string>& output_names) {
  if (request_slots <= 1) return;
  const std::string needs = "qwen4_graph: " + std::to_string(request_slots) +
                            " request slots need a target graph with compact recurrent-state replay (state_update.* "
                            "outputs: every slot keeps its own accepted prefix), but ";
  bool compact_state = false;
  for (const std::string& name : output_names) {
    if (StartsWith(name, "state_update.")) compact_state = true;
    if (StartsWith(name, "present_mid") || StartsWith(name, "head.present_mid")) {
      throw std::runtime_error(needs + "the target is a ring-bank graph (it has the intermediate-state output '" + name +
                               "'). Set max_batch_size to 1 or export the target with compact state updates.");
    }
  }
  if (!compact_state) {
    throw std::runtime_error(needs + "the target graph has none. Set max_batch_size to 1 or export the target with compact state updates.");
  }
}

void ValidateQwen4BatchedVerifyRows(size_t request_slots, int verify_rows) {
  if (request_slots <= 1 || verify_rows > 2) return;
  throw std::runtime_error("qwen4_graph: " + std::to_string(request_slots) +
                           " request slots need a target graph that verifies at least 3 rows per step, but this one verifies " +
                           std::to_string(verify_rows) +
                           ": the batched fold inputs of a 2-row target keep the single-slot control and context sizes (8 and 2 "
                           "words), while the plane prepares 16 control words and 2 * rows context words per slot. Set "
                           "max_batch_size to 1 or export the target with at least 2 draft tokens.");
}

size_t Qwen4BatchedTargetStatusCount(size_t single_slot_status_count, size_t qsa_layer_count, int batch) {
  return single_slot_status_count + qsa_layer_count * static_cast<size_t>(std::max(batch, 1) - 1);
}

std::optional<std::vector<std::string>> ReadQwen4OnnxOutputNames(const std::filesystem::path& model_file) {
  constexpr uint32_t kModelGraph = 7;     // onnx.ModelProto.graph
  constexpr uint32_t kGraphOutput = 12;   // onnx.GraphProto.output
  constexpr uint32_t kValueInfoName = 1;  // onnx.ValueInfoProto.name
  constexpr uint64_t kMaxValueInfoBytes = uint64_t{1} << 20;

  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;

  std::vector<std::string> names;
  bool has_graph = false;
  ProtoFieldReader model(file, 0, static_cast<uint64_t>(file_size));
  ProtoFieldReader::Field field;
  while (model.Next(field)) {
    if (field.number != kModelGraph || !field.length_delimited) continue;
    if (has_graph) return std::nullopt;
    has_graph = true;
    ProtoFieldReader graph(file, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field output;
    while (graph.Next(output)) {
      if (output.number != kGraphOutput || !output.length_delimited) continue;
      std::string value_info;
      if (output.payload_size > kMaxValueInfoBytes || !graph.ReadPayload(output, value_info)) return std::nullopt;
      std::istringstream value_info_stream(value_info);
      ProtoFieldReader info(value_info_stream, 0, value_info.size());
      ProtoFieldReader::Field entry;
      std::string name;
      while (info.Next(entry)) {
        if (entry.number == kValueInfoName && entry.length_delimited && !info.ReadPayload(entry, name)) return std::nullopt;
      }
      if (info.Failed() || name.empty()) return std::nullopt;
      names.push_back(std::move(name));
    }
    if (graph.Failed()) return std::nullopt;
  }
  if (model.Failed() || !has_graph || names.empty()) return std::nullopt;
  return names;
}

static std::optional<int64_t> ReadQwen4OnnxPrefixCommitAttribute(std::istream& stream, uint64_t size,
                                                                 std::string_view attribute) {
  constexpr uint32_t kModelGraph = 7;     // onnx.ModelProto.graph
  constexpr uint32_t kGraphNode = 1;      // onnx.GraphProto.node
  constexpr uint32_t kNodeOpType = 4;     // onnx.NodeProto.op_type
  constexpr uint32_t kNodeAttribute = 5;  // onnx.NodeProto.attribute
  constexpr uint32_t kAttrName = 1;       // onnx.AttributeProto.name
  constexpr uint32_t kAttrInt = 3;        // onnx.AttributeProto.i
  constexpr uint64_t kMaxNodeBytes = uint64_t{1} << 20;

  ProtoFieldReader model(stream, 0, size);
  ProtoFieldReader::Field field;
  while (model.Next(field)) {
    if (field.number != kModelGraph || !field.length_delimited) continue;
    ProtoFieldReader graph(stream, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field node_field;
    while (graph.Next(node_field)) {
      if (node_field.number != kGraphNode || !node_field.length_delimited) continue;
      std::string node_bytes;
      if (node_field.payload_size > kMaxNodeBytes || !graph.ReadPayload(node_field, node_bytes)) return std::nullopt;
      std::istringstream node_stream(node_bytes);
      ProtoFieldReader node(node_stream, 0, node_bytes.size());
      ProtoFieldReader::Field nf;
      std::string op_type;
      std::optional<int64_t> value;
      while (node.Next(nf)) {
        if (nf.number == kNodeOpType && nf.length_delimited) {
          if (!node.ReadPayload(nf, op_type)) return std::nullopt;
        } else if (nf.number == kNodeAttribute && nf.length_delimited) {
          std::string attr_bytes;
          if (!node.ReadPayload(nf, attr_bytes)) return std::nullopt;
          std::istringstream attr_stream(attr_bytes);
          ProtoFieldReader attr(attr_stream, 0, attr_bytes.size());
          ProtoFieldReader::Field af;
          std::string attr_name;
          std::optional<int64_t> attr_int;
          while (attr.Next(af)) {
            if (af.number == kAttrName && af.length_delimited) {
              if (!attr.ReadPayload(af, attr_name)) return std::nullopt;
            } else if (af.number == kAttrInt && !af.length_delimited) {
              attr_int = static_cast<int64_t>(af.varint_value);
            }
          }
          if (attr.Failed()) return std::nullopt;
          if (attr_name == attribute && attr_int.has_value()) {
            value = attr_int;
          }
        }
      }
      if (node.Failed()) return std::nullopt;
      if (op_type == "SpeculativePrefixCommit") {
        return value;
      }
    }
    if (graph.Failed()) return std::nullopt;
  }
  return std::nullopt;
}

static std::optional<int64_t> ReadQwen4OnnxPrefixCommitAttribute(const std::filesystem::path& model_file,
                                                                 std::string_view attribute) {
  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;
  return ReadQwen4OnnxPrefixCommitAttribute(file, static_cast<uint64_t>(file_size), attribute);
}

std::optional<int64_t> ReadQwen4OnnxSpeculativePrefixCommitHeadRows(const std::filesystem::path& model_file) {
  return ReadQwen4OnnxPrefixCommitAttribute(model_file, "head_rows");
}

bool Qwen4OnnxPrefixCommitUsesActiveRows(const std::filesystem::path& model_file) {
  return ReadQwen4OnnxPrefixCommitAttribute(model_file, "use_active_verify_rows") == 1;
}

void ValidateQwen4FoldHeadRows(std::optional<int64_t> head_rows, int verify_rows) {
  if (!head_rows.has_value() || *head_rows == verify_rows) return;
  throw std::runtime_error("qwen4_graph: SpeculativePrefixCommit head_rows attribute (" + std::to_string(*head_rows) +
                           ") does not match the target verify width (" + std::to_string(verify_rows) + ")");
}

void ValidateQwen4TargetModelFile(size_t request_slots, const std::filesystem::path& model_file) {
  if (request_slots <= 1) return;
  if (const auto output_names = ReadQwen4OnnxOutputNames(model_file)) {
    ValidateQwen4BatchedTargetOutputs(request_slots, *output_names);
  }
}

std::string NormalizeQwen4ContextTier(const std::string& request) {
  std::string tier;
  tier.reserve(request.size());
  for (const char c : request) {
    const bool upper = c >= 'A' && c <= 'Z';
    if (!upper && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9')) {
      throw std::invalid_argument("ORT_QWEN4_CONTEXT_LENGTH='" + request +
                                  "' is not a context tier: use 2k, 8k, 16k, 32k, 64k, 128k, 256k, 512k, 1m or a token count");
    }
    tier.push_back(upper ? static_cast<char>(c - 'A' + 'a') : c);
  }
  static constexpr std::pair<const char*, const char*> kTierOfCount[] = {
      {"2048", "2k"}, {"8192", "8k"}, {"16384", "16k"}, {"32768", "32k"}, {"65536", "64k"}, {"131072", "128k"}, {"262144", "256k"}, {"524288", "512k"}, {"1048576", "1m"}};
  for (const auto& [count, name] : kTierOfCount) {
    if (tier == count) return name;
  }
  return tier;
}

std::string ResolveQwen4TargetGraphFilename(const std::string& decoder_filename, const std::string& context_request,
                                            const std::string& mtp_drafts,
                                            const std::function<bool(const std::string&)>& exists) {
  const std::string tier = NormalizeQwen4ContextTier(context_request);
  // Config paths are validated to be relative and free of "..", so the folder of the decoder stays inside the model folder.
  const std::string folder = std::filesystem::path(decoder_filename).parent_path().generic_string();
  const auto next_to_decoder = [&folder](const std::string& name) { return folder.empty() ? name : folder + "/" + name; };

  if (!tier.empty()) {
    const std::string tier_graph = next_to_decoder("model_" + tier + ".onnx");
    const std::string dynamic_graph = next_to_decoder("model_dynamic_ctx.onnx");
    const std::vector<std::string> candidates =
        tier == "32k" ? std::vector<std::string>{tier_graph, decoder_filename, dynamic_graph}
        : tier == "512k"
            ? std::vector<std::string>{tier_graph, next_to_decoder("model_1m.onnx"), dynamic_graph, decoder_filename}
            : std::vector<std::string>{tier_graph, dynamic_graph, decoder_filename};
    for (const std::string& candidate : candidates) {
      if (exists(candidate)) return candidate;
    }
    std::string tried;
    for (const std::string& candidate : candidates) tried += (tried.empty() ? "'" : ", '") + candidate + "'";
    throw std::runtime_error("qwen4_graph: ORT_QWEN4_CONTEXT_LENGTH=" + context_request +
                             " names the context tier '" + tier + "', but the model folder has none of " + tried);
  }

  const int drafts = std::atoi(mtp_drafts.c_str());
  if (drafts >= 1 && drafts <= 3) {
    const std::string name = "model_s" + std::to_string(drafts + 1) + ".onnx";
    for (const std::string& candidate : {next_to_decoder(name), "target/" + name}) {
      if (exists(candidate)) return candidate;
    }
  }
  return decoder_filename;
}

std::string ResolveQwen4AuxiliaryGraphFilename(const std::string& configured_filename, const std::string& context_request,
                                               const std::function<bool(const std::string&)>& exists) {
  const std::string tier = NormalizeQwen4ContextTier(context_request);
  if (tier.empty() || configured_filename.empty()) {
    return configured_filename;
  }
  const std::filesystem::path configured_path{configured_filename};
  const std::string folder = configured_path.parent_path().generic_string();
  const std::string stem = configured_path.stem().generic_string();
  const std::string ext = configured_path.extension().generic_string();
  const auto in_folder = [&folder](const std::string& name) { return folder.empty() ? name : folder + "/" + name; };
  const std::string tier_graph = in_folder(stem + "_" + tier + ext);
  const std::string dynamic_graph = in_folder(stem + "_dynamic_ctx" + ext);
  const std::vector<std::string> candidates =
      tier == "32k" ? std::vector<std::string>{tier_graph, configured_filename, dynamic_graph}
                    : std::vector<std::string>{tier_graph, dynamic_graph, configured_filename};
  for (const std::string& candidate : candidates) {
    if (exists(candidate)) return candidate;
  }
  std::string tried;
  for (const std::string& candidate : candidates) tried += (tried.empty() ? "'" : ", '") + candidate + "'";
  throw std::runtime_error("qwen4_graph: ORT_QWEN4_CONTEXT_LENGTH=" + context_request +
                           " names the context tier '" + tier + "', but the model folder has none of " + tried);
}

namespace {

class MemoryReadBuf final : public std::streambuf {
 public:
  MemoryReadBuf(const char* data, size_t size)
      : begin_(const_cast<char*>(data)), end_(const_cast<char*>(data) + size) {
    setg(begin_, begin_, end_);
  }

 protected:
  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
    if ((which & std::ios_base::in) == 0) return pos_type(off_type(-1));
    const off_type len = static_cast<off_type>(end_ - begin_);
    off_type base = 0;
    if (dir == std::ios_base::cur) {
      base = static_cast<off_type>(gptr() - begin_);
    } else if (dir == std::ios_base::end) {
      base = len;
    } else if (dir != std::ios_base::beg) {
      return pos_type(off_type(-1));
    }
    if (off < -base || off > len - base) return pos_type(off_type(-1));
    const off_type next = base + off;
    setg(begin_, begin_ + static_cast<ptrdiff_t>(next), end_);
    return pos_type(next);
  }

  pos_type seekpos(pos_type sp, std::ios_base::openmode which) override {
    return seekoff(off_type(sp), std::ios_base::beg, which);
  }

 private:
  char* begin_;
  char* end_;
};

constexpr uint64_t kMaxQwen4ValueInfoBytes = uint64_t{1} << 20;

// Reads one onnx.ValueInfoProto into `out` when `wanted` accepts its name. Returns false when the message is malformed
// or a wanted value is not a tensor.
bool ReadQwen4TensorValueInfo(const std::string& value_info, const std::function<bool(const std::string&)>& wanted,
                              std::optional<Qwen4CacheInput>& out) {
  constexpr uint32_t kValueInfoName = 1;   // onnx.ValueInfoProto.name
  constexpr uint32_t kValueInfoType = 2;   // onnx.ValueInfoProto.type
  constexpr uint32_t kTypeTensor = 1;      // onnx.TypeProto.tensor_type
  constexpr uint32_t kTypeSequence = 4;    // onnx.TypeProto.sequence_type
  constexpr uint32_t kTypeMap = 5;         // onnx.TypeProto.map_type
  constexpr uint32_t kTypeOpaque = 7;      // onnx.TypeProto.opaque_type
  constexpr uint32_t kTypeSparse = 8;      // onnx.TypeProto.sparse_tensor_type
  constexpr uint32_t kTypeOptional = 9;    // onnx.TypeProto.optional_type
  constexpr uint32_t kTensorElemType = 1;  // onnx.TypeProto.Tensor.elem_type
  constexpr uint32_t kTensorShape = 2;     // onnx.TypeProto.Tensor.shape
  constexpr uint32_t kShapeDim = 1;        // onnx.TensorShapeProto.dim
  constexpr uint32_t kDimValue = 1;        // onnx.TensorShapeProto.Dimension.dim_value
  constexpr uint32_t kDimParam = 2;        // onnx.TensorShapeProto.Dimension.dim_param

  out.reset();
  MemoryReadBuf info_buf(value_info.data(), value_info.size());
  std::istream info_stream(&info_buf);
  ProtoFieldReader info(info_stream, 0, value_info.size());
  ProtoFieldReader::Field entry;
  std::string name;
  bool has_type = false;
  ProtoFieldReader::Field type_field;
  while (info.Next(entry)) {
    if (entry.number == kValueInfoName && entry.length_delimited) {
      if (!info.ReadPayload(entry, name)) return false;
    } else if (entry.number == kValueInfoType && entry.length_delimited) {
      has_type = true;
      type_field = entry;
    }
  }
  if (info.Failed() || name.empty()) return false;
  if (!wanted(name)) return true;
  if (!has_type) return false;

  ProtoFieldReader type_reader(info_stream, type_field.payload_begin,
                               type_field.payload_begin + type_field.payload_size);
  ProtoFieldReader::Field tf;
  bool has_tensor = false;
  ProtoFieldReader::Field tensor_field;
  while (type_reader.Next(tf)) {
    if (tf.number == kTypeTensor && tf.length_delimited) {
      has_tensor = true;
      tensor_field = tf;
    } else if (tf.number == kTypeSequence || tf.number == kTypeMap || tf.number == kTypeOpaque ||
               tf.number == kTypeSparse || tf.number == kTypeOptional) {
      has_tensor = false;
    }
  }
  if (type_reader.Failed() || !has_tensor) return false;

  std::vector<int64_t> dims;
  int elem_type = 0;
  ProtoFieldReader tensor_reader(info_stream, tensor_field.payload_begin,
                                 tensor_field.payload_begin + tensor_field.payload_size);
  ProtoFieldReader::Field tsf;
  while (tensor_reader.Next(tsf)) {
    if (tsf.number == kTensorElemType && !tsf.length_delimited) {
      elem_type = static_cast<int>(tsf.varint_value);
      continue;
    }
    if (tsf.number != kTensorShape || !tsf.length_delimited) continue;
    ProtoFieldReader shape_reader(info_stream, tsf.payload_begin, tsf.payload_begin + tsf.payload_size);
    ProtoFieldReader::Field dim_field;
    while (shape_reader.Next(dim_field)) {
      if (dim_field.number != kShapeDim || !dim_field.length_delimited) continue;
      ProtoFieldReader dim_reader(info_stream, dim_field.payload_begin,
                                  dim_field.payload_begin + dim_field.payload_size);
      ProtoFieldReader::Field df;
      int64_t dim_val = -1;
      while (dim_reader.Next(df)) {
        if (df.number == kDimValue && !df.length_delimited) {
          dim_val = static_cast<int64_t>(df.varint_value);
        } else if (df.number == kDimParam && df.length_delimited) {
          dim_val = -1;
        }
      }
      if (dim_reader.Failed()) return false;
      dims.push_back(dim_val);
    }
    if (shape_reader.Failed()) return false;
  }
  if (tensor_reader.Failed()) return false;
  out = Qwen4CacheInput{std::move(name), std::move(dims), elem_type};
  return true;
}

std::optional<std::vector<Qwen4CacheInput>> ReadQwen4OnnxCacheInputsFromStream(std::istream& stream, uint64_t size) {
  constexpr uint32_t kModelGraph = 7;   // onnx.ModelProto.graph
  constexpr uint32_t kGraphInput = 11;  // onnx.GraphProto.input

  const auto wanted = [](const std::string& name) {
    return StartsWith(name, "past_key_values.") || name == "past_position_ids";
  };
  std::vector<Qwen4CacheInput> inputs;
  bool has_graph = false;
  ProtoFieldReader model(stream, 0, size);
  ProtoFieldReader::Field field;
  while (model.Next(field)) {
    if (field.number != kModelGraph || !field.length_delimited) continue;
    if (has_graph) return std::nullopt;
    has_graph = true;
    ProtoFieldReader graph(stream, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field input_field;
    while (graph.Next(input_field)) {
      if (input_field.number != kGraphInput || !input_field.length_delimited) continue;
      std::string value_info;
      std::optional<Qwen4CacheInput> input;
      if (input_field.payload_size > kMaxQwen4ValueInfoBytes || !graph.ReadPayload(input_field, value_info) ||
          !ReadQwen4TensorValueInfo(value_info, wanted, input)) {
        return std::nullopt;
      }
      if (input.has_value()) inputs.push_back(std::move(*input));
    }
    if (graph.Failed()) return std::nullopt;
  }
  if (model.Failed() || !has_graph) return std::nullopt;
  return inputs;
}

bool ParseQwen4Varints(const std::string& bytes, std::vector<int64_t>& values) {
  uint64_t value = 0;
  unsigned shift = 0;
  for (const char c : bytes) {
    const auto byte = static_cast<unsigned char>(c);
    if (shift >= 64) return false;
    value |= static_cast<uint64_t>(byte & 0x7F) << shift;
    if ((byte & 0x80) != 0) {
      shift += 7;
      continue;
    }
    values.push_back(static_cast<int64_t>(value));
    value = 0;
    shift = 0;
  }
  return shift == 0;
}

std::optional<Qwen4GraphLimits> ReadQwen4OnnxGraphLimitsFromStream(std::istream& stream, uint64_t size) {
  constexpr uint32_t kModelGraph = 7;           // onnx.ModelProto.graph
  constexpr uint32_t kModelMetadataProps = 14;  // onnx.ModelProto.metadata_props
  constexpr uint32_t kGraphInitializer = 5;     // onnx.GraphProto.initializer
  constexpr uint32_t kTensorDims = 1;           // onnx.TensorProto.dims
  constexpr uint32_t kTensorName = 8;           // onnx.TensorProto.name
  constexpr uint32_t kEntryKey = 1;             // onnx.StringStringEntryProto.key
  constexpr uint32_t kEntryValue = 2;           // onnx.StringStringEntryProto.value
  constexpr uint64_t kMaxSmallFieldBytes = 4096;
  constexpr std::string_view kCapacityKey = "experiment.fixed_kv_capacity";
  constexpr std::string_view kRotaryTable = "model.rotary_emb.cos_cache";

  Qwen4GraphLimits limits;
  bool has_graph = false;
  ProtoFieldReader model(stream, 0, size);
  ProtoFieldReader::Field field;
  while (model.Next(field)) {
    if (!field.length_delimited) continue;
    if (field.number == kModelMetadataProps && field.payload_size <= kMaxSmallFieldBytes) {
      ProtoFieldReader entry(stream, field.payload_begin, field.payload_begin + field.payload_size);
      ProtoFieldReader::Field ef;
      std::string key;
      std::string value;
      while (entry.Next(ef)) {
        if (!ef.length_delimited) continue;
        if (ef.number == kEntryKey && !entry.ReadPayload(ef, key)) return std::nullopt;
        if (ef.number == kEntryValue && !entry.ReadPayload(ef, value)) return std::nullopt;
      }
      if (entry.Failed()) return std::nullopt;
      if (key == kCapacityKey) {
        int64_t capacity = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), capacity);
        if (error == std::errc{} && end == value.data() + value.size() && capacity > 0) {
          limits.exported_kv_capacity = capacity;
        }
      }
      continue;
    }
    if (field.number != kModelGraph) continue;
    if (has_graph) return std::nullopt;
    has_graph = true;
    ProtoFieldReader graph(stream, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field init_field;
    while (graph.Next(init_field)) {
      if (init_field.number != kGraphInitializer || !init_field.length_delimited) continue;
      ProtoFieldReader tensor(stream, init_field.payload_begin, init_field.payload_begin + init_field.payload_size);
      ProtoFieldReader::Field tf;
      std::string name;
      std::vector<int64_t> dims;
      while (tensor.Next(tf)) {
        if (tf.number == kTensorName && tf.length_delimited) {
          if (tf.payload_size > kMaxSmallFieldBytes || !tensor.ReadPayload(tf, name)) return std::nullopt;
        } else if (tf.number == kTensorDims && !tf.length_delimited) {
          dims.push_back(static_cast<int64_t>(tf.varint_value));
        } else if (tf.number == kTensorDims) {
          std::string packed;
          if (tf.payload_size > kMaxSmallFieldBytes || !tensor.ReadPayload(tf, packed) ||
              !ParseQwen4Varints(packed, dims)) {
            return std::nullopt;
          }
        }
      }
      if (tensor.Failed()) return std::nullopt;
      if (name == kRotaryTable && !dims.empty() && dims[0] > 0) limits.rotary_positions = dims[0];
    }
    if (graph.Failed()) return std::nullopt;
  }
  if (model.Failed() || !has_graph) return std::nullopt;
  return limits;
}

// The k_scale / v_scale inputs of the attention operators that take a quantized KV cache (ORT's contrib op schemas).
struct KvScaleInputs {
  std::string_view op_type;
  size_t k;
  size_t v;
};
constexpr KvScaleInputs kKvScaleInputs[] = {{"GroupQueryAttention", 12, 13},
                                            {"PagedAttention", 14, 15},
                                            {"SparsePagedAttention", 19, 20},
                                            {"DynamicSparseAttention", 18, 19}};

constexpr uint64_t kMaxKvScaleBytes = uint64_t{1} << 20;

// Reads external data from files in `folder`. Locations that leave the folder are refused, as in ORT.
Qwen4ExternalDataReader ReadQwen4ExternalDataIn(std::filesystem::path folder) {
  return [folder = std::move(folder)](const std::string& location, uint64_t offset, std::span<std::byte> bytes) {
    const std::filesystem::path relative{fs::path(location).c_str()};
    if (relative.empty() || relative.has_root_path() ||
        std::find(relative.begin(), relative.end(), "..") != relative.end() ||
        offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
      return false;
    }
    std::error_code error;
    if (!std::filesystem::is_regular_file(folder / relative, error)) return false;
    std::ifstream file(folder / relative, std::ios::binary);
    file.seekg(static_cast<std::streamoff>(offset));
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
  };
}

// Reads the FP32 onnx.TensorProto in the bytes [begin, begin + size) of `stream` into `values`. Returns why it cannot,
// or an empty string.
std::string ReadQwen4FloatTensor(std::istream& stream, uint64_t begin, uint64_t size,
                                 const Qwen4ExternalDataReader& external_data, std::vector<float>& values) {
  constexpr uint32_t kTensorDims = 1;           // onnx.TensorProto.dims
  constexpr uint32_t kTensorDataType = 2;       // onnx.TensorProto.data_type
  constexpr uint32_t kTensorFloatData = 4;      // onnx.TensorProto.float_data
  constexpr uint32_t kTensorRawData = 9;        // onnx.TensorProto.raw_data
  constexpr uint32_t kTensorExternalData = 13;  // onnx.TensorProto.external_data
  constexpr uint32_t kTensorDataLocation = 14;  // onnx.TensorProto.data_location
  constexpr uint32_t kEntryKey = 1;             // onnx.StringStringEntryProto.key
  constexpr uint32_t kEntryValue = 2;           // onnx.StringStringEntryProto.value
  constexpr uint64_t kLocationExternal = 1;     // onnx.TensorProto.EXTERNAL
  const std::string malformed = "its tensor is malformed";

  std::vector<int64_t> dims;
  uint64_t data_type = 0;
  uint64_t data_location = 0;
  std::string data;
  std::map<std::string, std::string> external;
  ProtoFieldReader tensor(stream, begin, begin + size);
  ProtoFieldReader::Field field;
  while (tensor.Next(field)) {
    if (!field.length_delimited) {
      if (field.number == kTensorDims) dims.push_back(static_cast<int64_t>(field.varint_value));
      if (field.number == kTensorDataType) data_type = field.varint_value;
      if (field.number == kTensorDataLocation) data_location = field.varint_value;
      continue;
    }
    const bool is_data = field.number == kTensorRawData || field.number == kTensorFloatData;
    if (!is_data && field.number != kTensorDims && field.number != kTensorExternalData) continue;
    std::string payload;
    if (field.payload_size > kMaxKvScaleBytes) return "its tensor is too large for KV cache scales";
    if (!tensor.ReadPayload(field, payload)) return malformed;
    if (is_data) {
      data += payload;
    } else if (field.number == kTensorDims) {
      if (!ParseQwen4Varints(payload, dims)) return malformed;
    } else {
      MemoryReadBuf entry_buf(payload.data(), payload.size());
      std::istream entry_stream(&entry_buf);
      ProtoFieldReader entry(entry_stream, 0, payload.size());
      ProtoFieldReader::Field ef;
      std::string key, value;
      while (entry.Next(ef)) {
        if (!ef.length_delimited) continue;
        if (ef.number == kEntryKey && !entry.ReadPayload(ef, key)) return malformed;
        if (ef.number == kEntryValue && !entry.ReadPayload(ef, value)) return malformed;
      }
      if (entry.Failed()) return malformed;
      external[key] = value;
    }
  }
  if (tensor.Failed()) return malformed;
  if (data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return "it is not an FP32 tensor";
  uint64_t bytes = sizeof(float);
  for (const int64_t dim : dims) {
    if (dim <= 0 || static_cast<uint64_t>(dim) > kMaxKvScaleBytes / bytes) {
      return "its shape is not one of KV cache scales";
    }
    bytes *= static_cast<uint64_t>(dim);
  }
  if (data_location == kLocationExternal) {
    const auto number = [&](const char* key, uint64_t missing) -> std::optional<uint64_t> {
      const std::string& text = external[key];
      if (text.empty()) return missing;
      uint64_t value = 0;
      const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
      if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
      return value;
    };
    const auto offset = number("offset", 0);
    const auto length = number("length", bytes);
    if (!offset.has_value() || length != bytes) return malformed;
    data.resize(static_cast<size_t>(bytes));
    const std::string& location = external["location"];
    const std::span<std::byte> read_into(reinterpret_cast<std::byte*>(data.data()), data.size());
    if (!external_data || !external_data(location, *offset, read_into)) {
      return "its external data in '" + location + "' cannot be read";
    }
  }
  if (data.size() != bytes) return malformed;
  values.resize(static_cast<size_t>(bytes / sizeof(float)));
  std::memcpy(values.data(), data.data(), data.size());
  return {};
}

// Reads the static scales of every side of `layers` that has them from the initializers of the graph in the bytes
// [begin, begin + size) of `stream`.
void ReadQwen4StaticKvScales(std::istream& stream, uint64_t begin, uint64_t size,
                             const Qwen4ExternalDataReader& external_data,
                             std::vector<Qwen4KvCacheLayerFormat>& layers) {
  constexpr uint32_t kGraphInitializer = 5;  // onnx.GraphProto.initializer
  constexpr uint32_t kTensorName = 8;        // onnx.TensorProto.name
  constexpr uint64_t kMaxNameBytes = 4096;

  std::vector<Qwen4KvCacheSideStorage*> sides;
  std::map<std::string, ProtoFieldReader::Field> initializers;  // the scale inputs, those that are initializers set
  for (auto& layer : layers) {
    if (StoresStaticKvScales(layer.k_cache_format, layer.k_storage)) sides.push_back(&layer.k_storage);
    if (StoresStaticKvScales(layer.v_cache_format, layer.v_storage)) sides.push_back(&layer.v_storage);
  }
  for (const auto* side : sides) {
    for (const auto& name : side->scale_inputs) initializers[name];
  }
  if (sides.empty()) return;

  ProtoFieldReader graph(stream, begin, begin + size);
  ProtoFieldReader::Field field;
  while (graph.Next(field)) {
    if (field.number != kGraphInitializer || !field.length_delimited) continue;
    ProtoFieldReader tensor(stream, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field tf;
    std::string name;
    while (name.empty() && tensor.Next(tf)) {
      if (tf.number == kTensorName && tf.length_delimited && tf.payload_size <= kMaxNameBytes) {
        tensor.ReadPayload(tf, name);
      }
    }
    if (const auto it = initializers.find(name); it != initializers.end()) it->second = field;
  }

  for (auto* side : sides) {
    if (side->scale_inputs.empty()) side->scale_error = "no attention node with a known scale input reads the cache";
    for (const auto& name : side->scale_inputs) {
      const ProtoFieldReader::Field& tensor = initializers.at(name);
      std::vector<float> values;
      if (name.empty()) {
        side->scale_error = "an attention node that reads the cache has no scale input";
      } else if (!tensor.length_delimited) {
        side->scale_error = "'" + name + "' is not an initializer of the graph";
      } else if (const std::string error = ReadQwen4FloatTensor(stream, tensor.payload_begin, tensor.payload_size,
                                                                external_data, values);
                 !error.empty()) {
        side->scale_error = "'" + name + "' cannot be read: " + error;
      } else if (!side->static_scales.empty() && side->static_scales != values) {
        side->scale_error = "the attention nodes that read the cache use different scales";
      } else {
        side->static_scales = std::move(values);
        continue;
      }
      side->static_scales.clear();
      break;
    }
  }
}

std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadQwen4OnnxKvCacheLayerFormatsFromStream(
    std::istream& stream, uint64_t size, const Qwen4ExternalDataReader& external_data) {
  constexpr uint32_t kModelGraph = 7;     // onnx.ModelProto.graph
  constexpr uint32_t kGraphNode = 1;      // onnx.GraphProto.node
  constexpr uint32_t kGraphInput = 11;    // onnx.GraphProto.input
  constexpr uint32_t kNodeInput = 1;      // onnx.NodeProto.input
  constexpr uint32_t kNodeOpType = 4;     // onnx.NodeProto.op_type
  constexpr uint32_t kNodeAttribute = 5;  // onnx.NodeProto.attribute
  constexpr uint32_t kAttrName = 1;       // onnx.AttributeProto.name
  constexpr uint32_t kAttrString = 4;     // onnx.AttributeProto.s
  constexpr uint64_t kMaxNodeBytes = uint64_t{1} << 20;
  constexpr std::string_view kCacheMarker = "past_key_values.";

  std::vector<Qwen4KvCacheLayerFormat> layers;
  std::map<std::string, size_t> index;  // past key input name -> layers entry
  std::map<std::string, Qwen4CacheInput> cache_inputs;
  const auto is_cache = [&](const std::string& name) { return name.find(kCacheMarker) != std::string::npos; };
  bool has_graph = false;
  ProtoFieldReader model(stream, 0, size);
  ProtoFieldReader::Field field;
  ProtoFieldReader::Field graph_field;
  while (model.Next(field)) {
    if (field.number != kModelGraph || !field.length_delimited) continue;
    if (has_graph) return std::nullopt;
    has_graph = true;
    graph_field = field;
    ProtoFieldReader graph(stream, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field node_field;
    while (graph.Next(node_field)) {
      if (node_field.number == kGraphInput && node_field.length_delimited) {
        std::string value_info;
        std::optional<Qwen4CacheInput> input;
        if (node_field.payload_size > kMaxQwen4ValueInfoBytes || !graph.ReadPayload(node_field, value_info) ||
            !ReadQwen4TensorValueInfo(value_info, is_cache, input)) {
          return std::nullopt;
        }
        if (input.has_value()) cache_inputs[input->name] = *input;
        continue;
      }
      // A node too large to be an attention node (a Constant holding a tensor) is skipped, not read.
      if (node_field.number != kGraphNode || !node_field.length_delimited || node_field.payload_size > kMaxNodeBytes) {
        continue;
      }
      std::string node_bytes;
      if (!graph.ReadPayload(node_field, node_bytes)) return std::nullopt;
      MemoryReadBuf node_buf(node_bytes.data(), node_bytes.size());
      std::istream node_stream(&node_buf);
      ProtoFieldReader node(node_stream, 0, node_bytes.size());
      ProtoFieldReader::Field nf;
      std::vector<std::string> node_inputs;
      std::vector<std::string> key_inputs;
      std::string op_type;
      std::string k_format, v_format, k_dtype, v_dtype, k_quant, v_quant;
      while (node.Next(nf)) {
        if (!nf.length_delimited) continue;
        if (nf.number == kNodeOpType) {
          if (!node.ReadPayload(nf, op_type)) return std::nullopt;
        } else if (nf.number == kNodeInput) {
          std::string input;
          if (!node.ReadPayload(nf, input)) return std::nullopt;
          node_inputs.push_back(input);
          if (input.find(kCacheMarker) == std::string::npos) continue;
          for (const std::string_view tail : {std::string_view(".key"), std::string_view(".value")}) {
            if (input.size() > tail.size() && input.compare(input.size() - tail.size(), tail.size(), tail) == 0) {
              key_inputs.push_back(input.substr(0, input.size() - tail.size()) + ".key");
            }
          }
        } else if (nf.number == kNodeAttribute) {
          std::string attr_bytes;
          if (!node.ReadPayload(nf, attr_bytes)) return std::nullopt;
          MemoryReadBuf attr_buf(attr_bytes.data(), attr_bytes.size());
          std::istream attr_stream(&attr_buf);
          ProtoFieldReader attr(attr_stream, 0, attr_bytes.size());
          ProtoFieldReader::Field af;
          std::string attr_name, attr_value;
          while (attr.Next(af)) {
            if (af.number == kAttrName && af.length_delimited) {
              if (!attr.ReadPayload(af, attr_name)) return std::nullopt;
            } else if (af.number == kAttrString && af.length_delimited) {
              if (!attr.ReadPayload(af, attr_value)) return std::nullopt;
            }
          }
          if (attr.Failed()) return std::nullopt;
          if (attr_name == "k_cache_format") k_format = attr_value;
          if (attr_name == "v_cache_format") v_format = attr_value;
          if (attr_name == "k_cache_dtype") k_dtype = attr_value;
          if (attr_name == "v_cache_dtype") v_dtype = attr_value;
          if (attr_name == "k_quant_type") k_quant = attr_value;
          if (attr_name == "v_quant_type") v_quant = attr_value;
        }
      }
      if (node.Failed()) return std::nullopt;
      const auto scales = std::find_if(std::begin(kKvScaleInputs), std::end(kKvScaleInputs),
                                       [&](const KvScaleInputs& op) { return op.op_type == op_type; });
      const auto add_scale_input = [&](Qwen4KvCacheSideStorage& side, size_t input) {
        const std::string name = input < node_inputs.size() ? node_inputs[input] : std::string{};
        auto& names = side.scale_inputs;
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
      };
      for (const auto& key_input : key_inputs) {
        auto [it, inserted] = index.emplace(key_input, layers.size());
        if (inserted) layers.push_back(Qwen4KvCacheLayerFormat{key_input, {}, {}, {}, {}});
        auto& layer = layers[it->second];
        if (!k_format.empty()) layer.k_cache_format = k_format;
        if (!v_format.empty()) layer.v_cache_format = v_format;
        if (!k_dtype.empty()) layer.k_storage.cache_dtype = k_dtype;
        if (!v_dtype.empty()) layer.v_storage.cache_dtype = v_dtype;
        if (!k_quant.empty()) layer.k_storage.quant_type = k_quant;
        if (!v_quant.empty()) layer.v_storage.quant_type = v_quant;
        if (scales != std::end(kKvScaleInputs)) {
          add_scale_input(layer.k_storage, scales->k);
          add_scale_input(layer.v_storage, scales->v);
        }
      }
    }
    if (graph.Failed()) return std::nullopt;
  }
  if (model.Failed() || !has_graph) return std::nullopt;
  const auto set_storage = [&](const std::string& name, Qwen4KvCacheSideStorage& storage) {
    const auto it = cache_inputs.find(name);
    if (it == cache_inputs.end()) return;
    storage.elem_type = it->second.elem_type;
    if (!it->second.shape.empty()) storage.head_extent = it->second.shape.back();
  };
  for (auto& layer : layers) {
    set_storage(layer.key_input, layer.k_storage);
    set_storage(ValueInputOf(layer.key_input), layer.v_storage);
  }
  ReadQwen4StaticKvScales(stream, graph_field.payload_begin, graph_field.payload_size, external_data, layers);
  return layers;
}

}  // namespace

std::optional<std::vector<Qwen4CacheInput>> ReadQwen4OnnxCacheInputs(const std::filesystem::path& model_file) {
  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;
  return ReadQwen4OnnxCacheInputsFromStream(file, static_cast<uint64_t>(file_size));
}

std::optional<std::vector<Qwen4CacheInput>> ReadQwen4OnnxCacheInputs(std::span<const std::byte> model_bytes) {
  if (model_bytes.empty()) return std::nullopt;
  MemoryReadBuf buf(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  std::istream stream(&buf);
  return ReadQwen4OnnxCacheInputsFromStream(stream, static_cast<uint64_t>(model_bytes.size()));
}

std::optional<Qwen4GraphLimits> ReadQwen4OnnxGraphLimits(const std::filesystem::path& model_file) {
  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;
  return ReadQwen4OnnxGraphLimitsFromStream(file, static_cast<uint64_t>(file_size));
}

std::optional<Qwen4GraphLimits> ReadQwen4OnnxGraphLimits(std::span<const std::byte> model_bytes) {
  if (model_bytes.empty()) return std::nullopt;
  MemoryReadBuf buf(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  std::istream stream(&buf);
  return ReadQwen4OnnxGraphLimitsFromStream(stream, static_cast<uint64_t>(model_bytes.size()));
}

std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadQwen4OnnxKvCacheLayerFormats(const std::filesystem::path& model_file) {
  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;
  return ReadQwen4OnnxKvCacheLayerFormatsFromStream(file, static_cast<uint64_t>(file_size),
                                                    ReadQwen4ExternalDataIn(model_file.parent_path()));
}

std::optional<std::vector<Qwen4KvCacheLayerFormat>> ReadQwen4OnnxKvCacheLayerFormats(
    std::span<const std::byte> model_bytes, const Qwen4ExternalDataReader& external_data) {
  if (model_bytes.empty()) return std::nullopt;
  MemoryReadBuf buf(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  std::istream stream(&buf);
  return ReadQwen4OnnxKvCacheLayerFormatsFromStream(stream, static_cast<uint64_t>(model_bytes.size()), external_data);
}

bool Qwen4OnnxPrefixCommitUsesActiveRows(std::span<const std::byte> model_bytes) {
  if (model_bytes.empty()) return false;
  MemoryReadBuf buf(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  std::istream stream(&buf);
  return ReadQwen4OnnxPrefixCommitAttribute(stream, model_bytes.size(), "use_active_verify_rows") == 1;
}

namespace {

struct Qwen4TargetGraphStamp {
  std::optional<int64_t> use_active_verify_rows;
  uintmax_t size{};
  std::filesystem::file_time_type modified{};
  bool operator!=(const Qwen4TargetGraphStamp& other) const {
    return use_active_verify_rows != other.use_active_verify_rows || size != other.size || modified != other.modified;
  }
};

std::string Qwen4PathForMessage(const std::filesystem::path& path) {
  const auto utf8 = path.u8string();
  return std::string(utf8.begin(), utf8.end());
}

Qwen4TargetGraphStamp ReadQwen4TargetGraphStamp(const std::filesystem::path& model_file) {
  std::error_code size_error, time_error;
  Qwen4TargetGraphStamp stamp;
  stamp.size = std::filesystem::file_size(model_file, size_error);
  stamp.modified = std::filesystem::last_write_time(model_file, time_error);
  if (size_error || time_error) {
    throw std::runtime_error("qwen4_graph: cannot read target graph " + Qwen4PathForMessage(model_file) + ": " +
                             (size_error ? size_error : time_error).message());
  }
  stamp.use_active_verify_rows = ReadQwen4OnnxPrefixCommitAttribute(model_file, "use_active_verify_rows");
  return stamp;
}

}  // namespace

bool LoadQwen4TargetGraphByPath(const std::filesystem::path& model_file, const std::function<void()>& load) {
  const Qwen4TargetGraphStamp before = ReadQwen4TargetGraphStamp(model_file);
  load();
  if (ReadQwen4TargetGraphStamp(model_file) != before) {
    throw std::runtime_error("qwen4_graph: target graph " + Qwen4PathForMessage(model_file) +
                             " changed while its session was loading; reload the model");
  }
  return before.use_active_verify_rows == 1;
}

int64_t ResolveQwen4GraphKvCapacity(const std::vector<Qwen4CacheInput>& inputs) {
  int64_t pos_rows = 0;
  for (const auto& input : inputs) {
    const size_t dot = input.name.rfind('.');
    const std::string tail = dot == std::string::npos ? input.name : input.name.substr(dot + 1);
    const bool is_cache = input.name.find("past_key_values.") != std::string::npos;
    if (is_cache && (tail == "key" || tail == "value") && input.shape.size() == 4 && input.shape[2] > 0) {
      return input.shape[2];
    }
    if (input.name == "past_position_ids" && input.shape.size() == 2 && input.shape[1] > 0) {
      pos_rows = input.shape[1];
    }
  }
  return pos_rows;
}

bool HasQwen4SymbolicKvCapacity(const std::vector<Qwen4CacheInput>& inputs) {
  if (ResolveQwen4GraphKvCapacity(inputs) > 0) return false;
  for (const auto& input : inputs) {
    const size_t dot = input.name.rfind('.');
    const std::string tail = dot == std::string::npos ? input.name : input.name.substr(dot + 1);
    const bool is_cache = input.name.find("past_key_values.") != std::string::npos;
    if (is_cache && (tail == "key" || tail == "value") && input.shape.size() == 4 && input.shape[2] < 0) {
      return true;
    }
    if (input.name == "past_position_ids" && input.shape.size() == 2 && input.shape[1] < 0) {
      return true;
    }
  }
  return false;
}

Qwen4GraphContext SyncQwen4GraphContext(int64_t graph_positions, int configured_max_length, bool context_requested) {
  if (graph_positions <= 0) throw std::invalid_argument("qwen4_graph: the target graph has no KV positions");
  Qwen4GraphContext context;
  context.kv_capacity = static_cast<int>(std::min<int64_t>(graph_positions, std::numeric_limits<int>::max()));
  context.context_length = std::max(1, context.kv_capacity - kQwen4GraphIdMaxRows);
  context.max_length = context_requested || configured_max_length <= 0
                           ? context.context_length
                           : std::min(configured_max_length, context.context_length);
  return context;
}

uint64_t ResolveQwen4MaxRequestLength(uint64_t kv_limit, int context_length,
                                      const std::optional<Qwen4GraphLimits>& target_limits,
                                      int verify_rows) noexcept {
  uint64_t limit = context_length > 0
                       ? std::min<uint64_t>(kv_limit, static_cast<uint64_t>(context_length))
                       : kv_limit;
  if (target_limits && target_limits->rotary_positions > 0) {
    const int64_t tail = std::max(verify_rows, 0);
    const uint64_t rotary_limit =
        target_limits->rotary_positions > tail
            ? static_cast<uint64_t>(target_limits->rotary_positions - tail)
            : uint64_t{1};
    limit = std::min<uint64_t>(limit, rotary_limit);
  }
  return limit;
}

size_t DevTensor::Bytes() const {
  return Elements(shape) * Ort::SizeOf(type);
}

int Qwen4GraphAnnotationId(Qwen4GraphRun run, int rows, int phase, int batch, int first_slot) {
  const int run_index = static_cast<int>(run);
  if (run_index < 0 || run_index >= kQwen4GraphRunCount || rows < 1 || rows > kQwen4GraphIdMaxRows || phase < 0 ||
      phase >= kQwen4GraphIdMaxPhases || batch < 1 || batch > kQwen4GraphIdMaxBatch ||
      first_slot < 0 || first_slot > kQwen4GraphIdMaxBatch - batch ||
      ((batch > 1 || first_slot > 0) && run != Qwen4GraphRun::kTarget)) {
    throw std::out_of_range("qwen4_graph: no CUDA graph id for run=" + std::to_string(run_index) +
                            ", rows=" + std::to_string(rows) + ", phase=" + std::to_string(phase) +
                            ", batch=" + std::to_string(batch) + ", first_slot=" + std::to_string(first_slot));
  }
  constexpr int kSingleSlotIds = kQwen4GraphRunCount * kQwen4GraphIdMaxRows * kQwen4GraphIdMaxPhases;
  constexpr int kPrefixIds = kSingleSlotIds + (kQwen4GraphIdMaxBatch - 1) * kQwen4GraphIdMaxRows * kQwen4GraphIdMaxPhases;
  if (first_slot > 0) {
    return 1 + kPrefixIds +
           (((first_slot - 1) * kQwen4GraphIdMaxBatch + (batch - 1)) * kQwen4GraphIdMaxRows + (rows - 1)) *
               kQwen4GraphIdMaxPhases +
           phase;
  }
  const int single_slot = (run_index * kQwen4GraphIdMaxRows + (rows - 1)) * kQwen4GraphIdMaxPhases + phase;
  if (batch == 1) return 1 + single_slot;
  // The batched target runs follow every single-slot id.
  return 1 + kSingleSlotIds + ((batch - 2) * kQwen4GraphIdMaxRows + (rows - 1)) * kQwen4GraphIdMaxPhases + phase;
}

Qwen4DflashWarmupPlan PlanQwen4DflashWarmup(bool warmup, int verify_rows, int num_banks) noexcept {
  if (!warmup || verify_rows < 1 || num_banks < 1) return {};
  return {true, static_cast<size_t>(verify_rows) * static_cast<size_t>(num_banks) *
                    static_cast<size_t>(kQwen4WarmupRunsPerGraph)};
}

bool Qwen4DflashWarmupRunsTarget(const Qwen4DflashWarmupPlan& plan, int capacity, int verify_rows,
                                 int num_banks) noexcept {
  if (plan.target_tokens == 0 || verify_rows < 1 || num_banks < 1) return false;
  const int64_t max_step_prompt = static_cast<int64_t>(capacity) - (verify_rows + 1);
  return max_step_prompt >= static_cast<int64_t>(verify_rows) * num_banks;
}

bool Qwen4DflashSkipsInputSanitizer() {
  bool skip = true;
  GetEnv("ORT_PAGED_ATTENTION_SKIP_SANITIZER", skip);
  return skip;
}

void SetQwen4DflashSanitizerPolicy(Config& drafter_config, bool skip_sanitizer) {
  constexpr std::string_view kPolicy = "session.paged_attention.skip_input_sanitizer";
  auto& entries = drafter_config.model.decoder.session_options.config_entries;
  entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const auto& entry) { return entry.first == kPolicy; }),
                entries.end());
  entries.emplace_back(std::string{kPolicy}, skip_sanitizer ? "1" : "0");
}

bool Qwen4DflashPadsDecodeSteps(int max_batch, int sliding_window, bool skip_sanitizer,
                                uint32_t runtime_api_version) noexcept {
  return max_batch == 1 && sliding_window > 0 && skip_sanitizer && runtime_api_version >= 32;
}

void ValidateQwen4DflashFeatureLayout(size_t aux_width, ONNXTensorElementDataType aux_type, size_t expected_width) {
  if (aux_width == expected_width && aux_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) return;
  throw std::runtime_error("qwen4_graph: the DFlash drafter reads auxiliary hidden states of " + std::to_string(aux_width) +
                           " values of ONNX element type " + std::to_string(static_cast<int>(aux_type)) +
                           " per row, but the engine produces rows of " + std::to_string(expected_width) +
                           " bfloat16 values (ONNX element type " +
                           std::to_string(static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)) +
                           "); check model.dflash2.inputs.aux_hidden_states");
}

size_t Qwen4DflashCachePageSize(const ModelStateMetadata& drafter, const std::string& past_key_names) {
  const std::string input = ComposeKeyValueName(past_key_names, 0);
  const std::vector<int64_t> shape = drafter.GetInputShape(input);
  if (shape.size() != 4 || (shape[1] != 16 && shape[1] != 128 && shape[1] != 256)) {
    throw std::runtime_error("DFlash experiment requires cache pages of 16, 128, or 256 tokens in the drafter input " +
                             input);
  }
  return static_cast<size_t>(shape[1]);
}

size_t Qwen4DflashPromptSlotRows(int chunk, int verify_rows) {
  if (chunk < 1 || verify_rows < 1) {
    throw std::invalid_argument("qwen4_graph: the DFlash prompt buffer needs a positive prefill chunk (" +
                                std::to_string(chunk) + ") and verify width (" + std::to_string(verify_rows) + ")");
  }
  return static_cast<size_t>(std::max(chunk, verify_rows));
}

void Qwen4ForgetPromptTokens(std::vector<int32_t>& tokens) noexcept {
  tokens.clear();
  if (tokens.capacity() > kQwen4RetainedPromptTokens) std::vector<int32_t>().swap(tokens);
}

void CheckQwen4DecodeStatus(std::span<const bool> started, const std::function<int64_t(size_t)>& read_bits) {
  std::ostringstream failures;
  size_t failed = 0;
  int64_t first_bits = 0;
  for (size_t slot = 0; slot < started.size(); ++slot) {
    if (!started[slot]) continue;
    const int64_t bits = read_bits(slot);
    if (bits == 0) continue;
    if (failed++ == 0) first_bits = bits;
    failures << (failed > 1 ? ", " : "") << "slot " << slot << "=" << bits;
  }
  if (failed == 0) return;
  if (started.size() == 1) {
    throw std::runtime_error("qwen4_graph: device error bits " + std::to_string(first_bits) + " after decode");
  }
  throw std::runtime_error("qwen4_graph: device error bits after decode (" + failures.str() + ")");
}

// ------------------------------------------------------------------------------------------------
// Engine
// ------------------------------------------------------------------------------------------------
Qwen4GraphEngine::Qwen4GraphEngine(Qwen4GraphModel& model)
    : model_{model},
      plane_{*model.plane_},
      capacity_{model.config_->model.qwen4_graph.kv_capacity},
      vocab_{model.config_->model.vocab_size},
      max_batch_{static_cast<int>(ResolveQwen4MaxBatchSize(*model.config_))},
      ledger_{model.config_->model.qwen4_graph.kv_capacity},
      run_hints_{static_cast<size_t>(max_batch_)} {}

void Qwen4GraphEngine::Initialize(bool is_session_recreation) {
  const auto& q = model_.config_->model.qwen4_graph;
  offload_warmup_run_options_ = CreateQwen4OffloadWarmupRunOptions(
      ParseQwen4MoeOffloadSettings(model_.config_->model.decoder.session_options.config_entries));
  mtp_enabled_ = q.mtp.enabled;
  prefill_head_ = q.mtp.prefill_head;
  keep_hidden_ = mtp_enabled_ && prefill_head_ && model_.config_->model.dflash2.filename.empty();
  fold_ = q.fold.enabled;
  // Test hook, deliberately not a config key: ORT_QWEN4_FORCE_REJECT=1 replaces every draft before its verify.
  if (const std::string force_reject_env = GetQwen4Env("FORCE_REJECT"); !force_reject_env.empty()) {
    force_reject_ = std::atoi(force_reject_env.c_str()) != 0;
  }
  if (const std::string sl_env = GetQwen4Env("SUFFIX_LOOKUP"); !sl_env.empty()) {
    suffix_lookup_mode_ = std::atoi(sl_env.c_str());
  } else {
    for (const auto& [k, v] : model_.config_->model.decoder.session_options.config_entries) {
      if ((k == "ep.cuda.qwen4_suffix_lookup" || k == "ep.cuda.qwen38_suffix_lookup") && !v.empty()) {
        suffix_lookup_mode_ = std::atoi(v.c_str());
      }
    }
  }
  if (fold_ && !mtp_enabled_) throw std::runtime_error("qwen4_graph: the fold stack requires model.qwen4_graph.mtp.enabled");
  // The strides of the hand-off and of the head KV prefill come from kv_capacity: reject graphs exported for another
  // capacity before any cache buffer is allocated.
  ValidateQwen4CacheShapes(CacheInputsOf(model_.session_info_, "past_key_values.", true), capacity_, "target",
                           static_cast<size_t>(max_batch_));
  if (model_.dual_gpu_) {
    ValidateQwen4CacheShapes(CacheInputsOf(model_.stage0_session_info_, "past_key_values.", false), capacity_,
                             "target stage0", static_cast<size_t>(max_batch_));
  }
  if (fold_) {
    ValidateQwen4CacheShapes(CacheInputsOf(model_.session_info_, "head.past_key_values.", false), capacity_,
                             "fold head");
  }
  stage1_device_id_ = model_.p_device_->GetDeviceId(nullptr);
  vmm_initial_kv_tokens_ =
      std::min<size_t>(static_cast<size_t>(capacity_), std::max<size_t>(1024, model_.vmm_initial_kv_tokens_));
  vmm_kv_enabled_ =
      model_.vmm_kv_enabled_ && plane_.SupportsVmm() && static_cast<size_t>(capacity_) >= vmm_initial_kv_tokens_;
  mapped_kv_watermark_ = vmm_kv_enabled_ ? vmm_initial_kv_tokens_ : static_cast<size_t>(capacity_);
  slot_mapped_kv_watermarks_.assign(static_cast<size_t>(max_batch_), mapped_kv_watermark_);
  stream_ = model_.p_device_->GetCudaStream();
  plane_.Check(plane_.set_device(stage1_device_id_), "cudaSetDevice");
  memory_info_ = model_.p_device_->GetMemoryInfo();

  result_ring_ = PlaneHostBuffer(plane_, static_cast<size_t>(max_batch_) * kRing * 8 * sizeof(int64_t));
  stage_ = PlaneHostBuffer(plane_, 18 * sizeof(int64_t));
  result_host_ = result_ring_.data();
  stage_host_ = stage_.data();

  // control block (the fold model binds it as input, so it exists before the target bindings)
  // Allocated with kCtlWordsPerSlot (16) int64 words per slot: the fold model reads the verify tokens from them, [0] the pending
  // token, [2] draft_0 and [8] .. [13] draft_1 .. draft_6 for the S=3 .. S=8 multi-draft verify.
  ctl_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * kCtlWordsPerSlot * sizeof(int64_t), stream_);
  ctx_commit_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * 2 * sizeof(int64_t), stream_);
  // Per slot, ctx_a_ holds kFoldCtxAWords words, the 2-int64 contexts of the verify rows 0 .. 7; ctx_b_ is row 1's buffer (also
  // aliased at ctx_a_ + 16 bytes).
  ctx_a_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * kFoldCtxAWords * sizeof(int64_t), stream_);
  ctx_b_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * 2 * sizeof(int64_t), stream_);
  if (fold_) BuildHeadState();  // the fold model binds the head state
  const auto ple_start = Clock::now();
  const std::filesystem::path model_root{model_.config_->config_path.string()};
  bool automatic_pin = false;
  const bool staged = Qwen4PleTableIsStaged(&automatic_pin);
  ple_ = Qwen4PleTable::Load(plane_, model_root / q.ple_table, model_root, capacity_, staged, automatic_pin);
  ple_register_seconds = SecondsSince(ple_start);
  ple_staged_ = (ple_->params.pad_ & QWEN4_PLANE_PLE_STAGED) != 0;
  BuildTarget();
  ConfigureActiveVerifyRows();
  params_dev_ = PlaneBuffer(plane_, sizeof(Qwen4PleParams), stream_);
  plane_.Check(plane_.memcpy_h2d(params_dev_.data(), &ple_->params, sizeof(Qwen4PleParams), stream_), "PLE params");
  SyncStream();  // ple_->params stays alive; the copy above is complete once the stream drains
  if (ple_width_ != ple_->params.n_heads * ple_->params.head_dim)
    throw std::runtime_error("qwen4_graph: PLE table width does not match the model's ple_embeddings input");

  scratch_i32_ = PlaneBuffer(plane_, sizeof(int32_t), stream_);
  part_v_ = PlaneBuffer(plane_, kArgmaxBlocks * sizeof(float), stream_);
  part_i_ = PlaneBuffer(plane_, kArgmaxBlocks * sizeof(int32_t), stream_);
  const size_t slots = static_cast<size_t>(capacity_) + kMaxVerifyRows + 1;
  token_slots_ = slots;
  d_tokens_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * slots * sizeof(int64_t), stream_);
  d_arange64_ = PlaneBuffer(plane_, slots * sizeof(int64_t), stream_);
  d_arange32_ = PlaneBuffer(plane_, slots * sizeof(int32_t), stream_);
  d_last_hidden_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * static_cast<size_t>(hidden_width_) * 2 * kMaxVerifyRows, stream_);
  if (keep_hidden_) d_prompt_hidden_ = PlaneBuffer(plane_, slots * hidden_width_ * 2, stream_);
  {
    std::vector<int64_t> a64(slots);
    std::vector<int32_t> a32(slots);
    for (size_t i = 0; i < slots; ++i) {
      a64[i] = static_cast<int64_t>(i);
      a32[i] = static_cast<int32_t>(i);
    }
    plane_.Check(plane_.memcpy_h2d(d_arange64_.data(), a64.data(), slots * 8, stream_), "arange64");
    plane_.Check(plane_.memcpy_h2d(d_arange32_.data(), a32.data(), slots * 4, stream_), "arange32");
    SyncStream();  // host vectors die here
  }
  if (fold_ && model_.session_head_r2_)
    BuildHeadR2();
  else if (mtp_enabled_ && !fold_)
    BuildHead();
  if (q.prefill.enabled) BuildFastPrefill();
  bool dflash_pads_decode_steps = false;
  if (model_.config_->model.dflash2.is_dspine2) {
    CreateDspine2Drafter(is_session_recreation);
  } else if (!model_.config_->model.dflash2.filename.empty()) {
    if (model_.config_->model.dflash2.is_dspark)
      throw std::runtime_error("qwen4_graph does not support model.dspark");
    if (!fold_ || !fast_ || !fast_->unified)
      throw std::runtime_error("DFlash experiment requires unified folded prefill");
    if (!model_.session_info_.HasOutput("aux_hidden_states"))
      throw std::runtime_error("DFlash experiment requires the target graph to expose aux_hidden_states");
    // A linear DFlash step verifies the drafter's whole block; a UBTree step verifies a tree of at most
    // verify_rows_ - 1 nodes drawn from the block's depths.
    if (tree_mode_ ? model_.config_->model.dflash2.num_draft_tokens < 1
                   : model_.config_->model.dflash2.num_draft_tokens != verify_rows_ - 1)
      throw std::runtime_error("DFlash draft count must match target prefix-state width");
    // Sampled tree turns draft from the features prefill saves only for an active sampled proposal.
    if (tree_mode_ &&
        model_.config_->model.dflash2.sampled_proposal == Config::Model::Dflash2::SampledProposal::None)
      throw std::runtime_error(
          "qwen4_graph: tree verification needs a model.dflash2.sampled_proposal other than \"none\"");
    const bool skip_sanitizer = Qwen4DflashSkipsInputSanitizer();
    auto draft_config = CreateDflash2Config(*model_.config_);
    draft_config->model.embedding.filename.clear();
    SetQwen4DflashSanitizerPolicy(*draft_config, skip_sanitizer);
    dflash_model_ = std::make_shared<Dflash2Model>(
        std::move(draft_config), GetOrtEnv(), nullptr,
        [this](OrtSessionOptions& opts) {
          if (model_.pool_) model_.pool_->AddTo(opts, "dflash2");
          if (plane_.submit) opts.AddConfigEntry(kQwen4DeferGraphSubmission, "1");
          if (!model_.embed_values_.empty()) {
            opts.AddInitializer("model.embed_tokens.weight", *model_.embed_values_.front());
            if (model_.embed_is_int8_ && model_.embed_values_.size() >= 2) {
              opts.AddInitializer("model.embed_tokens.weight.row_scales", *model_.embed_values_[1]);
            }
          }
        },
        is_session_recreation);
    const size_t page_size = Qwen4DflashCachePageSize(dflash_model_->session_info_,
                                                      dflash_model_->config_->model.dflash2.inputs.past_key_names);
    dflash_pads_decode_steps = Qwen4DflashPadsDecodeSteps(max_batch_, model_.config_->model.dflash2.sliding_window,
                                                          skip_sanitizer, Ort::runtime_api_version);
    const bool dflash_pads_multi_slot_decode =
        max_batch_ > 1 && model_.config_->model.dflash2.sliding_window > 0 && skip_sanitizer &&
        Ort::runtime_api_version >= 32;
    dflash_ = std::make_unique<Dflash2Drafter>(
        dflash_model_, page_size,
        Dflash2Drafter::PoolBlocks(*model_.config_, page_size, static_cast<size_t>(max_batch_)),
        static_cast<size_t>(max_batch_), dflash_pads_decode_steps);
    dflash_->SetPinnedBlockTableWidth(true);
    BindTargetCacheReaders();
    if (dflash_pads_multi_slot_decode) {
      dflash_->SetPaddedDecodeSteps(true);
    }
    ValidateQwen4DflashFeatureLayout(dflash_->AuxHiddenSize(), dflash_->AuxType(), dflash_width_);
    // The slots are drafted one after the other without draining the stream in between.
    dflash_->SetFreshStagingMirrors(max_batch_ > 1);
    dflash_prompt_slot_rows_ = Qwen4DflashPromptSlotRows(fast_->chunk, verify_rows_);
    d_dflash_prompt_ =
        PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * dflash_prompt_slot_rows_ * dflash_width_ * 2, stream_);
    const auto& dflash_config = model_.config_->model.dflash2;
    const size_t dflash_context_window =
        dflash_config.sliding_window > 0 ? static_cast<size_t>(dflash_config.sliding_window + dflash_config.block_size) : 0;
    for (auto& features : slot_dflash_prompt_) features = Qwen4DflashPromptFeatures{dflash_context_window};
    if (!is_session_recreation && PrefixCachingEnabled() && PrefillChunkTokens() < dflash_->ContextWindow() &&
        g_log.enabled && g_log.warning) {
      Log("warning",
          "Native Qwen DFlash prefix reuse is limited to the first prefill chunk: "
          "effective prefill chunk (%zu) is smaller than the drafter context window (%zu). "
          "Set model.qwen4_graph.prefill.chunk to at least sliding_window + block_size, subject to the backend chunk cap.",
          PrefillChunkTokens(), dflash_->ContextWindow());
    }
  }
  Reset();
  if (DraftsFromAux()) {
    const auto start = Clock::now();
    run_hints_.RequireDeterministicMoe();
    const WarmupFlag warmup_flag{run_hints_};
    const Qwen4DflashWarmupPlan warmup = PlanQwen4DflashWarmup(q.warmup, verify_rows_, num_banks_);
    if (warmup.drafter && fast_ && fast_->unified && dspine2_) {
      WarmupDspine2();
    } else if (warmup.drafter && fast_ && fast_->unified) {
      if (max_batch_ > 1) {
        // Pre-size DFlash2 StepTensors for max_batch_ and pre-capture padded multi-slot decode graphs (b = 1..max_batch_).
        const int dflash_warm_runs =
            Qwen4WarmupRuns(IsGraphCaptureEnabled(dflash_model_->config_->model.decoder.session_options));
        const size_t total_aux_rows = static_cast<size_t>(max_batch_) * static_cast<size_t>(verify_rows_);
        const int64_t aux_shape[2] = {static_cast<int64_t>(total_aux_rows), static_cast<int64_t>(dflash_width_)};
        Tensor aux_warm(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        aux_warm.ort_tensor_ = OrtValue::CreateTensor(
            *memory_info_, d_dflash_prompt_.data(), total_aux_rows * dflash_width_ * 2,
            std::span<const int64_t>(aux_shape, 2), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        for (int active_b = max_batch_; active_b >= 2; --active_b) {
          std::vector<Dflash2Drafter::Feed> warm_feeds(active_b);
          for (int b = 0; b < active_b; ++b) {
            warm_feeds[b].request = const_cast<Request*>(SlotRequestKey(b));
            warm_feeds[b].aux_row_begin = static_cast<size_t>(b * verify_rows_);
            warm_feeds[b].aux_row_count = static_cast<size_t>(verify_rows_);
            warm_feeds[b].first_position = 0;
            warm_feeds[b].anchor_token = 1000;
            warm_feeds[b].draft_eligible = true;
            warm_feeds[b].wants_drafts = true;
          }
          std::vector<std::vector<int32_t>> warm_drafts;
          for (int rep = 0; rep < dflash_warm_runs; ++rep) {
            for (int b = 0; b < active_b; ++b) {
              warm_feeds[b].first_position = static_cast<size_t>(rep * verify_rows_);
            }
            dflash_->Propose(aux_warm, warm_feeds, warm_drafts, nullptr, nullptr, plane_.dflash_select != nullptr);
          }
          dflash_->ReleaseAll();
          SyncStream();
        }
      }
      const size_t dflash_win_cap =
          model_.config_->model.dflash2.sliding_window > 0
              ? static_cast<size_t>(model_.config_->model.dflash2.sliding_window +
                                    model_.config_->model.dflash2.block_size)
              : 2048;
      const size_t warm_dflash_chunk = std::min<size_t>(static_cast<size_t>(fast_->chunk), dflash_win_cap);
      if (warm_dflash_chunk > 512) {
        // A drafter that reads the target's KV cache cannot stand behind its end.
        const size_t position = draft_kv_rows_.data() ? 0 : static_cast<size_t>(capacity_);
        Draft(d_dflash_prompt_.data(), warm_dflash_chunk, position, 1000, false);
        dflash_->ReleaseAll();
      }
      const int warm_len = std::min<int>({fast_->chunk, 512, capacity_ - 3});
      if (warm_len >= 1) {
        std::vector<int32_t> prompt(warm_len, 1000);
        FastAppend(prompt);
        FastHandoff();
        size_t pos = 0;
        // A tree step drafts through DraftTreeSlot (the lattice of every block depth), not a linear chain.
        const auto warm_draft = [&](size_t rows, size_t position) {
          if (tree_mode_)
            DraftTreeSlot(d_dflash_prompt_.data(), rows, position, 1000);
          else
            Draft(d_dflash_prompt_.data(), rows, position, 1000, true);
        };
        if (const auto saved = slot_dflash_prompt_[0].TakeSavedChunk()) {
          for (int rep = 0; rep < 5; ++rep) {
            dflash_->ReleaseAll();
            warm_draft(saved->rows, saved->position);
          }
          pos = saved->position + saved->rows;
        }
        for (size_t r = 1; r <= (max_batch_ == 1 ? size_t{1} : static_cast<size_t>(verify_rows_)); ++r) {
          for (int rep = 0; rep < 5; ++rep) {
            warm_draft(r, pos);
            pos += r;
          }
          // A drafter that pads its decode steps replays the one graph the first row width captured for every width.
          if (dflash_pads_decode_steps || (Qwen4DflashSkipsInputSanitizer() && Ort::runtime_api_version >= 32)) break;
        }
        SyncStream();
        Reset();
      }
    }
    if (warmup.target_tokens > 0) {
      const size_t rotation_tokens = static_cast<size_t>(verify_rows_) * static_cast<size_t>(num_banks_);
      const int max_step_prompt = capacity_ - (verify_rows_ + 1);
      if (Qwen4DflashWarmupRunsTarget(warmup, capacity_, verify_rows_, num_banks_)) {
        const size_t batch_tokens = (static_cast<size_t>(max_step_prompt) / rotation_tokens) * rotation_tokens;
        for (size_t done = 0; done < warmup.target_tokens; done += batch_tokens) {
          const size_t n = std::min(batch_tokens, warmup.target_tokens - done);
          std::vector<int32_t> dummy(n);
          for (size_t i = 0; i < n; ++i) dummy[i] = static_cast<int32_t>(1000 + done + i);
          StepPrefill(dummy);
          Reset();
        }
        if (fold_ && max_batch_ > 1) {
          // The batched graphs are captured after the arenas ORT shrinks once the prompt state has moved to the decode graphs.
          // Each (slot interval, bank) graph captures on its first muted warmup run; later offloaded warmups stay eager so
          // synthetic replays cannot bypass ORT's per-run warmup control.
          const int runs_per_graph = Qwen4WarmupRuns(IsGraphCaptureEnabled(model_.config_->model.decoder.session_options));
          FastHandoff();
          for (int B = 1; B <= max_batch_; ++B) {
            for (int first_slot = 0; first_slot + B <= max_batch_; ++first_slot) {
              if (B == 1 && first_slot == 0) continue;  // StepPrefill already warmed these directions.
              for (int s = first_slot; s < first_slot + B; ++s) MuteSlot(s);
              PrepBatch(B, first_slot);
              for (int k = 0; k < num_banks_; ++k) {
                Direction& d = BatchDirection(first_slot, B, k);
                for (int run = 0; run < runs_per_graph; ++run) {
                  plane_.Check(plane_.device_memset(banks_[k].arena.data(), 0, banks_[k].arena.size(), stream_),
                               "clear warmup bank");
                  SyncStream();
                  RunTarget(d, nullptr, Qwen4FirstSlots(static_cast<size_t>(B)) << first_slot);
                  SyncStream();
                }
              }
            }
          }
          Reset();
        }
      }
    }
    warmup_seconds = SecondsSince(start);
  }
  if (q.warmup && !DraftsFromAux()) {
    const auto start = Clock::now();
    Warmup();
    warmup_seconds = SecondsSince(start);
  }
  {
    // After the decode graphs were captured: the arena never gives the buffers of a captured graph back.
    const WarmupFlag warmup_flag{run_hints_};
    MeasurePromptMemory();
  }
  // Fault injection must happen after captures exist to exercise initialization rollback.
  if (const std::string fail = GetQwen4Env("TEST_FAIL_AFTER_WARMUP"); fail == "1") {
    throw std::runtime_error("qwen4_graph: injected initialization failure after warmup");
  }
  // Set after warmup so only live target runs are reported.
  log_live_batch_runs_ = GetQwen4Env("TEST_LOG_BATCH_TARGET_RUNS") == "1";
  if (PrefixCachingEnabled()) DescribeState();
  if (g_log.enabled)
    Log("qwen4_graph") << "engine ready: ple register " << ple_register_seconds << " s ("
                       << (ple_staged_         ? "staged"
                           : ple_->pinned_copy ? "pinned copy"
                           : ple_->device_copy ? "device"
                                               : "pinned")
                       << "), warmup " << warmup_seconds
                       << " s, mtp=" << mtp_enabled_ << " fold=" << fold_ << " fast_prefill=" << (fast_ != nullptr) << std::endl;
}

// Layers of a UBTree drafter can read the target's INT8 sparse-attention KV cache: the graph then has the inputs
// target_key.<layer> and target_value.<layer>, and target_kv_rows [verify rows], which tells where that cache holds the rows
// of the step before (see Qwen4DraftStart::kv_rows). target_kv_base [requests] is the first row of a request's slot in the
// caches of all slots, [slots * KV heads * capacity, head size]; several slots need it. Their steps compact an accepted path
// before the next draft, so target_kv_rows is always in order.
void Qwen4GraphEngine::BindTargetCacheReaders() {
  const auto& info = dflash_model_->session_info_;
  if (!info.HasInput("target_kv_rows")) return;
  const bool has_base = info.HasInput("target_kv_base");
  if ((max_batch_ != 1 && !has_base) || !tree_mode_ || model_.dual_gpu_) {
    throw std::runtime_error(
        "qwen4_graph: a drafter that reads the target's KV cache needs a tree target on one GPU, and the input target_kv_base "
        "for more than one slot");
  }
  int64_t slot_rows = 0;
  std::vector<std::pair<std::string, OrtValue*>> inputs;
  for (int layer = 0; layer < model_.config_->model.decoder.num_hidden_layers; ++layer) {
    for (const char* tail : {"key", "value"}) {
      const std::string input = std::string{"target_"} + tail + "." + std::to_string(layer);
      if (!info.HasInput(input)) continue;
      const auto found = store_.find("past_key_values." + std::to_string(layer) + "." + tail);
      if (found == store_.end() || !found->second->value) {
        throw std::runtime_error("qwen4_graph: the target has no KV cache for the drafter input " + input);
      }
      inputs.emplace_back(input, found->second->value.get());
      const auto shape = found->second->value->GetTensorTypeAndShapeInfo()->GetShape();
      slot_rows = shape.at(1) * shape.at(2);
    }
  }
  if (has_base) {
    if (slot_rows * max_batch_ > std::numeric_limits<int32_t>::max())
      throw std::runtime_error("qwen4_graph: the KV cache is too large for the drafter input target_kv_base");
    dflash_->SetRequestInput("target_kv_base", [slot_rows](const Request* request) {
      return static_cast<int32_t>((reinterpret_cast<uintptr_t>(request) - 1) * static_cast<uintptr_t>(slot_rows));
    });
  }
  const int64_t shape[1] = {verify_rows_};
  const size_t bytes = static_cast<size_t>(verify_rows_) * sizeof(int32_t);
  draft_kv_rows_ = PlaneBuffer(plane_, bytes, stream_);
  draft_kv_rows_host_ = PlaneHostBuffer(plane_, bytes);
  auto* const rows = reinterpret_cast<int32_t*>(draft_kv_rows_host_.data());
  for (int row = 0; row < verify_rows_; ++row) rows[row] = row;
  draft_kv_rows_value_ = OrtValue::CreateTensor(*memory_info_, draft_kv_rows_.data(), bytes,
                                                std::span<const int64_t>(shape, 1), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  inputs.emplace_back("target_kv_rows", draft_kv_rows_value_.get());
  dflash_->SetExternalInputs(std::move(inputs));
  ResetDraftKvRows();
}

// The cache of the target is in order: after a prompt, a linear step, or a path that the engine has compacted already.
void Qwen4GraphEngine::ResetDraftKvRows() {
  if (!draft_kv_rows_.data() || draft_kv_rows_in_order_) return;
  plane_.Check(plane_.memcpy_h2d(draft_kv_rows_.data(), draft_kv_rows_host_.data(),
                                 static_cast<size_t>(verify_rows_) * sizeof(int32_t), stream_),
               "reset the KV rows of the drafter");
  draft_kv_rows_in_order_ = true;
}

void Qwen4GraphEngine::CreateDspine2Drafter(bool is_session_recreation) {
  const auto reject = [](const std::string& reason) {
    throw std::runtime_error("qwen4_graph: model.dspine2 " + reason);
  };
  if (max_batch_ != 1) {
    reject("supports engine.dynamic_batching.max_batch_size 1 only, got " + std::to_string(max_batch_));
  }
  if (!fold_ || !fast_ || !fast_->unified) reject("requires the folded stack with unified prefill");
  if (model_.dual_gpu_ || kv_streaming_ || suffix_lookup_mode_ != 0) {
    reject("does not support a split target, streamed KV or suffix lookup");
  }
  // Sampled tree turns draft from the features prefill saves only for an active sampled proposal.
  if (tree_mode_ && model_.config_->model.dflash2.sampled_proposal == Config::Model::Dflash2::SampledProposal::None) {
    reject("verifies trees with sampled_proposal greedy_path only");
  }
  if (!model_.session_info_.HasOutput("aux_hidden_states")) reject("requires the target graph to expose aux_hidden_states");
  if (verify_rows_ != static_cast<int>(Dspine2Drafter::kBlockRows) ||
      model_.config_->model.dflash2.num_draft_tokens != static_cast<int>(Dspine2Drafter::kDrafts)) {
    reject("drafts " + std::to_string(Dspine2Drafter::kDrafts) + " tokens for a target that verifies " +
           std::to_string(Dspine2Drafter::kBlockRows) + " rows, not " + std::to_string(verify_rows_));
  }
  if (dflash_width_ != Dspine2Drafter::AuxWidth()) {
    reject("reads auxiliary rows of " + std::to_string(Dspine2Drafter::AuxWidth()) +
           " bfloat16 values, but the target graph produces rows of " + std::to_string(dflash_width_));
  }
  if (!plane_.dflash_select) reject("needs the plane export qwen4_plane_dflash_select");

  // The drafter reads the target's INT8 KV cache of its five QSA layers in place and keeps its own copy of the committed
  // recurrent state of two GatedDeltaNet layers.
  std::vector<OrtValue*> kv_cache;
  for (const int layer : Dspine2Drafter::kQsaLayers) {
    for (const char* tail : {"key", "value"}) {
      const std::string name = "past_key_values." + std::to_string(layer) + "." + tail;
      const auto found = store_.find(name);
      if (found == store_.end() || !found->second->value) reject("needs the target KV cache input " + name);
      kv_cache.push_back(found->second->value.get());
    }
  }
  for (size_t tap = 0; tap < Dspine2Drafter::kGdnLayers.size(); ++tap) {
    const std::string name = "past_key_values." + std::to_string(Dspine2Drafter::kGdnLayers[tap]) + ".recurrent_state";
    for (size_t bank = 0; bank < dspine2_states_.size(); ++bank) {
      const auto found = banks_[bank].tensors.find(name);
      if (found == banks_[bank].tensors.end() || found->second->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          found->second->Bytes() != Dspine2Drafter::kStateBytes) {
        reject("needs the float32 [1, 32, 128, 128] target state input " + name);
      }
      dspine2_states_[bank][tap] = found->second->ptr;
    }
  }

  auto draft_model = std::make_shared<BlockDrafterModel>(CreateDspine2DrafterConfig(*model_.config_), GetOrtEnv(), nullptr,
                                                         std::function<void(OrtSessionOptions&)>{}, is_session_recreation);
  dspine2_ = std::make_unique<Dspine2Drafter>(std::move(draft_model), plane_, stream_, *memory_info_, kv_cache);
  if (dspine2_->DraftsTrees() != tree_mode_) {
    reject(tree_mode_ ? "has a drafter that proposes chains, but the target verifies trees (tree_parent_ids)"
                      : "has a drafter that proposes trees, but the target graph lacks tree_parent_ids");
  }
  if (model_.config_->model.dflash2.sampled_proposal == Config::Model::Dflash2::SampledProposal::SharedNoise &&
      !dspine2_->AcceptsNoise()) {
    reject("sets sampled_proposal shared_noise, but the drafter graph has no input draft_noise");
  }
  if (deferred_state_updates_) {
    for (int bank = 0; bank < 2; ++bank) {
      std::array<Qwen4StateReplayDesc, Dspine2Drafter::kGdnLayers.size()> descs;
      for (size_t tap = 0; tap < descs.size(); ++tap) {
        descs[tap] = recurrent_replay_descs_[bank].at(Dspine2Drafter::kGdnLayers[tap]);
        // A step that defers its updates leaves the states before its tokens in the other bank.
        descs[tap].source_state = dspine2_states_[bank ^ 1][tap];
        descs[tap].destination_state = dspine2_->StateBuffer(tap);
      }
      dspine2_replay_descs_[bank] = PlaneBuffer(plane_, sizeof(descs), stream_);
      plane_.Check(plane_.memcpy_h2d(dspine2_replay_descs_[bank].data(), descs.data(), sizeof(descs), stream_),
                   "upload the DSpine2 state replay");
      SyncStream();  // `descs` dies here
    }
  }
  // The target emits only the aux rows of the last verify block of a run, and the drafter ingests every run.
  dflash_prompt_slot_rows_ = static_cast<size_t>(verify_rows_);
  d_dflash_prompt_ = PlaneBuffer(plane_, dflash_prompt_slot_rows_ * dflash_width_ * 2, stream_);
  for (auto& features : slot_dflash_prompt_) features = Qwen4DflashPromptFeatures{0};
}

Qwen4GraphEngine::~Qwen4GraphEngine() {
  Drain();
  ReleaseBindings();
  // Destroy drafter captures before either its tensors or the target's shared buffers.
  if (dflash_model_) dflash_model_->session_.reset();
  dflash_.reset();
  dflash_model_.reset();
  dspine2_.reset();
  fast_.reset();
}

void Qwen4GraphEngine::ReleaseBindings() {
  ShutdownFastPrefillPipeline();
  // IO bindings and OrtValues reference the buffers: release them first
  if (stage0_) {
    for (auto& row : stage0_->dirs)
      for (auto& d : row) d.binding.reset();
    stage0_->ev_inputs_ready.reset();
    stage0_->ev_stage0_done.reset();
  }
  for (auto& row : dirs_)
    for (auto& d : row) d.binding.reset();
  for (auto& first : batch_dirs_)
    for (auto& b_row : first)
      for (auto& d : b_row) d.binding.reset();
  for (auto& h : head_)
    for (auto& d : h.dirs) d.binding.reset();
  for (auto& d : head_r2_.dirs) d.binding.reset();
}

void Qwen4GraphEngine::Drain() noexcept {
  try {
    if (stage0_ && stage0_->stream) {
      ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 drain)"};
      plane_.stream_sync(stage0_->stream);
    }
    SyncStream();
  } catch (...) {
  }
}

std::unique_ptr<DevTensor> Qwen4GraphEngine::MakeTensor(void* ptr, std::vector<int64_t> shape,
                                                        ONNXTensorElementDataType type) {
  auto tensor = std::make_unique<DevTensor>();
  tensor->ptr = static_cast<uint8_t*>(ptr);
  tensor->shape = std::move(shape);
  tensor->type = type;
  tensor->value = OrtValue::CreateTensor(*memory_info_, ptr, tensor->Bytes(), tensor->shape, type);
  return tensor;
}

DevTensor* Qwen4GraphEngine::NewDeviceTensor(std::map<std::string, std::unique_ptr<DevTensor>>& owner,
                                             const std::string& name, std::vector<int64_t> shape,
                                             ONNXTensorElementDataType type) {
  const size_t bytes = Elements(shape) * Ort::SizeOf(type);
  owned_.emplace_back(plane_, bytes, stream_);
  owner[name] = MakeTensor(owned_.back().data(), std::move(shape), type);
  return owner[name].get();
}

DevTensor* Qwen4GraphEngine::NewVmmOrDeviceTensor(std::map<std::string, std::unique_ptr<DevTensor>>& owner,
                                                  const std::string& name, std::vector<int64_t> shape,
                                                  ONNXTensorElementDataType type, size_t seq_axis, size_t seq_ratio,
                                                  OrtMemoryInfo& mem_info, void* stream, int device,
                                                  std::deque<PlaneBuffer>& fallback_owned) {
  const size_t elem_bytes = Ort::SizeOf(type);
  const size_t total_bytes = Elements(shape) * elem_bytes;
  if (vmm_kv_enabled_ && total_bytes > (2ULL << 20) && seq_axis < shape.size() && shape[seq_axis] > 0) {
    size_t outer_slices = 1;
    for (size_t i = 0; i < seq_axis; ++i) {
      outer_slices *= static_cast<size_t>(std::max<int64_t>(shape[i], 1));
    }
    const size_t seq_cap = static_cast<size_t>(shape[seq_axis]);
    size_t inner_stride_bytes = elem_bytes;
    for (size_t i = seq_axis + 1; i < shape.size(); ++i) {
      inner_stride_bytes *= static_cast<size_t>(std::max<int64_t>(shape[i], 1));
    }
    auto t = std::make_unique<DevTensor>();
    t->shape = std::move(shape);
    t->type = type;
    t->vmm = PlaneVmmTensor(plane_, device >= 0 ? device : stage1_device_id_, outer_slices, seq_cap,
                            inner_stride_bytes, seq_ratio, mapped_kv_watermark_, static_cast<size_t>(max_batch_));
    t->ptr = t->vmm.data();
    t->value = OrtValue::CreateTensor(mem_info, t->ptr, total_bytes, t->shape, type);
    owner[name] = std::move(t);
    return owner[name].get();
  }
  fallback_owned.emplace_back(plane_, total_bytes, stream, device);
  auto t = std::make_unique<DevTensor>();
  t->ptr = fallback_owned.back().data();
  t->shape = std::move(shape);
  t->type = type;
  t->value = OrtValue::CreateTensor(mem_info, t->ptr, total_bytes, t->shape, type);
  owner[name] = std::move(t);
  return owner[name].get();
}

void Qwen4GraphEngine::ClearTensorData(DevTensor& tensor, size_t positions, void* stream) {
  if (tensor.vmm.valid()) {
    for (size_t slot = 0; slot < static_cast<size_t>(max_batch_); ++slot) ClearSlotTensorData(tensor, slot, 0, positions, stream);
    return;
  }
  plane_.Check(plane_.device_memset(tensor.ptr, 0, tensor.Bytes(), stream), "clear tensor");
}

void Qwen4GraphEngine::ClearSlotTensorData(DevTensor& tensor, size_t slot, size_t slot_bytes, size_t positions,
                                           void* stream) {
  if (tensor.vmm.valid()) {
    // The muted runs of a warmup write their first rows without announcing them.
    constexpr size_t kWarmupRows = 64;
    tensor.vmm.ClearSlotPositions(slot, std::min(std::max(positions, kWarmupRows), slot_mapped_kv_watermarks_[slot]), stream);
    return;
  }
  plane_.Check(plane_.device_memset(tensor.ptr + slot * slot_bytes, 0, slot_bytes, stream), "clear slot tensor");
}

size_t Qwen4GraphEngine::KvWatermark(size_t positions) const {
  return std::min<size_t>(static_cast<size_t>(capacity_), AlignUp(positions + 256, 8192));
}

void Qwen4GraphEngine::EnsureSlotKvPhysicalCapacity(int slot, size_t required_positions) {
  if (!vmm_kv_enabled_ || slot < 0 || static_cast<size_t>(slot) >= slot_mapped_kv_watermarks_.size()) return;
  if (required_positions <= slot_mapped_kv_watermarks_[slot]) return;
  const size_t new_slot_wm = KvWatermark(required_positions);
  if (new_slot_wm <= slot_mapped_kv_watermarks_[slot]) return;

  std::vector<size_t> next_wms = slot_mapped_kv_watermarks_;
  next_wms[slot] = new_slot_wm;
  const size_t new_max_wm = *std::max_element(next_wms.begin(), next_wms.end());

  if (model_.ort_set_elastic_reclaim_fn_) {
    size_t s1_needed = 0;
    for (const auto* map_ptr : {&store_, &shared_}) {
      for (const auto& [_, t] : *map_ptr) {
        if (t->vmm.valid()) s1_needed += t->vmm.BytesForSlotTokenWatermarks(next_wms);
      }
    }
    if (s1_needed > baseline_stage1_vmm_bytes_ ||
        (!stage0_ && model_.single_gpu_elastic_reclaim_bytes_ > 0 && new_max_wm > vmm_initial_kv_tokens_)) {
      uint64_t reclaim1 = (s1_needed > baseline_stage1_vmm_bytes_)
                              ? (static_cast<uint64_t>(s1_needed - baseline_stage1_vmm_bytes_) + (96ULL << 20))
                              : 0ULL;
      if (!stage0_ && model_.single_gpu_elastic_reclaim_bytes_ > 0 &&
          static_cast<size_t>(capacity_) > vmm_initial_kv_tokens_) {
        const uint64_t span = static_cast<uint64_t>(capacity_) - static_cast<uint64_t>(vmm_initial_kv_tokens_);
        const uint64_t grown =
            static_cast<uint64_t>(std::min<size_t>(new_max_wm, static_cast<size_t>(capacity_)) - vmm_initial_kv_tokens_);
        const uint64_t scaled = (model_.single_gpu_elastic_reclaim_bytes_ * grown + span - 1ULL) / span;
        reclaim1 = std::max(reclaim1, scaled);
      }
      if (reclaim1 > 0) {
        (void)model_.ort_set_elastic_reclaim_fn_(stage1_device_id_, reclaim1);
      }
    }
    if (stage0_) {
      size_t s0_needed = 0;
      for (const auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
        for (const auto& [_, t] : *map_ptr) {
          if (t->vmm.valid()) s0_needed += t->vmm.BytesForSlotTokenWatermarks(next_wms);
        }
      }
      if (s0_needed > baseline_stage0_vmm_bytes_) {
        const uint64_t reclaim0 = static_cast<uint64_t>(s0_needed - baseline_stage0_vmm_bytes_) + (64ULL << 20);
        (void)model_.ort_set_elastic_reclaim_fn_(stage0_->device_id, reclaim0);
      }
    }
  }

  std::vector<PlaneVmmPageRequest> missing_pages;
  for (auto* map_ptr : {&store_, &shared_}) {
    for (auto& [_, t] : *map_ptr) {
      if (t->vmm.valid()) t->vmm.CollectMissingPages(next_wms, missing_pages);
    }
  }
  if (stage0_) {
    for (auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
      for (auto& [_, t] : *map_ptr) {
        if (t->vmm.valid()) t->vmm.CollectMissingPages(next_wms, missing_pages);
      }
    }
  }
  PlaneVmmTensor::MapPages(plane_, missing_pages);
  slot_mapped_kv_watermarks_ = std::move(next_wms);
  mapped_kv_watermark_ = new_max_wm;
  if (max_batch_ == 1 ? decode_started_ : slot_decode_started_[slot]) KeepDeviceMemoryReserve();
}

void Qwen4GraphEngine::EnsureKvPhysicalCapacity(size_t required_positions) {
  if (!vmm_kv_enabled_) return;
  for (int s = 0; s < max_batch_; ++s) {
    EnsureSlotKvPhysicalCapacity(s, required_positions);
  }
}

bool Qwen4GraphEngine::TryEnsureSlotKvPhysicalCapacity(int slot, size_t positions) {
  try {
    EnsureSlotKvPhysicalCapacity(slot, positions);
    return true;
  } catch (const std::exception&) {
    // Some of the tensors can have got their pages.
    for (auto* map_ptr : {&store_, &shared_}) {
      for (auto& [_, t] : *map_ptr) {
        if (t->vmm.valid()) t->vmm.ShrinkToSlotTokenWatermarks(slot_mapped_kv_watermarks_);
      }
    }
    if (stage0_) {
      for (auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
        for (auto& [_, t] : *map_ptr) {
          if (t->vmm.valid()) t->vmm.ShrinkToSlotTokenWatermarks(slot_mapped_kv_watermarks_);
        }
      }
    }
    return false;
  }
}

void Qwen4GraphEngine::MapKvForPromptChunk(int slot, size_t end, size_t total_expected, bool grows_ahead) {
  const size_t tail = static_cast<size_t>(verify_rows_ + 8);
  if (!grows_ahead && total_expected > end && TryEnsureSlotKvPhysicalCapacity(slot, total_expected + tail)) return;
  EnsureSlotKvPhysicalCapacity(slot, end + tail);
}

void Qwen4GraphEngine::GrowKvForNextPromptChunk(int slot, size_t ingested, size_t total_expected) {
  if (!grow_kv_ahead_ || total_expected <= ingested) return;
  const size_t next = std::min(total_expected, ingested + static_cast<size_t>(fast_->chunk));
  (void)TryEnsureSlotKvPhysicalCapacity(slot, next + static_cast<size_t>(verify_rows_ + 8));
}

void Qwen4GraphEngine::ReleaseIdleKvPages() {
  // Taking pages away and mapping them again costs the next prompt several milliseconds per 8192 tokens. Offloaded experts
  // can use the memory, though. Without offload, a prompt that needs it asks for it (PromptChunkTokens); an engine whose
  // prompts do not look at the memory keeps the pages of an ordinary context.
  constexpr size_t kKeptTokens = 65536;
  if (prompt_memory_.enabled) return;
  ShrinkKvPhysicalCapacity(grow_kv_ahead_ ? kKeptTokens : 0);
}

void Qwen4GraphEngine::ShrinkKvPhysicalCapacity(size_t kept_positions) {
  const size_t floor_wm = std::max(vmm_initial_kv_tokens_, kept_positions);
  if (!vmm_kv_enabled_ || mapped_kv_watermark_ <= floor_wm) return;
  std::vector<size_t> target_wms(static_cast<size_t>(max_batch_), floor_wm);
  bool any_shrink = false;
  for (int s = 0; s < max_batch_; ++s) {
    const size_t active_len = (max_batch_ == 1) ? ledger_.Length() : slot_ledgers_[s].Length();
    target_wms[s] = (active_len == 0) ? floor_wm : std::max<size_t>(floor_wm, AlignUp(active_len + 256, 8192));
    target_wms[s] = std::min<size_t>(target_wms[s], slot_mapped_kv_watermarks_[s]);
    if (target_wms[s] < slot_mapped_kv_watermarks_[s]) any_shrink = true;
  }
  if (!any_shrink) return;

  if (stage0_ && stage0_->stream) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(shrink stage0 KV)"};
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 before KV shrink");
    for (auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
      for (auto& [_, t] : *map_ptr) {
        if (t->vmm.valid()) t->vmm.ShrinkToSlotTokenWatermarks(target_wms);
      }
    }
  }
  SyncStream();
  for (auto* map_ptr : {&store_, &shared_}) {
    for (auto& [_, t] : *map_ptr) {
      if (t->vmm.valid()) t->vmm.ShrinkToSlotTokenWatermarks(target_wms);
    }
  }
  slot_mapped_kv_watermarks_ = std::move(target_wms);
  mapped_kv_watermark_ = *std::max_element(slot_mapped_kv_watermarks_.begin(), slot_mapped_kv_watermarks_.end());
  const size_t target_wm = mapped_kv_watermark_;

  if (model_.ort_set_elastic_reclaim_fn_) {
    if (target_wm <= vmm_initial_kv_tokens_) {
      if (stage0_) (void)model_.ort_set_elastic_reclaim_fn_(stage0_->device_id, 0);
      (void)model_.ort_set_elastic_reclaim_fn_(stage1_device_id_, 0);
    } else {
      size_t s1_cur = 0;
      for (const auto* map_ptr : {&store_, &shared_}) {
        for (const auto& [_, t] : *map_ptr) {
          if (t->vmm.valid()) s1_cur += t->vmm.mapped_bytes();
        }
      }
      const uint64_t reclaim1 =
          s1_cur > baseline_stage1_vmm_bytes_
              ? static_cast<uint64_t>(s1_cur - baseline_stage1_vmm_bytes_) + (64ULL << 20)
              : 0ULL;
      (void)model_.ort_set_elastic_reclaim_fn_(stage1_device_id_, reclaim1);
      if (stage0_) {
        size_t s0_cur = 0;
        for (const auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
          for (const auto& [_, t] : *map_ptr) {
            if (t->vmm.valid()) s0_cur += t->vmm.mapped_bytes();
          }
        }
        const uint64_t reclaim0 =
            s0_cur > baseline_stage0_vmm_bytes_
                ? static_cast<uint64_t>(s0_cur - baseline_stage0_vmm_bytes_) + (64ULL << 20)
                : 0ULL;
        (void)model_.ort_set_elastic_reclaim_fn_(stage0_->device_id, reclaim0);
      }
    }
  }
}

void Qwen4GraphEngine::SyncStream() {
  plane_.Check(plane_.stream_sync(stream_), "cudaStreamSynchronize");
}

void Qwen4GraphEngine::EnsureStoreKvCapacity(size_t needed_positions) {
  const size_t clamped = std::min<size_t>(needed_positions, static_cast<size_t>(capacity_));
  if (clamped > max_dirty_kv_positions_) {
    max_dirty_kv_positions_ = clamped;
  }
  if ((elastic_store_kv_.empty() && elastic_shared_index_.empty()) || clamped <= mapped_kv_positions_) {
    return;
  }
  const size_t target_pos = std::min<size_t>(static_cast<size_t>(capacity_), AlignUp(clamped, 8192));
  const size_t target_idx_pos = (target_pos / 4) + 8;
  SyncStream();
  uint64_t new_phys_bytes = 0;
  for (const auto& [_, buf] : elastic_store_kv_) {
    new_phys_bytes += static_cast<uint64_t>(buf.AdditionalBytesForPositions(target_pos));
  }
  for (const auto& [_, buf] : elastic_shared_index_) {
    new_phys_bytes += static_cast<uint64_t>(buf.AdditionalBytesForPositions(target_idx_pos));
  }
  if (new_phys_bytes > 0) {
    const uint64_t arena_headroom = (max_warmed_prefill_chunk_ >= 1024) ? (448ULL << 20) : (1280ULL << 20);
    EnsureExpertFreeVram(new_phys_bytes, arena_headroom);
  }
  for (auto& [_, buf] : elastic_store_kv_) {
    buf.EnsurePositionsMapped(target_pos, stream_);
  }
  for (auto& [_, buf] : elastic_shared_index_) {
    buf.EnsurePositionsMapped(target_idx_pos, stream_);
  }
  SyncStream();
  mapped_kv_positions_ = target_pos;
  mapped_index_positions_ = target_idx_pos;
}

namespace {

// The headrooms below are for the free memory of the device, which MoEPacked compares them with. QMoE compares with the
// memory that is safe to use, where the CUDA provider already leaves out at least this much.
uint64_t QMoEHeadroom(uint64_t headroom) {
  constexpr uint64_t kLeftOutByProvider = 512ULL << 20;
  return headroom - std::min(headroom, kLeftOutByProvider);
}

}  // namespace

void Qwen4GraphEngine::ShrinkStoreKvCapacityToFloor() {
  // Reclaim elastic KV slabs only after >64K-context turns so <=32K request batches never thrash VMM mappings.
  if ((elastic_store_kv_.empty() && elastic_shared_index_.empty()) || initial_kv_positions_ == 0 ||
      mapped_kv_positions_ <= 65536u) {
    return;
  }
  SyncStream();
  const size_t floor_pos = initial_kv_positions_;
  const size_t floor_idx = (floor_pos / 4) + 8;
  for (auto& [_, buf] : elastic_store_kv_) {
    buf.ShrinkToPositions(floor_pos);
  }
  for (auto& [_, buf] : elastic_shared_index_) {
    buf.ShrinkToPositions(floor_idx);
  }
  mapped_kv_positions_ = floor_pos;
  mapped_index_positions_ = floor_idx;
  const uint64_t keep_free = (max_warmed_prefill_chunk_ >= 1024) ? (512ULL << 20) : (1280ULL << 20);
  const int device_id = model_.p_device_->GetDeviceId(nullptr);
  if (model_.qmoe_yields_to_kv_) {
    NoteReleasedQMoEBytes(Qwen4RestoreQMoEVram(device_id, QMoEHeadroom(keep_free)));
  } else {
    Qwen4RestoreMoEPackedVram(device_id, keep_free);
  }
}

void Qwen4GraphEngine::EnsureExpertFreeVram(uint64_t new_bytes, uint64_t headroom) {
  const int device_id = model_.p_device_->GetDeviceId(nullptr);
  if (model_.qmoe_yields_to_kv_) {
    NoteReleasedQMoEBytes(Qwen4EnsureQMoEFreeVram(device_id, new_bytes + QMoEHeadroom(headroom)));
  } else {
    Qwen4EnsureMoEPackedFreeVram(device_id, new_bytes + headroom);
  }
}

void Qwen4GraphEngine::NoteReleasedQMoEBytes(uint64_t bytes) {
  if (bytes == released_qmoe_bytes_) return;
  if (g_log.enabled) {
    Log("qwen4_graph") << "QMoE experts released for the KV cache: " << (released_qmoe_bytes_ >> 20) << " -> "
                       << (bytes >> 20) << " MiB at " << mapped_kv_positions_ << " mapped positions" << std::endl;
  }
  released_qmoe_bytes_ = bytes;
}

bool Qwen4TrimsVerifyRowsWithoutCommitAttribute(std::string_view provider_override, bool cuda_graph, bool warmup) {
  return cuda_graph && warmup && provider_override == "1";
}

void ApplyQwen4CudaPrefillDefaults(OrtSessionOptions& options, int compute_major) {
  constexpr std::string_view kHc8FusedUp = "ep.cuda.hyper_connection_hc8_fused_up";
  for (const char* key : {"ep.cuda.matmul_nbits_w8a8_prefill", kHc8FusedUp.data(),
                          "ep.cuda.hyper_connection_hc8_w8a8_down_prefill", "ep.cuda.router_gate_up_w8a8_prefill"}) {
    // SM 9.x has no W8A8 down kernel, and there the fused INT8 up kernel alone is slower than the EP's cuBLAS path.
    if (compute_major == 9 && key == kHc8FusedUp) continue;
    if (!options.HasConfigEntry(key)) options.AddConfigEntry(key, "1");
  }
}

void Qwen4GraphEngine::ConfigureActiveVerifyRows() {
  active_verify_rows_ = 0;
  active_rows_floor_ = 0;
  active_rows_margin_ = 0;
  active_rows_inflight_ = false;
  active_rows_readback_inflight_ = false;
  tree_trims_rows_ = false;
  Qwen4ActiveVerifyRowsInputs inputs;
  inputs.placement = model_.expert_placement_;
  inputs.package_offload_enabled =
      ParseQwen4MoeOffloadSettings(model_.config_->model.decoder.session_options.config_entries).enabled;
  inputs.supports_rule_mode = (plane_.capabilities & QWEN4_PLANE_CAP_DFLASH_RULE_MODE) != 0;
  inputs.selector_is_top16 = model_.config_->model.dflash2.selector_top_k == 16;
  inputs.has_select_req = plane_.dflash_select_req != nullptr;
  inputs.verify_rows = verify_rows_;
  inputs.tree = tree_mode_;
  inputs.dspine2 = model_.config_->model.dflash2.is_dspine2;
  inputs.configured_margin = model_.config_->model.qwen4_graph.verify_active_rows_margin;
  inputs.configured_cost = model_.config_->model.qwen4_graph.verify_row_cost;
  inputs.active_rows = GetQwen4Env("VERIFY_ACTIVE_ROWS");
  inputs.rule = GetQwen4Env("DFLASH_RULE");
  inputs.row_cost = GetQwen4Env("VERIFY_ROW_COST");
  inputs.curve_scale = GetQwen4Env("DFLASH_CURVE_SCALE");
  inputs.margin = GetQwen4Env("VERIFY_ACTIVE_ROWS_MARGIN");
  const bool explicit_request = IsExplicitQwen4ActiveVerifyRowsRequest(inputs);
  // An explicit request that this run cannot honor fails; the automatic default only reports why it is off.
  const auto unavailable = [&](const std::string& reason) {
    if (explicit_request) {
      throw std::runtime_error("qwen4_graph: the requested DFlash2 active verify rows cannot run: " + reason);
    }
    if (g_log.enabled) Log("qwen4_graph") << "active verify rows: off (" << reason << ")" << std::endl;
  };
  if (!fold_ || model_.config_->model.dflash2.filename.empty()) {
    unavailable("it needs the folded stack with a DFlash2 drafter");
    return;
  }
  if (model_.config_->model.dflash2.is_dspine2 && !tree_mode_) {
    unavailable("a DSpine2 chain has no probabilities to select its rows by");
    return;
  }
  if (max_batch_ != 1 || verify_rows_ <= 3) {
    unavailable("it needs one slot and more than three verify rows (slots " + std::to_string(max_batch_) +
                ", verify rows " + std::to_string(verify_rows_) + ")");
    return;
  }
  if (!tree_mode_ && !Qwen4PlaneSupportsActiveVerifyRows(plane_)) {
    unavailable("the plane library lacks dflash_select or the active_verify_rows capability");
    return;
  }
  // The staged PLE preparation honors the active-row count in every run, so the commit must as well: through the
  // graph's attribute, or else through the captured row pointer, which an eager run does not have. The target graphs
  // are captured before live decoding only when the DFlash warmup actually steps through them. The commit of a tree step
  // is muted, as the host commits the accepted path.
  const auto& q = model_.config_->model.qwen4_graph;
  const bool target_warmup = Qwen4DflashWarmupRunsTarget(PlanQwen4DflashWarmup(q.warmup, verify_rows_, num_banks_),
                                                         capacity_, verify_rows_, num_banks_);
  if (!tree_mode_ && !model_.TargetCommitUsesActiveRows() &&
      !Qwen4TrimsVerifyRowsWithoutCommitAttribute(GetQwen4Env("VERIFY_ACTIVE_ROWS_PROVIDER_COMMIT"),
                                                  IsGraphCaptureEnabled(model_.config_->model.decoder.session_options),
                                                  target_warmup)) {
    unavailable(
        "the target commit lacks use_active_verify_rows and ORT_QWEN4_VERIFY_ACTIVE_ROWS_PROVIDER_COMMIT=1 with "
        "captured warmed verify graphs is not set");
    return;
  }
  const Qwen4ActiveVerifyRowsPolicy policy = ResolveQwen4ActiveVerifyRowsPolicy(inputs);
  if (!policy.enabled) {
    if (g_log.enabled) {
      Log("qwen4_graph") << "active verify rows: off (placement " << Qwen4ExpertPlacementName(inputs.placement)
                         << ", ORT_QWEN4_VERIFY_ACTIVE_ROWS=" << inputs.active_rows << ")" << std::endl;
    }
    return;
  }
  using RunConfigKeyFn = const char* (*)();
  const auto active_rows_key =
      reinterpret_cast<RunConfigKeyFn>(Qwen4FindCudaEpSymbol("OrtCudaDecodeActiveRowsRunConfigKey"));
  if (!active_rows_key) {
    unavailable("the CUDA execution provider does not export OrtCudaDecodeActiveRowsRunConfigKey");
    return;
  }
  active_rows_rule_mode_ = static_cast<int>(policy.rule);
  active_rows_cost_milli_ = policy.param_milli;
  active_rows_floor_ = policy.floor_rows;
  active_rows_margin_ = policy.margin;
  tree_trims_rows_ = tree_mode_;
  active_verify_rows_ = tree_mode_ ? 0 : policy.initial_rows;  // the device selects the rows of a chain
  if (g_log.enabled && tree_mode_) {
    Log("qwen4_graph") << "active verify rows: trees, row cost " << (policy.param_milli / 1000.0) << ", floor "
                       << policy.floor_rows << ", verify rows " << verify_rows_ << std::endl;
  } else if (g_log.enabled) {
    const bool curve = policy.rule == Qwen4DflashRule::kCalCurve;
    Log("qwen4_graph") << "active verify rows: rule " << Qwen4DflashRuleName(policy.rule)
                       << (curve ? ", curve scale " : ", row cost ") << (policy.param_milli / 1000.0)
                       << ", floor " << policy.floor_rows << ", margin " << policy.margin << ", verify rows "
                       << verify_rows_ << ", placement " << Qwen4ExpertPlacementName(inputs.placement) << std::endl;
  }
  // The verify graphs capture the device address of the active-row word; it lives as long as ctl_, which outlives them.
  const auto* active_rows_word = reinterpret_cast<const int64_t*>(ctl_.data()) + QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD;
  const std::string address = std::to_string(reinterpret_cast<uintptr_t>(active_rows_word));
  for (int k = 0; k < num_banks_; ++k) {
    Direction& d = dirs_[verify_rows_ - 1][k];
    if (d.run_options) d.run_options->AddConfigEntry(active_rows_key(), address.c_str());
  }
}

void Qwen4GraphEngine::ClearActiveVerifyRowsAsync() {
  if (!active_rows_inflight_) return;
  stage_host_[15] = 0;
  plane_.Check(plane_.memcpy_h2d(ctl_.data() + sizeof(int64_t) * QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD, stage_host_ + 15,
                                 sizeof(int64_t), stream_),
               "clear active verify rows");
  active_rows_inflight_ = false;
}

void Qwen4GraphEngine::BuildTarget() {
  OrtSession& session = *model_.session_target_;
  const SessionInfo& info = model_.session_info_;
  const auto in_names = session.GetInputNames();
  const auto out_names = session.GetOutputNames();
  if (fold_) {
    RequireQwen4FoldContract(in_names, out_names);
  }

  enum class Kind { kStore,
                    kShared,
                    kBank,
                    kRow,
                    kFold,
                    kHeadIn };
  std::map<std::string, Kind> kinds;
  std::vector<std::string> bank_names;
  ple_layer_ = -1;
  for (const auto& name : in_names) {
    if (fold_ && StartsWith(name, "fold.")) {
      RequireQwen4FoldInput(name);
      kinds[name] = Kind::kFold;
    } else if (fold_ && StartsWith(name, "head.past_key_values.0.")) {
      kinds[name] = Kind::kHeadIn;
    } else if (name == "past_position_ids") {
      kinds[name] = Kind::kStore;
    } else if (StartsWith(name, "past_key_values.")) {
      switch (ClassifyQwen4CacheState(name)) {
        case Qwen4CacheStateKind::kStore:
          kinds[name] = Kind::kStore;
          break;
        case Qwen4CacheStateKind::kShared:
          kinds[name] = Kind::kShared;
          break;
        case Qwen4CacheStateKind::kBank:
          kinds[name] = Kind::kBank;
          bank_names.push_back(name);
          break;
      }
    } else {
      kinds[name] = Kind::kRow;
      if (StartsWith(name, "ple_embeddings.")) {
        if (ple_layer_ >= 0) throw std::runtime_error("qwen4_graph: exactly one ple_embeddings input is supported");
        ple_layer_ = std::stoi(name.substr(15));
        ple_width_ = static_cast<int>(info.GetInputShape(name).back());
      }
    }
  }
  if (ple_layer_ < 0 && model_.dual_gpu_) {
    for (const auto& s0_name : model_.session_target_stage0_->GetInputNames()) {
      if (StartsWith(s0_name, "ple_embeddings.")) {
        if (ple_layer_ >= 0) throw std::runtime_error("qwen4_graph: exactly one ple_embeddings input is supported");
        ple_layer_ = std::stoi(s0_name.substr(15));
        ple_width_ = static_cast<int>(model_.stage0_session_info_.GetInputShape(s0_name).back());
      }
    }
  }
  if (ple_layer_ < 0) throw std::runtime_error("qwen4_graph: target has no ple_embeddings input");
  const auto& config = *model_.config_;
  const std::string ple_name = "ple_embeddings." + std::to_string(ple_layer_);
  RegisterHostReadyFn set_ple_ready = nullptr;
  // A package whose PLE readers wait for layer 0 (the GGUF builder's order_staged_ple_after_layer_zero) names the PLE
  // input in its metadata. Its decode steps then gather the staged PLE rows on a host thread while the target runs layer
  // 0, instead of before the target. ORT_QWEN4_PLE_OVERLAP=0 turns this off.
  if (fold_ && !model_.dual_gpu_ && !config.model.dflash2.filename.empty() &&
      plane_.prep_fold_async && plane_.finish_fold_async && GetQwen4Env("PLE_OVERLAP") != "0") {
    const std::filesystem::path root{config.config_path.string()};
    const auto description = ParseQwen4PleDescription(root / config.model.qwen4_graph.ple_table);
    // Only a staged Q8_0 table can be gathered on the CPU while the graph runs, and only graphs that read PLE data
    // through CUDA MatMulPacked can wait for it (a shape-only alias is OK).
    if (ple_staged_ && description.format == Qwen4PleFormat::kQ8_0 &&
        session.GetModelMetadata()->LookupCustomMetadataMap("com.microsoft.genai.ple_matmul_packed_input") == ple_name) {
      set_ple_ready = reinterpret_cast<RegisterHostReadyFn>(Qwen4FindCudaEpSymbol("OrtCudaMatMulPackedSetHostReady"));
    }
  }
  const bool any_has_inputs_embeds =
      info.HasInput("inputs_embeds") || (model_.dual_gpu_ && model_.stage0_session_info_.HasInput("inputs_embeds"));
  // PrepRow fills inputs_embeds from the token ids (the plane's embedding gather over the device-mapped embedding table); a
  // target that takes them cannot run without either, and must never run on zero embeddings.
  if (any_has_inputs_embeds) {
    if (!plane_.embed_gather && (model_.embed_is_int8_ || !plane_.embed_rows))
      throw std::runtime_error(
          "qwen4_graph: the target takes inputs_embeds but the plane library lacks the qwen4_plane_embed_gather "
          "export (a BF16 embedding table can also use the older qwen4_plane_embed_rows export)");
    if (!model_.embed_mapping_)
      throw std::runtime_error(
          "qwen4_graph: the target takes inputs_embeds, which are gathered from the embedding table mapped from "
          "<model.embedding.filename>.data (at least vocab_size * hidden_size * 2 bytes, or vocab_size * hidden_size + "
          "vocab_size * 4 bytes, plus at most 4096, for a per-row INT8 table); that file is missing, truncated or of "
          "another size");
  }

  // Output facts
  const std::string hidden_name = info.HasOutput("hidden_states_out") ? "hidden_states_out" : "hidden_states";
  hidden_width_ = static_cast<int>(info.GetOutputShape(hidden_name).back());
  const auto val_shape = info.GetOutputShape("validation.aggregate");
  status_count_ = (!val_shape.empty() && val_shape.at(0) > 0) ? static_cast<size_t>(val_shape.at(0)) : 24;
  if (!info.HasOutput("next_tokens") || !info.HasOutput("logits"))
    throw std::runtime_error("qwen4_graph: target must expose logits and next_tokens outputs");
  if (const auto metadata = session.GetModelMetadata()) {
    const auto& config = *model_.config_;
    tree_shares_rows_ = max_batch_ > 1 && config.model.qwen4_graph.share_tree_rows &&
                        config.model.dflash2.sampled_proposal != Config::Model::Dflash2::SampledProposal::Lattice &&
                        metadata->LookupCustomMetadataMap("com.microsoft.genai.tree_row_offsets") == "1";
    const std::string labels = metadata->LookupCustomMetadataMap("experiment.validation_status_names");
    bool inside = false;
    std::string current;
    for (char c : labels) {
      if (c == '"') {
        if (inside) status_labels_.push_back(current), current.clear();
        inside = !inside;
      } else if (inside) {
        current.push_back(c);
      }
    }
  }
  if ((!val_shape.empty() && val_shape.at(0) <= 0) && !status_labels_.empty()) {
    status_count_ = status_labels_.size();
  }

  auto with_batch = [](std::vector<int64_t> shape, int batch) {
    if (!shape.empty()) shape[0] = batch;
    return shape;
  };

  // Store (KV, positions) and shared (index_key): one in-place buffer each, bound as input and output.
  const int dev_id = model_.p_device_->GetDeviceId(nullptr);
  const bool moe_offload_enabled =
      ParseQwen4MoeOffloadSettings(model_.config_->model.decoder.session_options.config_entries).enabled;
  // With expert offload, also to a peer GPU, the pages come out of the expert cache, which the chunk on the GPU may still be
  // reading.
  grow_kv_ahead_ = vmm_kv_enabled_ && model_.expert_placement_ == Qwen4ExpertPlacement::kFullGpu;
  // The model enables at most one of the elastic KV store and the VMM KV tensors; a Stage 0 pipeline uses the latter.
  const bool use_elastic_kv =
      !model_.dual_gpu_ && !model_.vmm_kv_enabled_ &&
      ShouldUseQwen4ElasticKv(moe_offload_enabled, Qwen4HasSeparatePrefillSessions(*model_.config_), capacity_,
                              Qwen4SupportsElasticKv(dev_id));
  const size_t initial_kv_pos =
      std::min<size_t>(static_cast<size_t>(capacity_), static_cast<size_t>(kQwen4ElasticKvInitialPositions));
  if (use_elastic_kv) initial_kv_positions_ = initial_kv_pos;
  kv_streaming_ = (model_.kv_hot_cache_tokens_ > 0 && model_.kv_hot_cache_tokens_ < capacity_ &&
                   model_.streamed_qsa_layers_ > 0 && max_batch_ == 1);
  // Collect QSA layer ids in ascending order so partial-layer streaming (`streamed_qsa_layers_ < 12`) streams a
  // deterministic subset (the later QSA layers first, keeping early layers fully VRAM-resident).
  std::vector<int> qsa_layer_ids;
  if (kv_streaming_) {
    for (const auto& name : in_names) {
      if (kinds[name] == Kind::kStore && name.size() > 20 && StartsWith(name, "past_key_values.") &&
          name.rfind(".key") == name.size() - 4) {
        const size_t dot = name.find('.', 16);
        qsa_layer_ids.push_back(std::stoi(name.substr(16, dot - 16)));
      }
    }
    std::sort(qsa_layer_ids.begin(), qsa_layer_ids.end());
  }
  auto should_stream_store_tensor = [&](const std::string& name) -> bool {
    if (!kv_streaming_ || name == "past_position_ids" || !StartsWith(name, "past_key_values.")) return false;
    if (static_cast<size_t>(model_.streamed_qsa_layers_) >= qsa_layer_ids.size()) return true;
    const size_t dot = name.find('.', 16);
    const int lid = std::stoi(name.substr(16, dot - 16));
    const size_t keep_vram_count = qsa_layer_ids.size() - static_cast<size_t>(model_.streamed_qsa_layers_);
    for (size_t i = 0; i < keep_vram_count; ++i) {
      if (qsa_layer_ids[i] == lid) return false;
    }
    return true;
  };
  for (const auto& name : in_names) {
    if (kinds[name] == Kind::kStore) {
      const auto slot_shape = ResolveQwen4CacheSlotShape(name, info.GetInputShape(name), capacity_);
      const auto dtype = info.GetInputDataType(name);
      store_slot_shape_[name] = slot_shape;
      store_slot_bytes_[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      DevTensor* tensor = nullptr;
      if (should_stream_store_tensor(name)) {
        const auto full_shape = with_batch(slot_shape, max_batch_);
        const size_t nbytes = Elements(full_shape) * Ort::SizeOf(dtype);
        const size_t alloc_bytes = std::max<size_t>(nbytes, 16);
        void* hp = nullptr;
        void* dp = nullptr;
        plane_.Check(plane_.host_alloc(&hp, alloc_bytes), "cudaHostAlloc(streamed KV store)");
        MappedStoreBuffer buf;
        buf.plane = &plane_;
        buf.host_ptr = hp;
        buf.bytes = alloc_bytes;
        plane_.Check(plane_.host_get_device_pointer(&dp, hp, 0), "cudaHostGetDevicePointer(streamed KV store)");
        std::memset(hp, 0, alloc_bytes);
        buf.dev_ptr = static_cast<uint8_t*>(dp);
        store_[name] = MakeTensor(dp, full_shape, dtype);
        tensor = store_[name].get();
        store_host_[name] = std::move(buf);
      } else if (use_elastic_kv && name != "past_position_ids" && slot_shape.size() == 4 &&
                 slot_shape[2] == static_cast<int64_t>(capacity_) && slot_shape[1] > 0 && slot_shape[3] > 0) {
        const size_t heads_per_slot = static_cast<size_t>(slot_shape[1]);
        const size_t total_planes = static_cast<size_t>(max_batch_) * heads_per_slot;
        const size_t row_bytes = static_cast<size_t>(slot_shape[3]) * Ort::SizeOf(dtype);
        auto [it, _] = elastic_store_kv_.emplace(
            std::piecewise_construct, std::forward_as_tuple(name),
            std::forward_as_tuple(plane_, dev_id, total_planes, static_cast<size_t>(capacity_),
                                  row_bytes, initial_kv_pos, stream_));
        store_[name] = MakeTensor(it->second.data(), with_batch(slot_shape, max_batch_), dtype);
        tensor = store_[name].get();
        elastic_store_heads_per_slot_ = heads_per_slot;
        mapped_kv_positions_ = initial_kv_pos;
      } else {
        auto batched_shape = with_batch(slot_shape, max_batch_);
        const size_t seq_ax = name == "past_position_ids" ? batched_shape.size() - 1 : batched_shape.size() - 2;
        tensor = (name == "past_position_ids")
                     ? NewDeviceTensor(store_, name, std::move(batched_shape), dtype)
                     : NewVmmOrDeviceTensor(store_, name, std::move(batched_shape), dtype, seq_ax, 1,
                                            *memory_info_, stream_, stage1_device_id_, owned_);
      }
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence,
          name == "past_position_ids" ? tensor->shape.size() - 1 : tensor->shape.size() - 2,
          1, 0, name != "past_position_ids"};
    } else if (kinds[name] == Kind::kShared) {
      const auto graph_shape = info.GetInputShape(name);
      symbolic_index_capacity_ = symbolic_index_capacity_ && graph_shape.size() == 3 && graph_shape[1] <= 0;
      const auto slot_shape = ResolveQwen4CacheSlotShape(name, graph_shape, capacity_);
      const auto dtype = info.GetInputDataType(name);
      shared_slot_shape_[name] = slot_shape;
      shared_slot_bytes_[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      DevTensor* tensor = nullptr;
      if (use_elastic_kv && slot_shape.size() == 3 && slot_shape[1] > 9224 && slot_shape[2] > 0) {
        const size_t idx_cap = static_cast<size_t>(slot_shape[1]);
        const size_t init_idx = std::min<size_t>(idx_cap, (initial_kv_pos / 4) + 8);
        const size_t row_bytes = static_cast<size_t>(slot_shape[2]) * Ort::SizeOf(dtype);
        auto [it, _] = elastic_shared_index_.emplace(
            std::piecewise_construct, std::forward_as_tuple(name),
            std::forward_as_tuple(plane_, dev_id, static_cast<size_t>(max_batch_), idx_cap,
                                  row_bytes, init_idx, stream_));
        shared_[name] = MakeTensor(it->second.data(), with_batch(slot_shape, max_batch_), dtype);
        tensor = shared_[name].get();
        if (mapped_kv_positions_ == 0) mapped_kv_positions_ = initial_kv_pos;
        mapped_index_positions_ = init_idx;
      } else {
        auto batched_shape = with_batch(slot_shape, max_batch_);
        const size_t seq_ax = batched_shape.size() - 2;
        tensor = NewVmmOrDeviceTensor(shared_, name, std::move(batched_shape), dtype, seq_ax,
                                      static_cast<size_t>(kQwen4IndexKeyRatio), *memory_info_, stream_,
                                      stage1_device_id_, owned_);
      }
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, kQwen4IndexKeyRatio, 1, true};
    }
  }

  // A target with tree_parent_ids verifies UBTree trees: its compact captures cover every verify row (a tree can accept
  // a path that ends at its last row), so it verifies `capacity` rows instead of capacity + 1.
  tree_mode_ = info.HasInput(kQwen4TreeParentIds);
  if (tree_mode_) {
    if (model_.config_->model.dflash2.tree_budget <= 0 || model_.config_->model.dflash2.filename.empty())
      throw std::runtime_error(
          "qwen4_graph: a target with tree_parent_ids needs a UBTree drafter (model.dflash2.tree_budget > 0)");
    if (model_.dual_gpu_ || !fold_)
      throw std::runtime_error("qwen4_graph: tree verification requires one GPU with the fold stack");
    if (max_batch_ > 1 && (model_.config_->model.dflash2.is_dspine2 || ple_staged_))
      throw std::runtime_error("qwen4_graph: multiple tree slots require the UBTree drafter and GPU-accessible PLE");
    if (!plane_.tree_gather_rows || !plane_.tree_pool_index_keys || !plane_.prep_tree || !plane_.publish_tree)
      throw std::runtime_error("qwen4_graph: the plane library lacks the exports for tree verification");
    // The tree commit gathers and re-pools the resident QSA KV rows; streamed (hot-window) caches are not handled.
    if (kv_streaming_)
      throw std::runtime_error(
          "qwen4_graph: tree verification does not support QSA KV streaming; set the session option "
          "ep.cuda.dsa_kv_hot_cache_tokens=0");
  }
  // Detect multi-draft verification width from target graph outputs (state_update.* -> S = capacity+1,
  // present_mid3 -> S=4, present_mid2 -> S=3, else S=2).
  verify_rows_ = 2;
  compact_state_updates_ = false;
  state_update_capacity_ = 0;
  for (const auto& name : out_names) {
    if (StartsWith(name, "state_update.")) {
      compact_state_updates_ = true;
      const auto su_shape = FixedShape(info.GetOutputShape(name));
      const auto su_dtype = info.GetOutputDataType(name);
      su_slot_shape_[name] = su_shape;
      su_slot_bytes_[name] = Elements(su_shape) * Ort::SizeOf(su_dtype);
      NewDeviceTensor(state_update_tensors_, name, with_batch(su_shape, max_batch_), su_dtype);
      if (info.HasInput("pending_" + name)) {
        deferred_state_updates_ = true;
        NewDeviceTensor(state_update_alternate_tensors_, name, with_batch(su_shape, max_batch_), su_dtype);
      }
      if (name.find(".conv_value") != std::string::npos || name.find(".indexer_value") != std::string::npos) {
        if (su_shape.size() >= 2 && su_shape[1] > 0) {
          state_update_capacity_ = std::max(state_update_capacity_, static_cast<int>(su_shape[1]));
        }
      }
    } else if (StartsWith(name, "present_mid3.") || StartsWith(name, "head.present_mid3.")) {
      verify_rows_ = std::max(verify_rows_, 4);
    } else if (StartsWith(name, "present_mid2.") || StartsWith(name, "head.present_mid2.")) {
      verify_rows_ = std::max(verify_rows_, 3);
    }
  }
  if (tree_mode_ && max_batch_ > 1 && !compact_state_updates_)
    throw std::runtime_error("qwen4_graph: multiple tree slots require compact state update captures");
  slot_ledgers_.assign(max_batch_, Qwen4DecodeLedger{capacity_});
  if (deferred_state_updates_) {
    if (!info.HasInput(kQwen4PendingStateUpdateCount))
      throw std::runtime_error("qwen4_graph: pending_state_update inputs need pending_state_update_count");
    if (model_.dual_gpu_) throw std::runtime_error("qwen4_graph: deferred state updates support no split target");
    const auto names_of = [](const auto& tensors) {
      std::vector<std::string> names;
      for (const auto& [name, _] : tensors) names.push_back(name);
      return names;
    };
    RequireQwen4DeferredRecurrentStates(names_of(state_update_tensors_), names_of(state_update_alternate_tensors_));
    std::vector<int32_t> counts(static_cast<size_t>(max_batch_) * 2 + kMaxVerifyRows + 2, -1);
    for (int i = 0; i <= kMaxVerifyRows; ++i) counts[static_cast<size_t>(max_batch_) + 1 + i] = i;
    pending_counts_ = PlaneBuffer(plane_, counts.size() * sizeof(int32_t), stream_);
    plane_.Check(plane_.memcpy_h2d(pending_counts_.data(), counts.data(), counts.size() * sizeof(int32_t), stream_),
                 "init pending state update counts");
    SyncStream();
  }
  if (compact_state_updates_) {
    RequireQwen4CompactReplayExecution(fold_, state_update_capacity_);
    // A step is deferred only when its captures cover every row, as in tree mode.
    const int capture_rows =
        tree_mode_ || deferred_state_updates_ ? state_update_capacity_ : state_update_capacity_ + 1;
    if (state_update_capacity_ <= 0 || capture_rows > kMaxVerifyRows)
      throw std::runtime_error("qwen4_graph: invalid compact state_update_capacity " +
                               std::to_string(state_update_capacity_));
    verify_rows_ = capture_rows;
    num_banks_ = 2;
    ledger_.SetCompactPingPong(true, verify_rows_);
    for (auto& sl : slot_ledgers_) sl.SetCompactPingPong(true, verify_rows_);
  } else {
    num_banks_ = fold_ ? (verify_rows_ + 1) : kBanks;
    ledger_.SetNumBanks(num_banks_);
    for (auto& sl : slot_ledgers_) sl.SetNumBanks(num_banks_);
  }
  ValidateQwen4BatchedVerifyRows(static_cast<size_t>(max_batch_), verify_rows_);
  if (info.HasOutput("aux_hidden_states")) {
    const auto aux_shape = info.GetOutputShape("aux_hidden_states");
    if (!aux_shape.empty() && aux_shape.back() > 0) {
      dflash_width_ = static_cast<size_t>(aux_shape.back());
    }
    d_dflash_step_aux_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * verify_rows_ * dflash_width_ * 2, stream_);
  }
  // A verify step writes verify_rows_ rows past the committed length, so a store no longer than ReservedTail() could not hold
  // even an empty request: model.qwen4_graph.kv_capacity is validated against the smallest tail (kReservedTail) only.
  if (capacity_ <= ReservedTail())
    throw std::runtime_error("model.qwen4_graph.kv_capacity must exceed " + std::to_string(ReservedTail()) +
                             ", the positions a verify step of " + std::to_string(verify_rows_) + " rows keeps free");
  // Recurrent banks: flat 256-byte-aligned arenas, identical layout in every bank (the extra scratch bank is only used by S=1).
  size_t arena_bytes = 0;
  std::map<std::string, size_t> offsets;
  for (const auto& name : bank_names) {
    arena_bytes = AlignUp(arena_bytes, 256);
    offsets[name] = arena_bytes;
    const auto slot_shape = FixedShape(info.GetInputShape(name));
    const auto dtype = info.GetInputDataType(name);
    bank_slot_shape_[name] = slot_shape;
    bank_slot_bytes_[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
    arena_bytes += static_cast<size_t>(max_batch_) * bank_slot_bytes_[name];
  }
  arena_bytes = AlignUp(arena_bytes, 256);
  const int alloc_banks = fold_ ? num_banks_ : (num_banks_ + 1);
  for (int b = 0; b < alloc_banks; ++b) {
    Bank& bank = banks_[b];
    bank.arena = PlaneBuffer(plane_, arena_bytes, stream_);
    for (const auto& name : bank_names)
      bank.tensors[name] = MakeTensor(bank.arena.data() + offsets[name],
                                      with_batch(bank_slot_shape_[name], max_batch_),
                                      info.GetInputDataType(name));
  }

  if (compact_state_updates_) {
    if (!plane_.replay_state_updates)
      throw std::runtime_error("qwen4_graph: plane library lacks qwen4_plane_replay_state_updates");
    std::vector<std::string> state_update_names;
    state_update_names.reserve(state_update_tensors_.size());
    for (const auto& [su_name, _] : state_update_tensors_) state_update_names.push_back(su_name);
    RequireQwen4ReplayCoverage(bank_names, state_update_names);
    for (int k = 0; k < 2; ++k) {
      const Bank& src_bank = banks_[k];
      const Bank& dst_bank = banks_[k ^ 1];
      // The replay kernels see ONE slot at a time: every descriptor addresses the slot's slice of the batched tensors, and
      // the validator is given the batch-1 shape of the slot (the slot dimension belongs to the device, not to the state).
      for (int s = 0; s < max_batch_; ++s) {
        std::vector<Qwen4StateReplayDesc> fast_descs;
        std::vector<Qwen4StateReplayDesc> generic_descs;
        std::vector<Qwen4StateReplayDesc> deferred_generic_descs;
        for (const auto& state_update : state_update_tensors_) {
          const auto& su_name = state_update.first;
          const DevTensor* su_tensor = &StateUpdateTensor(su_name, k);
          const size_t dot1 = su_name.find('.');
          const size_t dot2 = su_name.find('.', dot1 + 1);
          const std::string lid_str = su_name.substr(dot1 + 1, dot2 - dot1 - 1);
          const std::string kind_str = su_name.substr(dot2 + 1);
          const size_t su_off = static_cast<size_t>(s) * su_slot_bytes_.at(su_name);
          // The tensors the replay of this layer reads from the source bank and writes to the destination bank; a package that
          // lacks one fails with its name instead of a bare out_of_range.
          const auto source_tensor = [&](const std::string& name) -> const DevTensor& {
            return RequireQwen4ReplayTensor(src_bank.tensors, name, lid_str, "bank " + std::to_string(k));
          };
          const auto destination_tensor = [&](const std::string& name) -> const DevTensor& {
            return RequireQwen4ReplayTensor(dst_bank.tensors, name, lid_str, "bank " + std::to_string(k ^ 1));
          };
          const auto state_of = [&](const std::string& name, const DevTensor& tensor) {
            return ReplayTensorOf(name, bank_slot_shape_.at(name), tensor);
          };
          const auto update_of = [&] { return ReplayTensorOf(su_name, su_slot_shape_.at(su_name), *su_tensor); };
          if (kind_str == "recurrent_capsule") {
            const std::string state_name = "past_key_values." + lid_str + ".recurrent_state";
            const DevTensor& src_t = source_tensor(state_name);
            const DevTensor& dst_t = destination_tensor(state_name);
            const size_t st_off = static_cast<size_t>(s) * bank_slot_bytes_.at(state_name);
            Qwen4ReplayRequest request;
            request.kind = Qwen4ReplayKind::kGatedDeltaNet;
            request.capacity = state_update_capacity_;
            request.state = state_of(state_name, src_t);
            request.update = update_of();
            const Qwen4ReplayGeometry geometry = ValidateQwen4ReplayDescriptor(request);
            const uint64_t cap = static_cast<uint64_t>(state_update_capacity_);
            const float* capsule = reinterpret_cast<const float*>(su_tensor->ptr + su_off);
            const float* decay = capsule;
            const float* key = decay + cap * geometry.channel_count;
            const float* delta = key + cap * geometry.key_head_count * geometry.key_width;
            Qwen4StateReplayDesc d{};
            d.source_state = src_t.ptr + st_off;
            d.destination_state = dst_t.ptr + st_off;
            d.decay = decay;
            d.key = key;
            d.delta = delta;
            d.channel_count = geometry.channel_count;
            d.state_width = geometry.state_width;
            d.key_width = geometry.key_width;
            d.key_head_count = geometry.key_head_count;
            d.capacity = static_cast<uint32_t>(state_update_capacity_);
            d.kept_count = 1;
            d.element_size = geometry.element_size;
            d.kind = 2;
            fast_descs.push_back(d);
            if (s == 0) recurrent_replay_descs_[k][std::stoi(lid_str)] = d;
            replay_fast_blocks_ = std::max(replay_fast_blocks_, geometry.blocks);
          } else if (kind_str == "conv_value" || kind_str == "ple_conv_value") {
            const std::string state_tail = (kind_str == "ple_conv_value") ? "ple_conv_state" : "conv_state";
            const std::string state_name = "past_key_values." + lid_str + "." + state_tail;
            const DevTensor& src_t = source_tensor(state_name);
            const DevTensor& dst_t = destination_tensor(state_name);
            const size_t st_off = static_cast<size_t>(s) * bank_slot_bytes_.at(state_name);
            Qwen4ReplayRequest request;
            request.kind = Qwen4ReplayKind::kConvolution;
            request.capacity = state_update_capacity_;
            request.state = state_of(state_name, src_t);
            request.update = update_of();
            // A history-first state needs the plane capability of its layout; a channel-first one keeps loading without it.
            auto& descs = state_update_alternate_tensors_.count(su_name) ? deferred_generic_descs : generic_descs;
            descs.push_back(MakeQwen4ConvReplayDescriptor(plane_, request, src_t.ptr + st_off, dst_t.ptr + st_off,
                                                          su_tensor->ptr + su_off));
          } else if (kind_str == "indexer_value") {
            const std::string buf_name = "past_key_values." + lid_str + ".index_buffer";
            const std::string len_name = "past_key_values." + lid_str + ".index_lengths";
            const DevTensor& src_buf = source_tensor(buf_name);
            const DevTensor& dst_buf = destination_tensor(buf_name);
            const DevTensor& src_len = source_tensor(len_name);
            const DevTensor& dst_len = destination_tensor(len_name);
            const size_t buf_off = static_cast<size_t>(s) * bank_slot_bytes_.at(buf_name);
            const size_t len_off = static_cast<size_t>(s) * bank_slot_bytes_.at(len_name);
            Qwen4ReplayRequest request;
            request.kind = Qwen4ReplayKind::kIndexer;
            request.capacity = state_update_capacity_;
            request.state = state_of(buf_name, src_buf);
            request.update = update_of();
            request.lengths = state_of(len_name, src_len);
            request.compress_ratio = kQwen4IndexKeyRatio;
            const Qwen4ReplayGeometry geometry = ValidateQwen4ReplayDescriptor(request);
            Qwen4StateReplayDesc d{};
            d.value = su_tensor->ptr + su_off;
            d.source_aux_state = src_buf.ptr + buf_off;
            d.destination_aux_state = dst_buf.ptr + buf_off;
            d.source_lengths = reinterpret_cast<const int32_t*>(src_len.ptr + len_off);
            d.destination_lengths = reinterpret_cast<int32_t*>(dst_len.ptr + len_off);
            d.state_width = geometry.state_width;
            d.state_capacity = 0;
            d.aux_capacity = geometry.aux_capacity;
            d.capacity = static_cast<uint32_t>(state_update_capacity_);
            d.kept_count = 1;
            d.element_size = geometry.element_size;
            d.compress_ratio = static_cast<uint32_t>(kQwen4IndexKeyRatio);
            d.kind = 4;
            generic_descs.push_back(d);
            if (k == 0) {
              // Bank 0 as the source and bank 1 as the destination cover both banks of the slot (see ResetSlotIndexLengths).
              slot_index_lengths_[s].push_back(reinterpret_cast<int32_t*>(src_len.ptr + len_off));
              slot_index_lengths_[s].push_back(reinterpret_cast<int32_t*>(dst_len.ptr + len_off));
            }
          } else {
            throw std::runtime_error("qwen4_graph: unsupported state_update output " + su_name);
          }
        }
        replay_deferred_generic_count_ = static_cast<int>(deferred_generic_descs.size());
        generic_descs.insert(generic_descs.end(), deferred_generic_descs.begin(), deferred_generic_descs.end());
        replay_fast_count_ = static_cast<int>(fast_descs.size());
        replay_generic_count_ = static_cast<int>(generic_descs.size());
        std::vector<Qwen4StateReplayDesc> all_descs = std::move(fast_descs);
        all_descs.insert(all_descs.end(), generic_descs.begin(), generic_descs.end());
        const size_t desc_bytes = all_descs.size() * sizeof(Qwen4StateReplayDesc);
        slot_replay_descs_dev_[k][s] = PlaneBuffer(plane_, desc_bytes, stream_);
        plane_.Check(plane_.memcpy_h2d(slot_replay_descs_dev_[k][s].data(), all_descs.data(), desc_bytes, stream_),
                     "upload slot state replay descs");
        if (s == 0) {
          replay_descs_dev_[k] = PlaneBuffer(plane_, desc_bytes, stream_);
          plane_.Check(plane_.memcpy_h2d(replay_descs_dev_[k].data(), all_descs.data(), desc_bytes, stream_),
                       "upload state replay descs");
        }
      }
    }
    SyncStream();
  }
  if (tree_mode_) {
    if (!compact_state_updates_) throw std::runtime_error("qwen4_graph: tree verification needs compact state updates");
    BuildTreeCommitDescs();
  }

  if (fold_) {
    // fold.* control inputs alias the device control block; fold.ptrs = (pinned result ring address, ring size).
    // SpeculativePrefixCommit serves head_rows in [3, 8] and reads 16 ctl words and >= 2 * head_rows ctx_a words per slot.
    if (verify_rows_ < 3 || verify_rows_ > kMaxVerifyRows)
      throw std::runtime_error("qwen4_graph: the fold stack needs 3..8 verify rows (SpeculativePrefixCommit head_rows)");
    ValidateQwen4FoldHeadRows(model_.target_head_rows_, verify_rows_);
    fold_ptrs_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * 2 * sizeof(int64_t), stream_);
    for (int s = 0; s < max_batch_; ++s) {
      const int64_t ptrs[2] = {static_cast<int64_t>(reinterpret_cast<intptr_t>(result_ring_slot(s))), kRing};
      plane_.Check(plane_.memcpy_h2d(fold_ptrs_.data() + static_cast<size_t>(s) * sizeof(ptrs), ptrs, sizeof(ptrs), stream_),
                   "fold slot ptrs");
      SyncStream();  // ptrs lives on the stack
    }
    const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    fold_tensors_[kQwen4FoldCtl] = MakeTensor(ctl_.data(), {kFoldCtlWords}, i64);
    fold_tensors_[kQwen4FoldCtxCommit] = MakeTensor(ctx_commit_.data(), {kFoldCtxCommitWords}, i64);
    fold_tensors_[kQwen4FoldCtxA] = MakeTensor(ctx_a_.data(), {2 * verify_rows_}, i64);
    fold_tensors_[kQwen4FoldPtrs] = MakeTensor(fold_ptrs_.data(), {2}, i64);
  }

  // Per-row-count inputs
  const int min_rows = fold_ ? verify_rows_ : 1;
  const int max_rows = fold_ ? verify_rows_ : 2;
  if (model_.dual_gpu_) {
    BuildStage0Target();
  }
  for (int rows = min_rows; rows <= max_rows; ++rows) {
    RowInputs& in = inputs_[rows - 1];
    auto set64 = [&](DevTensor* t, const std::vector<int64_t>& v) {
      plane_.Check(plane_.memcpy_h2d(t->ptr, v.data(), v.size() * 8, stream_), "input init");
    };
    auto set32 = [&](DevTensor* t, const std::vector<int32_t>& v) {
      plane_.Check(plane_.memcpy_h2d(t->ptr, v.data(), v.size() * 4, stream_), "input init");
    };
    std::vector<int64_t> ones(rows, 1), arange(rows);
    for (int r = 0; r < rows; ++r) arange[r] = r;
    const int embed_width = model_.config_->model.decoder.hidden_size;
    if (stage0_) {
      // Lay out all per-step dynamic row inputs contiguously so Stage 1 -> Stage 0 handoff is one memcpy_peer.
      size_t off = 0;
      const size_t off_ids = off;
      off = AlignUp(off + static_cast<size_t>(rows) * sizeof(int64_t), 256);
      const size_t off_pos = off;
      off = AlignUp(off + static_cast<size_t>(rows) * sizeof(int64_t), 256);
      const size_t off_com = off;
      off = AlignUp(off + sizeof(int32_t), 256);
      size_t off_emb = 0;
      if (any_has_inputs_embeds) {
        off_emb = off;
        off = AlignUp(off + static_cast<size_t>(rows) * static_cast<size_t>(embed_width) * 2, 256);
      }
      const size_t off_ple = off;
      off = AlignUp(off + static_cast<size_t>(rows) * static_cast<size_t>(ple_width_) * 2, 256);

      stage1_row_dyn_arena_[rows - 1] = PlaneBuffer(plane_, off, stream_, stage1_device_id_);
      stage0_->row_dyn_arena[rows - 1] = PlaneBuffer(plane_, off, stage0_->stream, stage0_->device_id);
      stage0_->row_dyn_bytes[rows - 1] = off;

      uint8_t* s1_base = stage1_row_dyn_arena_[rows - 1].data();
      in.tensors["input_ids"] = MakeTensor(s1_base + off_ids, {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      in.input_ids = in.tensors["input_ids"]->ptr;
      in.tensors["position_ids"] = MakeTensor(s1_base + off_pos, {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      in.position_ids = in.tensors["position_ids"]->ptr;
      in.tensors["committed_length"] = MakeTensor(s1_base + off_com, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
      in.committed = in.tensors["committed_length"]->ptr;
      if (any_has_inputs_embeds) {
        in.tensors["inputs_embeds"] =
            MakeTensor(s1_base + off_emb, {1, rows, embed_width}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        in.inputs_embeds = in.tensors["inputs_embeds"]->ptr;
      }
      const std::string ple_in_name = "ple_embeddings." + std::to_string(ple_layer_);
      in.tensors[ple_in_name] =
          MakeTensor(s1_base + off_ple, {1, rows, ple_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
      in.ple = in.tensors[ple_in_name]->ptr;

      // Also expose bridge inputs on Stage 1's RowInputs map so Stage 1's Kind::kRow binds them seamlessly!
      uint8_t* br_in_base = stage0_->bridge_in_arena[rows - 1].data();
      size_t br_off = 0;
      for (const auto& bspec : model_.bridge_specs_) {
        br_off = AlignUp(br_off, 256);
        in.tensors[bspec.name] = MakeTensor(br_in_base + br_off, bspec.ShapeFor(1, rows),
                                            static_cast<ONNXTensorElementDataType>(bspec.elem_type));
        br_off += bspec.BytesFor(1, rows);
      }

      // Bind Stage 0's matching RowInputs views onto stage0_->row_dyn_arena[rows - 1] + Stage 0 constants.
      RowInputs& s0_in = stage0_->inputs[rows - 1];
      uint8_t* s0_base = stage0_->row_dyn_arena[rows - 1].data();
      auto make_s0_tensor = [&](void* ptr, std::vector<int64_t> shp, ONNXTensorElementDataType tp) {
        auto t = std::make_unique<DevTensor>();
        t->ptr = static_cast<uint8_t*>(ptr);
        t->shape = std::move(shp);
        t->type = tp;
        t->value = OrtValue::CreateTensor(*stage0_->memory_info, ptr, t->Bytes(), t->shape, tp);
        return t;
      };
      auto alloc_s0_const = [&](const std::string& cname, std::vector<int64_t> shp, ONNXTensorElementDataType tp,
                                const void* host_src, size_t bytes) {
        stage0_->owned.emplace_back(plane_, bytes, stage0_->stream, stage0_->device_id);
        s0_in.tensors[cname] = make_s0_tensor(stage0_->owned.back().data(), std::move(shp), tp);
        ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 const)"};
        plane_.Check(plane_.memcpy_h2d(s0_in.tensors[cname]->ptr, host_src, bytes, stage0_->stream), "stage0 const init");
        plane_.Check(plane_.stream_sync(stage0_->stream), "stage0 const sync");
      };
      s0_in.tensors["input_ids"] = make_s0_tensor(s0_base + off_ids, {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      s0_in.tensors["position_ids"] = make_s0_tensor(s0_base + off_pos, {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      s0_in.tensors["committed_length"] = make_s0_tensor(s0_base + off_com, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
      if (any_has_inputs_embeds) {
        s0_in.tensors["inputs_embeds"] =
            make_s0_tensor(s0_base + off_emb, {1, rows, embed_width}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
      }
      s0_in.tensors[ple_in_name] =
          make_s0_tensor(s0_base + off_ple, {1, rows, ple_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
      const int32_t seq_m1 = rows - 1;
      const int32_t cu_seq[2] = {0, rows};
      alloc_s0_const("attention_mask", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, ones.data(), ones.size() * 8);
      alloc_s0_const("sequence_length_minus_one", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &seq_m1, 4);
      alloc_s0_const("cumulative_sequence_lengths", {2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, cu_seq, 8);
      if (model_.stage0_session_info_.HasInput("state_update_capture_count")) {
        alloc_s0_const("state_update_capture_count", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &seq_m1, 4);
      }
    } else {
      in.input_ids = NewDeviceTensor(in.tensors, "input_ids", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
      in.position_ids = NewDeviceTensor(in.tensors, "position_ids", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
      in.committed = NewDeviceTensor(in.tensors, "committed_length", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)->ptr;
      if (any_has_inputs_embeds) {
        in.inputs_embeds = NewDeviceTensor(in.tensors, "inputs_embeds", {1, rows, embed_width},
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)
                               ->ptr;
      }
      if (set_ple_ready) {
        const size_t bytes = static_cast<size_t>(rows) * ple_width_ * sizeof(uint16_t);
        const size_t ready_offset = (bytes + 63) & ~size_t{63};
        mapped_verify_ple_ = PlaneHostBuffer(plane_, ready_offset + sizeof(uint32_t));
        void* device_alias = nullptr;
        plane_.Check(plane_.host_get_device_pointer(&device_alias, mapped_verify_ple_.data(), 0), "map verify PLE");
        // PlaneHostBuffer exposes int64_t words, but the aligned readiness offset is in bytes.
        auto* host_bytes = reinterpret_cast<uint8_t*>(mapped_verify_ple_.data());
        std::memset(host_bytes, 0, ready_offset);
        verify_ple_ready_ = ::new (host_bytes + ready_offset) uint32_t{1};
        const auto* ready_alias =
            reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(device_alias) + ready_offset);
        if (!set_ple_ready(device_alias, ready_alias))
          throw std::runtime_error("qwen4_graph: could not register the staged PLE input");
        verify_ple_registration_ = {device_alias, UnregisterHostReady{set_ple_ready}};
        auto tensor = MakeTensor(device_alias, {1, rows, ple_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        in.ple = tensor->ptr;
        in.tensors.emplace(ple_name, std::move(tensor));
      } else {
        in.ple =
            NewDeviceTensor(in.tensors, ple_name, {1, rows, ple_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)->ptr;
      }
    }
    set64(NewDeviceTensor(in.tensors, "attention_mask", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), ones);
    set32(NewDeviceTensor(in.tensors, "sequence_length_minus_one", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
          {rows - 1});
    set32(NewDeviceTensor(in.tensors, "cumulative_sequence_lengths", {2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
          {0, rows});
    if (info.HasInput("state_update_capture_count"))
      set32(NewDeviceTensor(in.tensors, "state_update_capture_count", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
            {tree_mode_ || deferred_state_updates_ ? rows : rows - 1});
    if (info.HasInput("logits_indices"))
      set64(NewDeviceTensor(in.tensors, "logits_indices", {rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), arange);
    if (tree_mode_) {
      DevTensor* parents =
          NewDeviceTensor(in.tensors, kQwen4TreeParentIds, {rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
      set32(parents, std::vector<int32_t>(static_cast<size_t>(rows), -2));
      in.tree_parents = parents->ptr;
    }
  }
  SyncStream();

  if (stage0_) {
    // Bind Stage 0 IO directions (one per (rows, phase)) now that stage0_->inputs[rows - 1] is populated.
    OrtSession& s0_session = *model_.session_target_stage0_;
    const auto s0_in_names = s0_session.GetInputNames();
    const auto s0_out_names = s0_session.GetOutputNames();
    auto make_s0_view = [&](void* ptr, std::vector<int64_t> shp, ONNXTensorElementDataType tp) {
      auto t = std::make_unique<DevTensor>();
      t->ptr = static_cast<uint8_t*>(ptr);
      t->shape = std::move(shp);
      t->type = tp;
      t->value = OrtValue::CreateTensor(*stage0_->memory_info, ptr, t->Bytes(), t->shape, tp);
      return t;
    };
    std::unordered_map<std::string, size_t> bspec_index;
    for (size_t bi = 0; bi < model_.bridge_specs_.size(); ++bi) {
      bspec_index.emplace(model_.bridge_specs_[bi].name, bi);
    }
    for (int rows = min_rows; rows <= max_rows; ++rows) {
      std::vector<size_t> br_offsets(model_.bridge_specs_.size(), 0);
      size_t br_cur = 0;
      for (size_t bi = 0; bi < model_.bridge_specs_.size(); ++bi) {
        br_cur = AlignUp(br_cur, 256);
        br_offsets[bi] = br_cur;
        br_cur += model_.bridge_specs_[bi].BytesFor(1, rows);
      }
      for (int k = 0; k < num_banks_; ++k) {
        Direction& sd = stage0_->dirs[rows - 1][k];
        sd.binding = OrtIoBinding::Create(s0_session);
        Bank& in_bank = stage0_->banks[k];
        Bank& out_bank = compact_state_updates_ ? stage0_->banks[k ^ 1] : stage0_->banks[(k + rows) % num_banks_];
        Bank& mid1_bank = rows >= 2 ? stage0_->banks[(k + 1) % num_banks_] : stage0_->banks[num_banks_];
        Bank& mid2_bank = rows >= 3 ? stage0_->banks[(k + 2) % num_banks_] : stage0_->banks[num_banks_];
        Bank& mid3_bank = rows >= 4 ? stage0_->banks[(k + 3) % num_banks_] : stage0_->banks[num_banks_];

        for (const auto& name : s0_in_names) {
          DevTensor* t = nullptr;
          if (stage0_->store.count(name)) {
            t = stage0_->store.at(name).get();
          } else if (stage0_->shared.count(name)) {
            t = stage0_->shared.at(name).get();
          } else if (in_bank.tensors.count(name)) {
            t = in_bank.tensors.at(name).get();
          } else {
            auto found = stage0_->inputs[rows - 1].tensors.find(name);
            if (found == stage0_->inputs[rows - 1].tensors.end()) {
              throw std::runtime_error("qwen4_graph: unsupported Stage 0 input " + name);
            }
            t = found->second.get();
          }
          sd.binding->BindInput(name.c_str(), *t->value);
        }
        for (const auto& name : s0_out_names) {
          DevTensor* t = nullptr;
          auto s0_state_for = [&](const std::string& tail, Bank& bank) -> DevTensor* {
            const std::string in_n = "past_key_values." + tail;
            if (stage0_->store.count(in_n)) return stage0_->store.at(in_n).get();
            if (stage0_->shared.count(in_n)) return stage0_->shared.at(in_n).get();
            return bank.tensors.at(in_n).get();
          };
          if (StartsWith(name, "present_mid.")) {
            t = s0_state_for(name.substr(12), mid1_bank);
          } else if (StartsWith(name, "present_mid2.")) {
            t = s0_state_for(name.substr(13), mid2_bank);
          } else if (StartsWith(name, "present_mid3.")) {
            t = s0_state_for(name.substr(13), mid3_bank);
          } else if (StartsWith(name, "state_update.")) {
            t = stage0_->state_update_tensors.at(name).get();
          } else if (StartsWith(name, "present.")) {
            t = s0_state_for(name.substr(8), out_bank);
          } else if (auto bit = bspec_index.find(name); bit != bspec_index.end()) {
            const auto& bspec = model_.bridge_specs_[bit->second];
            auto view_t = make_s0_view(stage0_->bridge_out_arena[rows - 1].data() + br_offsets[bit->second],
                                       bspec.ShapeFor(1, rows),
                                       static_cast<ONNXTensorElementDataType>(bspec.elem_type));
            t = view_t.get();
            stage0_->output_tensors.push_back(std::move(view_t));
          } else {
            throw std::runtime_error("qwen4_graph: unsupported Stage 0 output " + name);
          }
          sd.binding->BindOutput(name.c_str(), *t->value);
        }
        sd.run_options = OrtRunOptions::Create();
        const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, k);
        sd.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
        sd.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
      }
    }
  }

  // One IO binding per (rows, ring phase). Graph k reads bank k; S=1 writes bank k+1 (present_mid -> scratch bank),
  // S=R writes present_mid -> bank k+1, present_mid2 -> bank k+2, present_mid3 -> bank k+3, and present -> bank k+R
  // (or bank k^1 when compact_state_updates_ is enabled).
  const auto dtype_logits = info.GetOutputDataType("logits");
  for (int rows = min_rows; rows <= max_rows; ++rows) {
    for (int k = 0; k < num_banks_; ++k) {
      Direction& d = dirs_[rows - 1][k];
      d.binding = OrtIoBinding::Create(session);
      Bank& in_bank = banks_[k];
      Bank& out_bank = compact_state_updates_ ? banks_[k ^ 1] : banks_[(k + rows) % num_banks_];
      Bank& mid1_bank = rows >= 2 ? banks_[(k + 1) % num_banks_] : banks_[num_banks_];
      Bank& mid2_bank = rows >= 3 ? banks_[(k + 2) % num_banks_] : banks_[num_banks_];
      Bank& mid3_bank = rows >= 4 ? banks_[(k + 3) % num_banks_] : banks_[num_banks_];
      std::map<std::string, std::unique_ptr<DevTensor>> own;
      auto add_own = [&](const std::string& name, std::vector<int64_t> shape, ONNXTensorElementDataType type) {
        return NewDeviceTensor(own, name, std::move(shape), type);
      };
      auto add_view = [&](const std::string& name, void* ptr, std::vector<int64_t> shape,
                          ONNXTensorElementDataType type) {
        own[name] = MakeTensor(ptr, std::move(shape), type);
        return own[name].get();
      };
      for (const auto& name : in_names) {
        if (BindPendingStateUpdateInput(*d.binding, name, 0, 1, k, true)) continue;
        DevTensor* t = nullptr;
        switch (kinds[name]) {
          case Kind::kStore:
            t = max_batch_ == 1 ? store_[name].get()
                                : add_view("in." + name, store_[name]->ptr, store_slot_shape_[name], store_[name]->type);
            break;
          case Kind::kShared:
            t = max_batch_ == 1 ? shared_[name].get()
                                : add_view("in." + name, shared_[name]->ptr, shared_slot_shape_[name], shared_[name]->type);
            break;
          case Kind::kBank:
            t = max_batch_ == 1 ? in_bank.tensors[name].get()
                                : add_view("in." + name, in_bank.tensors[name]->ptr, bank_slot_shape_[name],
                                           in_bank.tensors[name]->type);
            break;
          case Kind::kFold:
            t = fold_tensors_.at(name).get();
            break;
          case Kind::kHeadIn: {
            const std::string tail = name.substr(std::string("head.past_key_values.0.").size());
            if (tail == "index_buffer" || tail == "index_lengths")
              t = head_banks_[k].tensors.at("past_key_values.0." + tail).get();
            else
              t = head_store_.at("past_key_values.0." + tail).get();
            break;
          }
          case Kind::kRow: {
            auto found = inputs_[rows - 1].tensors.find(name);
            if (found == inputs_[rows - 1].tensors.end())
              throw std::runtime_error("qwen4_graph: unsupported target input " + name);
            t = found->second.get();
            break;
          }
        }
        d.binding->BindInput(name.c_str(), *t->value);
      }
      for (const auto& name : out_names) {
        DevTensor* t = nullptr;
        auto state_for = [&](const std::string& tail, Bank& bank, const std::string& tag) -> DevTensor* {
          const std::string input_name = "past_key_values." + tail;
          auto it = kinds.find(input_name);
          if (it == kinds.end()) throw std::runtime_error("qwen4_graph: no input for output " + name);
          if (it->second == Kind::kStore) {
            return max_batch_ == 1 ? store_[input_name].get()
                                   : add_view(tag, store_[input_name]->ptr, store_slot_shape_[input_name],
                                              store_[input_name]->type);
          }
          if (it->second == Kind::kShared) {
            return max_batch_ == 1 ? shared_[input_name].get()
                                   : add_view(tag, shared_[input_name]->ptr, shared_slot_shape_[input_name],
                                              shared_[input_name]->type);
          }
          return max_batch_ == 1 ? bank.tensors[input_name].get()
                                 : add_view(tag, bank.tensors[input_name]->ptr, bank_slot_shape_[input_name],
                                            bank.tensors[input_name]->type);
        };
        auto head_state_for = [&](const std::string& tail, int bank_index) -> DevTensor* {
          if (tail == "index_buffer" || tail == "index_lengths")
            return head_banks_[bank_index % num_banks_].tensors.at("past_key_values.0." + tail).get();
          return head_store_.at("past_key_values.0." + tail).get();
        };
        if (fold_ && StartsWith(name, "head.present_mid.0."))
          t = head_state_for(name.substr(19), k + 1);
        else if (fold_ && StartsWith(name, "head.present_mid2.0."))
          t = head_state_for(name.substr(20), k + 2);
        else if (fold_ && StartsWith(name, "head.present_mid3.0."))
          t = head_state_for(name.substr(20), k + 3);
        else if (fold_ && StartsWith(name, "head.present_s1.0."))
          t = head_state_for(name.substr(18), k + rows);
        else if (fold_ && StartsWith(name, "head.present_s2.0."))
          t = head_state_for(name.substr(18), k + rows);
        else if (fold_ && StartsWith(name, "head.present.0."))
          t = head_state_for(name.substr(15), k + rows);
        else if (fold_ && name == "head.validation.aggregate")
          t = add_own(name, FixedShape(info.GetOutputShape(name)), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
        else if (fold_ && name == "head.next_token")
          t = add_own(name, {1, 1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        else if (fold_ && name == "fold.tail_done")
          t = add_own(name, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
        else if (fold_ && Qwen4FoldStateInput(name))
          t = fold_tensors_.at(Qwen4FoldStateInput(name)).get();  // updated state lands in the persistent control buffers
        else if (name == "present_position_ids")
          t = max_batch_ == 1 ? store_["past_position_ids"].get()
                              : add_view(name, store_["past_position_ids"]->ptr,
                                         store_slot_shape_["past_position_ids"], store_["past_position_ids"]->type);
        else if (StartsWith(name, "present_mid."))
          t = state_for(name.substr(12), mid1_bank, name);
        else if (StartsWith(name, "present_mid2."))
          t = state_for(name.substr(13), mid2_bank, name);
        else if (StartsWith(name, "present_mid3."))
          t = state_for(name.substr(13), mid3_bank, name);
        else if (StartsWith(name, "state_update."))
          t = max_batch_ == 1 ? &StateUpdateTensor(name, k)
                              : add_view(name, StateUpdateTensor(name, k).ptr, su_slot_shape_.at(name),
                                         StateUpdateTensor(name, k).type);
        else if (StartsWith(name, "present."))
          t = state_for(name.substr(8), out_bank, name);
        else if (name == "logits")
          t = add_own(name, {1, rows, vocab_}, dtype_logits);
        else if (name == hidden_name)
          t = add_own(name, {1, rows, hidden_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        else if (name == "validation.aggregate")
          t = add_own(name, {static_cast<int64_t>(status_count_)}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
        else if (name == "next_tokens")
          t = add_own(name, {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        else if (name == "aux_hidden_states") {
          t = add_view(name, d_dflash_step_aux_.data(), {1, rows, int64_t(dflash_width_)},
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
          d.auxiliary = t->ptr;
        } else
          throw std::runtime_error("qwen4_graph: unsupported target output " + name);
        d.binding->BindOutput(name.c_str(), *t->value);
      }
      d.logits = own["logits"]->ptr;
      d.hidden = own[hidden_name]->ptr;
      d.status = own["validation.aggregate"]->ptr;
      d.tokens = own["next_tokens"]->ptr;
      d.status_count = status_count_;
      for (auto& entry : own) output_tensors_.push_back(std::move(entry.second));
      d.run_options = OrtRunOptions::Create();
      const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, k);
      d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
      d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
  }

  // Every contiguous active-slot interval has fixed bindings; inactive prompts are never rows of a target Run.
  if (fold_ && max_batch_ > 1) {
    for (int B = 1; B <= max_batch_; ++B) {
      const int rows = BatchVerifyRows(B);
      RowInputs& in = B == 1 ? inputs_[rows - 1] : batch_inputs_[B - 1];
      if (B > 1) {
        auto set64 = [&](DevTensor* t, const std::vector<int64_t>& v) {
          plane_.Check(plane_.memcpy_h2d(t->ptr, v.data(), v.size() * 8, stream_), "batch input init");
        };
        auto set32 = [&](DevTensor* t, const std::vector<int32_t>& v) {
          plane_.Check(plane_.memcpy_h2d(t->ptr, v.data(), v.size() * 4, stream_), "batch input init");
        };
        std::vector<int64_t> ones(B * rows, 1), arange(B * rows);
        for (int r = 0; r < B * rows; ++r) arange[r] = r;
        std::vector<int32_t> cu_seq(B + 1), cap_cnt(B, tree_mode_ || deferred_state_updates_ ? rows : rows - 1);
        for (int b = 0; b <= B; ++b) cu_seq[b] = b * rows;

        in.input_ids = NewDeviceTensor(in.tensors, "input_ids", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
        set64(NewDeviceTensor(in.tensors, "attention_mask", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), ones);
        in.position_ids = NewDeviceTensor(in.tensors, "position_ids", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
        in.committed = NewDeviceTensor(in.tensors, "committed_length", {B}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)->ptr;
        if (tree_mode_) {  // one tensor behind the other, so that a step can write them together
          auto* layout = NewDeviceTensor(in.tensors, "row_layout", {3 * B + 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
          in.row_layout = layout->ptr;
          in.uploaded_layout = cu_seq;
          in.uploaded_layout.insert(in.uploaded_layout.end(), B, rows - 1);
          in.uploaded_layout.insert(in.uploaded_layout.end(), B, rows);
          set32(layout, in.uploaded_layout);
          const auto part = [&](const char* name, int first, int count) {
            in.tensors[name] = MakeTensor(in.row_layout + first * sizeof(int32_t), {count}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
          };
          part("cumulative_sequence_lengths", 0, B + 1);
          part("sequence_length_minus_one", B + 1, B);
          part("state_update_capture_count", 2 * B + 1, B);
        } else {
          set32(NewDeviceTensor(in.tensors, "sequence_length_minus_one", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
                {rows - 1});
          set32(NewDeviceTensor(in.tensors, "cumulative_sequence_lengths", {B + 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
                cu_seq);
        }
        if (!tree_mode_ && info.HasInput("state_update_capture_count"))
          set32(NewDeviceTensor(in.tensors, "state_update_capture_count", {B}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
                cap_cnt);
        if (tree_mode_) {
          auto* parents = NewDeviceTensor(in.tensors, kQwen4TreeParentIds, {B * rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
          in.tree_parents = parents->ptr;
          set32(parents, std::vector<int32_t>(B * rows, -2));
        }
        if (info.HasInput("logits_indices"))
          set64(NewDeviceTensor(in.tensors, "logits_indices", {B * rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), arange);
        if (info.HasInput("inputs_embeds")) {
          const int embed_width = model_.config_->model.decoder.hidden_size;
          in.inputs_embeds = NewDeviceTensor(in.tensors, "inputs_embeds", {B, rows, embed_width},
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)
                                 ->ptr;
        }
        in.ple = NewDeviceTensor(in.tensors, "ple_embeddings." + std::to_string(ple_layer_), {B, rows, ple_width_},
                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)
                     ->ptr;
      }

      for (int k = 0; k < num_banks_; ++k) {
        std::map<std::string, DevTensor*> common_outputs;
        for (int first_slot = 0; first_slot + B <= max_batch_; ++first_slot) {
          if (B == 1 && first_slot == 0) continue;
          Direction& d = batch_dirs_[first_slot][B - 1][k];
          d.binding = OrtIoBinding::Create(session);
          Bank& in_bank = banks_[k];
          Bank& out_bank = compact_state_updates_ ? banks_[k ^ 1] : banks_[(k + rows) % num_banks_];
          std::map<std::string, std::unique_ptr<DevTensor>> own;
          auto add_scratch = [&](const std::string& name, std::vector<int64_t> shape, ONNXTensorElementDataType type) {
            // Only fold-internal scratch may be shared across interval offsets.
            auto& shared_output = common_outputs[name];
            if (!shared_output) {
              shared_output = NewDeviceTensor(own, name, std::move(shape), type);
            } else {
              own[name] = MakeTensor(shared_output->ptr, std::move(shape), type);
            }
            return own.at(name).get();
          };
          auto add_view = [&](const std::string& name, void* ptr, std::vector<int64_t> shape,
                              ONNXTensorElementDataType type) {
            own[name] = MakeTensor(ptr, std::move(shape), type);
            return own[name].get();
          };
          const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
          for (const auto& name : in_names) {
            if (BindPendingStateUpdateInput(*d.binding, name, first_slot, B, k, true)) continue;
            DevTensor* t = nullptr;
            switch (kinds[name]) {
              case Kind::kStore:
                t = add_view("in." + name, store_[name]->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at(name),
                             with_batch(store_slot_shape_[name], B), store_[name]->type);
                break;
              case Kind::kShared:
                t = add_view("in." + name, shared_[name]->ptr + static_cast<size_t>(first_slot) * shared_slot_bytes_.at(name),
                             with_batch(shared_slot_shape_[name], B), shared_[name]->type);
                break;
              case Kind::kBank:
                t = add_view("in." + name, in_bank.tensors[name]->ptr + static_cast<size_t>(first_slot) * bank_slot_bytes_.at(name),
                             with_batch(bank_slot_shape_[name], B),
                             in_bank.tensors[name]->type);
                break;
              case Kind::kFold:
                // The slots lie kFoldCtlWords, kFoldCtxCommitWords and kFoldCtxAWords words apart whatever the verify width, as the
                // plane prepares them (QWEN4_PLANE_CTL_WORDS_PER_SLOT, QWEN4_PLANE_CTX_WORDS_PER_SLOT).
                if (name == kQwen4FoldCtl)
                  t = add_view(name, ctl_slot(first_slot), {B * kFoldCtlWords}, i64);
                else if (name == kQwen4FoldCtxCommit)
                  t = add_view(name, ctx_commit_slot(first_slot), {B * kFoldCtxCommitWords}, i64);
                else if (name == kQwen4FoldCtxA)  // the op derives the per-slot stride from the size: keep it equal to ctx_a_slot()
                  t = add_view(name, ctx_a_slot(first_slot), {B * kFoldCtxAWords}, i64);
                else
                  t = add_view(name, fold_ptrs_.data() + static_cast<size_t>(first_slot) * 2 * sizeof(int64_t), {2}, i64);
                break;
              case Kind::kRow: {
                auto found = in.tensors.find(name);
                if (found == in.tensors.end())
                  throw std::runtime_error("qwen4_graph: unsupported batch target input " + name);
                t = found->second.get();
                break;
              }
              default:
                throw std::runtime_error("qwen4_graph: unsupported batch target input kind " + name);
            }
            d.binding->BindInput(name.c_str(), *t->value);
          }
          const size_t qsa_layer_count = shared_.empty() ? 12 : shared_.size();
          const size_t batch_status_count = Qwen4BatchedTargetStatusCount(status_count_, qsa_layer_count, B);
          for (const auto& name : out_names) {
            DevTensor* t = nullptr;
            auto state_for = [&](const std::string& tail, Bank& bank, const std::string& tag) -> DevTensor* {
              const std::string input_name = "past_key_values." + tail;
              auto it = kinds.find(input_name);
              if (it == kinds.end()) throw std::runtime_error("qwen4_graph: no input for output " + name);
              if (it->second == Kind::kStore)
                return add_view(tag, store_[input_name]->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at(input_name),
                                with_batch(store_slot_shape_[input_name], B),
                                store_[input_name]->type);
              if (it->second == Kind::kShared)
                return add_view(tag, shared_[input_name]->ptr + static_cast<size_t>(first_slot) * shared_slot_bytes_.at(input_name),
                                with_batch(shared_slot_shape_[input_name], B),
                                shared_[input_name]->type);
              return add_view(tag, bank.tensors[input_name]->ptr + static_cast<size_t>(first_slot) * bank_slot_bytes_.at(input_name),
                              with_batch(bank_slot_shape_[input_name], B),
                              bank.tensors[input_name]->type);
            };
            if (name == "fold.tail_done")
              t = add_scratch(name, {B}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
            else if (name == kQwen4FoldCtlOut)
              t = add_view(name, ctl_slot(first_slot), {B * kFoldCtlWords}, i64);
            else if (name == kQwen4FoldCtxCommitOut)
              t = add_view(name, ctx_commit_slot(first_slot), {B * kFoldCtxCommitWords}, i64);
            else if (name == "present_position_ids")
              t = add_view(name, store_["past_position_ids"]->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at("past_position_ids"),
                           with_batch(store_slot_shape_["past_position_ids"], B), store_["past_position_ids"]->type);
            else if (StartsWith(name, "state_update."))
              t = add_view(name,
                           StateUpdateTensor(name, k).ptr + static_cast<size_t>(first_slot) * su_slot_bytes_.at(name),
                           with_batch(su_slot_shape_.at(name), B), StateUpdateTensor(name, k).type);
            else if (StartsWith(name, "present."))
              t = state_for(name.substr(8), out_bank, name);
            else if (name == "logits")
              t = add_scratch(name, {B, rows, vocab_}, dtype_logits);
            else if (name == hidden_name)
              t = add_scratch(name, {B, rows, hidden_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
            else if (name == "validation.aggregate")
              t = NewDeviceTensor(own, name, {static_cast<int64_t>(batch_status_count)}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
            else if (name == "next_tokens")
              t = add_scratch(name, {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
            else if (name == "aux_hidden_states") {
              t = add_view(name, d_dflash_step_aux_slot(first_slot), {B, rows, int64_t(dflash_width_)},
                           ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
              d.auxiliary = t->ptr;
            } else
              throw std::runtime_error("qwen4_graph: unsupported batch target output " + name);
            d.binding->BindOutput(name.c_str(), *t->value);
          }
          d.logits = own["logits"]->ptr;
          d.hidden = own[hidden_name]->ptr;
          d.status = own["validation.aggregate"]->ptr;
          d.tokens = own["next_tokens"]->ptr;
          d.status_count = batch_status_count;
          for (auto& entry : own) output_tensors_.push_back(std::move(entry.second));
          d.run_options = OrtRunOptions::Create();
          const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kTarget, rows, k, B, first_slot);
          d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
          d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
        }
      }
    }
    SyncStream();
  }
  past_pos_ = store_["past_position_ids"]->ptr;
  baseline_stage1_vmm_bytes_ = 0;
  for (const auto* map_ptr : {&store_, &shared_}) {
    for (const auto& [_, t] : *map_ptr) {
      if (t->vmm.valid()) baseline_stage1_vmm_bytes_ += t->vmm.mapped_bytes();
    }
  }
  baseline_stage0_vmm_bytes_ = 0;
  if (stage0_) {
    for (const auto* map_ptr : {&stage0_->store, &stage0_->shared}) {
      for (const auto& [_, t] : *map_ptr) {
        if (t->vmm.valid()) baseline_stage0_vmm_bytes_ += t->vmm.mapped_bytes();
      }
    }
  }
}

void Qwen4GraphEngine::BuildStage0Target() {
  if (!model_.session_target_stage0_) return;
  auto s0 = std::make_unique<Stage0TargetState>();
  s0->device_id = model_.stage0_device_id_;
  s0->stream = model_.stage0_stream_.get();
  s0->memory_info = model_.stage0_memory_info_.get();

  if (!plane_.SupportsMultiGpu()) {
    throw std::runtime_error("qwen4_graph: two-GPU execution requires plane multi-GPU event and peer-copy exports");
  }
  {
    ScopedPlaneDevice s1_guard{plane_, stage1_device_id_, "cudaSetDevice(stage1 event)"};
    s0->ev_inputs_ready = PlaneEvent{plane_, stage1_device_id_};
  }
  {
    ScopedPlaneDevice s0_guard{plane_, s0->device_id, "cudaSetDevice(stage0 event)"};
    s0->ev_stage0_done = PlaneEvent{plane_, s0->device_id};
  }

  auto make_s0_tensor = [&](void* ptr, std::vector<int64_t> shp, ONNXTensorElementDataType tp) {
    auto t = std::make_unique<DevTensor>();
    t->ptr = static_cast<uint8_t*>(ptr);
    t->shape = std::move(shp);
    t->type = tp;
    t->value = OrtValue::CreateTensor(*s0->memory_info, ptr, t->Bytes(), t->shape, tp);
    return t;
  };
  auto new_s0_tensor = [&](std::map<std::string, std::unique_ptr<DevTensor>>& owner, const std::string& name,
                           std::vector<int64_t> shp, ONNXTensorElementDataType tp) -> DevTensor* {
    const size_t bytes = Elements(shp) * Ort::SizeOf(tp);
    s0->owned.emplace_back(plane_, bytes, s0->stream, s0->device_id);
    owner[name] = make_s0_tensor(s0->owned.back().data(), std::move(shp), tp);
    return owner[name].get();
  };
  auto with_batch = [](std::vector<int64_t> shp, int batch) {
    if (!shp.empty()) shp[0] = batch;
    return shp;
  };

  OrtSession& s0_session = *model_.session_target_stage0_;
  const SessionInfo& s0_info = model_.stage0_session_info_;
  const auto s0_in_names = s0_session.GetInputNames();
  const auto s0_out_names = s0_session.GetOutputNames();

  std::vector<std::string> s0_bank_names;
  for (const auto& name : s0_in_names) {
    if (!StartsWith(name, "past_key_values.")) continue;
    // Stage 0 classifies and sizes its caches exactly like Stage 1, so a runtime-format side plane is an in-place store.
    const auto kind = ClassifyQwen4CacheState(name);
    const auto slot_shape = kind != Qwen4CacheStateKind::kBank
                                ? ResolveQwen4CacheSlotShape(name, s0_info.GetInputShape(name), capacity_)
                                : FixedShape(s0_info.GetInputShape(name));
    const auto dtype = s0_info.GetInputDataType(name);
    if (kind == Qwen4CacheStateKind::kStore) {
      s0->store_slot_shape[name] = slot_shape;
      s0->store_slot_bytes[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto batched_shape = with_batch(slot_shape, max_batch_);
      const size_t seq_ax = batched_shape.size() - 2;
      auto* tensor = NewVmmOrDeviceTensor(s0->store, name, std::move(batched_shape), dtype, seq_ax, 1,
                                          *s0->memory_info, s0->stream, s0->device_id, s0->owned);
      tensor->checkpoint_layout = {StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, 1, 0, true};
    } else if (kind == Qwen4CacheStateKind::kShared) {
      s0->shared_slot_shape[name] = slot_shape;
      s0->shared_slot_bytes[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto batched_shape = with_batch(slot_shape, max_batch_);
      const size_t seq_ax = batched_shape.size() - 2;
      auto* tensor = NewVmmOrDeviceTensor(s0->shared, name, std::move(batched_shape), dtype, seq_ax,
                                          static_cast<size_t>(kQwen4IndexKeyRatio), *s0->memory_info, s0->stream,
                                          s0->device_id, s0->owned);
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, kQwen4IndexKeyRatio, 1, true};
    } else {
      s0_bank_names.push_back(name);
    }
  }

  for (const auto& name : s0_out_names) {
    if (StartsWith(name, "state_update.")) {
      const auto su_shape = FixedShape(s0_info.GetOutputShape(name));
      const auto su_dtype = s0_info.GetOutputDataType(name);
      s0->su_slot_shape[name] = su_shape;
      s0->su_slot_bytes[name] = Elements(su_shape) * Ort::SizeOf(su_dtype);
      new_s0_tensor(s0->state_update_tensors, name, with_batch(su_shape, max_batch_), su_dtype);
    }
  }

  size_t s0_arena_bytes = 0;
  std::map<std::string, size_t> s0_offsets;
  for (const auto& name : s0_bank_names) {
    s0_arena_bytes = AlignUp(s0_arena_bytes, 256);
    s0_offsets[name] = s0_arena_bytes;
    const auto slot_shape = FixedShape(s0_info.GetInputShape(name));
    const auto dtype = s0_info.GetInputDataType(name);
    s0->bank_slot_shape[name] = slot_shape;
    s0->bank_slot_bytes[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
    s0_arena_bytes += static_cast<size_t>(max_batch_) * s0->bank_slot_bytes[name];
  }
  s0_arena_bytes = AlignUp(s0_arena_bytes, 256);
  const int alloc_banks = fold_ ? num_banks_ : (num_banks_ + 1);
  for (int b = 0; b < alloc_banks; ++b) {
    Bank& bank = s0->banks[b];
    bank.arena = PlaneBuffer(plane_, s0_arena_bytes, s0->stream, s0->device_id);
    for (const auto& name : s0_bank_names) {
      bank.tensors[name] = make_s0_tensor(bank.arena.data() + s0_offsets[name],
                                          with_batch(s0->bank_slot_shape[name], max_batch_),
                                          s0_info.GetInputDataType(name));
    }
  }

  if (compact_state_updates_ && !s0->state_update_tensors.empty()) {
    std::vector<std::string> su_names;
    su_names.reserve(s0->state_update_tensors.size());
    for (const auto& [su_name, _] : s0->state_update_tensors) su_names.push_back(su_name);
    RequireQwen4ReplayCoverage(s0_bank_names, su_names);
    for (int k = 0; k < 2; ++k) {
      const Bank& src_bank = s0->banks[k];
      const Bank& dst_bank = s0->banks[k ^ 1];
      for (int slot = 0; slot < max_batch_; ++slot) {
        std::vector<Qwen4StateReplayDesc> fast_descs;
        std::vector<Qwen4StateReplayDesc> generic_descs;
        for (const auto& [su_name, su_tensor] : s0->state_update_tensors) {
          const size_t dot1 = su_name.find('.');
          const size_t dot2 = su_name.find('.', dot1 + 1);
          const std::string lid_str = su_name.substr(dot1 + 1, dot2 - dot1 - 1);
          const std::string kind_str = su_name.substr(dot2 + 1);
          const size_t su_off = static_cast<size_t>(slot) * s0->su_slot_bytes.at(su_name);
          const auto source_tensor = [&](const std::string& n) -> const DevTensor& {
            return RequireQwen4ReplayTensor(src_bank.tensors, n, lid_str, "stage0 bank " + std::to_string(k));
          };
          const auto dest_tensor = [&](const std::string& n) -> const DevTensor& {
            return RequireQwen4ReplayTensor(dst_bank.tensors, n, lid_str, "stage0 bank " + std::to_string(k ^ 1));
          };
          const auto state_of = [&](const std::string& n, const DevTensor& t) {
            return ReplayTensorOf(n, s0->bank_slot_shape.at(n), t);
          };
          const auto update_of = [&] { return ReplayTensorOf(su_name, s0->su_slot_shape.at(su_name), *su_tensor); };
          if (kind_str == "recurrent_capsule") {
            const std::string state_name = "past_key_values." + lid_str + ".recurrent_state";
            const DevTensor& src_t = source_tensor(state_name);
            const DevTensor& dst_t = dest_tensor(state_name);
            const size_t st_off = static_cast<size_t>(slot) * s0->bank_slot_bytes.at(state_name);
            Qwen4ReplayRequest req;
            req.kind = Qwen4ReplayKind::kGatedDeltaNet;
            req.capacity = state_update_capacity_;
            req.state = state_of(state_name, src_t);
            req.update = update_of();
            const Qwen4ReplayGeometry geom = ValidateQwen4ReplayDescriptor(req);
            const uint64_t cap = static_cast<uint64_t>(state_update_capacity_);
            const float* capsule = reinterpret_cast<const float*>(su_tensor->ptr + su_off);
            const float* decay = capsule;
            const float* key = decay + cap * geom.channel_count;
            const float* delta = key + cap * geom.key_head_count * geom.key_width;
            Qwen4StateReplayDesc d{};
            d.source_state = src_t.ptr + st_off;
            d.destination_state = dst_t.ptr + st_off;
            d.decay = decay;
            d.key = key;
            d.delta = delta;
            d.channel_count = geom.channel_count;
            d.state_width = geom.state_width;
            d.key_width = geom.key_width;
            d.key_head_count = geom.key_head_count;
            d.capacity = static_cast<uint32_t>(state_update_capacity_);
            d.kept_count = 1;
            d.element_size = geom.element_size;
            d.kind = 2;
            fast_descs.push_back(d);
            s0->replay_fast_blocks = std::max(s0->replay_fast_blocks, geom.blocks);
          } else if (kind_str == "conv_value" || kind_str == "ple_conv_value") {
            const std::string state_tail = (kind_str == "ple_conv_value") ? "ple_conv_state" : "conv_state";
            const std::string state_name = "past_key_values." + lid_str + "." + state_tail;
            const DevTensor& src_t = source_tensor(state_name);
            const DevTensor& dst_t = dest_tensor(state_name);
            const size_t st_off = static_cast<size_t>(slot) * s0->bank_slot_bytes.at(state_name);
            Qwen4ReplayRequest req;
            req.kind = Qwen4ReplayKind::kConvolution;
            req.capacity = state_update_capacity_;
            req.state = state_of(state_name, src_t);
            req.update = update_of();
            generic_descs.push_back(MakeQwen4ConvReplayDescriptor(plane_, req, src_t.ptr + st_off,
                                                                  dst_t.ptr + st_off, su_tensor->ptr + su_off));
          } else if (kind_str == "indexer_value") {
            const std::string buf_name = "past_key_values." + lid_str + ".index_buffer";
            const std::string len_name = "past_key_values." + lid_str + ".index_lengths";
            const DevTensor& src_buf = source_tensor(buf_name);
            const DevTensor& dst_buf = dest_tensor(buf_name);
            const DevTensor& src_len = source_tensor(len_name);
            const DevTensor& dst_len = dest_tensor(len_name);
            const size_t buf_off = static_cast<size_t>(slot) * s0->bank_slot_bytes.at(buf_name);
            const size_t len_off = static_cast<size_t>(slot) * s0->bank_slot_bytes.at(len_name);
            Qwen4ReplayRequest req;
            req.kind = Qwen4ReplayKind::kIndexer;
            req.capacity = state_update_capacity_;
            req.state = state_of(buf_name, src_buf);
            req.update = update_of();
            req.lengths = state_of(len_name, src_len);
            req.compress_ratio = kQwen4IndexKeyRatio;
            const Qwen4ReplayGeometry geom = ValidateQwen4ReplayDescriptor(req);
            Qwen4StateReplayDesc d{};
            d.value = su_tensor->ptr + su_off;
            d.source_aux_state = src_buf.ptr + buf_off;
            d.destination_aux_state = dst_buf.ptr + buf_off;
            d.source_lengths = reinterpret_cast<const int32_t*>(src_len.ptr + len_off);
            d.destination_lengths = reinterpret_cast<int32_t*>(dst_len.ptr + len_off);
            d.state_width = geom.state_width;
            d.aux_capacity = geom.aux_capacity;
            d.capacity = static_cast<uint32_t>(state_update_capacity_);
            d.kept_count = 1;
            d.element_size = geom.element_size;
            d.compress_ratio = static_cast<uint32_t>(kQwen4IndexKeyRatio);
            d.kind = 4;
            generic_descs.push_back(d);
            if (k == 0) {
              s0->slot_index_lengths[slot].push_back(reinterpret_cast<int32_t*>(src_len.ptr + len_off));
              s0->slot_index_lengths[slot].push_back(reinterpret_cast<int32_t*>(dst_len.ptr + len_off));
            }
          }
        }
        s0->replay_fast_count = static_cast<int>(fast_descs.size());
        s0->replay_generic_count = static_cast<int>(generic_descs.size());
        std::vector<Qwen4StateReplayDesc> all_descs = std::move(fast_descs);
        all_descs.insert(all_descs.end(), generic_descs.begin(), generic_descs.end());
        const size_t desc_bytes = all_descs.size() * sizeof(Qwen4StateReplayDesc);
        if (desc_bytes > 0) {
          s0->slot_replay_descs_dev[k][slot] = PlaneBuffer(plane_, desc_bytes, s0->stream, s0->device_id);
          ScopedPlaneDevice dev_guard{plane_, s0->device_id, "cudaSetDevice(stage0 replay)"};
          plane_.Check(plane_.memcpy_h2d(s0->slot_replay_descs_dev[k][slot].data(), all_descs.data(), desc_bytes,
                                         s0->stream),
                       "stage0 replay descs");
          plane_.Check(plane_.stream_sync(s0->stream), "stage0 replay sync");
        }
      }
    }
  }

  // Allocate contiguous bridge arenas for decode row counts on Stage 0 (output) and Stage 1 (input).
  const int min_rows = fold_ ? verify_rows_ : 1;
  const int max_rows = fold_ ? verify_rows_ : 2;
  for (int rows = min_rows; rows <= max_rows; ++rows) {
    size_t br_bytes = 0;
    for (const auto& bspec : model_.bridge_specs_) {
      br_bytes = AlignUp(br_bytes, 256) + bspec.BytesFor(1, rows);
    }
    br_bytes = AlignUp(std::max<size_t>(br_bytes, 256), 256);
    s0->bridge_bytes[rows - 1] = br_bytes;
    s0->bridge_out_arena[rows - 1] = PlaneBuffer(plane_, br_bytes, s0->stream, s0->device_id);
    s0->bridge_in_arena[rows - 1] = PlaneBuffer(plane_, br_bytes, stream_, stage1_device_id_);
  }

  plane_.Check(plane_.stream_sync(s0->stream), "stage0 init sync");
  stage0_ = std::move(s0);
}

void Qwen4GraphEngine::BuildHead() {
  head_[0].rows = 1;
  head_[0].session = model_.session_head_s1_.get();
  head_[1].rows = 2;
  head_[1].session = model_.session_head_s2_.get();
  for (auto& h : head_) h.info.Add(*h.session);
  for (const HeadSession& h : head_)
    ValidateQwen4CacheShapes(CacheInputsOf(h.info, "past_key_values.", false), capacity_,
                             h.rows == 1 ? "head (S=1)" : "head (S=2)");
  BuildHeadState();

  for (HeadSession& h : head_) {
    const int rows = h.rows;
    OrtSession& session = *h.session;
    const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
    auto* tokens = NewDeviceTensor(h.tensors, "tokens", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    auto* positions = NewDeviceTensor(h.tensors, "positions", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    auto* hidden = NewDeviceTensor(h.tensors, "hidden", {1, rows, hidden_width_}, bf16);
    auto* committed = NewDeviceTensor(h.tensors, "committed", {rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    h.tokens = tokens->ptr;
    h.positions = positions->ptr;
    h.hidden = hidden->ptr;
    h.committed = committed->ptr;
    auto* logits = NewDeviceTensor(h.tensors, "logits", {1, 1, vocab_}, h.info.GetOutputDataType("logits"));
    auto* hidden_out = NewDeviceTensor(h.tensors, "hidden_states_out", {1, 1, hidden_width_}, bf16);
    auto* next_token = NewDeviceTensor(h.tensors, "next_token", {1, 1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
    h.status_count = static_cast<size_t>(h.info.GetOutputShape("validation.aggregate").at(0));
    auto* status = NewDeviceTensor(h.tensors, "validation.aggregate", {static_cast<int64_t>(h.status_count)},
                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    h.next_token = next_token->ptr;
    h.status = status->ptr;

    // Row views: rows==1 binds the whole buffers, rows==2 binds [1,1] slices named input_ids.0 / .1 ...
    std::map<std::string, std::unique_ptr<DevTensor>> views;
    if (rows == 1) {
      views["input_ids"] = MakeTensor(tokens->ptr, {1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      views["position_ids"] = MakeTensor(positions->ptr, {1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      views["hidden_states"] = MakeTensor(hidden->ptr, {1, 1, hidden_width_}, bf16);
      views["committed_length"] = MakeTensor(committed->ptr, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    } else {
      for (int r = 0; r < rows; ++r) {
        const std::string s = "." + std::to_string(r);
        views["input_ids" + s] = MakeTensor(tokens->ptr + 8 * r, {1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        views["position_ids" + s] = MakeTensor(positions->ptr + 8 * r, {1, 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        views["hidden_states" + s] =
            MakeTensor(hidden->ptr + static_cast<size_t>(r) * hidden_width_ * 2, {1, 1, hidden_width_}, bf16);
        views["committed_length" + s] = MakeTensor(committed->ptr + 4 * r, {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
      }
    }
    const auto in_names = session.GetInputNames();
    const auto out_names = session.GetOutputNames();
    for (int dir = 0; dir < 2; ++dir) {
      Direction& d = h.dirs[dir];
      d.binding = OrtIoBinding::Create(session);
      HeadBank& bank_in = head_banks_[dir];
      HeadBank& bank_out = head_banks_[1 - dir];
      for (const auto& name : in_names) {
        DevTensor* t = nullptr;
        if (views.count(name))
          t = views[name].get();
        else if (head_store_.count(name))
          t = head_store_[name].get();
        else if (bank_in.tensors.count(name))
          t = bank_in.tensors[name].get();
        else
          throw std::runtime_error("qwen4_graph: unsupported head input " + name);
        d.binding->BindInput(name.c_str(), *t->value);
      }
      for (const auto& name : out_names) {
        DevTensor* t = nullptr;
        const std::string in_name = "past_key_values." + name.substr(name.find('.') + 1);
        if (name == "logits")
          t = logits;
        else if (name == "hidden_states_out")
          t = hidden_out;
        else if (name == "next_token")
          t = next_token;
        else if (name == "validation.aggregate")
          t = status;
        else if (StartsWith(name, "present_mid."))
          t = head_store_.at(in_name).get();
        else if (StartsWith(name, "present.")) {
          if (head_store_.count(in_name))
            t = head_store_[in_name].get();
          else
            t = bank_out.tensors.at(in_name).get();
        } else
          throw std::runtime_error("qwen4_graph: unsupported head output " + name);
        d.binding->BindOutput(name.c_str(), *t->value);
      }
      d.run_options = OrtRunOptions::Create();
      const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kHead, rows, dir);
      d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
      d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
    for (auto& view : views) head_views_.push_back(std::move(view.second));
  }
  SyncStream();
}

// Head KV / compressed index keys in place, indexer small state in 2 ping-pong banks (S=1/S=2 head sessions) or in the 3-bank
// ring of the fold graph.
void Qwen4GraphEngine::BuildHeadState() {
  const SessionInfo& info = fold_ ? model_.session_info_ : head_[0].info;
  const std::string prefix = fold_ ? "head.past_key_values.0." : "past_key_values.0.";
  if (!model_.config_->model.dflash2.filename.empty() && !info.HasInput(prefix + "key")) return;
  for (const char* tail : {"key", "value", "index_key"}) {
    const std::string input_name = prefix + tail;
    NewDeviceTensor(head_store_, std::string("past_key_values.0.") + tail,
                    ResolveQwen4CacheSlotShape(input_name, info.GetInputShape(input_name), capacity_),
                    info.GetInputDataType(input_name));
  }
  for (const char* tail : {"key_side", "value_side"}) {
    const std::string input_name = prefix + tail;
    if (info.HasInput(input_name)) {
      NewDeviceTensor(head_store_, std::string("past_key_values.0.") + tail,
                      ResolveQwen4CacheSlotShape(input_name, info.GetInputShape(input_name), capacity_),
                      info.GetInputDataType(input_name));
    }
  }
  const int banks = fold_ ? kMaxBanks : 2;
  for (int b = 0; b < banks; ++b) {
    for (const char* tail : {"index_buffer", "index_lengths"})
      NewDeviceTensor(head_banks_[b].tensors, std::string("past_key_values.0.") + tail,
                      FixedShape(info.GetInputShape(prefix + tail)), info.GetInputDataType(prefix + tail));
  }
}

void Qwen4GraphEngine::ClearHead() {
  for (auto& entry : head_store_) plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear head");
  for (auto& bank : head_banks_)
    for (auto& entry : bank.tensors)
      plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear head bank");
  head_length_ = 0;
  head_turn_ = 0;
  head_cur_ = 0;
}

void Qwen4GraphEngine::MarkContextFailed() noexcept { model_.PoisonExecutionContext(); }

bool Qwen4GraphEngine::ContextIsHealthy() const noexcept { return model_.IsExecutionContextHealthy(); }

bool Qwen4PrefixCheckpointEligible(bool dflash, const std::optional<Qwen4DflashPromptFeatures::Chunk>& saved,
                                   size_t context_window) {
  return !dflash || (saved && (saved->position == 0 || (context_window != 0 && saved->rows >= context_window)));
}

bool ShouldCaptureQwen4Prefix(size_t remaining, size_t chunk_tokens, bool dflash,
                              const std::optional<Qwen4DflashPromptFeatures::Chunk>& saved, size_t context_window) {
  if (remaining == 0) return true;
  if (!dflash || chunk_tokens == 0 || !Qwen4PrefixCheckpointEligible(true, saved, context_window)) return false;
  size_t final_rows = remaining;
  while (final_rows > chunk_tokens) final_rows -= NextQwen4PromptRun(final_rows, chunk_tokens);
  if (context_window != 0 && final_rows >= context_window) return false;
  // Keep only the last eligible checkpoint when the final chunk cannot reconstruct the drafter.
  return remaining <= chunk_tokens || context_window == 0 || chunk_tokens < context_window;
}

struct Qwen4GraphEngine::PrefixState final : Qwen4PrefixState, StateCheckpointDescription::Snapshot {
  struct Stage0Range {
    std::string name;
    bool is_shared{false};
    size_t payload_offset{};
    size_t tensor_offset{};
    size_t bytes{};
  };
  std::vector<uint8_t> stage0_payload;
  std::vector<Stage0Range> stage0_ranges;
  std::vector<std::vector<uint8_t>> stage0_banks;

  bool IsResident() const override { return state == PrefixSnapshotCache::State::Resident; }
};

void Qwen4GraphEngine::DescribeState() {
  state_description_ = std::make_unique<StateCheckpointDescription>(this);
  if (fast_ && !fast_->unified) {
    state_description_->BindTensors(fast_->states, model_.p_device_);
  } else {
    for (const auto* tensors : {&store_, &shared_})
      for (const auto& [name, tensor] : *tensors)
        state_description_->BindBuffer(name, [value = tensor.get()] {
          return StateCheckpointDescription::Buffer{
              value->ptr, value->Bytes(), value->shape, value->type, value->checkpoint_layout};
        });
    for (size_t i = 0; i < std::size(banks_); ++i) {
      auto& arena = banks_[i].arena;
      state_description_->BindBuffer("bank." + std::to_string(i), [&arena] {
        return StateCheckpointDescription::Buffer{
            arena.data(), arena.size(), {static_cast<int64_t>(arena.size())}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8};
      });
    }
  }
  const auto whole = [&](const char* name, PlaneBuffer& buffer) {
    state_description_->BindBuffer(name, [&buffer] {
      return StateCheckpointDescription::Buffer{
          buffer.data(), buffer.size(), {static_cast<int64_t>(buffer.size())}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8};
    });
  };
  whole("ctx_commit", ctx_commit_);
  whole("last_hidden", d_last_hidden_);
  if (keep_hidden_ && !dflash_)
    state_description_->BindBuffer("prompt_features", [this] {
      return StateCheckpointDescription::Buffer{
          d_prompt_hidden_.data(), d_prompt_hidden_.size(), {static_cast<int64_t>(d_prompt_hidden_.size() / (2 * hidden_width_)), hidden_width_}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, {StateCheckpointLayout::Kind::Sequence, 0}};
    });
  if (dflash_) {
    state_description_->BindBuffer("draft_features", [this] {
      const auto saved = slot_dflash_prompt_[0].SavedChunk();
      return StateCheckpointDescription::Buffer{
          d_dflash_prompt_.data(), d_dflash_prompt_.size(), {static_cast<int64_t>(d_dflash_prompt_.size() / (2 * dflash_width_)), static_cast<int64_t>(dflash_width_)}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, {StateCheckpointLayout::Kind::Sequence, 0}, 0, saved ? saved->rows : 0};
    });
    state_description_->BindValue<std::optional<Qwen4DflashPromptFeatures::Chunk>>(
        [this] { return slot_dflash_prompt_[0].SavedChunk(); },
        [this](const auto& chunk) {
          if (chunk) slot_dflash_prompt_[0].ChunkDone(*chunk, true, ledger_.Length());
        });
  }
  state_description_->BindValue(ledger_);
  state_description_->BindValue(bank_phase_);
  state_description_->BindValue(pending_);
  if (fast_) state_description_->BindValue(fast_->dense_length);
}

bool Qwen4GraphEngine::PrefixCachingEnabled() const {
  // The tap history of a DSpine2 drafter is not part of a snapshot.
  return !kv_streaming_ && !model_.cptc_kv_cache_ && max_batch_ == 1 && model_.prefix_snapshot_cache_ != nullptr &&
         !dspine2_;
}

bool Qwen4GraphEngine::ShouldCapturePrefix(size_t remaining) const {
  return ShouldCaptureQwen4Prefix(remaining, PrefillChunkTokens(), dflash_ != nullptr,
                                  dflash_ ? slot_dflash_prompt_[0].SavedChunk() : std::nullopt,
                                  dflash_ ? dflash_->ContextWindow() : 0);
}

std::shared_ptr<const Qwen4PrefixState> Qwen4GraphEngine::CapturePrefix() {
  if (!PrefixCachingEnabled() || decode_started_ || inflight_ || ledger_.Length() == 0) return nullptr;
  const auto saved = dflash_ ? slot_dflash_prompt_[0].SavedChunk() : std::nullopt;
  // Rebuild the drafter from this chunk, never from speculative state left by an earlier owner.
  if (!Qwen4PrefixCheckpointEligible(dflash_ != nullptr, saved, dflash_ ? dflash_->ContextWindow() : 0)) {
    return nullptr;
  }
  auto snapshot = std::make_shared<PrefixState>();
  auto& cache = *model_.prefix_snapshot_cache_;
  if (stage0_ && stage0_->stream) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 capture sync)"};
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 before capture");
  }
  SyncStream();
  model_.memory_budget_.RefreshForCapture();
  try {
    if (!state_description_->Capture(snapshot, cache, model_.p_device_, ledger_.Length(), "qwen4")) return nullptr;
    if (stage0_) {
      ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 capture)"};
      size_t total_payload = 0;
      auto plan_map = [&](const std::map<std::string, std::unique_ptr<DevTensor>>& m, bool is_shared) {
        for (const auto& [name, tensor] : m) {
          const auto ranges = tensor->checkpoint_layout.Ranges(
              tensor->shape, Ort::SizeOf(tensor->type), tensor->Bytes(), ledger_.Length());
          for (const auto& r : ranges) {
            if (r.bytes == 0) continue;
            snapshot->stage0_ranges.push_back({name, is_shared, total_payload, r.tensor_offset, r.bytes});
            total_payload += r.bytes;
          }
        }
      };
      plan_map(stage0_->store, /*is_shared=*/false);
      plan_map(stage0_->shared, /*is_shared=*/true);
      snapshot->stage0_payload.resize(total_payload);
      for (const auto& r : snapshot->stage0_ranges) {
        const DevTensor& t = *(r.is_shared ? stage0_->shared.at(r.name) : stage0_->store.at(r.name));
        plane_.Check(plane_.memcpy_d2h(snapshot->stage0_payload.data() + r.payload_offset,
                                       t.ptr + r.tensor_offset, r.bytes, stage0_->stream),
                     "capture stage0 state range");
      }
      snapshot->stage0_banks.resize(std::size(stage0_->banks));
      for (size_t b = 0; b < std::size(stage0_->banks); ++b) {
        const auto& arena = stage0_->banks[b].arena;
        if (arena.size() == 0 || !arena.data()) continue;
        snapshot->stage0_banks[b].resize(arena.size());
        plane_.Check(plane_.memcpy_d2h(snapshot->stage0_banks[b].data(), arena.data(), arena.size(), stage0_->stream),
                     "capture stage0 bank");
      }
      plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 capture");
    }
  } catch (const std::system_error&) {
    cache.Discard(*snapshot);
    return nullptr;
  } catch (...) {
    cache.Discard(*snapshot);
    throw;
  }
  return snapshot;
}

void Qwen4GraphEngine::RestorePrefix(const Qwen4PrefixState& state, std::span<const int32_t> tokens) {
  const auto& snapshot = dynamic_cast<const PrefixState&>(state);
  if (snapshot.owner != this || !snapshot.IsResident() || tokens.size() != snapshot.length ||
      decode_started_ || ledger_.Length() != 0)
    throw std::logic_error("Invalid Qwen prefix restoration.");
  EnsureStoreKvCapacity(tokens.size() + static_cast<size_t>(verify_rows_) + 16);
  EnsureKvPhysicalCapacity(snapshot.length + static_cast<size_t>(verify_rows_ + 8));
  state_description_->Restore(snapshot, model_.p_device_);
  if (stage0_) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 restore)"};
    for (const auto& r : snapshot.stage0_ranges) {
      DevTensor& t = *(r.is_shared ? stage0_->shared.at(r.name) : stage0_->store.at(r.name));
      plane_.Check(plane_.memcpy_h2d(t.ptr + r.tensor_offset,
                                     snapshot.stage0_payload.data() + r.payload_offset, r.bytes, stage0_->stream),
                   "restore stage0 state range");
    }
    for (size_t b = 0; b < snapshot.stage0_banks.size() && b < std::size(stage0_->banks); ++b) {
      auto& arena = stage0_->banks[b].arena;
      if (!snapshot.stage0_banks[b].empty() && arena.data()) {
        plane_.Check(plane_.memcpy_h2d(arena.data(), snapshot.stage0_banks[b].data(),
                                       snapshot.stage0_banks[b].size(), stage0_->stream),
                     "restore stage0 bank");
      }
    }
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 restore");
  }
  prompt_tokens_.assign(tokens.begin(), tokens.end());
  std::vector<int64_t> ids(tokens.begin(), tokens.end());
  plane_.Check(plane_.memcpy_h2d(d_tokens_.data(), ids.data(), ids.size() * sizeof(int64_t), stream_), "restore prompt ids");
  if (suffix_lookup_mode_ > 0) suffix_drafter_.AppendSpan(tokens);
  slot_ledgers_[0] = ledger_;
  slot_pending_[0] = pending_;
  SyncStream();
  model_.prefix_snapshot_cache_->Touch(snapshot);
}

void Qwen4GraphEngine::Reset() {
  SyncStream();
  drafted_ahead_ = false;
  host_state_ahead_ = false;
  host_chain_inflight_ = false;
  tree_inflight_ = false;
  tree_path_.clear();
  dspine2_deferred_updates_ = 0;
  tree_token_budget_ = kMaxVerifyRows;
  if (tree_profile_ && tree_steps_ > 0) {
    const double steps = static_cast<double>(tree_steps_);
    std::cerr << "qwen4_graph tree profile: " << tree_steps_ << " steps, AL "
              << 1.0 + static_cast<double>(tree_accepted_) / steps << ", rows "
              << static_cast<double>(tree_rows_) / steps << ", ms/step draft "
              << 1e3 * tree_seconds_[0] / steps << " enqueue " << 1e3 * tree_seconds_[1] / steps << " wait "
              << 1e3 * tree_seconds_[2] / steps << " commit " << 1e3 * tree_seconds_[3] / steps << " (draft: propose "
              << 1e3 * tree_seconds_[4] / steps << " build " << 1e3 * tree_seconds_[5] / steps << ")" << std::endl;
    tree_steps_ = tree_accepted_ = tree_rows_ = 0;
    for (double& seconds : tree_seconds_) seconds = 0.0;
  }
  pending_prefill_ple_tokens_.clear();
  if (dflash_) dflash_->ReleaseAll();
  if (dspine2_) dspine2_->Reset();
  for (auto& features : slot_dflash_prompt_) features.Reset();
  for (auto& bank : banks_)
    if (bank.arena.data()) plane_.Check(plane_.device_memset(bank.arena.data(), 0, bank.arena.size(), stream_), "clear bank");
  const size_t dirty_kv = max_dirty_kv_positions_;
  const size_t dirty_idx = (dirty_kv > 0) ? ((dirty_kv / 4) + 8) : 0;
  for (auto& entry : store_) {
    if (auto hit = store_host_.find(entry.first); hit != store_host_.end() && hit->second.host_ptr) {
      if (dirty_kv == 0) continue;
      const auto& sh = entry.second->shape;
      if (sh.size() == 4 && sh[0] > 0 && sh[1] > 0 && sh[2] > 0 && sh[3] > 0) {
        const size_t elem_bytes = Ort::SizeOf(entry.second->type);
        const size_t clear_rows = std::min<size_t>(dirty_kv + 8, static_cast<size_t>(sh[2]));
        const size_t row_bytes = static_cast<size_t>(sh[3]) * elem_bytes;
        const size_t plane_stride = static_cast<size_t>(sh[2]) * row_bytes;
        const size_t num_planes = static_cast<size_t>(sh[0]) * static_cast<size_t>(sh[1]);
        uint8_t* base = static_cast<uint8_t*>(hit->second.host_ptr);
        for (size_t p = 0; p < num_planes; ++p) {
          std::memset(base + p * plane_stride, 0, clear_rows * row_bytes);
        }
      } else {
        std::memset(hit->second.host_ptr, 0, entry.second->Bytes());
      }
    } else if (auto eit = elastic_store_kv_.find(entry.first); eit != elastic_store_kv_.end()) {
      eit->second.ClearPositions(dirty_kv, stream_);
    } else {
      ClearTensorData(*entry.second, dirty_kv, stream_);
    }
  }
  max_dirty_kv_positions_ = 0;
  for (auto& entry : shared_) {
    if (auto it = elastic_shared_index_.find(entry.first); it != elastic_shared_index_.end()) {
      it->second.ClearPositions(dirty_idx, stream_);
    } else {
      ClearTensorData(*entry.second, dirty_kv, stream_);
    }
  }
  if (stage0_) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 reset)"};
    for (auto& bank : stage0_->banks) {
      if (bank.arena.data()) {
        plane_.Check(plane_.device_memset(bank.arena.data(), 0, bank.arena.size(), stage0_->stream),
                     "clear stage0 bank");
      }
    }
    for (auto& entry : stage0_->store) {
      ClearTensorData(*entry.second, dirty_kv, stage0_->stream);
    }
    for (auto& entry : stage0_->shared) {
      ClearTensorData(*entry.second, dirty_kv, stage0_->stream);
    }
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 reset");
  }
  plane_.Check(plane_.device_memset(ctl_.data(), 0, ctl_.size(), stream_), "clear ctl");
  SetPendingStateUpdates(-1);
  for (int s = 0; s < max_batch_; ++s) SetSlotPendingStateUpdates(s, -1);
  std::memset(result_host_, 0, static_cast<size_t>(max_batch_) * kRing * 8 * sizeof(int64_t));
  stage_host_[0] = stage_host_[1] = ple_->params.eos;
  for (int s = 0; s < max_batch_; ++s) {
    plane_.Check(plane_.memcpy_h2d(ctx_commit_slot(s), stage_host_, 16, stream_), "ctx init");
  }
  if (mtp_enabled_) ClearHead();
  SyncStream();
  FastReset();
  run_hints_.BeginAllTurns();
  seq_ = 0;
  bank_phase_ = 0;
  ledger_.Reset();
  for (int s = 0; s < max_batch_; ++s) {
    if (static_cast<size_t>(s) < slot_ledgers_.size()) slot_ledgers_[s].Reset();
    slot_seq_[s] = 0;
    slot_pending_[s] = -1;
    slot_deferred_aux_rows_[s] = 0;
    slot_deferred_aux_pos_[s] = 0;
    slot_decode_started_[s] = false;
    slot_muted_[s] = false;
    slot_draft_shared_[s] = false;
    slot_target_group_[s] = 0;
    slot_inflight_dirs_[s] = nullptr;
    token_samplers_[s] = {};
    sampled_draft_callbacks_[s] = {};
    ClearSampledDraftState(s);
    sampled_inflight_[s] = false;
    sampling_logits_[s].clear();
  }
  inflight_ = false;
  // A cycle that never reached WaitCycleSlot can leave its chosen row count in the word the verify kernels read; clear
  // it before the next request.
  ClearActiveVerifyRowsAsync();
  if (active_rows_floor_ > 0 && active_rows_margin_ > 0) {
    active_verify_rows_ = verify_rows_;
  }
  decode_started_ = false;
  pending_ = -1;
  Qwen4ForgetPromptTokens(prompt_tokens_);
  suffix_drafter_.Reset();
  last_hidden_ptr_ = nullptr;
  ShrinkStoreKvCapacityToFloor();
  ReleaseIdleKvPages();
}

void Qwen4GraphEngine::ResetSlot(size_t slot_idx) {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen4_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    Reset();
    return;
  }
  const int s = static_cast<int>(slot_idx);
  SyncStream();
  pending_prefill_ple_tokens_.clear();
  if (dflash_) dflash_->Release(SlotRequestKey(s));
  const int alloc_banks = fold_ ? num_banks_ : (num_banks_ + 1);
  for (int b = 0; b < alloc_banks; ++b) {
    for (const auto& [name, t] : banks_[b].tensors) {
      const size_t sb = bank_slot_bytes_.at(name);
      plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stream_), "clear slot bank");
    }
  }
  for (const auto& [name, t] : store_) {
    if (auto it = elastic_store_kv_.find(name); it != elastic_store_kv_.end()) {
      it->second.ClearPlanePositions(static_cast<size_t>(s) * elastic_store_heads_per_slot_,
                                     elastic_store_heads_per_slot_, max_dirty_kv_positions_, stream_);
    } else {
      const size_t sb = store_slot_bytes_.at(name);
      ClearSlotTensorData(*t, static_cast<size_t>(s), sb, max_dirty_kv_positions_, stream_);
    }
  }
  for (const auto& [name, t] : shared_) {
    if (auto it = elastic_shared_index_.find(name); it != elastic_shared_index_.end()) {
      const size_t dirty_idx = (max_dirty_kv_positions_ > 0) ? ((max_dirty_kv_positions_ / 4) + 8) : 0;
      it->second.ClearPlanePositions(static_cast<size_t>(s), 1, dirty_idx, stream_);
    } else {
      const size_t sb = shared_slot_bytes_.at(name);
      ClearSlotTensorData(*t, static_cast<size_t>(s), sb, max_dirty_kv_positions_, stream_);
    }
  }
  if (stage0_) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 slot reset)"};
    for (int b = 0; b < alloc_banks; ++b) {
      for (const auto& [name, t] : stage0_->banks[b].tensors) {
        const size_t sb = stage0_->bank_slot_bytes.at(name);
        plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stage0_->stream),
                     "clear stage0 slot bank");
      }
    }
    for (const auto& [name, t] : stage0_->store) {
      const size_t sb = stage0_->store_slot_bytes.at(name);
      ClearSlotTensorData(*t, static_cast<size_t>(s), sb, max_dirty_kv_positions_, stage0_->stream);
    }
    for (const auto& [name, t] : stage0_->shared) {
      const size_t sb = stage0_->shared_slot_bytes.at(name);
      ClearSlotTensorData(*t, static_cast<size_t>(s), sb, max_dirty_kv_positions_, stage0_->stream);
    }
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 slot reset");
  }
  plane_.Check(plane_.device_memset(ctl_slot(s), 0, kCtlWordsPerSlot * sizeof(int64_t), stream_), "clear slot ctl");
  std::memset(result_ring_slot(s), 0, kRing * 8 * sizeof(int64_t));
  stage_host_[0] = stage_host_[1] = ple_->params.eos;
  plane_.Check(plane_.memcpy_h2d(ctx_commit_slot(s), stage_host_, 16, stream_), "slot ctx init");
  SetSlotPendingStateUpdates(s, -1);
  const int64_t muted_val = 1;
  WriteCtlSlot(s, 3, {&muted_val, 1});
  SyncStream();
  run_hints_.BeginTurn(slot_idx);
  slot_ledgers_[s].Reset();
  slot_seq_[s] = 0;
  slot_pending_[s] = -1;
  slot_dflash_prompt_[s].Reset();
  slot_deferred_aux_rows_[s] = 0;
  slot_deferred_aux_pos_[s] = 0;
  slot_decode_started_[s] = false;
  slot_muted_[s] = true;
  slot_draft_shared_[s] = false;
  slot_target_group_[s] = 0;
  slot_inflight_dirs_[s] = nullptr;
  token_samplers_[s] = {};
  sampled_draft_callbacks_[s] = {};
  ClearSampledDraftState(s);
  sampled_inflight_[s] = false;
  sampling_logits_[s].clear();
  if (s == 0) {
    seq_ = 0;
    ledger_.Reset();
    pending_ = -1;
    Qwen4ForgetPromptTokens(prompt_tokens_);
    decode_started_ = false;
  }
  ReleaseIdleKvPages();
}

void Qwen4GraphEngine::PrepRow(int rows, int row, const void* tok, const void* pos, int add, const void* ctx_in,
                               void* ctx_out) {
  const RowInputs& in = inputs_[rows - 1];
  plane_.Check(plane_.prep(stream_, params_dev_.data(), tok, pos, add, ctx_in, ctx_out, in.input_ids + 8 * row,
                           in.position_ids + 8 * row, row == 0 ? in.committed : scratch_i32_.data(), past_pos_,
                           in.ple + 2 * static_cast<size_t>(ple_width_) * row, ctl_.data()),
               "prep");
  if (row + 1 == rows && in.inputs_embeds) {
    plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, rows);
  }
}

// The fold rows of the first `batch` request slots in one call of the plane's batched prep.
Qwen4GraphEngine::Direction& Qwen4GraphEngine::BatchDirection(int first_slot, int batch, int phase) {
  return first_slot == 0 && batch == 1 ? dirs_[verify_rows_ - 1][phase]
                                       : batch_dirs_[first_slot][batch - 1][phase];
}

void Qwen4GraphEngine::PrepBatch(int batch, int first_slot) {
  const int rows = BatchVerifyRows(batch);
  const RowInputs& in = (batch == 1) ? inputs_[rows - 1] : batch_inputs_[batch - 1];
  plane_.PrepBatched(stream_, params_dev_.data(), rows, batch, ctx_commit_slot(first_slot), ctx_a_slot(first_slot),
                     in.input_ids, in.position_ids, in.committed, past_pos_slot(first_slot), in.ple, ctl_slot(first_slot));
  if (in.inputs_embeds) {
    plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, batch * rows);
  }
}

int Qwen4GraphEngine::BatchVerifyRows(int batch) const {
  if (!tree_mode_ || batch <= 1) return verify_rows_;
  return std::clamp(model_.config_->model.qwen4_graph.tree_batch_rows / batch, 2, verify_rows_);
}

void Qwen4GraphEngine::RunTarget(int rows, int phase, const Qwen4PromptRunHints* prompt) {
  active_target_rows_ = rows;
  active_target_phase_ = phase % num_banks_;
  Direction& d = dirs_[rows - 1][active_target_phase_];
  RunTarget(d, prompt);
}

void Qwen4GraphEngine::RunTarget(Direction& direction, const Qwen4PromptRunHints* prompt,
                                 Qwen4SlotMask participants) {
  std::unique_ptr<OrtRunOptions> handoff_options;
  if (prompt && prompt->handoff_done) {
    // The step-prefill path uses decode bindings, but CUDA graph replay skips ORT's run-config processing.
    handoff_options = OrtRunOptions::Create();
    handoff_options->AddConfigEntry("gpu_graph_id", "-1");
    handoff_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  if (stage0_) {
    const int r_idx = std::clamp(active_target_rows_ > 0 ? active_target_rows_ - 1 : verify_rows_ - 1,
                                 0, kMaxVerifyRows - 1);
    const int p_idx = active_target_phase_ % num_banks_;
    Direction& s0_dir = stage0_->dirs[r_idx][p_idx];
    // 1. Mark the prepared Stage 1 row inputs ready, then pull them to Stage 0 on the Stage 0 stream.
    plane_.Check(plane_.event_record(stage0_->ev_inputs_ready, stream_), "record ev_inputs_ready");

    // 2. On Stage 0 GPU stream: wait for row inputs, run Stage 0 session, peer-copy bridge tensors -> Stage 1, record event.
    {
      ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 RunTarget)"};
      plane_.Check(plane_.stream_wait_event(stage0_->stream, stage0_->ev_inputs_ready), "stage0 wait inputs");
      plane_.Check(plane_.memcpy_peer(stage0_->row_dyn_arena[r_idx].data(), stage0_->device_id,
                                      stage1_row_dyn_arena_[r_idx].data(), stage1_device_id_,
                                      stage0_->row_dyn_bytes[r_idx], stage0_->stream),
                   "peer copy row inputs -> stage0");
      // Host fence: the Stage 0 Run must not start before its inputs have landed. Device-side ordering alone was
      // observed to race on split pipelines (nondeterministic Stage 0 output on a non-P2P pair).
      plane_.Check(plane_.stream_sync(stage0_->stream), "stage0 inputs landed");
      OrtRunOptions* s0_options = handoff_options ? handoff_options.get() : SelectQwen4TargetRunOptions(
          run_hints_, s0_dir.run_options.get(), offload_warmup_run_options_.get(), s0_dir.warmup_captured);
      RunSession(*model_.session_target_stage0_, s0_options, *s0_dir.binding, prompt, participants);
      plane_.Check(plane_.memcpy_peer(stage0_->bridge_in_arena[r_idx].data(), stage1_device_id_,
                                      stage0_->bridge_out_arena[r_idx].data(), stage0_->device_id,
                                      stage0_->bridge_bytes[r_idx], stage0_->stream),
                   "peer copy bridge stage0 -> stage1");
      plane_.Check(plane_.event_record(stage0_->ev_stage0_done, stage0_->stream), "record ev_stage0_done");
    }

    // 3. Stage 1 GPU waits on Stage 0 bridge event before launching Stage 1 session.
    plane_.Check(plane_.stream_wait_event(stream_, stage0_->ev_stage0_done), "stage1 wait stage0");
  }
  OrtRunOptions* options = TakeReleaseRunOptions();
  if (!options) {
    options = handoff_options ? handoff_options.get() : SelectQwen4TargetRunOptions(
        run_hints_, direction.run_options.get(), offload_warmup_run_options_.get(), direction.warmup_captured);
  }
  RunSession(*model_.session_target_, options, *direction.binding, prompt, participants);
}

void Qwen4GraphEngine::RunSession(OrtSession& session, OrtRunOptions* run_options, const OrtIoBinding& binding,
                                  const Qwen4PromptRunHints* prompt, Qwen4SlotMask participants) {
  if (run_options != nullptr) run_hints_.ApplyRunConfigEntries(*run_options, prompt);
  RunWithQwen4OrtHints(run_hints_, prompt, [&] { session.Run(run_options, binding); }, participants);
}

void Qwen4GraphEngine::ExpectPrefillTokensSlot(size_t slot, size_t total_tokens) {
  if (slot >= static_cast<size_t>(max_batch_)) throw std::out_of_range("qwen4_graph: slot index out of range");
  run_hints_.ExpectPrefillTokens(slot, total_tokens);
}

void Qwen4GraphEngine::ReplayStateUpdates(int src_bank, size_t kept_count) {
  ReplayStateUpdatesSlot(src_bank, 0, kept_count);
}

void Qwen4GraphEngine::ReplayStateUpdatesSlot(int src_bank, int slot, size_t kept_count) {
  if (!compact_state_updates_ || kept_count >= static_cast<size_t>(verify_rows_)) return;
  const int b = src_bank % 2;
  if (stage0_ && (stage0_->replay_fast_count > 0 || stage0_->replay_generic_count > 0)) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 replay)"};
    plane_.Check(plane_.replay_state_updates(stage0_->stream, stage0_->slot_replay_descs_dev[b][slot].data(),
                                             stage0_->replay_fast_count, stage0_->replay_generic_count,
                                             stage0_->replay_fast_blocks, static_cast<int>(kept_count)),
                 "replay stage0 compact state updates");
  }
  plane_.Check(plane_.replay_state_updates(stream_, slot_replay_descs_dev_[b][slot].data(), replay_fast_count_,
                                           replay_generic_count_, replay_fast_blocks_, static_cast<int>(kept_count)),
               "replay compact state updates");
}

DevTensor& Qwen4GraphEngine::StateUpdateTensor(const std::string& name, int bank) const {
  if (bank % 2 == 1) {
    if (const auto found = state_update_alternate_tensors_.find(name); found != state_update_alternate_tensors_.end())
      return *found->second;
  }
  return *state_update_tensors_.at(name);
}

bool Qwen4GraphEngine::BindPendingStateUpdateInput(OrtIoBinding& binding, const std::string& name, int first_slot,
                                                   int batch, int bank, bool may_defer) {
  if (!StartsWith(name, "pending_state_update")) return false;
  auto view = [&](uint8_t* ptr, std::vector<int64_t> shape, ONNXTensorElementDataType type) {
    binding.BindInput(name.c_str(), *MakeTensor(ptr, std::move(shape), type)->value);
  };
  if (name == kQwen4PendingStateUpdateCount) {
    const size_t word = may_defer && (max_batch_ == 1 || DefersTreeSlots())
                            ? static_cast<size_t>(first_slot)
                            : static_cast<size_t>(max_batch_ + kMaxVerifyRows + 2);
    view(pending_counts_.data() + word * sizeof(int32_t), {batch}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
    return true;
  }
  const std::string update = name.substr(std::string("pending_").size());
  if (!state_update_alternate_tensors_.count(update))
    throw std::runtime_error("qwen4_graph: the target input " + name + " has no output " + update);
  const DevTensor& pending = StateUpdateTensor(update, bank ^ 1);
  std::vector<int64_t> shape = su_slot_shape_.at(update);
  shape[0] = batch;
  view(pending.ptr + static_cast<size_t>(first_slot) * su_slot_bytes_.at(update), std::move(shape), pending.type);
  return true;
}

void Qwen4GraphEngine::SetPendingStateUpdates(int count) {
  if (!deferred_state_updates_ || max_batch_ != 1) return;
  deferral_active_ = count >= 0;
  if (plane_.store_int32) {
    plane_.Check(plane_.store_int32(stream_, pending_counts_.data(), count), "set pending state updates");
    return;
  }
  plane_.Check(plane_.memcpy_d2d(pending_counts_.data(), pending_counts_.data() + (2 + count) * sizeof(int32_t),
                                 sizeof(int32_t), stream_),
               "set pending state updates");
}

void Qwen4GraphEngine::SetSlotPendingStateUpdates(int slot, int count) {
  if (!DefersTreeSlots()) return;
  auto* const word = reinterpret_cast<int32_t*>(pending_counts_.data()) + slot;
  if (plane_.store_int32) {
    plane_.Check(plane_.store_int32(stream_, word, count), "set the pending state updates of a slot");
    return;
  }
  const auto* const counts = reinterpret_cast<const int32_t*>(pending_counts_.data()) + max_batch_ + 1;
  plane_.Check(plane_.memcpy_d2d(word, counts + count, sizeof(int32_t), stream_), "set the pending state updates of a slot");
}

void Qwen4GraphEngine::CommitStateUpdates(int src_bank, size_t kept_count, bool host_rows_follow) {
  if (!compact_state_updates_) return;
  dspine2_deferred_updates_ = deferral_active_ ? static_cast<int>(kept_count) : 0;
  if (deferral_active_) {
    const int generic_count = replay_generic_count_ - replay_deferred_generic_count_;
    if (kept_count < static_cast<size_t>(verify_rows_) && generic_count > 0) {
      const uint8_t* descs = slot_replay_descs_dev_[src_bank % 2][0].data();
      plane_.Check(plane_.replay_state_updates(stream_, descs + replay_fast_count_ * sizeof(Qwen4StateReplayDesc), 0,
                                               generic_count, 1, static_cast<int>(kept_count)),
                   "replay compact state updates");
    }
    if (host_rows_follow) {
      host_pending_updates_ = static_cast<int>(kept_count);
      host_state_ahead_ = true;
    } else {
      SetPendingStateUpdates(static_cast<int>(kept_count));
    }
    return;
  }
  ReplayStateUpdates(src_bank, kept_count);
}

int64_t Qwen4GraphEngine::ReadCtl(int index) {
  return ReadCtlSlot(0, index);
}

void Qwen4GraphEngine::WriteCtl(int first, std::span<const int64_t> values) {
  WriteCtlSlot(0, first, values);
}

int64_t Qwen4GraphEngine::ReadCtlSlot(int slot, int index) {
  plane_.Check(plane_.memcpy_d2h(stage_host_, ctl_slot(slot) + 8 * index, 8, stream_), "read ctl");
  SyncStream();
  return stage_host_[0];
}

void Qwen4GraphEngine::WriteCtlSlot(int slot, int first, std::span<const int64_t> values) {
  std::memcpy(stage_host_ + 4, values.data(), values.size() * 8);
  plane_.Check(plane_.memcpy_h2d(ctl_slot(slot) + 8 * first, stage_host_ + 4, values.size() * 8, stream_), "write ctl");
  SyncStream();
}

void Qwen4GraphEngine::CheckDeviceStatus(const char* where, const Direction* dir) {
  std::ostringstream message;
  message << "qwen4_graph: device validation failed during " << where;
  if (dir) {
    std::vector<int32_t> codes(dir->status_count);
    plane_.Check(plane_.memcpy_d2h(codes.data(), dir->status, codes.size() * 4, stream_), "read status");
    SyncStream();
    for (size_t i = 0; i < codes.size(); ++i) {
      if (codes[i] != 0)
        message << " [" << (i < status_labels_.size() ? status_labels_[i] : std::to_string(i)) << "=" << codes[i] << "]";
    }
  }
  throw std::runtime_error(message.str());
}

// ---- prompt ingestion -------------------------------------------------------------------------
size_t EffectiveQwen4PrefillChunkTokens(const Config::Model::Qwen4Graph& q) {
  constexpr int kStepChunk = 2048;   // prompt tokens per Engine step through the decode graphs
  constexpr int kDenseChunk = 8192;  // prompt tokens per call of the dense prefill session
  if (q.prefill.chunk > 0) return static_cast<size_t>(q.prefill.chunk);
  return static_cast<size_t>(q.prefill.enabled ? kDenseChunk : kStepChunk);
}

int ResolveQwen4FastPrefillChunk(const Config::Model::Qwen4Graph& q, int kv_capacity, bool unified,
                                 bool offload_elastic, int env_chunk) {
  const int configured_chunk = static_cast<int>(EffectiveQwen4PrefillChunkTokens(q));
  if (!unified) {
    const int chunk = (q.prefill.chunk > 0) ? configured_chunk : std::min(configured_chunk, kv_capacity);
    return q.prefill.max_chunk ? std::min(chunk, *q.prefill.max_chunk) : chunk;
  }
  int requested_chunk = (q.prefill.chunk > 0) ? configured_chunk : std::min(configured_chunk, 2048);
  const int default_max_chunk = offload_elastic ? 2048 : ((kv_capacity > 65536) ? 4096 : 8192);
  int max_chunk = q.prefill.max_chunk.value_or(default_max_chunk);
  if (env_chunk > 0) {
    requested_chunk = env_chunk;
    max_chunk = std::max(max_chunk, env_chunk);
  }
  return std::clamp(requested_chunk, 1, std::max(1, std::min(kv_capacity, max_chunk)));
}

void ValidateQwen4PrefillChunkShape(const Config::Model::Qwen4Graph& q) {
  if (q.prefill.chunk < 0)
    throw std::runtime_error("model.qwen4_graph.prefill.chunk must not be negative (0 selects the default)");
  if (!q.prefill.enabled && (EffectiveQwen4PrefillChunkTokens(q) % 2) != 0) {
    throw std::runtime_error(
        "model.qwen4_graph.prefill.chunk must be even when the prompt is ingested by the decode graphs "
        "(prefill.enabled is false)");
  }
}

void ValidateQwen4PrefillChunk(const Config::Model::Qwen4Graph& q) {
  ValidateQwen4PrefillChunkShape(q);
  size_t chunk = EffectiveQwen4PrefillChunkTokens(q);
  if (q.prefill.max_chunk)
    chunk = std::min(chunk, static_cast<size_t>(*q.prefill.max_chunk));
  if (q.prefill.enabled && chunk > static_cast<size_t>(std::max(q.kv_capacity, 0)))
    throw std::runtime_error("model.qwen4_graph.prefill.chunk must be in [1, kv_capacity]");
}

size_t Qwen4GraphEngine::PrefillChunkTokens() const {
  if (fast_) {
    if (stage0_ && fast_->s0_worker.joinable() && !PrefixCachingEnabled()) {
      const size_t max_safe =
          static_cast<size_t>(std::max<int>(0, capacity_ - ReservedTail()));
      return std::max<size_t>(static_cast<size_t>(fast_->chunk),
                              std::min<size_t>(max_safe, static_cast<size_t>(fast_->chunk) * 8));
    }
    return static_cast<size_t>(fast_->chunk);
  }
  return EffectiveQwen4PrefillChunkTokens(model_.config_->model.qwen4_graph);
}

void ValidateQwen4PromptTokens(std::span<const int32_t> tokens, int vocab_size) {
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || tokens[i] >= vocab_size) {
      throw std::invalid_argument("qwen4_graph: prompt token " + std::to_string(i) + " has id " +
                                  std::to_string(tokens[i]) + ", outside [0, " + std::to_string(vocab_size) +
                                  ") (model.vocab_size)");
    }
  }
}

// ctl[3] = mute: the fold graph runs without its decode bookkeeping while it ingests prompt rows.
void Qwen4GraphEngine::MutedPrefill(bool muted) {
  MutedPrefillSlot(0, muted);
}

void Qwen4GraphEngine::MutedPrefillSlot(int slot, bool muted) {
  if (!fold_) return;
  slot_muted_[slot] = false;
  const int64_t value = muted ? 1 : 0;
  WriteCtlSlot(slot, 3, {&value, 1});
}

void Qwen4GraphEngine::MuteSlot(int slot) {
  if (!fold_ || slot < 0 || slot >= max_batch_) return;
  const int64_t state[4] = {0, 0, 0, 1};
  WriteCtlSlot(slot, 0, std::span<const int64_t>(state, 4));
  ResetSlotIndexLengths(slot);
  slot_muted_[slot] = true;
}

// A muted slot holds no tokens, so the lengths of its indexer buffers are zero in both banks. The replay kernels keep at least
// one transition (qwen4_plane_replay_state_updates rejects a kept count of zero), so the lengths are cleared here instead.
void Qwen4GraphEngine::ResetSlotIndexLengths(int slot) {
  if (stage0_) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 index lengths)"};
    for (int32_t* lengths : stage0_->slot_index_lengths[slot]) {
      plane_.Check(plane_.device_memset(lengths, 0, 2 * sizeof(int32_t), stage0_->stream),
                   "clear stage0 indexer lengths of a muted slot");
    }
  }
  for (int32_t* lengths : slot_index_lengths_[slot]) {
    plane_.Check(plane_.device_memset(lengths, 0, 2 * sizeof(int32_t), stream_), "clear the indexer lengths of a muted slot");
  }
}

void Qwen4GraphEngine::PrefillChunk(std::span<const int32_t> tokens) {
  // Before any device copy or state change: a rejected chunk leaves the engine as it was.
  ValidateQwen4PromptTokens(tokens, vocab_);
  if (fast_)
    FastAppend(tokens);
  else
    StepPrefill(tokens);
  if (suffix_lookup_mode_ > 0) {
    suffix_drafter_.AppendSpan(tokens);
  }
}

void Qwen4GraphEngine::PrefillChunkSlot(size_t slot_idx, std::span<const int32_t> tokens) {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen4_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    PrefillChunk(tokens);
    return;
  }
  if (!fast_ || !fast_->unified) {
    throw std::runtime_error("qwen4_graph: multi-slot prefill requires unified fast prefill");
  }
  // Like PrefillChunk, reject an id outside the vocabulary before any device copy or change of the slot's state.
  ValidateQwen4PromptTokens(tokens, vocab_);
  FastAppendSlot(static_cast<int>(slot_idx), tokens);
}

void Qwen4GraphEngine::PrefillChunksContiguous(size_t first_slot,
                                               std::span<const std::span<const int32_t>> chunks) {
  if (chunks.empty()) return;
  // Keep the tree target's linear prompt path independent of its batched verify bindings.
  if (chunks.size() == 1 || max_batch_ == 1 || tree_mode_ || !fast_ || !fast_->unified) {
    for (size_t i = 0; i < chunks.size(); ++i) {
      PrefillChunkSlot(first_slot + i, chunks[i]);
    }
    return;
  }
  if (first_slot >= static_cast<size_t>(max_batch_) ||
      chunks.size() > static_cast<size_t>(max_batch_) - first_slot) {
    throw std::out_of_range("qwen4_graph: slot index out of range");
  }
  FastAppendSlotsBatched(static_cast<int>(first_slot), chunks);
}

int32_t Qwen4GraphEngine::PendingTokenSlot(size_t slot_idx) const {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen4_graph: slot index out of range");
  }
  return (max_batch_ == 1 && slot_idx == 0) ? pending_ : slot_pending_[slot_idx];
}

void Qwen4GraphEngine::ClearSampledDraftState(int slot) {
  sampled_draft_tokens_[slot].clear();
  sampled_draft_dist_indices_[slot].clear();
  sampled_draft_dist_probs_[slot].clear();
}

bool Qwen4GraphEngine::SampledDflashActive(int slot) const {
  return DraftsFromAux() && fold_ && verify_rows_ > 1 && token_samplers_[slot] &&
         sampled_draft_callbacks_[slot] && !force_reject_ &&
         model_.config_->model.dflash2.sampled_proposal != Config::Model::Dflash2::SampledProposal::None;
}

void Qwen4GraphEngine::SetTokenSampler(size_t slot, TokenSampler sampler) {
  if (slot >= MaxBatchSize()) throw std::out_of_range("qwen4_graph: sampling slot out of range");
  if (sampler && max_batch_ > 1) {
    const size_t rows = fold_ ? static_cast<size_t>(verify_rows_) : 1;
    const size_t bytes = rows * static_cast<size_t>(vocab_) *
                         Qwen4DenseLogitsElementBytes(model_.session_info_.GetOutputDataType("logits"));
    if (!sampled_logits_device_[slot].data() || sampled_logits_device_[slot].size() < bytes) {
      sampled_logits_device_[slot] = PlaneBuffer(plane_, bytes, stream_, stage1_device_id_);
    }
  }
  token_samplers_[slot] = std::move(sampler);
  sampling_logits_[slot].clear();
  if (!token_samplers_[slot]) {
    sampled_draft_callbacks_[slot] = {};
    ClearSampledDraftState(static_cast<int>(slot));
  }
}

void Qwen4GraphEngine::SetTokenBudget(size_t slot, size_t tokens) {
  if (!tree_mode_) return;
  if (max_batch_ == 1)
    tree_token_budget_ = tokens;
  else
    batch_trees_.at(slot).token_budget = tokens;
}

void Qwen4GraphEngine::SetSampledDraftCallbacks(size_t slot, SampledDraftCallbacks callbacks) {
  if (slot >= MaxBatchSize()) throw std::out_of_range("qwen4_graph: sampling slot out of range");
  sampled_draft_callbacks_[slot] = std::move(callbacks);
  if (!sampled_draft_callbacks_[slot]) {
    ClearSampledDraftState(static_cast<int>(slot));
  }
}

void Qwen4GraphEngine::ConvertLogitsRow(const uint8_t* raw_row, ONNXTensorElementDataType type,
                                        std::vector<float>& out) const {
  const size_t element_bytes = Qwen4DenseLogitsElementBytes(type);
  out.resize(static_cast<size_t>(vocab_));
  if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    std::memcpy(out.data(), raw_row, out.size() * sizeof(float));
    return;
  }
  for (size_t i = 0; i < out.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, raw_row + i * element_bytes, sizeof(bits));
    const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
    std::memcpy(&out[i], &expanded, sizeof(float));
  }
}

// Waits for the rows. They stay valid until the next call: sampled steps read several MB each time, and a new pageable
// buffer for every step costs more than the copy.
const uint8_t* Qwen4GraphEngine::CopyLogitsRowsToHost(const void* logits, size_t rows, size_t row_bytes, const char* what) {
  uint8_t* host = EnsureLogitsHost(rows, row_bytes);
  plane_.Check(plane_.memcpy_d2h(host, logits, rows * row_bytes, stream_), what);
  SyncStream();
  return host;
}

uint8_t* Qwen4GraphEngine::EnsureLogitsHost(size_t rows, size_t row_bytes) {
  if (logits_host_bytes_ < rows * row_bytes) {
    const size_t capacity = std::max(rows, static_cast<size_t>(verify_rows_)) * row_bytes;
    logits_host_bytes_ = 0;
    logits_host_ = PlaneHostBuffer(plane_, capacity);
    logits_host_bytes_ = capacity;
  }
  return reinterpret_cast<uint8_t*>(logits_host_.data());
}

std::vector<float> Qwen4GraphEngine::ReadLogits(const void* logits, ONNXTensorElementDataType type, size_t row) {
  const size_t row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(type);
  std::vector<float> values;
  ConvertLogitsRow(CopyLogitsRowsToHost(static_cast<const uint8_t*>(logits) + row * row_bytes, 1, row_bytes,
                                        "read sampling logits"),
                   type, values);
  return values;
}

void Qwen4GraphEngine::SaveSamplingLogits(OrtIoBinding& binding, size_t slot, size_t row) {
  if (!token_samplers_[slot]) return;
  const auto names = binding.GetOutputNames();
  const auto values = binding.GetOutputValues();
  const auto it = std::find(names.begin(), names.end(), "logits");
  if (it == names.end()) throw std::runtime_error("qwen4_graph: sampling requires prefill logits");
  const auto& value = values.at(static_cast<size_t>(it - names.begin()));
  const auto info = value->GetTensorTypeAndShapeInfo();
  const auto shape = info->GetShape();
  if (shape.empty() || shape.back() != vocab_ ||
      row >= info->GetElementCount() / static_cast<size_t>(vocab_)) {
    throw std::runtime_error("qwen4_graph: invalid prefill sampling logits shape");
  }
  sampling_logits_[slot] = ReadLogits(value->GetTensorMutableRawData(),
                                      info->GetElementType(), row);
}

int32_t Qwen4GraphEngine::SelectPendingToken(size_t slot) {
  if (slot >= MaxBatchSize()) throw std::out_of_range("qwen4_graph: sampling slot out of range");
  if (token_samplers_[slot]) {
    if (sampling_logits_[slot].empty()) throw std::logic_error("qwen4_graph: missing prompt sampling logits");
    const auto selected = token_samplers_[slot](sampling_logits_[slot]);
    sampling_logits_[slot].clear();
    if (selected == kQwen4GuidanceDeadEnd) return selected;
    slot_pending_[slot] = selected;
    if (slot == 0) pending_ = slot_pending_[0];
  }
  return PendingTokenSlot(slot);
}

void Qwen4GraphEngine::StepPrefill(std::span<const int32_t> tokens) {
  if (decode_started_) throw std::logic_error("qwen4_graph: PrefillChunk after decoding started");
  const size_t n = tokens.size();
  if (n == 0) throw std::logic_error("qwen4_graph: empty prefill chunk");
  const int R = fold_ ? verify_rows_ : 2;
  ledger_.RequireRoom(n, "the prompt", static_cast<size_t>(R + 1));
  EnsureStoreKvCapacity(ledger_.Length() + n + static_cast<size_t>(R) + 16);
  EnsureKvPhysicalCapacity(ledger_.Length() + n + static_cast<size_t>(R + 8));
  MutedPrefill(true);
  const size_t base = ledger_.Length();
  {
    std::vector<int64_t> chunk(n + R, 0);  // trailing 0 = dummy rows of a partial tail
    for (size_t i = 0; i < n; ++i) chunk[i] = tokens[i];
    plane_.Check(plane_.memcpy_h2d(d_tokens_.data() + 8 * base, chunk.data(), (n + R) * 8, stream_), "upload prompt");
  }
  prompt_tokens_.insert(prompt_tokens_.end(), tokens.begin(), tokens.end());
  const uint8_t* tp = d_tokens_.data();
  const uint8_t* pp = d_arange64_.data();
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  size_t i = 0;
  const Direction* last = nullptr;
  int last_row = 0;
  while (i < n) {
    const size_t rem = n - i;
    const size_t step = std::min<size_t>(rem, static_cast<size_t>(R));
    const size_t gi = base + i;
    for (int r = 0; r < R; ++r) {
      const void* cin = (r == 0) ? ctx_commit_.data() : (ctx_a_.data() + 16 * (r - 1));
      void* cout = (step == static_cast<size_t>(R) && r == R - 1) ? ctx_commit_.data() : (ctx_a_.data() + 16 * r);
      PrepRow(R, r, tp + 8 * (gi + r), pp + 8 * (gi + r), 0, cin, cout);
    }
    const Qwen4PromptRunHints prompt_run{run_hints_.ExpectedPrefillTokens(), 0, run_hints_.CompletesPrompt(gi + step)};
    RunTarget(R, ledger_.Bank(), &prompt_run);
    Direction& d = dirs_[R - 1][ledger_.Bank()];
    plane_.or_status(stream_, d.status, static_cast<int>(d.status_count), ctl_.data());
    if (step < static_cast<size_t>(R)) {
      plane_.Check(plane_.memcpy_d2d(ctx_commit_.data(), ctx_a_.data() + 16 * (step - 1), 16, stream_), "ctx commit");
      if (compact_state_updates_) {
        ReplayStateUpdates(ledger_.Bank(), step);
      }
    }
    if (keep_hidden_)
      plane_.Check(plane_.memcpy_d2d(d_prompt_hidden_.data() + gi * row_bytes, d.hidden, step * row_bytes, stream_),
                   "keep hidden");
    ledger_.Advance(step);
    i += step;
    last = &d;
    last_row = static_cast<int>(step - 1);
  }
  if (token_samplers_[0]) {
    sampling_logits_[0] = ReadLogits(last->logits, model_.session_info_.GetOutputDataType("logits"),
                                     static_cast<size_t>(last_row));
  }
  plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data(), last->hidden + static_cast<size_t>(last_row) * row_bytes, row_bytes,
                                 stream_),
               "last hidden");
  plane_.Check(plane_.memcpy_d2h(stage_host_ + 4, last->tokens + 8 * last_row, 8, stream_), "read prediction");
  SyncStream();
  if (ReadCtl(5) != 0) CheckDeviceStatus("prefill", last);
  pending_ = static_cast<int32_t>(stage_host_[4]);  // ReadCtl reuses stage_host_[0]; slot 4 is untouched
  MutedPrefill(false);                              // (WriteCtl uses stage_host_ + 4, so pending_ is read first)
}

// ---- head -------------------------------------------------------------------------------------
void Qwen4GraphEngine::RunHeadOnce(HeadSession& head, int rows) {
  (void)rows;
  Direction& d = head.dirs[head_turn_ % 2];
  RunSession(*head.session, d.run_options.get(), *d.binding);
}

void Qwen4GraphEngine::EnqueueHead(int rows, const uint8_t* hidden_src) {
  HeadSession& head = head_[rows - 1];
  if (head_length_ + rows > capacity_) throw std::runtime_error("qwen4_graph: head cache capacity exceeded");
  plane_.head_prep(stream_, ctl_.data(), rows, head_length_, hidden_width_, hidden_src, head.hidden, head.tokens,
                   head.positions, head.committed);
  RunHeadOnce(head, rows);
  plane_.head_post(stream_, head.next_token, ctl_.data());
  plane_.or_status(stream_, head.status, static_cast<int>(head.status_count), ctl_.data());
  head_length_ += rows;
  head_turn_ += 1;
}

void Qwen4GraphEngine::HeadPrefill() {
  // Prompt context for the head: rows p = 1..P-1 are (token p, target hidden p-1); S=2 calls on pairs, S=1 for an odd tail.
  const size_t n = prompt_tokens_.size();
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  size_t p = 1;
  while (p < n) {
    const int rows = p + 1 < n ? 2 : 1;
    HeadSession& head = head_[rows - 1];
    plane_.Check(plane_.memcpy_d2d(head.tokens, d_tokens_.data() + 8 * p, 8 * rows, stream_), "head tokens");
    plane_.Check(plane_.memcpy_d2d(head.positions, d_arange64_.data() + 8 * p, 8 * rows, stream_), "head positions");
    plane_.Check(plane_.memcpy_d2d(head.hidden, d_prompt_hidden_.data() + (p - 1) * row_bytes, rows * row_bytes, stream_),
                 "head hidden");
    plane_.Check(plane_.memcpy_d2d(head.committed, d_arange32_.data() + 4 * (p - 1), 4 * rows, stream_), "head committed");
    RunHeadOnce(head, rows);
    plane_.or_status(stream_, head.status, static_cast<int>(head.status_count), ctl_.data());
    head_length_ += rows;
    head_turn_ += 1;
    p += rows;
  }
  SyncStream();
  if (ReadCtl(5) != 0) CheckDeviceStatus("head prefill", nullptr);
}

// ---- fold: standalone R=2 head, prompt context by pairs, first draft ----------------------------------------------------
void Qwen4GraphEngine::BuildHeadR2() {
  HeadR2Session& h = head_r2_;
  h.session = model_.session_head_r2_.get();
  h.info.Add(*h.session);
  ValidateQwen4CacheShapes(CacheInputsOf(h.info, "past_key_values.", false), capacity_, "head_r2");
  const auto bf16 = ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16;
  const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  const auto i32 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
  h.tokens = NewDeviceTensor(h.tensors, "input_ids", {1, 2}, i64)->ptr;
  h.positions = NewDeviceTensor(h.tensors, "position_ids", {1, 2}, i64)->ptr;
  h.hidden = NewDeviceTensor(h.tensors, "hidden_states", {1, 2, hidden_width_}, bf16)->ptr;
  h.committed = NewDeviceTensor(h.tensors, "committed_length", {1}, i32)->ptr;
  NewDeviceTensor(h.tensors, "logits", {1, 2, vocab_}, h.info.GetOutputDataType("logits"));
  NewDeviceTensor(h.tensors, "hidden_states_out", {1, 2, hidden_width_}, bf16);
  h.next_token = NewDeviceTensor(h.tensors, "next_token", {1, 2, 1}, i64)->ptr;
  h.status_count = static_cast<size_t>(h.info.GetOutputShape("validation.aggregate").at(0));
  h.status = NewDeviceTensor(h.tensors, "validation.aggregate", {static_cast<int64_t>(h.status_count)}, i32)->ptr;
  const auto in_names = h.session->GetInputNames();
  const auto out_names = h.session->GetOutputNames();
  for (int k = 0; k < num_banks_; ++k) {
    Direction& d = h.dirs[k];
    d.binding = OrtIoBinding::Create(*h.session);
    HeadBank& in_bank = head_banks_[k];
    HeadBank& mid_bank = head_banks_[(k + 1) % num_banks_];
    HeadBank& out_bank = head_banks_[(k + 2) % num_banks_];
    for (const auto& name : in_names) {
      DevTensor* t = nullptr;
      if (h.tensors.count(name))
        t = h.tensors[name].get();
      else if (head_store_.count(name))
        t = head_store_[name].get();
      else if (in_bank.tensors.count(name))
        t = in_bank.tensors[name].get();
      else
        throw std::runtime_error("qwen4_graph: unsupported head_r2 input " + name);
      d.binding->BindInput(name.c_str(), *t->value);
    }
    for (const auto& name : out_names) {
      DevTensor* t = nullptr;
      const std::string state = "past_key_values." + name.substr(name.find('.') + 1);
      if (h.tensors.count(name)) {
        t = h.tensors[name].get();
      } else if (StartsWith(name, "present_mid.")) {
        t = mid_bank.tensors.at(state).get();
      } else if (StartsWith(name, "present.")) {
        if (head_store_.count(state))
          t = head_store_[state].get();
        else
          t = out_bank.tensors.at(state).get();
      } else {
        throw std::runtime_error("qwen4_graph: unsupported head_r2 output " + name);
      }
      d.binding->BindOutput(name.c_str(), *t->value);
    }
    d.run_options = OrtRunOptions::Create();
    const int id = Qwen4GraphAnnotationId(Qwen4GraphRun::kHeadR2, 2, k);
    d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
    d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  SyncStream();
}

// One standalone head call at the current ring phase: rows (tokens[i], hidden_i) at positions[i], head cache length
// head_length_; commits `commit_rows` (1 or 2) rows and rotates the ring.
void Qwen4GraphEngine::CallHeadR2(const int64_t tokens[2], const int64_t positions[2], const uint8_t* hidden0,
                                  const uint8_t* hidden1, int commit_rows) {
  HeadR2Session& h = head_r2_;
  if (head_length_ + 2 > capacity_) throw std::runtime_error("qwen4_graph: head cache capacity exceeded");
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  plane_.Check(plane_.memcpy_h2d(h.tokens, tokens, 16, stream_), "head tokens");
  plane_.Check(plane_.memcpy_h2d(h.positions, positions, 16, stream_), "head positions");
  const int32_t committed = head_length_;
  plane_.Check(plane_.memcpy_h2d(h.committed, &committed, 4, stream_), "head committed");
  plane_.Check(plane_.memcpy_d2d(h.hidden, hidden0, row_bytes, stream_), "head hidden");
  plane_.Check(plane_.memcpy_d2d(h.hidden + row_bytes, hidden1, row_bytes, stream_), "head hidden");
  Direction& d = h.dirs[head_cur_ % num_banks_];
  RunSession(*h.session, d.run_options.get(), *d.binding);
  plane_.or_status(stream_, h.status, static_cast<int>(h.status_count), ctl_.data());
  head_cur_ = (head_cur_ + commit_rows) % num_banks_;
  head_length_ += commit_rows;
}

// Prompt rows p = 1..P-1 are (token p, target hidden p-1) at position p; pairs, an odd tail commits one row.
void Qwen4GraphEngine::HeadPrefillFold() {
  const size_t n = prompt_tokens_.size();
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  size_t p = 1;
  while (p < n) {
    const bool two = p + 1 < n;
    const size_t r1 = two ? p + 1 : p;
    const int64_t tokens[2] = {prompt_tokens_[p], prompt_tokens_[r1]};
    const int64_t positions[2] = {static_cast<int64_t>(p), static_cast<int64_t>(r1)};
    CallHeadR2(tokens, positions, d_prompt_hidden_.data() + (p - 1) * row_bytes, d_prompt_hidden_.data() + (r1 - 1) * row_bytes,
               two ? 2 : 1);
    p += two ? 2 : 1;
  }
  SyncStream();
  if (ReadCtl(5) != 0) CheckDeviceStatus("head prefill", nullptr);
}

// Head call on (pending, last hidden) @ L with one committed row: the draft goes to ctl[2]; the head ring is rotated to the
// verify ring phase; ctl = (pending, L, draft, ..., head length). For S=3 .. S=8, the chained speculative drafts go to ctl[8] .. ctl[13].
void Qwen4GraphEngine::FoldFirstDraft() {
  const size_t length = ledger_.Length();
  const int bank = ledger_.Bank();
  const size_t row_bytes = static_cast<size_t>(hidden_width_) * 2;
  const int64_t tokens[2] = {pending_, pending_};
  const int64_t positions[2] = {static_cast<int64_t>(length), static_cast<int64_t>(length) + 1};
  CallHeadR2(tokens, positions, d_last_hidden_.data(), d_last_hidden_.data(), 1);
  plane_.Check(plane_.memcpy_d2d(ctl_.data() + 16, head_r2_.next_token, 8, stream_), "first draft");
  SyncStream();
  if (ReadCtl(5) != 0) CheckDeviceStatus("first draft", nullptr);
  if (head_cur_ != bank) {
    for (auto& entry : head_banks_[head_cur_].tensors)
      plane_.Check(plane_.memcpy_d2d(head_banks_[bank].tensors.at(entry.first)->ptr, entry.second->ptr, entry.second->Bytes(),
                                     stream_),
                   "rotate head ring");
    head_cur_ = bank;
  }
  const int committed_head_length = head_length_;
  if (verify_rows_ >= 3) {
    uint8_t* h_out = head_r2_.tensors.at("hidden_states_out")->ptr;
    plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data() + row_bytes, h_out, row_bytes, stream_), "save h_mtp_1");
    const int64_t d1 = ReadCtl(2);
    const int64_t tok2[2] = {d1, d1};
    const int64_t pos2[2] = {static_cast<int64_t>(length) + 1, static_cast<int64_t>(length) + 2};
    CallHeadR2(tok2, pos2, d_last_hidden_.data() + row_bytes, d_last_hidden_.data() + row_bytes, 1);
    plane_.Check(plane_.memcpy_d2d(ctl_.data() + 64, head_r2_.next_token, 8, stream_), "second draft");
    SyncStream();
    if (ReadCtl(5) != 0) CheckDeviceStatus("second draft", nullptr);
    if (verify_rows_ >= 4) {
      plane_.Check(plane_.memcpy_d2d(d_last_hidden_.data() + 2 * row_bytes, h_out, row_bytes, stream_), "save h_mtp_2");
      const int64_t d2 = ReadCtl(8);
      const int64_t tok3[2] = {d2, d2};
      const int64_t pos3[2] = {static_cast<int64_t>(length) + 2, static_cast<int64_t>(length) + 3};
      CallHeadR2(tok3, pos3, d_last_hidden_.data() + 2 * row_bytes, d_last_hidden_.data() + 2 * row_bytes, 1);
      plane_.Check(plane_.memcpy_d2d(ctl_.data() + 72, head_r2_.next_token, 8, stream_), "third draft");
      SyncStream();
      if (ReadCtl(5) != 0) CheckDeviceStatus("third draft", nullptr);
    }
    head_cur_ = bank;
    head_length_ = committed_head_length;
  }
  const int64_t state[2] = {pending_, static_cast<int64_t>(length)};
  WriteCtl(0, std::span<const int64_t>(state, 2));
  const int64_t head_length = head_length_;
  WriteCtl(7, std::span<const int64_t>(&head_length, 1));
}

// Test hook: the verify of the next cycle sees a draft that differs from the head's, so the cycle commits exactly the greedy
// token of verify row 0. A coincidence with that token is accepted by the graph and stays valid.
void Qwen4GraphEngine::ForceRejectDraft() {
  SyncStream();
  constexpr int kDraftCtlSlots[7] = {2, 8, 9, 10, 11, 12, 13};
  for (int d = 0; d < verify_rows_ - 1 && d < 7; ++d) {
    const int slot = kDraftCtlSlots[d];
    const int64_t forced = (ReadCtl(slot) + 1) % vocab_;
    WriteCtl(slot, {&forced, 1});
  }
}

void Qwen4GraphEngine::EnqueueFold() {
  if (force_reject_) ForceRejectDraft();
  ledger_.RequireRoom(verify_rows_, "the next verify step");
  EnsureStoreKvCapacity(ledger_.Length() + static_cast<size_t>(verify_rows_) + 16);
  // Capture the final selected row count (after dflash_select and any suffix-draft override) before RunTarget publishes
  // the cycle record so WaitCycleSlot reads the actual selected count without an extra sync stall. Only the margin
  // feedback and the opt-in statistics need it; without them the cycle queues no extra copy.
  active_rows_readback_inflight_ = active_rows_inflight_ && (active_rows_margin_ > 0 || active_rows_stats_enabled_);
  if (active_rows_readback_inflight_) {
    plane_.Check(plane_.memcpy_d2h(stage_host_ + 16,
                                   ctl_.data() + sizeof(int64_t) * QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD,
                                   sizeof(int64_t), stream_),
                 "read selected active verify rows");
  }
  EnsureKvPhysicalCapacity(ledger_.Length() + static_cast<size_t>(verify_rows_ + 8));
  const RowInputs& in = inputs_[verify_rows_ - 1];
  struct FoldPrep {
    Qwen4PlaneFinishFoldAsyncFn finish;
    void* job{};
    ~FoldPrep() {
      if (job) static_cast<void>(finish(job));
    }
  } prep{plane_.finish_fold_async};
  if (verify_ple_ready_) {
    plane_.Check(plane_.prep_fold_async(stream_, params_dev_.data(), verify_rows_, ctx_commit_.data(), ctx_a_.data(),
                                        in.input_ids, in.position_ids, in.committed, past_pos_, ctl_.data(),
                                        mapped_verify_ple_.data(), verify_ple_ready_, &prep.job),
                 "start the staged fold rows");
  } else {
    plane_.Check(plane_.prep(stream_, params_dev_.data(), ctl_.data(), ctl_.data() + 8, -verify_rows_,
                             ctx_commit_.data(), ctx_a_.data(), in.input_ids, in.position_ids, in.committed, past_pos_,
                             in.ple, ctl_.data()),
                 "prepare the fold rows");
  }
  if (in.inputs_embeds) {
    plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, verify_rows_);
  }
  RunTarget(verify_rows_, ledger_.Bank());
  if (prep.job) plane_.Check(prep.finish(std::exchange(prep.job, nullptr)), "finish the staged fold rows");
  Direction& d = dirs_[verify_rows_ - 1][ledger_.Bank()];
  last_hidden_ptr_ = d.hidden;
  slot_inflight_dirs_[0] = &d;
  ++seq_;
  inflight_ = true;
}

void Qwen4GraphEngine::CheckDecodeStatus() {
  // ctl[5] of a slot ORs the validation status of every call of its decode: the target's (fold: the whole fused cycle) and,
  // outside the fold stack, the standalone head's, which the cycle record's status does not carry. Every slot has its own
  // word, so every slot that started a decode is read, not only slot 0. The stream is idle once ReadCtlSlot returns, so
  // this also holds after Drain() while the last cycle's record (inflight_) is unconsumed.
  std::array<bool, kMaxBatch> started{};
  for (int s = 0; s < max_batch_; ++s) {
    started[static_cast<size_t>(s)] = s == 0 ? decode_started_ : slot_decode_started_[s];
  }
  CheckQwen4DecodeStatus(std::span<const bool>{started.data(), static_cast<size_t>(max_batch_)},
                         [this](size_t slot) { return ReadCtlSlot(static_cast<int>(slot), 5); });
}

// ---- decode -----------------------------------------------------------------------------------
void Qwen4GraphEngine::EnqueueVerify() {
  ledger_.RequireRoom(2, "the next verify step");
  EnsureStoreKvCapacity(ledger_.Length() + 18);
  EnsureKvPhysicalCapacity(ledger_.Length() + 10);
  const uint8_t* ctl = ctl_.data();
  PrepRow(2, 0, ctl, ctl + 8, 0, ctx_commit_.data(), ctx_a_.data());
  PrepRow(2, 1, ctl + 16, ctl + 8, 1, ctx_a_.data(), ctx_b_.data());
  RunTarget(2, ledger_.Bank());
  Direction& d = dirs_[1][ledger_.Bank()];
  plane_.post_tok(stream_, d.tokens, ctl_.data(), ctx_commit_.data(), ctx_a_.data(), ctx_b_.data(), d.status,
                  static_cast<int>(d.status_count), result_host_, kRing);
  last_hidden_ptr_ = d.hidden;
  slot_inflight_dirs_[0] = &d;
  ++seq_;
  inflight_ = true;
}

void Qwen4GraphEngine::EnqueueStep() {
  ledger_.RequireRoom(1, "the next step");
  EnsureStoreKvCapacity(ledger_.Length() + 17);
  EnsureKvPhysicalCapacity(ledger_.Length() + 8);
  const uint8_t* ctl = ctl_.data();
  PrepRow(1, 0, ctl, ctl + 8, 0, ctx_commit_.data(), ctx_a_.data());
  RunTarget(1, ledger_.Bank());
  Direction& d = dirs_[0][ledger_.Bank()];
  plane_.argmax_part(stream_, d.logits, vocab_, part_v_.data(), part_i_.data(), kArgmaxBlocks);
  plane_.post1(stream_, part_v_.data(), part_i_.data(), kArgmaxBlocks, ctl_.data(), ctx_commit_.data(), ctx_a_.data(),
               d.status, static_cast<int>(d.status_count), result_host_, kRing);
  last_hidden_ptr_ = d.hidden;
  slot_inflight_dirs_[0] = &d;
  ++seq_;
  inflight_ = true;
}

void Qwen4GraphEngine::DraftSampledSlot(int slot, const uint8_t* features, size_t rows, size_t position,
                                        int32_t anchor) {
  ClearSampledDraftState(slot);
  if (!features || rows == 0) throw std::runtime_error("DFlash sampled decode requires committed feature rows");
  const size_t num_spec = static_cast<size_t>(verify_rows_ - 1);
  if (num_spec == 0 || num_spec > 7) {
    throw std::runtime_error("DFlash sampled decode requires 1..7 speculative draft slots");
  }
  if (max_batch_ > 1) SyncStream();
  const int64_t shape[2] = {int64_t(rows), int64_t(dflash_width_)};
  Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auxiliary.ort_tensor_ = OrtValue::CreateTensor(*memory_info_, const_cast<uint8_t*>(features),
                                                 rows * dflash_width_ * 2, std::span<const int64_t>(shape, 2),
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  using SampledProposal = Config::Model::Dflash2::SampledProposal;
  const SampledProposal proposal = model_.config_->model.dflash2.sampled_proposal;
  Dflash2Drafter::Feed feed{};
  feed.request = const_cast<Request*>(SlotRequestKey(slot));
  feed.aux_row_count = rows;
  feed.first_position = position;
  feed.anchor_token = anchor;
  feed.draft_eligible = true;
  feed.wants_drafts = true;
  feed.wants_lattice = (proposal == SampledProposal::Lattice);
  feed.wants_independent_sampling = (proposal == SampledProposal::Independent);

  std::vector<std::vector<int32_t>> drafts;
  std::vector<std::vector<TargetTokenSelection>> draft_distributions;
  std::vector<Dflash2Lattice> lattices;
  if (dspine2_) {
    DraftDspine2(features, rows, anchor, /*propose=*/true, /*sampled=*/true);
    const auto drafted = dspine2_->ReadProposal().tokens;
    drafts.emplace_back(drafted.begin(), drafted.end());
  } else if (ResetDraftKvRows(); !dflash_->Propose(auxiliary, {&feed, 1}, drafts,
                                                   feed.wants_independent_sampling ? &draft_distributions : nullptr,
                                                   feed.wants_lattice ? &lattices : nullptr,
                                                   /*device_selection=*/false)) {
    throw std::runtime_error("DFlash sampled decode could not ingest the committed target features");
  }

  auto& out_tokens = sampled_draft_tokens_[slot];
  auto& out_indices = sampled_draft_dist_indices_[slot];
  auto& out_probs = sampled_draft_dist_probs_[slot];
  std::string failure;
  if (!SampleQwen4DraftProposal(proposal, num_spec, drafts, draft_distributions, lattices, sampled_draft_callbacks_[slot],
                                out_tokens, out_indices, out_probs, failure)) {
    // The drafter already ingested the committed features, so its state stays consistent: only this proposal is dropped,
    // and the slot's next step (EnqueueSampledStep without drafts) verifies the target row alone.
    ClearSampledDraftState(slot);
    if (g_log.enabled && g_log.warning) {
      Log("warning", "qwen4_graph: slot " + std::to_string(slot) +
                         " runs its next sampled step target-only: DFlash sampled proposal failed (" + failure + ")");
    }
    return;
  }
  slot_draft_shared_[slot] = false;
}

void Qwen4GraphEngine::EnqueueSampledStep(int slot) {
  auto& ledger = max_batch_ == 1 ? ledger_ : slot_ledgers_[slot];
  const int rows = fold_ ? verify_rows_ : 1;
  const bool with_drafts = fold_ && !sampled_draft_tokens_[slot].empty();
  ledger.RequireRoom(rows, "the next sampled step");
  EnsureStoreKvCapacity(ledger.Length() + static_cast<size_t>(rows) + 16);
  EnsureSlotKvPhysicalCapacity(slot, ledger.Length() + static_cast<size_t>(rows) + 8);
  const int bank = max_batch_ == 1 ? ledger.Bank() : bank_phase_;
  auto& drafts = sampled_draft_tokens_[slot];
  slot_target_group_[slot] = static_cast<size_t>(slot);
  sampled_inflight_[slot] = true;
  inflight_ = true;
  if (max_batch_ == 1 && with_drafts) {
    // A chain is a tree in which every row has one child.
    std::array<int32_t, kMaxVerifyRows> tokens{}, parents{}, depths{};
    tokens[0] = PendingTokenSlot(0);
    std::copy(drafts.begin(), drafts.end(), tokens.begin() + 1);
    std::iota(parents.begin(), parents.end(), -1);
    std::iota(depths.begin(), depths.end(), 0);
    const size_t count = static_cast<size_t>(rows);
    const int active_rows =
        active_verify_rows_ > 0
            ? std::max(BestQwen4SampledChainRows(sampled_draft_dist_probs_[0], drafts.size(),
                                                 static_cast<float>(active_rows_cost_milli_) / 1000.0f),
                       active_rows_floor_)
            : rows;
    if (PrepHostRows({{tokens.data(), count},
                      {parents.data(), count},
                      {depths.data(), count},
                      active_rows < rows ? active_rows : 0})) {
      if (active_rows < rows) {
        // The step decides on the drafts of its active rows only.
        const size_t verified = static_cast<size_t>(active_rows) - 1;
        drafts.resize(std::min(drafts.size(), verified));
        sampled_draft_dist_indices_[0].resize(std::min(sampled_draft_dist_indices_[0].size(), verified));
        sampled_draft_dist_probs_[0].resize(std::min(sampled_draft_dist_probs_[0].size(), verified));
      }
      SubmitQueuedWork();  // the GPU is idle
      RunTarget(rows, bank);
      slot_inflight_dirs_[0] = &dirs_[rows - 1][bank];
      PublishHostRows(*slot_inflight_dirs_[0], static_cast<int>(drafts.size()) + 1);
      host_chain_inflight_ = true;
      return;
    }
  }
  if (host_state_ahead_) {
    WriteHostState();
  } else {
    const int64_t state[2] = {PendingTokenSlot(static_cast<size_t>(slot)), static_cast<int64_t>(ledger.Length())};
    WriteCtlSlot(slot, 0, {state, 2});
  }
  if (with_drafts) {
    // Control word 2 holds the first draft and the words from 8 on the others.
    const std::vector<int64_t> words(drafts.begin(), drafts.end());
    WriteCtlSlot(slot, 2, {words.data(), 1});
    if (words.size() > 1) WriteCtlSlot(slot, 8, {words.data() + 1, words.size() - 1});
  }
  Direction* direction;
  if (max_batch_ > 1) {
    // A guided slot can miss a bank rotation while its previous token is being committed.
    if (ledger.Bank() != bank) {
      for (const auto& [name, dst] : banks_[bank].tensors) {
        const size_t bytes = bank_slot_bytes_.at(name);
        const size_t offset = static_cast<size_t>(slot) * bytes;
        plane_.Check(plane_.memcpy_d2d(dst->ptr + offset, banks_[ledger.Bank()].tensors.at(name)->ptr + offset,
                                       bytes, stream_),
                     "resume sampled slot bank");
      }
      ledger.SetBank(bank);
      if (log_live_batch_runs_ && g_log.enabled) {
        Log("qwen4_graph") << "realigned sampled state bank: slot=" << slot << std::endl;
      }
    }
    // Batched prep treats muted slots as idle; mute only the fold commit, not input preparation.
    MutedPrefillSlot(slot, false);
    PrepBatch(1, slot);
    MutedPrefillSlot(slot, true);
    direction = &BatchDirection(slot, 1, bank);
    RunTarget(*direction, nullptr, Qwen4SlotBit(static_cast<size_t>(slot)));
  } else if (with_drafts) {
    const RowInputs& in = inputs_[verify_rows_ - 1];
    struct FoldPrep {
      Qwen4PlaneFinishFoldAsyncFn finish;
      void* job{};
      ~FoldPrep() {
        if (job) static_cast<void>(finish(job));
      }
    } prep{plane_.finish_fold_async};
    MutedPrefillSlot(slot, false);
    if (verify_ple_ready_) {
      plane_.Check(plane_.prep_fold_async(stream_, params_dev_.data(), verify_rows_, ctx_commit_.data(), ctx_a_.data(),
                                          in.input_ids, in.position_ids, in.committed, past_pos_, ctl_.data(),
                                          mapped_verify_ple_.data(), verify_ple_ready_, &prep.job),
                   "start the staged sampled fold rows");
    } else {
      plane_.Check(plane_.prep(stream_, params_dev_.data(), ctl_.data(), ctl_.data() + 8, -verify_rows_,
                               ctx_commit_.data(), ctx_a_.data(), in.input_ids, in.position_ids, in.committed,
                               past_pos_, in.ple, ctl_.data()),
                   "prepare the sampled fold rows");
    }
    if (in.inputs_embeds) {
      plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, verify_rows_);
    }
    MutedPrefillSlot(slot, true);
    RunTarget(verify_rows_, bank);
    if (prep.job) plane_.Check(prep.finish(std::exchange(prep.job, nullptr)), "finish the staged sampled fold rows");
    direction = &dirs_[verify_rows_ - 1][bank];
  } else {
    MutedPrefillSlot(slot, true);
    // A linear run: replace the parents the last tree step left in the inputs.
    if (tree_mode_)
      plane_.Check(plane_.memcpy_d2d(inputs_[rows - 1].tree_parents, TreeLinearParents(rows),
                                     static_cast<size_t>(rows) * sizeof(int32_t), stream_),
                   "linear tree parents");
    for (int r = 0; r < rows; ++r) {
      PrepRow(rows, r, ctl_.data(), ctl_.data() + 8, r,
              r == 0 ? ctx_commit_.data() : ctx_a_.data() + 16 * (r - 1),
              ctx_a_.data() + 16 * r);
    }
    RunTarget(rows, bank);
    direction = &dirs_[rows - 1][bank];
  }
  if (max_batch_ > 1) {
    PlaneBuffer& snapshot = sampled_logits_device_[slot];
    plane_.Check(plane_.memcpy_d2d(snapshot.data(), direction->logits, snapshot.size(), stream_),
                 "save sampled logits");
  }
  plane_.or_status(stream_, direction->status, static_cast<int>(direction->status_count), ctl_slot(slot));
  slot_inflight_dirs_[slot] = direction;
}

Qwen4CycleRecord Qwen4GraphEngine::WaitSampledStep(int slot) {
  const auto* direction = slot_inflight_dirs_[slot];
  const bool host_rows = std::exchange(host_chain_inflight_, false);
  if (host_rows) {
    static_cast<void>(WaitHostRows());
  } else if (ReadCtlSlot(slot, 5) != 0) {
    CheckDeviceStatus("sampled decode", direction);
  }
  const auto& ledger = max_batch_ == 1 ? ledger_ : slot_ledgers_[slot];
  const auto logits_type = model_.session_info_.GetOutputDataType("logits");
  const void* logits_data = max_batch_ == 1 ? direction->logits : sampled_logits_device_[slot].data();

  if (token_samplers_[slot] && !sampled_draft_tokens_[slot].empty() && sampled_draft_callbacks_[slot]) {
    const auto drafts = sampled_draft_tokens_[slot];
    const auto dist_indices = sampled_draft_dist_indices_[slot];
    const auto dist_probs = sampled_draft_dist_probs_[slot];
    ClearSampledDraftState(slot);
    const size_t k = drafts.size();
    const size_t total_rows = k + 1;
    const size_t row_bytes = static_cast<size_t>(vocab_) * Qwen4DenseLogitsElementBytes(logits_type);
    const uint8_t* raw =
        host_rows ? nullptr : CopyLogitsRowsToHost(logits_data, total_rows, row_bytes, "read sampled verify logits");

    std::vector<float> logits;
    const auto row_logits = [&](size_t row) -> LogitsRow {
      if (host_rows) return HostRowLogits(static_cast<int>(row));
      ConvertLogitsRow(raw + row * row_bytes, logits_type, logits);
      return logits;
    };
    std::array<int64_t, 8> preds{};
    int accepted_count = 0;
    bool ended_early = false;
    for (size_t j = 0; j < k; ++j) {
      std::span<const int32_t> q_idx;
      std::span<const float> q_prob;
      if (j < dist_indices.size() && j < dist_probs.size()) {
        q_idx = dist_indices[j];
        q_prob = dist_probs[j];
      }
      const auto ver = sampled_draft_callbacks_[slot].verify_draft(row_logits(j), drafts[j], q_idx, q_prob);
      preds[j] = ver.token;
      if (!ver.accepted || ver.is_stop) {
        ended_early = true;
        break;
      }
      ++accepted_count;
    }
    if (!ended_early) preds[k] = token_samplers_[slot](row_logits(k));

    const size_t step = static_cast<size_t>(accepted_count + 1);
    const int64_t new_pending = preds[step - 1];
    const int64_t state[2] = {new_pending, static_cast<int64_t>(ledger.Length() + step)};
    if (host_rows) {
      std::vector<int32_t> tokens{PendingTokenSlot(static_cast<size_t>(slot))};
      tokens.insert(tokens.end(), drafts.begin(), drafts.begin() + accepted_count);
      CommitHostTokens(tokens);
    } else {
      WriteCtlSlot(slot, 0, {state, 2});
      plane_.Check(plane_.memcpy_d2d(ctx_commit_slot(slot), ctx_a_slot(slot) + 16 * (step - 1), 16, stream_),
                   "commit sampled speculative context");
      MutedPrefillSlot(slot, false);
    }
    sampled_inflight_[slot] = false;

    Qwen4CycleRecord record;
    record.pred0 = preds[0];
    record.pred1 = preds[1];
    record.pred2 = preds[2];
    record.pred3 = preds[3];
    record.pred4 = preds[4];
    record.pred5 = preds[5];
    record.pred6 = preds[6];
    record.pred7 = preds[7];
    record.accepted = accepted_count > 0;
    record.accepted_count = accepted_count;
    record.proposed_count = static_cast<int>(k);
    record.draft_forward_count = 1;
    record.draft_forward_shared = false;
    record.new_pending = new_pending;
    record.new_length = state[1];
    record.target_forward_group = static_cast<size_t>(slot);
    return record;
  }

  ClearSampledDraftState(slot);
  // Retired slots drain their target row without drawing from the retired Request's RNG.
  int32_t next = PendingTokenSlot(static_cast<size_t>(slot));
  int32_t selected = next;
  if (token_samplers_[slot]) {
    const auto logits = ReadLogits(logits_data, logits_type, 0);
    selected = token_samplers_[slot](logits);
    if (selected != kQwen4GuidanceDeadEnd) next = selected;
  }
  const int64_t state[2] = {next, static_cast<int64_t>(ledger.Length() + 1)};
  WriteCtlSlot(slot, 0, {state, 2});
  plane_.Check(plane_.memcpy_d2d(ctx_commit_slot(slot), ctx_a_slot(slot), 16, stream_), "commit sampled context");
  MutedPrefillSlot(slot, false);
  sampled_inflight_[slot] = false;
  tree_path_.clear();
  Qwen4CycleRecord record;
  record.pred0 = selected;
  record.new_pending = next;
  record.new_length = state[1];
  record.proposed_count = record.draft_forward_count = 0;
  record.target_forward_group = static_cast<size_t>(slot);
  return record;
}

void Qwen4GraphEngine::Draft(const uint8_t* features, size_t rows, size_t position,
                             int32_t anchor, bool propose) {
  if (dspine2_) {
    DraftDspine2(features, rows, anchor, propose, false);
    return;
  }
  DraftSlot(0, features, rows, position, anchor, propose);
}

void Qwen4GraphEngine::DraftDspine2(const uint8_t* features, size_t rows, int32_t anchor, bool propose, bool sampled) {
  if (!features || rows == 0) throw std::runtime_error("qwen4_graph: the DSpine2 drafter requires committed feature rows");
  if (!propose) {
    dspine2_->IngestChunk(features, rows);
    return;
  }
  // The proposal conditions on the recurrent states after the rows it is given. The bank the ledger points at holds them,
  // unless the last step deferred its updates: then the two states are replayed for the drafter alone.
  if (dspine2_deferred_updates_ > 0) {
    plane_.Check(plane_.replay_state_updates(stream_, dspine2_replay_descs_[ledger_.Bank() ^ 1].data(),
                                             static_cast<int>(Dspine2Drafter::kGdnLayers.size()), 0, replay_fast_blocks_,
                                             dspine2_deferred_updates_),
                 "replay the DSpine2 recurrent states");
  } else {
    for (size_t tap = 0; tap < Dspine2Drafter::kGdnLayers.size(); ++tap) {
      plane_.Check(plane_.memcpy_d2d(dspine2_->StateBuffer(tap), dspine2_states_[ledger_.Bank()][tap],
                                     Dspine2Drafter::kStateBytes, stream_),
                   "stage the DSpine2 recurrent state");
    }
  }
  Dspine2Drafter::Noise noise;
  if (SharedNoiseActive()) {
    const auto& cfg = model_.config_->model.dflash2;
    noise.key = sample_noise_key_;
    noise.edge_scale = 1.0f / (sampled_draft_callbacks_[0].temperature * cfg.tree_noise_temperature);
    noise.noise_scale = cfg.tree_noise_weight / cfg.tree_noise_temperature;
  }
  dspine2_->Propose(features, rows, anchor, static_cast<int64_t>(ledger_.Length()), noise);
  slot_draft_shared_[0] = false;
  if (sampled) return;
  // A single candidate per step: the selection copies the draft ids to the control words of the next verify step.
  const int drafts = static_cast<int>(Dspine2Drafter::kDrafts);
  if (plane_.dflash_select_req) {
    plane_.Check(plane_.dflash_select_req(stream_, dspine2_->CandidateIds(), dspine2_->Scores(), ctl_slot(0), drafts, 1, 0),
                 "select DSpine2 drafts on device");
  } else {
    plane_.Check(plane_.dflash_select(stream_, dspine2_->CandidateIds(), dspine2_->Scores(), ctl_slot(0), drafts, 1),
                 "select DSpine2 drafts on device");
  }
}

void Qwen4GraphEngine::WarmupDspine2() {
  const int warm_len = std::min<int>({fast_->chunk, 512, capacity_ - 3});
  if (warm_len < 1) return;
  FastAppend(std::vector<int32_t>(static_cast<size_t>(warm_len), 1000));
  FastHandoff();
  const auto saved = slot_dflash_prompt_[0].TakeSavedChunk();
  if (!saved) return;
  // ORT captures the graph of the drafter after a few eager runs of it, and every number of rows replays that one graph.
  const int runs = Qwen4WarmupRuns(dspine2_->GraphCaptureEnabled()) + 2;
  for (int run = 0; run < runs; ++run) {
    DraftDspine2(d_dflash_prompt_.data(), saved->rows, 1000, /*propose=*/true, /*sampled=*/false);
    SyncStream();
  }
  Reset();
}

void Qwen4GraphEngine::DraftSlot(int slot, const uint8_t* features, size_t rows, size_t position,
                                 int32_t anchor, bool propose, bool ahead) {
  if (!features || rows == 0) throw std::runtime_error("DFlash experiment requires committed feature rows");
  if (!plane_.dflash_select) SyncStream();
  const int64_t shape[2] = {int64_t(rows), int64_t(dflash_width_)};
  Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auxiliary.ort_tensor_ = OrtValue::CreateTensor(*memory_info_, const_cast<uint8_t*>(features),
                                                 rows * dflash_width_ * 2, std::span<const int64_t>(shape, 2),
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  Dflash2Drafter::Feed feed{};
  feed.request = const_cast<Request*>(SlotRequestKey(slot));
  feed.aux_row_count = rows;
  feed.first_position = position;
  feed.anchor_token = anchor;
  feed.draft_eligible = true;
  feed.wants_drafts = propose;
  const Dflash2Drafter::Feed::SelectInputs select_inputs = [&](int32_t* destination, std::span<const int32_t> templates,
                                                               void* draft_features) {
    const Qwen4DraftStart draft = PrepareDraftStart(destination, templates, draft_features, features, rows);
    if (plane_.start_draft) {
      plane_.Check(plane_.start_draft(stream_, &draft, ctl_slot(slot)), "start a draft on the device");
      return;
    }
    plane_.Check(plane_.memcpy_d2d(draft_features, features, rows * draft.feature_bytes, stream_),
                 "copy the draft features");
    plane_.Check(plane_.select_draft_inputs(stream_, destination, draft.templates, draft.words, draft.rows,
                                            ctl_slot(slot)),
                 "select the draft inputs on the device");
  };
  if (ahead) feed.select_inputs = &select_inputs;
  std::vector<std::vector<int32_t>> drafts;
  ResetDraftKvRows();
  if (!dflash_->Propose(auxiliary, {&feed, 1}, drafts, nullptr, nullptr, plane_.dflash_select != nullptr))
    throw std::runtime_error("DFlash experiment could not ingest the committed target features");
  if (propose) {
    slot_draft_shared_[slot] = false;
    if (plane_.dflash_select) {
      const bool want_adaptive = (slot == 0 && active_verify_rows_ > 0 && !run_hints_.InWarmup() && !force_reject_);
      if (plane_.dflash_select_req) {
        int64_t packed_req = 0;
        if (want_adaptive) {
          packed_req = -((static_cast<int64_t>(active_rows_rule_mode_ & 0x7) << 28) |
                         (static_cast<int64_t>(active_rows_cost_milli_ & 0xFFF) << 16) |
                         static_cast<int64_t>((active_rows_floor_ << 8) | (active_verify_rows_ & 0xFF)));
          if (!ahead) stage_host_[16] = 0;  // the cycle in flight still delivers its row count there
          active_rows_inflight_ = true;
        } else if (slot == 0 && active_rows_inflight_) {
          packed_req = 1;
          active_rows_inflight_ = false;
        }
        plane_.Check(plane_.dflash_select_req(stream_, dflash_->CandidateIds().GetRawData(),
                                              dflash_->Scores().GetRawData(), ctl_slot(slot),
                                              verify_rows_ - 1, model_.config_->model.dflash2.selector_top_k,
                                              packed_req),
                     "select DFlash drafts on device");
        return;
      }
      if (want_adaptive) {
        const int64_t packed_req = -((static_cast<int64_t>(active_rows_rule_mode_ & 0x7) << 28) |
                                     (static_cast<int64_t>(active_rows_cost_milli_ & 0xFFF) << 16) |
                                     static_cast<int64_t>((active_rows_floor_ << 8) | (active_verify_rows_ & 0xFF)));
        stage_host_[15] = packed_req;
        stage_host_[16] = 0;
        plane_.Check(plane_.memcpy_h2d(ctl_.data() + sizeof(int64_t) * QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD,
                                       stage_host_ + 15, sizeof(int64_t), stream_),
                     "seed adaptive verify rows");
        active_rows_inflight_ = true;
      }
      plane_.Check(plane_.dflash_select(stream_, dflash_->CandidateIds().GetRawData(),
                                        dflash_->Scores().GetRawData(), ctl_slot(slot),
                                        verify_rows_ - 1, model_.config_->model.dflash2.selector_top_k),
                   "select DFlash drafts on device");
      return;
    }
    if (slot == 0 && active_rows_inflight_) ClearActiveVerifyRowsAsync();
    if (drafts.size() != 1 || drafts[0].size() != size_t(verify_rows_ - 1))
      throw std::runtime_error("DFlash experiment returned an incomplete proposal");
    constexpr int slots[7] = {2, 8, 9, 10, 11, 12, 13};
    for (size_t i = 0; i < drafts[0].size(); ++i) {
      const int64_t d = drafts[0][i];
      WriteCtlSlot(slot, slots[i], {&d, 1});
    }
  } else if (slot == 0 && active_rows_inflight_) {
    ClearActiveVerifyRowsAsync();
  }
}

Qwen4DraftStart Qwen4GraphEngine::PrepareDraftStart(int32_t* destination, std::span<const int32_t> templates,
                                                    void* draft_features, const void* features, size_t rows) {
  const size_t bytes = templates.size_bytes();
  constexpr size_t kBufferBytes = size_t{32} << 10;
  if (bytes > kBufferBytes) throw std::logic_error("DFlash draft input templates exceed their buffer");
  if (!draft_inputs_.data()) draft_inputs_ = PlaneHostBuffer(plane_, kDraftInputBuffers * kBufferBytes);
  auto* buffer = reinterpret_cast<uint8_t*>(draft_inputs_.data()) + draft_input_index_ * kBufferBytes;
  draft_input_index_ = (draft_input_index_ + 1) % kDraftInputBuffers;
  std::memcpy(buffer, templates.data(), bytes);
  Qwen4DraftStart draft{};
  draft.features = features;
  draft.draft_features = draft_features;
  draft.feature_bytes = static_cast<size_t>(dflash_width_) * 2;
  draft.inputs = destination;
  draft.templates = buffer;
  draft.words = static_cast<int32_t>(templates.size() / rows);
  draft.rows = static_cast<int32_t>(rows);
  draft.kv_rows = reinterpret_cast<int32_t*>(draft_kv_rows_.data());
  return draft;
}

bool Qwen4GraphEngine::CanDraftAhead() const {
  static const bool enabled = [] {
    bool value = true;
    GetQwen4Env("DRAFT_AHEAD", value);
    // The trace of a draft reports its anchor and its context, which are not known yet.
    const std::string trace = GetEnv("ORT_GENAI_TRACE_SPECULATIVE");
    return value && (trace.empty() || trace.front() != '1');
  }();
  return enabled && dflash_ && plane_.select_draft_inputs && dflash_->CanProposeAhead() && max_batch_ == 1 &&
         (!token_samplers_[0] || SharedNoiseOnDevice()) && !force_reject_ && !run_hints_.InWarmup() &&
         ledger_.Length() + 4 * static_cast<size_t>(verify_rows_) + Qwen4DecodeDevice::kReservedTail <=
             static_cast<size_t>(capacity_);
}

void Qwen4GraphEngine::DraftAhead() {
  drafted_ahead_ = false;
  // The row margin feeds the result of a cycle back into the selection of the next one, which the host does.
  if (!plane_.dflash_select_req || active_rows_margin_ > 0 || !CanDraftAhead()) return;
  DraftSlot(0, slot_inflight_dirs_[0]->auxiliary, static_cast<size_t>(verify_rows_), ledger_.Length(), 0, true, true);
  drafted_ahead_ = true;
}

void Qwen4GraphEngine::BeginDecode(bool run_cycle) {
  const SubmitScope submit{*this};
  drafted_ahead_ = false;
  if (decode_started_) throw std::logic_error("qwen4_graph: decoding already started");
  if (ledger_.Length() == 0) throw std::logic_error("qwen4_graph: BeginDecode before the prompt was ingested");
  decode_started_ = true;
  run_hints_.ExpectPrefillTokens(0);
  SetPendingStateUpdates(0);
  dspine2_deferred_updates_ = 0;
  if (SharedNoiseActive()) {
    const auto& uniform = sampled_draft_callbacks_[0].uniform;
    sample_noise_key_ = 0;
    for (int i = 0; i < 4; ++i) sample_noise_key_ = (sample_noise_key_ << 16) | static_cast<uint64_t>(uniform() * 65536.0f);
  }
  if (tree_mode_) {
    if (fast_) FastHandoff();
    if (!run_cycle) return;
    ReadHostContext();
    const auto last_chunk = slot_dflash_prompt_[0].TakeSavedChunk();
    if (!last_chunk && !force_reject_) throw std::runtime_error("UBTree decode lacks prompt features");
    EnqueueNextTreeStep(d_dflash_prompt_.data(), last_chunk ? last_chunk->rows : 0, last_chunk ? last_chunk->position : 0);
    return;
  }
  if (token_samplers_[0]) {
    if (fast_) FastHandoff();
    if (run_cycle) {
      if (SampledDflashActive(0)) {
        ReadHostContext();
        const auto last_chunk = slot_dflash_prompt_[0].TakeSavedChunk();
        if (!last_chunk) throw std::runtime_error("DFlash sampled decode lacks prompt features");
        DraftSampledSlot(0, d_dflash_prompt_.data(), last_chunk->rows, last_chunk->position, pending_);
      }
      EnqueueSampledStep(0);
    }
    return;
  }
  if (DraftsFromAux()) {
    if (!run_cycle) return;
    FastHandoff();
    const int64_t state[2] = {pending_, static_cast<int64_t>(ledger_.Length())};
    WriteCtl(0, std::span<const int64_t>(state, 2));
    const auto last_chunk = slot_dflash_prompt_[0].TakeSavedChunk();
    if (!last_chunk) throw std::runtime_error("DFlash experiment lacks prompt features");
    Draft(d_dflash_prompt_.data(), last_chunk->rows, last_chunk->position, pending_, true);
    EnqueueFold();
    // A DSpine2 draft needs the states this step commits, so it is never drafted ahead.
    if (dflash_) DraftAhead();
    return;
  }
  if (fold_) {
    if (!run_cycle) return;
    ClearHead();
    SyncStream();
    if (fast_) {
      FastHandoff();
      if (prefill_head_) FastHeadKvPrefill();
    } else if (prefill_head_) {
      HeadPrefillFold();
    }
    FoldFirstDraft();
    EnqueueFold();
    return;
  }
  if (mtp_enabled_ && run_cycle) {
    ClearHead();
    SyncStream();
    if (prefill_head_) HeadPrefill();
  }
  const int64_t state[2] = {pending_, static_cast<int64_t>(ledger_.Length())};
  WriteCtl(0, std::span<const int64_t>(state, 2));
  if (!run_cycle) return;
  if (mtp_enabled_) {
    EnqueueHead(1, d_last_hidden_.data());
    EnqueueVerify();
  } else {
    EnqueueStep();
  }
}

Qwen4CycleRecord Qwen4GraphEngine::WaitCycle() {
  if (!inflight_) throw std::logic_error("qwen4_graph: no cycle in flight");
  slot_seq_[0] = seq_;
  Qwen4CycleRecord result = WaitCycleSlot(0);
  inflight_ = false;
  return result;
}

void Qwen4GraphEngine::WaitForSequence(volatile const int64_t* word, int64_t sequence, int slot) {
  SubmitQueuedWork();
  const auto start = Clock::now();
  uint32_t spins = 0;
  while (*word != sequence) {
#if defined(_MSC_VER) && defined(_M_X64)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
    if (((++spins) & (kStatusRingSpinCheck - 1)) == 0) {
      if (SecondsSince(start) > 1.0) {
        if (const int64_t bits = ReadCtlSlot(slot, 5); bits != 0) {
          throw std::runtime_error("qwen4_graph: device error bits " + std::to_string(bits) +
                                   " while waiting for the cycle record (slot " + std::to_string(slot) + ")");
        }
      }
      if (SecondsSince(start) > 180.0) throw std::runtime_error("qwen4_graph: timeout waiting for the cycle record");
      std::this_thread::yield();
    }
  }
  std::atomic_thread_fence(std::memory_order_acquire);
}

Qwen4CycleRecord Qwen4GraphEngine::WaitCycleSlot(int slot_idx) {
  if (tree_mode_ && max_batch_ > 1) return WaitBatchTree(slot_idx);
  if (slot_idx == 0 && tree_inflight_) return WaitTreeStep();
  if (sampled_inflight_[slot_idx]) return WaitSampledStep(slot_idx);
  const uint64_t expected_seq = slot_seq_[slot_idx];
  const size_t ring_offset = ((expected_seq - 1) % kRing) * 8;
  volatile const int64_t* record = result_ring_slot(slot_idx) + ring_offset;
  WaitForSequence(record, static_cast<int64_t>(expected_seq), slot_idx);
  const bool had_active_rows = (slot_idx == 0) && active_rows_readback_inflight_;
  const int64_t selected_raw = had_active_rows ? *static_cast<volatile const int64_t*>(stage_host_ + 16) : 0;
  if (slot_idx == 0) active_rows_readback_inflight_ = false;
  if (slot_idx == 0 && !plane_.dflash_select_req) ClearActiveVerifyRowsAsync();
  Qwen4CycleRecord result;
  const uint64_t raw1 = static_cast<uint64_t>(record[1]);
  const uint64_t raw2 = static_cast<uint64_t>(record[2]);
  const uint64_t raw3 = static_cast<uint64_t>(record[3]);
  const uint64_t raw5 = static_cast<uint64_t>(record[5]);
  const uint64_t raw7 = static_cast<uint64_t>(record[7]);
  result.pred0 = static_cast<int64_t>(static_cast<int32_t>(raw1 & 0xFFFFFFFFu));
  result.pred1 = static_cast<int64_t>(static_cast<int32_t>(raw2 & 0xFFFFFFFFu));
  const int64_t acc_count = mtp_enabled_ ? static_cast<int64_t>(static_cast<int32_t>(raw3 & 0xFFFFFFFFu)) : 0;
  result.accepted = acc_count > 0;
  result.accepted_count = static_cast<int>(acc_count);
  result.proposed_count = mtp_enabled_ ? (verify_rows_ - 1) : 1;
  result.draft_forward_count = DraftsFromAux() ? 1 : result.proposed_count;
  result.draft_forward_shared = DraftsFromAux() && slot_draft_shared_[slot_idx];
  result.target_forward_group = slot_target_group_[slot_idx];
  const int64_t status = record[4];
  result.new_pending = static_cast<int64_t>(static_cast<int32_t>(raw5 & 0xFFFFFFFFu));
  result.new_length = record[6];
  if (verify_rows_ >= 3) {
    result.pred2 = static_cast<int64_t>(static_cast<int32_t>(raw7 & 0xFFFFFFFFu));
    result.pred3 = static_cast<int64_t>(static_cast<int32_t>(raw7 >> 32));
  }
  if (verify_rows_ >= 5) {
    result.pred4 = static_cast<int64_t>(static_cast<int32_t>(raw1 >> 32));
    result.pred5 = static_cast<int64_t>(static_cast<int32_t>(raw2 >> 32));
    result.pred6 = static_cast<int64_t>(static_cast<int32_t>(raw3 >> 32));
    result.pred7 = static_cast<int64_t>(static_cast<int32_t>(raw5 >> 32));
  }
  if (status != 0) CheckDeviceStatus("decode", slot_inflight_dirs_[slot_idx]);
  if (had_active_rows && active_rows_stats_enabled_) {
    const int selected_rows =
        (selected_raw >= 2 && selected_raw <= verify_rows_) ? static_cast<int>(selected_raw) : verify_rows_;
    ++active_rows_stats_.cycles;
    active_rows_stats_.selected_rows += static_cast<size_t>(selected_rows);
    if (selected_rows < verify_rows_) ++active_rows_stats_.trimmed_cycles;
    if (result.TokenCount() < static_cast<size_t>(selected_rows)) ++active_rows_stats_.rejected_cycles;
  }
  if (slot_idx == 0 && active_verify_rows_ > 0 && active_rows_margin_ > 0) {
    const int selected_rows = (had_active_rows && selected_raw >= 2 && selected_raw <= verify_rows_)
                                  ? static_cast<int>(selected_raw)
                                  : verify_rows_;
    active_verify_rows_ = NextQwen4ActiveVerifyRows(static_cast<int>(result.TokenCount()), selected_rows,
                                                    active_rows_margin_, active_rows_floor_, verify_rows_);
  }
  return result;
}

void Qwen4GraphEngine::BeginDecodeSlot(size_t slot_idx, bool want_more) {
  const SubmitScope submit{*this};
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen4_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    BeginDecode(want_more);
    return;
  }
  const int s = static_cast<int>(slot_idx);
  if (slot_decode_started_[s]) throw std::logic_error("qwen4_graph: slot decoding already started");
  if (slot_ledgers_[s].Length() == 0) throw std::logic_error("qwen4_graph: BeginDecodeSlot before prompt was ingested");
  slot_decode_started_[s] = true;
  run_hints_.ExpectPrefillTokens(slot_idx, 0);
  if (s == 0) decode_started_ = true;
  if (!want_more) {
    MuteSlot(s);
    return;
  }
  FastHandoff(slot_idx);
  const int prompt_bank = slot_ledgers_[s].Bank();
  if (prompt_bank != bank_phase_) {
    for (const auto& [name, dst] : banks_[bank_phase_].tensors) {
      const size_t bytes = bank_slot_bytes_.at(name);
      const size_t offset = static_cast<size_t>(s) * bytes;
      plane_.Check(plane_.memcpy_d2d(dst->ptr + offset, banks_[prompt_bank].tensors.at(name)->ptr + offset, bytes, stream_),
                   "hand off slot prompt bank");
    }
  }
  const int64_t state[4] = {slot_pending_[s], static_cast<int64_t>(slot_ledgers_[s].Length()), 0, 0};
  slot_muted_[s] = false;
  WriteCtlSlot(s, 0, std::span<const int64_t>(state, 4));
  if (tree_mode_) {
    slot_ledgers_[s].SetBank(bank_phase_);
    SetSlotPendingStateUpdates(s, 0);
    BeginBatchTreeSlot(s);
  } else if (dflash_ && !token_samplers_[s]) {
    const auto last_chunk = slot_dflash_prompt_[s].TakeSavedChunk();
    if (!last_chunk) throw std::runtime_error("DFlash experiment lacks slot prompt features");
    DraftSlot(s, d_dflash_prompt_slot(s), last_chunk->rows, last_chunk->position, slot_pending_[s], true);
  } else if (SampledDflashActive(s)) {
    const auto last_chunk = slot_dflash_prompt_[s].TakeSavedChunk();
    if (!last_chunk) throw std::runtime_error("DFlash sampled decode lacks slot prompt features");
    DraftSampledSlot(s, d_dflash_prompt_slot(s), last_chunk->rows, last_chunk->position, slot_pending_[s]);
  }
}

void Qwen4GraphEngine::DraftDeferredSlots(std::span<const size_t> active_slots) {
  if (!dflash_) return;
  for (const size_t slot_idx : active_slots) {
    const int s = static_cast<int>(slot_idx);
    if (slot_deferred_aux_rows_[s] == 0) continue;
    if (token_samplers_[s]) {
      if (SampledDflashActive(s)) {
        DraftSampledSlot(s, d_dflash_step_aux_slot(s), slot_deferred_aux_rows_[s], slot_deferred_aux_pos_[s],
                         slot_pending_[s]);
      }
      slot_deferred_aux_rows_[s] = 0;
      continue;
    }
    DraftSlot(s, d_dflash_step_aux_slot(s), slot_deferred_aux_rows_[s], slot_deferred_aux_pos_[s], slot_pending_[s], true);
    slot_deferred_aux_rows_[s] = 0;
  }
}

void Qwen4GraphEngine::EnqueueBatchDecode(std::span<const size_t> active_slots) {
  const SubmitScope submit{*this};
  if (active_slots.empty()) return;
  if (tree_mode_ && max_batch_ > 1) {
    EnqueueBatchTrees(active_slots);
    return;
  }
  if (max_batch_ == 1 && active_slots.size() == 1 && active_slots[0] == 0) {
    if (token_samplers_[0])
      EnqueueSampledStep(0);
    else
      EnqueueFold();
    return;
  }
  std::array<bool, kMaxBatch> active{};
  size_t max_needed_pos = 0;
  for (const size_t s : active_slots) {
    if (s >= static_cast<size_t>(max_batch_) || active[s]) {
      throw std::invalid_argument("qwen4_graph: invalid or duplicate active decode slot");
    }
    active[s] = true;
    slot_ledgers_[s].RequireRoom(verify_rows_, "the next verify step");
    max_needed_pos = std::max(max_needed_pos, slot_ledgers_[s].Length() + static_cast<size_t>(verify_rows_) + 16);
  }
  EnsureStoreKvCapacity(max_needed_pos);
  DraftDeferredSlots(active_slots);
  for (const size_t s : active_slots) {
    EnsureSlotKvPhysicalCapacity(static_cast<int>(s),
                                 slot_ledgers_[s].Length() + static_cast<size_t>(verify_rows_) + 16);
    if (token_samplers_[s]) {
      active[s] = false;
      EnqueueSampledStep(static_cast<int>(s));
    }
  }
  if (force_reject_) {
    SyncStream();
    constexpr int kDraftCtlSlots[7] = {2, 8, 9, 10, 11, 12, 13};
    for (const size_t slot_idx : active_slots) {
      const int s = static_cast<int>(slot_idx);
      for (int d = 0; d < verify_rows_ - 1 && d < 7; ++d) {
        const int w = kDraftCtlSlots[d];
        const int64_t forced = (ReadCtlSlot(s, w) + 1) % vocab_;
        WriteCtlSlot(s, w, {&forced, 1});
      }
    }
  }
  for (int first = 0; first < max_batch_;) {
    if (!active[first]) {
      ++first;
      continue;
    }
    int end = first + 1;
    while (end < max_batch_) {
      if (active[end]) {
        ++end;
        continue;
      }
      int probe = end;
      while (probe < max_batch_ && !active[probe] && slot_muted_[probe]) {
        ++probe;
      }
      if (probe < max_batch_ && active[probe]) {
        end = probe + 1;
      } else {
        break;
      }
    }
    for (int s = first; s < end; ++s) {
      if (!active[s]) ResetSlotIndexLengths(s);
    }
    const int batch = end - first;
    struct BatchFoldPrep {
      Qwen4PlaneFinishFoldAsyncFn finish;
      void* job{};
      ~BatchFoldPrep() {
        if (job) static_cast<void>(finish(job));
      }
    } async_prep{plane_.finish_fold_async};
    if (active_slots.size() == 1 && batch == 1 && verify_ple_ready_) {
      const RowInputs& in = inputs_[verify_rows_ - 1];
      plane_.Check(plane_.prep_fold_async(stream_, params_dev_.data(), verify_rows_, ctx_commit_slot(first),
                                          ctx_a_slot(first), in.input_ids, in.position_ids, in.committed,
                                          past_pos_slot(first), ctl_slot(first), mapped_verify_ple_.data(),
                                          verify_ple_ready_, &async_prep.job),
                   "start the staged fold rows");
      if (in.inputs_embeds) {
        plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, verify_rows_);
      }
    } else {
      PrepBatch(batch, first);
    }
    Direction& d = BatchDirection(first, batch, bank_phase_);
    Qwen4SlotMask mask = 0;
    for (int s = first; s < end; ++s) {
      if (active[s]) mask |= Qwen4SlotBit(static_cast<size_t>(s));
    }
    RunTarget(d, nullptr, mask);
    if (log_live_batch_runs_ && g_log.enabled) {
      Log("qwen4_graph") << "live target run: first_slot=" << first << " slots=" << batch
                         << " active_mask=" << mask << " status_count=" << d.status_count
                         << " single_slot_status_count=" << status_count_ << std::endl;
    }
    if (async_prep.job) {
      plane_.Check(plane_.finish_fold_async(std::exchange(async_prep.job, nullptr)), "finish the staged fold rows");
    }
    last_hidden_ptr_ = d.hidden;
    for (int s = first; s < end; ++s) {
      if (active[s]) {
        slot_inflight_dirs_[s] = &d;
        slot_target_group_[s] = static_cast<size_t>(first);
      }
    }
    first = end;
  }
  for (const size_t s : active_slots) {
    ++slot_seq_[s];
    if (s == 0) seq_ = slot_seq_[0];
  }
  inflight_ = true;
}

void Qwen4GraphEngine::WaitBatchDecode(std::span<const size_t> active_slots,
                                       std::span<Qwen4CycleRecord> records) {
  if (!inflight_) throw std::logic_error("qwen4_graph: no batch cycle in flight");
  if (records.size() < active_slots.size()) {
    throw std::invalid_argument("qwen4_graph: insufficient record buffer for WaitBatchDecode");
  }
  for (size_t i = 0; i < active_slots.size(); ++i) {
    records[i] = WaitCycleSlot(static_cast<int>(active_slots[i]));
  }
  inflight_ = false;
}

void Qwen4GraphEngine::AdvanceBatchDecode(std::span<const size_t> active_slots,
                                          std::span<const Qwen4CycleRecord> records,
                                          std::span<const Qwen4DecodeContinuation> continuation,
                                          bool defer_next_cycle) {
  const SubmitScope submit{*this};
  if (max_batch_ == 1 && !defer_next_cycle && active_slots.size() == 1 && active_slots[0] == 0) {
    Advance(records[0], continuation[0] == Qwen4DecodeContinuation::LookAhead);
    return;
  }
  const int prev_bank = bank_phase_;
  std::vector<size_t> next_active_slots;
  std::vector<size_t> next_active_indices;
  next_active_slots.reserve(active_slots.size());
  next_active_indices.reserve(active_slots.size());

  std::array<const void*, kMaxBatch> replay_descs{};
  std::array<int, kMaxBatch> replay_kepts{};
  int replay_slot_count = 0;
  // The next target pass of a tree slot applies its pending recurrent and convolution updates itself.
  const bool defers = DefersTreeSlots();
  const int fast_count = defers ? 0 : replay_fast_count_;
  const int generic_count = replay_generic_count_ - (defers ? replay_deferred_generic_count_ : 0);
  const int fast_blocks = defers ? 1 : replay_fast_blocks_;
  const size_t skipped_descs = defers ? static_cast<size_t>(replay_fast_count_) * sizeof(Qwen4StateReplayDesc) : 0;
  for (size_t i = 0; i < active_slots.size(); ++i) {
    const int s = static_cast<int>(active_slots[i]);
    const size_t step = records[i].TokenCount();
    // The target itself writes the state after its last row, so a step that keeps every row has nothing to replay.
    size_t step_rows = static_cast<size_t>(verify_rows_);
    if (tree_mode_ && max_batch_ > 1) {
      auto& tree = batch_trees_[s];
      step_rows = static_cast<size_t>(tree.rows_per_slot);
      SetSlotPendingStateUpdates(s, static_cast<int>(step));
      const bool keep_features = continuation[i] != Qwen4DecodeContinuation::Stop;
      CommitTreePath(prev_bank, s, slot_ledgers_[s].Length(), tree.path, keep_features);
      tree.prompt_features = false;
      tree.feature_rows = keep_features ? step : 0;
      tree.feature_position = slot_ledgers_[s].Length();
    }
    if (deferral_active_) {
      CommitStateUpdates(prev_bank, step);
    } else if (compact_state_updates_ && step < step_rows && fast_count + generic_count > 0) {
      if (plane_.replay_state_updates_batched || defers) {
        replay_descs[replay_slot_count] = slot_replay_descs_dev_[prev_bank % 2][s].data() + skipped_descs;
        replay_kepts[replay_slot_count] = static_cast<int>(step);
        ++replay_slot_count;
      } else {
        ReplayStateUpdatesSlot(prev_bank, s, step);
      }
    }
    slot_ledgers_[s].Advance(step);
    slot_ledgers_[s].CheckDeviceLength(records[i].new_length);
    slot_pending_[s] = static_cast<int32_t>(records[i].new_pending);
    if (s == 0) {
      ledger_ = slot_ledgers_[0];
      pending_ = slot_pending_[0];
    }
    if (continuation[i] == Qwen4DecodeContinuation::LookAhead) {
      next_active_slots.push_back(active_slots[i]);
      next_active_indices.push_back(i);
    } else if (continuation[i] == Qwen4DecodeContinuation::Stop) {
      SetSlotPendingStateUpdates(s, -1);
      MuteSlot(s);
    }
  }
  if (replay_slot_count > 0) {
    if (replay_slot_count == 1 || !plane_.replay_state_updates_batched) {
      for (int i = 0; i < replay_slot_count; ++i) {
        plane_.Check(plane_.replay_state_updates(stream_, replay_descs[i], fast_count, generic_count, fast_blocks,
                                                 replay_kepts[i]),
                     "replay compact state updates");
      }
    } else {
      plane_.Check(plane_.replay_state_updates_batched(stream_, replay_descs.data(), replay_kepts.data(),
                                                       replay_slot_count, fast_count, generic_count, fast_blocks),
                   "replay batched compact state updates");
    }
  }
  bank_phase_ = (bank_phase_ + 1) % num_banks_;
  if (tree_mode_ && max_batch_ > 1) {
    if (!defer_next_cycle) EnqueueBatchDecode(next_active_slots);
    return;
  }
  if (next_active_slots.empty()) {
    return;
  }
  if (defer_next_cycle) {
    if (dflash_) {
      for (const size_t idx : next_active_indices) {
        const int s = static_cast<int>(active_slots[idx]);
        if (token_samplers_[s] && !SampledDflashActive(s)) continue;
        const size_t step = records[idx].TokenCount();
        slot_deferred_aux_rows_[s] = step;
        slot_deferred_aux_pos_[s] = slot_ledgers_[s].Length() - step;
      }
      SyncStream();
    }
    return;
  }
  if (dflash_) {
    for (const size_t idx : next_active_indices) {
      const int s = static_cast<int>(active_slots[idx]);
      if (!SampledDflashActive(s)) continue;
      const size_t step = records[idx].TokenCount();
      DraftSampledSlot(s, d_dflash_step_aux_slot(s), step, slot_ledgers_[s].Length() - step, slot_pending_[s]);
    }
  }
  if (dflash_ && std::any_of(next_active_slots.begin(), next_active_slots.end(),
                             [this](size_t s) { return !token_samplers_[s]; })) {
    if (!plane_.dflash_select) SyncStream();
    const size_t total_aux_rows = static_cast<size_t>(max_batch_ * verify_rows_);
    const int64_t aux_shape[2] = {static_cast<int64_t>(total_aux_rows), static_cast<int64_t>(dflash_width_)};
    Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    auxiliary.ort_tensor_ = OrtValue::CreateTensor(
        *memory_info_, d_dflash_step_aux_.data(), total_aux_rows * dflash_width_ * 2,
        std::span<const int64_t>(aux_shape, 2), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    std::vector<Dflash2Drafter::Feed> feeds;
    std::vector<size_t> draft_slots;
    feeds.reserve(next_active_indices.size());
    for (const size_t idx : next_active_indices) {
      const int s = static_cast<int>(active_slots[idx]);
      if (token_samplers_[s]) continue;
      const size_t step = records[idx].TokenCount();
      Dflash2Drafter::Feed feed{};
      feed.request = const_cast<Request*>(SlotRequestKey(s));
      feed.aux_row_begin = static_cast<size_t>(s * verify_rows_);
      feed.aux_row_count = step;
      feed.first_position = slot_ledgers_[s].Length() - step;
      feed.anchor_token = slot_pending_[s];
      feed.draft_eligible = true;
      feed.wants_drafts = true;
      feeds.push_back(feed);
      draft_slots.push_back(static_cast<size_t>(s));
    }
    std::vector<std::vector<int32_t>> drafts;
    if (!dflash_->Propose(auxiliary, feeds, drafts, nullptr, nullptr, plane_.dflash_select != nullptr)) {
      throw std::runtime_error("DFlash experiment could not ingest batched target features");
    }
    const int num_spec = verify_rows_ - 1;
    const int top_k = model_.config_->model.dflash2.selector_top_k;
    for (size_t f_idx = 0; f_idx < draft_slots.size(); ++f_idx) {
      const int s = static_cast<int>(draft_slots[f_idx]);
      slot_draft_shared_[s] = true;
      if (plane_.dflash_select) {
        const int32_t* cand_ptr =
            static_cast<const int32_t*>(dflash_->CandidateIds().GetRawData()) + f_idx * num_spec * top_k;
        const float* score_ptr =
            static_cast<const float*>(dflash_->Scores().GetRawData()) + f_idx * num_spec * top_k * top_k;
        plane_.Check(plane_.dflash_select(stream_, cand_ptr, score_ptr, ctl_slot(s), num_spec, top_k),
                     "select batched DFlash drafts on device");
      } else {
        constexpr int slots[7] = {2, 8, 9, 10, 11, 12, 13};
        for (size_t j = 0; j < drafts[f_idx].size(); ++j) {
          const int64_t d_val = drafts[f_idx][j];
          WriteCtlSlot(s, slots[j], {&d_val, 1});
        }
      }
    }
  }
  EnqueueBatchDecode(next_active_slots);
}

void Qwen4GraphEngine::Advance(const Qwen4CycleRecord& record, bool want_more) {
  const SubmitScope submit{*this};
  const int prev_bank = ledger_.Bank();
  const size_t step = record.TokenCount();
  if (tree_mode_) {
    // Compact the accepted path into a prefix, then keep its transitions (a full chain keeps the graph's own state). A
    // linear step already has its token in row 0, and the graph pooled the index block that token closed: its capture is
    // then the finished index key, not the raw key a tree step captures.
    const bool linear = tree_path_.empty();
    const bool drafted = std::exchange(drafted_ahead_, false) && want_more && !linear && tree_path_complete_;
    if (!linear) CommitTreePath(prev_bank, ledger_.Length(), /*with_features=*/!drafted);
    if (!drafted) SubmitQueuedWork();  // the GPU is idle
    CommitStateUpdates(prev_bank, step, /*host_rows_follow=*/!linear && want_more);
    ledger_.Advance(step);
    ledger_.CheckDeviceLength(record.new_length);
    pending_ = slot_pending_[0] = static_cast<int32_t>(record.new_pending);
    if (!want_more) {
      if (host_state_ahead_) WriteHostState();
      return;
    }
    if (drafted) {
      dflash_->CommitAhead(SlotRequestKey(0), ledger_.Length());
      EnqueueTreeStep(/*device_rows=*/true);
    } else {
      EnqueueNextTreeStep(dirs_[verify_rows_ - 1][prev_bank].auxiliary, step, ledger_.Length() - step);
    }
    return;
  }
  // The DFlash2 drafter does not read the recurrent states, so a DFlash2 step launches it first: the device drafts while
  // the host enqueues the state updates. A DSpine2 drafter reads the committed states, so its step commits them first.
  const bool commit_after_draft = dflash_ && want_more && (!token_samplers_[0] || SampledDflashActive(0));
  if (!commit_after_draft)
    CommitStateUpdates(prev_bank, step, /*host_rows_follow=*/dspine2_ && want_more && SampledDflashActive(0));
  ledger_.Advance(step);
  ledger_.CheckDeviceLength(record.new_length);
  if (token_samplers_[0]) {
    pending_ = slot_pending_[0] = static_cast<int32_t>(record.new_pending);
    if (want_more) {
      if (SampledDflashActive(0)) {
        DraftSampledSlot(0, slot_inflight_dirs_[0]->auxiliary, step, ledger_.Length() - step, pending_);
        if (commit_after_draft) {
          CommitStateUpdates(prev_bank, step, /*host_rows_follow=*/!sampled_draft_tokens_[0].empty());
        }
      }
      EnqueueSampledStep(0);
    } else if (host_state_ahead_) {
      WriteHostState();
    }
    return;
  }
  if (fold_) head_length_ += static_cast<int>(step);
  if (suffix_lookup_mode_ > 0) {
    const int64_t preds[7] = {record.pred0, record.pred1, record.pred2, record.pred3,
                              record.pred4, record.pred5, record.pred6};
    suffix_drafter_.AppendToken(static_cast<int32_t>(pending_));
    for (int i = 0; i < record.accepted_count && i < 7; ++i) {
      suffix_drafter_.AppendToken(static_cast<int32_t>(preds[i]));
    }
    pending_ = static_cast<int32_t>(record.new_pending);
  }
  if (!want_more) return;
  if (dspine2_) {
    pending_ = static_cast<int32_t>(record.new_pending);
    Draft(slot_inflight_dirs_[0]->auxiliary, step, ledger_.Length() - step, pending_, true);
    SubmitQueuedWork();  // the GPU is idle
    EnqueueFold();
    return;
  }
  if (dflash_) {
    pending_ = static_cast<int32_t>(record.new_pending);
    if (std::exchange(drafted_ahead_, false)) {
      dflash_->CommitAhead(SlotRequestKey(0), ledger_.Length());
    } else {
      Draft(slot_inflight_dirs_[0]->auxiliary, step, ledger_.Length() - step, pending_, true);
      SubmitQueuedWork();  // the GPU is idle: it drafts while the host queues the next step
    }
    CommitStateUpdates(prev_bank, step);
    if (!force_reject_ && !run_hints_.InWarmup() &&
        (suffix_lookup_mode_ == 1 || suffix_lookup_mode_ == 3 ||
         (suffix_lookup_mode_ == 2 && !record.accepted))) {
      int32_t lookup_drafts[7] = {-1, -1, -1, -1, -1, -1, -1};
      const int max_d = verify_rows_ - 1;
      const int min_ng = (suffix_lookup_mode_ == 1) ? 3 : (!record.accepted ? 4 : 5);
      const int n_d = suffix_drafter_.ProposeDrafts(pending_, max_d, lookup_drafts, min_ng);
      if (n_d >= max_d && max_d == 7) {
        // Enqueue async H2D overwrite onto stream_ right after DflashSelect with ZERO SyncStream() stall.
        stage_host_[0] = lookup_drafts[0];
        for (int i = 1; i < 7; ++i) {
          stage_host_[i] = lookup_drafts[i];
        }
        stage_host_[7] = verify_rows_;
        plane_.Check(plane_.memcpy_h2d(ctl_.data() + 8 * 2, stage_host_ + 0, sizeof(int64_t), stream_),
                     "write suffix draft 0");
        plane_.Check(plane_.memcpy_h2d(ctl_.data() + 8 * 8, stage_host_ + 1, 7 * sizeof(int64_t), stream_),
                     "write suffix drafts 1..6 + active_rows");
      }
    }
    EnqueueFold();
    DraftAhead();
    return;
  }
  if (fold_) {
    if (suffix_lookup_mode_ == 1 || (suffix_lookup_mode_ == 2 && !record.accepted)) {
      int32_t lookup_drafts[7] = {-1, -1, -1, -1, -1, -1, -1};
      constexpr int kDraftCtlSlots[7] = {2, 8, 9, 10, 11, 12, 13};
      const int max_d = verify_rows_ - 1;
      const int n_d = suffix_drafter_.ProposeDrafts(static_cast<int32_t>(record.new_pending), max_d, lookup_drafts, 3);
      for (int i = 0; i < n_d && i < verify_rows_ - 1 && i < 7; ++i) {
        const int64_t di = lookup_drafts[i];
        WriteCtl(kDraftCtlSlots[i], {&di, 1});
      }
    }
    head_cur_ = ledger_.Bank();
    EnqueueFold();
    return;
  }
  if (mtp_enabled_) {
    EnqueueHead(record.accepted ? 2 : 1, last_hidden_ptr_);
    EnqueueVerify();
  } else {
    EnqueueStep();
  }
}

void Qwen4GraphEngine::Warmup() {
  if (!elastic_store_kv_.empty() || !elastic_shared_index_.empty()) {
    const uint64_t warm_free = (640ULL << 20);
    EnsureExpertFreeVram(0, warm_free);
  }
  // Touch every (rows, phase) and head direction for first-use costs and capture. Later offloaded warmups stay eager.
  // The Runs of the warmup carry ep.cuda.qmoe_in_warmup (and ORT_QMOE_IN_WARMUP) and, from here on, every Run of the
  // engine asks for deterministic MoE tactics: the engine keeps that state and publishes it around each Run only
  // (qwen4_ort_env.h), also when this throws.
  const WarmupFlag warmup_flag{run_hints_};
  // The device embedding gather does not bound-check, so every dummy id must stay inside the vocabulary.
  const auto warm_token = [this](int64_t id) { return static_cast<int32_t>(id % std::max(vocab_, 1)); };
  const int R = fold_ ? verify_rows_ : 2;
  const int max_prompt = capacity_ - Qwen4DecodeDevice::kReservedTail - (R + 1);
  if (max_prompt < R) return;
  const bool target_captures_graph = IsGraphCaptureEnabled(model_.config_->model.decoder.session_options);
  if (fast_ && fast_->unified) {
    const int warm_len = std::min<int>({fast_->chunk, 512, max_prompt});
    if (warm_len >= 2) {
      std::vector<int32_t> prompt(warm_len, warm_token(1000));
      FastAppend(prompt);
      ClearHead();
      SyncStream();
      FastHandoff();
      if (prefill_head_) FastHeadKvPrefill();
      SyncStream();
      Reset();
    }
  }
  const int runs_per_phase = Qwen4WarmupRuns(target_captures_graph);
  int dummy_tok = 1000;
  for (int run = 0; run < runs_per_phase; ++run) {
    for (int phase = 0; phase < num_banks_; ++phase) {
      if (ledger_.Length() + static_cast<size_t>(R) > static_cast<size_t>(max_prompt)) {
        Reset();
      }
      ledger_.SetBank(phase);
      std::vector<int32_t> dummy(R);
      for (int i = 0; i < R; ++i) dummy[i] = warm_token(dummy_tok++);
      StepPrefill(dummy);  // S=R target ids; fold: the muted cycle graphs
    }
  }
  if (fold_) {
    const auto& q = model_.config_->model.qwen4_graph;
    const bool head_captures_graph =
        Qwen4HeadR2CapturesGraph(model_.config_->model.decoder.session_options, q.fold.head_r2.session_options);
    const int runs_per_head_phase = Qwen4WarmupRuns(head_captures_graph);
    ClearHead();
    SyncStream();
    int head_dummy_tok = 1000;
    for (int run = 0; run < runs_per_head_phase; ++run) {
      for (int phase = 0; phase < num_banks_; ++phase) {
        // A reset for the capacity restarts the ring at phase 0; pick the phase explicitly so that each one is run
        // exactly runs_per_head_phase times whatever kv_capacity is.
        if (head_length_ + 2 > capacity_) {
          ClearHead();
          SyncStream();
        }
        head_cur_ = phase;
        const int64_t tokens[2] = {warm_token(head_dummy_tok), warm_token(head_dummy_tok)},
                      positions[2] = {head_length_ + 1, head_length_ + 2};
        ++head_dummy_tok;
        CallHeadR2(tokens, positions, d_last_hidden_.data(), d_last_hidden_.data(), 1);
      }
    }
    SyncStream();
    if (ReadCtl(5) != 0) CheckDeviceStatus("warmup (head)", nullptr);
    ClearHead();
    SyncStream();
    if (fast_ && !fast_->unified) {
      // dense / head-KV shapes: arena growth and first-use costs of the prefill sessions (one dummy prompt per length)
      std::mt19937 rng(12345);
      for (int length : model_.config_->model.qwen4_graph.prefill.warmup_lengths) {
        if (length < 2 || length > max_prompt) continue;
        Reset();
        std::vector<int32_t> prompt(length);
        for (auto& t : prompt) t = warm_token(1000 + rng() % 199000);
        FastAppend(prompt);
        ClearHead();
        SyncStream();
        FastHandoff();
        if (prefill_head_) FastHeadKvPrefill();
        SyncStream();
      }
    }
    Reset();
    return;
  }
  const size_t max_usable = static_cast<size_t>(capacity_ - Qwen4DecodeDevice::kReservedTail);
  for (int i = 0; i < 24; ++i) {  // S=1 target ids
    const int target_phase = i % num_banks_;
    if (ledger_.Length() == 0 || ledger_.Length() + 1 > max_usable) {
      Reset();
      const std::vector<int32_t> pair = {warm_token(1000 + i), warm_token(1001 + i)};
      StepPrefill(pair);
    }
    ledger_.SetBank(target_phase);
    const int64_t state[2] = {pending_, static_cast<int64_t>(ledger_.Length())};
    WriteCtl(0, std::span<const int64_t>(state, 2));
    EnqueueStep();
    WaitCycle();
    ledger_.Advance(1);
  }
  if (mtp_enabled_) {
    ClearHead();
    SyncStream();
    for (int i = 0; i < 24; ++i) {
      if (head_length_ + 1 > capacity_) {
        ClearHead();
        SyncStream();
      }
      EnqueueHead(1, d_last_hidden_.data());
    }
    for (int i = 0; i < 24; ++i) {
      if (head_length_ + 2 > capacity_) {
        ClearHead();
        SyncStream();
      }
      EnqueueHead(2, d_last_hidden_.data());
    }
    SyncStream();
    if (ReadCtl(5) != 0) CheckDeviceStatus("warmup", nullptr);
  }
  Reset();
}

// ------------------------------------------------------------------------------------------------
// Model
// ------------------------------------------------------------------------------------------------
Config::SessionOptions ResolveQwen4AuxiliarySessionOptions(const Config::SessionOptions& parent,
                                                           const std::optional<Config::SessionOptions>& configured,
                                                           bool inherit) {
  Config::SessionOptions options = configured.value_or(Config::SessionOptions{});
  for (const auto& po : options.provider_options) {
    if (std::find(options.providers.begin(), options.providers.end(), po.name) == options.providers.end()) {
      options.providers.push_back(po.name);
    }
  }
  if (inherit) {
    InheritSessionOptionsFromParent(parent, options);
    return options;
  }
  if (options.providers.empty()) {
    options.providers = parent.providers;
  }
  for (const auto& parent_provider : parent.provider_options) {
    if (std::find(options.providers.begin(), options.providers.end(), parent_provider.name) == options.providers.end()) {
      options.providers.push_back(parent_provider.name);
    }
    auto child_provider = std::find_if(options.provider_options.begin(), options.provider_options.end(),
                                       [&parent_provider](const Config::ProviderOptions& provider) {
                                         return provider.name == parent_provider.name;
                                       });
    if (child_provider == options.provider_options.end()) {
      options.provider_options.push_back(
          Config::ProviderOptions{parent_provider.name, {}, parent_provider.device_filtering_options});
      child_provider = std::prev(options.provider_options.end());
    } else if (!child_provider->device_filtering_options) {
      child_provider->device_filtering_options = parent_provider.device_filtering_options;
    }
    for (const auto& parent_option : parent_provider.options) {
      if (parent_option.first == "enable_cuda_graph" || parent_option.first == "enable_graph_capture" ||
          parent_option.first == "enableGraphCapture") {
        continue;
      }
      const bool overridden = std::any_of(child_provider->options.begin(), child_provider->options.end(),
                                          [&parent_option](const Config::NamedString& option) {
                                            return option.first == parent_option.first;
                                          });
      if (!overridden) {
        child_provider->options.push_back(parent_option);
      }
    }
  }
  return options;
}

bool Qwen4HeadR2CapturesGraph(const Config::SessionOptions& decoder,
                              const std::optional<Config::SessionOptions>& head_r2) {
  return IsGraphCaptureEnabled(ResolveQwen4AuxiliarySessionOptions(decoder, head_r2, /*inherit=*/true));
}

Qwen4EmbeddingFormat RequireQwen4PackageSupportedByPlane(const Qwen4Plane& plane, const Config& config,
                                                         const std::filesystem::path& model_folder) {
  // EnqueueFold prepares the rows of a verify step with one negative-pos_add call; a library without the batch would prepare
  // the first row and leave the others stale, so a package with the fold stack needs the capability.
  if (config.model.qwen4_graph.fold.enabled) {
    plane.RequireCapabilities(QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH,
                              "the folded MTP verify path (model.qwen4_graph.fold)");
  }
  // The batched prep entry point (qwen4_plane_prep_batched) prepares the rows of every slot of a step with explicit row and
  // batch arguments and the n-gram contexts of slot s at word s * QWEN4_PLANE_CTX_WORDS_PER_SLOT (ctx_slot_stride), which
  // is where SpeculativePrefixCommit reads them; only the packages that run several slots need it.
  if (ResolveQwen4MaxBatchSize(config) > 1) {
    plane.RequireCapabilities(QWEN4_PLANE_CAP_BATCHED_PREP | QWEN4_PLANE_CAP_CTX_SLOT_STRIDE,
                              "several request slots (model.qwen4_graph.max_batch_size > 1)");
  }
  const std::filesystem::path ple_table_path = model_folder / config.model.qwen4_graph.ple_table;
  RequireQwen4PleTableSupported(plane, ParseQwen4PleDescription(ple_table_path), ple_table_path);
  if (config.model.embedding.filename.empty()) return Qwen4EmbeddingFormat::kNone;
  const std::filesystem::path embed_data_path = model_folder / (config.model.embedding.filename + ".data");
  std::error_code size_error;
  const auto embed_file_bytes = std::filesystem::file_size(embed_data_path, size_error);
  if (size_error) return Qwen4EmbeddingFormat::kNone;
  return SelectQwen4EmbeddingFormat(plane, embed_data_path, static_cast<size_t>(embed_file_bytes),
                                    config.model.vocab_size, config.model.decoder.hidden_size);
}

namespace {

// A byte count the way the runtime reads one: decimal digits only (no sign, white space or trailing text), not empty,
// and within 64 bits. std::stoull skips leading white space, takes a sign and ignores whatever follows the digits.
std::optional<uint64_t> ParseQwen4ByteCount(const std::string& text) {
  if (text.empty()) return std::nullopt;
  const char* const end = text.data() + text.size();
  uint64_t bytes = 0;
  const auto [last, error] = std::from_chars(text.data(), end, bytes, 10);
  if (error != std::errc{} || last != end) return std::nullopt;
  return bytes;
}

// `bytes` moved by `delta` (of either sign) without wrapping around: the runtime accepts budgets up to UINT64_MAX.
uint64_t AddBytesSaturating(uint64_t bytes, int64_t delta) {
  constexpr uint64_t kMaxBytes = std::numeric_limits<uint64_t>::max();
  if (delta >= 0) {
    const uint64_t increase = static_cast<uint64_t>(delta);
    return bytes > kMaxBytes - increase ? kMaxBytes : bytes + increase;
  }
  const uint64_t decrease = static_cast<uint64_t>(-delta);
  return bytes < decrease ? 0 : bytes - decrease;
}

// `text` in ASCII lower case, the way the runtime reads the offload mode and the value "auto" (whatever the locale).
std::string AsciiLowerCase(std::string text) {
  for (char& c : text) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return text;
}

}  // namespace

Qwen4MoeOffloadSettings ParseQwen4MoeOffloadSettings(const std::vector<Config::NamedString>& config_entries) {
  // The session options keep the last value of a key that is configured more than once (overlays append entries),
  // so that is the value that counts here as well.
  const auto last_value = [&config_entries](const char* key) -> const std::string* {
    const auto entry = std::find_if(config_entries.rbegin(), config_entries.rend(),
                                    [key](const Config::NamedString& candidate) { return candidate.first == key; });
    return entry == config_entries.rend() ? nullptr : &entry->second;
  };

  Qwen4MoeOffloadSettings settings;
  const std::string* mode_entry = last_value("session.moe.offload.mode");
  const std::string mode = mode_entry != nullptr ? AsciiLowerCase(*mode_entry) : std::string();
  if (mode == "required" || mode == "auto" || mode == "1" || mode == "on") {
    settings.enabled = true;
    if (mode != "auto") settings.constrained = true;
  }

  // A budget only constrains an enabled offload; it never changes the mode, whose runtime default is disabled.
  // "auto" and 0 are not adapted. Malformed budgets stay configured so the runtime can report them.
  const std::string* expert_bytes = last_value("session.moe.offload.device_expert_bytes");
  if (expert_bytes != nullptr && AsciiLowerCase(*expert_bytes) != "auto") {
    const std::optional<uint64_t> bytes = ParseQwen4ByteCount(*expert_bytes);
    if (!bytes.has_value() || *bytes != 0) {
      settings.constrained = settings.enabled;
      settings.has_device_expert_bytes = bytes.has_value();
      settings.malformed_device_expert_bytes = !bytes.has_value();
      settings.device_expert_bytes = bytes.value_or(0);
    }
  }

  const std::string* source_root = last_value("session.moe.offload.source_root");
  settings.has_source_root = source_root != nullptr && !source_root->empty();

  // Only "auto" takes the default reserve; the empty string is malformed like any other text that is not a byte count.
  const std::string* reserve_bytes = last_value("session.moe.offload.reserve_device_bytes");
  if (reserve_bytes != nullptr && AsciiLowerCase(*reserve_bytes) != "auto") {
    const std::optional<uint64_t> bytes = ParseQwen4ByteCount(*reserve_bytes);
    settings.has_reserve_device_bytes = bytes.has_value();
    settings.malformed_reserve_device_bytes = !bytes.has_value();
    if (bytes.has_value()) settings.reserve_device_bytes = *bytes;
  }

  return settings;
}

Qwen4ExpertPlacement ResolveQwen4SingleGpuExpertPlacement(const Qwen4MoeOffloadSettings& settings) noexcept {
  if (!settings.enabled) return Qwen4ExpertPlacement::kFullGpu;
  return settings.constrained ? Qwen4ExpertPlacement::kOffload : Qwen4ExpertPlacement::kAutoOffload;
}

std::unique_ptr<OrtRunOptions> CreateQwen4OffloadWarmupRunOptions(const Qwen4MoeOffloadSettings& settings) {
  if (!settings.enabled) return nullptr;
  auto options = OrtRunOptions::Create();
  options->AddConfigEntry("gpu_graph_id", "-1");
  options->AddConfigEntry("disable_synchronize_execution_providers", "1");
  options->AddConfigEntry(Qwen4OrtRunEntry::kInWarmup, "1");
  return options;
}

OrtRunOptions* SelectQwen4TargetRunOptions(const Qwen4OrtRunHints& hints, OrtRunOptions* direction_options,
                                           OrtRunOptions* offload_warmup_options, bool& warmup_captured) {
  OrtRunOptions* options = direction_options;
  if (hints.InWarmup() && offload_warmup_options != nullptr) {
    if (warmup_captured) {
      options = offload_warmup_options;
    } else {
      warmup_captured = true;
    }
  }
  if (options != nullptr) hints.ApplyRunConfigEntries(*options);
  return options;
}

std::optional<Qwen4ContextTier> Qwen4ContextTierForTarget(const std::string& target_filename) {
  // The tier is a "_<n>k" component of the file stem (model_128k.onnx); "model_32k" must not match "2k".
  const std::string stem = std::filesystem::path(target_filename).stem().string();
  for (size_t begin = 0; begin <= stem.size();) {
    size_t end = stem.find('_', begin);
    if (end == std::string::npos) end = stem.size();
    const std::string_view part = std::string_view(stem).substr(begin, end - begin);
    if (part == "1m") return Qwen4ContextTier{"1m", 1048584};
    if (part == "512k") return Qwen4ContextTier{"512k", 524296};
    if (part == "256k") return Qwen4ContextTier{"256k", 262152};
    if (part == "128k") return Qwen4ContextTier{"128k", 133128};
    if (part == "64k") return Qwen4ContextTier{"64k", 65800};
    if (part == "32k") return Qwen4ContextTier{"32k", 33032};
    if (part == "16k") return Qwen4ContextTier{"16k", 16648};
    if (part == "8k") return Qwen4ContextTier{"8k", 8456};
    if (part == "2k") return Qwen4ContextTier{"2k", 2312};
    begin = end + 1;
  }
  return std::nullopt;
}

Qwen4TargetBudget ResolveQwen4TargetBudget(
    const std::string& target_filename, bool explicit_context_env, const std::string& context_request,
    int configured_kv_capacity, const std::optional<std::vector<Qwen4CacheInput>>& target_cache_inputs,
    bool has_dynamic_batching_kv, const std::optional<Qwen4GraphLimits>& target_limits) {
  // Symbolic graphs that declare no limits predate the 512K/1M tiers; they were all exported for the 256K tier.
  constexpr int64_t kLegacySymbolicKvCapacity = 262152;
  auto context_tier = Qwen4ContextTierForTarget(target_filename);
  const int64_t static_positions =
      target_cache_inputs.has_value() ? ResolveQwen4GraphKvCapacity(*target_cache_inputs) : 0;
  const bool symbolic_kv =
      target_cache_inputs.has_value() && HasQwen4SymbolicKvCapacity(*target_cache_inputs);
  if ((explicit_context_env || context_tier) && symbolic_kv) {
    if (const auto requested = explicit_context_env
                                   ? Qwen4ContextTierForTarget("model_" + NormalizeQwen4ContextTier(context_request) + ".onnx")
                                   : context_tier) {
      const int64_t exported_kv_capacity =
          target_limits && target_limits->exported_kv_capacity > 0 ? target_limits->exported_kv_capacity
                                                                   : kLegacySymbolicKvCapacity;
      const int64_t rotary_positions = target_limits ? target_limits->rotary_positions : 0;
      const int64_t requested_context = std::max(1, requested->kv_capacity - kQwen4GraphIdMaxRows);
      if (requested->kv_capacity > exported_kv_capacity || (rotary_positions > 0 && requested_context > rotary_positions)) {
        throw std::runtime_error(
            "qwen4_graph: ORT_QWEN4_CONTEXT_LENGTH=" + context_request + " names the context tier '" +
            std::string(requested->name) + "' (kv_capacity " + std::to_string(requested->kv_capacity) +
            "), but the selected target graph '" + target_filename + "' was exported for kv_capacity " +
            std::to_string(exported_kv_capacity) +
            (rotary_positions > 0 ? " with " + std::to_string(rotary_positions) + " rotary positions" : std::string()) +
            "; add model_" + std::string(requested->name) + ".onnx to the package or request a smaller tier");
      }
      context_tier = requested;
    }
  }
  int budget_kv_capacity = configured_kv_capacity;
  if (has_dynamic_batching_kv && !explicit_context_env) {
    // Single-slot dynamic_batching.num_blocks governs execution capacity when no explicit context tier overrides it.
    budget_kv_capacity = configured_kv_capacity;
  } else if (context_tier) {
    budget_kv_capacity = context_tier->kv_capacity;
  } else if (static_positions > 0) {
    budget_kv_capacity = static_cast<int>(std::min<int64_t>(static_positions, std::numeric_limits<int>::max()));
  }
  return Qwen4TargetBudget{context_tier, budget_kv_capacity};
}

std::string SelectQwen4TierHeadR2Filename(const std::string& head_r2_filename,
                                          const std::optional<Qwen4ContextTier>& target_tier,
                                          const std::function<bool(const std::string&)>& exists) {
  if (target_tier && target_tier->name == "64k" && head_r2_filename == "mtp.onnx" && exists("mtp_64k.onnx")) {
    return "mtp_64k.onnx";
  }
  return head_r2_filename;
}

bool ShouldUseQwen4ElasticKv(bool moe_offload_enabled, bool separate_prefill_sessions, int kv_capacity,
                             bool supports_elastic_kv) noexcept {
  return moe_offload_enabled && !separate_prefill_sessions && kv_capacity > kQwen4ElasticKvInitialPositions && supports_elastic_kv;
}

bool SampleQwen4DraftProposal(Config::Model::Dflash2::SampledProposal proposal, size_t num_spec,
                              std::span<const std::vector<int32_t>> drafts,
                              std::span<const std::vector<TargetTokenSelection>> distributions,
                              std::span<const Dflash2Lattice> lattices,
                              const Qwen4DecodeDevice::SampledDraftCallbacks& callbacks,
                              std::vector<int32_t>& out_tokens, std::vector<std::vector<int32_t>>& out_indices,
                              std::vector<std::vector<float>>& out_probs, std::string& failure) {
  using SampledProposal = Config::Model::Dflash2::SampledProposal;
  out_tokens.clear();
  out_indices.clear();
  out_probs.clear();
  failure.clear();
  const auto fail = [&](std::string reason) {
    out_tokens.clear();
    out_indices.clear();
    out_probs.clear();
    failure = std::move(reason);
    return false;
  };
  try {
    if (proposal == SampledProposal::Lattice) {
      if (lattices.size() != 1 || lattices[0].Steps() < num_spec || !callbacks.sample_lattice) {
        return fail("incomplete lattice proposal");
      }
      callbacks.sample_lattice(lattices[0].top_k, lattices[0].candidate_ids, lattices[0].scores, num_spec, out_tokens,
                               out_indices, out_probs);
      if (out_indices.size() != out_tokens.size() || out_probs.size() != out_tokens.size()) {
        return fail("lattice walk returned misaligned draft distributions");
      }
    } else if (proposal == SampledProposal::Independent) {
      if (distributions.size() != 1 || distributions[0].size() < num_spec || !callbacks.sample_distribution) {
        return fail("incomplete independent draft distributions");
      }
      for (size_t i = 0; i < num_spec; ++i) {
        const auto& dist = distributions[0][i];
        if (dist.indices.empty() || dist.indices.size() != dist.probs.size()) {
          return fail("empty or misaligned independent draft distribution at step " + std::to_string(i));
        }
      }
      out_tokens.reserve(num_spec);
      out_indices.reserve(num_spec);
      out_probs.reserve(num_spec);
      for (size_t i = 0; i < num_spec; ++i) {
        const auto& dist = distributions[0][i];
        out_tokens.push_back(callbacks.sample_distribution(dist.indices, dist.probs));
        out_indices.push_back(dist.indices);
        out_probs.push_back(dist.probs);
      }
    } else {
      if (drafts.size() != 1 || drafts[0].size() < num_spec) {
        return fail("incomplete greedy-path proposal");
      }
      out_tokens.assign(drafts[0].begin(), drafts[0].begin() + static_cast<ptrdiff_t>(num_spec));
    }
  } catch (const Qwen4DraftProposalError& e) {
    return fail(e.what());
  }
  if (out_tokens.size() != num_spec) {
    return fail("expected " + std::to_string(num_spec) + " drafts, got " + std::to_string(out_tokens.size()));
  }
  return true;
}

bool Qwen4PlaneSupportsActiveVerifyRows(const Qwen4Plane& plane) noexcept {
  return plane.dflash_select != nullptr && (plane.capabilities & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS) != 0;
}

int NextQwen4ActiveVerifyRows(int committed_tokens, int selected_rows, int margin, int floor_rows,
                              int verify_rows) noexcept {
  const bool binding = committed_tokens >= selected_rows;
  const int next = committed_tokens + margin + (binding ? 2 : 0);
  return std::clamp(next, floor_rows, verify_rows);
}

const char* Qwen4ExpertPlacementName(Qwen4ExpertPlacement placement) noexcept {
  switch (placement) {
    case Qwen4ExpertPlacement::kFullGpu:
      return "full_gpu";
    case Qwen4ExpertPlacement::kOffload:
      return "offload";
    case Qwen4ExpertPlacement::kAutoOffload:
      return "auto_offload";
    case Qwen4ExpertPlacement::kPeer:
      return "peer";
    case Qwen4ExpertPlacement::kSplit:
      return "split";
    case Qwen4ExpertPlacement::kUnknown:
      break;
  }
  return "unknown";
}

const char* Qwen4DflashRuleName(Qwen4DflashRule rule) noexcept {
  switch (rule) {
    case Qwen4DflashRule::kCalRate:
      return "cal_rate";
    case Qwen4DflashRule::kCalCurve:
      return "cal_curve";
    case Qwen4DflashRule::kRawRate:
      break;
  }
  return "raw_rate";
}

namespace {

std::string LowerAscii(std::string s) {
  for (char& ch : s) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  return s;
}

bool IsQwen4ActiveRowsOff(const std::string& lower) { return lower == "0" || lower == "off" || lower == "false"; }

bool IsQwen4ActiveRowsAuto(const std::string& lower) { return lower.empty() || lower == "auto"; }

std::optional<int> ParseQwen4DecimalInt(const std::string& text) {
  if (text.empty() || text.size() > 9) return std::nullopt;
  int value = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') return std::nullopt;
    value = value * 10 + (ch - '0');
  }
  return value;
}

// A positive decimal in [0.001, 4.095], rounded to thousandths (the 12-bit param_milli field of the request).
int ParseQwen4SelectorMilli(const char* name, const std::string& text, const char* units) {
  const auto fail = [&](const char* why) {
    throw std::invalid_argument(std::string(name) + "=" + text + " " + why + ": expected " + units +
                                " between 0.001 and 4.095. 0 is not accepted because a zero field selects the device" +
                                " selector's built-in default; use ORT_QWEN4_VERIFY_ACTIVE_ROWS=off to verify every"
                                " row");
  };
  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(value)) {
    fail("is not a number");
  }
  const double milli = std::round(value * 1000.0);
  if (milli < 1.0 || milli > 4095.0) fail("is out of range");
  return static_cast<int>(milli);
}

}  // namespace

bool IsExplicitQwen4ActiveVerifyRowsRequest(const Qwen4ActiveVerifyRowsInputs& inputs) {
  const std::string rows = LowerAscii(inputs.active_rows);
  const std::string rule = LowerAscii(inputs.rule);
  return (!IsQwen4ActiveRowsAuto(rows) && !IsQwen4ActiveRowsOff(rows)) || !(rule.empty() || rule == "auto") ||
         !inputs.row_cost.empty() || !inputs.curve_scale.empty();
}

Qwen4ActiveVerifyRowsPolicy ResolveQwen4ActiveVerifyRowsPolicy(const Qwen4ActiveVerifyRowsInputs& inputs) {
  Qwen4ActiveVerifyRowsPolicy policy;
  policy.explicit_request = IsExplicitQwen4ActiveVerifyRowsRequest(inputs);
  const std::string rows = LowerAscii(inputs.active_rows);
  const std::string rule = LowerAscii(inputs.rule);

  std::optional<Qwen4DflashRule> requested_rule;
  if (rule == "raw_rate") {
    requested_rule = Qwen4DflashRule::kRawRate;
  } else if (rule == "cal_rate") {
    requested_rule = Qwen4DflashRule::kCalRate;
  } else if (rule == "cal_curve") {
    requested_rule = Qwen4DflashRule::kCalCurve;
  } else if (!rule.empty() && rule != "auto") {
    throw std::invalid_argument("ORT_QWEN4_DFLASH_RULE=" + inputs.rule +
                                " is not a DFlash2 verify row rule: expected auto, raw_rate, cal_rate or cal_curve");
  }

  const bool automatic = IsQwen4ActiveRowsAuto(rows);
  int floor_rows = 2;
  int margin = 0;
  if (IsQwen4ActiveRowsOff(rows)) {
    if (policy.explicit_request) {
      throw std::invalid_argument("ORT_QWEN4_VERIFY_ACTIVE_ROWS=" + inputs.active_rows +
                                  " turns verify row trimming off, so ORT_QWEN4_DFLASH_RULE," +
                                  " ORT_QWEN4_VERIFY_ROW_COST" +
                                  " and ORT_QWEN4_DFLASH_CURVE_SCALE cannot apply; unset them");
    }
    return policy;
  }
  if (!automatic) {
    const std::optional<int> parsed = ParseQwen4DecimalInt(rows);
    if (!parsed || *parsed < 2 || *parsed >= inputs.verify_rows) {
      throw std::invalid_argument("ORT_QWEN4_VERIFY_ACTIVE_ROWS=" + inputs.active_rows +
                                  " is invalid: expected auto, off (or 0, false), or a row floor from 2 to " +
                                  std::to_string(inputs.verify_rows - 1));
    }
    floor_rows = *parsed;
    margin = 2;
  }

  if (inputs.tree && (requested_rule || !inputs.curve_scale.empty())) {
    throw std::invalid_argument(
        "ORT_QWEN4_DFLASH_RULE and ORT_QWEN4_DFLASH_CURVE_SCALE select the rows of a DFlash2 chain; a tree is sized by "
        "ORT_QWEN4_VERIFY_ROW_COST");
  }

  // Only a resolved single-GPU placement decides from the session it built. Peer, split, unresolved auto offload and
  // unknown layouts keep the package-configured offload choice until their trimming is qualified.
  const bool resolved = inputs.placement == Qwen4ExpertPlacement::kFullGpu ||
                        inputs.placement == Qwen4ExpertPlacement::kOffload;
  const bool offload = resolved ? inputs.placement == Qwen4ExpertPlacement::kOffload : inputs.package_offload_enabled;
  if (automatic && !offload && !inputs.has_select_req && !inputs.tree && !policy.explicit_request) return policy;

  if (!inputs.margin.empty()) {
    const std::optional<int> parsed = ParseQwen4DecimalInt(inputs.margin);
    if (!parsed) {
      throw std::invalid_argument("ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN=" + inputs.margin +
                                  " is invalid: expected a non-negative integer");
    }
    margin = *parsed;
  } else if (offload && inputs.configured_margin.has_value()) {
    margin = *inputs.configured_margin;
  }
  // A margin of verify_rows already lifts the cap; a larger one could only overflow the feedback sum.
  margin = inputs.tree ? 0 : std::clamp(margin, 0, inputs.verify_rows);  // a tree is sized without feedback

  // The probabilities of a tree's nodes are those of its selector, which need no calibration table.
  const bool calibrated_default =
      inputs.tree || (inputs.placement == Qwen4ExpertPlacement::kFullGpu && inputs.selector_is_top16 &&
                      inputs.supports_rule_mode);
  policy.rule = requested_rule.value_or(calibrated_default ? Qwen4DflashRule::kCalRate : Qwen4DflashRule::kRawRate);
  if (requested_rule && *requested_rule != Qwen4DflashRule::kRawRate) {
    const std::string name = Qwen4DflashRuleName(*requested_rule);
    if (!inputs.supports_rule_mode) {
      throw std::runtime_error("ORT_QWEN4_DFLASH_RULE=" + name +
                               " requires a plane library with the dflash_rule_mode capability");
    }
    if (!inputs.selector_is_top16) {
      throw std::runtime_error("ORT_QWEN4_DFLASH_RULE=" + name + " requires DFlash2 selector_top_k=16");
    }
  }

  if (policy.rule == Qwen4DflashRule::kCalCurve) {
    if (!inputs.row_cost.empty()) {
      throw std::invalid_argument(
          "ORT_QWEN4_VERIFY_ROW_COST applies to raw_rate and cal_rate; cal_curve takes ORT_QWEN4_DFLASH_CURVE_SCALE");
    }
    policy.param_milli = inputs.curve_scale.empty()
                             ? kQwen4DefaultCurveScaleMilli
                             : ParseQwen4SelectorMilli("ORT_QWEN4_DFLASH_CURVE_SCALE", inputs.curve_scale,
                                                       "a multiplier of the measured verify latency curve");
  } else {
    if (!inputs.curve_scale.empty()) {
      throw std::invalid_argument(std::string("ORT_QWEN4_DFLASH_CURVE_SCALE applies to cal_curve, not ") +
                                  Qwen4DflashRuleName(policy.rule) + "; set ORT_QWEN4_VERIFY_ROW_COST instead");
    }
    if (!inputs.row_cost.empty()) {
      policy.param_milli = ParseQwen4SelectorMilli("ORT_QWEN4_VERIFY_ROW_COST", inputs.row_cost,
                                                   "a per-row cost as a fraction of a single-row target step");
    } else if (inputs.configured_cost.has_value()) {
      policy.param_milli = std::clamp(static_cast<int>(std::lround(*inputs.configured_cost * 1000.0f)), 1, 4095);
    } else if (offload) {
      policy.param_milli = kQwen4OffloadVerifyRowCostMilli;
    } else if (inputs.tree && inputs.dspine2) {
      policy.param_milli = kQwen4Dspine2TreeVerifyRowCostMilli;
    } else {
      policy.param_milli = policy.rule == Qwen4DflashRule::kCalRate ? kQwen4CalibratedFullGpuVerifyRowCostMilli
                                                                    : kQwen4FullGpuVerifyRowCostMilli;
    }
  }

  policy.enabled = true;
  policy.floor_rows = floor_rows;
  policy.margin = margin;
  policy.initial_rows = (automatic || margin > 0) ? inputs.verify_rows : floor_rows;
  return policy;
}

int ResolveQwen4KvHotCacheTokens(const Config& config, const Qwen4MoeOffloadSettings& offload, int kv_capacity,
                                 size_t request_slots, bool elastic_kv, bool prefix_cache_enabled,
                                 std::optional<uint64_t> effective_host_bytes) {
  // Default VRAM hot-cache window: 32,768 tokens (8,192 4-token blocks), stepping down to 16,448 tokens (4,112 blocks,
  // the tight zero-overflow minimum for S=8, budget=2048) when explicitly forced on below 64K.
  const int default_hot_tokens = (kv_capacity >= 65536) ? 32768 : 16448;
  constexpr int kAutoMinKvCapacity = 65536;

  if (request_slots != 1 || kv_capacity <= 0) return 0;

  auto parse_nonneg_int = [](std::string_view text) -> std::optional<int> {
    if (text.empty()) return std::nullopt;
    int64_t val = 0;
    for (char ch : text) {
      if (ch < '0' || ch > '9') return std::nullopt;
      val = val * 10 + (ch - '0');
      if (val > std::numeric_limits<int>::max()) return std::nullopt;
    }
    return static_cast<int>(val);
  };

  std::optional<std::string> configured_entry;
  for (const auto& [k, v] : config.model.decoder.session_options.config_entries) {
    if (k == "ep.cuda.dsa_kv_hot_cache_tokens") configured_entry = v;
  }
  if (configured_entry.has_value()) {
    const auto parsed = parse_nonneg_int(*configured_entry);
    if (!parsed.has_value() || *parsed <= 0 || *parsed >= kv_capacity) return 0;
    return *parsed;
  }

  const std::string mode_env = GetQwen4Env("KV_STREAMING");
  if (!mode_env.empty()) {
    std::string lower = mode_env;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower == "0" || lower == "off" || lower == "false" || lower == "disabled") return 0;
    if (lower != "1" && lower != "on" && lower != "true" && lower != "auto") {
      throw std::invalid_argument("ORT_QWEN4_KV_STREAMING must be auto, on/1/true, or off/0/false; got '" + mode_env + "'");
    }
  }

  std::string hot_env = GetEnv("ORT_DSA_KV_HOT_CACHE_TOKENS");
  if (hot_env.empty()) hot_env = GetQwen4Env("KV_RESIDENT");
  if (!hot_env.empty()) {
    const auto parsed = parse_nonneg_int(hot_env);
    if (!parsed.has_value()) {
      throw std::invalid_argument("ORT_DSA_KV_HOT_CACHE_TOKENS / ORT_QWEN4_KV_RESIDENT must be a non-negative integer");
    }
    if (*parsed <= 0 || *parsed >= kv_capacity) return 0;
    return *parsed;
  }

  bool forced_on = false;
  if (!mode_env.empty()) {
    std::string lower = mode_env;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    forced_on = (lower == "1" || lower == "on" || lower == "true");
  }
  if (!forced_on) {
    if (elastic_kv || prefix_cache_enabled || !offload.enabled || Qwen4HasSeparatePrefillSessions(config) ||
        kv_capacity < kAutoMinKvCapacity) {
      return 0;
    }
    if (!effective_host_bytes.has_value()) {
      std::optional<uint64_t> available_host_bytes;
      QueryHostMemoryFacts(effective_host_bytes, available_host_bytes);
    }
    if (!effective_host_bytes.has_value() || *effective_host_bytes < (20ULL << 30)) {
      return 0;
    }
  }

  return (default_hot_tokens < kv_capacity) ? default_hot_tokens : 0;
}

int ResolveQwen4StreamedQsaLayers(int kv_capacity, int kv_hot_cache_tokens, int kv_elem_bytes,
                                  std::optional<uint64_t> effective_host_bytes, int total_qsa_layers,
                                  std::optional<int> configured_stream_layers) {
  const int kTotalQsaLayers = std::max(1, total_qsa_layers);
  const int kMaxAllowedEnvLayers = std::max(12, kTotalQsaLayers);
  if (kv_hot_cache_tokens <= 0 || kv_hot_cache_tokens >= kv_capacity) return 0;

  const std::string layers_env = GetQwen4Env("KV_STREAM_LAYERS");
  if (!layers_env.empty()) {
    int64_t parsed = 0;
    bool valid = true;
    for (char ch : layers_env) {
      if (ch < '0' || ch > '9') {
        valid = false;
        break;
      }
      parsed = parsed * 10 + (ch - '0');
      if (parsed > kMaxAllowedEnvLayers) {
        valid = false;
        break;
      }
    }
    if (!valid || parsed < 0 || parsed > kMaxAllowedEnvLayers) {
      throw std::invalid_argument("ORT_QWEN4_KV_STREAM_LAYERS must be an integer in [0, " +
                                  std::to_string(kMaxAllowedEnvLayers) + "]; got '" + layers_env + "'");
    }
    return static_cast<int>(std::min<int64_t>(parsed, kTotalQsaLayers));
  }

  if (!effective_host_bytes.has_value()) {
    std::optional<uint64_t> available_host_bytes;
    QueryHostMemoryFacts(effective_host_bytes, available_host_bytes);
  }
  const uint64_t elem_bytes = static_cast<uint64_t>(std::max(1, kv_elem_bytes));
  const uint64_t per_layer_kv_bytes = std::max<uint64_t>(1ULL, static_cast<uint64_t>(kv_capacity) * 1024ULL * elem_bytes);
  if (configured_stream_layers.has_value()) {
    const int requested = std::clamp(*configured_stream_layers, 0, kTotalQsaLayers);
    if (requested == 0) return 0;
    if (!effective_host_bytes.has_value()) return 1;
    // Cap package-requested pinned host KV to 1/8 of host RAM.
    const uint64_t max_pinned_kv_bytes = *effective_host_bytes / 8ULL;
    const int fit_layers = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(requested), max_pinned_kv_bytes / per_layer_kv_bytes));
    return fit_layers;
  }
  if (!effective_host_bytes.has_value()) {
    // Unresolved container cgroup memory limit: stay conservative rather than assuming a large host.
    return 1;
  }
  const uint64_t total_host_bytes = *effective_host_bytes;
  if (total_host_bytes >= (48ULL << 30)) {
    return kTotalQsaLayers;
  }
  const uint64_t max_pinned_kv_bytes = total_host_bytes / 18ULL;
  const int fit_layers = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(kTotalQsaLayers), max_pinned_kv_bytes / per_layer_kv_bytes));
  return std::max(1, fit_layers);
}

Qwen4MoeOffloadSettings AdjustQwen4MoeOffloadForVmmKv(Qwen4MoeOffloadSettings settings, int budget_kv_capacity,
                                                      size_t vmm_initial_kv_tokens, bool elastic_offload_coord,
                                                      int* out_admission_kv_capacity) {
  const int clamped_initial_kv = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(std::max(0, budget_kv_capacity)), vmm_initial_kv_tokens));
  const int admission_kv_capacity = elastic_offload_coord ? clamped_initial_kv : budget_kv_capacity;
  if (out_admission_kv_capacity != nullptr) {
    *out_admission_kv_capacity = admission_kv_capacity;
  }
  if (elastic_offload_coord) {
    // Reserve ~256 MiB for 2 MiB physical page alignment across 48 layers x 5 VMM resident banks + VMM KV slices,
    // including when budget_kv_capacity <= vmm_initial_kv_tokens (e.g. ORT_QWEN4_CONTEXT_LENGTH=8k) where VMM KV
    // tensors remain active and Qwen4MoeOffloadSessionEntries credits the 32K->8K KV delta to device_expert_bytes.
    constexpr uint64_t kSingleGpuVmmPageAlignmentBytes = 256ULL << 20;
    if (settings.has_device_expert_bytes && settings.device_expert_bytes > (1280ULL << 20)) {
      settings.device_expert_bytes -= kSingleGpuVmmPageAlignmentBytes;
    }
    if (!settings.malformed_reserve_device_bytes) {
      settings.reserve_device_bytes += kSingleGpuVmmPageAlignmentBytes;
    }
  }
  return settings;
}

std::vector<Config::NamedString> Qwen4MoeOffloadSessionEntries(const Qwen4MoeOffloadSettings& settings,
                                                               const std::filesystem::path& model_root, int kv_capacity,
                                                               bool adaptive_context_budget, size_t request_slots,
                                                               bool elastic_kv, int kv_hot_cache_tokens,
                                                               int streamed_qsa_layers, int kv_elem_bytes,
                                                               int total_qsa_layers) {
  constexpr int64_t kReferenceKvCapacity = 33032;  // the 32K-context target graph, with one request slot
  constexpr int64_t kElasticInitialCapacity = kQwen4ElasticKvInitialPositions;
  // Fixed-layout estimate for the Flash-Next NVFP4 package, not a measurement of the selected graph. Its cache inputs take
  // 13,832 bytes per position: 12 attention layers x K and V x 2 heads x 256 channels at one byte, an int64 position id,
  // and per layer one 128-float index-key row for every 4 positions. Charge 16 KiB including margin.
  constexpr int64_t kKvBytesPerToken = 16384;
  constexpr uint64_t kMinDeviceExpertBytes = 1000000000ULL;
  constexpr uint64_t kMinReserveDeviceBytes = 2147483648ULL;
  // Note: QMoESessionController adds policy.device_working_bytes (560 MiB) + extra_wddm_reserve (512 MiB) = 1.05 GiB
  // on top of reserve_device_bytes, so 2.60 GiB here yields ~3.65 GiB total post-target reserve (keeping post-load
  // ~30.40 GiB and chunk=2048 peak ~31.42 GiB with zero WDDM shared-RAM paging while admitting ~11,250+ GPU slots).
  constexpr uint64_t kElasticReserveFloorBytes = 2791728742ULL;
  // Device bytes per elastic KV position with an FP16 KV cache: 12 attention layers x K and V x 2 heads x 256 channels
  // x 2 bytes, the int64 position id and the 1536 bytes of index-key rows. An FP8 cache takes less (see
  // kKvBytesPerToken), so the reclaim below can overstate its savings; it never takes the reserve below
  // kElasticReserveFloorBytes.
  constexpr uint64_t kElasticKvBytesPerPosition = 26120;

  std::vector<Config::NamedString> entries;
  if (!settings.enabled) return entries;
  if (!settings.has_source_root) entries.emplace_back("session.moe.offload.source_root", model_root.string());

  const int64_t slots = static_cast<int64_t>(
      std::clamp<size_t>(request_slots, 1, static_cast<size_t>(Config::Model::Qwen4Graph::kMaxBatchSize)));
  const int eff_total_qsa_layers = std::max(1, total_qsa_layers);
  const int eff_stream_layers = std::clamp(streamed_qsa_layers, 0, eff_total_qsa_layers);
  const int64_t elem_b = static_cast<int64_t>(std::max(1, kv_elem_bytes));
  const bool kv_stream_active =
      (kv_hot_cache_tokens > 0 && eff_stream_layers > 0 && slots == 1 && kv_hot_cache_tokens < kv_capacity);

  if (elastic_kv && kv_capacity > kElasticInitialCapacity) {
    const int64_t initial_kv = std::min<int64_t>(kv_capacity, kElasticInitialCapacity);
    const int64_t unmapped_positions = std::max<int64_t>(0, slots * kv_capacity - slots * initial_kv);
    // When QSA KV streaming is also active alongside elastic index_key, DynamicSparseAttention allocates fixed VRAM
    // for the hot-block cache and shared 1-layer prefill stage outside VMM; account for any excess over the 18K
    // initial elastic KV floor so admission keeps WDDM headroom clean while preventing long-context VMM evictions.
    uint64_t stream_extra_reserve = 0;
    if (kv_stream_active) {
      const uint64_t hot_bytes =
          static_cast<uint64_t>(eff_stream_layers) * static_cast<uint64_t>(kv_hot_cache_tokens) *
          static_cast<uint64_t>(1024 * elem_b + 86);
      const uint64_t stage_bytes = static_cast<uint64_t>(kv_capacity) * static_cast<uint64_t>(1024 * elem_b);
      const uint64_t init_elastic_store_bytes =
          static_cast<uint64_t>(eff_stream_layers) * static_cast<uint64_t>(initial_kv) *
          static_cast<uint64_t>(1024 * elem_b);
      if (hot_bytes + stage_bytes > init_elastic_store_bytes) {
        stream_extra_reserve = (hot_bytes + stage_bytes) - init_elastic_store_bytes;
      }
    }
    if (adaptive_context_budget && settings.has_reserve_device_bytes && !settings.malformed_reserve_device_bytes &&
        settings.reserve_device_bytes > kElasticReserveFloorBytes + stream_extra_reserve) {
      // Profile explicitly reserved static long-context KV headroom; reclaim unmapped elastic KV + index_key pages and
      // chunk=2048 BFC savings so startup fills VRAM with hot MoEPacked experts (VMM-evictable on demand).
      const uint64_t saved_kv_bytes = static_cast<uint64_t>(unmapped_positions) * kElasticKvBytesPerPosition;
      const uint64_t target_floor = kElasticReserveFloorBytes + stream_extra_reserve;
      const uint64_t reclaim = std::min<uint64_t>(
          saved_kv_bytes,
          settings.reserve_device_bytes - target_floor);
      const uint64_t reserve_bytes = settings.reserve_device_bytes - reclaim;
      if (settings.has_device_expert_bytes) {
        const uint64_t expert_bytes =
            AddBytesSaturating(settings.device_expert_bytes, static_cast<int64_t>(saved_kv_bytes + (4096ULL << 20)));
        entries.emplace_back("session.moe.offload.device_expert_bytes", std::to_string(expert_bytes));
      }
      entries.emplace_back("session.moe.offload.reserve_device_bytes", std::to_string(reserve_bytes));
      return entries;
    }
    const int64_t delta_kv_bytes =
        (slots * initial_kv - kReferenceKvCapacity) * kKvBytesPerToken + unmapped_positions * 2048 +
        static_cast<int64_t>(stream_extra_reserve);
    if (adaptive_context_budget && delta_kv_bytes != 0) {
      if (settings.has_device_expert_bytes) {
        const uint64_t lowest = std::min(settings.device_expert_bytes, kMinDeviceExpertBytes);
        const uint64_t device_expert_bytes =
            std::max(lowest, AddBytesSaturating(settings.device_expert_bytes, -delta_kv_bytes));
        entries.emplace_back("session.moe.offload.device_expert_bytes", std::to_string(device_expert_bytes));
      }
      if (!settings.malformed_reserve_device_bytes) {
        const uint64_t lowest = std::min(settings.reserve_device_bytes, kMinReserveDeviceBytes);
        const uint64_t reserve_device_bytes =
            std::max(lowest, AddBytesSaturating(settings.reserve_device_bytes, delta_kv_bytes));
        entries.emplace_back("session.moe.offload.reserve_device_bytes", std::to_string(reserve_device_bytes));
      }
    } else if (!settings.has_reserve_device_bytes && !settings.malformed_reserve_device_bytes) {
      entries.emplace_back("session.moe.offload.reserve_device_bytes", std::to_string(settings.reserve_device_bytes));
    }
    return entries;
  }

  // A malformed budget gets no entry, adapted or not: it stays as configured and the runtime rejects it by name.
  // Every slot holds kv_capacity positions: at most 2^31 x 8 x 16384 = 2^48 bytes, which fits an int64.
  int64_t delta_kv_bytes = (slots * kv_capacity - kReferenceKvCapacity) * kKvBytesPerToken;
  if (kv_stream_active) {
    const int64_t ref_vram_bytes = kReferenceKvCapacity * kKvBytesPerToken;
    const int64_t hot_vram_bytes =
        static_cast<int64_t>(eff_stream_layers) * static_cast<int64_t>(kv_hot_cache_tokens) * (1024LL * elem_b + 86LL);
    const int64_t unstreamed_kv_bytes =
        static_cast<int64_t>(eff_total_qsa_layers - eff_stream_layers) * static_cast<int64_t>(kv_capacity) * (1024LL * elem_b);
    const int64_t idx_and_stage_bytes = static_cast<int64_t>(kv_capacity) * (2048LL + 1024LL * elem_b);
    delta_kv_bytes = std::max<int64_t>(
        -(1152LL << 20), (hot_vram_bytes + unstreamed_kv_bytes + idx_and_stage_bytes) - ref_vram_bytes);
  }
  if (adaptive_context_budget && delta_kv_bytes != 0) {
    // The floors only keep the adaptation from shrinking a budget too far; a budget configured below its floor is never
    // lifted by it.
    if (settings.has_device_expert_bytes) {
      const uint64_t lowest = std::min(settings.device_expert_bytes, kMinDeviceExpertBytes);
      const uint64_t device_expert_bytes =
          std::max(lowest, AddBytesSaturating(settings.device_expert_bytes, -delta_kv_bytes));
      entries.emplace_back("session.moe.offload.device_expert_bytes", std::to_string(device_expert_bytes));
    }
    if (!settings.malformed_reserve_device_bytes) {
      const uint64_t lowest = std::min(settings.reserve_device_bytes, kMinReserveDeviceBytes);
      const uint64_t reserve_device_bytes =
          std::max(lowest, AddBytesSaturating(settings.reserve_device_bytes, delta_kv_bytes));
      entries.emplace_back("session.moe.offload.reserve_device_bytes", std::to_string(reserve_device_bytes));
    }
  } else if (!settings.has_reserve_device_bytes && !settings.malformed_reserve_device_bytes) {
    entries.emplace_back("session.moe.offload.reserve_device_bytes", std::to_string(settings.reserve_device_bytes));
  }
  return entries;
}

std::string SelectQwen4OffloadTargetGraph(const std::string& target_filename, const Qwen4MoeOffloadSettings& offload,
                                          const std::string& context_request, const std::string& mtp_drafts, bool dflash2,
                                          size_t request_slots, const std::function<bool(const std::string&)>& exists) {
  constexpr const char* kDecoder = "model.onnx";
  constexpr const char* kMultiDraft = "model_s4.onnx";
  const bool graph_chosen_by_environment = !context_request.empty() || !mtp_drafts.empty();
  if (!offload.constrained || graph_chosen_by_environment || dflash2 || request_slots > 1 || target_filename != kDecoder ||
      !exists(kMultiDraft)) {
    return target_filename;
  }
  return kMultiDraft;
}

namespace {

// The visible GPUs from their device properties only, so that resolving a multi-GPU spec creates no CUDA context on GPUs
// it does not select. free_vram_bytes stays 0 until QueryQwen4GpuFreeVram() reads it for a selected GPU.
std::vector<Qwen4GpuDeviceSpec> EnumerateQwen4Gpus(const Qwen4Plane& plane) {
  std::vector<Qwen4GpuDeviceSpec> gpus;
  if (!plane.get_device_count || !plane.get_device_info) return gpus;
  int dev_count = 0;
  if (plane.get_device_count(&dev_count) != 0 || dev_count <= 0) return gpus;
  for (int d = 0; d < dev_count; ++d) {
    Qwen4GpuDeviceSpec spec{};
    spec.device_id = d;
    size_t tb = 0;
    char name_buf[128]{};
    if (plane.get_device_info(d, nullptr, &tb, &spec.sm_count, &spec.clock_khz, &spec.compute_major,
                              &spec.compute_minor, name_buf, sizeof(name_buf)) == 0) {
      spec.total_vram_bytes = tb;
      spec.name = name_buf;
      gpus.push_back(std::move(spec));
    }
  }
  return gpus;
}

// The CUDA compute capability major version of `device_id`, or 0 when the plane library cannot report it.
int QueryQwen4ComputeMajor(const Qwen4Plane& plane, int device_id) {
  int major = 0;
  if (!plane.get_device_info ||
      plane.get_device_info(device_id, nullptr, nullptr, nullptr, nullptr, &major, nullptr, nullptr, 0) != 0) {
    return 0;
  }
  return major;
}

// Fills in the free VRAM of a selected GPU (this initializes its CUDA context).
void QueryQwen4GpuFreeVram(const Qwen4Plane& plane, Qwen4GpuDeviceSpec& spec) {
  size_t fb = 0, tb = 0;
  if (plane.get_device_info &&
      plane.get_device_info(spec.device_id, &fb, &tb, nullptr, nullptr, nullptr, nullptr, nullptr, 0) == 0) {
    spec.free_vram_bytes = fb;
    spec.total_vram_bytes = tb;
  }
}

// Validates the qwen4_graph configuration and checks the package's PLE and embedding formats against the plane
// library before Model::Model runs EnsureDeviceOrtInit or AddSharedInitializers.
std::unique_ptr<Config> PreflightQwen4GraphModelConfig(std::unique_ptr<Config> config) {
  if (!config) return config;
  const auto& q = config->model.qwen4_graph;
  if (!q.IsConfigured() || q.ple_table.empty())
    throw std::runtime_error(
        "qwen4_graph requires model.qwen4_graph.ple_table and one of "
        "model.qwen4_graph.{head.filename_s1,fold.head_r2.filename,fold.enabled}");
  if (q.fold.enabled) {
    if (!q.mtp.enabled) throw std::runtime_error("model.qwen4_graph.fold requires model.qwen4_graph.mtp.enabled");
    if (q.fold.head_r2.filename.empty() && config->model.dflash2.filename.empty())
      throw std::runtime_error("model.qwen4_graph.fold.head_r2.filename is required");
  } else if (q.mtp.enabled && q.head.filename_s2.empty()) {
    throw std::runtime_error("model.qwen4_graph.head.filename_s2 is required when MTP is enabled");
  }
  if (q.prefill.enabled && !q.fold.enabled)
    throw std::runtime_error("model.qwen4_graph.prefill requires fold.enabled");
  const bool separate_prefill_sessions = Qwen4HasSeparatePrefillSessions(*config);
  if (separate_prefill_sessions && (q.prefill.head_kv.filename.empty() || q.prefill.constants.empty()))
    throw std::runtime_error(
        "model.qwen4_graph.prefill with a separate dense graph requires prefill.{head_kv.filename,constants}");
  ValidateQwen4PrefillChunk(q);
  if (!config->model.dflash2.filename.empty() && config->model.dflash2.is_dspark)
    throw std::runtime_error("qwen4_graph does not support model.dspark");
  if (config->model.dflash2.is_dspine2 && ResolveQwen4MaxBatchSize(*config) != 1)
    throw std::runtime_error("qwen4_graph: model.dspine2 supports engine.dynamic_batching.max_batch_size 1 only");
  if (q.kv_capacity <= Qwen4DecodeDevice::kReservedTail)
    throw std::runtime_error("model.qwen4_graph.kv_capacity must exceed " +
                             std::to_string(Qwen4DecodeDevice::kReservedTail));

  const std::filesystem::path root =
      std::filesystem::weakly_canonical(std::filesystem::path{config->config_path.string()});
  bool use_packaged_plane = false;
  GetQwen4Env("USE_PACKAGED_PLANE", use_packaged_plane);
  bool validated_builtin = false;
  if (!use_packaged_plane) {
    try {
      Qwen4Plane builtin_plane{std::filesystem::path{}};
      (void)RequireQwen4PackageSupportedByPlane(builtin_plane, *config, root);
      validated_builtin = true;
    } catch (const std::exception& e) {
      if (g_log.enabled) {
        Log("qwen4_graph") << "validating against the packaged plane library: the built-in plane cannot serve this "
                           << "package (" << e.what() << ")" << std::endl;
      }
      validated_builtin = false;
    } catch (...) {
      validated_builtin = false;
    }
  }
  if (!validated_builtin) {
    const std::filesystem::path plane_path =
        ResolveQwen4PlaneLibraryPath(root, q.plane_library, kQwen4WindowsHost);
    if (!plane_path.empty()) {
      Qwen4Plane plane{plane_path};
      (void)RequireQwen4PackageSupportedByPlane(plane, *config, root);
    }
  }
  std::string pipe_spec = GetQwen4Env("PIPELINE_DEVICES");
  if (pipe_spec.empty()) pipe_spec = q.pipeline_devices;
  std::string par_spec = GetQwen4Env("PARALLEL_DEVICES");
  if (par_spec.empty()) par_spec = q.parallel_devices;
  if (!pipe_spec.empty() || !par_spec.empty()) {
    // Multi-GPU validation needs the plane library that will run: the built-in one when it serves the package.
    Qwen4Plane plane{validated_builtin ? std::filesystem::path{}
                                       : ResolveQwen4PlaneLibraryPath(root, q.plane_library, kQwen4WindowsHost)};
    if (!pipe_spec.empty() || !par_spec.empty()) {
      const bool pipe_wants_auto = (pipe_spec == "auto" || pipe_spec == "AUTO");
      const bool par_wants_auto = (par_spec == "auto" || par_spec == "AUTO");
      const auto syntax_pipe = pipe_spec.empty() ? std::nullopt : ResolveQwen4PipelineDevices(pipe_spec, {});
      const auto syntax_par = par_spec.empty() ? std::vector<int>{} : ResolveQwen4ParallelDevices(par_spec, {});
      if ((syntax_pipe.has_value() || pipe_wants_auto) && (!syntax_par.empty() || par_wants_auto)) {
        throw std::invalid_argument(
            "qwen4_graph: cannot enable both pipeline_devices and parallel_devices simultaneously");
      }
      if (syntax_pipe.has_value() || pipe_wants_auto || !syntax_par.empty() || par_wants_auto) {
        if (!plane.SupportsMultiGpu()) {
          throw std::runtime_error("qwen4_graph: the loaded plane library '" + plane.library_path +
                                   "' lacks multi-GPU exports required by multi-GPU execution");
        }
      }
      const std::vector<Qwen4GpuDeviceSpec> visible_gpus = EnumerateQwen4Gpus(plane);
      auto bind_primary_cuda_dev = [&](const std::string& dev_str) {
        auto set_cuda_dev = [&](Config::SessionOptions& sopts) {
          for (auto& po : sopts.provider_options) {
            if (po.name == "cuda" || po.name == "CUDAExecutionProvider") {
              bool found = false;
              for (auto& kv : po.options) {
                if (kv.first == "device_id") {
                  kv.second = dev_str;
                  found = true;
                }
              }
              if (!found) po.options.emplace_back("device_id", dev_str);
            }
          }
        };
        set_cuda_dev(config->model.decoder.session_options);
        if (config->model.dflash2.session_options) set_cuda_dev(*config->model.dflash2.session_options);
      };
      // Store the resolved layout (env overrides included) or nothing for an inactive spec ("off", an "auto" that
      // found fewer than two eligible GPUs), so later consumers such as the cache policy, the session creation and the
      // runtime profiles see what will run.
      const Qwen4MultiGpuLayout layout =
          StoreResolvedQwen4MultiGpuLayout(pipe_spec, par_spec, visible_gpus, config->model.qwen4_graph.pipeline_devices,
                                           config->model.qwen4_graph.parallel_devices);
      if (layout.pipeline) bind_primary_cuda_dev(std::to_string(layout.pipeline->second));
      if (!layout.parallel.empty()) bind_primary_cuda_dev(std::to_string(layout.parallel.front()));
    }
  }
  return config;
}

}  // namespace

size_t ResolveQwen4DflashReservedBlocks(const Config& config, size_t block_size, size_t max_batch) {
  if (config.model.dflash2.filename.empty()) return 0;
  if (block_size == 0) {
    throw std::runtime_error("engine.dynamic_batching.block_size must be positive.");
  }
  Config dflash_cfg = config;
  auto& dflash = dflash_cfg.model.dflash2;
  if (dflash.num_hidden_layers <= 0) dflash.num_hidden_layers = 5;
  // A DSpine2 drafter has no cache pool, so its section does not state the geometry of one: assume the two KV heads of the
  // DFlash 2 packages, so that the same num_blocks leaves the same target capacity.
  if (dflash.num_key_value_heads <= 0) dflash.num_key_value_heads = dflash.is_dspine2 ? 2 : 8;
  if (dflash.head_size <= 0) dflash.head_size = 128;
  if (dflash.block_size <= 0) dflash.block_size = 8;
  if (dflash.sliding_window <= 0) dflash.sliding_window = 2048;

  const size_t active_pools = std::max<size_t>(1, max_batch);
  size_t snapshot_pools = 0;
  if (config.engine.dynamic_batching) {
    const auto& db = *config.engine.dynamic_batching;
    if (IsPrefixCachingRequested(config) && db.dflash2_max_snapshots > 0) {
      snapshot_pools = std::min(db.dflash2_max_snapshots, active_pools);
      if (db.max_snapshots.has_value()) {
        snapshot_pools = std::min(snapshot_pools, *db.max_snapshots);
      }
    }
  }
  const size_t pools = active_pools + snapshot_pools;
  constexpr size_t kDrafterPageSize = 128;
  const size_t ring_blocks_per_pool = Dflash2Drafter::PoolBlocks(dflash_cfg, kDrafterPageSize, 1);
  const size_t pool_kv_bytes = Dflash2Drafter::PoolBytes(
      dflash_cfg, kDrafterPageSize, ring_blocks_per_pool, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  const size_t hidden_size =
      config.model.decoder.hidden_size > 0 ? static_cast<size_t>(config.model.decoder.hidden_size) : 2560;
  const size_t embed_bytes = Dflash2Drafter::EmbeddingReservedBytes(
      active_pools, static_cast<size_t>(dflash.block_size), hidden_size,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  if (pools != 0 && pool_kv_bytes > std::numeric_limits<size_t>::max() / pools) {
    throw std::runtime_error("DFlash 2 reserved pool bytes overflow size_t.");
  }
  const size_t total_pool_kv_bytes = pools * pool_kv_bytes;
  if (embed_bytes > std::numeric_limits<size_t>::max() - total_pool_kv_bytes) {
    throw std::runtime_error("DFlash 2 reserved memory bytes overflow size_t.");
  }
  const size_t aux_bytes = total_pool_kv_bytes + embed_bytes;

  const size_t qsa_layers =
      config.model.decoder.num_hidden_layers >= kQwen4IndexKeyRatio
          ? static_cast<size_t>(config.model.decoder.num_hidden_layers / kQwen4IndexKeyRatio)
          : 12;
  const size_t kv_heads =
      config.model.decoder.num_key_value_heads > 0 ? static_cast<size_t>(config.model.decoder.num_key_value_heads) : 2;
  const size_t head_size =
      config.model.decoder.head_size > 0 ? static_cast<size_t>(config.model.decoder.head_size) : 256;
  constexpr size_t kIndexKeyWidth = 128;
  const size_t layer_kv_bytes_per_token = 2 * kv_heads * head_size * sizeof(uint16_t);
  const size_t layer_index_bytes_per_token = kIndexKeyWidth * sizeof(float);
  const size_t target_bytes_per_token = qsa_layers * (layer_kv_bytes_per_token + layer_index_bytes_per_token);
  if (target_bytes_per_token == 0 || block_size > std::numeric_limits<size_t>::max() / target_bytes_per_token) {
    throw std::runtime_error("Target cache bytes per block overflow size_t.");
  }
  const size_t target_block_bytes = block_size * target_bytes_per_token;
  return aux_bytes / target_block_bytes + static_cast<size_t>(aux_bytes % target_block_bytes != 0);
}

bool ApplyQwen4DynamicBatchingConfig(Config& config) {
  bool has_dynamic_batching_kv = false;
  if (config.engine.dynamic_batching) {
    const size_t max_batch = ResolveQwen4MaxBatchSize(config);
    const auto& db = *config.engine.dynamic_batching;
    if (db.block_size == 0) {
      throw std::runtime_error("engine.dynamic_batching.block_size must be positive.");
    }
    const size_t block_size = db.block_size;
    if (db.num_blocks.has_value() && *db.num_blocks > 0) {
      const size_t configured_blocks = *db.num_blocks;
      const size_t aux_blocks = ResolveQwen4DflashReservedBlocks(config, block_size, max_batch);
      if (configured_blocks <= aux_blocks) {
        throw std::runtime_error(
            "engine.dynamic_batching.num_blocks (" + std::to_string(configured_blocks) +
            ") is too small to hold the reserved DFlash 2 auxiliary cache (" +
            std::to_string(aux_blocks) + " blocks).");
      }
      const size_t target_blocks_per_slot = (configured_blocks - aux_blocks) / max_batch;
      if (target_blocks_per_slot == 0) {
        throw std::runtime_error(
            "engine.dynamic_batching.num_blocks is too small to allocate at least 1 target block per batch slot.");
      }
      constexpr size_t kMaxTargetTokens =
          static_cast<size_t>(std::numeric_limits<int>::max() - kQwen4GraphIdMaxRows);
      if (target_blocks_per_slot > kMaxTargetTokens / block_size) {
        throw std::runtime_error(
            "engine.dynamic_batching.num_blocks (" + std::to_string(configured_blocks) +
            ") with block_size (" + std::to_string(block_size) +
            ") exceeds the maximum supported kv_capacity.");
      }
      const size_t target_tokens = target_blocks_per_slot * block_size;
      config.model.qwen4_graph.kv_capacity =
          static_cast<int>(target_tokens + static_cast<size_t>(kQwen4GraphIdMaxRows));
      config.model.context_length = static_cast<int>(target_tokens);
      config.search.max_length = config.model.context_length;
      has_dynamic_batching_kv = true;
    }
    if (config.search.chunk_size.has_value() && *config.search.chunk_size > 0) {
      if (*config.search.chunk_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("search.chunk_size exceeds the maximum supported prefill chunk.");
      }
      config.model.qwen4_graph.prefill.chunk = static_cast<int>(*config.search.chunk_size);
    } else if (db.max_scheduled_tokens > 0 &&
               (config.model.qwen4_graph.prefill.chunk == 0 ||
                (config.model.qwen4_graph.prefill.enabled && config.model.qwen4_graph.prefill.chunk > 0 &&
                 db.max_scheduled_tokens <= 2048 &&
                 static_cast<size_t>(config.model.qwen4_graph.prefill.chunk) > db.max_scheduled_tokens))) {
      if (db.max_scheduled_tokens > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "engine.dynamic_batching.max_scheduled_tokens exceeds the maximum supported prefill chunk.");
      }
      config.model.qwen4_graph.prefill.chunk = static_cast<int>(db.max_scheduled_tokens);
    }
    config.search.chunk_size.reset();
    if (max_batch <= 1) {
      config.model.qwen4_graph.resolved_max_batch_size = 1;
      config.model.qwen4_graph.max_batch_size = 1;
      config.search.batch_size = 1;
      config.engine.dynamic_batching.reset();
    }
  } else if (config.search.chunk_size.has_value() && *config.search.chunk_size > 0) {
    if (*config.search.chunk_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("search.chunk_size exceeds the maximum supported prefill chunk.");
    }
    config.model.qwen4_graph.prefill.chunk = static_cast<int>(*config.search.chunk_size);
    config.search.chunk_size.reset();
  }
  if (has_dynamic_batching_kv && config.model.qwen4_graph.prefill.enabled &&
      EffectiveQwen4PrefillChunkTokens(config.model.qwen4_graph) >
          static_cast<size_t>(config.model.qwen4_graph.kv_capacity)) {
    config.model.qwen4_graph.prefill.chunk = config.model.qwen4_graph.kv_capacity;
  }
  ValidateQwen4PrefillChunkShape(config.model.qwen4_graph);
  return has_dynamic_batching_kv;
}

std::shared_ptr<PrefixSnapshotCache> CreateQwen4PrefixSnapshotCache(const Config& config) {
  const auto& batching = config.engine.dynamic_batching;
  if (!IsPrefixCachingRequested(config)) return nullptr;
  const char* disabled = nullptr;
  if (batching->max_snapshots.value_or(1) == 0)
    disabled = "max_snapshots is zero";
  else if (ResolveQwen4MaxBatchSize(config) != 1)
    disabled = "multiple request slots are configured";
  else if (batching->snapshot_cache.Configured() && !batching->snapshot_cache.Enabled())
    disabled = "snapshot_cache tier budgets are all zero";
  if (disabled) {
    if (batching->prefix_caching.value_or(false) && g_log.enabled && g_log.warning)
      Log("warning", "Native Qwen prefix caching is inactive: %s.", disabled);
    return nullptr;
  }
  return CreateNativePrefixSnapshotCache(config);
}

Qwen4GraphModel::Qwen4GraphModel(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{PreflightQwen4GraphModelConfig(std::move(config))}, memory_budget_{*this} {
  prefix_snapshot_cache_ = CreateQwen4PrefixSnapshotCache(*config_);
  memory_budget_.Configure(config_->engine.dynamic_batching, prefix_snapshot_cache_);
  // Single-slot normalization clears dynamic_batching, so consume its cache and memory settings first.
  const bool has_dynamic_batching_kv = ApplyQwen4DynamicBatchingConfig(*config_);
  const auto& q = config_->model.qwen4_graph;
  const bool separate_prefill_sessions =
      q.prefill.enabled && !q.prefill.dense.filename.empty() &&
      q.prefill.dense.filename != config_->model.decoder.filename;
  if (!p_device_ || p_device_->GetType() != DeviceType::CUDA)
    throw std::runtime_error("qwen4_graph requires the CUDA execution provider");

  // Token selection is done by the device loop; the Engine's Search only does bookkeeping (EOS, max length), on the CPU so
  // that committing a token never synchronises the CUDA stream the look-ahead cycle runs on.
  p_device_scoring_ = GetDeviceInterface(DeviceType::CPU);

  const auto start = Clock::now();
  const std::filesystem::path root = std::filesystem::weakly_canonical(std::filesystem::path{config_->config_path.string()});
  // Prefer the built-in plane compiled into onnxruntime-genai-cuda when it supports the package so runtime PLE optimizations
  // apply even when older packages carry a legacy provider/qwen4_plane.dll; ORT_QWEN4_USE_PACKAGED_PLANE=1 forces packaged.
  bool use_packaged_plane = false;
  GetQwen4Env("USE_PACKAGED_PLANE", use_packaged_plane);
  Qwen4EmbeddingFormat embed_format = Qwen4EmbeddingFormat::kNone;
  if (!use_packaged_plane) {
    try {
      auto builtin_plane = std::make_unique<Qwen4Plane>(std::filesystem::path{});
      builtin_plane->Check(builtin_plane->set_device(p_device_->GetDeviceId(nullptr)), "cudaSetDevice");
      embed_format = RequireQwen4PackageSupportedByPlane(*builtin_plane, *config_, root);
      plane_ = std::move(builtin_plane);
    } catch (const std::exception& e) {
      if (g_log.enabled) {
        Log("qwen4_graph") << "using the packaged plane library: the built-in plane cannot serve this package ("
                           << e.what() << ")" << std::endl;
      }
      plane_.reset();
    } catch (...) {
      plane_.reset();
    }
  }
  if (!plane_) {
    plane_ = std::make_unique<Qwen4Plane>(ResolveQwen4PlaneLibraryPath(root, q.plane_library, kQwen4WindowsHost));
    plane_->Check(plane_->set_device(p_device_->GetDeviceId(nullptr)), "cudaSetDevice");
    embed_format = RequireQwen4PackageSupportedByPlane(*plane_, *config_, root);
  }

  // The target graph decides how the slots are batched: choose it now (the MTP-drafts test hook may pick another one), and for
  // several slots read its output names from the model file, so that a target the batched device cannot serve is refused
  // before any weight is uploaded. The check against the session below stays authoritative.
  // The graph is chosen once, and the pre-upload reader below and CreateSession open that same file. ORT_QWEN4_CONTEXT_LENGTH
  // is read once as well: it also decides how the context settings follow the graph.
  const std::string context_env_val = GetQwen4Env("CONTEXT_LENGTH");
  const std::string drafts_env_val = GetQwen4Env("MTP_DRAFTS");
  const bool explicit_context_env = !context_env_val.empty();
  const std::string context_request =
      explicit_context_env ? context_env_val
                           : (has_dynamic_batching_kv ? std::to_string(config_->model.context_length) : std::string{});
  const auto package_has_file = [&](const std::string& file) {
    if (config_->model_data_spans_.count(file) != 0) return true;
    std::error_code error;
    return !config_->memory_assets_only_ && std::filesystem::is_regular_file(root / file, error);
  };
  const auto read_kv_layers = [&](const std::string& file) {
    return ReadKvCacheLayers(file, false, config_->model.decoder.session_options);
  };
  // A target graph chosen in place of the configured decoder graph (a context tier, an MTP draft count, or an offload
  // target) must store the decoder graph's KV cache formats, so a format variant that the config or a runtime profile
  // selected stays in effect; one whose formats cannot be confirmed is not used. A package without the configured
  // decoder file has no graph to keep.
  const std::string decoder_filename = config_->model.decoder.filename;
  const auto decoder_kv_layers = read_kv_layers(decoder_filename);
  const bool format_declared = config_->model.decoder.kv_cache.has_value();
  const bool keep_kv_formats = (format_declared || package_has_file(decoder_filename)) &&
                               Qwen4GraphChoiceKeepsKvFormats(decoder_kv_layers, format_declared);
  const auto package_has_target_graph = [&](const std::string& file) {
    if (!package_has_file(file)) return false;
    if (!keep_kv_formats || file == decoder_filename) return true;
    const auto layers = read_kv_layers(file);
    if (decoder_kv_layers.has_value() && layers.has_value() && SameQwen4KvFormats(*layers, *decoder_kv_layers)) {
      return true;
    }
    if (g_log.enabled) {
      Log("qwen4_graph") << file << " is not known to store the KV cache formats of " << decoder_filename
                         << ", so it is not used as the target graph" << std::endl;
    }
    return false;
  };
  const std::string mtp_drafts = drafts_env_val;
  std::string target_filename =
      ResolveQwen4TargetGraphFilename(decoder_filename, context_request, mtp_drafts, package_has_target_graph);
  std::string head_r2_filename = q.fold.head_r2.filename;
  std::string head_s1_filename = q.head.filename_s1;
  std::string head_s2_filename = q.head.filename_s2;
  if (q.fold.enabled && !q.fold.head_r2.filename.empty() && config_->model.dflash2.filename.empty()) {
    head_r2_filename = ResolveQwen4AuxiliaryGraphFilename(q.fold.head_r2.filename, context_request, package_has_file);
  } else if (!q.fold.enabled && q.mtp.enabled) {
    head_s1_filename = ResolveQwen4AuxiliaryGraphFilename(q.head.filename_s1, context_request, package_has_file);
    head_s2_filename = ResolveQwen4AuxiliaryGraphFilename(q.head.filename_s2, context_request, package_has_file);
  }
  const Qwen4MoeOffloadSettings moe_offload =
      ParseQwen4MoeOffloadSettings(config_->model.decoder.session_options.config_entries);
  const size_t request_slots = ResolveQwen4MaxBatchSize(*config_);
  // Expert reads dominate a step when the experts are offloaded: a constrained offload takes the package's S=4 multi-draft
  // graph, which commits more tokens per step, where that graph can run (see SelectQwen4OffloadTargetGraph).
  const std::string resolved_filename = target_filename;
  target_filename =
      SelectQwen4OffloadTargetGraph(resolved_filename, moe_offload, context_request, mtp_drafts,
                                    !config_->model.dflash2.filename.empty(), request_slots, package_has_target_graph);
  if (g_log.enabled && target_filename != resolved_filename) {
    Log("qwen4_graph") << "the decoder offloads experts under a budget: target graph " << target_filename << " instead of "
                       << resolved_filename << " (ORT_QWEN4_MTP_DRAFTS=0 keeps " << resolved_filename << ")" << std::endl;
  }
  auto target_kv_layers = read_kv_layers(target_filename);
  // Several request slots need the fold stack and the unified prefill, and no layer with a CPTC / recent-window format
  // (the graph's own k_cache_format / v_cache_format included): refuse the rest here, not at the first decode.
  ValidateQwen4MultiSlotConfig(*config_, Qwen4KvLayersOf(target_kv_layers));
  if (!config_->memory_assets_only_ && config_->model_data_spans_.count(target_filename) == 0) {
    ValidateQwen4TargetModelFile(request_slots, root / target_filename);
    if (q.fold.enabled) {
      target_head_rows_ = ReadQwen4OnnxSpeculativePrefixCommitHeadRows(root / target_filename);
    }
  }
  // Device copy of the initializers several sessions have in common (optional)
  if (!q.prefill.weights_pool.empty()) {
    // A step reads a few rows of the embedding table, so device memory that is short can go to the KV cache or the experts.
    bool host_map_embed = q.host_embedding.value_or(moe_offload.enabled);
    GetQwen4Env("HOST_MAP_EMBED", host_map_embed);
    pool_ = std::make_unique<Qwen4WeightPool>(*plane_, root / q.prefill.weights_pool, root, *p_device_->GetMemoryInfo(),
                                              8, host_map_embed);
    if (g_log.enabled) Log("qwen4_graph") << "weight pool " << SecondsSince(start) << " s" << std::endl;
    pool_->AddTo(*session_options_, "target");
    ForgetReplacedKvScales(target_kv_layers);  // read before the pool existed
  }

  if (!config_->model.embedding.shared_initializers.empty()) {
    throw std::runtime_error("qwen4_graph: model.embedding.shared_initializers is not supported.");
  }

  // Standard CPU embedding.onnx session (Gather on CPU EP) + zero-copy UVA mapping of embedding.onnx.data for decode graphs.
  if (!config_->model.embedding.filename.empty()) {
    embedding_session_options_ = OrtSessionOptions::Create();
    Config::SessionOptions cpu_options = config_->model.embedding.session_options.value_or(Config::SessionOptions{});
    if (!cpu_options.intra_op_num_threads) cpu_options.intra_op_num_threads = 1;
    CreateSessionOptionsFromConfig(cpu_options, *embedding_session_options_, false, true, false, false);
    session_embedding_ = CreateSession(ort_env, config_->model.embedding.filename, embedding_session_options_.get());
    embedding_run_options_ = OrtRunOptions::Create();
    if (config_->model.embedding.run_options) {
      for (const auto& [key, value] : *config_->model.embedding.run_options) {
        embedding_run_options_->AddConfigEntry(key.c_str(), value.c_str());
      }
    }
    // Only the BF16 or the INT8 vocab_size x hidden_size table is mapped: nothing may gather rows from any other file.
    if (embed_format != Qwen4EmbeddingFormat::kNone) {
      const std::filesystem::path embed_data_path = root / (config_->model.embedding.filename + ".data");
      embed_mapping_ = std::make_unique<Qwen4FileMapping>(*plane_, embed_data_path, true);
      const std::vector<int64_t> embed_shape{config_->model.vocab_size, config_->model.decoder.hidden_size};
      const Qwen4EmbeddingFormat mapped_format = SelectQwen4EmbeddingFormat(
          *plane_, embed_data_path, embed_mapping_->size(), embed_shape[0], embed_shape[1]);
      if (mapped_format != embed_format) {
        const size_t mapped_bytes = embed_mapping_->size();
        embed_mapping_.reset();
        throw std::runtime_error("qwen4_graph: the mapped embedding table " + embed_data_path.string() +
                                 " changed size (" + std::to_string(mapped_bytes) +
                                 " bytes) and no longer matches the validated embedding format");
      }
      if (embed_format == Qwen4EmbeddingFormat::kBf16) {
        embed_is_int8_ = false;
        embed_values_.push_back(OrtValue::CreateTensor(
            *p_device_->GetMemoryInfo(), embed_mapping_->device_data(),
            Qwen4EmbeddingTableBytes(embed_format, embed_shape[0], embed_shape[1]), embed_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
        for (const char* name : {"model.embed_tokens.weight", "head.mtp.embed_tokens.weight"}) {
          session_options_->AddInitializer(name, *embed_values_.back());
        }
      } else {
        embed_is_int8_ = true;
        const size_t table_i8_bytes = static_cast<size_t>(embed_shape[0]) * static_cast<size_t>(embed_shape[1]);
        embed_values_.push_back(OrtValue::CreateTensor(
            *p_device_->GetMemoryInfo(), embed_mapping_->device_data(), table_i8_bytes, embed_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8));
        for (const char* name : {"model.embed_tokens.weight", "head.mtp.embed_tokens.weight"}) {
          session_options_->AddInitializer(name, *embed_values_.back());
        }
        const std::vector<int64_t> scale_shape{config_->model.vocab_size, 1};
        const size_t scale_bytes = static_cast<size_t>(scale_shape[0]) * sizeof(float);
        embed_values_.push_back(OrtValue::CreateTensor(
            *p_device_->GetMemoryInfo(), embed_mapping_->device_data() + table_i8_bytes, scale_bytes, scale_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
        session_options_->AddInitializer("model.embed_tokens.weight.row_scales", *embed_values_.back());
      }
    }
  }

  // Estimate the capacity before session creation using the package's tier padding, the target ONNX graph's declared
  // cache shapes (confirming symbolic cache dimensions before applying an explicit tier request), or the configured
  // fallback. SyncQwen4GraphContext below still derives the execution settings from the loaded graph.
  std::optional<std::vector<Qwen4CacheInput>> pre_session_cache_inputs;
  auto& target_limits = target_limits_;
  if (const auto model_data_it = config_->model_data_spans_.find(target_filename);
      model_data_it != config_->model_data_spans_.end() && !model_data_it->second.empty()) {
    pre_session_cache_inputs = ReadQwen4OnnxCacheInputs(model_data_it->second);
    target_limits = ReadQwen4OnnxGraphLimits(model_data_it->second);
  } else if (!config_->memory_assets_only_) {
    pre_session_cache_inputs = ReadQwen4OnnxCacheInputs(root / target_filename);
    target_limits = ReadQwen4OnnxGraphLimits(root / target_filename);
  }
  const int64_t pre_session_graph_positions =
      pre_session_cache_inputs.has_value() ? ResolveQwen4GraphKvCapacity(*pre_session_cache_inputs) : 0;
  const Qwen4TargetBudget target_budget = ResolveQwen4TargetBudget(
      target_filename, explicit_context_env, context_request, q.kv_capacity, pre_session_cache_inputs,
      has_dynamic_batching_kv, target_limits);
  const auto& context_tier = target_budget.context_tier;
  const int budget_kv_capacity = target_budget.kv_capacity;
  // The config field and the filename CreateSession opens below must name the same head graph.
  config_->model.qwen4_graph.fold.head_r2.filename =
      SelectQwen4TierHeadR2Filename(q.fold.head_r2.filename, context_tier, package_has_file);
  head_r2_filename = SelectQwen4TierHeadR2Filename(head_r2_filename, context_tier, package_has_file);
  // On unless ORT_QWEN4_ADAPTIVE_CTX_BUDGET is 0/false; unset and empty keep the default, and invalid values throw.
  bool adaptive_budget = true;
  GetQwen4Env("ADAPTIVE_CTX_BUDGET", adaptive_budget);
  if (g_log.enabled && moe_offload.enabled) {
    if (!adaptive_budget) {
      Log("qwen4_graph") << "ORT_QWEN4_ADAPTIVE_CTX_BUDGET disables the adaptive context budget" << std::endl;
    } else if (!context_tier) {
      if (pre_session_graph_positions > 0) {
        Log("qwen4_graph") << "adaptive context budget: " << target_filename
                           << " declares static kv_capacity " << budget_kv_capacity << std::endl;
      } else {
        Log("qwen4_graph") << "adaptive context budget: " << target_filename
                           << " is not named after a context tier, so the offload budgets follow the configured kv_capacity "
                           << budget_kv_capacity << std::endl;
      }
    }
  }
  // A Stage 0 pipeline keeps its KV on two GPUs, which the elastic KV store (one device) does not cover; it uses the
  // VMM demand-paged KV tensors instead. The layout is the one the preflight resolved (environment overrides included),
  // the same the sessions are created for: an "auto" that found a single GPU keeps the elastic KV store.
  const Qwen4MultiGpuLayout multi_gpu_layout = ReadResolvedQwen4MultiGpuLayout(
      config_->model.qwen4_graph.pipeline_devices, config_->model.qwen4_graph.parallel_devices);
  const bool pipeline_requested = multi_gpu_layout.pipeline.has_value();
  const bool elastic_kv = !pipeline_requested &&
                          ShouldUseQwen4ElasticKv(moe_offload.enabled, separate_prefill_sessions, budget_kv_capacity,
                                                  Qwen4SupportsElasticKv(p_device_->GetDeviceId(nullptr)));
  bool vmm_kv_requested = true;
  GetQwen4Env("VMM_KV", vmm_kv_requested);
  if (const std::string vmm_init_env = GetQwen4Env("VMM_INITIAL_TOKENS"); !vmm_init_env.empty()) {
    const int parsed = std::atoi(vmm_init_env.c_str());
    if (parsed >= 1024) vmm_initial_kv_tokens_ = static_cast<size_t>(parsed);
  }
  if (vmm_kv_requested && !elastic_kv && plane_->SupportsVmm() &&
      static_cast<size_t>(budget_kv_capacity) >= 1024) {
    size_t gran_probe = 0;
    if (plane_->vmm_granularity(p_device_->GetDeviceId(nullptr), &gran_probe) == 0 && gran_probe > 0) {
      vmm_kv_enabled_ = true;
      ort_set_elastic_reclaim_fn_ = reinterpret_cast<Qwen4OrtSetElasticReclaimFn>(
          Qwen4FindCudaEpSymbol("OrtCudaMoeSetDeviceElasticReclaimBytes"));
    }
  }
  int kv_elem_bytes = 0;
  int detected_qsa_layers = 0;
  if (pre_session_cache_inputs.has_value()) {
    for (const auto& ci : *pre_session_cache_inputs) {
      const auto suffix = std::string_view(ci.name).substr(ci.name.rfind('.') + 1);
      const bool is_cache_input = StartsWith(ci.name, "past_key_values.");
      if (is_cache_input && suffix == "key") {
        ++detected_qsa_layers;
      }
      if (kv_elem_bytes == 0 && is_cache_input && (suffix == "key" || suffix == "value") && ci.elem_type != 0) {
        if (ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
            ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) {
          kv_elem_bytes = 2;
        } else if (ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          kv_elem_bytes = 4;
        } else if (ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ||
                   ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
                   ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN ||
                   ci.elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2) {
          kv_elem_bytes = 1;
        }
      }
    }
  }
  const int total_qsa_layers = (detected_qsa_layers > 0) ? detected_qsa_layers : 12;
  // The cache layers of every graph that runs as a session of its own: the target and the head graphs. A graph is
  // classified by the formats it stores; one that cannot be read by the formats its config declares.
  const bool uses_head_r2 = q.fold.enabled && !head_r2_filename.empty() && config_->model.dflash2.filename.empty();
  const bool uses_head_kv = q.fold.enabled && separate_prefill_sessions && !q.prefill.head_kv.filename.empty();
  const bool uses_head_s12 = !q.fold.enabled && q.mtp.enabled;
  const auto graph_features = [](const Config& config, const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) {
    return ResolveQwen4KvFormatFeatures(config, Qwen4KvLayersOf(layers));
  };
  const auto auxiliary_config = [&](const std::optional<Config::SessionOptions>& configured, bool inherit) {
    Config aux = *config_;
    aux.model.decoder.session_options =
        ResolveQwen4AuxiliarySessionOptions(config_->model.decoder.session_options, configured, inherit);
    if (!inherit) aux.model.decoder.kv_cache.reset();
    return aux;
  };
  std::optional<Config> head_r2_config, head_kv_config, head_s12_config;
  if (uses_head_r2) head_r2_config = auxiliary_config(q.fold.head_r2.session_options, true);
  if (uses_head_kv) head_kv_config = auxiliary_config(q.prefill.head_kv.session_options, false);
  if (uses_head_s12) head_s12_config = auxiliary_config(q.head.session_options, true);
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> head_r2_kv_layers, head_kv_kv_layers, head_s1_kv_layers,
      head_s2_kv_layers;
  const auto read_head_kv_layers = [&](const std::string& file, const Config& config) {
    return ReadKvCacheLayers(file, false, config.model.decoder.session_options);
  };
  if (uses_head_r2) head_r2_kv_layers = read_head_kv_layers(head_r2_filename, *head_r2_config);
  if (uses_head_kv) head_kv_kv_layers = read_head_kv_layers(q.prefill.head_kv.filename, *head_kv_config);
  if (uses_head_s12) {
    head_s1_kv_layers = read_head_kv_layers(head_s1_filename, *head_s12_config);
    head_s2_kv_layers = read_head_kv_layers(head_s2_filename, *head_s12_config);
  }

  // The fold target's head caches; a target without them (a DFlash2 stack) binds no head state.
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> fold_head_layers;
  if (target_kv_layers.has_value()) {
    fold_head_layers.emplace();
    for (const auto& layer : *target_kv_layers) {
      if (StartsWith(layer.key_input, "head.")) fold_head_layers->push_back(layer);
    }
  }
  if (uses_head_r2 && (!fold_head_layers.has_value() || !fold_head_layers->empty())) {
    ValidateQwen4SharedHeadKvFormats({target_filename, fold_head_layers}, {head_r2_filename, head_r2_kv_layers});
  }
  if (uses_head_s12) {
    ValidateQwen4SharedHeadKvFormats({head_s1_filename, head_s1_kv_layers}, {head_s2_filename, head_s2_kv_layers});
  }

  // Each ORT session keeps the sink/ring state of a CPTC cache privately: refuse a CPTC head cache that several share.
  if (Qwen4MtpHeadKvSessionCount(*config_) > 1) {
    const auto head_uses_cptc = [&](const Config& config, const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) {
      return graph_features(config, layers).uses_cptc_or_window;
    };
    bool head_cptc = false;
    if (q.fold.enabled) {
      if (!fold_head_layers.has_value() || !fold_head_layers->empty()) head_cptc = head_uses_cptc(*config_, fold_head_layers);
      if (uses_head_r2) head_cptc = head_cptc || head_uses_cptc(*head_r2_config, head_r2_kv_layers);
      if (uses_head_kv) head_cptc = head_cptc || head_uses_cptc(*head_kv_config, head_kv_kv_layers);
    } else {
      head_cptc = head_uses_cptc(*head_s12_config, head_s1_kv_layers) || head_uses_cptc(*head_s12_config, head_s2_kv_layers);
    }
    ValidateQwen4MtpHeadKvFormat(*config_, head_cptc);
  }

  Qwen4KvFormatFeatures kv_features = graph_features(*config_, target_kv_layers);
  const auto validate_cptc_capture = [](const Config& config, const Qwen4KvFormatFeatures& features) {
    if (features.uses_cptc_or_window && IsGraphCaptureEnabled(config.model.decoder.session_options)) {
      throw std::runtime_error("qwen4_graph: CPTC / recent-window KV formats do not support CUDA graph capture");
    }
  };
  // Pipeline stages split the target graph and inherit its capture settings. The dense and head-KV prefill sessions
  // always disable capture, while the other auxiliary sessions can inherit or explicitly enable it.
  validate_cptc_capture(*config_, kv_features);
  // Auxiliary heads only contribute safety flags: the host-streamed store whose element width sizes pinned-host and
  // streaming reserves is the target KV cache, so its resolved width is kept even when a head resolves another format.
  const auto merge_features = [&](const Qwen4KvFormatFeatures& f) {
    kv_features.disables_host_streaming = kv_features.disables_host_streaming || f.disables_host_streaming;
    kv_features.uses_cptc_or_window = kv_features.uses_cptc_or_window || f.uses_cptc_or_window;
  };
  const auto merge_capturable_head = [&](const Config& config,
                                         const std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) {
    const auto features = graph_features(config, layers);
    validate_cptc_capture(config, features);
    merge_features(features);
  };
  if (uses_head_r2) merge_capturable_head(*head_r2_config, head_r2_kv_layers);
  if (uses_head_kv) merge_features(graph_features(*head_kv_config, head_kv_kv_layers));
  if (uses_head_s12) {
    merge_capturable_head(*head_s12_config, head_s1_kv_layers);
    merge_capturable_head(*head_s12_config, head_s2_kv_layers);
  }
  cptc_kv_cache_ = kv_features.uses_cptc_or_window;
  if (cptc_kv_cache_ && prefix_snapshot_cache_ != nullptr && g_log.enabled && g_log.warning) {
    Log("warning",
        "Native Qwen prefix caching disabled: CPTC / recent-window KV formats maintain kernel-private sink/ring state.");
  }
  if (!kv_features.disables_host_streaming && kv_features.resolved_elem_bytes > 0) {
    kv_elem_bytes = kv_features.resolved_elem_bytes;
  }
  const int resolved_hot_cache_tokens =
      ResolveQwen4KvHotCacheTokens(*config_, moe_offload, budget_kv_capacity, request_slots,
                                   elastic_kv || vmm_kv_enabled_, prefix_snapshot_cache_ != nullptr);
  const int requested_hot_cache_tokens = kv_features.disables_host_streaming ? 0 : resolved_hot_cache_tokens;
  if (kv_features.disables_host_streaming) {
    if (resolved_hot_cache_tokens > 0 && g_log.enabled && g_log.warning) {
      Log("warning",
          "QSA host-mapped KV cache streaming disabled: dynamic/rotated/packed/CPTC KV formats require device-resident caches.");
    }
    session_options_->AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", "0");
    session_options_->AddConfigEntry("ep.cuda.dsa_kv_stream_layers", "0");
  }
  if (requested_hot_cache_tokens > 0 && kv_elem_bytes <= 0) {
    if (g_log.enabled && g_log.warning) {
      Log("warning",
          "QSA KV cache streaming disabled: could not determine past_key_values element type before session creation.");
    }
    session_options_->AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", "0");
    kv_hot_cache_tokens_ = 0;
    streamed_qsa_layers_ = 0;
  } else {
    kv_hot_cache_tokens_ = requested_hot_cache_tokens;
    std::optional<int> configured_stream_layers;
    for (const auto& [k, v] : config_->model.decoder.session_options.config_entries) {
      if (k == "ep.cuda.dsa_kv_stream_layers" && !v.empty()) {
        int64_t val = 0;
        bool ok = true;
        for (char ch : v) {
          if (ch < '0' || ch > '9') {
            ok = false;
            break;
          }
          val = val * 10 + (ch - '0');
          if (val > std::numeric_limits<int>::max()) {
            ok = false;
            break;
          }
        }
        if (ok) configured_stream_layers = static_cast<int>(val);
      }
    }
    streamed_qsa_layers_ = ResolveQwen4StreamedQsaLayers(
        budget_kv_capacity, kv_hot_cache_tokens_, kv_elem_bytes, std::nullopt, total_qsa_layers,
        configured_stream_layers);
  }
  const bool kv_stream_enabled = (kv_hot_cache_tokens_ > 0 && streamed_qsa_layers_ > 0);
  if (kv_stream_enabled) {
    const uint64_t streamed_host_kv_bytes = static_cast<uint64_t>(streamed_qsa_layers_) *
                                            static_cast<uint64_t>(budget_kv_capacity) * 1024ULL *
                                            static_cast<uint64_t>(kv_elem_bytes);
    session_options_->AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", std::to_string(kv_hot_cache_tokens_).c_str());
    session_options_->AddConfigEntry("ep.cuda.dsa_streamed_host_kv_bytes",
                                     std::to_string(streamed_host_kv_bytes).c_str());
    if (prefix_snapshot_cache_ != nullptr && g_log.enabled && g_log.warning) {
      Log("warning", "Native Qwen prefix caching is inactive: QSA KV cache streaming is enabled.");
    }
    if (g_log.enabled) {
      Log("qwen4_graph") << "QSA KV streaming enabled: kv_capacity=" << budget_kv_capacity
                         << ", hot_cache_tokens=" << kv_hot_cache_tokens_
                         << ", streamed_qsa_layers=" << streamed_qsa_layers_ << "/" << total_qsa_layers
                         << ", kv_elem_bytes=" << kv_elem_bytes << std::endl;
    }
  } else {
    if (requested_hot_cache_tokens > 0) {
      session_options_->AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", "0");
    }
    kv_hot_cache_tokens_ = 0;
    streamed_qsa_layers_ = 0;
  }
  const bool elastic_offload_coord =
      vmm_kv_enabled_ && request_slots == 1 && !kv_stream_enabled && (ort_set_elastic_reclaim_fn_ != nullptr) &&
      moe_offload.enabled && adaptive_budget;
  int offload_admission_kv_capacity = budget_kv_capacity;
  const Qwen4MoeOffloadSettings adj_offload = AdjustQwen4MoeOffloadForVmmKv(
      moe_offload, budget_kv_capacity, vmm_initial_kv_tokens_, elastic_offload_coord, &offload_admission_kv_capacity);
  for (const auto& [key, value] : Qwen4MoeOffloadSessionEntries(
           adj_offload, root, offload_admission_kv_capacity, adaptive_budget, request_slots, elastic_kv,
           kv_hot_cache_tokens_, streamed_qsa_layers_, kv_elem_bytes, total_qsa_layers)) {
    session_options_->AddConfigEntry(key.c_str(), value.c_str());
  }
  ApplyQwen4CudaPrefillDefaults(*session_options_,
                                QueryQwen4ComputeMajor(*plane_, p_device_->GetDeviceId(nullptr)));
  if (plane_->submit) session_options_->AddConfigEntry(kQwen4DeferGraphSubmission, "1");
  const auto target_footprint = [&](int kv_capacity) {
    const auto gguf_sz = GetGgufInitializerByteSizes();
    const auto* gguf_ptr = gguf_sz.empty() ? nullptr : &gguf_sz;
    const auto slots = static_cast<int>(request_slots);
    if (const auto mdit = config_->model_data_spans_.find(target_filename);
        mdit != config_->model_data_spans_.end() && !mdit->second.empty()) {
      return InspectQwen4OnnxLayerFootprint(mdit->second, kv_capacity, slots, 2, gguf_ptr);
    }
    if (config_->memory_assets_only_) return Qwen4ModelLayerFootprint{};
    return InspectQwen4OnnxLayerFootprintFile(root / target_filename, kv_capacity, slots, 2, gguf_ptr);
  };
  if (elastic_kv && multi_gpu_layout.parallel.empty() && Qwen4CanReleaseQMoEVram()) {
    // MoEPacked experts can always be released for the elastic KV store. QMoE keeps its experts in pages that can be
    // released only when asked to, for up to this many bytes: the growth of the store and the buffers of a prompt.
    constexpr uint64_t kPromptBufferBytes = 1152ULL << 20;
    constexpr const char* kReclaimKey = "session.moe.offload.elastic_reclaim_bytes";
    try {
      const auto full = target_footprint(budget_kv_capacity);
      if (full.HasOnlyQMoE()) {
        const uint64_t growth = full.ElasticKvGrowthBytes(budget_kv_capacity, kQwen4ElasticKvInitialPositions);
        if (!session_options_->HasConfigEntry(kReclaimKey)) {
          session_options_->AddConfigEntry(kReclaimKey, std::to_string(growth + kPromptBufferBytes).c_str());
        }
        qmoe_yields_to_kv_ = true;
        if (g_log.enabled) {
          Log("qwen4_graph") << "elastic KV: grows by up to " << (growth >> 20) << " MiB into the memory of QMoE experts"
                             << std::endl;
        }
      }
    } catch (const std::exception& e) {
      // The footprint is an estimate; without it the experts keep their memory.
      if (g_log.enabled && g_log.warning) {
        Log("warning") << "elastic KV: QMoE experts keep their memory: " << e.what() << std::endl;
      }
    }
  }
  if (elastic_offload_coord) {
    constexpr uint64_t kMinVmmElasticReclaimBytes = 512ULL << 20;
    uint64_t reclaim_budget = kMinVmmElasticReclaimBytes;
    if (budget_kv_capacity > offload_admission_kv_capacity) {
      const uint64_t admission_bonus_bytes =
          static_cast<uint64_t>(request_slots) *
          static_cast<uint64_t>(budget_kv_capacity - offload_admission_kv_capacity) * 16384ULL;
      uint64_t exact_kv_growth = admission_bonus_bytes;
      try {
        const uint64_t sum_hi = target_footprint(budget_kv_capacity).KvStateBytes();
        const uint64_t sum_lo = target_footprint(offload_admission_kv_capacity).KvStateBytes();
        if (sum_hi > sum_lo) exact_kv_growth = sum_hi - sum_lo + (128ULL << 20);
      } catch (...) {
      }
      reclaim_budget =
          std::max<uint64_t>(reclaim_budget, std::max<uint64_t>(exact_kv_growth, admission_bonus_bytes + (64ULL << 20)));
    }
    single_gpu_elastic_reclaim_bytes_ = reclaim_budget;
    session_options_->AddConfigEntry("session.moe.offload.elastic_reclaim_bytes",
                                     std::to_string(single_gpu_elastic_reclaim_bytes_).c_str());
  }

  std::vector<Qwen4GpuDeviceSpec> visible_gpus;
  // A peer or pipeline layout below enables offload on the target session even when the package disables it.
  expert_placement_ = ResolveQwen4SingleGpuExpertPlacement(moe_offload);
  if (multi_gpu_layout.pipeline || !multi_gpu_layout.parallel.empty()) visible_gpus = EnumerateQwen4Gpus(*plane_);
  const auto& dual_pair = multi_gpu_layout.pipeline;
  const auto& par_devs = multi_gpu_layout.parallel;
  if (dual_pair.has_value() && !par_devs.empty()) {
    throw std::invalid_argument(
        "qwen4_graph: cannot enable both pipeline_devices and parallel_devices simultaneously");
  }
  if (par_devs.size() >= 2) {
    expert_placement_ = Qwen4ExpertPlacement::kPeer;
    if (!p_device_ || p_device_->GetType() != DeviceType::CUDA) {
      throw std::runtime_error("qwen4_graph: parallel_devices requires the CUDA execution provider");
    }
    const auto find_gpu = [&](int id) -> Qwen4GpuDeviceSpec {
      for (auto g : visible_gpus) {
        if (g.device_id != id) continue;
        QueryQwen4GpuFreeVram(*plane_, g);
        return g;
      }
      throw std::runtime_error("qwen4_graph: CUDA device " + std::to_string(id) + " is not visible");
    };
    const Qwen4GpuDeviceSpec prim_gpu = find_gpu(par_devs.front());
    std::string peer_ids_csv;
    std::string peer_banner_desc;
    for (size_t i = 1; i < par_devs.size(); ++i) {
      const Qwen4GpuDeviceSpec pg = find_gpu(par_devs[i]);
      if (i > 1) {
        peer_ids_csv += ",";
        peer_banner_desc += " || ";
      }
      peer_ids_csv += std::to_string(pg.device_id);
      peer_banner_desc += "peer" + std::to_string(i - 1) + "=GPU" + std::to_string(pg.device_id) + " (" +
                          pg.name + ", sm_" + std::to_string(pg.compute_major) + std::to_string(pg.compute_minor) +
                          ", free=" + std::to_string(pg.free_vram_bytes >> 20) + "/" +
                          std::to_string(pg.total_vram_bytes >> 20) + " MiB)";
    }
    if (!moe_offload.enabled) {
      const std::string root_str = root.string();
      session_options_->AddConfigEntry("session.moe.offload.source_root", root_str.c_str());
      session_options_->AddConfigEntry("session.moe.offload.mode", "auto");
      session_options_->AddConfigEntry("session.moe.offload.placement", "adaptive");
      session_options_->AddConfigEntry("session.moe.offload.cpu_execution", "auto");
      const auto default_prof = root / "expert-profile.bin";
      if (std::filesystem::is_regular_file(default_prof)) {
        session_options_->AddConfigEntry("session.moe.offload.popularity_file", default_prof.string().c_str());
      }
    }
    session_options_->AddConfigEntry("session.moe.offload.peer_device_ids", peer_ids_csv.c_str());
    // ORT_QWEN4_PEER_EXPERT_BYTES overrides; otherwise keep the package's value (build_package.py
    // --peer-device-expert-bytes) and fall back to "auto" only when the package sets none.
    const std::string peer_bytes_env = GetQwen4Env("PEER_EXPERT_BYTES");
    const auto& decoder_entries = config_->model.decoder.session_options.config_entries;
    const bool package_sets_peer_bytes =
        std::any_of(decoder_entries.begin(), decoder_entries.end(), [](const Config::NamedString& entry) {
          return entry.first == "session.moe.offload.peer_device_expert_bytes" && !entry.second.empty();
        });
    if (!peer_bytes_env.empty()) {
      session_options_->AddConfigEntry("session.moe.offload.peer_device_expert_bytes", peer_bytes_env.c_str());
    } else if (!package_sets_peer_bytes) {
      session_options_->AddConfigEntry("session.moe.offload.peer_device_expert_bytes", "auto");
    }
    if (g_log.enabled) {
      Log("qwen4_graph") << "multi-gpu parallel (" << par_devs.size() << " GPUs): primary=GPU" << prim_gpu.device_id
                         << " (" << prim_gpu.name << ", sm_" << prim_gpu.compute_major << prim_gpu.compute_minor
                         << ", free=" << (prim_gpu.free_vram_bytes >> 20) << "/"
                         << (prim_gpu.total_vram_bytes >> 20) << " MiB, backbone + tier-0 MoE) || "
                         << peer_banner_desc << " (parallel tier-1..N MoE + prefill waves)" << std::endl;
    }
  }
  if (dual_pair.has_value()) {
    if (!p_device_ || p_device_->GetType() != DeviceType::CUDA) {
      throw std::runtime_error("qwen4_graph: pipeline_devices requires the CUDA execution provider");
    }
    if (!plane_->SupportsMultiGpu()) {
      throw std::runtime_error("qwen4_graph: the loaded plane library '" + plane_->library_path +
                               "' lacks multi-GPU exports required by pipeline_devices");
    }
    if (request_slots > 1) {
      throw std::runtime_error("qwen4_graph: pipeline_devices currently supports max_batch_size == 1");
    }
    if (!q.prefill.dense.filename.empty()) {
      throw std::runtime_error(
          "qwen4_graph: pipeline_devices requires a unified target graph and does not support separate "
          "model.qwen4_graph.prefill.dense.filename");
    }
    dual_gpu_ = true;
    expert_placement_ = Qwen4ExpertPlacement::kSplit;
    stage0_device_id_ = dual_pair->first;
    stage1_device_id_ = dual_pair->second;

    const auto find_gpu = [&](int id) -> Qwen4GpuDeviceSpec {
      for (auto g : visible_gpus) {
        if (g.device_id != id) continue;
        QueryQwen4GpuFreeVram(*plane_, g);
        return g;
      }
      throw std::runtime_error("qwen4_graph: CUDA device " + std::to_string(id) + " is not visible");
    };
    const Qwen4GpuDeviceSpec stage0_gpu = find_gpu(stage0_device_id_);
    const Qwen4GpuDeviceSpec stage1_gpu = find_gpu(stage1_device_id_);

    // Enable hardware P2P access in both directions when supported by topology/driver (safe no-op on WDDM).
    int p2p_0_to_1 = 0, p2p_1_to_0 = 0;
    if (plane_->enable_peer_access) {
      p2p_0_to_1 = plane_->enable_peer_access(stage0_device_id_, stage1_device_id_);
      p2p_1_to_0 = plane_->enable_peer_access(stage1_device_id_, stage0_device_id_);
    }

    int explicit_split = config_->model.qwen4_graph.split_layer;
    if (const std::string split_env = GetQwen4Env("SPLIT_LAYER"); !split_env.empty()) {
      explicit_split = ParseQwen4SplitLayerOverride(split_env);
    }

    const int eff_chunk = static_cast<int>(EffectiveQwen4PrefillChunkTokens(config_->model.qwen4_graph));
    const auto gguf_bytes = GetGgufInitializerByteSizes();
    const auto* gguf_bytes_ptr = gguf_bytes.empty() ? nullptr : &gguf_bytes;
    Qwen4ModelLayerFootprint footprint;
    if (const auto model_data_it = config_->model_data_spans_.find(target_filename);
        model_data_it != config_->model_data_spans_.end() && !model_data_it->second.empty()) {
      footprint = InspectQwen4OnnxLayerFootprint(model_data_it->second, budget_kv_capacity,
                                                 static_cast<int>(request_slots), 2, gguf_bytes_ptr);
    } else {
      footprint = InspectQwen4OnnxLayerFootprintFile(root / target_filename, budget_kv_capacity,
                                                     static_cast<int>(request_slots), 2, gguf_bytes_ptr);
    }

    std::filesystem::path prof_path = root / "expert-profile.bin";
    for (const auto& [k, v] : config_->model.decoder.session_options.config_entries) {
      if (k == "session.moe.offload.popularity_file" && !v.empty()) {
        std::filesystem::path cand{v};
        prof_path = cand.is_absolute() ? cand : (root / cand);
      }
    }

    // model.embed_tokens.weight is zero-copy UVA host memory via embed_mapping_, not GPU VRAM.
    if (!embed_values_.empty()) {
      footprint.pre_layer_dense_bytes = 0;
    }

    uint64_t stage0_elastic_reclaim = 0;
    uint64_t stage1_elastic_reclaim = 0;
    const Qwen4DualGpuSplitPlan full_split_plan = PlanQwen4DualGpuSplit(
        stage0_gpu, stage1_gpu, footprint, !config_->model.dflash2.filename.empty(), eff_chunk, prof_path,
        explicit_split, pool_ ? pool_->bytes : 0ULL);
    split_plan_ = full_split_plan;
    if (vmm_kv_enabled_ && ort_set_elastic_reclaim_fn_ != nullptr &&
        static_cast<size_t>(budget_kv_capacity) > vmm_initial_kv_tokens_) {
      size_t g0 = 0;
      if (plane_->vmm_granularity(stage0_device_id_, &g0) == 0 && g0 > 0) {
        Qwen4ModelLayerFootprint fp_init;
        if (const auto model_data_it = config_->model_data_spans_.find(target_filename);
            model_data_it != config_->model_data_spans_.end() && !model_data_it->second.empty()) {
          fp_init = InspectQwen4OnnxLayerFootprint(model_data_it->second, static_cast<int>(vmm_initial_kv_tokens_),
                                                   static_cast<int>(request_slots), 2, gguf_bytes_ptr);
        } else {
          fp_init = InspectQwen4OnnxLayerFootprintFile(root / target_filename, static_cast<int>(vmm_initial_kv_tokens_),
                                                       static_cast<int>(request_slots), 2, gguf_bytes_ptr);
        }
        if (!embed_values_.empty()) fp_init.pre_layer_dense_bytes = 0;
        const Qwen4DualGpuSplitPlan init_plan_at_cut = PlanQwen4DualGpuSplit(
            stage0_gpu, stage1_gpu, fp_init, !config_->model.dflash2.filename.empty(), eff_chunk, prof_path,
            full_split_plan.split_layer, pool_ ? pool_->bytes : 0ULL);
        if (full_split_plan.stage0_reserve_device_bytes > init_plan_at_cut.stage0_reserve_device_bytes) {
          stage0_elastic_reclaim =
              (full_split_plan.stage0_reserve_device_bytes - init_plan_at_cut.stage0_reserve_device_bytes) +
              (64ULL << 20);
        }
        if (full_split_plan.stage1_reserve_device_bytes > init_plan_at_cut.stage1_reserve_device_bytes) {
          stage1_elastic_reclaim =
              (full_split_plan.stage1_reserve_device_bytes - init_plan_at_cut.stage1_reserve_device_bytes) +
              (64ULL << 20);
        }
        split_plan_ = init_plan_at_cut;
      } else {
        vmm_kv_enabled_ = false;
      }
    }

    Qwen4SplitOnnxModels split_models =
        (config_->model_data_spans_.count(target_filename) != 0 &&
         !config_->model_data_spans_.at(target_filename).empty())
            ? SplitQwen4OnnxModel(config_->model_data_spans_.at(target_filename), split_plan_.split_layer,
                                  config_->model.decoder.hidden_size, 4)
            : SplitQwen4OnnxModelFile(root / target_filename, split_plan_.split_layer,
                                      config_->model.decoder.hidden_size, 4);

    // Dumping the partitioned models is a host-side diagnostic (ORT_QWEN4_SPLIT_MODEL_DIR, or the legacy ORT_QWEN38_SPLIT_MODEL_DIR; an absolute path); a package
    // never selects a write destination. It never overwrites existing files, and a failed dump does not fail the load:
    // the sessions are always created from the in-memory partitions.
    try {
      if (const auto dump_dir = ResolveQwen4SplitModelDumpDir(GetQwen4Env("SPLIT_MODEL_DIR")); !dump_dir.empty()) {
        WriteQwen4SplitModelsToDirectory(split_models, split_plan_, dump_dir, target_filename);
        if (g_log.enabled) Log("qwen4_graph") << "wrote the split Stage 0 / Stage 1 models to " << dump_dir << std::endl;
      }
    } catch (const std::exception& e) {
      if (g_log.enabled && g_log.warning) {
        Log("warning", std::string{"qwen4_graph: split model dump skipped: "} + e.what());
      }
    }

    const auto s0_init_set = std::move(split_models.stage0_initializers);
    bridge_specs_ = std::move(split_models.bridge_tensors);
    stage0_model_bytes_ = std::move(split_models.stage0_model_bytes);
    stage1_model_bytes_ = std::move(split_models.stage1_model_bytes);

    // Create dedicated Stage 0 CUDA stream & OrtMemoryInfo on stage0_device_id_.
    stage0_stream_ = PlaneStream{*plane_, stage0_device_id_};
    stage0_memory_info_ =
        OrtMemoryInfo::Create("Cuda", OrtAllocatorType::OrtDeviceAllocator, stage0_device_id_, OrtMemTypeDefault);

    // Build Stage 0 OrtSessionOptions targeting stage0_device_id_ + stage0_stream_.
    stage0_session_options_ = OrtSessionOptions::Create();
    Config::SessionOptions s0_cfg_opts = config_->model.decoder.session_options;
    CreateSessionOptionsFromConfig(s0_cfg_opts, *stage0_session_options_, /*is_primary=*/false,
                                   /*disable_graph_capture=*/false, /*cloned_from_parent=*/false,
                                   /*append_providers=*/false);
    if (kv_features.disables_host_streaming) {
      stage0_session_options_->AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", "0");
      stage0_session_options_->AddConfigEntry("ep.cuda.dsa_kv_stream_layers", "0");
    }
    ApplyQwen4CudaPrefillDefaults(*stage0_session_options_, QueryQwen4ComputeMajor(*plane_, stage0_device_id_));
    {
      std::ostringstream sv;
      sv << reinterpret_cast<uintptr_t>(stage0_stream_.get());
      stage0_session_options_->AddConfigEntry("ep.cudaexecutionprovider.user_compute_stream", sv.str().c_str());
    }
    Config::ProviderOptions s0_po;
    s0_po.name = "cuda";
    for (const auto& po : s0_cfg_opts.provider_options) {
      if (po.name == "cuda" || po.name == "CUDAExecutionProvider") {
        s0_po = po;
        break;
      }
    }
    {
      bool found_dev = false;
      for (auto& kv : s0_po.options) {
        if (kv.first == "device_id") {
          kv.second = std::to_string(stage0_device_id_);
          found_dev = true;
        }
      }
      if (!found_dev) s0_po.options.emplace_back("device_id", std::to_string(stage0_device_id_));
    }
    if (!AppendExecutionProviderV2(*stage0_session_options_, s0_po, DeviceType::CUDA, "CUDAExecutionProvider")) {
      auto ort_po = OrtCUDAProviderOptionsV2::Create();
      std::vector<const char*> keys, vals;
      for (const auto& [k, v] : s0_po.options) {
        keys.push_back(k.c_str());
        vals.push_back(v.c_str());
      }
      ort_po->Update(keys.data(), vals.data(), keys.size());
      ort_po->UpdateValue("user_compute_stream", stage0_stream_.get());
      stage0_session_options_->AppendExecutionProvider_CUDA_V2(*ort_po);
    }

    // An explicitly configured external-initializers folder takes precedence, as in the single-session path
    // (Model::CreateSession); the split graph's own directory is only the default.
    constexpr const char* ext_folder_key = kExternalInitializersFolderKey;
    const auto& config_entries = config_->model.decoder.session_options.config_entries;
    const auto configured_folder = std::find_if(config_entries.rbegin(), config_entries.rend(),
                                                [=](const auto& entry) { return entry.first == ext_folder_key; });
    std::string ext_folder;
    if (configured_folder == config_entries.rend()) {
      ext_folder = Qwen4SplitExternalInitializersFolder(root, target_filename).string();
    } else if (!configured_folder->second.empty()) {
      ext_folder = config_->ResolvePath(configured_folder->second).string();
    }
    for (OrtSessionOptions* stage_options : {stage0_session_options_.get(), session_options_.get()}) {
      if (!stage_options->HasConfigEntry(ext_folder_key))
        stage_options->AddConfigEntry(ext_folder_key, ext_folder.c_str());
    }

    AddGgufInitializers(*stage0_session_options_, &s0_init_set);
    if (embed_mapping_ && !embed_values_.empty() && s0_init_set.count("model.embed_tokens.weight")) {
      const std::vector<int64_t> embed_shape{config_->model.vocab_size, config_->model.decoder.hidden_size};
      if (!embed_is_int8_) {
        stage0_embed_values_.push_back(OrtValue::CreateTensor(
            *stage0_memory_info_, embed_mapping_->device_data(),
            Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kBf16, embed_shape[0], embed_shape[1]), embed_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
        stage0_session_options_->AddInitializer("model.embed_tokens.weight", *stage0_embed_values_.back());
      } else {
        const size_t table_i8_bytes = static_cast<size_t>(embed_shape[0]) * static_cast<size_t>(embed_shape[1]);
        stage0_embed_values_.push_back(OrtValue::CreateTensor(
            *stage0_memory_info_, embed_mapping_->device_data(), table_i8_bytes, embed_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8));
        stage0_session_options_->AddInitializer("model.embed_tokens.weight", *stage0_embed_values_.back());
        const std::vector<int64_t> scale_shape{config_->model.vocab_size, 1};
        const size_t scale_bytes = static_cast<size_t>(scale_shape[0]) * sizeof(float);
        stage0_embed_values_.push_back(OrtValue::CreateTensor(
            *stage0_memory_info_, embed_mapping_->device_data() + table_i8_bytes, scale_bytes, scale_shape,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
        stage0_session_options_->AddInitializer("model.embed_tokens.weight.row_scales", *stage0_embed_values_.back());
      }
    }

    // Configure per-stage MoE offload budgets using live post-dense auto-admission so each GPU fills its exact
    // remaining VRAM after its stage's dense weights are loaded, reserving only post-session KV/drafter/activation headroom.
    auto apply_stage_offload = [&](OrtSessionOptions& opts, uint64_t /*dev_exp_bytes*/, uint64_t res_bytes,
                                   uint64_t work_bytes, uint64_t elastic_bytes) {
      opts.AddConfigEntry("session.moe.offload.source_root", ext_folder.c_str());
      if (!moe_offload.enabled) {
        opts.AddConfigEntry("session.moe.offload.mode", "auto");
        opts.AddConfigEntry("session.moe.offload.placement", "adaptive");
        opts.AddConfigEntry("session.moe.offload.cpu_execution", "auto");
        if (std::filesystem::is_regular_file(prof_path)) {
          opts.AddConfigEntry("session.moe.offload.popularity_file", prof_path.string().c_str());
        }
      }
      opts.AddConfigEntry("session.moe.offload.device_expert_bytes", "auto");
      opts.AddConfigEntry("session.moe.offload.reserve_device_bytes", std::to_string(res_bytes).c_str());
      opts.AddConfigEntry("session.moe.offload.device_working_bytes", std::to_string(work_bytes).c_str());
      opts.AddConfigEntry("session.moe.offload.elastic_reclaim_bytes", std::to_string(elastic_bytes).c_str());
    };
    apply_stage_offload(*stage0_session_options_, split_plan_.stage0_device_expert_bytes,
                        split_plan_.stage0_reserve_device_bytes, split_plan_.stage0_working_bytes,
                        stage0_elastic_reclaim);
    apply_stage_offload(*session_options_, split_plan_.stage1_device_expert_bytes,
                        split_plan_.stage1_reserve_device_bytes, split_plan_.stage1_working_bytes,
                        stage1_elastic_reclaim);

    if (g_log.enabled) {
      Log("qwen4_graph") << "dual-gpu pipeline: stage0=GPU" << stage0_device_id_ << " (" << stage0_gpu.name << ", sm_"
                         << stage0_gpu.compute_major << stage0_gpu.compute_minor << ", free="
                         << (stage0_gpu.free_vram_bytes >> 20) << "/" << (stage0_gpu.total_vram_bytes >> 20)
                         << " MiB, layers 0.." << (split_plan_.split_layer - 1) << ", expert_budget="
                         << (split_plan_.stage0_device_expert_bytes >> 20) << " MiB, ~"
                         << split_plan_.estimated_stage0_slots << " slots) -> stage1=GPU" << stage1_device_id_ << " ("
                         << stage1_gpu.name << ", sm_" << stage1_gpu.compute_major << stage1_gpu.compute_minor
                         << ", free=" << (stage1_gpu.free_vram_bytes >> 20) << "/"
                         << (stage1_gpu.total_vram_bytes >> 20) << " MiB, layers " << split_plan_.split_layer << ".."
                         << (split_plan_.num_layers - 1) << ", expert_budget="
                         << (split_plan_.stage1_device_expert_bytes >> 20) << " MiB, ~"
                         << split_plan_.estimated_stage1_slots << " slots, held_mass="
                         << static_cast<int>(std::round(split_plan_.estimated_held_mass * 100.0)) << "%, p2p="
                         << ((p2p_0_to_1 == 1 && p2p_1_to_0 == 1) ? "direct" : "staged") << ")" << std::endl;
    }

    {
      ScopedPlaneDevice s0_guard{*plane_, stage0_device_id_, "cudaSetDevice(create stage0)"};
      session_target_stage0_ = OrtSession::Create(ort_env, stage0_model_bytes_.data(), stage0_model_bytes_.size(),
                                                  stage0_session_options_.get());
      stage0_session_info_.Add(*session_target_stage0_);
    }
    {
      ScopedPlaneDevice s1_guard{*plane_, stage1_device_id_, "cudaSetDevice(create stage1)"};
      session_target_ = OrtSession::Create(ort_env, stage1_model_bytes_.data(), stage1_model_bytes_.size(),
                                           session_options_.get());
    }
    target_commit_uses_active_rows_ =
        Qwen4OnnxPrefixCommitUsesActiveRows(std::span<const std::byte>{stage1_model_bytes_});
  } else {
    session_target_ = CreateTargetSession(ort_env, target_filename, false);
  }
  session_info_.Add(*session_target_);
  ValidateTargetKvCacheLayouts();
  // The outputs of the session are authoritative (the model file may not be a protobuf one): refuse a ring-bank target for
  // several slots before anything else is built.
  ValidateQwen4BatchedTargetOutputs(ResolveQwen4MaxBatchSize(*config_), session_target_->GetOutputNames());
  const std::vector<Qwen4CacheInput> target_cache_inputs = CacheInputsOf(session_info_, "past_key_values.", true);
  const int64_t graph_positions = ResolveQwen4GraphKvCapacity(target_cache_inputs);
  // The loaded session's cache shapes are authoritative (the file may not have been readable before the session existed);
  // a requested tier is checked against the graph's limits the same way as the pre-session budget.
  const auto effective_tier =
      context_tier ? context_tier
                   : ResolveQwen4TargetBudget(target_filename, explicit_context_env, context_request, budget_kv_capacity,
                                              target_cache_inputs, /*has_dynamic_batching_kv=*/false, target_limits)
                         .context_tier;
  if ((graph_positions > 0 && !has_dynamic_batching_kv) ||
      (graph_positions <= 0 && explicit_context_env && effective_tier.has_value())) {
    const int64_t effective_positions = graph_positions > 0 ? graph_positions : effective_tier->kv_capacity;
    if (g_log.enabled && moe_offload.enabled && adaptive_budget && effective_positions != budget_kv_capacity) {
      Log("qwen4_graph") << "warning: offload budget estimate used kv_capacity " << budget_kv_capacity
                         << ", but target graph " << target_filename << " reports " << effective_positions
                         << "; the session budgets are already set. Check the package layout or set "
                            "ORT_QWEN4_ADAPTIVE_CTX_BUDGET=0 and configure explicit budgets."
                         << std::endl;
    }
    // The capacity follows the graph. The default generation budget follows it only when a context tier was requested: a
    // package that limits search.max_length keeps its limit.
    const Qwen4GraphContext context =
        SyncQwen4GraphContext(effective_positions, config_->search.max_length, !context_request.empty());
    config_->model.qwen4_graph.kv_capacity = context.kv_capacity;
    if (config_->model.qwen4_graph.prefill.enabled &&
        EffectiveQwen4PrefillChunkTokens(config_->model.qwen4_graph) > static_cast<size_t>(context.kv_capacity)) {
      config_->model.qwen4_graph.prefill.chunk = context.kv_capacity;
    }
    config_->model.context_length = context.context_length;
    config_->search.max_length = context.max_length;
    // A tier request that no model_<tier>.onnx answers falls back to another graph (see ResolveQwen4TargetGraphFilename), so
    // the graph that was taken and the context it gave are what tells a mistyped or unsupported tier from a served one.
    if (g_log.enabled) {
      Log("qwen4_graph") << "target graph " << target_filename << ": kv_capacity " << context.kv_capacity
                         << ", context_length " << context.context_length << ", max_length " << context.max_length
                         << (context_request.empty() ? std::string() : ", ORT_QWEN4_CONTEXT_LENGTH=" + context_request)
                         << std::endl;
    }
  }
  if (g_log.enabled) Log("qwen4_graph") << "target session " << SecondsSince(start) << " s" << std::endl;

  auto make_options = [&](const std::optional<Config::SessionOptions>& configured, bool inherit, const char* label) {
    Config::SessionOptions options =
        ResolveQwen4AuxiliarySessionOptions(config_->model.decoder.session_options, configured, inherit);
    auto result = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(options, *result, /*is_primary_session_options=*/false,
                                   /*disable_graph_capture=*/!inherit, /*cloned_from_parent=*/false,
                                   /*append_providers=*/true);
    // Only the target session offloads experts. The head sessions inherit the decoder's config entries, the offload ones
    // included, so every session made here is told to keep its experts on the device. (The DFlash2 drafter is not made here:
    // CreateDflash2Config builds its session, which has no MoE layer to offload.)
    result->AddConfigEntry("session.moe.offload.mode", "disabled");
    result->AddConfigEntry("session.moe.offload.peer_device_ids", "disabled");
    if (pool_) pool_->AddTo(*result, label);
    if (!embed_values_.empty() &&
        (std::string(label) == "mtp" || std::string(label) == "drafter" || std::string(label) == "head_r2" ||
         std::string(label) == "head")) {
      result->AddInitializer("mtp.embed_tokens.weight", *embed_values_.front());
    }
    return result;
  };

  if (q.fold.enabled) {
    if (!q.fold.head_r2.filename.empty() && config_->model.dflash2.filename.empty()) {
      head_r2_session_options_ = make_options(q.fold.head_r2.session_options, true, "mtp");
      session_head_r2_ = CreateSession(ort_env, head_r2_filename, head_r2_session_options_.get());
    }
    if (separate_prefill_sessions) {
      // the dense / head-KV sessions are not graph captured and do not inherit the decoder's provider options
      dense_session_options_ = make_options(q.prefill.dense.session_options, false, "dense");
      head_kv_session_options_ = make_options(q.prefill.head_kv.session_options, false, "head_kv");
      session_dense_ = CreateSession(ort_env, q.prefill.dense.filename, dense_session_options_.get());
      session_head_kv_ = CreateSession(ort_env, q.prefill.head_kv.filename, head_kv_session_options_.get());
      qsa_constants_ = std::make_unique<Qwen4QsaConstants>(*plane_, root / q.prefill.constants, root, p_device_->GetCudaStream());
      if (target_kv_layers.has_value()) {
        const Qwen4QsaConstants::Set unused{};  // the prefill writes the head cache only with mtp.prefill_head
        ValidateQwen4PrefillKvScales(target_filename, *target_kv_layers, qsa_constants_->target,
                                     q.mtp.prefill_head ? qsa_constants_->head : unused);
      }
    }
    if (g_log.enabled) Log("qwen4_graph") << "head / prefill sessions " << SecondsSince(start) << " s" << std::endl;
  } else if (q.mtp.enabled) {
    head_session_options_ = make_options(q.head.session_options, true, "head");
    session_head_s1_ = CreateSession(ort_env, head_s1_filename, head_session_options_.get());
    session_head_s2_ = CreateSession(ort_env, head_s2_filename, head_session_options_.get());
    if (g_log.enabled) Log("qwen4_graph") << "head sessions " << SecondsSince(start) << " s" << std::endl;
  }

  target_filename_ = target_filename;
  head_s1_filename_ = head_s1_filename;
  head_s2_filename_ = head_s2_filename;
  head_r2_filename_ = head_r2_filename;
  // A dual-GPU target is recreated from the partitions kept in memory, so only sessions opened by name need a contract.
  if (!dual_gpu_) kv_cache_contracts_["target"] = KvCacheContractOf(*session_target_, target_kv_layers);
  if (session_head_s1_) kv_cache_contracts_["head_s1"] = KvCacheContractOf(*session_head_s1_, head_s1_kv_layers);
  if (session_head_s2_) kv_cache_contracts_["head_s2"] = KvCacheContractOf(*session_head_s2_, head_s2_kv_layers);
  if (session_head_r2_) kv_cache_contracts_["head_r2"] = KvCacheContractOf(*session_head_r2_, head_r2_kv_layers);
  // Two graphs that share a cache and cannot be read passed the comparison above unseen.
  if (session_head_s1_) RequireReadableQwen4SharedKvScales(head_s1_filename_, kv_cache_contracts_["head_s1"]);
  if (session_head_r2_ && !fold_head_layers.has_value()) {
    RequireReadableQwen4SharedKvScales(head_r2_filename_, kv_cache_contracts_["head_r2"]);
  }
  if (qsa_constants_ && !dual_gpu_) RequireReadableQwen4SharedKvScales(target_filename_, kv_cache_contracts_["target"]);
  InitializeDecodeState();
  engine_thread_ = ExecutionThreadToken();
  auto& capabilities = resolved_capabilities_;
  capabilities.token_selection = BackendTokenSelection::Backend;
  capabilities.admission = engine_->MaxBatchSize() > 1 ? BackendAdmission::IndependentSlots : BackendAdmission::WholeBatch;
  capabilities.kv_storage = BackendKvStorage::PersistentContiguous;
  capabilities.additional_state = BackendAdditionalState::PrivateBanks;
  capabilities.continuation = BackendContinuation::ReplayHistory;
  capabilities.prefix_reuse = engine_->PrefixCachingEnabled();
  capabilities.rewind = BackendRewind::ReplayHistory;
  capabilities.supports_sampling = true;
  capabilities.supports_penalties = false;
  capabilities.supports_min_generated_tokens = false;
  capabilities.supports_guidance = false;
  capabilities.supports_greedy_whole_turn_guidance = USE_GUIDANCE && engine_->SupportsSampling();
  capabilities.supports_stop_strings = true;
  capabilities.max_slots = engine_->MaxBatchSize();
  capabilities.configured_max_batch_size = capabilities.max_slots;
  const uint64_t kv_limit = static_cast<uint64_t>(engine_->MaxSequenceLength());
  capabilities.max_request_length =
      ResolveQwen4MaxRequestLength(kv_limit, config_->model.context_length, target_limits, engine_->VerifyRows());
  capabilities.max_result_tokens = kMaxGeneratedTokensPerStep;
  if (config_->engine.dynamic_batching)
    capabilities.max_scheduled_tokens = config_->engine.dynamic_batching->max_scheduled_tokens;
}

Qwen4GraphModel::~Qwen4GraphModel() {
  DestroyDecodeState();
  stage0_stream_.reset();
}

void Qwen4GraphModel::DestroyDecodeState() {
  if (engine_) {
    engine_->Drain();
    engine_->ReleaseBindings();
  }
  // The plugin may implement graph release as a successful no-op. Destroy every capturing
  // session while its bound buffers are still alive, rather than reusing its graph cache.
  session_head_s1_.reset();
  session_head_s2_.reset();
  session_head_r2_.reset();
  session_target_stage0_.reset();
  session_target_.reset();
  engine_.reset();
}

void Qwen4GraphModel::InitializeDecodeState(bool is_session_recreation) {
  engine_ = std::make_unique<Qwen4GraphEngine>(*this);
  try {
    engine_->Initialize(is_session_recreation);
    memory_budget_.Refresh();
  } catch (...) {
    DestroyDecodeState();
    throw;
  }
}

std::optional<std::vector<Qwen4KvCacheLayerFormat>> Qwen4GraphModel::ReadKvCacheLayers(
    const std::string& filename, bool is_session_recreation, const Config::SessionOptions& options) const {
  std::optional<std::vector<Qwen4KvCacheLayerFormat>> layers;
  const auto bytes = config_->model_data_spans_.find(filename);
  const bool has_bytes = bytes != config_->model_data_spans_.end() && !bytes->second.empty();
  if (config_->memory_assets_only_) {
    if (!has_bytes) return std::nullopt;
    layers = ReadQwen4OnnxKvCacheLayerFormats(
        bytes->second, [this](const std::string& location, uint64_t offset, std::span<std::byte> data) {
          const auto file = config_->external_data_spans_.find(location);
          if (file == config_->external_data_spans_.end() || offset > file->second.size() ||
              data.size() > file->second.size() - offset) {
            return false;
          }
          std::memcpy(data.data(), file->second.data() + offset, data.size());
          return true;
        });
  } else if (has_bytes && !is_session_recreation) {
    // The folder Model::CreateSession has ORT resolve the external data of these bytes against.
    fs::path folder = config_->config_path;
    for (const auto& [key, value] : options.config_entries) {
      if (key == kExternalInitializersFolderKey) folder = value.empty() ? fs::path{} : config_->ResolvePath(value);
    }
    layers = ReadQwen4OnnxKvCacheLayerFormats(bytes->second,
                                              ReadQwen4ExternalDataIn(std::filesystem::path{folder.c_str()}));
  } else {
    layers = ReadQwen4OnnxKvCacheLayerFormats(
        std::filesystem::path{(config_->config_path / fs::path(filename)).c_str()});
  }
  ForgetReplacedKvScales(layers);
  return layers;
}

void Qwen4GraphModel::ForgetReplacedKvScales(std::optional<std::vector<Qwen4KvCacheLayerFormat>>& layers) const {
  if (!layers.has_value()) return;
  const auto gguf_initializers = GetGgufInitializerByteSizes();
  for (auto& layer : *layers) {
    for (auto* side : {&layer.k_storage, &layer.v_storage}) {
      for (const auto& name : side->scale_inputs) {
        if (gguf_initializers.count(name) == 0 && !(pool_ && pool_->Supplies(name))) continue;
        side->static_scales.clear();
        side->scale_error = "the weight pool or a GGUF mapping replaces '" + name + "'";
      }
    }
  }
}

Qwen4KvCacheContract Qwen4GraphModel::KvCacheContractOf(OrtSession& session,
                                                        std::optional<std::vector<Qwen4KvCacheLayerFormat>> layers) {
  Qwen4KvCacheContract contract;
  contract.layers = std::move(layers);
  SessionInfo info;
  info.Add(session);
  for (const auto& name : session.GetInputNames()) {
    if (name == "past_position_ids" || name.find("past_key_values.") != std::string::npos) {
      contract.tensors.push_back({name, info.GetInputShape(name), static_cast<int>(info.GetInputDataType(name))});
    }
  }
  for (const auto& name : session.GetOutputNames()) {
    if (StartsWith(name, "present") || StartsWith(name, "head.present")) {
      contract.tensors.push_back({name, info.GetOutputShape(name), static_cast<int>(info.GetOutputDataType(name))});
    }
  }
  return contract;
}

void Qwen4GraphModel::RecreateCapturedSessions() {
  auto& env = GetOrtEnv();
  const auto require_same_contract = [&](const char* label, OrtSession& session, const std::string& filename) {
    RequireSameQwen4KvCacheContract(
        filename, kv_cache_contracts_.at(label),
        KvCacheContractOf(session, ReadKvCacheLayers(filename, true, config_->model.decoder.session_options)));
  };
  try {
    if (dual_gpu_) {
      {
        ScopedPlaneDevice s0_guard{*plane_, stage0_device_id_, "cudaSetDevice(recreate stage0)"};
        session_target_stage0_ = OrtSession::Create(env, stage0_model_bytes_.data(), stage0_model_bytes_.size(),
                                                    stage0_session_options_.get());
      }
      {
        ScopedPlaneDevice s1_guard{*plane_, stage1_device_id_, "cudaSetDevice(recreate stage1)"};
        session_target_ = OrtSession::Create(env, stage1_model_bytes_.data(), stage1_model_bytes_.size(),
                                             session_options_.get());
      }
      target_commit_uses_active_rows_ =
          Qwen4OnnxPrefixCommitUsesActiveRows(std::span<const std::byte>{stage1_model_bytes_});
    } else {
      session_target_ = CreateTargetSession(env, target_filename_, true);
      require_same_contract("target", *session_target_, target_filename_);
      if (config_->model.qwen4_graph.fold.enabled && !config_->memory_assets_only_) {
        target_head_rows_ = ReadQwen4OnnxSpeculativePrefixCommitHeadRows(
            std::filesystem::path{(config_->config_path / fs::path(target_filename_)).c_str()});
      }
    }
    // The engine sizes and binds its buffers from this metadata, so it must describe the sessions that will run.
    session_info_ = SessionInfo{};
    session_info_.Add(*session_target_);
    if (dual_gpu_) {
      stage0_session_info_ = SessionInfo{};
      stage0_session_info_.Add(*session_target_stage0_);
    }
    ValidateTargetKvCacheLayouts();
    // The constructor compared the head graphs that share a cache, and each one must keep its original format and
    // static scales here.
    if (head_session_options_) {
      session_head_s1_ = CreateSession(env, head_s1_filename_, head_session_options_.get(), true);
      require_same_contract("head_s1", *session_head_s1_, head_s1_filename_);
      session_head_s2_ = CreateSession(env, head_s2_filename_, head_session_options_.get(), true);
      require_same_contract("head_s2", *session_head_s2_, head_s2_filename_);
    }
    if (head_r2_session_options_) {
      session_head_r2_ = CreateSession(env, head_r2_filename_, head_r2_session_options_.get(), true);
      require_same_contract("head_r2", *session_head_r2_, head_r2_filename_);
    }
  } catch (...) {
    DestroyDecodeState();
    throw;
  }
}

void Qwen4GraphModel::ValidateTargetKvCacheLayouts() const {
  if (!config_->model.decoder.kv_cache)
    return;
  const auto paged_layers = PagedKeyValueLayerIds(*config_);
  const auto validate = [&](OrtSession& session, bool stage0) {
    std::vector<int> layers;
    for (const int layer : paged_layers) {
      if (!dual_gpu_ || (layer < split_plan_.split_layer) == stage0)
        layers.push_back(layer);
    }
    SessionInfo info;
    info.Add(session);
    ValidateEffectiveKvCacheLayouts(*config_, info, layers);
  };
  if (dual_gpu_)
    validate(*session_target_stage0_, true);
  validate(*session_target_, false);
}

std::unique_ptr<OrtSession> Qwen4GraphModel::CreateTargetSession(OrtEnv& ort_env, const std::string& filename,
                                                                 bool is_session_recreation) {
  if (const auto graph = config_->model_data_spans_.find(filename);
      graph != config_->model_data_spans_.end() && (config_->memory_assets_only_ || !is_session_recreation)) {
    target_commit_uses_active_rows_ = Qwen4OnnxPrefixCommitUsesActiveRows(graph->second);
    return CreateSession(ort_env, filename, session_options_.get(), is_session_recreation);
  }
  if (config_->memory_assets_only_) {
    target_commit_uses_active_rows_ = false;
    return CreateSession(ort_env, filename, session_options_.get(), is_session_recreation);
  }
  // Load by path so ORT keeps the model path it resolves external data (including through symlinked packages) and CUDA
  // tactic-cache sidecars against. The genai path holds the UTF-16 form on Windows.
  const std::filesystem::path model_file{(config_->config_path / fs::path(filename)).c_str()};
  std::unique_ptr<OrtSession> session;
  target_commit_uses_active_rows_ = LoadQwen4TargetGraphByPath(model_file, [&] {
    session = CreateSession(ort_env, filename, session_options_.get(), is_session_recreation);
  });
  return session;
}

Qwen4EmbeddingTable Qwen4GraphModel::EmbeddingTable() const {
  Qwen4EmbeddingTable table;
  table.data = embed_mapping_ ? embed_mapping_->device_data() : nullptr;
  table.rows = config_->model.vocab_size;
  table.width = config_->model.decoder.hidden_size;
  table.int8 = embed_is_int8_;
  return table;
}

void Qwen4GraphModel::RunCpuEmbedding(const int64_t* ids_host, size_t num_tokens, void* dst_host) const {
  if (!session_embedding_) throw std::runtime_error("qwen4_graph: model.embedding session is not initialized");
  const auto& emb_cfg = config_->model.embedding;
  const auto& cpu_mem = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
  const int64_t id_shape[1] = {static_cast<int64_t>(num_tokens)};
  const int64_t out_shape[2] = {static_cast<int64_t>(num_tokens),
                                static_cast<int64_t>(config_->model.decoder.hidden_size)};
  const size_t out_bytes = num_tokens * static_cast<size_t>(config_->model.decoder.hidden_size) * sizeof(uint16_t);
  auto in_val = OrtValue::CreateTensor(cpu_mem, const_cast<int64_t*>(ids_host), num_tokens * sizeof(int64_t),
                                       std::span<const int64_t>(id_shape, 1), ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
  auto out_val = OrtValue::CreateTensor(cpu_mem, dst_host, out_bytes, std::span<const int64_t>(out_shape, 2),
                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  const char* in_name = emb_cfg.inputs.input_ids.c_str();
  const char* out_name = emb_cfg.outputs.embeddings.c_str();
  OrtValue* in_ptr = in_val.get();
  OrtValue* out_ptr = out_val.get();
  session_embedding_->Run(embedding_run_options_.get(), &in_name, &in_ptr, 1, &out_name, &out_ptr, 1);
}

std::unique_ptr<State> Qwen4GraphModel::CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const {
  throw std::runtime_error(
      "The qwen4_graph model type is served by the Engine API (og.Engine / OgaEngine) only; it has no Generator API support.");
}

std::shared_ptr<Qwen4DecodeDevice> Qwen4GraphModel::AcquireDevice() {
  if (!IsExecutionContextHealthy())
    throw std::runtime_error("qwen4_graph: the execution context is poisoned; reload the Model before creating another Engine.");
  if (leased_.exchange(true))
    throw std::runtime_error(
        "qwen4_graph: the model's CUDA-graph state is already used by another Engine; destroy that Engine first "
        "(one Engine per model).");
  try {
    if (!IsExecutionContextHealthy()) {
      throw std::runtime_error("qwen4_graph: the execution context is poisoned; reload the Model before creating another Engine.");
    }
    // CUDA's current device is per thread. The Engine drives the model from the thread that acquires it, which is not the
    // thread that loaded the model, so select the model's GPU here: its stream and buffers live on that device.
    plane_->Check(plane_->set_device(p_device_->GetDeviceId(nullptr)), "cudaSetDevice");
    // Captures are provider/thread-owned. A handoff needs new sessions, not only new buffers.
    if (!engine_ || engine_thread_ != ExecutionThreadToken()) {
      DestroyDecodeState();
      RecreateCapturedSessions();
      InitializeDecodeState(true);
      engine_thread_ = ExecutionThreadToken();
    }
  } catch (...) {
    leased_.store(false);
    throw;
  }
  Qwen4GraphEngine* engine = engine_.get();
  // The lease keeps the model alive and drains the device before releasing it, so a look-ahead cycle never outlives its Engine.
  std::shared_ptr<Model> keep_alive = shared_from_this();
  return std::shared_ptr<Qwen4DecodeDevice>(engine, [this, keep_alive](Qwen4DecodeDevice* device) {
    device->Drain();
    try {
      device->CheckDecodeStatus();
    } catch (...) {
      PoisonExecutionContext();
    }
    leased_.store(false);
  });
}

}  // namespace Generators
