// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Qwen3.8-Flash-Next NVFP4 CUDA-graph decode + MTP(1): model and device engine. See qwen38_graph.h.
#include "engine/step_plan.h"
#include "env_utils.h"
#include "generator/generators.h"
#include "io/kv_cache.h"
#include "logging.h"
#include "qwen38_graph.h"
#include "qwen38_replay_geometry.h"
#include "session_options.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <system_error>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
  explicit WarmupFlag(Qwen38OrtRunHints& hints) : hints_{hints} { hints_.SetWarmup(true); }
  ~WarmupFlag() { hints_.SetWarmup(false); }
  WarmupFlag(const WarmupFlag&) = delete;
  WarmupFlag& operator=(const WarmupFlag&) = delete;
  Qwen38OrtRunHints& hints_;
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

// What the replay validation reads of a tensor: its name, shape and element size. `slot_shape` is the shape of one slot (the
// tensor itself carries the slot dimension of a multi-slot device).
Qwen38ReplayTensor ReplayTensorOf(const std::string& name, const std::vector<int64_t>& slot_shape, const DevTensor& tensor) {
  return {name, slot_shape, Ort::SizeOf(tensor.type)};
}
// The cache inputs of `info` that depend on the KV capacity: every input under `prefix` (and past_position_ids).
std::vector<Qwen38CacheInput> CacheInputsOf(const SessionInfo& info, const char* prefix, bool with_positions) {
  std::vector<Qwen38CacheInput> inputs;
  for (const auto& name : info.GetInputNames()) {
    if (StartsWith(name, prefix) || (with_positions && name == "past_position_ids"))
      inputs.push_back({name, info.GetInputShape(name)});
  }
  return inputs;
}

// Walks the fields of one protobuf message that occupies the bytes [begin, end) of a stream. Only the headers of the fields
// are read: a length-delimited payload is skipped unless ReadPayload() asks for it, so the initializers that make up the bulk
// of a model file are never touched. A malformed message (a truncated field, a length that leaves the message, a group) ends
// the walk with Failed() set.
class ProtoFieldReader {
 public:
  struct Field {
    uint32_t number{};
    bool length_delimited{};
    uint64_t payload_begin{};
    uint64_t payload_size{};
    uint64_t varint_value{};
  };

  ProtoFieldReader(std::istream& in, uint64_t begin, uint64_t end) : in_(in), pos_(begin), end_(end) {}

  bool Failed() const { return failed_; }

  // Moves to the next field; false at the end of the message and when it is malformed.
  bool Next(Field& field) {
    if (failed_ || pos_ >= end_) return false;
    uint64_t tag = 0;
    if (!ReadVarint(tag)) return Fail();
    const uint64_t number = tag >> 3;
    if (number == 0 || number > kMaxFieldNumber) return Fail();
    field = Field{static_cast<uint32_t>(number), false, 0, 0, 0};
    switch (tag & 7u) {
      case 0: {  // varint
        return ReadVarint(field.varint_value) || Fail();
      }
      case 1:  // 64-bit
        return Skip(8);
      case 2: {  // length-delimited
        uint64_t size = 0;
        if (!ReadVarint(size) || size > end_ - pos_) return Fail();
        field.length_delimited = true;
        field.payload_begin = pos_;
        field.payload_size = size;
        return Skip(size);
      }
      case 5:  // 32-bit
        return Skip(4);
      default:  // groups and unknown wire types
        return Fail();
    }
  }

  // The payload of a length-delimited field that Next() returned.
  bool ReadPayload(const Field& field, std::string& bytes) {
    bytes.resize(static_cast<size_t>(field.payload_size));
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(field.payload_begin));
    in_.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    stream_at_pos_ = false;
    return static_cast<bool>(in_) || Fail();
  }

 private:
  bool Fail() {
    failed_ = true;
    return false;
  }

  bool Skip(uint64_t count) {
    if (count > end_ - pos_) return Fail();
    pos_ += count;
    stream_at_pos_ = false;
    return true;
  }

  bool ReadVarint(uint64_t& value) {
    value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      if (pos_ >= end_) return false;
      if (!stream_at_pos_) {
        in_.clear();
        in_.seekg(static_cast<std::streamoff>(pos_));
        stream_at_pos_ = true;
      }
      const std::istream::int_type byte = in_.get();
      if (byte == std::istream::traits_type::eof()) return false;
      ++pos_;
      value |= static_cast<uint64_t>(byte & 0x7F) << shift;
      if ((byte & 0x80) == 0) return true;
    }
    return false;
  }

  std::istream& in_;
  uint64_t pos_;
  uint64_t end_;
  bool stream_at_pos_{false};  // whether the stream is positioned at pos_
  bool failed_{false};

  static constexpr uint64_t kMaxFieldNumber = (uint64_t{1} << 29) - 1;  // the protobuf limit
};

}  // namespace

void ValidateQwen38CacheShapes(const std::vector<Qwen38CacheInput>& inputs, int kv_capacity, const std::string& graph,
                               size_t request_slots) {
  const auto fail = [&](const Qwen38CacheInput& input, const std::string& requirement) {
    std::ostringstream message;
    message << "qwen38_graph: model.qwen38_graph.kv_capacity (" << kv_capacity << ") does not match the " << graph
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
      if (shape.size() != 4) fail(input, "expected [batch, 2, kv_capacity, 256]");
      if (shape[1] != 2 || shape[3] != 256) fail(input, "the hand-off copies 2 KV heads of 256 channels");
      if (shape[2] >= 0 && shape[2] != kv_capacity)
        fail(input, "dimension 2 (the cache length) must be static and kv_capacity long");
    } else if (is_cache && tail == "index_key") {
      if (shape.size() != 3) fail(input, "expected [batch, kv_capacity / 4, 128]");
      if (shape[2] != 128) fail(input, "dimension 2 (the index-key width) must be 128");
      if (shape[1] >= 0 && shape[1] < kv_capacity / kQwen38IndexKeyRatio)
        fail(input, "dimension 1 must be static and hold one key per 4 positions");
    }
  }
}

std::vector<int64_t> ResolveQwen38CacheSlotShape(const std::string& name, std::vector<int64_t> shape, int kv_capacity) {
  const size_t dot = name.rfind('.');
  const std::string tail = dot == std::string::npos ? name : name.substr(dot + 1);
  const bool is_cache = name.find("past_key_values.") != std::string::npos;
  if (name == "past_position_ids" && shape.size() == 2) {
    if (shape[1] <= 0) shape[1] = kv_capacity;
  } else if (is_cache && (tail == "key" || tail == "value") && shape.size() == 4) {
    if (shape[2] <= 0) shape[2] = kv_capacity;
  } else if (is_cache && tail == "index_key" && shape.size() == 3) {
    if (shape[1] <= 0) shape[1] = (kv_capacity / kQwen38IndexKeyRatio) + 1;
  }
  return FixedShape(std::move(shape));
}

size_t ResolveQwen38MaxBatchSize(const Config& config) {
  constexpr long long kMaxSlots = Config::Model::Qwen38Graph::kMaxBatchSize;
  const auto checked = [&](long long requested, const char* setting) {
    if (requested < 1 || requested > kMaxSlots) {
      throw std::out_of_range(std::string(setting) + " must be in [1, " + std::to_string(kMaxSlots) +
                              "] for qwen38_flash_graph, got " + std::to_string(requested));
    }
    return static_cast<size_t>(requested);
  };
  if (config.engine.dynamic_batching) {
    return checked(static_cast<long long>(config.engine.dynamic_batching->max_batch_size),
                   "engine.dynamic_batching.max_batch_size");
  }
  if (config.model.qwen38_graph.resolved_max_batch_size.has_value()) {
    return checked(static_cast<long long>(*config.model.qwen38_graph.resolved_max_batch_size),
                   "engine.dynamic_batching.max_batch_size");
  }
  // engine.static_batching is not read: it configures the Engine's static path in general, which the single-slot
  // backend always ignored, so a package may carry it with the Engine's default of four or a value of its own. Taking
  // that for a request for slots would turn such a package into a multi-slot one, or make it fail to load on a stack
  // that cannot serve several. engine.dynamic_batching above is no regression only because the single-slot backend
  // refused it.
  // 1 is the default, which leaves the choice to the settings below; any other value is the one asked for (the parser
  // refuses what lies outside [1, kMaxBatchSize], a programmatically built Config is checked here).
  if (config.model.qwen38_graph.max_batch_size != 1) {
    return checked(config.model.qwen38_graph.max_batch_size, "model.qwen38_graph.max_batch_size");
  }
  // search.batch_size defaults to 1 as well. The generic path refuses a batch_size below 1, so 0 or a negative value is not
  // mapped to one slot here either.
  if (config.search.batch_size != 1) {
    return checked(config.search.batch_size, "search.batch_size");
  }
  // The test hook is read as strictly as the settings above: a value that is not an integer in range is refused, not mapped
  // to one slot (an empty value counts as unset). GetEnv reads the process environment: on Windows getenv works on a copy
  // that SetEnvironmentVariable does not update, so a hook set after startup would not be seen.
  if (const std::string env = GetEnv("ORT_QWEN38_MAX_BATCH_SIZE"); !env.empty()) {
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(env.c_str(), &end, 10);
    if (end == env.c_str() || *end != '\0' || errno == ERANGE) {
      throw std::out_of_range(std::string("ORT_QWEN38_MAX_BATCH_SIZE must be an integer in [1, ") + std::to_string(kMaxSlots) +
                              "] for qwen38_flash_graph, got \"" + env + "\"");
    }
    return checked(parsed, "ORT_QWEN38_MAX_BATCH_SIZE");
  }
  return 1;
}

bool Qwen38HasSeparatePrefillSessions(const Config& config) {
  const auto& q = config.model.qwen38_graph;
  return q.prefill.enabled && !q.prefill.dense.filename.empty() && q.prefill.dense.filename != config.model.decoder.filename;
}

void ValidateQwen38MultiSlotConfig(const Config& config) {
  const size_t slots = ResolveQwen38MaxBatchSize(config);
  if (slots <= 1) return;
  const auto& q = config.model.qwen38_graph;
  const std::string needs = "qwen38_flash_graph: " + std::to_string(slots) +
                            " request slots (model.qwen38_graph.max_batch_size, engine.dynamic_batching.max_batch_size "
                            "or search.batch_size) need ";
  if (!q.fold.enabled) {
    throw std::runtime_error(needs +
                             "the folded verify path (model.qwen38_graph.fold.enabled): every other decode path runs one "
                             "request slot. Set max_batch_size to 1 or enable the fold stack.");
  }
  if (!q.prefill.enabled || Qwen38HasSeparatePrefillSessions(config)) {
    throw std::runtime_error(needs +
                             "the unified fast prefill (model.qwen38_graph.prefill.enabled with the fold model as the dense "
                             "graph, that is without a separate prefill.dense.filename): the prompt of a slot is ingested "
                             "chunk by chunk through the fold target, the only prompt path that addresses one slot. Neither "
                             "the decode-graph prompt path (prefill.enabled=false) nor a separate dense prefill graph can. "
                             "Set max_batch_size to 1 or enable the unified prefill.");
  }
  if (!q.fold.head_r2.filename.empty() && config.model.dflash2.filename.empty()) {
    throw std::runtime_error(needs +
                             "the DFlash2 drafter (model.dflash2.filename) when the folded stack has an internal MTP head "
                             "(model.qwen38_graph.fold.head_r2.filename): the head state and its drafting are not "
                             "slot-addressed, so only the DFlash2 drafter proposes drafts for several slots. Set "
                             "max_batch_size to 1 or configure model.dflash2.");
  }
}

void ValidateQwen38BatchedTargetOutputs(size_t request_slots, const std::vector<std::string>& output_names) {
  if (request_slots <= 1) return;
  const std::string needs = "qwen38_flash_graph: " + std::to_string(request_slots) +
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

void ValidateQwen38BatchedVerifyRows(size_t request_slots, int verify_rows) {
  if (request_slots <= 1 || verify_rows > 2) return;
  throw std::runtime_error("qwen38_flash_graph: " + std::to_string(request_slots) +
                           " request slots need a target graph that verifies at least 3 rows per step, but this one verifies " +
                           std::to_string(verify_rows) +
                           ": the batched fold inputs of a 2-row target keep the single-slot control and context sizes (8 and 2 "
                           "words), while the plane prepares 16 control words and 2 * rows context words per slot. Set "
                           "max_batch_size to 1 or export the target with at least 2 draft tokens.");
}

std::optional<std::vector<std::string>> ReadQwen38OnnxOutputNames(const std::filesystem::path& model_file) {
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

std::optional<int64_t> ReadQwen38OnnxSpeculativePrefixCommitHeadRows(const std::filesystem::path& model_file) {
  constexpr uint32_t kModelGraph = 7;     // onnx.ModelProto.graph
  constexpr uint32_t kGraphNode = 1;      // onnx.GraphProto.node
  constexpr uint32_t kNodeOpType = 4;     // onnx.NodeProto.op_type
  constexpr uint32_t kNodeAttribute = 5;  // onnx.NodeProto.attribute
  constexpr uint32_t kAttrName = 1;       // onnx.AttributeProto.name
  constexpr uint32_t kAttrInt = 3;        // onnx.AttributeProto.i
  constexpr uint64_t kMaxNodeBytes = uint64_t{1} << 20;

  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;

  ProtoFieldReader model(file, 0, static_cast<uint64_t>(file_size));
  ProtoFieldReader::Field field;
  while (model.Next(field)) {
    if (field.number != kModelGraph || !field.length_delimited) continue;
    ProtoFieldReader graph(file, field.payload_begin, field.payload_begin + field.payload_size);
    ProtoFieldReader::Field node_field;
    while (graph.Next(node_field)) {
      if (node_field.number != kGraphNode || !node_field.length_delimited) continue;
      std::string node_bytes;
      if (node_field.payload_size > kMaxNodeBytes || !graph.ReadPayload(node_field, node_bytes)) return std::nullopt;
      std::istringstream node_stream(node_bytes);
      ProtoFieldReader node(node_stream, 0, node_bytes.size());
      ProtoFieldReader::Field nf;
      std::string op_type;
      std::optional<int64_t> head_rows;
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
          if (attr_name == "head_rows" && attr_int.has_value()) {
            head_rows = attr_int;
          }
        }
      }
      if (node.Failed()) return std::nullopt;
      if (op_type == "SpeculativePrefixCommit" && head_rows.has_value()) {
        return head_rows;
      }
    }
    if (graph.Failed()) return std::nullopt;
  }
  return std::nullopt;
}

void ValidateQwen38FoldHeadRows(std::optional<int64_t> head_rows, int verify_rows) {
  if (!head_rows.has_value() || *head_rows == verify_rows) return;
  throw std::runtime_error("qwen38_graph: SpeculativePrefixCommit head_rows attribute (" + std::to_string(*head_rows) +
                           ") does not match the target verify width (" + std::to_string(verify_rows) + ")");
}

void ValidateQwen38TargetModelFile(size_t request_slots, const std::filesystem::path& model_file) {
  if (request_slots <= 1) return;
  if (const auto output_names = ReadQwen38OnnxOutputNames(model_file)) {
    ValidateQwen38BatchedTargetOutputs(request_slots, *output_names);
  }
}

std::string NormalizeQwen38ContextTier(const std::string& request) {
  std::string tier;
  tier.reserve(request.size());
  for (const char c : request) {
    const bool upper = c >= 'A' && c <= 'Z';
    if (!upper && !(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9')) {
      throw std::invalid_argument("ORT_QWEN38_CONTEXT_LENGTH='" + request +
                                  "' is not a context tier: use 2k, 8k, 16k, 32k, 64k, 128k or a token count");
    }
    tier.push_back(upper ? static_cast<char>(c - 'A' + 'a') : c);
  }
  static constexpr std::pair<const char*, const char*> kTierOfCount[] = {
      {"2048", "2k"}, {"8192", "8k"}, {"16384", "16k"}, {"32768", "32k"}, {"65536", "64k"}, {"131072", "128k"}, {"262144", "256k"}};
  for (const auto& [count, name] : kTierOfCount) {
    if (tier == count) return name;
  }
  return tier;
}

std::string ResolveQwen38TargetGraphFilename(const std::string& decoder_filename, const std::string& context_request,
                                             const std::string& mtp_drafts,
                                             const std::function<bool(const std::string&)>& exists) {
  const std::string tier = NormalizeQwen38ContextTier(context_request);
  // Config paths are validated to be relative and free of "..", so the folder of the decoder stays inside the model folder.
  const std::string folder = std::filesystem::path(decoder_filename).parent_path().generic_string();
  const auto next_to_decoder = [&folder](const std::string& name) { return folder.empty() ? name : folder + "/" + name; };

  if (!tier.empty()) {
    const std::string tier_graph = next_to_decoder("model_" + tier + ".onnx");
    const std::string dynamic_graph = next_to_decoder("model_dynamic_ctx.onnx");
    const std::vector<std::string> candidates = tier == "32k" ? std::vector<std::string>{tier_graph, decoder_filename, dynamic_graph}
                                                              : std::vector<std::string>{tier_graph, dynamic_graph, decoder_filename};
    for (const std::string& candidate : candidates) {
      if (exists(candidate)) return candidate;
    }
    std::string tried;
    for (const std::string& candidate : candidates) tried += (tried.empty() ? "'" : ", '") + candidate + "'";
    throw std::runtime_error("qwen38_flash_graph: ORT_QWEN38_CONTEXT_LENGTH=" + context_request +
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

std::string ResolveQwen38AuxiliaryGraphFilename(const std::string& configured_filename, const std::string& context_request,
                                                const std::function<bool(const std::string&)>& exists) {
  const std::string tier = NormalizeQwen38ContextTier(context_request);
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
  throw std::runtime_error("qwen38_flash_graph: ORT_QWEN38_CONTEXT_LENGTH=" + context_request +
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

std::optional<std::vector<Qwen38CacheInput>> ReadQwen38OnnxCacheInputsFromStream(std::istream& stream, uint64_t size) {
  constexpr uint32_t kModelGraph = 7;     // onnx.ModelProto.graph
  constexpr uint32_t kGraphInput = 11;    // onnx.GraphProto.input
  constexpr uint32_t kValueInfoName = 1;  // onnx.ValueInfoProto.name
  constexpr uint32_t kValueInfoType = 2;  // onnx.ValueInfoProto.type
  constexpr uint32_t kTypeTensor = 1;     // onnx.TypeProto.tensor_type
  constexpr uint32_t kTypeSequence = 4;   // onnx.TypeProto.sequence_type
  constexpr uint32_t kTypeMap = 5;        // onnx.TypeProto.map_type
  constexpr uint32_t kTypeOpaque = 7;     // onnx.TypeProto.opaque_type
  constexpr uint32_t kTypeSparse = 8;     // onnx.TypeProto.sparse_tensor_type
  constexpr uint32_t kTypeOptional = 9;   // onnx.TypeProto.optional_type
  constexpr uint32_t kTensorShape = 2;    // onnx.TypeProto.Tensor.shape
  constexpr uint32_t kShapeDim = 1;       // onnx.TensorShapeProto.dim
  constexpr uint32_t kDimValue = 1;       // onnx.TensorShapeProto.Dimension.dim_value
  constexpr uint32_t kDimParam = 2;       // onnx.TensorShapeProto.Dimension.dim_param
  constexpr uint64_t kMaxValueInfoBytes = uint64_t{1} << 20;

  std::vector<Qwen38CacheInput> inputs;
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
      if (input_field.payload_size > kMaxValueInfoBytes || !graph.ReadPayload(input_field, value_info)) {
        return std::nullopt;
      }
      MemoryReadBuf info_buf(value_info.data(), value_info.size());
      std::istream info_stream(&info_buf);
      ProtoFieldReader info(info_stream, 0, value_info.size());
      ProtoFieldReader::Field entry;
      std::string name;
      bool has_type = false;
      ProtoFieldReader::Field type_field;
      while (info.Next(entry)) {
        if (entry.number == kValueInfoName && entry.length_delimited) {
          if (!info.ReadPayload(entry, name)) return std::nullopt;
        } else if (entry.number == kValueInfoType && entry.length_delimited) {
          has_type = true;
          type_field = entry;
        }
      }
      if (info.Failed() || name.empty()) return std::nullopt;
      if (!StartsWith(name, "past_key_values.") && name != "past_position_ids") continue;
      if (!has_type) return std::nullopt;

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
      if (type_reader.Failed() || !has_tensor) return std::nullopt;

      std::vector<int64_t> dims;
      ProtoFieldReader tensor_reader(info_stream, tensor_field.payload_begin,
                                     tensor_field.payload_begin + tensor_field.payload_size);
      ProtoFieldReader::Field tsf;
      while (tensor_reader.Next(tsf)) {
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
          if (dim_reader.Failed()) return std::nullopt;
          dims.push_back(dim_val);
        }
        if (shape_reader.Failed()) return std::nullopt;
      }
      if (tensor_reader.Failed()) return std::nullopt;
      inputs.push_back(Qwen38CacheInput{std::move(name), std::move(dims)});
    }
    if (graph.Failed()) return std::nullopt;
  }
  if (model.Failed() || !has_graph) return std::nullopt;
  return inputs;
}

}  // namespace

std::optional<std::vector<Qwen38CacheInput>> ReadQwen38OnnxCacheInputs(const std::filesystem::path& model_file) {
  std::ifstream file(model_file, std::ios::binary);
  if (!file) return std::nullopt;
  file.seekg(0, std::ios::end);
  const std::streamoff file_size = file.tellg();
  if (!file || file_size <= 0) return std::nullopt;
  return ReadQwen38OnnxCacheInputsFromStream(file, static_cast<uint64_t>(file_size));
}

std::optional<std::vector<Qwen38CacheInput>> ReadQwen38OnnxCacheInputs(std::span<const std::byte> model_bytes) {
  if (model_bytes.empty()) return std::nullopt;
  MemoryReadBuf buf(reinterpret_cast<const char*>(model_bytes.data()), model_bytes.size());
  std::istream stream(&buf);
  return ReadQwen38OnnxCacheInputsFromStream(stream, static_cast<uint64_t>(model_bytes.size()));
}

int64_t ResolveQwen38GraphKvCapacity(const std::vector<Qwen38CacheInput>& inputs) {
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

bool HasQwen38SymbolicKvCapacity(const std::vector<Qwen38CacheInput>& inputs) {
  if (ResolveQwen38GraphKvCapacity(inputs) > 0) return false;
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

Qwen38GraphContext SyncQwen38GraphContext(int64_t graph_positions, int configured_max_length, bool context_requested) {
  if (graph_positions <= 0) throw std::invalid_argument("qwen38_flash_graph: the target graph has no KV positions");
  Qwen38GraphContext context;
  context.kv_capacity = static_cast<int>(std::min<int64_t>(graph_positions, std::numeric_limits<int>::max()));
  context.context_length = std::max(1, context.kv_capacity - kQwen38GraphIdMaxRows);
  context.max_length = context_requested || configured_max_length <= 0
                           ? context.context_length
                           : std::min(configured_max_length, context.context_length);
  return context;
}

size_t DevTensor::Bytes() const {
  return Elements(shape) * Ort::SizeOf(type);
}

int Qwen38GraphAnnotationId(Qwen38GraphRun run, int rows, int phase, int batch, int first_slot) {
  const int run_index = static_cast<int>(run);
  if (run_index < 0 || run_index >= kQwen38GraphRunCount || rows < 1 || rows > kQwen38GraphIdMaxRows || phase < 0 ||
      phase >= kQwen38GraphIdMaxPhases || batch < 1 || batch > kQwen38GraphIdMaxBatch ||
      first_slot < 0 || first_slot > kQwen38GraphIdMaxBatch - batch ||
      ((batch > 1 || first_slot > 0) && run != Qwen38GraphRun::kTarget)) {
    throw std::out_of_range("qwen38_graph: no CUDA graph id for run=" + std::to_string(run_index) +
                            ", rows=" + std::to_string(rows) + ", phase=" + std::to_string(phase) +
                            ", batch=" + std::to_string(batch) + ", first_slot=" + std::to_string(first_slot));
  }
  constexpr int kSingleSlotIds = kQwen38GraphRunCount * kQwen38GraphIdMaxRows * kQwen38GraphIdMaxPhases;
  constexpr int kPrefixIds = kSingleSlotIds + (kQwen38GraphIdMaxBatch - 1) * kQwen38GraphIdMaxRows * kQwen38GraphIdMaxPhases;
  if (first_slot > 0) {
    return 1 + kPrefixIds +
           (((first_slot - 1) * kQwen38GraphIdMaxBatch + (batch - 1)) * kQwen38GraphIdMaxRows + (rows - 1)) *
               kQwen38GraphIdMaxPhases +
           phase;
  }
  const int single_slot = (run_index * kQwen38GraphIdMaxRows + (rows - 1)) * kQwen38GraphIdMaxPhases + phase;
  if (batch == 1) return 1 + single_slot;
  // The batched target runs follow every single-slot id.
  return 1 + kSingleSlotIds + ((batch - 2) * kQwen38GraphIdMaxRows + (rows - 1)) * kQwen38GraphIdMaxPhases + phase;
}

Qwen38DflashWarmupPlan PlanQwen38DflashWarmup(bool warmup, int verify_rows, int num_banks) noexcept {
  if (!warmup || verify_rows < 1 || num_banks < 1) return {};
  return {true, static_cast<size_t>(verify_rows) * static_cast<size_t>(num_banks) *
                    static_cast<size_t>(kQwen38WarmupRunsPerGraph)};
}

bool Qwen38DflashSkipsInputSanitizer() {
  bool skip = true;
  GetEnv("ORT_PAGED_ATTENTION_SKIP_SANITIZER", skip);
  return skip;
}

void SetQwen38DflashSanitizerPolicy(Config& drafter_config, bool skip_sanitizer) {
  constexpr std::string_view kPolicy = "session.paged_attention.skip_input_sanitizer";
  auto& entries = drafter_config.model.decoder.session_options.config_entries;
  entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const auto& entry) { return entry.first == kPolicy; }),
                entries.end());
  entries.emplace_back(std::string{kPolicy}, skip_sanitizer ? "1" : "0");
}

bool Qwen38DflashPadsDecodeSteps(int max_batch, int sliding_window, bool skip_sanitizer,
                                 uint32_t runtime_api_version) noexcept {
  return max_batch == 1 && sliding_window > 0 && skip_sanitizer && runtime_api_version >= 32;
}

void ValidateQwen38DflashFeatureLayout(size_t aux_width, ONNXTensorElementDataType aux_type) {
  if (aux_width == kQwen38DflashFeatureWidth && aux_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) return;
  throw std::runtime_error("qwen38_graph: the DFlash drafter reads auxiliary hidden states of " + std::to_string(aux_width) +
                           " values of ONNX element type " + std::to_string(static_cast<int>(aux_type)) +
                           " per row, but the engine produces rows of " + std::to_string(kQwen38DflashFeatureWidth) +
                           " bfloat16 values (ONNX element type " +
                           std::to_string(static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)) +
                           "); check model.dflash2.inputs.aux_hidden_states");
}

size_t Qwen38DflashCachePageSize(const ModelStateMetadata& drafter, const std::string& past_key_names) {
  const std::string input = ComposeKeyValueName(past_key_names, 0);
  const std::vector<int64_t> shape = drafter.GetInputShape(input);
  if (shape.size() != 4 || (shape[1] != 16 && shape[1] != 128 && shape[1] != 256)) {
    throw std::runtime_error("DFlash experiment requires cache pages of 16, 128, or 256 tokens in the drafter input " +
                             input);
  }
  return static_cast<size_t>(shape[1]);
}

size_t Qwen38DflashPromptSlotRows(int chunk, int verify_rows) {
  if (chunk < 1 || verify_rows < 1) {
    throw std::invalid_argument("qwen38_graph: the DFlash prompt buffer needs a positive prefill chunk (" +
                                std::to_string(chunk) + ") and verify width (" + std::to_string(verify_rows) + ")");
  }
  return static_cast<size_t>(std::max(chunk, verify_rows));
}

void Qwen38ForgetPromptTokens(std::vector<int32_t>& tokens) noexcept {
  tokens.clear();
  if (tokens.capacity() > kQwen38RetainedPromptTokens) std::vector<int32_t>().swap(tokens);
}

void CheckQwen38DecodeStatus(std::span<const bool> started, const std::function<int64_t(size_t)>& read_bits) {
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
    throw std::runtime_error("qwen38_graph: device error bits " + std::to_string(first_bits) + " after decode");
  }
  throw std::runtime_error("qwen38_graph: device error bits after decode (" + failures.str() + ")");
}

// ------------------------------------------------------------------------------------------------
// Engine
// ------------------------------------------------------------------------------------------------
Qwen38GraphEngine::Qwen38GraphEngine(Qwen38GraphModel& model)
    : model_{model},
      plane_{*model.plane_},
      capacity_{model.config_->model.qwen38_graph.kv_capacity},
      vocab_{model.config_->model.vocab_size},
      max_batch_{static_cast<int>(ResolveQwen38MaxBatchSize(*model.config_))},
      ledger_{model.config_->model.qwen38_graph.kv_capacity},
      run_hints_{static_cast<size_t>(max_batch_)} {}

void Qwen38GraphEngine::Initialize(bool is_session_recreation) {
  const auto& q = model_.config_->model.qwen38_graph;
  offload_warmup_run_options_ = CreateQwen38OffloadWarmupRunOptions(
      ParseQwen38MoeOffloadSettings(model_.config_->model.decoder.session_options.config_entries));
  mtp_enabled_ = q.mtp.enabled;
  prefill_head_ = q.mtp.prefill_head;
  keep_hidden_ = mtp_enabled_ && prefill_head_ && model_.config_->model.dflash2.filename.empty();
  fold_ = q.fold.enabled;
  // Test hook, deliberately not a config key: ORT_QWEN38_FORCE_REJECT=1 replaces every draft before its verify.
  if (const char* force_reject_env = std::getenv("ORT_QWEN38_FORCE_REJECT")) {
    force_reject_ = std::atoi(force_reject_env) != 0;
  }
  if (const char* sl_env = std::getenv("ORT_QWEN38_SUFFIX_LOOKUP")) {
    suffix_lookup_mode_ = std::atoi(sl_env);
  }
  if (fold_ && !mtp_enabled_) throw std::runtime_error("qwen38_graph: the fold stack requires model.qwen38_graph.mtp.enabled");
  // The strides of the hand-off and of the head KV prefill come from kv_capacity: reject graphs exported for another
  // capacity before any cache buffer is allocated.
  ValidateQwen38CacheShapes(CacheInputsOf(model_.session_info_, "past_key_values.", true), capacity_, "target",
                            static_cast<size_t>(max_batch_));
  if (model_.dual_gpu_) {
    ValidateQwen38CacheShapes(CacheInputsOf(model_.stage0_session_info_, "past_key_values.", false), capacity_,
                              "target stage0", static_cast<size_t>(max_batch_));
  }
  if (fold_) {
    ValidateQwen38CacheShapes(CacheInputsOf(model_.session_info_, "head.past_key_values.", false), capacity_,
                              "fold head");
  }
  stage1_device_id_ = model_.p_device_->GetDeviceId(nullptr);
  stream_ = model_.p_device_->GetCudaStream();
  plane_.Check(plane_.set_device(stage1_device_id_), "cudaSetDevice");
  memory_info_ = model_.p_device_->GetMemoryInfo();

  result_ring_ = PlaneHostBuffer(plane_, static_cast<size_t>(max_batch_) * kRing * 8 * sizeof(int64_t));
  stage_ = PlaneHostBuffer(plane_, 16 * sizeof(int64_t));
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
  BuildTarget();
  const auto ple_start = Clock::now();
  const std::filesystem::path model_root{model_.config_->config_path.string()};
  ple_ = std::make_unique<Qwen38PleTable>(plane_, model_root / q.ple_table, model_root, capacity_);
  ple_register_seconds = SecondsSince(ple_start);
  params_dev_ = PlaneBuffer(plane_, sizeof(Qwen38PleParams), stream_);
  plane_.Check(plane_.memcpy_h2d(params_dev_.data(), &ple_->params, sizeof(Qwen38PleParams), stream_), "PLE params");
  SyncStream();  // ple_->params stays alive; the copy above is complete once the stream drains
  if (ple_width_ != ple_->params.n_heads * ple_->params.head_dim)
    throw std::runtime_error("qwen38_graph: PLE table width does not match the model's ple_embeddings input");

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
  if (!model_.config_->model.dflash2.filename.empty()) {
    if (model_.config_->model.dflash2.is_dspark)
      throw std::runtime_error("qwen38_flash_graph does not support model.dspark");
    if (!fold_ || !fast_ || !fast_->unified)
      throw std::runtime_error("DFlash experiment requires unified folded prefill");
    if (!model_.session_info_.HasOutput("aux_hidden_states"))
      throw std::runtime_error("DFlash experiment requires the target graph to expose aux_hidden_states");
    if (model_.config_->model.dflash2.num_draft_tokens != verify_rows_ - 1)
      throw std::runtime_error("DFlash draft count must match target prefix-state width");
    const bool skip_sanitizer = Qwen38DflashSkipsInputSanitizer();
    auto draft_config = CreateDflash2Config(*model_.config_);
    draft_config->model.embedding.filename.clear();
    SetQwen38DflashSanitizerPolicy(*draft_config, skip_sanitizer);
    dflash_model_ = std::make_shared<Dflash2Model>(
        std::move(draft_config), GetOrtEnv(), nullptr,
        [this](OrtSessionOptions& opts) {
          if (model_.pool_) model_.pool_->AddTo(opts, "dflash2");
          if (!model_.embed_values_.empty()) {
            opts.AddInitializer("model.embed_tokens.weight", *model_.embed_values_.front());
            if (model_.embed_is_int8_ && model_.embed_values_.size() >= 2) {
              opts.AddInitializer("model.embed_tokens.weight.row_scales", *model_.embed_values_[1]);
            }
          }
        },
        is_session_recreation);
    const size_t page_size = Qwen38DflashCachePageSize(dflash_model_->session_info_,
                                                       dflash_model_->config_->model.dflash2.inputs.past_key_names);
    dflash_pads_decode_steps = Qwen38DflashPadsDecodeSteps(max_batch_, model_.config_->model.dflash2.sliding_window,
                                                           skip_sanitizer, Ort::runtime_api_version);
    dflash_ = std::make_unique<Dflash2Drafter>(
        dflash_model_, page_size,
        Dflash2Drafter::PoolBlocks(*model_.config_, page_size, static_cast<size_t>(max_batch_)),
        static_cast<size_t>(max_batch_), dflash_pads_decode_steps);
    dflash_->SetPinnedBlockTableWidth(true);
    ValidateQwen38DflashFeatureLayout(dflash_->AuxHiddenSize(), dflash_->AuxType());
    // The slots are drafted one after the other without draining the stream in between.
    dflash_->SetFreshStagingMirrors(max_batch_ > 1);
    dflash_prompt_slot_rows_ = Qwen38DflashPromptSlotRows(fast_->chunk, verify_rows_);
    d_dflash_prompt_ =
        PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * dflash_prompt_slot_rows_ * kDflashWidth * 2, stream_);
    const auto& dflash_config = model_.config_->model.dflash2;
    const size_t dflash_context_window =
        dflash_config.sliding_window > 0 ? static_cast<size_t>(dflash_config.sliding_window + dflash_config.block_size) : 0;
    for (auto& features : slot_dflash_prompt_) features = Qwen38DflashPromptFeatures{dflash_context_window};
    if (!is_session_recreation && PrefixCachingEnabled() && PrefillChunkTokens() < dflash_->ContextWindow() &&
        g_log.enabled && g_log.warning) {
      Log("warning",
          "Native Qwen DFlash prefix reuse is limited to the first prefill chunk: "
          "effective prefill chunk (%zu) is smaller than the drafter context window (%zu). "
          "Set model.qwen38_graph.prefill.chunk to at least sliding_window + block_size, subject to the backend chunk cap.",
          PrefillChunkTokens(), dflash_->ContextWindow());
    }
  }
  Reset();
  if (dflash_) {
    const auto start = Clock::now();
    run_hints_.RequireDeterministicMoe();
    const WarmupFlag warmup_flag{run_hints_};
    const Qwen38DflashWarmupPlan warmup = PlanQwen38DflashWarmup(q.warmup, verify_rows_, num_banks_);
    if (warmup.drafter && fast_ && fast_->unified) {
      if (max_batch_ > 1) {
        // Pre-size DFlash2 StepTensors for max_batch_ before capturing single-slot / multi-slot graphs.
        const size_t total_aux_rows = static_cast<size_t>(max_batch_) * static_cast<size_t>(verify_rows_);
        const int64_t aux_shape[2] = {static_cast<int64_t>(total_aux_rows), static_cast<int64_t>(kDflashWidth)};
        Tensor aux_warm(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        aux_warm.ort_tensor_ = OrtValue::CreateTensor(
            *memory_info_, d_dflash_prompt_.data(), total_aux_rows * kDflashWidth * 2,
            std::span<const int64_t>(aux_shape, 2), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        std::vector<Dflash2Drafter::Feed> warm_feeds(max_batch_);
        for (int b = 0; b < max_batch_; ++b) {
          warm_feeds[b].request = const_cast<Request*>(SlotRequestKey(b));
          warm_feeds[b].aux_row_begin = static_cast<size_t>(b * verify_rows_);
          warm_feeds[b].aux_row_count = static_cast<size_t>(verify_rows_);
          warm_feeds[b].first_position = 0;
          warm_feeds[b].anchor_token = 1000;
          warm_feeds[b].draft_eligible = true;
          warm_feeds[b].wants_drafts = true;
        }
        std::vector<std::vector<int32_t>> warm_drafts;
        dflash_->Propose(aux_warm, warm_feeds, warm_drafts, nullptr, nullptr, true);
        dflash_->ReleaseAll();
        SyncStream();
      }
      const size_t dflash_win_cap =
          model_.config_->model.dflash2.sliding_window > 0
              ? static_cast<size_t>(model_.config_->model.dflash2.sliding_window +
                                    model_.config_->model.dflash2.block_size)
              : 2048;
      const size_t warm_dflash_chunk = std::min<size_t>(static_cast<size_t>(fast_->chunk), dflash_win_cap);
      if (warm_dflash_chunk > 512) {
        Draft(d_dflash_prompt_.data(), warm_dflash_chunk, static_cast<size_t>(capacity_), 1000, false);
        dflash_->ReleaseAll();
      }
      const int warm_len = std::min<int>({fast_->chunk, 512, capacity_ - 3});
      if (warm_len >= 1) {
        std::vector<int32_t> prompt(warm_len, 1000);
        FastAppend(prompt);
        FastHandoff();
        size_t pos = 0;
        if (const auto saved = slot_dflash_prompt_[0].TakeSavedChunk()) {
          for (int rep = 0; rep < 5; ++rep) {
            dflash_->ReleaseAll();
            Draft(d_dflash_prompt_.data(), saved->rows, saved->position, 1000, true);
          }
          pos = saved->position + saved->rows;
        }
        for (size_t r = 1; r <= static_cast<size_t>(verify_rows_); ++r) {
          for (int rep = 0; rep < 5; ++rep) {
            Draft(d_dflash_prompt_.data(), r, pos, 1000, true);
            pos += r;
          }
          // A drafter that pads its decode steps replays the one graph the first row width captured for every width.
          if (dflash_pads_decode_steps) break;
        }
        SyncStream();
        Reset();
      }
    }
    if (warmup.target_tokens > 0) {
      const size_t rotation_tokens = static_cast<size_t>(verify_rows_) * static_cast<size_t>(num_banks_);
      const int max_step_prompt = capacity_ - (verify_rows_ + 1);
      if (max_step_prompt >= static_cast<int>(rotation_tokens)) {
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
          const int runs_per_graph = Qwen38WarmupRuns(IsGraphCaptureEnabled(model_.config_->model.decoder.session_options));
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
                  RunTarget(d, nullptr, Qwen38FirstSlots(static_cast<size_t>(B)) << first_slot);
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
  if (q.warmup && !dflash_) {
    const auto start = Clock::now();
    Warmup();
    warmup_seconds = SecondsSince(start);
  }
  // Fault injection must happen after captures exist to exercise initialization rollback.
  if (const char* fail = std::getenv("ORT_QWEN38_TEST_FAIL_AFTER_WARMUP");
      fail && std::string_view(fail) == "1") {
    throw std::runtime_error("qwen38_graph: injected initialization failure after warmup");
  }
  if (PrefixCachingEnabled()) DescribeState();
  if (g_log.enabled)
    Log("qwen38_graph") << "engine ready: ple register " << ple_register_seconds << " s, warmup " << warmup_seconds
                        << " s, mtp=" << mtp_enabled_ << " fold=" << fold_ << " fast_prefill=" << (fast_ != nullptr) << std::endl;
}

Qwen38GraphEngine::~Qwen38GraphEngine() {
  Drain();
  ReleaseBindings();
  // Destroy drafter captures before either its tensors or the target's shared buffers.
  if (dflash_model_) dflash_model_->session_.reset();
  dflash_.reset();
  dflash_model_.reset();
  fast_.reset();
}

void Qwen38GraphEngine::ReleaseBindings() {
  // IO bindings and OrtValues reference the buffers: release them first
  if (stage0_) {
    for (auto& row : stage0_->dirs)
      for (auto& d : row) d.binding.reset();
    if (stage0_->ev_inputs_ready && plane_.event_destroy) {
      plane_.event_destroy(stage0_->ev_inputs_ready);
      stage0_->ev_inputs_ready = nullptr;
    }
    if (stage0_->ev_stage0_done && plane_.event_destroy) {
      plane_.event_destroy(stage0_->ev_stage0_done);
      stage0_->ev_stage0_done = nullptr;
    }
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

void Qwen38GraphEngine::Drain() noexcept {
  try {
    if (stage0_ && stage0_->stream) {
      ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 drain)"};
      plane_.stream_sync(stage0_->stream);
    }
    SyncStream();
  } catch (...) {
  }
}

std::unique_ptr<DevTensor> Qwen38GraphEngine::MakeTensor(void* ptr, std::vector<int64_t> shape,
                                                         ONNXTensorElementDataType type) {
  auto tensor = std::make_unique<DevTensor>();
  tensor->ptr = static_cast<uint8_t*>(ptr);
  tensor->shape = std::move(shape);
  tensor->type = type;
  tensor->value = OrtValue::CreateTensor(*memory_info_, ptr, tensor->Bytes(), tensor->shape, type);
  return tensor;
}

DevTensor* Qwen38GraphEngine::NewDeviceTensor(std::map<std::string, std::unique_ptr<DevTensor>>& owner,
                                              const std::string& name, std::vector<int64_t> shape,
                                              ONNXTensorElementDataType type) {
  const size_t bytes = Elements(shape) * Ort::SizeOf(type);
  owned_.emplace_back(plane_, bytes, stream_);
  owner[name] = MakeTensor(owned_.back().data(), std::move(shape), type);
  return owner[name].get();
}

void Qwen38GraphEngine::SyncStream() {
  plane_.Check(plane_.stream_sync(stream_), "cudaStreamSynchronize");
}

void Qwen38GraphEngine::BuildTarget() {
  OrtSession& session = *model_.session_target_;
  const SessionInfo& info = model_.session_info_;
  const auto in_names = session.GetInputNames();
  const auto out_names = session.GetOutputNames();
  if (fold_) {
    RequireQwen38FoldContract(in_names, out_names);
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
      RequireQwen38FoldInput(name);
      kinds[name] = Kind::kFold;
    } else if (fold_ && StartsWith(name, "head.past_key_values.0.")) {
      kinds[name] = Kind::kHeadIn;
    } else if (name == "past_position_ids") {
      kinds[name] = Kind::kStore;
    } else if (StartsWith(name, "past_key_values.")) {
      const size_t dot = name.find('.', 16);
      const std::string suffix = name.substr(dot + 1);
      if (suffix == "key" || suffix == "value")
        kinds[name] = Kind::kStore;
      else if (suffix == "index_key")
        kinds[name] = Kind::kShared;
      else {
        kinds[name] = Kind::kBank;
        bank_names.push_back(name);
      }
    } else {
      kinds[name] = Kind::kRow;
      if (StartsWith(name, "ple_embeddings.")) {
        if (ple_layer_ >= 0) throw std::runtime_error("qwen38_graph: exactly one ple_embeddings input is supported");
        ple_layer_ = std::stoi(name.substr(15));
        ple_width_ = static_cast<int>(info.GetInputShape(name).back());
      }
    }
  }
  if (ple_layer_ < 0 && model_.dual_gpu_) {
    for (const auto& s0_name : model_.session_target_stage0_->GetInputNames()) {
      if (StartsWith(s0_name, "ple_embeddings.")) {
        if (ple_layer_ >= 0) throw std::runtime_error("qwen38_graph: exactly one ple_embeddings input is supported");
        ple_layer_ = std::stoi(s0_name.substr(15));
        ple_width_ = static_cast<int>(model_.stage0_session_info_.GetInputShape(s0_name).back());
      }
    }
  }
  if (ple_layer_ < 0) throw std::runtime_error("qwen38_graph: target has no ple_embeddings input");
  const bool any_has_inputs_embeds =
      info.HasInput("inputs_embeds") || (model_.dual_gpu_ && model_.stage0_session_info_.HasInput("inputs_embeds"));
  // PrepRow fills inputs_embeds from the token ids (the plane's embedding gather over the device-mapped embedding table); a
  // target that takes them cannot run without either, and must never run on zero embeddings.
  if (any_has_inputs_embeds) {
    if (!plane_.embed_gather && (model_.embed_is_int8_ || !plane_.embed_rows))
      throw std::runtime_error(
          "qwen38_graph: the target takes inputs_embeds but the plane library lacks the qwen38_plane_embed_gather "
          "export (a BF16 embedding table can also use the older qwen38_plane_embed_rows export)");
    if (!model_.embed_mapping_)
      throw std::runtime_error(
          "qwen38_graph: the target takes inputs_embeds, which are gathered from the embedding table mapped from "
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
    throw std::runtime_error("qwen38_graph: target must expose logits and next_tokens outputs");
  if (const auto metadata = session.GetModelMetadata()) {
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
  for (const auto& name : in_names) {
    if (kinds[name] == Kind::kStore) {
      const auto slot_shape = ResolveQwen38CacheSlotShape(name, info.GetInputShape(name), capacity_);
      const auto dtype = info.GetInputDataType(name);
      store_slot_shape_[name] = slot_shape;
      store_slot_bytes_[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto* tensor = NewDeviceTensor(store_, name, with_batch(slot_shape, max_batch_), dtype);
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence,
          name == "past_position_ids" ? tensor->shape.size() - 1 : tensor->shape.size() - 2,
          1, 0, name != "past_position_ids"};
    } else if (kinds[name] == Kind::kShared) {
      const auto slot_shape = ResolveQwen38CacheSlotShape(name, info.GetInputShape(name), capacity_);
      const auto dtype = info.GetInputDataType(name);
      shared_slot_shape_[name] = slot_shape;
      shared_slot_bytes_[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto* tensor = NewDeviceTensor(shared_, name, with_batch(slot_shape, max_batch_), dtype);
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, kQwen38IndexKeyRatio, 1, true};
    }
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
  slot_ledgers_.assign(max_batch_, Qwen38DecodeLedger{capacity_});
  if (compact_state_updates_) {
    RequireQwen38CompactReplayExecution(fold_, state_update_capacity_);
    if (state_update_capacity_ <= 0 || state_update_capacity_ + 1 > kMaxVerifyRows)
      throw std::runtime_error("qwen38_graph: invalid compact state_update_capacity " +
                               std::to_string(state_update_capacity_));
    verify_rows_ = state_update_capacity_ + 1;
    num_banks_ = 2;
    ledger_.SetCompactPingPong(true, verify_rows_);
    for (auto& sl : slot_ledgers_) sl.SetCompactPingPong(true, verify_rows_);
  } else {
    num_banks_ = fold_ ? (verify_rows_ + 1) : kBanks;
    ledger_.SetNumBanks(num_banks_);
    for (auto& sl : slot_ledgers_) sl.SetNumBanks(num_banks_);
  }
  ValidateQwen38BatchedVerifyRows(static_cast<size_t>(max_batch_), verify_rows_);
  if (info.HasOutput("aux_hidden_states")) {
    d_dflash_step_aux_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * verify_rows_ * kDflashWidth * 2, stream_);
  }
  // A verify step writes verify_rows_ rows past the committed length, so a store no longer than ReservedTail() could not hold
  // even an empty request: model.qwen38_graph.kv_capacity is validated against the smallest tail (kReservedTail) only.
  if (capacity_ <= ReservedTail())
    throw std::runtime_error("model.qwen38_graph.kv_capacity must exceed " + std::to_string(ReservedTail()) +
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
      throw std::runtime_error("qwen38_graph: plane library lacks qwen38_plane_replay_state_updates");
    std::vector<std::string> state_update_names;
    state_update_names.reserve(state_update_tensors_.size());
    for (const auto& [su_name, _] : state_update_tensors_) state_update_names.push_back(su_name);
    RequireQwen38ReplayCoverage(bank_names, state_update_names);
    for (int k = 0; k < 2; ++k) {
      const Bank& src_bank = banks_[k];
      const Bank& dst_bank = banks_[k ^ 1];
      // The replay kernels see ONE slot at a time: every descriptor addresses the slot's slice of the batched tensors, and
      // the validator is given the batch-1 shape of the slot (the slot dimension belongs to the device, not to the state).
      for (int s = 0; s < max_batch_; ++s) {
        std::vector<Qwen38StateReplayDesc> fast_descs;
        std::vector<Qwen38StateReplayDesc> generic_descs;
        for (const auto& state_update : state_update_tensors_) {
          const auto& su_name = state_update.first;
          const auto& su_tensor = state_update.second;
          const size_t dot1 = su_name.find('.');
          const size_t dot2 = su_name.find('.', dot1 + 1);
          const std::string lid_str = su_name.substr(dot1 + 1, dot2 - dot1 - 1);
          const std::string kind_str = su_name.substr(dot2 + 1);
          const size_t su_off = static_cast<size_t>(s) * su_slot_bytes_.at(su_name);
          // The tensors the replay of this layer reads from the source bank and writes to the destination bank; a package that
          // lacks one fails with its name instead of a bare out_of_range.
          const auto source_tensor = [&](const std::string& name) -> const DevTensor& {
            return RequireQwen38ReplayTensor(src_bank.tensors, name, lid_str, "bank " + std::to_string(k));
          };
          const auto destination_tensor = [&](const std::string& name) -> const DevTensor& {
            return RequireQwen38ReplayTensor(dst_bank.tensors, name, lid_str, "bank " + std::to_string(k ^ 1));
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
            Qwen38ReplayRequest request;
            request.kind = Qwen38ReplayKind::kGatedDeltaNet;
            request.capacity = state_update_capacity_;
            request.state = state_of(state_name, src_t);
            request.update = update_of();
            const Qwen38ReplayGeometry geometry = ValidateQwen38ReplayDescriptor(request);
            const uint64_t cap = static_cast<uint64_t>(state_update_capacity_);
            const float* capsule = reinterpret_cast<const float*>(su_tensor->ptr + su_off);
            const float* decay = capsule;
            const float* key = decay + cap * geometry.channel_count;
            const float* delta = key + cap * geometry.key_head_count * geometry.key_width;
            Qwen38StateReplayDesc d{};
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
            replay_fast_blocks_ = std::max(replay_fast_blocks_, geometry.blocks);
          } else if (kind_str == "conv_value" || kind_str == "ple_conv_value") {
            const std::string state_tail = (kind_str == "ple_conv_value") ? "ple_conv_state" : "conv_state";
            const std::string state_name = "past_key_values." + lid_str + "." + state_tail;
            const DevTensor& src_t = source_tensor(state_name);
            const DevTensor& dst_t = destination_tensor(state_name);
            const size_t st_off = static_cast<size_t>(s) * bank_slot_bytes_.at(state_name);
            Qwen38ReplayRequest request;
            request.kind = Qwen38ReplayKind::kConvolution;
            request.capacity = state_update_capacity_;
            request.state = state_of(state_name, src_t);
            request.update = update_of();
            // A history-first state needs the plane capability of its layout; a channel-first one keeps loading without it.
            generic_descs.push_back(MakeQwen38ConvReplayDescriptor(plane_, request, src_t.ptr + st_off, dst_t.ptr + st_off,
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
            Qwen38ReplayRequest request;
            request.kind = Qwen38ReplayKind::kIndexer;
            request.capacity = state_update_capacity_;
            request.state = state_of(buf_name, src_buf);
            request.update = update_of();
            request.lengths = state_of(len_name, src_len);
            request.compress_ratio = kQwen38IndexKeyRatio;
            const Qwen38ReplayGeometry geometry = ValidateQwen38ReplayDescriptor(request);
            Qwen38StateReplayDesc d{};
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
            d.compress_ratio = static_cast<uint32_t>(kQwen38IndexKeyRatio);
            d.kind = 4;
            generic_descs.push_back(d);
            if (k == 0) {
              // Bank 0 as the source and bank 1 as the destination cover both banks of the slot (see ResetSlotIndexLengths).
              slot_index_lengths_[s].push_back(reinterpret_cast<int32_t*>(src_len.ptr + len_off));
              slot_index_lengths_[s].push_back(reinterpret_cast<int32_t*>(dst_len.ptr + len_off));
            }
          } else {
            throw std::runtime_error("qwen38_graph: unsupported state_update output " + su_name);
          }
        }
        replay_fast_count_ = static_cast<int>(fast_descs.size());
        replay_generic_count_ = static_cast<int>(generic_descs.size());
        std::vector<Qwen38StateReplayDesc> all_descs = std::move(fast_descs);
        all_descs.insert(all_descs.end(), generic_descs.begin(), generic_descs.end());
        const size_t desc_bytes = all_descs.size() * sizeof(Qwen38StateReplayDesc);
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

  if (fold_) {
    // fold.* control inputs alias the device control block; fold.ptrs = (pinned result ring address, ring size).
    // SpeculativePrefixCommit serves head_rows in [3, 8] and reads 16 ctl words and >= 2 * head_rows ctx_a words per slot.
    if (verify_rows_ < 3 || verify_rows_ > kMaxVerifyRows)
      throw std::runtime_error("qwen38_graph: the fold stack needs 3..8 verify rows (SpeculativePrefixCommit head_rows)");
    ValidateQwen38FoldHeadRows(model_.target_head_rows_, verify_rows_);
    fold_ptrs_ = PlaneBuffer(plane_, static_cast<size_t>(max_batch_) * 2 * sizeof(int64_t), stream_);
    for (int s = 0; s < max_batch_; ++s) {
      const int64_t ptrs[2] = {static_cast<int64_t>(reinterpret_cast<intptr_t>(result_ring_slot(s))), kRing};
      plane_.Check(plane_.memcpy_h2d(fold_ptrs_.data() + static_cast<size_t>(s) * sizeof(ptrs), ptrs, sizeof(ptrs), stream_),
                   "fold slot ptrs");
      SyncStream();  // ptrs lives on the stack
    }
    const auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    fold_tensors_[kQwen38FoldCtl] = MakeTensor(ctl_.data(), {kFoldCtlWords}, i64);
    fold_tensors_[kQwen38FoldCtxCommit] = MakeTensor(ctx_commit_.data(), {kFoldCtxCommitWords}, i64);
    fold_tensors_[kQwen38FoldCtxA] = MakeTensor(ctx_a_.data(), {2 * verify_rows_}, i64);
    fold_tensors_[kQwen38FoldPtrs] = MakeTensor(fold_ptrs_.data(), {2}, i64);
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
      in.ple = NewDeviceTensor(in.tensors, "ple_embeddings." + std::to_string(ple_layer_), {1, rows, ple_width_},
                               ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16)
                   ->ptr;
    }
    set64(NewDeviceTensor(in.tensors, "attention_mask", {1, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), ones);
    set32(NewDeviceTensor(in.tensors, "sequence_length_minus_one", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
          {rows - 1});
    set32(NewDeviceTensor(in.tensors, "cumulative_sequence_lengths", {2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
          {0, rows});
    if (info.HasInput("state_update_capture_count"))
      set32(NewDeviceTensor(in.tensors, "state_update_capture_count", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
            {rows - 1});
    if (info.HasInput("logits_indices"))
      set64(NewDeviceTensor(in.tensors, "logits_indices", {rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), arange);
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
              throw std::runtime_error("qwen38_graph: unsupported Stage 0 input " + name);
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
            throw std::runtime_error("qwen38_graph: unsupported Stage 0 output " + name);
          }
          sd.binding->BindOutput(name.c_str(), *t->value);
        }
        sd.run_options = OrtRunOptions::Create();
        const int id = Qwen38GraphAnnotationId(Qwen38GraphRun::kTarget, rows, k);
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
              throw std::runtime_error("qwen38_graph: unsupported target input " + name);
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
          if (it == kinds.end()) throw std::runtime_error("qwen38_graph: no input for output " + name);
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
        else if (fold_ && Qwen38FoldStateInput(name))
          t = fold_tensors_.at(Qwen38FoldStateInput(name)).get();  // updated state lands in the persistent control buffers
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
          t = max_batch_ == 1 ? state_update_tensors_.at(name).get()
                              : add_view(name, state_update_tensors_.at(name)->ptr, su_slot_shape_.at(name),
                                         state_update_tensors_.at(name)->type);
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
          t = add_view(name, d_dflash_step_aux_.data(), {1, rows, int64_t(kDflashWidth)},
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
          d.auxiliary = t->ptr;
        } else
          throw std::runtime_error("qwen38_graph: unsupported target output " + name);
        d.binding->BindOutput(name.c_str(), *t->value);
      }
      d.logits = own["logits"]->ptr;
      d.hidden = own[hidden_name]->ptr;
      d.status = own["validation.aggregate"]->ptr;
      d.tokens = own["next_tokens"]->ptr;
      d.status_count = status_count_;
      for (auto& entry : own) output_tensors_.push_back(std::move(entry.second));
      d.run_options = OrtRunOptions::Create();
      const int id = Qwen38GraphAnnotationId(Qwen38GraphRun::kTarget, rows, k);
      d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
      d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
  }

  // Every contiguous active-slot interval has fixed bindings; inactive prompts are never rows of a target Run.
  if (fold_ && max_batch_ > 1) {
    const int rows = verify_rows_;
    for (int B = 1; B <= max_batch_; ++B) {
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
        std::vector<int32_t> cu_seq(B + 1), cap_cnt(B, rows - 1);
        for (int b = 0; b <= B; ++b) cu_seq[b] = b * rows;

        in.input_ids = NewDeviceTensor(in.tensors, "input_ids", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
        set64(NewDeviceTensor(in.tensors, "attention_mask", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), ones);
        in.position_ids = NewDeviceTensor(in.tensors, "position_ids", {B, rows}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)->ptr;
        in.committed = NewDeviceTensor(in.tensors, "committed_length", {B}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)->ptr;
        set32(NewDeviceTensor(in.tensors, "sequence_length_minus_one", {1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
              {rows - 1});
        set32(NewDeviceTensor(in.tensors, "cumulative_sequence_lengths", {B + 1}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
              cu_seq);
        if (info.HasInput("state_update_capture_count"))
          set32(NewDeviceTensor(in.tensors, "state_update_capture_count", {B}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32),
                cap_cnt);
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
                // plane prepares them (QWEN38_PLANE_CTL_WORDS_PER_SLOT, QWEN38_PLANE_CTX_WORDS_PER_SLOT).
                if (name == kQwen38FoldCtl)
                  t = add_view(name, ctl_slot(first_slot), {B * kFoldCtlWords}, i64);
                else if (name == kQwen38FoldCtxCommit)
                  t = add_view(name, ctx_commit_slot(first_slot), {B * kFoldCtxCommitWords}, i64);
                else if (name == kQwen38FoldCtxA)  // the op derives the per-slot stride from the size: keep it equal to ctx_a_slot()
                  t = add_view(name, ctx_a_slot(first_slot), {B * kFoldCtxAWords}, i64);
                else
                  t = add_view(name, fold_ptrs_.data() + static_cast<size_t>(first_slot) * 2 * sizeof(int64_t), {2}, i64);
                break;
              case Kind::kRow: {
                auto found = in.tensors.find(name);
                if (found == in.tensors.end())
                  throw std::runtime_error("qwen38_graph: unsupported batch target input " + name);
                t = found->second.get();
                break;
              }
              default:
                throw std::runtime_error("qwen38_graph: unsupported batch target input kind " + name);
            }
            d.binding->BindInput(name.c_str(), *t->value);
          }
          const size_t batch_status_count = status_count_ + static_cast<size_t>(12 * (B - 1));
          for (const auto& name : out_names) {
            DevTensor* t = nullptr;
            auto state_for = [&](const std::string& tail, Bank& bank, const std::string& tag) -> DevTensor* {
              const std::string input_name = "past_key_values." + tail;
              auto it = kinds.find(input_name);
              if (it == kinds.end()) throw std::runtime_error("qwen38_graph: no input for output " + name);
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
            else if (name == kQwen38FoldCtlOut)
              t = add_view(name, ctl_slot(first_slot), {B * kFoldCtlWords}, i64);
            else if (name == kQwen38FoldCtxCommitOut)
              t = add_view(name, ctx_commit_slot(first_slot), {B * kFoldCtxCommitWords}, i64);
            else if (name == "present_position_ids")
              t = add_view(name, store_["past_position_ids"]->ptr + static_cast<size_t>(first_slot) * store_slot_bytes_.at("past_position_ids"),
                           with_batch(store_slot_shape_["past_position_ids"], B), store_["past_position_ids"]->type);
            else if (StartsWith(name, "state_update."))
              t = add_view(name, state_update_tensors_.at(name)->ptr + static_cast<size_t>(first_slot) * su_slot_bytes_.at(name),
                           with_batch(su_slot_shape_.at(name), B),
                           state_update_tensors_.at(name)->type);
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
              t = add_view(name, d_dflash_step_aux_slot(first_slot), {B, rows, int64_t(kDflashWidth)},
                           ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
              d.auxiliary = t->ptr;
            } else
              throw std::runtime_error("qwen38_graph: unsupported batch target output " + name);
            d.binding->BindOutput(name.c_str(), *t->value);
          }
          d.logits = own["logits"]->ptr;
          d.hidden = own[hidden_name]->ptr;
          d.status = own["validation.aggregate"]->ptr;
          d.tokens = own["next_tokens"]->ptr;
          d.status_count = batch_status_count;
          for (auto& entry : own) output_tensors_.push_back(std::move(entry.second));
          d.run_options = OrtRunOptions::Create();
          const int id = Qwen38GraphAnnotationId(Qwen38GraphRun::kTarget, rows, k, B, first_slot);
          d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
          d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
        }
      }
    }
    SyncStream();
  }
  past_pos_ = store_["past_position_ids"]->ptr;
}

void Qwen38GraphEngine::BuildStage0Target() {
  if (!model_.session_target_stage0_) return;
  auto s0 = std::make_unique<Stage0TargetState>();
  s0->device_id = model_.stage0_device_id_;
  s0->stream = model_.stage0_stream_;
  s0->memory_info = model_.stage0_memory_info_.get();

  if (!plane_.SupportsMultiGpu()) {
    throw std::runtime_error("qwen38_graph: two-GPU execution requires plane multi-GPU event and peer-copy exports");
  }
  {
    ScopedPlaneDevice s1_guard{plane_, stage1_device_id_, "cudaSetDevice(stage1 event)"};
    plane_.Check(plane_.event_create(&s0->ev_inputs_ready), "cudaEventCreate(ev_inputs_ready)");
  }
  {
    ScopedPlaneDevice s0_guard{plane_, s0->device_id, "cudaSetDevice(stage0 event)"};
    plane_.Check(plane_.event_create(&s0->ev_stage0_done), "cudaEventCreate(ev_stage0_done)");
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
    const size_t dot = name.find('.', 16);
    const std::string suffix = name.substr(dot + 1);
    const auto slot_shape =
        (suffix == "key" || suffix == "value" || suffix == "index_key")
            ? ResolveQwen38CacheSlotShape(name, s0_info.GetInputShape(name), capacity_)
            : FixedShape(s0_info.GetInputShape(name));
    const auto dtype = s0_info.GetInputDataType(name);
    if (suffix == "key" || suffix == "value") {
      s0->store_slot_shape[name] = slot_shape;
      s0->store_slot_bytes[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto* tensor = new_s0_tensor(s0->store, name, with_batch(slot_shape, max_batch_), dtype);
      tensor->checkpoint_layout = {StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, 1, 0, true};
    } else if (suffix == "index_key") {
      s0->shared_slot_shape[name] = slot_shape;
      s0->shared_slot_bytes[name] = Elements(slot_shape) * Ort::SizeOf(dtype);
      auto* tensor = new_s0_tensor(s0->shared, name, with_batch(slot_shape, max_batch_), dtype);
      tensor->checkpoint_layout = {
          StateCheckpointLayout::Kind::Sequence, tensor->shape.size() - 2, kQwen38IndexKeyRatio, 1, true};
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
    RequireQwen38ReplayCoverage(s0_bank_names, su_names);
    for (int k = 0; k < 2; ++k) {
      const Bank& src_bank = s0->banks[k];
      const Bank& dst_bank = s0->banks[k ^ 1];
      for (int slot = 0; slot < max_batch_; ++slot) {
        std::vector<Qwen38StateReplayDesc> fast_descs;
        std::vector<Qwen38StateReplayDesc> generic_descs;
        for (const auto& [su_name, su_tensor] : s0->state_update_tensors) {
          const size_t dot1 = su_name.find('.');
          const size_t dot2 = su_name.find('.', dot1 + 1);
          const std::string lid_str = su_name.substr(dot1 + 1, dot2 - dot1 - 1);
          const std::string kind_str = su_name.substr(dot2 + 1);
          const size_t su_off = static_cast<size_t>(slot) * s0->su_slot_bytes.at(su_name);
          const auto source_tensor = [&](const std::string& n) -> const DevTensor& {
            return RequireQwen38ReplayTensor(src_bank.tensors, n, lid_str, "stage0 bank " + std::to_string(k));
          };
          const auto dest_tensor = [&](const std::string& n) -> const DevTensor& {
            return RequireQwen38ReplayTensor(dst_bank.tensors, n, lid_str, "stage0 bank " + std::to_string(k ^ 1));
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
            Qwen38ReplayRequest req;
            req.kind = Qwen38ReplayKind::kGatedDeltaNet;
            req.capacity = state_update_capacity_;
            req.state = state_of(state_name, src_t);
            req.update = update_of();
            const Qwen38ReplayGeometry geom = ValidateQwen38ReplayDescriptor(req);
            const uint64_t cap = static_cast<uint64_t>(state_update_capacity_);
            const float* capsule = reinterpret_cast<const float*>(su_tensor->ptr + su_off);
            const float* decay = capsule;
            const float* key = decay + cap * geom.channel_count;
            const float* delta = key + cap * geom.key_head_count * geom.key_width;
            Qwen38StateReplayDesc d{};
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
            Qwen38ReplayRequest req;
            req.kind = Qwen38ReplayKind::kConvolution;
            req.capacity = state_update_capacity_;
            req.state = state_of(state_name, src_t);
            req.update = update_of();
            generic_descs.push_back(MakeQwen38ConvReplayDescriptor(plane_, req, src_t.ptr + st_off,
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
            Qwen38ReplayRequest req;
            req.kind = Qwen38ReplayKind::kIndexer;
            req.capacity = state_update_capacity_;
            req.state = state_of(buf_name, src_buf);
            req.update = update_of();
            req.lengths = state_of(len_name, src_len);
            req.compress_ratio = kQwen38IndexKeyRatio;
            const Qwen38ReplayGeometry geom = ValidateQwen38ReplayDescriptor(req);
            Qwen38StateReplayDesc d{};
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
            d.compress_ratio = static_cast<uint32_t>(kQwen38IndexKeyRatio);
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
        std::vector<Qwen38StateReplayDesc> all_descs = std::move(fast_descs);
        all_descs.insert(all_descs.end(), generic_descs.begin(), generic_descs.end());
        const size_t desc_bytes = all_descs.size() * sizeof(Qwen38StateReplayDesc);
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

void Qwen38GraphEngine::BuildHead() {
  head_[0].rows = 1;
  head_[0].session = model_.session_head_s1_.get();
  head_[1].rows = 2;
  head_[1].session = model_.session_head_s2_.get();
  for (auto& h : head_) h.info.Add(*h.session);
  for (const HeadSession& h : head_)
    ValidateQwen38CacheShapes(CacheInputsOf(h.info, "past_key_values.", false), capacity_,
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
          throw std::runtime_error("qwen38_graph: unsupported head input " + name);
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
          throw std::runtime_error("qwen38_graph: unsupported head output " + name);
        d.binding->BindOutput(name.c_str(), *t->value);
      }
      d.run_options = OrtRunOptions::Create();
      const int id = Qwen38GraphAnnotationId(Qwen38GraphRun::kHead, rows, dir);
      d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
      d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
    }
    for (auto& view : views) head_views_.push_back(std::move(view.second));
  }
  SyncStream();
}

// Head KV / compressed index keys in place, indexer small state in 2 ping-pong banks (S=1/S=2 head sessions) or in the 3-bank
// ring of the fold graph.
void Qwen38GraphEngine::BuildHeadState() {
  const SessionInfo& info = fold_ ? model_.session_info_ : head_[0].info;
  const std::string prefix = fold_ ? "head.past_key_values.0." : "past_key_values.0.";
  if (!model_.config_->model.dflash2.filename.empty() && !info.HasInput(prefix + "key")) return;
  for (const char* tail : {"key", "value", "index_key"}) {
    const std::string input_name = prefix + tail;
    NewDeviceTensor(head_store_, std::string("past_key_values.0.") + tail,
                    ResolveQwen38CacheSlotShape(input_name, info.GetInputShape(input_name), capacity_),
                    info.GetInputDataType(input_name));
  }
  const int banks = fold_ ? kMaxBanks : 2;
  for (int b = 0; b < banks; ++b) {
    for (const char* tail : {"index_buffer", "index_lengths"})
      NewDeviceTensor(head_banks_[b].tensors, std::string("past_key_values.0.") + tail,
                      FixedShape(info.GetInputShape(prefix + tail)), info.GetInputDataType(prefix + tail));
  }
}

void Qwen38GraphEngine::ClearHead() {
  for (auto& entry : head_store_) plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear head");
  for (auto& bank : head_banks_)
    for (auto& entry : bank.tensors)
      plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear head bank");
  head_length_ = 0;
  head_turn_ = 0;
  head_cur_ = 0;
}

void Qwen38GraphEngine::MarkContextFailed() noexcept { model_.PoisonExecutionContext(); }

bool Qwen38GraphEngine::ContextIsHealthy() const noexcept { return model_.IsExecutionContextHealthy(); }

bool Qwen38PrefixCheckpointEligible(bool dflash, const std::optional<Qwen38DflashPromptFeatures::Chunk>& saved,
                                    size_t context_window) {
  return !dflash || (saved && (saved->position == 0 || (context_window != 0 && saved->rows >= context_window)));
}

bool ShouldCaptureQwen38Prefix(size_t remaining, size_t chunk_tokens, bool dflash,
                               const std::optional<Qwen38DflashPromptFeatures::Chunk>& saved, size_t context_window) {
  if (remaining == 0) return true;
  if (!dflash || chunk_tokens == 0 || !Qwen38PrefixCheckpointEligible(true, saved, context_window)) return false;
  const size_t final_rows = (remaining - 1) % chunk_tokens + 1;
  if (context_window != 0 && final_rows >= context_window) return false;
  // Keep only the last eligible checkpoint when the final chunk cannot reconstruct the drafter.
  return remaining <= chunk_tokens || context_window == 0 || chunk_tokens < context_window;
}

struct Qwen38GraphEngine::PrefixState final : Qwen38PrefixState, StateCheckpointDescription::Snapshot {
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

void Qwen38GraphEngine::DescribeState() {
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
          d_dflash_prompt_.data(), d_dflash_prompt_.size(), {static_cast<int64_t>(d_dflash_prompt_.size() / (2 * kDflashWidth)), kDflashWidth}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, {StateCheckpointLayout::Kind::Sequence, 0}, 0, saved ? saved->rows : 0};
    });
    state_description_->BindValue<std::optional<Qwen38DflashPromptFeatures::Chunk>>(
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

bool Qwen38GraphEngine::PrefixCachingEnabled() const {
  return max_batch_ == 1 && model_.prefix_snapshot_cache_ != nullptr;
}

bool Qwen38GraphEngine::ShouldCapturePrefix(size_t remaining) const {
  return ShouldCaptureQwen38Prefix(remaining, PrefillChunkTokens(), dflash_ != nullptr,
                                   dflash_ ? slot_dflash_prompt_[0].SavedChunk() : std::nullopt,
                                   dflash_ ? dflash_->ContextWindow() : 0);
}

std::shared_ptr<const Qwen38PrefixState> Qwen38GraphEngine::CapturePrefix() {
  if (!PrefixCachingEnabled() || decode_started_ || inflight_ || ledger_.Length() == 0) return nullptr;
  const auto saved = dflash_ ? slot_dflash_prompt_[0].SavedChunk() : std::nullopt;
  // Rebuild the drafter from this chunk, never from speculative state left by an earlier owner.
  if (!Qwen38PrefixCheckpointEligible(dflash_ != nullptr, saved, dflash_ ? dflash_->ContextWindow() : 0)) {
    return nullptr;
  }
  auto snapshot = std::make_shared<PrefixState>();
  auto& cache = *model_.prefix_snapshot_cache_;
  if (stage0_ && stage0_->stream) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 capture sync)"};
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 before capture");
  }
  SyncStream();
  model_.memory_budget_.Refresh();
  try {
    if (!state_description_->Capture(snapshot, cache, model_.p_device_, ledger_.Length(), "qwen38")) return nullptr;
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

void Qwen38GraphEngine::RestorePrefix(const Qwen38PrefixState& state, std::span<const int32_t> tokens) {
  const auto& snapshot = dynamic_cast<const PrefixState&>(state);
  if (snapshot.owner != this || !snapshot.IsResident() || tokens.size() != snapshot.length ||
      decode_started_ || ledger_.Length() != 0)
    throw std::logic_error("Invalid Qwen prefix restoration.");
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

void Qwen38GraphEngine::Reset() {
  SyncStream();
  if (dflash_) dflash_->ReleaseAll();
  for (auto& features : slot_dflash_prompt_) features.Reset();
  for (auto& bank : banks_)
    if (bank.arena.data()) plane_.Check(plane_.device_memset(bank.arena.data(), 0, bank.arena.size(), stream_), "clear bank");
  for (auto& entry : store_) plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear store");
  for (auto& entry : shared_) plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stream_), "clear index");
  if (stage0_) {
    ScopedPlaneDevice dev_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 reset)"};
    for (auto& bank : stage0_->banks) {
      if (bank.arena.data()) {
        plane_.Check(plane_.device_memset(bank.arena.data(), 0, bank.arena.size(), stage0_->stream),
                     "clear stage0 bank");
      }
    }
    for (auto& entry : stage0_->store) {
      plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stage0_->stream),
                   "clear stage0 store");
    }
    for (auto& entry : stage0_->shared) {
      plane_.Check(plane_.device_memset(entry.second->ptr, 0, entry.second->Bytes(), stage0_->stream),
                   "clear stage0 shared");
    }
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 reset");
  }
  plane_.Check(plane_.device_memset(ctl_.data(), 0, ctl_.size(), stream_), "clear ctl");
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
    slot_draft_shared_[s] = false;
    slot_target_group_[s] = 0;
    slot_inflight_dirs_[s] = nullptr;
  }
  inflight_ = false;
  decode_started_ = false;
  pending_ = -1;
  Qwen38ForgetPromptTokens(prompt_tokens_);
  suffix_drafter_.Reset();
  last_hidden_ptr_ = nullptr;
}

void Qwen38GraphEngine::ResetSlot(size_t slot_idx) {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen38_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    Reset();
    return;
  }
  const int s = static_cast<int>(slot_idx);
  SyncStream();
  if (dflash_) dflash_->Release(SlotRequestKey(s));
  const int alloc_banks = fold_ ? num_banks_ : (num_banks_ + 1);
  for (int b = 0; b < alloc_banks; ++b) {
    for (const auto& [name, t] : banks_[b].tensors) {
      const size_t sb = bank_slot_bytes_.at(name);
      plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stream_), "clear slot bank");
    }
  }
  for (const auto& [name, t] : store_) {
    const size_t sb = store_slot_bytes_.at(name);
    plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stream_), "clear slot store");
  }
  for (const auto& [name, t] : shared_) {
    const size_t sb = shared_slot_bytes_.at(name);
    plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stream_), "clear slot shared");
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
      plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stage0_->stream),
                   "clear stage0 slot store");
    }
    for (const auto& [name, t] : stage0_->shared) {
      const size_t sb = stage0_->shared_slot_bytes.at(name);
      plane_.Check(plane_.device_memset(t->ptr + static_cast<size_t>(s) * sb, 0, sb, stage0_->stream),
                   "clear stage0 slot shared");
    }
    plane_.Check(plane_.stream_sync(stage0_->stream), "sync stage0 slot reset");
  }
  plane_.Check(plane_.device_memset(ctl_slot(s), 0, kCtlWordsPerSlot * sizeof(int64_t), stream_), "clear slot ctl");
  std::memset(result_ring_slot(s), 0, kRing * 8 * sizeof(int64_t));
  stage_host_[0] = stage_host_[1] = ple_->params.eos;
  plane_.Check(plane_.memcpy_h2d(ctx_commit_slot(s), stage_host_, 16, stream_), "slot ctx init");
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
  slot_draft_shared_[s] = false;
  slot_target_group_[s] = 0;
  slot_inflight_dirs_[s] = nullptr;
  if (s == 0) {
    seq_ = 0;
    ledger_.Reset();
    pending_ = -1;
    Qwen38ForgetPromptTokens(prompt_tokens_);
    decode_started_ = false;
  }
}

void Qwen38GraphEngine::PrepRow(int rows, int row, const void* tok, const void* pos, int add, const void* ctx_in,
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
Qwen38GraphEngine::Direction& Qwen38GraphEngine::BatchDirection(int first_slot, int batch, int phase) {
  return first_slot == 0 && batch == 1 ? dirs_[verify_rows_ - 1][phase]
                                       : batch_dirs_[first_slot][batch - 1][phase];
}

void Qwen38GraphEngine::PrepBatch(int batch, int first_slot) {
  const RowInputs& in = (batch == 1) ? inputs_[verify_rows_ - 1] : batch_inputs_[batch - 1];
  plane_.PrepBatched(stream_, params_dev_.data(), verify_rows_, batch, ctx_commit_slot(first_slot), ctx_a_slot(first_slot),
                     in.input_ids, in.position_ids, in.committed, past_pos_slot(first_slot), in.ple, ctl_slot(first_slot));
  if (in.inputs_embeds) {
    plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, batch * verify_rows_);
  }
}

void Qwen38GraphEngine::RunTarget(int rows, int phase, const Qwen38PromptRunHints* prompt) {
  active_target_rows_ = rows;
  active_target_phase_ = phase % num_banks_;
  Direction& d = dirs_[rows - 1][active_target_phase_];
  RunTarget(d, prompt);
}

void Qwen38GraphEngine::RunTarget(Direction& direction, const Qwen38PromptRunHints* prompt,
                                  Qwen38SlotMask participants) {
  if (stage0_) {
    const int r_idx = std::clamp(active_target_rows_ > 0 ? active_target_rows_ - 1 : verify_rows_ - 1,
                                 0, kMaxVerifyRows - 1);
    const int p_idx = active_target_phase_ % num_banks_;
    Direction& s0_dir = stage0_->dirs[r_idx][p_idx];
    // 1. Asynchronously transfer prepared dynamic row inputs from Stage 1 GPU -> Stage 0 GPU and record event.
    plane_.Check(plane_.memcpy_peer(stage0_->row_dyn_arena[r_idx].data(), stage0_->device_id,
                                    stage1_row_dyn_arena_[r_idx].data(), stage1_device_id_,
                                    stage0_->row_dyn_bytes[r_idx], stream_),
                 "peer copy row inputs -> stage0");
    plane_.Check(plane_.event_record(stage0_->ev_inputs_ready, stream_), "record ev_inputs_ready");

    // 2. On Stage 0 GPU stream: wait for row inputs, run Stage 0 session, peer-copy bridge tensors -> Stage 1, record event.
    {
      ScopedPlaneDevice s0_guard{plane_, stage0_->device_id, "cudaSetDevice(stage0 RunTarget)"};
      plane_.Check(plane_.stream_wait_event(stage0_->stream, stage0_->ev_inputs_ready), "stage0 wait inputs");
      OrtRunOptions* s0_options = SelectQwen38TargetRunOptions(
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
  OrtRunOptions* options = SelectQwen38TargetRunOptions(
      run_hints_, direction.run_options.get(), offload_warmup_run_options_.get(), direction.warmup_captured);
  RunSession(*model_.session_target_, options, *direction.binding, prompt, participants);
}

void Qwen38GraphEngine::RunSession(OrtSession& session, OrtRunOptions* run_options, const OrtIoBinding& binding,
                                   const Qwen38PromptRunHints* prompt, Qwen38SlotMask participants) {
  if (run_options != nullptr) run_hints_.ApplyRunConfigEntries(*run_options);
  RunWithQwen38OrtHints(run_hints_, prompt, [&] { session.Run(run_options, binding); }, participants);
}

void Qwen38GraphEngine::ExpectPrefillTokensSlot(size_t slot, size_t total_tokens) {
  if (slot >= static_cast<size_t>(max_batch_)) throw std::out_of_range("qwen38_graph: slot index out of range");
  run_hints_.ExpectPrefillTokens(slot, total_tokens);
}

void Qwen38GraphEngine::ReplayStateUpdates(int src_bank, size_t kept_count) {
  ReplayStateUpdatesSlot(src_bank, 0, kept_count);
}

void Qwen38GraphEngine::ReplayStateUpdatesSlot(int src_bank, int slot, size_t kept_count) {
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

int64_t Qwen38GraphEngine::ReadCtl(int index) {
  return ReadCtlSlot(0, index);
}

void Qwen38GraphEngine::WriteCtl(int first, std::span<const int64_t> values) {
  WriteCtlSlot(0, first, values);
}

int64_t Qwen38GraphEngine::ReadCtlSlot(int slot, int index) {
  plane_.Check(plane_.memcpy_d2h(stage_host_, ctl_slot(slot) + 8 * index, 8, stream_), "read ctl");
  SyncStream();
  return stage_host_[0];
}

void Qwen38GraphEngine::WriteCtlSlot(int slot, int first, std::span<const int64_t> values) {
  std::memcpy(stage_host_ + 4, values.data(), values.size() * 8);
  plane_.Check(plane_.memcpy_h2d(ctl_slot(slot) + 8 * first, stage_host_ + 4, values.size() * 8, stream_), "write ctl");
  SyncStream();
}

void Qwen38GraphEngine::CheckDeviceStatus(const char* where, const Direction* dir) {
  std::ostringstream message;
  message << "qwen38_graph: device validation failed during " << where;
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
size_t EffectiveQwen38PrefillChunkTokens(const Config::Model::Qwen38Graph& q) {
  constexpr int kStepChunk = 2048;   // prompt tokens per Engine step through the decode graphs
  constexpr int kDenseChunk = 8192;  // prompt tokens per call of the dense prefill session
  if (q.prefill.chunk > 0) return static_cast<size_t>(q.prefill.chunk);
  return static_cast<size_t>(q.prefill.enabled ? kDenseChunk : kStepChunk);
}

void ValidateQwen38PrefillChunkShape(const Config::Model::Qwen38Graph& q) {
  if (q.prefill.chunk < 0)
    throw std::runtime_error("model.qwen38_graph.prefill.chunk must not be negative (0 selects the default)");
  if (!q.prefill.enabled && (EffectiveQwen38PrefillChunkTokens(q) % 2) != 0) {
    throw std::runtime_error(
        "model.qwen38_graph.prefill.chunk must be even when the prompt is ingested by the decode graphs "
        "(prefill.enabled is false)");
  }
}

void ValidateQwen38PrefillChunk(const Config::Model::Qwen38Graph& q) {
  ValidateQwen38PrefillChunkShape(q);
  if (q.prefill.enabled && EffectiveQwen38PrefillChunkTokens(q) > static_cast<size_t>(std::max(q.kv_capacity, 0)))
    throw std::runtime_error("model.qwen38_graph.prefill.chunk must be in [1, kv_capacity]");
}

size_t Qwen38GraphEngine::PrefillChunkTokens() const {
  return fast_ ? static_cast<size_t>(fast_->chunk) : EffectiveQwen38PrefillChunkTokens(model_.config_->model.qwen38_graph);
}

void ValidateQwen38PromptTokens(std::span<const int32_t> tokens, int vocab_size) {
  for (size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || tokens[i] >= vocab_size) {
      throw std::invalid_argument("qwen38_graph: prompt token " + std::to_string(i) + " has id " +
                                  std::to_string(tokens[i]) + ", outside [0, " + std::to_string(vocab_size) +
                                  ") (model.vocab_size)");
    }
  }
}

// ctl[3] = mute: the fold graph runs without its decode bookkeeping while it ingests prompt rows.
void Qwen38GraphEngine::MutedPrefill(bool muted) {
  MutedPrefillSlot(0, muted);
}

void Qwen38GraphEngine::MutedPrefillSlot(int slot, bool muted) {
  if (!fold_) return;
  const int64_t value = muted ? 1 : 0;
  WriteCtlSlot(slot, 3, {&value, 1});
}

void Qwen38GraphEngine::MuteSlot(int slot) {
  if (!fold_ || slot < 0 || slot >= max_batch_) return;
  const int64_t state[4] = {0, 0, 0, 1};
  WriteCtlSlot(slot, 0, std::span<const int64_t>(state, 4));
  ResetSlotIndexLengths(slot);
}

// A muted slot holds no tokens, so the lengths of its indexer buffers are zero in both banks. The replay kernels keep at least
// one transition (qwen38_plane_replay_state_updates rejects a kept count of zero), so the lengths are cleared here instead.
void Qwen38GraphEngine::ResetSlotIndexLengths(int slot) {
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

void Qwen38GraphEngine::PrefillChunk(std::span<const int32_t> tokens) {
  // Before any device copy or state change: a rejected chunk leaves the engine as it was.
  ValidateQwen38PromptTokens(tokens, vocab_);
  if (fast_)
    FastAppend(tokens);
  else
    StepPrefill(tokens);
  if (suffix_lookup_mode_ > 0) {
    suffix_drafter_.AppendSpan(tokens);
  }
}

void Qwen38GraphEngine::PrefillChunkSlot(size_t slot_idx, std::span<const int32_t> tokens) {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen38_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    PrefillChunk(tokens);
    return;
  }
  if (!fast_ || !fast_->unified) {
    throw std::runtime_error("qwen38_graph: multi-slot prefill requires unified fast prefill");
  }
  // Like PrefillChunk, reject an id outside the vocabulary before any device copy or change of the slot's state.
  ValidateQwen38PromptTokens(tokens, vocab_);
  FastAppendSlot(static_cast<int>(slot_idx), tokens);
}

int32_t Qwen38GraphEngine::PendingTokenSlot(size_t slot_idx) const {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen38_graph: slot index out of range");
  }
  return (max_batch_ == 1 && slot_idx == 0) ? pending_ : slot_pending_[slot_idx];
}

void Qwen38GraphEngine::StepPrefill(std::span<const int32_t> tokens) {
  if (decode_started_) throw std::logic_error("qwen38_graph: PrefillChunk after decoding started");
  const size_t n = tokens.size();
  if (n == 0) throw std::logic_error("qwen38_graph: empty prefill chunk");
  const int R = fold_ ? verify_rows_ : 2;
  ledger_.RequireRoom(n, "the prompt", static_cast<size_t>(R + 1));
  MutedPrefill(true);
  const size_t base = ledger_.Length();
  const Qwen38PromptRunHints prompt_run{run_hints_.ExpectedPrefillTokens(), 0};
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
void Qwen38GraphEngine::RunHeadOnce(HeadSession& head, int rows) {
  (void)rows;
  Direction& d = head.dirs[head_turn_ % 2];
  RunSession(*head.session, d.run_options.get(), *d.binding);
}

void Qwen38GraphEngine::EnqueueHead(int rows, const uint8_t* hidden_src) {
  HeadSession& head = head_[rows - 1];
  if (head_length_ + rows > capacity_) throw std::runtime_error("qwen38_graph: head cache capacity exceeded");
  plane_.head_prep(stream_, ctl_.data(), rows, head_length_, hidden_width_, hidden_src, head.hidden, head.tokens,
                   head.positions, head.committed);
  RunHeadOnce(head, rows);
  plane_.head_post(stream_, head.next_token, ctl_.data());
  plane_.or_status(stream_, head.status, static_cast<int>(head.status_count), ctl_.data());
  head_length_ += rows;
  head_turn_ += 1;
}

void Qwen38GraphEngine::HeadPrefill() {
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
void Qwen38GraphEngine::BuildHeadR2() {
  HeadR2Session& h = head_r2_;
  h.session = model_.session_head_r2_.get();
  h.info.Add(*h.session);
  ValidateQwen38CacheShapes(CacheInputsOf(h.info, "past_key_values.", false), capacity_, "head_r2");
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
        throw std::runtime_error("qwen38_graph: unsupported head_r2 input " + name);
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
        throw std::runtime_error("qwen38_graph: unsupported head_r2 output " + name);
      }
      d.binding->BindOutput(name.c_str(), *t->value);
    }
    d.run_options = OrtRunOptions::Create();
    const int id = Qwen38GraphAnnotationId(Qwen38GraphRun::kHeadR2, 2, k);
    d.run_options->AddConfigEntry("gpu_graph_id", std::to_string(id).c_str());
    d.run_options->AddConfigEntry("disable_synchronize_execution_providers", "1");
  }
  SyncStream();
}

// One standalone head call at the current ring phase: rows (tokens[i], hidden_i) at positions[i], head cache length
// head_length_; commits `commit_rows` (1 or 2) rows and rotates the ring.
void Qwen38GraphEngine::CallHeadR2(const int64_t tokens[2], const int64_t positions[2], const uint8_t* hidden0,
                                   const uint8_t* hidden1, int commit_rows) {
  HeadR2Session& h = head_r2_;
  if (head_length_ + 2 > capacity_) throw std::runtime_error("qwen38_graph: head cache capacity exceeded");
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
void Qwen38GraphEngine::HeadPrefillFold() {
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
void Qwen38GraphEngine::FoldFirstDraft() {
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
void Qwen38GraphEngine::ForceRejectDraft() {
  SyncStream();
  constexpr int kDraftCtlSlots[7] = {2, 8, 9, 10, 11, 12, 13};
  for (int d = 0; d < verify_rows_ - 1 && d < 7; ++d) {
    const int slot = kDraftCtlSlots[d];
    const int64_t forced = (ReadCtl(slot) + 1) % vocab_;
    WriteCtl(slot, {&forced, 1});
  }
}

void Qwen38GraphEngine::EnqueueFold() {
  if (force_reject_) ForceRejectDraft();
  ledger_.RequireRoom(verify_rows_, "the next verify step");
  const RowInputs& in = inputs_[verify_rows_ - 1];
  plane_.Check(plane_.prep(stream_, params_dev_.data(), ctl_.data(), ctl_.data() + 8, -verify_rows_,
                           ctx_commit_.data(), ctx_a_.data(), in.input_ids, in.position_ids, in.committed, past_pos_,
                           in.ple, ctl_.data()),
               "prepare the fold rows");
  if (in.inputs_embeds) {
    plane_.EmbedRows(stream_, model_.EmbeddingTable(), in.input_ids, in.inputs_embeds, verify_rows_);
  }
  RunTarget(verify_rows_, ledger_.Bank());
  Direction& d = dirs_[verify_rows_ - 1][ledger_.Bank()];
  last_hidden_ptr_ = d.hidden;
  slot_inflight_dirs_[0] = &d;
  ++seq_;
  inflight_ = true;
}

void Qwen38GraphEngine::CheckDecodeStatus() {
  // ctl[5] of a slot ORs the validation status of every call of its decode: the target's (fold: the whole fused cycle) and,
  // outside the fold stack, the standalone head's, which the cycle record's status does not carry. Every slot has its own
  // word, so every slot that started a decode is read, not only slot 0. The stream is idle once ReadCtlSlot returns, so
  // this also holds after Drain() while the last cycle's record (inflight_) is unconsumed.
  std::array<bool, kMaxBatch> started{};
  for (int s = 0; s < max_batch_; ++s) {
    started[static_cast<size_t>(s)] = s == 0 ? decode_started_ : slot_decode_started_[s];
  }
  CheckQwen38DecodeStatus(std::span<const bool>{started.data(), static_cast<size_t>(max_batch_)},
                          [this](size_t slot) { return ReadCtlSlot(static_cast<int>(slot), 5); });
}

// ---- decode -----------------------------------------------------------------------------------
void Qwen38GraphEngine::EnqueueVerify() {
  ledger_.RequireRoom(2, "the next verify step");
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

void Qwen38GraphEngine::EnqueueStep() {
  ledger_.RequireRoom(1, "the next step");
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

void Qwen38GraphEngine::Draft(const uint8_t* features, size_t rows, size_t position,
                              int32_t anchor, bool propose) {
  DraftSlot(0, features, rows, position, anchor, propose);
}

void Qwen38GraphEngine::DraftSlot(int slot, const uint8_t* features, size_t rows, size_t position,
                                  int32_t anchor, bool propose) {
  if (!features || rows == 0) throw std::runtime_error("DFlash experiment requires committed feature rows");
  if (!plane_.dflash_select) SyncStream();
  const int64_t shape[2] = {int64_t(rows), int64_t(kDflashWidth)};
  Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auxiliary.ort_tensor_ = OrtValue::CreateTensor(*memory_info_, const_cast<uint8_t*>(features),
                                                 rows * kDflashWidth * 2, std::span<const int64_t>(shape, 2),
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  Dflash2Drafter::Feed feed{};
  feed.request = const_cast<Request*>(SlotRequestKey(slot));
  feed.aux_row_count = rows;
  feed.first_position = position;
  feed.anchor_token = anchor;
  feed.draft_eligible = true;
  feed.wants_drafts = propose;
  std::vector<std::vector<int32_t>> drafts;
  if (!dflash_->Propose(auxiliary, {&feed, 1}, drafts, nullptr, nullptr, plane_.dflash_select != nullptr))
    throw std::runtime_error("DFlash experiment could not ingest the committed target features");
  if (propose) {
    slot_draft_shared_[slot] = false;
    if (plane_.dflash_select) {
      plane_.Check(plane_.dflash_select(stream_, dflash_->CandidateIds().GetRawData(),
                                        dflash_->Scores().GetRawData(), ctl_slot(slot),
                                        verify_rows_ - 1, model_.config_->model.dflash2.selector_top_k),
                   "select DFlash drafts on device");
      return;
    }
    if (drafts.size() != 1 || drafts[0].size() != size_t(verify_rows_ - 1))
      throw std::runtime_error("DFlash experiment returned an incomplete proposal");
    constexpr int slots[7] = {2, 8, 9, 10, 11, 12, 13};
    for (size_t i = 0; i < drafts[0].size(); ++i) {
      const int64_t d = drafts[0][i];
      WriteCtlSlot(slot, slots[i], {&d, 1});
    }
  }
}

void Qwen38GraphEngine::BeginDecode(bool run_cycle) {
  if (decode_started_) throw std::logic_error("qwen38_graph: decoding already started");
  if (ledger_.Length() == 0) throw std::logic_error("qwen38_graph: BeginDecode before the prompt was ingested");
  decode_started_ = true;
  run_hints_.ExpectPrefillTokens(0);
  if (dflash_) {
    if (!run_cycle) return;
    FastHandoff();
    const int64_t state[2] = {pending_, static_cast<int64_t>(ledger_.Length())};
    WriteCtl(0, std::span<const int64_t>(state, 2));
    const auto last_chunk = slot_dflash_prompt_[0].TakeSavedChunk();
    if (!last_chunk) throw std::runtime_error("DFlash experiment lacks prompt features");
    Draft(d_dflash_prompt_.data(), last_chunk->rows, last_chunk->position, pending_, true);
    EnqueueFold();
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

Qwen38CycleRecord Qwen38GraphEngine::WaitCycle() {
  if (!inflight_) throw std::logic_error("qwen38_graph: no cycle in flight");
  slot_seq_[0] = seq_;
  Qwen38CycleRecord result = WaitCycleSlot(0);
  inflight_ = false;
  return result;
}

Qwen38CycleRecord Qwen38GraphEngine::WaitCycleSlot(int slot_idx) {
  const uint64_t expected_seq = slot_seq_[slot_idx];
  const size_t ring_offset = ((expected_seq - 1) % kRing) * 8;
  volatile const int64_t* record = result_ring_slot(slot_idx) + ring_offset;
  const auto start = Clock::now();
  uint32_t spins = 0;
  while (record[0] != static_cast<int64_t>(expected_seq)) {
#if defined(_MSC_VER) && defined(_M_X64)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
    if (((++spins) & (kStatusRingSpinCheck - 1)) == 0) {
      if (SecondsSince(start) > 1.0) {
        if (const int64_t bits = ReadCtlSlot(slot_idx, 5); bits != 0) {
          throw std::runtime_error("qwen38_graph: device error bits " + std::to_string(bits) +
                                   " while waiting for the cycle record (slot " + std::to_string(slot_idx) + ")");
        }
      }
      if (SecondsSince(start) > 180.0) throw std::runtime_error("qwen38_graph: timeout waiting for the cycle record");
      std::this_thread::yield();
    }
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  Qwen38CycleRecord result;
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
  result.draft_forward_count = dflash_ ? 1 : result.proposed_count;
  result.draft_forward_shared = dflash_ && slot_draft_shared_[slot_idx];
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
  return result;
}

void Qwen38GraphEngine::BeginDecodeSlot(size_t slot_idx, bool want_more) {
  if (slot_idx >= static_cast<size_t>(max_batch_)) {
    throw std::out_of_range("qwen38_graph: slot index out of range");
  }
  if (max_batch_ == 1 && slot_idx == 0) {
    BeginDecode(want_more);
    return;
  }
  const int s = static_cast<int>(slot_idx);
  if (slot_decode_started_[s]) throw std::logic_error("qwen38_graph: slot decoding already started");
  if (slot_ledgers_[s].Length() == 0) throw std::logic_error("qwen38_graph: BeginDecodeSlot before prompt was ingested");
  slot_decode_started_[s] = true;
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
  WriteCtlSlot(s, 0, std::span<const int64_t>(state, 4));
  if (dflash_) {
    const auto last_chunk = slot_dflash_prompt_[s].TakeSavedChunk();
    if (!last_chunk) throw std::runtime_error("DFlash experiment lacks slot prompt features");
    DraftSlot(s, d_dflash_prompt_slot(s), last_chunk->rows, last_chunk->position, slot_pending_[s], true);
  }
}

void Qwen38GraphEngine::DraftDeferredSlots(std::span<const size_t> active_slots) {
  if (!dflash_) return;
  for (const size_t slot_idx : active_slots) {
    const int s = static_cast<int>(slot_idx);
    if (slot_deferred_aux_rows_[s] > 0) {
      DraftSlot(s, d_dflash_step_aux_slot(s), slot_deferred_aux_rows_[s], slot_deferred_aux_pos_[s], slot_pending_[s], true);
      slot_deferred_aux_rows_[s] = 0;
    }
  }
}

void Qwen38GraphEngine::EnqueueBatchDecode(std::span<const size_t> active_slots) {
  if (active_slots.empty()) return;
  if (max_batch_ == 1 && active_slots.size() == 1 && active_slots[0] == 0) {
    EnqueueFold();
    return;
  }
  std::array<bool, kMaxBatch> active{};
  for (const size_t s : active_slots) {
    if (s >= static_cast<size_t>(max_batch_) || active[s]) {
      throw std::invalid_argument("qwen38_graph: invalid or duplicate active decode slot");
    }
    active[s] = true;
    slot_ledgers_[s].RequireRoom(verify_rows_, "the next verify step");
  }
  DraftDeferredSlots(active_slots);
  for (int first = 0; first < max_batch_;) {
    if (!active[first]) {
      ++first;
      continue;
    }
    int end = first + 1;
    while (end < max_batch_ && active[end]) ++end;
    const int batch = end - first;
    PrepBatch(batch, first);
    Direction& d = BatchDirection(first, batch, bank_phase_);
    RunTarget(d, nullptr, Qwen38FirstSlots(static_cast<size_t>(batch)) << first);
    last_hidden_ptr_ = d.hidden;
    for (int s = first; s < end; ++s) {
      slot_inflight_dirs_[s] = &d;
      slot_target_group_[s] = static_cast<size_t>(first);
    }
    first = end;
  }
  for (const size_t s : active_slots) {
    ++slot_seq_[s];
    if (s == 0) seq_ = slot_seq_[0];
  }
  inflight_ = true;
}

void Qwen38GraphEngine::WaitBatchDecode(std::span<const size_t> active_slots,
                                        std::span<Qwen38CycleRecord> records) {
  if (!inflight_) throw std::logic_error("qwen38_graph: no batch cycle in flight");
  if (records.size() < active_slots.size()) {
    throw std::invalid_argument("qwen38_graph: insufficient record buffer for WaitBatchDecode");
  }
  for (size_t i = 0; i < active_slots.size(); ++i) {
    records[i] = WaitCycleSlot(static_cast<int>(active_slots[i]));
  }
  inflight_ = false;
}

void Qwen38GraphEngine::AdvanceBatchDecode(std::span<const size_t> active_slots,
                                           std::span<const Qwen38CycleRecord> records,
                                           std::span<const uint8_t> want_more,
                                           bool defer_next_cycle) {
  if (max_batch_ == 1 && !defer_next_cycle && active_slots.size() == 1 && active_slots[0] == 0) {
    Advance(records[0], want_more[0] != 0);
    return;
  }
  const int prev_bank = bank_phase_;
  std::vector<size_t> next_active_slots;
  std::vector<size_t> next_active_indices;
  next_active_slots.reserve(active_slots.size());
  next_active_indices.reserve(active_slots.size());

  for (size_t i = 0; i < active_slots.size(); ++i) {
    const int s = static_cast<int>(active_slots[i]);
    const size_t step = records[i].TokenCount();
    if (compact_state_updates_ && step < static_cast<size_t>(verify_rows_)) {
      ReplayStateUpdatesSlot(prev_bank, s, step);
    }
    slot_ledgers_[s].Advance(step);
    slot_ledgers_[s].CheckDeviceLength(records[i].new_length);
    slot_pending_[s] = static_cast<int32_t>(records[i].new_pending);
    if (s == 0) {
      ledger_ = slot_ledgers_[0];
      pending_ = slot_pending_[0];
    }
    if (want_more[i] != 0) {
      next_active_slots.push_back(active_slots[i]);
      next_active_indices.push_back(i);
    } else {
      MuteSlot(s);
    }
  }
  bank_phase_ = (bank_phase_ + 1) % num_banks_;
  if (next_active_slots.empty()) {
    return;
  }
  if (defer_next_cycle) {
    if (dflash_) {
      for (const size_t idx : next_active_indices) {
        const int s = static_cast<int>(active_slots[idx]);
        const size_t step = records[idx].TokenCount();
        slot_deferred_aux_rows_[s] = step;
        slot_deferred_aux_pos_[s] = slot_ledgers_[s].Length() - step;
      }
      SyncStream();
    }
    return;
  }
  if (dflash_) {
    if (!plane_.dflash_select) SyncStream();
    const size_t total_aux_rows = static_cast<size_t>(max_batch_ * verify_rows_);
    const int64_t aux_shape[2] = {static_cast<int64_t>(total_aux_rows), static_cast<int64_t>(kDflashWidth)};
    Tensor auxiliary(model_.p_device_, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    auxiliary.ort_tensor_ = OrtValue::CreateTensor(
        *memory_info_, d_dflash_step_aux_.data(), total_aux_rows * kDflashWidth * 2,
        std::span<const int64_t>(aux_shape, 2), ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
    std::vector<Dflash2Drafter::Feed> feeds;
    feeds.reserve(next_active_indices.size());
    for (const size_t idx : next_active_indices) {
      const int s = static_cast<int>(active_slots[idx]);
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
    }
    std::vector<std::vector<int32_t>> drafts;
    if (!dflash_->Propose(auxiliary, feeds, drafts, nullptr, nullptr, plane_.dflash_select != nullptr)) {
      throw std::runtime_error("DFlash experiment could not ingest batched target features");
    }
    const int num_spec = verify_rows_ - 1;
    const int top_k = model_.config_->model.dflash2.selector_top_k;
    for (size_t f_idx = 0; f_idx < next_active_slots.size(); ++f_idx) {
      const int s = static_cast<int>(next_active_slots[f_idx]);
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

void Qwen38GraphEngine::Advance(const Qwen38CycleRecord& record, bool want_more) {
  const int prev_bank = ledger_.Bank();
  const size_t step = record.TokenCount();
  if (compact_state_updates_ && step < static_cast<size_t>(verify_rows_)) {
    ReplayStateUpdates(prev_bank, step);
  }
  ledger_.Advance(step);
  ledger_.CheckDeviceLength(record.new_length);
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
  if (dflash_) {
    pending_ = static_cast<int32_t>(record.new_pending);
    Draft(slot_inflight_dirs_[0]->auxiliary, step, ledger_.Length() - step, pending_, true);
    EnqueueFold();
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

void Qwen38GraphEngine::Warmup() {
  // Touch every (rows, phase) and head direction for first-use costs and capture. Later offloaded warmups stay eager.
  // The Runs of the warmup carry ep.cuda.qmoe_in_warmup (and ORT_QMOE_IN_WARMUP) and, from here on, every Run of the
  // engine asks for deterministic MoE tactics: the engine keeps that state and publishes it around each Run only
  // (qwen38_ort_env.h), also when this throws.
  const WarmupFlag warmup_flag{run_hints_};
  // The device embedding gather does not bound-check, so every dummy id must stay inside the vocabulary.
  const auto warm_token = [this](int64_t id) { return static_cast<int32_t>(id % std::max(vocab_, 1)); };
  const int R = fold_ ? verify_rows_ : 2;
  const int max_prompt = capacity_ - Qwen38DecodeDevice::kReservedTail - (R + 1);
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
  const int runs_per_phase = Qwen38WarmupRuns(target_captures_graph);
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
    const auto& q = model_.config_->model.qwen38_graph;
    const bool head_captures_graph =
        Qwen38HeadR2CapturesGraph(model_.config_->model.decoder.session_options, q.fold.head_r2.session_options);
    const int runs_per_head_phase = Qwen38WarmupRuns(head_captures_graph);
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
      for (int length : model_.config_->model.qwen38_graph.prefill.warmup_lengths) {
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
  const size_t max_usable = static_cast<size_t>(capacity_ - Qwen38DecodeDevice::kReservedTail);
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
Config::SessionOptions ResolveQwen38AuxiliarySessionOptions(const Config::SessionOptions& parent,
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

bool Qwen38HeadR2CapturesGraph(const Config::SessionOptions& decoder,
                               const std::optional<Config::SessionOptions>& head_r2) {
  return IsGraphCaptureEnabled(ResolveQwen38AuxiliarySessionOptions(decoder, head_r2, /*inherit=*/true));
}

Qwen38EmbeddingFormat RequireQwen38PackageSupportedByPlane(const Qwen38Plane& plane, const Config& config,
                                                           const std::filesystem::path& model_folder) {
  // EnqueueFold prepares the rows of a verify step with one negative-pos_add call; a library without the batch would prepare
  // the first row and leave the others stale, so a package with the fold stack needs the capability.
  if (config.model.qwen38_graph.fold.enabled) {
    plane.RequireCapabilities(QWEN38_PLANE_CAP_NEGATIVE_POS_ADD_BATCH,
                              "the folded MTP verify path (model.qwen38_graph.fold)");
  }
  // The batched prep entry point (qwen38_plane_prep_batched) prepares the rows of every slot of a step with explicit row and
  // batch arguments and the n-gram contexts of slot s at word s * QWEN38_PLANE_CTX_WORDS_PER_SLOT (ctx_slot_stride), which
  // is where SpeculativePrefixCommit reads them; only the packages that run several slots need it.
  if (ResolveQwen38MaxBatchSize(config) > 1) {
    plane.RequireCapabilities(QWEN38_PLANE_CAP_BATCHED_PREP | QWEN38_PLANE_CAP_CTX_SLOT_STRIDE,
                              "several request slots (model.qwen38_graph.max_batch_size > 1)");
  }
  const std::filesystem::path ple_table_path = model_folder / config.model.qwen38_graph.ple_table;
  RequireQwen38PleTableSupported(plane, ParseQwen38PleDescription(ple_table_path), ple_table_path);
  if (config.model.embedding.filename.empty()) return Qwen38EmbeddingFormat::kNone;
  const std::filesystem::path embed_data_path = model_folder / (config.model.embedding.filename + ".data");
  std::error_code size_error;
  const auto embed_file_bytes = std::filesystem::file_size(embed_data_path, size_error);
  if (size_error) return Qwen38EmbeddingFormat::kNone;
  return SelectQwen38EmbeddingFormat(plane, embed_data_path, static_cast<size_t>(embed_file_bytes),
                                     config.model.vocab_size, config.model.decoder.hidden_size);
}

namespace {

// A byte count the way the runtime reads one: decimal digits only (no sign, white space or trailing text), not empty,
// and within 64 bits. std::stoull skips leading white space, takes a sign and ignores whatever follows the digits.
std::optional<uint64_t> ParseQwen38ByteCount(const std::string& text) {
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

Qwen38MoeOffloadSettings ParseQwen38MoeOffloadSettings(const std::vector<Config::NamedString>& config_entries) {
  // The session options keep the last value of a key that is configured more than once (overlays append entries),
  // so that is the value that counts here as well.
  const auto last_value = [&config_entries](const char* key) -> const std::string* {
    const auto entry = std::find_if(config_entries.rbegin(), config_entries.rend(),
                                    [key](const Config::NamedString& candidate) { return candidate.first == key; });
    return entry == config_entries.rend() ? nullptr : &entry->second;
  };

  Qwen38MoeOffloadSettings settings;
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
    const std::optional<uint64_t> bytes = ParseQwen38ByteCount(*expert_bytes);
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
    const std::optional<uint64_t> bytes = ParseQwen38ByteCount(*reserve_bytes);
    settings.has_reserve_device_bytes = bytes.has_value();
    settings.malformed_reserve_device_bytes = !bytes.has_value();
    if (bytes.has_value()) settings.reserve_device_bytes = *bytes;
  }

  return settings;
}

std::unique_ptr<OrtRunOptions> CreateQwen38OffloadWarmupRunOptions(const Qwen38MoeOffloadSettings& settings) {
  if (!settings.enabled) return nullptr;
  auto options = OrtRunOptions::Create();
  options->AddConfigEntry("gpu_graph_id", "-1");
  options->AddConfigEntry("disable_synchronize_execution_providers", "1");
  options->AddConfigEntry(Qwen38OrtRunEntry::kInWarmup, "1");
  return options;
}

OrtRunOptions* SelectQwen38TargetRunOptions(const Qwen38OrtRunHints& hints, OrtRunOptions* direction_options,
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

std::optional<Qwen38ContextTier> Qwen38ContextTierForTarget(const std::string& target_filename) {
  // The tier is a "_<n>k" component of the file stem (model_128k.onnx); "model_32k" must not match "2k".
  const std::string stem = std::filesystem::path(target_filename).stem().string();
  for (size_t begin = 0; begin <= stem.size();) {
    size_t end = stem.find('_', begin);
    if (end == std::string::npos) end = stem.size();
    const std::string_view part = std::string_view(stem).substr(begin, end - begin);
    if (part == "256k") return Qwen38ContextTier{"256k", 262152};
    if (part == "128k") return Qwen38ContextTier{"128k", 133128};
    if (part == "64k") return Qwen38ContextTier{"64k", 65800};
    if (part == "32k") return Qwen38ContextTier{"32k", 33032};
    if (part == "16k") return Qwen38ContextTier{"16k", 16648};
    if (part == "8k") return Qwen38ContextTier{"8k", 8456};
    if (part == "2k") return Qwen38ContextTier{"2k", 2312};
    begin = end + 1;
  }
  return std::nullopt;
}

Qwen38TargetBudget ResolveQwen38TargetBudget(
    const std::string& target_filename, bool explicit_context_env, const std::string& context_request,
    int configured_kv_capacity, const std::optional<std::vector<Qwen38CacheInput>>& target_cache_inputs) {
  auto context_tier = Qwen38ContextTierForTarget(target_filename);
  const int64_t static_positions =
      target_cache_inputs.has_value() ? ResolveQwen38GraphKvCapacity(*target_cache_inputs) : 0;
  const bool symbolic_kv =
      target_cache_inputs.has_value() && HasQwen38SymbolicKvCapacity(*target_cache_inputs);
  if (!context_tier && explicit_context_env && symbolic_kv) {
    context_tier = Qwen38ContextTierForTarget("model_" + NormalizeQwen38ContextTier(context_request) + ".onnx");
  }
  int budget_kv_capacity = configured_kv_capacity;
  if (context_tier) {
    budget_kv_capacity = context_tier->kv_capacity;
  } else if (static_positions > 0) {
    budget_kv_capacity = static_cast<int>(std::min<int64_t>(static_positions, std::numeric_limits<int>::max()));
  }
  return Qwen38TargetBudget{context_tier, budget_kv_capacity};
}

std::string SelectQwen38TierHeadR2Filename(const std::string& head_r2_filename,
                                           const std::optional<Qwen38ContextTier>& target_tier,
                                           const std::function<bool(const std::string&)>& exists) {
  if (target_tier && target_tier->name == "64k" && head_r2_filename == "mtp.onnx" && exists("mtp_64k.onnx")) {
    return "mtp_64k.onnx";
  }
  return head_r2_filename;
}

std::vector<Config::NamedString> Qwen38MoeOffloadSessionEntries(const Qwen38MoeOffloadSettings& settings,
                                                                const std::filesystem::path& model_root, int kv_capacity,
                                                                bool adaptive_context_budget, size_t request_slots) {
  constexpr int64_t kReferenceKvCapacity = 33032;  // the 32K-context target graph, with one request slot
  // Fixed-layout estimate for the Flash-Next NVFP4 package, not a measurement of the selected graph. Its cache inputs take
  // 13,832 bytes per position: 12 attention layers x K and V x 2 heads x 256 channels at one byte, an int64 position id,
  // and per layer one 128-float index-key row for every 4 positions. Charge 16 KiB including margin.
  constexpr int64_t kKvBytesPerToken = 16384;
  constexpr uint64_t kMinDeviceExpertBytes = 1000000000ULL;
  constexpr uint64_t kMinReserveDeviceBytes = 2147483648ULL;

  std::vector<Config::NamedString> entries;
  if (!settings.enabled) return entries;
  if (!settings.has_source_root) entries.emplace_back("session.moe.offload.source_root", model_root.string());

  // A malformed budget gets no entry, adapted or not: it stays as configured and the runtime rejects it by name.
  // Every slot holds kv_capacity positions: at most 2^31 x 8 x 16384 = 2^48 bytes, which fits an int64.
  const int64_t slots = static_cast<int64_t>(
      std::clamp<size_t>(request_slots, 1, static_cast<size_t>(Config::Model::Qwen38Graph::kMaxBatchSize)));
  const int64_t delta_kv_bytes = (slots * kv_capacity - kReferenceKvCapacity) * kKvBytesPerToken;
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

std::string SelectQwen38OffloadTargetGraph(const std::string& target_filename, const Qwen38MoeOffloadSettings& offload,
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

// Validates the qwen38_flash_graph configuration and checks the package's PLE and embedding formats against the plane
// library before Model::Model runs EnsureDeviceOrtInit or AddSharedInitializers.
std::unique_ptr<Config> PreflightQwen38GraphModelConfig(std::unique_ptr<Config> config) {
  if (!config) return config;
  const auto& q = config->model.qwen38_graph;
  if (!q.IsConfigured() || q.ple_table.empty())
    throw std::runtime_error(
        "qwen38_flash_graph requires model.qwen38_graph.ple_table and one of "
        "model.qwen38_graph.{head.filename_s1,fold.head_r2.filename,fold.enabled}");
  if (q.fold.enabled) {
    if (!q.mtp.enabled) throw std::runtime_error("model.qwen38_graph.fold requires model.qwen38_graph.mtp.enabled");
    if (q.fold.head_r2.filename.empty() && config->model.dflash2.filename.empty())
      throw std::runtime_error("model.qwen38_graph.fold.head_r2.filename is required");
  } else if (q.mtp.enabled && q.head.filename_s2.empty()) {
    throw std::runtime_error("model.qwen38_graph.head.filename_s2 is required when MTP is enabled");
  }
  if (q.prefill.enabled && !q.fold.enabled)
    throw std::runtime_error("model.qwen38_graph.prefill requires fold.enabled");
  const bool separate_prefill_sessions = Qwen38HasSeparatePrefillSessions(*config);
  if (separate_prefill_sessions && (q.prefill.head_kv.filename.empty() || q.prefill.constants.empty()))
    throw std::runtime_error(
        "model.qwen38_graph.prefill with a separate dense graph requires prefill.{head_kv.filename,constants}");
  ValidateQwen38PrefillChunk(q);
  if (!config->model.dflash2.filename.empty() && config->model.dflash2.is_dspark)
    throw std::runtime_error("qwen38_flash_graph does not support model.dspark");
  if (q.kv_capacity <= Qwen38DecodeDevice::kReservedTail)
    throw std::runtime_error("model.qwen38_graph.kv_capacity must exceed " +
                             std::to_string(Qwen38DecodeDevice::kReservedTail));

  const std::filesystem::path root =
      std::filesystem::weakly_canonical(std::filesystem::path{config->config_path.string()});
  const std::filesystem::path plane_path =
      ResolveQwen38PlaneLibraryPath(root, q.plane_library, kQwen38WindowsHost);
  std::string pipe_spec = GetEnv("ORT_QWEN38_PIPELINE_DEVICES");
  if (pipe_spec.empty()) pipe_spec = q.pipeline_devices;
  if (!plane_path.empty() || !pipe_spec.empty()) {
    Qwen38Plane plane{plane_path};
    if (!plane_path.empty()) {
      (void)RequireQwen38PackageSupportedByPlane(plane, *config, root);
    }
    if (!pipe_spec.empty()) {
      // Check syntax / single-GPU opt-out first ("off", "none", "single" -> nullopt without requiring multi-GPU plane).
      const auto syntax_pair = ResolveQwen38PipelineDevices(pipe_spec, {});
      if (syntax_pair.has_value() || pipe_spec == "auto" || pipe_spec == "AUTO") {
        if (!plane.SupportsMultiGpu()) {
          throw std::runtime_error("qwen38_graph: the loaded plane library '" + plane.library_path +
                                   "' lacks multi-GPU exports required by pipeline_devices");
        }
      }
      std::vector<Qwen38GpuDeviceSpec> visible_gpus;
      if (plane.get_device_count && plane.get_device_info) {
        int dev_count = 0;
        if (plane.get_device_count(&dev_count) == 0 && dev_count > 0) {
          for (int d = 0; d < dev_count; ++d) {
            Qwen38GpuDeviceSpec spec{};
            spec.device_id = d;
            size_t fb = 0, tb = 0;
            char name_buf[128]{};
            if (plane.get_device_info(d, &fb, &tb, &spec.sm_count, &spec.clock_khz,
                                      &spec.compute_major, &spec.compute_minor, name_buf, sizeof(name_buf)) == 0) {
              spec.free_vram_bytes = fb;
              spec.total_vram_bytes = tb;
              spec.name = name_buf;
              visible_gpus.push_back(std::move(spec));
            }
          }
        }
      }
      if (const auto pair = ResolveQwen38PipelineDevices(pipe_spec, visible_gpus)) {
        config->model.qwen38_graph.pipeline_devices =
            std::to_string(pair->first) + "," + std::to_string(pair->second);
        // Bind primary p_device_ to Stage 1 GPU (hosts upper layers + lm_head + SpeculativePrefixCommit + dflash2).
        const std::string stage1_str = std::to_string(pair->second);
        auto set_cuda_dev = [&](Config::SessionOptions& sopts) {
          for (auto& po : sopts.provider_options) {
            if (po.name == "cuda" || po.name == "CUDAExecutionProvider") {
              bool found = false;
              for (auto& kv : po.options) {
                if (kv.first == "device_id") {
                  kv.second = stage1_str;
                  found = true;
                }
              }
              if (!found) po.options.emplace_back("device_id", stage1_str);
            }
          }
        };
        set_cuda_dev(config->model.decoder.session_options);
        if (config->model.dflash2.session_options) set_cuda_dev(*config->model.dflash2.session_options);
      }
    }
  }
  return config;
}

}  // namespace

size_t ResolveQwen38DflashReservedBlocks(const Config& config, size_t block_size, size_t max_batch) {
  if (config.model.dflash2.filename.empty()) return 0;
  if (block_size == 0) {
    throw std::runtime_error("engine.dynamic_batching.block_size must be positive.");
  }
  Config dflash_cfg = config;
  auto& dflash = dflash_cfg.model.dflash2;
  if (dflash.num_hidden_layers <= 0) dflash.num_hidden_layers = 5;
  if (dflash.num_key_value_heads <= 0) dflash.num_key_value_heads = 8;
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
      config.model.decoder.num_hidden_layers >= kQwen38IndexKeyRatio
          ? static_cast<size_t>(config.model.decoder.num_hidden_layers / kQwen38IndexKeyRatio)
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

bool ApplyQwen38DynamicBatchingConfig(Config& config) {
  bool has_dynamic_batching_kv = false;
  if (config.engine.dynamic_batching) {
    const size_t max_batch = ResolveQwen38MaxBatchSize(config);
    const auto& db = *config.engine.dynamic_batching;
    if (db.block_size == 0) {
      throw std::runtime_error("engine.dynamic_batching.block_size must be positive.");
    }
    const size_t block_size = db.block_size;
    if (db.num_blocks.has_value() && *db.num_blocks > 0) {
      const size_t configured_blocks = *db.num_blocks;
      const size_t aux_blocks = ResolveQwen38DflashReservedBlocks(config, block_size, max_batch);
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
          static_cast<size_t>(std::numeric_limits<int>::max() - kQwen38GraphIdMaxRows);
      if (target_blocks_per_slot > kMaxTargetTokens / block_size) {
        throw std::runtime_error(
            "engine.dynamic_batching.num_blocks (" + std::to_string(configured_blocks) +
            ") with block_size (" + std::to_string(block_size) +
            ") exceeds the maximum supported kv_capacity.");
      }
      const size_t target_tokens = target_blocks_per_slot * block_size;
      config.model.qwen38_graph.kv_capacity =
          static_cast<int>(target_tokens + static_cast<size_t>(kQwen38GraphIdMaxRows));
      config.model.context_length = static_cast<int>(target_tokens);
      config.search.max_length = config.model.context_length;
      has_dynamic_batching_kv = true;
    }
    if (config.search.chunk_size.has_value() && *config.search.chunk_size > 0) {
      if (*config.search.chunk_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("search.chunk_size exceeds the maximum supported prefill chunk.");
      }
      config.model.qwen38_graph.prefill.chunk = static_cast<int>(*config.search.chunk_size);
    } else if (db.max_scheduled_tokens > 0 &&
               (config.model.qwen38_graph.prefill.chunk == 0 ||
                (config.model.qwen38_graph.prefill.enabled && config.model.qwen38_graph.prefill.chunk > 0 &&
                 db.max_scheduled_tokens <= 2048 &&
                 static_cast<size_t>(config.model.qwen38_graph.prefill.chunk) > db.max_scheduled_tokens))) {
      if (db.max_scheduled_tokens > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "engine.dynamic_batching.max_scheduled_tokens exceeds the maximum supported prefill chunk.");
      }
      config.model.qwen38_graph.prefill.chunk = static_cast<int>(db.max_scheduled_tokens);
    }
    config.search.chunk_size.reset();
    if (max_batch <= 1) {
      config.model.qwen38_graph.resolved_max_batch_size = 1;
      config.model.qwen38_graph.max_batch_size = 1;
      config.search.batch_size = 1;
      config.engine.dynamic_batching.reset();
    }
  } else if (config.search.chunk_size.has_value() && *config.search.chunk_size > 0) {
    if (*config.search.chunk_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("search.chunk_size exceeds the maximum supported prefill chunk.");
    }
    config.model.qwen38_graph.prefill.chunk = static_cast<int>(*config.search.chunk_size);
    config.search.chunk_size.reset();
  }
  if (has_dynamic_batching_kv && config.model.qwen38_graph.prefill.enabled &&
      EffectiveQwen38PrefillChunkTokens(config.model.qwen38_graph) >
          static_cast<size_t>(config.model.qwen38_graph.kv_capacity)) {
    config.model.qwen38_graph.prefill.chunk = config.model.qwen38_graph.kv_capacity;
  }
  ValidateQwen38PrefillChunkShape(config.model.qwen38_graph);
  return has_dynamic_batching_kv;
}

std::shared_ptr<PrefixSnapshotCache> CreateQwen38PrefixSnapshotCache(const Config& config) {
  const auto& batching = config.engine.dynamic_batching;
  if (!IsPrefixCachingRequested(config)) return nullptr;
  const char* disabled = nullptr;
  if (batching->max_snapshots.value_or(1) == 0)
    disabled = "max_snapshots is zero";
  else if (ResolveQwen38MaxBatchSize(config) != 1)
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

Qwen38GraphModel::Qwen38GraphModel(std::unique_ptr<Config> config, OrtEnv& ort_env)
    : Model{PreflightQwen38GraphModelConfig(std::move(config))}, memory_budget_{*this} {
  prefix_snapshot_cache_ = CreateQwen38PrefixSnapshotCache(*config_);
  memory_budget_.Configure(config_->engine.dynamic_batching, prefix_snapshot_cache_);
  // Single-slot normalization clears dynamic_batching, so consume its cache and memory settings first.
  const bool has_dynamic_batching_kv = ApplyQwen38DynamicBatchingConfig(*config_);
  const auto& q = config_->model.qwen38_graph;
  const bool separate_prefill_sessions =
      q.prefill.enabled && !q.prefill.dense.filename.empty() &&
      q.prefill.dense.filename != config_->model.decoder.filename;
  if (!p_device_ || p_device_->GetType() != DeviceType::CUDA)
    throw std::runtime_error("qwen38_flash_graph requires the CUDA execution provider");
  // Several request slots need the fold stack and the unified prefill: refuse the rest here, not at the first decode.
  ValidateQwen38MultiSlotConfig(*config_);

  // Token selection is done by the device loop; the Engine's Search only does bookkeeping (EOS, max length), on the CPU so
  // that committing a token never synchronises the CUDA stream the look-ahead cycle runs on.
  p_device_scoring_ = GetDeviceInterface(DeviceType::CPU);

  const auto start = Clock::now();
  const std::filesystem::path root = std::filesystem::weakly_canonical(std::filesystem::path{config_->config_path.string()});
  // An empty or missing plane_library falls back to the plane built into onnxruntime-genai-cuda; a Windows host resolves
  // the POSIX name of the package to the .dll it ships first.
  plane_ = std::make_unique<Qwen38Plane>(ResolveQwen38PlaneLibraryPath(root, q.plane_library, kQwen38WindowsHost));
  plane_->Check(plane_->set_device(p_device_->GetDeviceId(nullptr)), "cudaSetDevice");

  // An INT8 package needs a plane library that can decode it: refuse it now, before the weights are uploaded and the sessions
  // are created, instead of letting the library read INT8 values as FP8 shards or as a bfloat16 table.
  const Qwen38EmbeddingFormat embed_format = RequireQwen38PackageSupportedByPlane(*plane_, *config_, root);

  // The target graph decides how the slots are batched: choose it now (the MTP-drafts test hook may pick another one), and for
  // several slots read its output names from the model file, so that a target the batched device cannot serve is refused
  // before any weight is uploaded. The check against the session below stays authoritative.
  // The graph is chosen once, and the pre-upload reader below and CreateSession open that same file. ORT_QWEN38_CONTEXT_LENGTH
  // is read once as well: it also decides how the context settings follow the graph.
  const char* context_env = std::getenv("ORT_QWEN38_CONTEXT_LENGTH");
  const char* drafts_env = std::getenv("ORT_QWEN38_MTP_DRAFTS");
  const bool explicit_context_env = context_env != nullptr && *context_env != '\0';
  const std::string context_request =
      explicit_context_env ? std::string{context_env}
                           : (has_dynamic_batching_kv ? std::to_string(config_->model.context_length) : std::string{});
  const auto package_has_file = [&](const std::string& file) {
    if (config_->model_data_spans_.count(file) != 0) return true;
    std::error_code error;
    return !config_->memory_assets_only_ && std::filesystem::is_regular_file(root / file, error);
  };
  const std::string mtp_drafts = drafts_env ? drafts_env : "";
  std::string target_filename = ResolveQwen38TargetGraphFilename(
      config_->model.decoder.filename, context_request, mtp_drafts, package_has_file);
  std::string head_r2_filename = q.fold.head_r2.filename;
  std::string head_s1_filename = q.head.filename_s1;
  std::string head_s2_filename = q.head.filename_s2;
  if (q.fold.enabled && !q.fold.head_r2.filename.empty() && config_->model.dflash2.filename.empty()) {
    head_r2_filename = ResolveQwen38AuxiliaryGraphFilename(q.fold.head_r2.filename, context_request, package_has_file);
  } else if (!q.fold.enabled && q.mtp.enabled) {
    head_s1_filename = ResolveQwen38AuxiliaryGraphFilename(q.head.filename_s1, context_request, package_has_file);
    head_s2_filename = ResolveQwen38AuxiliaryGraphFilename(q.head.filename_s2, context_request, package_has_file);
  }
  const Qwen38MoeOffloadSettings moe_offload =
      ParseQwen38MoeOffloadSettings(config_->model.decoder.session_options.config_entries);
  const size_t request_slots = ResolveQwen38MaxBatchSize(*config_);
  // Expert reads dominate a step when the experts are offloaded: a constrained offload takes the package's S=4 multi-draft
  // graph, which commits more tokens per step, where that graph can run (see SelectQwen38OffloadTargetGraph).
  const std::string resolved_filename = target_filename;
  target_filename = SelectQwen38OffloadTargetGraph(resolved_filename, moe_offload, context_request, mtp_drafts,
                                                   !config_->model.dflash2.filename.empty(), request_slots, package_has_file);
  if (g_log.enabled && target_filename != resolved_filename) {
    Log("qwen38_graph") << "the decoder offloads experts under a budget: target graph " << target_filename << " instead of "
                        << resolved_filename << " (ORT_QWEN38_MTP_DRAFTS=0 keeps " << resolved_filename << ")" << std::endl;
  }
  if (!config_->memory_assets_only_ && config_->model_data_spans_.count(target_filename) == 0) {
    ValidateQwen38TargetModelFile(request_slots, root / target_filename);
    if (q.fold.enabled) {
      target_head_rows_ = ReadQwen38OnnxSpeculativePrefixCommitHeadRows(root / target_filename);
    }
  }

  // Device copy of the initializers several sessions have in common (optional)
  if (!q.prefill.weights_pool.empty()) {
    pool_ = std::make_unique<Qwen38WeightPool>(*plane_, root / q.prefill.weights_pool, root, *p_device_->GetMemoryInfo());
    if (g_log.enabled) Log("qwen38_graph") << "weight pool " << SecondsSince(start) << " s" << std::endl;
    pool_->AddTo(*session_options_, "target");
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
    if (embed_format != Qwen38EmbeddingFormat::kNone) {
      const std::filesystem::path embed_data_path = root / (config_->model.embedding.filename + ".data");
      embed_mapping_ = std::make_unique<Qwen38FileMapping>(*plane_, embed_data_path, true);
      const std::vector<int64_t> embed_shape{config_->model.vocab_size, config_->model.decoder.hidden_size};
      const Qwen38EmbeddingFormat mapped_format = SelectQwen38EmbeddingFormat(
          *plane_, embed_data_path, embed_mapping_->size(), embed_shape[0], embed_shape[1]);
      if (mapped_format != embed_format) {
        const size_t mapped_bytes = embed_mapping_->size();
        embed_mapping_.reset();
        throw std::runtime_error("qwen38_graph: the mapped embedding table " + embed_data_path.string() +
                                 " changed size (" + std::to_string(mapped_bytes) +
                                 " bytes) and no longer matches the validated embedding format");
      }
      if (embed_format == Qwen38EmbeddingFormat::kBf16) {
        embed_is_int8_ = false;
        embed_values_.push_back(OrtValue::CreateTensor(
            *p_device_->GetMemoryInfo(), embed_mapping_->device_data(),
            Qwen38EmbeddingTableBytes(embed_format, embed_shape[0], embed_shape[1]), embed_shape,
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
  // fallback. SyncQwen38GraphContext below still derives the execution settings from the loaded graph.
  std::optional<std::vector<Qwen38CacheInput>> pre_session_cache_inputs;
  if (const auto model_data_it = config_->model_data_spans_.find(target_filename);
      model_data_it != config_->model_data_spans_.end() && !model_data_it->second.empty()) {
    pre_session_cache_inputs = ReadQwen38OnnxCacheInputs(model_data_it->second);
  } else if (!config_->memory_assets_only_) {
    pre_session_cache_inputs = ReadQwen38OnnxCacheInputs(root / target_filename);
  }
  const int64_t pre_session_graph_positions =
      pre_session_cache_inputs.has_value() ? ResolveQwen38GraphKvCapacity(*pre_session_cache_inputs) : 0;
  const Qwen38TargetBudget target_budget = ResolveQwen38TargetBudget(
      target_filename, explicit_context_env, context_request, q.kv_capacity, pre_session_cache_inputs);
  const auto& context_tier = target_budget.context_tier;
  const int budget_kv_capacity = target_budget.kv_capacity;
  // The config field and the filename CreateSession opens below must name the same head graph.
  config_->model.qwen38_graph.fold.head_r2.filename =
      SelectQwen38TierHeadR2Filename(q.fold.head_r2.filename, context_tier, package_has_file);
  head_r2_filename = SelectQwen38TierHeadR2Filename(head_r2_filename, context_tier, package_has_file);
  // On unless ORT_QWEN38_ADAPTIVE_CTX_BUDGET is 0/false; unset and empty keep the default, and invalid values throw.
  bool adaptive_budget = true;
  GetEnv("ORT_QWEN38_ADAPTIVE_CTX_BUDGET", adaptive_budget);
  if (g_log.enabled && moe_offload.enabled) {
    if (!adaptive_budget) {
      Log("qwen38_graph") << "ORT_QWEN38_ADAPTIVE_CTX_BUDGET disables the adaptive context budget" << std::endl;
    } else if (!context_tier) {
      if (pre_session_graph_positions > 0) {
        Log("qwen38_graph") << "adaptive context budget: " << target_filename
                            << " declares static kv_capacity " << budget_kv_capacity << std::endl;
      } else {
        Log("qwen38_graph") << "adaptive context budget: " << target_filename
                            << " is not named after a context tier, so the offload budgets follow the configured kv_capacity "
                            << budget_kv_capacity << std::endl;
      }
    }
  }
  for (const auto& [key, value] : Qwen38MoeOffloadSessionEntries(
           moe_offload, root, budget_kv_capacity, adaptive_budget, request_slots)) {
    session_options_->AddConfigEntry(key.c_str(), value.c_str());
  }

  std::string pipe_spec = GetEnv("ORT_QWEN38_PIPELINE_DEVICES");
  if (pipe_spec.empty()) pipe_spec = config_->model.qwen38_graph.pipeline_devices;
  std::vector<Qwen38GpuDeviceSpec> visible_gpus;
  if (!pipe_spec.empty() && plane_->get_device_count && plane_->get_device_info) {
    int dev_count = 0;
    if (plane_->get_device_count(&dev_count) == 0 && dev_count > 0) {
      for (int d = 0; d < dev_count; ++d) {
        Qwen38GpuDeviceSpec spec{};
        spec.device_id = d;
        size_t fb = 0, tb = 0;
        char name_buf[128]{};
        if (plane_->get_device_info(d, &fb, &tb, &spec.sm_count, &spec.clock_khz,
                                    &spec.compute_major, &spec.compute_minor, name_buf, sizeof(name_buf)) == 0) {
          spec.free_vram_bytes = fb;
          spec.total_vram_bytes = tb;
          spec.name = name_buf;
          visible_gpus.push_back(std::move(spec));
        }
      }
    }
  }
  const auto dual_pair = ResolveQwen38PipelineDevices(pipe_spec, visible_gpus);
  if (dual_pair.has_value()) {
    if (!p_device_ || p_device_->GetType() != DeviceType::CUDA) {
      throw std::runtime_error("qwen38_graph: pipeline_devices requires the CUDA execution provider");
    }
    if (!plane_->SupportsMultiGpu()) {
      throw std::runtime_error("qwen38_graph: the loaded plane library '" + plane_->library_path +
                               "' lacks multi-GPU exports required by pipeline_devices");
    }
    if (request_slots > 1) {
      throw std::runtime_error("qwen38_graph: pipeline_devices currently supports max_batch_size == 1");
    }
    if (!q.prefill.dense.filename.empty()) {
      throw std::runtime_error(
          "qwen38_graph: pipeline_devices requires a unified target graph and does not support separate "
          "model.qwen38_graph.prefill.dense.filename");
    }
    dual_gpu_ = true;
    stage0_device_id_ = dual_pair->first;
    stage1_device_id_ = dual_pair->second;

    const auto find_gpu = [&](int id) -> Qwen38GpuDeviceSpec {
      for (const auto& g : visible_gpus) {
        if (g.device_id == id) return g;
      }
      throw std::runtime_error("qwen38_graph: CUDA device " + std::to_string(id) + " is not visible");
    };
    const Qwen38GpuDeviceSpec stage0_gpu = find_gpu(stage0_device_id_);
    const Qwen38GpuDeviceSpec stage1_gpu = find_gpu(stage1_device_id_);

    // Enable hardware P2P access in both directions when supported by topology/driver (safe no-op on WDDM).
    int p2p_0_to_1 = 0, p2p_1_to_0 = 0;
    if (plane_->enable_peer_access) {
      p2p_0_to_1 = plane_->enable_peer_access(stage0_device_id_, stage1_device_id_);
      p2p_1_to_0 = plane_->enable_peer_access(stage1_device_id_, stage0_device_id_);
    }

    int explicit_split = config_->model.qwen38_graph.split_layer;
    if (const std::string split_env = GetEnv("ORT_QWEN38_SPLIT_LAYER"); !split_env.empty()) {
      explicit_split = ParseQwen38SplitLayerOverride(split_env);
    }

    const int eff_chunk = static_cast<int>(EffectiveQwen38PrefillChunkTokens(config_->model.qwen38_graph));
    const auto gguf_bytes = GetGgufInitializerByteSizes();
    const auto* gguf_bytes_ptr = gguf_bytes.empty() ? nullptr : &gguf_bytes;
    Qwen38ModelLayerFootprint footprint;
    if (const auto model_data_it = config_->model_data_spans_.find(target_filename);
        model_data_it != config_->model_data_spans_.end() && !model_data_it->second.empty()) {
      footprint = InspectQwen38OnnxLayerFootprint(model_data_it->second, budget_kv_capacity,
                                                  static_cast<int>(request_slots), 2, gguf_bytes_ptr);
    } else {
      footprint = InspectQwen38OnnxLayerFootprintFile(root / target_filename, budget_kv_capacity,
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

    split_plan_ = PlanQwen38DualGpuSplit(stage0_gpu, stage1_gpu, footprint,
                                         !config_->model.dflash2.filename.empty(), eff_chunk,
                                         prof_path, explicit_split,
                                         pool_ ? pool_->bytes : 0ULL);

    Qwen38SplitOnnxModels split_models =
        (config_->model_data_spans_.count(target_filename) != 0 &&
         !config_->model_data_spans_.at(target_filename).empty())
            ? SplitQwen38OnnxModel(config_->model_data_spans_.at(target_filename), split_plan_.split_layer,
                                   config_->model.decoder.hidden_size, 4)
            : SplitQwen38OnnxModelFile(root / target_filename, split_plan_.split_layer,
                                       config_->model.decoder.hidden_size, 4);

    std::string dump_dir_str = GetEnv("ORT_QWEN38_SPLIT_MODEL_DIR");
    if (dump_dir_str.empty()) dump_dir_str = config_->model.qwen38_graph.split_model_dir;
    if (!dump_dir_str.empty()) {
      std::filesystem::path dump_dir{dump_dir_str};
      if (dump_dir.is_relative()) dump_dir = root / dump_dir;
      WriteQwen38SplitModelsToDirectory(split_models, split_plan_, dump_dir, target_filename);
      stage0_model_file_ = dump_dir / "model_stage0.onnx";
      stage1_model_file_ = dump_dir / "model_stage1.onnx";
    }

    const auto s0_init_set = std::move(split_models.stage0_initializers);
    bridge_specs_ = std::move(split_models.bridge_tensors);
    stage0_model_bytes_ = std::move(split_models.stage0_model_bytes);
    stage1_model_bytes_ = std::move(split_models.stage1_model_bytes);

    // Create dedicated Stage 0 CUDA stream & OrtMemoryInfo on stage0_device_id_.
    {
      ScopedPlaneDevice dev_guard{*plane_, stage0_device_id_, "cudaSetDevice(stage0 stream)"};
      plane_->Check(plane_->stream_create(&stage0_stream_), "cudaStreamCreate(stage0)");
    }
    stage0_memory_info_ =
        OrtMemoryInfo::Create("Cuda", OrtAllocatorType::OrtDeviceAllocator, stage0_device_id_, OrtMemTypeDefault);

    // Build Stage 0 OrtSessionOptions targeting stage0_device_id_ + stage0_stream_.
    stage0_session_options_ = OrtSessionOptions::Create();
    Config::SessionOptions s0_cfg_opts = config_->model.decoder.session_options;
    CreateSessionOptionsFromConfig(s0_cfg_opts, *stage0_session_options_, /*is_primary=*/false,
                                   /*disable_graph_capture=*/false, /*cloned_from_parent=*/false,
                                   /*append_providers=*/false);
    {
      std::ostringstream sv;
      sv << reinterpret_cast<uintptr_t>(stage0_stream_);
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
      ort_po->UpdateValue("user_compute_stream", stage0_stream_);
      stage0_session_options_->AppendExecutionProvider_CUDA_V2(*ort_po);
    }

    const std::string ext_folder = std::filesystem::absolute(root).string();
    stage0_session_options_->AddConfigEntry("session.model_external_initializers_file_folder_path", ext_folder.c_str());
    session_options_->AddConfigEntry("session.model_external_initializers_file_folder_path", ext_folder.c_str());

    AddGgufInitializers(*stage0_session_options_, &s0_init_set);
    if (embed_mapping_ && !embed_values_.empty() && s0_init_set.count("model.embed_tokens.weight")) {
      const std::vector<int64_t> embed_shape{config_->model.vocab_size, config_->model.decoder.hidden_size};
      if (!embed_is_int8_) {
        stage0_embed_values_.push_back(OrtValue::CreateTensor(
            *stage0_memory_info_, embed_mapping_->device_data(),
            Qwen38EmbeddingTableBytes(Qwen38EmbeddingFormat::kBf16, embed_shape[0], embed_shape[1]), embed_shape,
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
                                   uint64_t work_bytes) {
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
    };
    apply_stage_offload(*stage0_session_options_, split_plan_.stage0_device_expert_bytes,
                        split_plan_.stage0_reserve_device_bytes, split_plan_.stage0_working_bytes);
    apply_stage_offload(*session_options_, split_plan_.stage1_device_expert_bytes,
                        split_plan_.stage1_reserve_device_bytes, split_plan_.stage1_working_bytes);

    if (g_log.enabled) {
      Log("qwen38_graph") << "dual-gpu pipeline: stage0=GPU" << stage0_device_id_ << " (" << stage0_gpu.name << ", sm_"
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
  } else {
    session_target_ = CreateSession(ort_env, target_filename, session_options_.get());
  }
  session_info_.Add(*session_target_);
  // The outputs of the session are authoritative (the model file may not be a protobuf one): refuse a ring-bank target for
  // several slots before anything else is built.
  ValidateQwen38BatchedTargetOutputs(ResolveQwen38MaxBatchSize(*config_), session_target_->GetOutputNames());
  const std::vector<Qwen38CacheInput> target_cache_inputs = CacheInputsOf(session_info_, "past_key_values.", true);
  const int64_t graph_positions = ResolveQwen38GraphKvCapacity(target_cache_inputs);
  const auto effective_tier =
      (!context_tier && explicit_context_env && HasQwen38SymbolicKvCapacity(target_cache_inputs))
          ? Qwen38ContextTierForTarget("model_" + NormalizeQwen38ContextTier(context_request) + ".onnx")
          : context_tier;
  if ((graph_positions > 0 && !has_dynamic_batching_kv) ||
      (graph_positions <= 0 && explicit_context_env && effective_tier.has_value())) {
    const int64_t effective_positions = graph_positions > 0 ? graph_positions : effective_tier->kv_capacity;
    if (g_log.enabled && moe_offload.enabled && adaptive_budget && effective_positions != budget_kv_capacity) {
      Log("qwen38_graph") << "warning: offload budget estimate used kv_capacity " << budget_kv_capacity
                          << ", but target graph " << target_filename << " reports " << effective_positions
                          << "; the session budgets are already set. Check the package layout or set "
                             "ORT_QWEN38_ADAPTIVE_CTX_BUDGET=0 and configure explicit budgets."
                          << std::endl;
    }
    // The capacity follows the graph. The default generation budget follows it only when a context tier was requested: a
    // package that limits search.max_length keeps its limit.
    const Qwen38GraphContext context =
        SyncQwen38GraphContext(effective_positions, config_->search.max_length, !context_request.empty());
    config_->model.qwen38_graph.kv_capacity = context.kv_capacity;
    if (config_->model.qwen38_graph.prefill.enabled &&
        EffectiveQwen38PrefillChunkTokens(config_->model.qwen38_graph) > static_cast<size_t>(context.kv_capacity)) {
      config_->model.qwen38_graph.prefill.chunk = context.kv_capacity;
    }
    config_->model.context_length = context.context_length;
    config_->search.max_length = context.max_length;
    // A tier request that no model_<tier>.onnx answers falls back to another graph (see ResolveQwen38TargetGraphFilename), so
    // the graph that was taken and the context it gave are what tells a mistyped or unsupported tier from a served one.
    if (g_log.enabled) {
      Log("qwen38_graph") << "target graph " << target_filename << ": kv_capacity " << context.kv_capacity
                          << ", context_length " << context.context_length << ", max_length " << context.max_length
                          << (context_request.empty() ? std::string() : ", ORT_QWEN38_CONTEXT_LENGTH=" + context_request)
                          << std::endl;
    }
  }
  if (g_log.enabled) Log("qwen38_graph") << "target session " << SecondsSince(start) << " s" << std::endl;

  auto make_options = [&](const std::optional<Config::SessionOptions>& configured, bool inherit, const char* label) {
    Config::SessionOptions options =
        ResolveQwen38AuxiliarySessionOptions(config_->model.decoder.session_options, configured, inherit);
    auto result = OrtSessionOptions::Create();
    CreateSessionOptionsFromConfig(options, *result, /*is_primary_session_options=*/false,
                                   /*disable_graph_capture=*/!inherit, /*cloned_from_parent=*/false,
                                   /*append_providers=*/true);
    // Only the target session offloads experts. The head sessions inherit the decoder's config entries, the offload ones
    // included, so every session made here is told to keep its experts on the device. (The DFlash2 drafter is not made here:
    // CreateDflash2Config builds its session, which has no MoE layer to offload.)
    result->AddConfigEntry("session.moe.offload.mode", "disabled");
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
      qsa_constants_ = std::make_unique<Qwen38QsaConstants>(*plane_, root / q.prefill.constants, root, p_device_->GetCudaStream());
    }
    if (g_log.enabled) Log("qwen38_graph") << "head / prefill sessions " << SecondsSince(start) << " s" << std::endl;
  } else if (q.mtp.enabled) {
    head_session_options_ = make_options(q.head.session_options, true, "head");
    session_head_s1_ = CreateSession(ort_env, head_s1_filename, head_session_options_.get());
    session_head_s2_ = CreateSession(ort_env, head_s2_filename, head_session_options_.get());
    if (g_log.enabled) Log("qwen38_graph") << "head sessions " << SecondsSince(start) << " s" << std::endl;
  }

  target_filename_ = target_filename;
  head_s1_filename_ = head_s1_filename;
  head_s2_filename_ = head_s2_filename;
  head_r2_filename_ = head_r2_filename;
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
  capabilities.supports_sampling = false;
  capabilities.supports_penalties = false;
  capabilities.supports_min_generated_tokens = false;
  capabilities.supports_guidance = false;
  capabilities.supports_stop_strings = true;
  capabilities.max_slots = engine_->MaxBatchSize();
  capabilities.configured_max_batch_size = capabilities.max_slots;
  const uint64_t kv_limit = static_cast<uint64_t>(engine_->MaxSequenceLength());
  capabilities.max_request_length =
      config_->model.context_length > 0
          ? std::min<uint64_t>(kv_limit, static_cast<uint64_t>(config_->model.context_length))
          : kv_limit;
  capabilities.max_result_tokens = kMaxGeneratedTokensPerStep;
  if (config_->engine.dynamic_batching)
    capabilities.max_scheduled_tokens = config_->engine.dynamic_batching->max_scheduled_tokens;
}

Qwen38GraphModel::~Qwen38GraphModel() {
  DestroyDecodeState();
  if (stage0_stream_ && plane_) {
    int prev_d = -1;
    const bool sw = (stage0_device_id_ >= 0 && plane_->get_device && plane_->set_device &&
                     plane_->get_device(&prev_d) == 0 && prev_d != stage0_device_id_);
    if (sw) (void)plane_->set_device(stage0_device_id_);
    plane_->stream_destroy(stage0_stream_);
    if (sw) (void)plane_->set_device(prev_d);
    stage0_stream_ = nullptr;
  }
}

void Qwen38GraphModel::DestroyDecodeState() {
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

void Qwen38GraphModel::InitializeDecodeState(bool is_session_recreation) {
  engine_ = std::make_unique<Qwen38GraphEngine>(*this);
  try {
    engine_->Initialize(is_session_recreation);
    memory_budget_.Refresh();
  } catch (...) {
    DestroyDecodeState();
    throw;
  }
}

void Qwen38GraphModel::RecreateCapturedSessions() {
  auto& env = GetOrtEnv();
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
    } else {
      session_target_ = CreateSession(env, target_filename_, session_options_.get(), true);
    }
    if (head_session_options_) {
      session_head_s1_ = CreateSession(env, head_s1_filename_, head_session_options_.get(), true);
      session_head_s2_ = CreateSession(env, head_s2_filename_, head_session_options_.get(), true);
    }
    if (head_r2_session_options_) {
      session_head_r2_ = CreateSession(env, head_r2_filename_, head_r2_session_options_.get(), true);
    }
  } catch (...) {
    DestroyDecodeState();
    throw;
  }
}

Qwen38EmbeddingTable Qwen38GraphModel::EmbeddingTable() const {
  Qwen38EmbeddingTable table;
  table.data = embed_mapping_ ? embed_mapping_->device_data() : nullptr;
  table.rows = config_->model.vocab_size;
  table.width = config_->model.decoder.hidden_size;
  table.int8 = embed_is_int8_;
  return table;
}

void Qwen38GraphModel::RunCpuEmbedding(const int64_t* ids_host, size_t num_tokens, void* dst_host) const {
  if (!session_embedding_) throw std::runtime_error("qwen38_graph: model.embedding session is not initialized");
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

std::unique_ptr<State> Qwen38GraphModel::CreateState(DeviceSpan<int32_t>, const GeneratorParams&) const {
  throw std::runtime_error(
      "The qwen38_flash_graph model type is served by the Engine API (og.Engine / OgaEngine) only; it has no Generator API support.");
}

std::shared_ptr<Qwen38DecodeDevice> Qwen38GraphModel::AcquireDevice() {
  if (!IsExecutionContextHealthy())
    throw std::runtime_error("qwen38_flash_graph: the execution context is poisoned; reload the Model before creating another Engine.");
  if (leased_.exchange(true))
    throw std::runtime_error(
        "qwen38_flash_graph: the model's CUDA-graph state is already used by another Engine; destroy that Engine first "
        "(one Engine per model).");
  try {
    if (!IsExecutionContextHealthy()) {
      throw std::runtime_error("qwen38_flash_graph: the execution context is poisoned; reload the Model before creating another Engine.");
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
  Qwen38GraphEngine* engine = engine_.get();
  // The lease keeps the model alive and drains the device before releasing it, so a look-ahead cycle never outlives its Engine.
  std::shared_ptr<Model> keep_alive = shared_from_this();
  return std::shared_ptr<Qwen38DecodeDevice>(engine, [this, keep_alive](Qwen38DecodeDevice* device) {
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
