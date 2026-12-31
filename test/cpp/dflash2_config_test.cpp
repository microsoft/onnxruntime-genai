// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__GLIBCXX__) && defined(__linux__)
#include <pthread.h>
#endif

#include <gtest/gtest.h>

#include "decoding/speculative_sampling.h"
#include "dflash2_drafter.h"
#include "engine/cache_manager.h"
#include "engine/copy_drafter.h"
#include "engine/engine.h"
#include "engine/native-device-memory-budget.h"
#include "engine/paged_key_value_cache.h"
#include "engine/step_plan.h"
#include "ep/webgpu/session_options.h"
#include "models/decoder_only.h"
#include "models/env_utils.h"
#include "models/io/kv_cache.h"
#include "models/session_options.h"
#include "ort_genai.h"
#include "scoped-environment-variable.h"
#include "scoped-log-callback.h"
#include "search.h"

namespace Generators::test {
struct BlockDrafterTestAccess {
  static void SeedUnreadableGammaObservation(BlockDrafter& drafter) { drafter.gamma_unreadable_observed_ = true; }
  static auto AdaptiveVerifyCosts(const BlockDrafter& drafter, size_t context) {
    return drafter.AdaptiveVerifyCosts(context);
  }
};

namespace {

namespace fs_std = std::filesystem;

class ScopedSnapshotDirectory {
 public:
  explicit ScopedSnapshotDirectory(std::string_view name) {
    std::random_device random;
    for (size_t attempt = 0; attempt < 32; ++attempt) {
      const auto candidate = fs_std::temp_directory_path() /
                             (std::string{name} + "-" + std::to_string(random()) + "-" + std::to_string(random()));
      if (fs_std::create_directory(candidate)) {
        path_ = candidate;
        return;
      }
    }
    throw std::system_error(std::make_error_code(std::errc::file_exists),
                            "Unable to create snapshot test directory.");
  }

  ScopedSnapshotDirectory(const ScopedSnapshotDirectory&) = delete;
  ScopedSnapshotDirectory& operator=(const ScopedSnapshotDirectory&) = delete;

  ~ScopedSnapshotDirectory() {
    std::error_code error;
    fs_std::remove_all(path_, error);
    if (error) ADD_FAILURE() << "Unable to remove " << path_ << ": " << error.message();
  }

  const fs_std::path& Path() const { return path_; }

 private:
  fs_std::path path_;
};

Config MakeDflash2Config() {
  Config config;
  config.engine.dynamic_batching.emplace();
  config.engine.dynamic_batching->prefix_caching = true;
  config.engine.dynamic_batching->snapshot_cache.ram_bytes = 1024 * 1024;
  config.model.vocab_size = 128;
  auto& decoder = config.model.decoder;
  decoder.filename = "target.onnx";
  decoder.sliding_window = Config::Model::Decoder::SlidingWindow{4096};
  decoder.state_groups.emplace();
  decoder.state_groups->push_back(Config::Model::Decoder::StateGroup{
      Config::Model::Decoder::StateGroupKind::FixedConv});

  auto& dflash2 = config.model.dflash2;
  dflash2.filename = "dflash2.onnx";
  dflash2.num_hidden_layers = 3;
  dflash2.num_key_value_heads = 2;
  dflash2.head_size = 8;
  dflash2.block_size = 4;
  dflash2.num_draft_tokens = 3;
  dflash2.selector_top_k = 2;
  dflash2.mask_token_id = 31;
  dflash2.sliding_window = 17;
  return config;
}

std::shared_ptr<PrefixSnapshotCache> MakeSnapshotCache(const Config& config) {
  const auto& batching = *config.engine.dynamic_batching;
  const auto& limits = batching.snapshot_cache;
  return std::make_shared<PrefixSnapshotCache>(
      std::array<size_t, 3>{limits.vram_bytes, limits.ram_bytes, limits.disk_bytes},
      batching.max_snapshots.value_or(std::numeric_limits<size_t>::max()),
      fs_std::path{fs::path{limits.directory}.c_str()});
}

TEST(ConfigTests, FullProviderNameUpdatesCanonicalOptions) {
  Config config;
  SetProviderOption(config, "webgpu", "validationMode", "basic");
  SetProviderOption(config, "WebGpuExecutionProvider", "adapterIndex", "3");

  ASSERT_EQ(config.model.decoder.session_options.provider_options.size(), 1u);
  const auto& provider_options = config.model.decoder.session_options.provider_options.front();
  EXPECT_EQ(provider_options.name, "WebGPU");
  ASSERT_EQ(provider_options.options.size(), 2u);
  const auto find_option = [&provider_options](std::string_view name) {
    return std::find_if(provider_options.options.begin(), provider_options.options.end(),
                        [name](const auto& option) { return option.first == name; });
  };
  const auto validation_mode = find_option("validationMode");
  ASSERT_NE(validation_mode, provider_options.options.end());
  EXPECT_EQ(validation_mode->second, "basic");
  const auto adapter_index = find_option("adapterIndex");
  ASSERT_NE(adapter_index, provider_options.options.end());
  EXPECT_EQ(adapter_index->second, "3");
}

struct TensorMetadata {
  ONNXTensorElementDataType data_type;
  std::vector<int64_t> shape;
};

class SnapshotCountingBuffer final : public DeviceBuffer {
 public:
  SnapshotCountingBuffer(std::shared_ptr<DeviceBuffer> inner, size_t& downloads, size_t& uploads,
                         uint8_t* device_handle = nullptr)
      : inner_{std::move(inner)}, downloads_{downloads}, uploads_{uploads} {
    p_device_ = device_handle ? device_handle : inner_->p_device_;
    size_in_bytes_ = inner_->size_in_bytes_;
  }
  const char* GetType() const override { return inner_->GetType(); }
  void AllocateCpu() override {
    inner_->AllocateCpu();
    p_cpu_ = inner_->p_cpu_;
  }
  void CopyDeviceToCpu() override {
    ++downloads_;
    inner_->CopyDeviceToCpu();
    p_cpu_ = inner_->p_cpu_;
  }
  void CopyCpuToDevice() override {
    ++uploads_;
    inner_->CopyCpuToDevice();
  }
  void CopyFrom(size_t destination, DeviceBuffer& source, size_t offset, size_t bytes) override {
    auto* wrapped = dynamic_cast<SnapshotCountingBuffer*>(&source);
    inner_->CopyFrom(destination, wrapped ? *wrapped->inner_ : source, offset, bytes);
  }
  void Zero() override { inner_->Zero(); }

 private:
  std::shared_ptr<DeviceBuffer> inner_;
  size_t& downloads_;
  size_t& uploads_;
};

class CheckpointAllocationDevice final : public DeviceInterface {
 public:
  CheckpointAllocationDevice(DeviceInterface& inner, bool host_snapshots,
                             Ort::Allocator* allocator = nullptr)
      : inner_{inner}, type_{host_snapshots ? DeviceType::CUDA : inner.GetType()}, allocator_{allocator} {}

  CheckpointAllocationDevice(DeviceInterface& inner, DeviceType type)
      : inner_{inner}, type_{type}, allocator_{nullptr} {}

  DeviceType GetType() const override { return type_; }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override {
    inner_.InitOrt(api, allocator);
  }
  Ort::Allocator& GetAllocator() override { return allocator_ ? *allocator_ : inner_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    return inner_.GetMemoryInfo();
  }
  std::string GetExecutionProviderName() const override {
    return inner_.GetExecutionProviderName();
  }
  std::shared_ptr<DeviceBuffer> AllocateBase(size_t size) override {
    return inner_.AllocateBase(size);
  }
  std::shared_ptr<DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    if (opaque_buffer_handles) {
      if (next_handle_ == handles_.size()) {
        throw std::logic_error("Opaque test buffer handles exhausted.");
      }
      return std::make_shared<SnapshotCountingBuffer>(
          inner_.WrapMemoryBase(memory, size), buffer_downloads, buffer_uploads,
          reinterpret_cast<uint8_t*>(&handles_[next_handle_++]));
    }
    if (type_ == DeviceType::WEBGPU) {
      wrapped_memory.push_back(memory);
      return std::make_shared<SnapshotCountingBuffer>(
          inner_.WrapMemoryBase(memory, size), buffer_downloads, buffer_uploads);
    }
    return inner_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Search> CreateGreedy(const GeneratorParams& params) override {
    return inner_.CreateGreedy(params);
  }
  std::unique_ptr<Search> CreateBeam(const GeneratorParams& params) override {
    return inner_.CreateBeam(params);
  }
  std::unique_ptr<KeyValueCache> CreateKeyValueCache(State& state) override {
    return inner_.CreateKeyValueCache(state);
  }
  void Synchronize() override {
    ++synchronizations;
    inner_.Synchronize();
  }
  bool SupportsTransactionalFixedState() const override {
    return inner_.SupportsTransactionalFixedState();
  }
  bool SupportsCompactStateReplay() const override {
    return inner_.SupportsCompactStateReplay();
  }
  void ReplayStateUpdates(const StateUpdateReplayDesc* descriptors, size_t count) override {
    inner_.ReplayStateUpdates(descriptors, count);
  }
  std::shared_ptr<void> AllocatePinnedHost(size_t bytes) override {
    ++host_allocations;
    if (fail_host_allocation || host_allocations == fail_host_allocation_number) {
      throw std::bad_alloc{};
    }
    void* memory = inner_.GetAllocator().Alloc(bytes);
    return std::shared_ptr<void>(memory, [this](void* pointer) {
      inner_.GetAllocator().Free(pointer);
    });
  }
  void CopyDeviceToHost(void* host, const void* device, size_t bytes) override {
    if (fail_download) throw std::runtime_error("Injected snapshot transfer failure.");
    downloaded_bytes += bytes;
    std::memcpy(host, device, bytes);
  }
  void CopyHostToDevice(void* device, const void* host, size_t bytes) override {
    uploaded_bytes += bytes;
    std::memcpy(device, host, bytes);
  }
  size_t downloaded_bytes{};
  size_t uploaded_bytes{};
  size_t host_allocations{};
  bool fail_host_allocation{};
  size_t fail_host_allocation_number{};
  bool fail_download{};
  bool opaque_buffer_handles{};
  size_t buffer_downloads{};
  size_t buffer_uploads{};
  size_t synchronizations{};
  std::vector<void*> wrapped_memory;

 private:
  DeviceInterface& inner_;
  DeviceType type_;
  Ort::Allocator* allocator_;
  std::array<float, 256> handles_{};
  size_t next_handle_{};
};

class FakeModelStateMetadata final : public ModelStateMetadata {
 public:
  void AddInput(std::string name, ONNXTensorElementDataType data_type,
                std::vector<int64_t> shape) {
    inputs_.insert_or_assign(
        std::move(name), TensorMetadata{data_type, std::move(shape)});
  }

  void AddOutput(std::string name, ONNXTensorElementDataType data_type,
                 std::vector<int64_t> shape) {
    outputs_.insert_or_assign(
        std::move(name), TensorMetadata{data_type, std::move(shape)});
  }

  bool HasInput(const std::string& name) const override { return inputs_.contains(name); }
  bool HasOutput(const std::string& name) const override { return outputs_.contains(name); }

  void RemoveInput(const std::string& name) { inputs_.erase(name); }

  ONNXTensorElementDataType GetInputDataType(const std::string& name) const override {
    return inputs_.at(name).data_type;
  }

  ONNXTensorElementDataType GetOutputDataType(const std::string& name) const override {
    return outputs_.at(name).data_type;
  }

  std::vector<int64_t> GetInputShape(const std::string& name) const override {
    return inputs_.at(name).shape;
  }

  std::vector<int64_t> GetOutputShape(const std::string& name) const override {
    return outputs_.at(name).shape;
  }

 private:
  std::unordered_map<std::string, TensorMetadata> inputs_;
  std::unordered_map<std::string, TensorMetadata> outputs_;
};

std::pair<FakeModelStateMetadata, FakeModelStateMetadata> MakeCompatibleMetadata(
    bool with_q_row_map = true) {
  FakeModelStateMetadata target;
  target.AddOutput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  FakeModelStateMetadata drafter;
  drafter.AddInput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  drafter.AddInput("input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {-1});
  if (with_q_row_map) {
    drafter.AddInput("q_row_map", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1});
  }
  for (const auto* name : {"qkv_row_map", "block_row_index",
                           "cumulative_sequence_lengths", "past_sequence_lengths"}) {
    drafter.AddInput(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1});
  }
  drafter.AddInput("block_table", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, -1});
  drafter.AddInput("attention_metadata", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {3});
  for (int layer = 0; layer < 3; ++layer) {
    for (const auto* kind : {"key", "value"}) {
      drafter.AddInput("past_key_values." + std::to_string(layer) + "." + kind,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 8, 2, 8});
      drafter.AddOutput("present." + std::to_string(layer) + "." + kind,
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 8, 2, 8});
    }
  }
  drafter.AddOutput("draft_candidate_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 3, 2});
  drafter.AddOutput("draft_scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 3, 2, 2});
  return {std::move(target), std::move(drafter)};
}

fs_std::path WriteDsparkConfig(std::string_view section_name) {
  const auto root = fs_std::temp_directory_path() /
                    ("ortgenai_dspark_config_" + std::string{section_name});
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);

  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << "{ \"model\": { \"type\": \"tiny-test-model\","
         " \"vocab_size\": 16, \"context_length\": 32,"
         " \"decoder\": { \"filename\": \"model.onnx\" }, \""
      << section_name
      << "\": { \"filename\": \"dspark.onnx\", \"num_hidden_layers\": 1,"
         " \"num_key_value_heads\": 2, \"head_size\": 8, \"block_size\": 4,"
         " \"num_draft_tokens\": 4, \"selector_top_k\": 2 } }, \"search\": {} }";
  return root;
}

fs_std::path WriteDspine2Config(std::string_view name, std::string_view extra_options) {
  const auto root = fs_std::temp_directory_path() / ("ortgenai_dspine2_config_" + std::string{name});
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);

  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":16,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dspine2":{"filename":"dspine2.onnx")"
      << extra_options << R"(}},"search":{}})";
  return root;
}

fs_std::path WriteDuplicateBlockDrafterConfig() {
  const auto root = fs_std::temp_directory_path() / "ortgenai_duplicate_block_drafter_config";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);

  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":16,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},)"
         R"("dflash2":{"filename":"dflash2.onnx"},)"
         R"("dspark":{"filename":"dspark.onnx"}},"search":{}})";
  return root;
}

fs_std::path WriteIncompleteBlockDrafterConfig() {
  const auto root = fs_std::temp_directory_path() / "ortgenai_incomplete_block_drafter_config";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);

  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":16,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dflash2":{ }},"search":{}})";
  return root;
}

// Builds a minimal ONNX drafter graph that consumes `anchor_row_index` and `aux_hidden_states`.
// For each query block b in [0, query_batch):
//   - draft token 0 reports `anchor_row_index[b]`
//   - draft token 1 reports `static_cast<int32_t>(aux_hidden_states[anchor_row_index[b], 0])`
//   - draft token 2 reports `static_cast<int32_t>(past_key_values.0.key[0, 0, 0, 0])`
// When `block_size == 8` (7 draft tokens), tokens 3..6 additionally report:
//   - draft token 3: `len(q_row_map) + sum(q_row_map[block_row_index]) - sum(q_row_map outside block_row_index)`
//   - draft token 4: `sum(qkv_row_map)`
//   - draft token 5: `sum(block_row_index)`
//   - draft token 6: `past_sequence_lengths[b] + cumulative_sequence_lengths[1] + input_ids[0]`
// and `present.0.key[0, 0, 0, 0]` is updated to `aux_hidden_states[anchor_row_index[0], 0]`, so
// even a non-drafting step (whose lattice is discarded) records the row gathered by its borrowed
// placeholder block for the next step to observe. Each step offers `top_k` candidates, the reported
// token first and zeros after it, with uniform scores unless calibration is requested.
fs_std::path WriteAnchorRowIndexDrafterModel(int64_t block_size = 4, int64_t top_k = 2,
                                             bool calibrated_scores = false, fs_std::path root = {}) {
  auto varint = [](uint64_t v) {
    std::string out;
    while (v >= 0x80u) {
      out.push_back(static_cast<char>((v & 0x7fu) | 0x80u));
      v >>= 7;
    }
    out.push_back(static_cast<char>(v));
    return out;
  };
  auto vf = [&](uint32_t field, uint64_t v) {
    return varint(static_cast<uint64_t>(field) << 3) + varint(v);
  };
  auto bf = [&](uint32_t field, std::string_view bytes) {
    std::string out = varint((static_cast<uint64_t>(field) << 3) | 2u);
    out += varint(bytes.size());
    out.append(bytes.data(), bytes.size());
    return out;
  };
  auto value_info = [&](std::string_view name, uint64_t elem_type,
                        std::initializer_list<int64_t> dims) {
    std::string shape;
    for (const int64_t d : dims) {
      const std::string dim =
          d < 0 ? bf(2, d == -2 ? "q" : "d") : vf(1, static_cast<uint64_t>(d));
      shape += bf(1, dim);
    }
    const std::string tensor_type = vf(1, elem_type) + bf(2, shape);
    return bf(1, name) + bf(2, bf(1, tensor_type));
  };
  auto int64_init = [&](std::string_view name, std::initializer_list<int64_t> dims,
                        std::initializer_list<int64_t> vals) {
    std::string t;
    for (const int64_t d : dims) t += vf(1, static_cast<uint64_t>(d));
    t += vf(2, 7);  // TensorProto::INT64
    for (const int64_t v : vals) t += vf(7, static_cast<uint64_t>(v));
    t += bf(8, name);
    return t;
  };
  auto node = [&](std::string_view op, const std::vector<std::string_view>& ins,
                  std::initializer_list<std::string_view> outs,
                  std::string_view attr_name = {}, int64_t attr_int = 0) {
    std::string n;
    for (const auto i : ins) n += bf(1, i);
    for (const auto o : outs) n += bf(2, o);
    n += bf(4, op);
    if (!attr_name.empty()) {
      const std::string attr =
          bf(1, attr_name) + vf(3, static_cast<uint64_t>(attr_int)) + vf(20, 2);
      n += bf(5, attr);
    }
    return n;
  };

  constexpr uint64_t kFloat = 1, kInt32 = 6, kInt64 = 7;
  const int64_t num_draft_tokens = block_size - 1;
  std::string graph;
  std::vector<std::string> nodes{
      node("Gather", {"aux_hidden_states", "anchor_row_index"}, {"aa"}, "axis", 0),
      node("Cast", {"aa"}, {"ai"}, "to", static_cast<int64_t>(kInt32)),
      node("Unsqueeze", {"anchor_row_index", "a1"}, {"ac"}),
      node("Sub", {"ac", "ac"}, {"zc"}),
      node("GatherND", {"past_key_values.0.key", "i0"}, {"pk"}),
      node("Cast", {"pk"}, {"pi"}, "to", static_cast<int64_t>(kInt32)),
      node("Add", {"zc", "pi"}, {"pc"}),
  };
  if (block_size == 8) {
    for (const auto& extra : {
             node("Shape", {"q_row_map"}, {"qsh"}),
             node("Cast", {"qsh"}, {"ql"}, "to", static_cast<int64_t>(kInt32)),
             node("Gather", {"q_row_map", "block_row_index"}, {"qb"}, "axis", 0),
             node("ReduceSum", {"qb", "a0"}, {"qbs"}),
             node("ReduceSum", {"q_row_map", "a0"}, {"qs"}),
             node("Sub", {"qs", "qbs"}, {"qe"}),
             node("Add", {"ql", "qbs"}, {"qlb"}),
             node("Sub", {"qlb", "qe"}, {"qv"}),
             node("Add", {"zc", "qv"}, {"qc"}),
             node("ReduceSum", {"qkv_row_map", "a0"}, {"qkv_s"}),
             node("Add", {"zc", "qkv_s"}, {"qkvc"}),
             node("ReduceSum", {"block_row_index", "a0"}, {"br_s"}),
             node("Add", {"zc", "br_s"}, {"brc"}),
             node("Gather", {"cumulative_sequence_lengths", "a1"}, {"csl1"}, "axis", 0),
             node("Gather", {"input_ids", "a0"}, {"in0"}, "axis", 0),
             node("Cast", {"in0"}, {"in0_i"}, "to", static_cast<int64_t>(kInt32)),
             node("Unsqueeze", {"past_sequence_lengths", "a1"}, {"psl_c"}),
             node("Add", {"psl_c", "csl1"}, {"psl_csl"}),
             node("Add", {"psl_csl", "in0_i"}, {"slc"}),
             node("Concat", {"ac", "ai", "pc", "qc", "qkvc", "brc", "slc"}, {"dv"}, "axis", 1),
         }) {
      nodes.push_back(extra);
    }
  } else {
    nodes.push_back(node("Concat", {"ac", "ai", "pc"}, {"dv"}, "axis", 1));
  }
  std::vector<std::string_view> candidate_parts{"dc"};
  candidate_parts.insert(candidate_parts.end(), static_cast<size_t>(top_k - 1), "dcz");
  const std::vector<std::string_view> score_parts(static_cast<size_t>(top_k), "zs");
  for (const auto& tail : {
           node("Unsqueeze", {"dv", "a2"}, {"dc"}),
           node("Sub", {"dc", "dc"}, {"dcz"}),
           node("Concat", candidate_parts, {"draft_candidate_ids"}, "axis", 2),
           node("Sub", {"draft_candidate_ids", "draft_candidate_ids"}, {"zi"}),
           node("Cast", {"zi"}, {"zf"}, "to", static_cast<int64_t>(kFloat)),
           node("Unsqueeze", {"zf", "a3"}, {"zs"}),
           node("Concat", score_parts, {calibrated_scores ? "uniform_scores" : "draft_scores"}, "axis", 3),
           node("Gather", {"aa", "a0"}, {"fa"}, "axis", 0),
           node("Squeeze", {"fa", "a1"}, {"fv"}),
           node("Sub", {"pk", "pk"}, {"pz"}),
           node("Add", {"fv", "pz"}, {"fvu"}),
           node("ScatterND", {"past_key_values.0.key", "i0", "fvu"}, {"present.0.key"}),
           node("Identity", {"past_key_values.0.value"}, {"present.0.value"}),
       }) {
    nodes.push_back(tail);
  }
  if (calibrated_scores) {
    nodes.push_back(node("Add", {"uniform_scores", "score_bias"}, {"draft_scores"}));
    std::vector<float> bias(static_cast<size_t>(top_k), 0.0f);
    bias.front() = std::log(4.0f * static_cast<float>(top_k - 1));  // A best-token probability of 0.8.
    graph += bf(5, vf(1, static_cast<uint64_t>(top_k)) + vf(2, kFloat) + bf(8, "score_bias") +
                       bf(9, {reinterpret_cast<const char*>(bias.data()), bias.size() * sizeof(float)}));
  }
  for (const auto& n : nodes) {
    graph += bf(1, n);
  }
  graph += bf(2, "anchor_dflash2");
  for (const auto& init : {
           int64_init("a0", {1}, {0}),
           int64_init("a1", {1}, {1}),
           int64_init("a2", {1}, {2}),
           int64_init("a3", {1}, {3}),
           int64_init("i0", {1, 4}, {0, 0, 0, 0}),
       }) {
    graph += bf(5, init);
  }
  for (const auto& vi : {
           value_info("aux_hidden_states", kFloat, {-1, 1}),
           value_info("input_ids", kInt64, {-1}),
           value_info("q_row_map", kInt32, {-1}),
           value_info("qkv_row_map", kInt32, {-1}),
           value_info("block_row_index", kInt32, {-1}),
           value_info("anchor_row_index", kInt32, {-2}),
           value_info("cumulative_sequence_lengths", kInt32, {-1}),
           value_info("past_sequence_lengths", kInt32, {-1}),
           value_info("block_table", kInt32, {-1, -1}),
           value_info("attention_metadata", kInt32, {3}),
           value_info("past_key_values.0.key", kFloat, {-1, 4, 1, 1}),
           value_info("past_key_values.0.value", kFloat, {-1, 4, 1, 1}),
       }) {
    graph += bf(11, vi);
  }
  for (const auto& vo : {
           value_info("draft_candidate_ids", kInt32, {-2, num_draft_tokens, top_k}),
           value_info("draft_scores", kFloat, {-2, num_draft_tokens, top_k, top_k}),
           value_info("present.0.key", kFloat, {-1, 4, 1, 1}),
           value_info("present.0.value", kFloat, {-1, 4, 1, 1}),
       }) {
    graph += bf(12, vo);
  }

  const std::string model_bytes = vf(1, 8) + bf(7, graph) + bf(8, bf(1, "") + vf(2, 17));
  if (root.empty()) {
    root = fs_std::temp_directory_path() /
           ("ortgenai_dflash_anchor_drafter_b" + std::to_string(block_size) + "_k" + std::to_string(top_k));
    std::error_code error;
    fs_std::remove_all(root, error);
    fs_std::create_directories(root);
  }
  std::ofstream out(root / "dflash2_anchor.onnx", std::ios::binary);
  out.write(model_bytes.data(), static_cast<std::streamsize>(model_bytes.size()));
  return root;
}

}  // namespace

TEST(Dflash2ConfigTest, RequiresDrafterFilename) {
  auto config = MakeDflash2Config();
  config.model.dflash2.filename.clear();
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresCompleteGeometry) {
  auto config = MakeDflash2Config();
  config.model.dflash2.num_key_value_heads = 0;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresPositiveSelectorTopK) {
  auto config = MakeDflash2Config();
  config.model.dflash2.selector_top_k = 0;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, ParsesIndependentSamplingOptions) {
  const auto root = fs_std::temp_directory_path() / "ortgenai_dflash_independent_sampling";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);
  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":128,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dflash2":{"filename":"dflash2.onnx",)"
         R"("num_hidden_layers":1,"num_key_value_heads":2,"head_size":8,"block_size":4,)"
         R"("num_draft_tokens":3,"selector_top_k":4,"mask_token_id":31,"sliding_window":17,)"
         R"("independent_sampling":true,"sampling_temperature":0.1,"sampling_top_p":0.95,)"
         R"("sampling_min_p":0.3}},"search":{}})";
  out.close();

  Config config(fs::path{root.string()}, "");
  EXPECT_TRUE(config.model.dflash2.independent_sampling);
  EXPECT_FLOAT_EQ(config.model.dflash2.sampling_temperature, 0.1f);
  EXPECT_FLOAT_EQ(config.model.dflash2.sampling_top_p, 0.95f);
  EXPECT_FLOAT_EQ(config.model.dflash2.sampling_min_p, 0.3f);
}

TEST(Dflash2ConfigTest, ParsesMultiRequestOptions) {
  const auto root = fs_std::temp_directory_path() / "ortgenai_dflash_multi_request";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);
  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":128,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dflash2":{"filename":"dflash2.onnx",)"
         R"("num_hidden_layers":1,"num_key_value_heads":2,"head_size":8,"block_size":4,)"
         R"("num_draft_tokens":3,"selector_top_k":4,"mask_token_id":31,"sliding_window":17,)"
         R"("max_drafting_requests":5,"max_verify_rows":16,"context_only_steps":true}},"search":{}})";
  out.close();

  Config config(fs::path{root.string()}, "");
  EXPECT_EQ(config.model.dflash2.max_drafting_requests, 5);
  EXPECT_EQ(config.model.dflash2.max_verify_rows, 16);
  EXPECT_TRUE(config.model.dflash2.context_only_steps);
}

TEST(Dflash2ConfigTest, ParsesSampledProposal) {
  using Proposal = Config::Model::Dflash2::SampledProposal;
  auto parse = [](std::string_view name, std::string_view options) {
    const auto root = fs_std::temp_directory_path() / std::string{name};
    std::error_code error;
    fs_std::remove_all(root, error);
    fs_std::create_directories(root);
    std::ofstream out(root / "genai_config.json", std::ios::binary);
    out << R"({"model":{"type":"tiny-test-model","vocab_size":128,"context_length":32,)"
           R"("decoder":{"filename":"model.onnx"},"dflash2":{"filename":"dflash2.onnx",)"
           R"("num_hidden_layers":1,"num_key_value_heads":2,"head_size":8,"block_size":4,)"
           R"("num_draft_tokens":3,"selector_top_k":4,"mask_token_id":31,"sliding_window":17)"
        << options << R"(}},"search":{}})";
    out.close();
    return Config(fs::path{root.string()}, "");
  };

  EXPECT_EQ(parse("ortgenai_dflash_proposal_default", "").model.dflash2.sampled_proposal,
            Proposal::Lattice);
  EXPECT_EQ(parse("ortgenai_dflash_proposal_none", R"(,"sampled_proposal":"none")")
                .model.dflash2.sampled_proposal,
            Proposal::None);
  const auto lattice = parse("ortgenai_dflash_proposal_lattice", R"(,"sampled_proposal":"lattice")");
  EXPECT_EQ(lattice.model.dflash2.sampled_proposal, Proposal::Lattice);
  EXPECT_FALSE(lattice.model.dflash2.independent_sampling);
  EXPECT_EQ(parse("ortgenai_dflash_proposal_greedy", R"(,"sampled_proposal":"greedy_path")")
                .model.dflash2.sampled_proposal,
            Proposal::GreedyPath);
  EXPECT_EQ(parse("ortgenai_dflash_proposal_alias", R"(,"independent_sampling":true)")
                .model.dflash2.sampled_proposal,
            Proposal::Independent);
  const auto shared = parse("ortgenai_dflash_proposal_shared",
                            R"(,"tree_budget":7,"sampled_proposal":"shared_noise","tree_noise_weight":0.7)");
  EXPECT_EQ(shared.model.dflash2.sampled_proposal, Proposal::SharedNoise);
  EXPECT_EQ(shared.model.dflash2.tree_noise_weight, 0.7f);
  EXPECT_THROW(parse("ortgenai_dflash_proposal_shared_chain", R"(,"sampled_proposal":"shared_noise")"), std::runtime_error);
  EXPECT_THROW(parse("ortgenai_dflash_proposal_bad", R"(,"sampled_proposal":"beam")"),
               std::runtime_error);

  // Both spellings resolve the same way in either key order, and a contradiction is rejected.
  for (const bool proposal_first : {true, false}) {
    auto both = [&](std::string_view name, std::string_view proposal, bool independent) {
      const std::string proposal_key = R"(,"sampled_proposal":")" + std::string{proposal} + "\"";
      const std::string independent_key =
          std::string{R"(,"independent_sampling":)"} + (independent ? "true" : "false");
      return parse(std::string{name} + (proposal_first ? "_pf" : "_if"),
                   proposal_first ? proposal_key + independent_key
                                  : independent_key + proposal_key);
    };
    SCOPED_TRACE(proposal_first ? "sampled_proposal first" : "independent_sampling first");
    EXPECT_EQ(both("ortgenai_dflash_proposal_none_false", "none", false)
                  .model.dflash2.sampled_proposal,
              Proposal::None);
    const auto independent = both("ortgenai_dflash_proposal_indep_true", "independent", true);
    EXPECT_EQ(independent.model.dflash2.sampled_proposal, Proposal::Independent);
    EXPECT_TRUE(independent.model.dflash2.independent_sampling);
    EXPECT_THROW(both("ortgenai_dflash_proposal_none_true", "none", true), std::runtime_error);
    EXPECT_THROW(both("ortgenai_dflash_proposal_indep_false", "independent", false),
                 std::runtime_error);
  }
  EXPECT_EQ(parse("ortgenai_dflash_proposal_legacy_false", R"(,"independent_sampling":false)")
                .model.dflash2.sampled_proposal,
            Proposal::Lattice);
}

TEST(Dflash2ConfigTest, LatticeWalkConditionsOnTheSampledPredecessor) {
  // Step 0 always draws candidate 1. Step 1's row 0 would pick candidate 0 and row 1 candidate 1,
  // so only a walk that follows the draw lands on 21.
  Dflash2Lattice lattice;
  lattice.top_k = 2;
  lattice.candidate_ids = {10, 11, 20, 21};
  lattice.scores = {-100.0f, 0.0f, -100.0f, 0.0f,
                    0.0f, -100.0f, -100.0f, 0.0f};
  std::mt19937 rng{7};
  std::vector<int32_t> tokens;
  std::vector<TargetTokenSelection> distributions;
  Dflash2SampleLatticePath(lattice, 2, /*temperature=*/1.0f, /*top_k=*/20, /*top_p=*/1.0f, rng,
                           tokens, distributions);
  EXPECT_EQ(tokens, (std::vector<int32_t>{11, 21}));
  ASSERT_EQ(distributions.size(), 2u);
  EXPECT_EQ(distributions[1].indices.front(), 21);
  EXPECT_NEAR(distributions[1].probs.front(), 1.0f, 1e-6f);

  Dflash2SampleLatticePath(lattice, 1, 1.0f, 20, 1.0f, rng, tokens, distributions);
  EXPECT_EQ(tokens, (std::vector<int32_t>{11}));
}

TEST(Dflash2ConfigTest, LatticeWalkTruncatesLikeTheTarget) {
  Dflash2Lattice lattice;
  lattice.top_k = 4;
  lattice.candidate_ids = {10, 11, 12, 13};
  lattice.scores.assign(16, 0.0f);
  const std::array<float, 4> row{2.0f, 4.0f, 1.0f, 3.0f};
  std::copy(row.begin(), row.end(), lattice.scores.begin());
  std::mt19937 rng{3};
  std::vector<int32_t> tokens;
  std::vector<TargetTokenSelection> distributions;

  // Top-k 3, then top-p 0.7 keeps the two leading candidates, renormalised at temperature 1.
  Dflash2SampleLatticePath(lattice, 1, 1.0f, 3, 0.7f, rng, tokens, distributions);
  ASSERT_EQ(distributions.size(), 1u);
  EXPECT_EQ(distributions[0].indices, (std::vector<int32_t>{11, 13}));
  EXPECT_NEAR(distributions[0].probs[0], 0.7310586f, 1e-6f);
  EXPECT_NEAR(distributions[0].probs[1], 0.2689414f, 1e-6f);

  // Top-p applies to the top-k renormalized mass: 0.731 of the top two already covers 0.7, while
  // the full row would give the leader only 0.644 and keep a second candidate.
  Dflash2SampleLatticePath(lattice, 1, 1.0f, 2, 0.7f, rng, tokens, distributions);
  EXPECT_EQ(distributions[0].indices, (std::vector<int32_t>{11}));
  EXPECT_EQ(tokens, (std::vector<int32_t>{11}));

  Dflash2Lattice non_finite = lattice;
  non_finite.scores[1] = std::numeric_limits<float>::infinity();
  EXPECT_THROW(Dflash2SampleLatticePath(non_finite, 1, 1.0f, 0, 1.0f, rng, tokens, distributions),
               std::runtime_error);

  // Temperature 2 on the full row, with the sample frequencies matching the recorded q.
  std::array<int, 4> counts{};
  constexpr int kDraws = 20000;
  for (int i = 0; i < kDraws; ++i) {
    Dflash2SampleLatticePath(lattice, 1, 2.0f, 0, 1.0f, rng, tokens, distributions);
    ++counts[static_cast<size_t>(tokens[0] - 10)];
  }
  ASSERT_EQ(distributions[0].indices, (std::vector<int32_t>{11, 13, 10, 12}));
  for (size_t i = 0; i < distributions[0].indices.size(); ++i) {
    const auto token = static_cast<size_t>(distributions[0].indices[i] - 10);
    EXPECT_NEAR(static_cast<double>(counts[token]) / kDraws, distributions[0].probs[i], 0.015);
  }
}

TEST(Dflash2ConfigTest, ParsesAnchorRowIndexInput) {
  const auto root = fs_std::temp_directory_path() / "ortgenai_dflash_anchor_row_index";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);
  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":128,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dflash2":{"filename":"dflash2.onnx",)"
         R"("num_hidden_layers":1,"num_key_value_heads":2,"head_size":8,"block_size":4,)"
         R"("num_draft_tokens":3,"selector_top_k":4,"mask_token_id":31,"sliding_window":17,)"
         R"("inputs":{"anchor_row_index":"anchor_rows"}}},"search":{}})";
  out.close();

  Config config(fs::path{root.string()}, "");
  EXPECT_EQ(config.model.dflash2.inputs.anchor_row_index, "anchor_rows");
  // Absent by default: DFlash 2 / DSpark drafters do not read an anchor row.
  EXPECT_TRUE(MakeDflash2Config().model.dflash2.inputs.anchor_row_index.empty());
}

TEST(Dflash2ConfigTest, AcceptsAnchorRowIndexInput) {
  auto config = MakeDflash2Config();
  config.model.dflash2.inputs.anchor_row_index = "anchor_row_index";
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput("anchor_row_index", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1});
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
}

TEST(Dflash2ConfigTest, RejectsMissingOrMistypedAnchorRowIndexInput) {
  auto config = MakeDflash2Config();
  config.model.dflash2.inputs.anchor_row_index = "anchor_row_index";
  {
    auto [target, drafter] = MakeCompatibleMetadata();
    EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
  }
  {
    auto [target, drafter] = MakeCompatibleMetadata();
    drafter.AddInput("anchor_row_index", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {-1});
    EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
  }
  {
    auto [target, drafter] = MakeCompatibleMetadata();
    drafter.AddInput("anchor_row_index", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2});
    EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
  }
  {
    auto [target, drafter] = MakeCompatibleMetadata();
    config.model.dflash2.inputs.anchor_row_index = config.model.dflash2.inputs.qkv_row_map;
    EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
  }
}

TEST(Dflash2ConfigTest, RejectsSamplingTemperatureOutsideFloatRange) {
  const auto root = fs_std::temp_directory_path() /
                    "ortgenai_dflash_sampling_temperature_out_of_range";
  std::error_code error;
  fs_std::remove_all(root, error);
  fs_std::create_directories(root);
  std::ofstream out(root / "genai_config.json", std::ios::binary);
  out << R"({"model":{"type":"tiny-test-model","vocab_size":128,"context_length":32,)"
         R"("decoder":{"filename":"model.onnx"},"dflash2":{"filename":"dflash2.onnx",)"
         R"("num_hidden_layers":1,"num_key_value_heads":2,"head_size":8,"block_size":4,)"
         R"("num_draft_tokens":3,"selector_top_k":4,"mask_token_id":31,"sliding_window":17,)"
         R"("independent_sampling":true,"sampling_temperature":1e39}},"search":{}})";
  out.close();

  EXPECT_THROW(Config(fs::path{root.string()}, ""), std::runtime_error);
}

TEST(Dflash2ConfigTest, BuildsReferenceIndependentDistribution) {
  const std::array<int32_t, 4> candidates{10, 11, 12, 13};
  const std::array<float, 4> logits{4.0f, 3.0f, 2.0f, 1.0f};
  const auto distribution = Dflash2IndependentDraftDistribution(
      candidates.data(), logits.data(), candidates.size(),
      /*temperature=*/1.0f, /*top_p=*/0.95f, /*min_p=*/0.3f);
  ASSERT_EQ(distribution.indices, (std::vector<int32_t>{10, 11}));
  ASSERT_EQ(distribution.probs.size(), 2u);
  EXPECT_NEAR(distribution.probs[0], 0.7310586f, 1e-6f);
  EXPECT_NEAR(distribution.probs[1], 0.2689414f, 1e-6f);
}

TEST(Dflash2ConfigTest, SortsSelectorScoresBeforeApplyingProbabilityFilters) {
  const std::array<int32_t, 4> candidates{10, 11, 12, 13};
  const std::array<float, 4> logits{2.0f, 4.0f, 1.0f, 3.0f};
  const auto distribution = Dflash2IndependentDraftDistribution(
      candidates.data(), logits.data(), candidates.size(),
      /*temperature=*/1.0f, /*top_p=*/0.7f, /*min_p=*/0.2f);
  ASSERT_EQ(distribution.indices, (std::vector<int32_t>{11, 13}));
  ASSERT_EQ(distribution.probs.size(), 2u);
  EXPECT_NEAR(distribution.probs[0], 0.7310586f, 1e-6f);
  EXPECT_NEAR(distribution.probs[1], 0.2689414f, 1e-6f);
}

TEST(Dflash2ConfigTest, RejectsAsynchronousExecution) {
  auto config = MakeDflash2Config();
  config.model.dflash2.run_options = Config::RunOptions{
      {"disable_synchronize_execution_providers", "1"}};
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, RejectsSimultaneousMtpDrafter) {
  auto config = MakeDflash2Config();
  config.model.mtp.filename = "mtp.onnx";
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, AllowsDisabledMtpMetadata) {
  auto config = MakeDflash2Config();
  config.model.mtp.filename = "mtp.onnx";
  config.model.mtp.enabled = false;
  EXPECT_NO_THROW(CreateDflash2Config(config));
}

TEST(Dflash2ConfigTest, PreservesTargetProviderOptions) {
  auto config = MakeDflash2Config();
  config.model.decoder.session_options.providers = {"cuda"};
  config.model.decoder.session_options.provider_options.push_back(
      {"cuda", {{"device_id", "1"}, {"arena_extend_strategy", "kSameAsRequested"}}});
  config.model.dflash2.session_options.emplace();
  config.model.dflash2.session_options->provider_options.push_back(
      {"cuda", {{"arena_extend_strategy", "kNextPowerOfTwo"}}});

  const auto projected = CreateDflash2Config(config);
  const auto& session_options = projected->model.decoder.session_options;
  ASSERT_EQ(session_options.providers.size(), 1u);
  EXPECT_EQ(session_options.providers[0], "cuda");
  ASSERT_EQ(session_options.provider_options.size(), 1u);
  ASSERT_EQ(session_options.provider_options[0].options.size(), 2u);
  EXPECT_EQ(session_options.provider_options[0].options[0],
            Config::NamedString("arena_extend_strategy", "kNextPowerOfTwo"));
  EXPECT_EQ(session_options.provider_options[0].options[1],
            Config::NamedString("device_id", "1"));
}

TEST(Dflash2ConfigTest, WebGpuMatmulAccumulationDefaultsAndOverrides) {
  if (FindRegisteredEpDevices("WebGpuExecutionProvider").empty()) {
    GTEST_SKIP() << "No WebGPU EP device is registered.";
  }
  for (const char* model_kind : {"plain", "dflash2", "dspark"}) {
    for (const char* batching : {"none", "dynamic", "static"}) {
      for (int max_batch_size : {1, 2}) {
        for (const char* explicit_value : {"", "0", "1"}) {
          SCOPED_TRACE(::testing::Message() << model_kind << " " << batching << " batch="
                                            << max_batch_size << " override=" << explicit_value);
          auto config = MakeDflash2Config();
          const std::string_view kind{model_kind}, batch{batching};
          if (kind == "plain") config.model.dflash2.filename.clear();
          config.model.dflash2.is_dspark = kind == "dspark";
          if (batch == "dynamic") {
            config.engine.dynamic_batching.emplace().max_batch_size = max_batch_size;
          } else if (batch == "static") {
            config.engine.static_batching.emplace().max_batch_size = max_batch_size;
          }
          Config::ProviderOptions provider{"WebGPU", {}};
          if (*explicit_value) {
            provider.options.emplace_back("enableMatmulFp32Accumulation", explicit_value);
          }
          // Projection must retain the same default/override for the auxiliary drafter session.
          for (bool drafter : {false, true}) {
            if (drafter && kind != "dflash2") continue;
            const auto projected = drafter ? CreateDflash2Config(config) : nullptr;
            auto options = OrtSessionOptions::Create();
            WebGPUExecutionProvider::AppendExecutionProvider(*options, provider, projected ? *projected : config);
            const char* key = "ep.webgpuexecutionprovider.enableMatmulFp32Accumulation";
            const bool default_enabled = kind == "dflash2" || (batch != "none" && max_batch_size > 1);
            const bool specified = *explicit_value || default_enabled;
            ASSERT_EQ(options->HasConfigEntry(key), specified);
            if (specified) {
              size_t size{};
              Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options.get(), key, nullptr, &size));
              std::string value(size, '\0');
              Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options.get(), key, value.data(), &size));
              EXPECT_STREQ(value.c_str(), *explicit_value ? explicit_value : "1");
            }
          }
          // Defaults must not mutate the user-provided options, including an explicit opt-out.
          EXPECT_EQ(provider.options.size(), *explicit_value ? 1u : 0u);
        }
      }
    }
  }
}

TEST(Dflash2ConfigTest, DrafterSessionOverridesTargetConfigEntries) {
  auto config = MakeDflash2Config();
  config.model.decoder.session_options.config_entries.push_back(
      {"ep.cuda.fpa_intb_gemm", "1"});
  config.model.dflash2.session_options.emplace();
  config.model.dflash2.session_options->config_entries.push_back(
      {"ep.cuda.fpa_intb_gemm", "0"});

  const auto projected = CreateDflash2Config(config);
  const auto& entries = projected->model.decoder.session_options.config_entries;
  ASSERT_EQ(entries.size(), 1u);
  EXPECT_EQ(entries[0], Config::NamedString("ep.cuda.fpa_intb_gemm", "0"));
}

TEST(Dflash2ConfigTest, AcceptsCompatibleAuxiliaryHiddenStates) {
  const auto config = MakeDflash2Config();
  const auto [target, drafter] = MakeCompatibleMetadata();
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
}

TEST(Dflash2ConfigTest, AcceptsOmittedAttentionMetadata) {
  auto config = MakeDflash2Config();
  config.model.dflash2.inputs.attention_metadata.clear();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.RemoveInput("attention_metadata");
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
}

// Dflash2Drafter::AllocateCache() allocates only key and value buffers from the logical head size
// and binds only past_key_names/past_value_names, so a declared scale template would be silently
// dropped and the drafter session would run against unbound, uninitialized scales. Reject it.
TEST(Dflash2ConfigTest, RejectsScaleNameTemplates) {
  const auto metadata = MakeCompatibleMetadata();
  for (int field = 0; field < 4; ++field) {
    auto config = MakeDflash2Config();
    auto& inputs = config.model.dflash2.inputs;
    auto& outputs = config.model.dflash2.outputs;
    switch (field) {
      case 0:
        inputs.past_key_scale_names = "draft_past.%d.key_scale";
        break;
      case 1:
        inputs.past_value_scale_names = "draft_past.%d.value_scale";
        break;
      case 2:
        outputs.present_key_scale_names = "draft_present.%d.key_scale";
        break;
      default:
        outputs.present_value_scale_names = "draft_present.%d.value_scale";
        break;
    }
    try {
      static_cast<void>(ValidateDflash2ModelCompatibility(config, metadata.first, metadata.second, 8));
      FAIL() << "Expected a quantized block-drafter cache to be rejected for field " << field;
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("not supported"), std::string::npos)
          << "field " << field << ": " << error.what();
    }
  }
}

TEST(Dflash2ConfigTest, UsesConfiguredTargetOutput) {
  auto config = MakeDflash2Config();
  config.model.dflash2.main_aux_hidden_states = "custom_aux_hidden_states";
  auto [target, drafter] = MakeCompatibleMetadata();
  target.AddOutput("custom_aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
}

TEST(Dflash2ConfigTest, RequiresConfiguredTargetOutput) {
  const auto config = MakeDflash2Config();
  FakeModelStateMetadata target;
  FakeModelStateMetadata drafter;
  drafter.AddInput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresConfiguredDrafterInput) {
  const auto config = MakeDflash2Config();
  FakeModelStateMetadata target;
  target.AddOutput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  const FakeModelStateMetadata drafter;
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresTwoDimensionalAuxiliaryTensors) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  target.AddOutput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 4, 16});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  std::tie(target, drafter) = MakeCompatibleMetadata();
  drafter.AddInput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 4, 16});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresMatchingAuxiliaryWidth) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 32});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresMatchingAuxiliaryType) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 64});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresDynamicPackedDimensions) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  target.AddOutput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {1, 64});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  std::tie(target, drafter) = MakeCompatibleMetadata();
  drafter.AddInput("q_row_map", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  std::tie(target, drafter) = MakeCompatibleMetadata();
  drafter.AddInput("block_table", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 8});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresUniqueRuntimeInputNames) {
  auto config = MakeDflash2Config();
  config.model.dflash2.inputs.qkv_row_map = config.model.dflash2.inputs.q_row_map;
  const auto [target, drafter] = MakeCompatibleMetadata();
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, AcceptsPackedQkvDrafterWithoutQueryRowMap) {
  const auto config = MakeDflash2Config();
  const auto [target, drafter] = MakeCompatibleMetadata(false);
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
}

TEST(Dflash2ConfigTest, RequiresCompleteDrafterContract) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddOutput("draft_scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 3, 2});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  std::tie(target, drafter) = MakeCompatibleMetadata();
  drafter.AddInput("past_key_values.1.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
                   {-1, -1, 4, 8});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresUniqueEmbeddingInputName) {
  auto config = MakeDflash2Config();
  config.model.embedding.filename = "embedding.onnx";
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput(config.model.dflash2.inputs.embeddings, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 64});
  EXPECT_NO_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8));
  for (const auto* alias : {"aux_hidden_states", "input_ids", "past_key_values.0.key", ""}) {
    config.model.dflash2.inputs.embeddings = alias;
    EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error) << alias;
  }
}

TEST(Dflash2ConfigTest, ReservesEmbeddingGrowthPeak) {
  EXPECT_EQ(Dflash2Drafter::EmbeddingReservedBytes(2, 4, 64, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            3u * 2 * 4 * 64 * 2);
  EXPECT_EQ(Dflash2Drafter::EmbeddingReservedBytes(3, 8, 64, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
            3u * 3 * 8 * 64 * 4);
  EXPECT_THROW(Dflash2Drafter::EmbeddingReservedBytes(std::numeric_limits<size_t>::max(), 2, 64,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
               std::runtime_error);
  EXPECT_THROW(Dflash2Drafter::EmbeddingReservedBytes(std::numeric_limits<size_t>::max() / 2, 1, 1,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresOneDraftPerNonAnchorBlockRow) {
  auto config = MakeDflash2Config();
  config.model.dflash2.num_draft_tokens = 1;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresMaskTokenInsideVocabulary) {
  auto config = MakeDflash2Config();
  config.model.vocab_size = 0;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);

  config.model.vocab_size = 128;
  config.model.dflash2.mask_token_id = -1;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);

  config.model.dflash2.mask_token_id = config.model.vocab_size;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);

  config.model.dflash2.mask_token_id = 0;
  EXPECT_NO_THROW(CreateDflash2Config(config));

  config.model.dflash2.mask_token_id = config.model.vocab_size - 1;
  EXPECT_NO_THROW(CreateDflash2Config(config));
}

TEST(Dflash2ConfigTest, AcceptsOneDraftPerDsparkBlockRow) {
  auto config = MakeDflash2Config();
  config.model.dflash2.is_dspark = true;
  config.model.dflash2.num_draft_tokens = config.model.dflash2.block_size;
  EXPECT_NO_THROW(CreateDflash2Config(config));
}

TEST(Dflash2ConfigTest, RejectsDsparkGeometryForDflash2) {
  auto config = MakeDflash2Config();
  config.model.dflash2.num_draft_tokens = config.model.dflash2.block_size;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, RejectsDflash2GeometryForDspark) {
  auto config = MakeDflash2Config();
  config.model.dflash2.is_dspark = true;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, AcceptsFullAttentionForDflash2) {
  auto config = MakeDflash2Config();
  config.model.dflash2.sliding_window = 0;
  EXPECT_NO_THROW(CreateDflash2Config(config));
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 8, 3), 0u);
}

TEST(Dflash2ConfigTest, RejectsNegativeWindowForDflash2) {
  auto config = MakeDflash2Config();
  config.model.dflash2.sliding_window = -1;
  EXPECT_THROW(CreateDflash2Config(config), std::runtime_error);
}

TEST(Dflash2ConfigTest, ParsesDsparkAlias) {
  EXPECT_NO_THROW(OgaConfig::Create(WriteDsparkConfig("dspark").string().c_str()));
  EXPECT_THROW(OgaConfig::Create(WriteDsparkConfig("dspark2").string().c_str()), std::exception);
}

TEST(Dflash2ConfigTest, RejectsBothBlockDrafterAliases) {
  EXPECT_THROW(OgaConfig::Create(WriteDuplicateBlockDrafterConfig().string().c_str()),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, AllowsSameBlockDrafterAliasInOverlays) {
  const auto root = WriteDsparkConfig("dspark");
  EXPECT_NO_THROW(Config(fs::path{root.string()},
                         R"({"model":{"dspark":{"selector_top_k":3}}})"));

  auto config = OgaConfig::Create(root.string().c_str());
  EXPECT_NO_THROW(config->Overlay(R"({"model":{"dspark":{"selector_top_k":3}}})"));
}

TEST(Dflash2ConfigTest, RejectsDifferentBlockDrafterAliasInOverlay) {
  auto config = OgaConfig::Create(WriteDsparkConfig("dspark").string().c_str());
  EXPECT_THROW(config->Overlay(R"({"model":{"dflash2":{"selector_top_k":3}}})"),
               std::runtime_error);

  config = OgaConfig::Create(WriteIncompleteBlockDrafterConfig().string().c_str());
  EXPECT_THROW(config->Overlay(R"({"model":{"dspark":{"filename":"dspark.onnx"}}})"),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, AllowsCanonicalDflash2OverlayForUbTree) {
  const auto root = WriteDsparkConfig("ubtree");
  const Config config(fs::path{root.string()}, R"({"model":{"dflash2":{"selector_top_k":3}}})");
  EXPECT_TRUE(config.model.dflash2.is_ubtree);
  EXPECT_EQ(config.model.dflash2.selector_top_k, 3);
}

TEST(Dflash2ConfigTest, Dspine2FillsItsFixedGeometryAndGreedyPathProposal) {
  using Proposal = Config::Model::Dflash2::SampledProposal;
  const Config config(fs::path{WriteDspine2Config("defaults", "").string()}, "");
  const auto& drafter = config.model.dflash2;
  EXPECT_TRUE(drafter.is_dspine2);
  EXPECT_FALSE(drafter.is_dspark);
  EXPECT_FALSE(drafter.is_ubtree);
  EXPECT_EQ(drafter.block_size, 8);
  EXPECT_EQ(drafter.num_draft_tokens, 7);
  EXPECT_EQ(drafter.selector_top_k, 1);
  EXPECT_EQ(drafter.sampled_proposal, Proposal::GreedyPath);

  const Config explicit_config(
      fs::path{WriteDspine2Config("explicit", R"(,"block_size":8,"num_draft_tokens":7,"selector_top_k":1,)"
                                              R"("sampled_proposal":"none")")
                   .string()},
      "");
  EXPECT_EQ(explicit_config.model.dflash2.sampled_proposal, Proposal::None);
}

TEST(Dflash2ConfigTest, RejectsDspine2SettingsOutsideThePackageContract) {
  for (const char* options :
       {R"(,"block_size":4)", R"(,"num_draft_tokens":3)", R"(,"selector_top_k":2)",
        R"(,"sampled_proposal":"independent")", R"(,"sampled_proposal":"lattice")", R"(,"tree_budget":8)"}) {
    EXPECT_THROW(Config(fs::path{WriteDspine2Config("rejected", options).string()}, ""), std::exception)
        << options;
  }
}

TEST(Dflash2ConfigTest, ADspine2TreeBudgetVerifiesTheDraftsAsATree) {
  for (const int budget : {1, 7}) {
    const std::string options = R"(,"tree_budget":)" + std::to_string(budget);
    const Config config(fs::path{WriteDspine2Config("tree", options).string()}, "");
    EXPECT_TRUE(config.model.dflash2.is_dspine2);
    EXPECT_EQ(config.model.dflash2.tree_budget, budget);
    EXPECT_EQ(config.model.dflash2.num_draft_tokens, 7);
  }
}

TEST(Dflash2ConfigTest, RejectsDspine2NextToAnotherBlockDrafter) {
  const auto root = WriteDspine2Config("overlay", "");
  EXPECT_THROW(Config(fs::path{root.string()}, R"({"model":{"dflash2":{"selector_top_k":3}}})"),
               std::runtime_error);
  EXPECT_THROW(Config(fs::path{WriteDsparkConfig("dspark").string()},
                      R"({"model":{"dspine2":{"filename":"dspine2.onnx"}}})"),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, ProjectsDrafterWithoutTargetState) {
  const auto projected = CreateDflash2Config(MakeDflash2Config());
  const auto& decoder = projected->model.decoder;
  EXPECT_EQ(decoder.filename, "dflash2.onnx");
  EXPECT_EQ(decoder.num_hidden_layers, 3);
  EXPECT_EQ(decoder.num_key_value_heads, 2);
  EXPECT_EQ(decoder.head_size, 8);
  EXPECT_FALSE(decoder.sliding_window.has_value());
  EXPECT_FALSE(decoder.state_groups.has_value());
}

class OrtRuntimeVersionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    GetOrtEnv();
    api_ = Ort::api;
    api_version_ = Ort::api_version;
    runtime_version_ = Ort::runtime_api_version;
  }
  void TearDown() override {
    Ort::api = api_;
    Ort::api_version = api_version_;
    Ort::runtime_api_version = runtime_version_;
  }

 private:
  const OrtApi* api_{};
  uint32_t api_version_{};
  uint32_t runtime_version_{};
};

TEST_F(OrtRuntimeVersionTest, ParsesReleaseAndDevelopmentVersionsAndFailsClosed) {
  for (const auto& [version, expected] :
       std::array<std::pair<const char*, uint32_t>, 4>{{{"1.31.0", 31}, {"1.32.0", 32}, {"1.33.0.dev20261112", 33}, {"1.33.0-dev+build", 33}}}) {
    SCOPED_TRACE(version);
    EXPECT_EQ(Ort::ParseRuntimeApiVersion(version), expected);
  }
  for (const auto& version : {"", "unknown", "2.32.0", "1.32", "1.32.x", "1.32.0junk",
                              "1.032.0", "1.-32.0", "1.4294967296.0", "1.32.0-", "1.32.0.dev bad"}) {
    SCOPED_TRACE(version);
    EXPECT_EQ(Ort::ParseRuntimeApiVersion(version), 0u);
  }
}

#if defined(__linux__) || defined(MACOS_USE_DLOPEN)
TEST_F(OrtRuntimeVersionTest, CachesLoadedVersionIndependentlyOfNegotiatedTable) {
  static const OrtApi* real_api;
  static const char* reported_version;
  static std::vector<uint32_t> requested_versions;
  real_api = Ort::api;
  static const OrtApiBase base{
      [](uint32_t version) noexcept -> const OrtApi* {
        requested_versions.push_back(version);
        return version <= 31 ? real_api : nullptr;
      },
      []() noexcept -> const char* { return reported_version; }};
  for (const auto& [version, expected] :
       std::array<std::pair<const char*, uint32_t>, 4>{{{"1.31.0", 31}, {"1.32.0", 32}, {"unknown", 0}, {nullptr, 0}}}) {
    SCOPED_TRACE(version ? version : "(null)");
    reported_version = version;
    requested_versions.clear();
    Ort::InitApiWithDynamicFn([]() -> const OrtApiBase* { return &base; });
    const uint32_t negotiated = std::min(uint32_t{ORT_API_VERSION}, 31u);
    EXPECT_EQ(Ort::api_version, negotiated);
    EXPECT_EQ(Ort::runtime_api_version, expected);
    ASSERT_EQ(requested_versions.size(), ORT_API_VERSION - negotiated + 1);
    EXPECT_EQ(requested_versions.back(), negotiated);
  }
}
#endif

TEST_F(OrtRuntimeVersionTest, FixedPaddingRequiresSupportedLoadedRuntimeAndExplicitPolicy) {
  const auto root = WriteAnchorRowIndexDrafterModel(8);
  auto* device = GetDeviceInterface(DeviceType::CPU);
  int request_id{};
  for (uint32_t version : {0u, 31u, 32u, 33u}) {
    Ort::runtime_api_version = version;
    for (const std::string policy : {"", "0", "1"}) {
      SCOPED_TRACE(::testing::Message() << "runtime=" << version << ", policy=" << policy);
      auto config = MakeDflash2Config();
      config.config_path = fs::path{root.string()};
      auto& draft = config.model.dflash2;
      draft.filename = "dflash2_anchor.onnx";
      draft.num_hidden_layers = draft.num_key_value_heads = draft.head_size = 1;
      draft.block_size = 8;
      draft.num_draft_tokens = 7;
      draft.sliding_window = 8;
      draft.inputs.anchor_row_index = "anchor_row_index";
      draft.session_options.emplace();
      if (!policy.empty())
        draft.session_options->config_entries.emplace_back(
            "session.paged_attention.skip_input_sanitizer", policy);
      auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
      Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};
      Tensor aux{device, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
      aux.CreateTensor(std::array<int64_t, 2>{1, 1});
      aux.GetDeviceSpan<float>().CpuSpan()[0] = 100.0f;
      const std::array feeds{
          Dflash2Drafter::Feed{.request = reinterpret_cast<Request*>(&request_id),
                               .aux_row_begin = 0,
                               .aux_row_count = 1,
                               .first_position = 0,
                               .anchor_token = 20,
                               .draft_eligible = true,
                               .wants_drafts = true}};
      std::vector<std::vector<int32_t>> drafts;
      ASSERT_TRUE(drafter.Propose(aux, feeds, drafts));
      ASSERT_EQ(drafts.size(), 1u);
      ASSERT_EQ(drafts[0].size(), 7u);
      EXPECT_EQ(drafts[0][3], (version >= 32 && policy == "1" ? 8 : 1) + 8 + 28);
    }
  }
}

TEST(Dflash2ConfigTest, PagedAttentionPaddingRequiresCompatiblePolicy) {
  if (Ort::runtime_api_version < 32) {
    GTEST_SKIP() << "PagedAttention sanitizer opt-out requires ONNX Runtime 1.32 or later";
  }
  if (!std::getenv("ORTGENAI_TEST_CUDA_PAGED_ATTENTION")) {
    GTEST_SKIP() << "Set ORTGENAI_TEST_CUDA_PAGED_ATTENTION with an admitted CUDA device";
  }
  auto execute = [](bool padded, bool skip_sanitizer) {
    auto config = MakeDflash2Config();
    config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
    config.model.dflash2.filename = "padded_attention.onnx";
    config.model.dflash2.num_hidden_layers = config.model.dflash2.num_key_value_heads = 1;
    config.model.dflash2.head_size = 64;
    SetProviderOption(config, "cuda", "device_id", "0");
    config.model.dflash2.session_options.emplace();
    config.model.dflash2.session_options->config_entries.emplace_back(
        "session.paged_attention.skip_input_sanitizer", skip_sanitizer ? "1" : "0");
    Dflash2Model model{CreateDflash2Config(config), GetOrtEnv()};
    auto* cpu = GetDeviceInterface(DeviceType::CPU);
    auto* gpu = GetDeviceInterface(DeviceType::CUDA);
    const int64_t rows = padded ? 16 : 9;
    std::vector<std::unique_ptr<Tensor>> tensors;
    std::vector<const OrtValue*> values;
    auto add = [&](ONNXTensorElementDataType type, std::initializer_list<int64_t> shape,
                   bool cache = false) -> Tensor& {
      auto tensor = std::make_unique<Tensor>(cache ? gpu : cpu, type);
      tensor->CreateTensor(std::span<const int64_t>{shape.begin(), shape.size()});
      tensor->GetByteSpan().Zero();
      values.push_back(tensor->GetOrtTensor());
      tensors.push_back(std::move(tensor));
      return *tensors.back();
    };
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {rows, 64});
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {rows, 64});
    auto value_span = add(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {rows, 64})
                          .GetDeviceSpan<Ort::Float16_t>()
                          .CpuSpan();
    std::fill(value_span.begin(), value_span.end(), Ort::Float16_t{uint16_t{0x4400}});
    std::fill_n(value_span.begin(), 9 * 64, Ort::Float16_t{uint16_t{0x3c00}});
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {2, 16, 1, 64}, true);
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {2, 16, 1, 64}, true);
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {2}).GetDeviceSpan<int32_t>().CpuSpan()[1] = 9;
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1});
    add(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1, 2}).GetDeviceSpan<int32_t>().CpuSpan()[1] = 1;
    auto bounds = add(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {3}).GetDeviceSpan<int32_t>().CpuSpan();
    bounds[0] = bounds[1] = 16;
    const std::array names{"query", "key", "value", "key_cache", "value_cache",
                           "cumulative_sequence_length", "past_seqlens", "block_table",
                           "attention_metadata"};
    const std::array output_names{"output", "key_cache_out", "value_cache_out"};
    // PagedAttention requires cache outputs to alias its device-resident inputs.
    std::array<OrtValue*, 3> outputs{nullptr, tensors[3]->GetOrtTensor(), tensors[4]->GetOrtTensor()};
    gpu->Synchronize();
    model.session_->Run(nullptr, names.data(), values.data(), values.size(),
                        output_names.data(), outputs.data(), outputs.size());
    std::unique_ptr<OrtValue> owned{outputs[0]};
    auto output_span = WrapTensor<Ort::Float16_t>(
        DeviceForTensor(*owned, *model.p_device_inputs_), *owned);
    auto cache_span = tensors[4]->GetDeviceSpan<Ort::Float16_t>();
    const auto output = output_span.CopyDeviceToCpu();
    const auto cache = cache_span.CopyDeviceToCpu();
    std::vector<uint16_t> result;
    for (size_t i = 0; i < 9 * 64; ++i) result.push_back(output[i].value);
    for (size_t i = 0; i < 16 * 64; ++i) result.push_back(cache[i].value);
    return result;
  };
  const auto ordinary = execute(false, false);
  EXPECT_EQ(execute(true, true), ordinary);
  const auto sanitized_padding = execute(true, false);
  EXPECT_NE(sanitized_padding.front(), ordinary.front());
  EXPECT_EQ(ordinary[9 * 64 + 9 * 64], 0);
  EXPECT_EQ(sanitized_padding[9 * 64 + 9 * 64], 0x4400);
}

TEST(Dflash2ConfigTest, AccountsForWindowedPagedCache) {
  const auto config = MakeDflash2Config();
  EXPECT_EQ(Dflash2Drafter::BytesPerBlock(
                config, 16, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            3072u);
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 8, 3), 15u);
  EXPECT_EQ(Dflash2Drafter::PoolBytes(
                config, 8, 15, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            23040u);
  EXPECT_EQ(Dflash2Drafter::PrefixCheckpointBytes(
                config, 8, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            7680u);
}

TEST(Dflash2ConfigTest, AmdgpuRingPreservesIngestQueryHistory) {
  auto config = MakeDflash2Config();
  config.model.decoder.session_options.provider_options.push_back({"AMDGPU", {}});
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 8, 3), 15u);
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 8, 3, true), 21u);
  config.model.dflash2.sliding_window = 2048;
  config.model.dflash2.block_size = 8;
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 256, 1), 10u);
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 256, 1, true), 18u);
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 256, 3, true), 54u);
  EXPECT_EQ(
      Dflash2Drafter::PrefixCheckpointBytes(config, 256, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, true),
      Dflash2Drafter::PoolBytes(config, 256, 18, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  config.model.decoder.session_options.provider_options.clear();
  config.model.dflash2.session_options.emplace();
  config.model.dflash2.session_options->providers = {"AMDGPU"};
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 256, 1, true), 18u);
}

TEST(Dflash2ConfigTest, NumericAmdgpuProfileBudgetsExpandedRing) {
  const auto package = GetEnv("AMDGPU_DFLASH2_MODEL_DIR");
  if (package.empty()) GTEST_SKIP();
  auto config = CreateConfig(GetOrtEnv(), package.c_str());
  auto drafter_config = CreateDflash2Config(*config);
  ClearProviders(*drafter_config);
  SetProviderOption(*drafter_config, "AMDGPU", "profile", "5");
  Dflash2Model drafter{std::move(drafter_config), GetOrtEnv()};
  ASSERT_TRUE(drafter.UsesAmdgpuKvCache());
  const bool uses_amdgpu_kv_cache = drafter.UsesAmdgpuKvCache();
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(*config, 256, 1, uses_amdgpu_kv_cache), 18u);
}

TEST(Dflash2ConfigTest, HostCheckpointDoesNotConsumeDeviceBudget) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.num_blocks = 1;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  batching.snapshot_cache.ram_bytes = 2 * block_bytes;
  auto manager = CacheManager::Create(model, 0, 0, 2 * block_bytes);
  EXPECT_EQ(manager->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(manager->DraftCheckpointVramBytes(), 0u);
  EXPECT_EQ(manager->Snapshot().total_blocks, 1u);
  EXPECT_THROW(CacheManager::Create(model, 0, block_bytes, 2 * block_bytes),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, RejectsWindowedPoolByteOverflow) {
  const auto config = MakeDflash2Config();
  EXPECT_THROW(
      Dflash2Drafter::PoolBytes(
          config, 8, std::numeric_limits<size_t>::max(),
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
      std::runtime_error);
}

TEST(Dflash2ConfigTest, BillsFullAttentionCachePerTargetBlock) {
  auto config = MakeDflash2Config();
  config.model.dflash2.is_dspark = true;
  config.model.dflash2.num_draft_tokens = config.model.dflash2.block_size;
  config.model.dflash2.sliding_window = 0;
  EXPECT_EQ(Dflash2Drafter::PoolBlocks(config, 8, 3), 0u);
  EXPECT_EQ(Dflash2Drafter::BytesPerBlock(
                config, 8, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
            3072u);
}

TEST(Dflash2ConfigTest, ReservesEveryFullAttentionQuerySpillBlock) {
  EXPECT_EQ(Dflash2Drafter::FullAttentionPoolBlocks(100, 4, 4, 3), 103u);
  EXPECT_EQ(Dflash2Drafter::FullAttentionPoolBlocks(100, 4, 5, 3), 106u);
  EXPECT_EQ(Dflash2Drafter::FullAttentionPoolBlocks(100, 4, 9, 3), 109u);
  EXPECT_EQ(Dflash2Drafter::FullAttentionReservedBytes(4, 9, 3, 128), 1152u);
}

TEST(Dflash2ConfigTest, RejectsFullAttentionPoolOverflow) {
  EXPECT_THROW(
      Dflash2Drafter::FullAttentionPoolBlocks(
          std::numeric_limits<size_t>::max(), 4, 4, 1),
      std::runtime_error);
  EXPECT_THROW(
      Dflash2Drafter::FullAttentionReservedBytes(
          4, 4, 2, std::numeric_limits<size_t>::max()),
      std::runtime_error);
}

TEST(Dflash2ConfigTest, RunsFullAttentionDsparkAcrossRequestLifecycles) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& dspark = config.model.dflash2;
  dspark.filename = "dspark.onnx";
  dspark.is_dspark = true;
  dspark.num_hidden_layers = 1;
  dspark.num_key_value_heads = 1;
  dspark.head_size = 1;
  dspark.block_size = 4;
  dspark.num_draft_tokens = 4;
  dspark.sliding_window = 0;

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  EXPECT_THROW((Dflash2Drafter{model, /*paged_block_size=*/4, /*num_blocks=*/10,
                               /*max_requests=*/1, /*fixed_single_request=*/true}),
               std::runtime_error);
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, /*num_blocks=*/10,
                         /*max_requests=*/2};

  for (const float latency : {100.0f, 100.0f, 10.0f}) {
    drafter.RecordDsparkVerifyStepLatency(3, latency);
  }
  const auto short_cost = BlockDrafterTestAccess::AdaptiveVerifyCosts(drafter, 16383);
  EXPECT_FLOAT_EQ(short_cost[0], 10.0f);  // Keeps DSpark's first-two-observations rule.
  EXPECT_EQ(short_cost, BlockDrafterTestAccess::AdaptiveVerifyCosts(drafter, 16384));

  int request_a_id = 0;
  int request_b_id = 0;
  int request_d_id = 0;
  int request_e_id = 0;
  auto* request_a = reinterpret_cast<Request*>(&request_a_id);
  auto* request_b = reinterpret_cast<Request*>(&request_b_id);
  auto* request_d = reinterpret_cast<Request*>(&request_d_id);
  auto* request_e = reinterpret_cast<Request*>(&request_e_id);

  auto* device = GetDeviceInterface(DeviceType::CPU);
  Tensor first_aux{device, Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> first_aux_shape{18, 1};
  first_aux.CreateTensor(first_aux_shape);
  const std::array first_feeds{
      Dflash2Drafter::Feed{.request = request_a, .aux_row_begin = 0, .aux_row_count = 9, .first_position = 0, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true},
      Dflash2Drafter::Feed{.request = request_b, .aux_row_begin = 9, .aux_row_count = 9, .first_position = 0, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true},
  };
  std::vector<std::vector<int32_t>> drafts;
  drafter.Propose(first_aux, first_feeds, drafts);
  ASSERT_EQ(drafts.size(), 2u);
  EXPECT_EQ(drafts[0], (std::vector<int32_t>{6, 0, 13, 64}));
  EXPECT_EQ(drafts[1], (std::vector<int32_t>{22, 0, 13, 64}));

  Tensor growth_aux{device, Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> growth_aux_shape{8, 1};
  growth_aux.CreateTensor(growth_aux_shape);
  const std::array growth_feeds{
      Dflash2Drafter::Feed{.request = request_a, .aux_row_begin = 0, .aux_row_count = 4, .first_position = 9, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true},
      Dflash2Drafter::Feed{.request = request_b, .aux_row_begin = 4, .aux_row_count = 4, .first_position = 9, .anchor_token = 14, .draft_eligible = true, .wants_drafts = true},
  };
  drafter.Propose(growth_aux, growth_feeds, drafts);
  ASSERT_EQ(drafts.size(), 2u);
  EXPECT_EQ(drafts[0], (std::vector<int32_t>{14, 9, 8, 44}));
  EXPECT_EQ(drafts[1], (std::vector<int32_t>{31, 9, 8, 44}));

  // Rewind releases only the selected request. It can replay from position zero while the peer
  // continues from its existing drafter state.
  drafter.Release(request_a);
  Tensor reused_aux{device, Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> reused_aux_shape{10, 1};
  reused_aux.CreateTensor(reused_aux_shape);
  const std::array reused_feeds{
      Dflash2Drafter::Feed{.request = request_a, .aux_row_begin = 0, .aux_row_count = 9, .first_position = 0, .anchor_token = 15, .draft_eligible = true, .wants_drafts = true},
      Dflash2Drafter::Feed{.request = request_b, .aux_row_begin = 9, .aux_row_count = 1, .first_position = 13, .anchor_token = 16, .draft_eligible = true, .wants_drafts = true},
  };
  drafter.Propose(reused_aux, reused_feeds, drafts);
  ASSERT_EQ(drafts.size(), 2u);
  EXPECT_EQ(drafts[0], (std::vector<int32_t>{13, 0, 13, 32}));
  EXPECT_EQ(drafts[1], (std::vector<int32_t>{31, 13, 5, 32}));
  EXPECT_EQ(drafter.AdmissionMisses(), 0u);

  Tensor failed_aux{device, Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> failed_aux_shape{1, 1};
  failed_aux.CreateTensor(failed_aux_shape);
  const std::array failed_feed{
      Dflash2Drafter::Feed{.request = request_a, .aux_row_begin = 0, .aux_row_count = 1, .first_position = 10, .anchor_token = 17, .draft_eligible = true, .wants_drafts = true},
  };
  EXPECT_THROW(drafter.Propose(failed_aux, failed_feed, drafts), std::logic_error);
  drafter.ReleaseAll();

  const std::array recovered_feeds{
      Dflash2Drafter::Feed{.request = request_d, .aux_row_begin = 0, .aux_row_count = 9, .first_position = 0, .anchor_token = 17, .draft_eligible = true, .wants_drafts = true},
      Dflash2Drafter::Feed{.request = request_e, .aux_row_begin = 9, .aux_row_count = 9, .first_position = 0, .anchor_token = 18, .draft_eligible = true, .wants_drafts = true},
  };
  drafter.Propose(first_aux, recovered_feeds, drafts);
  ASSERT_EQ(drafts.size(), 2u);
  EXPECT_EQ(drafts[0][1], 0);
  EXPECT_EQ(drafts[0][2], 13);
  EXPECT_EQ(drafts[0][3], 64);
  EXPECT_EQ(drafts[1][1], 0);
  EXPECT_EQ(drafts[1][2], 13);
  EXPECT_EQ(drafts[1][3], 64);
  EXPECT_EQ(drafter.AdmissionMisses(), 0u);
}

TEST(Dflash2ConfigTest, RunsPackedQkvDrafterWithoutQueryRowMap) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& dspark = config.model.dflash2;
  dspark.filename = "dspark_packed_qkv.onnx";
  dspark.is_dspark = true;
  dspark.num_hidden_layers = 1;
  dspark.num_key_value_heads = 1;
  dspark.head_size = 1;
  dspark.block_size = 4;
  dspark.num_draft_tokens = 4;
  dspark.sliding_window = 0;

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  ASSERT_FALSE(model->session_info_.HasInput(dspark.inputs.q_row_map));
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, /*num_blocks=*/10,
                         /*max_requests=*/2};

  int request_a_id = 0;
  int request_b_id = 0;
  auto* request_a = reinterpret_cast<Request*>(&request_a_id);
  auto* request_b = reinterpret_cast<Request*>(&request_b_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{18, 1});
  const std::array feeds{
      Dflash2Drafter::Feed{.request = request_a, .aux_row_begin = 0, .aux_row_count = 9, .first_position = 0, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true},
      Dflash2Drafter::Feed{.request = request_b, .aux_row_begin = 9, .aux_row_count = 9, .first_position = 0, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true},
  };
  std::vector<std::vector<int32_t>> drafts;
  ASSERT_TRUE(drafter.Propose(aux, feeds, drafts));
  ASSERT_EQ(drafts.size(), 2u);
  // The last column sums qkv_row_map, a permutation of the 26 packed block and context rows.
  EXPECT_EQ(drafts[0], (std::vector<int32_t>{6, 0, 13, 325}));
  EXPECT_EQ(drafts[1], (std::vector<int32_t>{22, 0, 13, 325}));
}

class Dflash2StorageRestoreTest : public ::testing::TestWithParam<bool> {};

TEST(Dflash2ConfigTest, CopiesAuxiliaryRowsWithOpaqueHandleCollisions) {
  const auto root = WriteAnchorRowIndexDrafterModel();
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.string()};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.sliding_window = 4;
  draft.inputs.anchor_row_index = "anchor_row_index";

  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, DeviceType::CPU};
  device.opaque_buffer_handles = true;
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  model->p_device_inputs_ = &device;
  Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1};
  Tensor aux{&device, Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{4, 1});
  aux.GetDeviceSpan<float>().CopyFromCpu(std::array<float, 4>{100, 101, 102, 103});

  // Adjacent handles differ by one float, so source row one falsely aliases destination row zero.
  int request_id = 0;
  const std::array feeds{
      Dflash2Drafter::Feed{.request = reinterpret_cast<Request*>(&request_id),
                           .aux_row_begin = 1,
                           .aux_row_count = 3,
                           .first_position = 0,
                           .anchor_token = 11,
                           .draft_eligible = true,
                           .wants_drafts = true}};
  std::vector<std::vector<int32_t>> drafts;
  ASSERT_TRUE(drafter.Propose(aux, feeds, drafts));
  ASSERT_EQ(drafts.size(), 1u);
  EXPECT_EQ(drafts[0], (std::vector<int32_t>{2, 103, 0}));
}

TEST(Dflash2ConfigTest, RunsDrafterWithAnchorRowIndex) {
  const auto root = WriteAnchorRowIndexDrafterModel();
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.string()};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 4;  // context_window_ = sliding_window + block_size = 8.
  draft.inputs.anchor_row_index = "anchor_row_index";

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  ASSERT_TRUE(model->session_info_.HasInput(draft.inputs.anchor_row_index));
  FakeModelStateMetadata target;
  target.AddOutput("aux_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1});
  EXPECT_EQ(ValidateDflash2ModelCompatibility(config, target, model->session_info_, 4),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);

  const size_t ring_blocks = Dflash2Drafter::PoolBlocks(config, 4, 3);
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, ring_blocks, /*max_requests=*/3};

  int req_a_id = 0, req_b_id = 0, req_c_id = 0;
  auto* req_a = reinterpret_cast<Request*>(&req_a_id);
  auto* req_b = reinterpret_cast<Request*>(&req_b_id);
  auto* req_c = reinterpret_cast<Request*>(&req_c_id);
  auto* device = GetDeviceInterface(DeviceType::CPU);

  auto make_aux = [&](std::initializer_list<float> values) {
    auto aux = std::make_unique<Tensor>(device, Ort::TypeToTensorType<float>);
    aux->CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(values.size()), 1});
    auto span = aux->GetDeviceSpan<float>();
    std::copy(values.begin(), values.end(), span.CpuSpan().begin());
    span.CopyCpuToDevice();
    return aux;
  };
  std::vector<std::vector<int32_t>> drafts;

  // 1. Per-query-block ordering for unequal context lengths: req_a ingests 3 rows (packed 0..2,
  //    anchor row 2 = 102) and req_b ingests 5 rows (packed 3..7, anchor row 7 = 107).
  {
    auto aux = make_aux({100.0f, 101.0f, 102.0f, 103.0f, 104.0f, 105.0f, 106.0f, 107.0f});
    const std::array feeds{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 3, .first_position = 0, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true},
        Dflash2Drafter::Feed{.request = req_b, .aux_row_begin = 3, .aux_row_count = 5, .first_position = 0, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true},
    };
    ASSERT_TRUE(drafter.Propose(*aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 2u);
    EXPECT_EQ(drafts[0], (std::vector<int32_t>{2, 102, 0}));
    EXPECT_EQ(drafts[1], (std::vector<int32_t>{7, 107, 0}));
  }

  // 2. Window trimming: req_a supplies 10 rows (> context_window_ = 8), so its leading 2 rows
  //    (200, 201) are dropped and packed rows 0..7 hold 202..209 (anchor row 7 = 209); req_b's
  //    2 rows then pack into 8..9 (anchor row 9 = 211).
  {
    auto aux = make_aux({200.0f, 201.0f, 202.0f, 203.0f, 204.0f, 205.0f,
                         206.0f, 207.0f, 208.0f, 209.0f, 210.0f, 211.0f});
    const std::array feeds{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 10, .first_position = 3, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true},
        Dflash2Drafter::Feed{.request = req_b, .aux_row_begin = 10, .aux_row_count = 2, .first_position = 5, .anchor_token = 14, .draft_eligible = true, .wants_drafts = true},
    };
    ASSERT_TRUE(drafter.Propose(*aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 2u);
    EXPECT_EQ(drafts[0], (std::vector<int32_t>{7, 209, 102}));
    EXPECT_EQ(drafts[1], (std::vector<int32_t>{9, 211, 102}));
  }

  // 3. Mixed context-only and drafting feeds: req_a (2 rows, packed 0..1) and req_c (1 row,
  //    packed 5) ingest context without drafting, while req_b (3 rows, packed 2..4) drafts from
  //    packed anchor row 4 (= 304).
  {
    auto aux = make_aux({300.0f, 301.0f, 302.0f, 303.0f, 304.0f, 305.0f});
    const std::array feeds{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 2, .first_position = 13, .anchor_token = 15, .draft_eligible = false, .wants_drafts = false},
        Dflash2Drafter::Feed{.request = req_b, .aux_row_begin = 2, .aux_row_count = 3, .first_position = 7, .anchor_token = 16, .draft_eligible = true, .wants_drafts = true},
        Dflash2Drafter::Feed{.request = req_c, .aux_row_begin = 5, .aux_row_count = 1, .first_position = 0, .anchor_token = 17, .draft_eligible = true, .wants_drafts = false},
    };
    ASSERT_TRUE(drafter.Propose(*aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 3u);
    EXPECT_TRUE(drafts[0].empty());
    EXPECT_EQ(drafts[1], (std::vector<int32_t>{4, 304, 209}));
    EXPECT_TRUE(drafts[2].empty());
  }

  // 4. Borrowed placeholder's row-0 fallback: when no feed wants drafts and the first served feed
  //    (req_a) carries 0 context rows, the borrowed query block falls back to packed row 0 (400)
  //    of req_b's context rows (400, 401), which the graph records in present.0.key for the next
  //    drafting step to read back in slot 2.
  {
    auto aux = make_aux({400.0f, 401.0f});
    const std::array feeds{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 0, .first_position = 15, .anchor_token = 18, .draft_eligible = false, .wants_drafts = false},
        Dflash2Drafter::Feed{.request = req_b, .aux_row_begin = 0, .aux_row_count = 2, .first_position = 10, .anchor_token = 19, .draft_eligible = false, .wants_drafts = false},
    };
    ASSERT_TRUE(drafter.Propose(*aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 2u);
    EXPECT_TRUE(drafts[0].empty());
    EXPECT_TRUE(drafts[1].empty());

    auto next_aux = make_aux({500.0f});
    const std::array next_feeds{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 1, .first_position = 15, .anchor_token = 20, .draft_eligible = true, .wants_drafts = true},
    };
    ASSERT_TRUE(drafter.Propose(*next_aux, next_feeds, drafts));
    ASSERT_EQ(drafts.size(), 1u);
    EXPECT_EQ(drafts[0], (std::vector<int32_t>{0, 500, 400}));
  }

  // A real query block without a context row (or a placeholder step with zero total context rows)
  // is rejected rather than indexing out of bounds.
  {
    auto aux = make_aux({600.0f});
    const std::array missing_draft_context{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 0, .first_position = 16, .anchor_token = 21, .draft_eligible = true, .wants_drafts = true},
        Dflash2Drafter::Feed{.request = req_b, .aux_row_begin = 0, .aux_row_count = 1, .first_position = 12, .anchor_token = 22, .draft_eligible = false, .wants_drafts = false},
    };
    EXPECT_THROW(drafter.Propose(*aux, missing_draft_context, drafts), std::logic_error);

    const std::array zero_total_context{
        Dflash2Drafter::Feed{.request = req_a, .aux_row_begin = 0, .aux_row_count = 0, .first_position = 16, .anchor_token = 21, .draft_eligible = false, .wants_drafts = false},
    };
    EXPECT_THROW(drafter.Propose(*aux, zero_total_context, drafts), std::logic_error);
  }

  // 5. Fixed single-request mode (block_size = 8, num_draft_tokens = 7, context_window_ = 16):
  //    Padding requires an explicit compatible PagedAttention policy; otherwise use real rows.
  for (bool skip_sanitizer : {false, true}) {
    const auto fixed_root = WriteAnchorRowIndexDrafterModel(8);
    auto fixed_config = config;
    fixed_config.config_path = fs::path{fixed_root.string()};
    fixed_config.model.dflash2.block_size = 8;
    fixed_config.model.dflash2.num_draft_tokens = 7;
    fixed_config.model.dflash2.sliding_window = 8;  // context_window_ = 8 + 8 = 16.
    fixed_config.model.dflash2.session_options.emplace();
    fixed_config.model.dflash2.session_options->config_entries.emplace_back(
        "session.paged_attention.skip_input_sanitizer", skip_sanitizer ? "1" : "0");
    const bool padding_enabled = Ort::runtime_api_version >= 32 && skip_sanitizer;
    auto fixed_model = std::make_shared<Dflash2Model>(CreateDflash2Config(fixed_config), GetOrtEnv());
    Dflash2Drafter fixed_drafter{fixed_model, /*paged_block_size=*/4,
                                 Dflash2Drafter::PoolBlocks(fixed_config, 4, 1),
                                 /*max_requests=*/1, /*fixed_single_request=*/true};

    size_t pos = 0;
    int32_t prev_anchor_aux = 0;
    for (size_t ctx_rows = 1; ctx_rows <= 8; ++ctx_rows) {
      std::vector<float> values(ctx_rows);
      for (size_t i = 0; i < ctx_rows; ++i) {
        values[i] = static_cast<float>(ctx_rows * 100 + i);
      }
      auto aux = std::make_unique<Tensor>(device, Ort::TypeToTensorType<float>);
      aux->CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(values.size()), 1});
      aux->GetDeviceSpan<float>().CopyFromCpu(values);
      const int32_t anchor_token = static_cast<int32_t>(20 + ctx_rows);
      const std::array feeds{
          Dflash2Drafter::Feed{.request = req_a,
                               .aux_row_begin = 0,
                               .aux_row_count = ctx_rows,
                               .first_position = pos,
                               .anchor_token = anchor_token,
                               .draft_eligible = true,
                               .wants_drafts = true},
      };
      ASSERT_TRUE(fixed_drafter.Propose(*aux, feeds, drafts));
      ASSERT_EQ(drafts.size(), 1u);
      const int32_t expected_anchor_row = static_cast<int32_t>(ctx_rows - 1);
      const int32_t expected_aux = static_cast<int32_t>(ctx_rows * 100 + ctx_rows - 1);
      const auto physical_ctx_rows = padding_enabled ? 8 : ctx_rows;
      const int32_t expected_q_check = static_cast<int32_t>(physical_ctx_rows + 8 + 28);
      const int32_t expected_qkv_sum =
          static_cast<int32_t>(28 + 8 * physical_ctx_rows + ctx_rows * (ctx_rows - 1) / 2);
      const int32_t expected_block_row_sum = static_cast<int32_t>(8 * ctx_rows + 28);
      const int32_t expected_seq_check =
          static_cast<int32_t>(pos + ctx_rows + 8) + anchor_token;
      EXPECT_EQ(drafts[0], (std::vector<int32_t>{expected_anchor_row, expected_aux, prev_anchor_aux,
                                                 expected_q_check, expected_qkv_sum,
                                                 expected_block_row_sum, expected_seq_check}));
      prev_anchor_aux = expected_aux;
      pos += ctx_rows;
    }

    // Window-trimmed large prefill: 20 context rows (> context_window_ = 16) drop the leading 4
    // rows, advance past_sequence_lengths by 4, and run the 16-row unpadded prefill path.
    {
      std::vector<float> prefill_values(20);
      for (size_t i = 0; i < prefill_values.size(); ++i) {
        prefill_values[i] = static_cast<float>(900 + i);
      }
      auto prefill_aux = std::make_unique<Tensor>(device, Ort::TypeToTensorType<float>);
      prefill_aux->CreateTensor(std::array<int64_t, 2>{20, 1});
      prefill_aux->GetDeviceSpan<float>().CopyFromCpu(prefill_values);
      const std::array prefill_feeds{
          Dflash2Drafter::Feed{.request = req_a,
                               .aux_row_begin = 0,
                               .aux_row_count = 20,
                               .first_position = pos,
                               .anchor_token = 30,
                               .draft_eligible = true,
                               .wants_drafts = true},
      };
      ASSERT_TRUE(fixed_drafter.Propose(*prefill_aux, prefill_feeds, drafts));
      ASSERT_EQ(drafts.size(), 1u);
      EXPECT_EQ(drafts[0], (std::vector<int32_t>{
                               15, 919, prev_anchor_aux, 24 + 28,
                               28 + 8 * 16 + 16 * 15 / 2, 8 * 16 + 28,
                               static_cast<int32_t>((pos + 4) + 24 + 30)}));
      prev_anchor_aux = 919;
      pos += 20;
    }

    // Follow-up short proposal after the large prefill switches back to the fixed 16-row padded path.
    {
      auto short_aux = make_aux({950.0f, 951.0f, 952.0f});
      const std::array short_feeds{
          Dflash2Drafter::Feed{.request = req_a,
                               .aux_row_begin = 0,
                               .aux_row_count = 3,
                               .first_position = pos,
                               .anchor_token = 31,
                               .draft_eligible = true,
                               .wants_drafts = true},
      };
      ASSERT_TRUE(fixed_drafter.Propose(*short_aux, short_feeds, drafts));
      ASSERT_EQ(drafts.size(), 1u);
      EXPECT_EQ(drafts[0], (std::vector<int32_t>{
                               2, 952, prev_anchor_aux, (padding_enabled ? 16 : 11) + 28,
                               28 + 8 * (padding_enabled ? 8 : 3) + 3,
                               8 * 3 + 28, static_cast<int32_t>(pos + 11 + 31)}));
    }

    // Reset via ReleaseAll() clears the request cursor and cache bytes before a fresh proposal at position 0.
    fixed_drafter.ReleaseAll();
    {
      auto reset_aux = make_aux({960.0f, 961.0f});
      const std::array reset_feeds{
          Dflash2Drafter::Feed{.request = req_a,
                               .aux_row_begin = 0,
                               .aux_row_count = 2,
                               .first_position = 0,
                               .anchor_token = 32,
                               .draft_eligible = true,
                               .wants_drafts = true},
      };
      ASSERT_TRUE(fixed_drafter.Propose(*reset_aux, reset_feeds, drafts));
      ASSERT_EQ(drafts.size(), 1u);
      EXPECT_EQ(drafts[0], (std::vector<int32_t>{
                               1, 961, 0, (padding_enabled ? 16 : 10) + 28,
                               28 + 8 * (padding_enabled ? 8 : 2) + 1, 8 * 2 + 28, 10 + 32}));
    }
  }
}

// A step with select_inputs is launched before the number of committed rows is known: its inputs come from a template for
// that number. It must propose what an ordinary step for these rows proposes, and it counts only after CommitAhead().
TEST(Dflash2ConfigTest, StepsWithSelectedInputsMatchOrdinarySteps) {
  if (Ort::runtime_api_version < 32) GTEST_SKIP() << "Padded decode steps need a newer ONNX Runtime";
  constexpr size_t kBlock = 8;
  const auto root = WriteAnchorRowIndexDrafterModel(kBlock);
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.string()};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = kBlock;
  draft.num_draft_tokens = kBlock - 1;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  draft.inputs.anchor_row_index = "anchor_row_index";
  draft.session_options.emplace();
  draft.session_options->config_entries.emplace_back("session.paged_attention.skip_input_sanitizer", "1");
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  const size_t pool_blocks = Dflash2Drafter::PoolBlocks(config, 4, 1);
  Dflash2Drafter ordinary{model, 4, pool_blocks, /*max_requests=*/1, /*fixed_single_request=*/true};
  Dflash2Drafter ahead{model, 4, pool_blocks, /*max_requests=*/1, /*fixed_single_request=*/true};
  auto* device = GetDeviceInterface(DeviceType::CPU);
  int request_id = 0;
  auto* request = reinterpret_cast<Request*>(&request_id);

  using Select = Dflash2Drafter::Feed::SelectInputs;
  std::vector<float> values;
  const auto propose = [&](Dflash2Drafter& drafter, size_t valid_rows, size_t rows, size_t position, int32_t anchor,
                           const Select* select) {
    values.assign(rows, -1.0f);  // only the committed rows are valid
    for (size_t i = 0; i < valid_rows; ++i) values[i] = static_cast<float>(10 * position + i + 1);
    Tensor aux{device, Ort::TypeToTensorType<float>};
    aux.CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(rows), 1});
    aux.GetDeviceSpan<float>().CopyFromCpu(values);
    const std::array feeds{Dflash2Drafter::Feed{.request = request,
                                                .aux_row_begin = 0,
                                                .aux_row_count = rows,
                                                .first_position = position,
                                                .anchor_token = anchor,
                                                .draft_eligible = true,
                                                .wants_drafts = true,
                                                .select_inputs = select}};
    std::vector<std::vector<int32_t>> drafts;
    EXPECT_TRUE(drafter.Propose(aux, feeds, drafts, nullptr, nullptr, /*device_selection=*/true));
    const auto* ids = static_cast<const int32_t*>(drafter.CandidateIds().GetRawData());
    std::vector<int32_t> proposal;
    for (size_t i = 0; i + 1 < kBlock; ++i) proposal.push_back(ids[2 * i]);
    return proposal;
  };
  const auto propose_ahead = [&](size_t committed, size_t position, int32_t anchor) {
    const Select select = [&](int32_t* destination, std::span<const int32_t> templates, void* features) {
      std::copy_n(values.begin(), committed, static_cast<float*>(features));
      ASSERT_EQ(templates.size() % kBlock, 0u);
      const size_t words = templates.size() / kBlock;
      std::copy_n(templates.begin() + (committed - 1) * words, words, destination);
      const int64_t id = anchor;
      std::memcpy(destination, &id, sizeof(id));
    };
    return propose(ahead, committed, kBlock, position, /*anchor=*/0, &select);
  };

  EXPECT_EQ(propose(ordinary, 3, 3, 0, 20, nullptr), propose(ahead, 3, 3, 0, 20, nullptr));
  size_t position = 3;
  for (size_t committed = 1; committed <= kBlock; ++committed) {
    SCOPED_TRACE(committed);
    const int32_t anchor = static_cast<int32_t>(30 + committed);
    EXPECT_EQ(propose_ahead(committed, position, anchor),
              propose(ordinary, committed, committed, position, anchor, nullptr));
    position += committed;
    ahead.CommitAhead(request, position);
  }

  // A step that is not committed, because the turn has stopped, counts as never run. Only the third token of the next
  // proposal shows it: there the test model reports the last anchor row that it has seen.
  propose_ahead(5, position, 50);
  const auto expected = propose(ordinary, 2, 2, position, 51, nullptr);
  auto proposal = propose(ahead, 2, 2, position, 51, nullptr);
  EXPECT_NE(proposal[2], expected[2]);
  proposal[2] = expected[2];
  EXPECT_EQ(proposal, expected);
  position += 2;
  EXPECT_EQ(propose_ahead(4, position, 52), propose(ordinary, 4, 4, position, 52, nullptr));
}

// Multi-slot padded decode (max_requests > 1, fixed_single_request = false, enable_cuda_graph = 1,
// skip_input_sanitizer = 1): unequal ingest counts that change across replays and transitions between
// one and several served requests preserve logical row maps, drafts, and KV state compared with
// unpadded execution, while reusing the same graph annotation id for every replay at a fixed batch size.
TEST(Dflash2ConfigTest, PadsMultiSlotDecodeAndReusesGraphIds) {
  const auto root = WriteAnchorRowIndexDrafterModel(8);
  auto* device = GetDeviceInterface(DeviceType::CPU);
  int req_a_id = 0, req_b_id = 0, req_c_id = 0;
  auto* req_a = reinterpret_cast<Request*>(&req_a_id);
  auto* req_b = reinterpret_cast<Request*>(&req_b_id);
  auto* req_c = reinterpret_cast<Request*>(&req_c_id);

  struct StepSpec {
    std::vector<std::pair<Request*, size_t>> req_counts;
    int32_t base_anchor;
  };
  const std::vector<StepSpec> steps = {
      {{{req_a, 2}, {req_b, 5}}, 10},              // B=2 unequal (2, 5)
      {{{req_a, 6}, {req_b, 1}}, 20},              // B=2 unequal (6, 1) -> must reuse B=2 graph id
      {{{req_a, 3}}, 30},                          // transition B=2 -> B=1 (3)
      {{{req_a, 7}}, 40},                          // B=1 (7) -> must reuse B=1 graph id
      {{{req_a, 4}, {req_b, 2}, {req_c, 7}}, 50},  // transition B=1 -> B=3 (4, 2, 7)
      {{{req_a, 1}, {req_b, 8}, {req_c, 3}}, 60},  // B=3 (1, 8, 3) -> must reuse B=3 graph id
  };

  struct RunResult {
    std::vector<std::vector<std::vector<int32_t>>> drafts_per_step;
    std::vector<int> graph_ids;
  };

  auto run_sequence = [&](bool skip_sanitizer) -> RunResult {
    auto config = MakeDflash2Config();
    config.model.context_length = 256;
    config.config_path = fs::path{root.string()};
    auto& draft = config.model.dflash2;
    draft.filename = "dflash2_anchor.onnx";
    draft.num_hidden_layers = 1;
    draft.num_key_value_heads = 1;
    draft.head_size = 1;
    draft.block_size = 8;
    draft.num_draft_tokens = 7;
    draft.selector_top_k = 2;
    draft.sliding_window = 8;  // context_window_ = 16.
    draft.inputs.anchor_row_index = "anchor_row_index";
    draft.session_options.emplace();
    draft.session_options->config_entries.emplace_back(
        "session.paged_attention.skip_input_sanitizer", skip_sanitizer ? "1" : "0");

    auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
    // Enable graph-capture key assignment on the CPU synthetic model (matches dspark_drafter_tests).
    model->config_->model.decoder.session_options.providers.push_back("cuda");
    model->config_->model.decoder.session_options.provider_options.push_back(
        Config::ProviderOptions{"cuda", {{"enable_cuda_graph", "1"}}});
    Dflash2Drafter drafter{model, /*paged_block_size=*/4,
                           Dflash2Drafter::PoolBlocks(config, /*paged_block_size=*/4, /*max_batch_size=*/3),
                           /*max_requests=*/3, /*fixed_single_request=*/false};

    std::unordered_map<Request*, size_t> pos;
    RunResult out;
    int step_idx = 0;
    for (const auto& spec : steps) {
      ++step_idx;
      std::vector<float> aux_vals;
      std::vector<Dflash2Drafter::Feed> feeds;
      for (size_t i = 0; i < spec.req_counts.size(); ++i) {
        Request* req = spec.req_counts[i].first;
        const size_t cnt = spec.req_counts[i].second;
        const size_t begin = aux_vals.size();
        for (size_t j = 0; j < cnt; ++j) {
          aux_vals.push_back(static_cast<float>(step_idx * 1000 + static_cast<int>(i) * 100 + static_cast<int>(j)));
        }
        feeds.push_back(Dflash2Drafter::Feed{
            .request = req,
            .aux_row_begin = begin,
            .aux_row_count = cnt,
            .first_position = pos[req],
            .anchor_token = spec.base_anchor + static_cast<int32_t>(i),
            .draft_eligible = true,
            .wants_drafts = true});
        pos[req] += cnt;
      }
      auto aux = std::make_unique<Tensor>(device, Ort::TypeToTensorType<float>);
      aux->CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(aux_vals.size()), 1});
      aux->GetDeviceSpan<float>().CopyFromCpu(aux_vals);
      std::vector<std::vector<int32_t>> drafts;
      EXPECT_TRUE(drafter.Propose(*aux, feeds, drafts));
      out.drafts_per_step.push_back(std::move(drafts));
      out.graph_ids.push_back(drafter.LastGraphAnnotationId());
    }
    return out;
  };

  const RunResult unpadded = run_sequence(/*skip_sanitizer=*/false);
  const RunResult padded = run_sequence(/*skip_sanitizer=*/true);
  const bool padding_enabled = Ort::runtime_api_version >= 32;

  ASSERT_EQ(padded.drafts_per_step.size(), steps.size());
  ASSERT_EQ(unpadded.drafts_per_step.size(), steps.size());
  for (size_t s = 0; s < steps.size(); ++s) {
    const size_t batch = steps[s].req_counts.size();
    ASSERT_EQ(padded.drafts_per_step[s].size(), batch);
    ASSERT_EQ(unpadded.drafts_per_step[s].size(), batch);
    size_t actual_ctx_rows = 0;
    for (const auto& rc : steps[s].req_counts) actual_ctx_rows += rc.second;
    const int32_t pad_rows = padding_enabled ? static_cast<int32_t>(batch * 8 - actual_ctx_rows) : 0;
    const int32_t block_rows = static_cast<int32_t>(batch * 8);
    // Logical anchor row, anchor aux value, KV-carried previous anchor aux, logical block_row_sum,
    // and logical seq_check must match unpadded execution identically for every request in every step.
    for (size_t r = 0; r < batch; ++r) {
      const auto& pd = padded.drafts_per_step[s][r];
      const auto& ud = unpadded.drafts_per_step[s][r];
      ASSERT_EQ(pd.size(), 7u);
      ASSERT_EQ(ud.size(), 7u);
      EXPECT_EQ(pd[0], ud[0]) << "step " << s << " req " << r << " anchor_row";
      EXPECT_EQ(pd[1], ud[1]) << "step " << s << " req " << r << " anchor_aux";
      EXPECT_EQ(pd[2], ud[2]) << "step " << s << " req " << r << " prev_anchor_aux (KV state)";
      // Padded q_row_map appends pad_rows zeros (+pad_rows to length, +0 to sum);
      // padded qkv_row_map appends pad_rows entries of value block_rows (+pad_rows * block_rows to sum).
      EXPECT_EQ(pd[3], ud[3] + pad_rows) << "step " << s << " req " << r << " padded q_row_map check";
      EXPECT_EQ(pd[4], ud[4] + pad_rows * block_rows) << "step " << s << " req " << r << " padded qkv_row_map sum";
      EXPECT_EQ(pd[5], ud[5]) << "step " << s << " req " << r << " logical block_row_sum";
      EXPECT_EQ(pd[6], ud[6]) << "step " << s << " req " << r << " seq_check";
    }
  }

  if (padding_enabled) {
    // Fixed batch sizes reuse the exact same graph annotation id even as per-request ingest counts change.
    EXPECT_GT(padded.graph_ids[0], 0);
    EXPECT_EQ(padded.graph_ids[0], padded.graph_ids[1]) << "B=2 replays must reuse graph id";
    EXPECT_GT(padded.graph_ids[2], 0);
    EXPECT_EQ(padded.graph_ids[2], padded.graph_ids[3]) << "B=1 replays must reuse graph id";
    EXPECT_GT(padded.graph_ids[4], 0);
    EXPECT_EQ(padded.graph_ids[4], padded.graph_ids[5]) << "B=3 replays must reuse graph id";
    EXPECT_NE(padded.graph_ids[0], padded.graph_ids[2]);
    EXPECT_NE(padded.graph_ids[0], padded.graph_ids[4]);
    EXPECT_NE(padded.graph_ids[2], padded.graph_ids[4]);
  }
}

// SetPaddedDecodeSteps (the Qwen3.8 continuous-batching drafter): every decode step whose served requests each ingest
// 1..block_size rows packs to served * block_size context rows, with or without CUDA graph capture and with a pinned
// block-table width. Alternating ingest counts ({1, 8} then {8, 1}), distinct auxiliary values, and active batch sizes
// that change between steps must produce the same anchor mapping, KV-carried state, block rows, and sequence lengths as
// unpadded execution, and a captured graph must be replayed for every later step of the same batch size.
TEST(Dflash2ConfigTest, PaddedDecodeStepsMatchUnpaddedProposalsAcrossBatchSizes) {
  const auto root = WriteAnchorRowIndexDrafterModel(8);
  auto* device = GetDeviceInterface(DeviceType::CPU);
  int req_a_id = 0, req_b_id = 0, req_c_id = 0;
  auto* req_a = reinterpret_cast<Request*>(&req_a_id);
  auto* req_b = reinterpret_cast<Request*>(&req_b_id);
  auto* req_c = reinterpret_cast<Request*>(&req_c_id);

  struct StepSpec {
    std::vector<std::pair<Request*, size_t>> req_counts;
    int32_t base_anchor;
  };
  const std::vector<StepSpec> steps = {
      {{{req_a, 1}, {req_b, 8}}, 10},              // B=2 (1, 8)
      {{{req_a, 8}, {req_b, 1}}, 20},              // B=2 (8, 1): replays the B=2 graph
      {{{req_a, 3}, {req_b, 5}, {req_c, 2}}, 30},  // B=2 -> B=3
      {{{req_b, 4}}, 40},                          // B=3 -> B=1 (a request other than the first)
      {{{req_a, 1}, {req_b, 8}, {req_c, 8}}, 50},  // B=1 -> B=3: replays the B=3 graph
      {{{req_c, 8}, {req_a, 1}}, 60},              // B=2 with the served order changed: replays the B=2 graph
  };

  struct Mode {
    bool skip_sanitizer;
    bool graph;
    bool padded_steps;
  };
  struct RunResult {
    std::vector<std::vector<std::vector<int32_t>>> drafts_per_step;
    std::vector<int> graph_ids;
  };

  auto run_sequence = [&](Mode mode) -> RunResult {
    auto config = MakeDflash2Config();
    config.model.context_length = 256;
    config.config_path = fs::path{root.string()};
    auto& draft = config.model.dflash2;
    draft.filename = "dflash2_anchor.onnx";
    draft.num_hidden_layers = 1;
    draft.num_key_value_heads = 1;
    draft.head_size = 1;
    draft.block_size = 8;
    draft.num_draft_tokens = 7;
    draft.selector_top_k = 2;
    draft.sliding_window = 8;  // context_window_ = 16.
    draft.inputs.anchor_row_index = "anchor_row_index";
    draft.session_options.emplace();
    draft.session_options->config_entries.emplace_back(
        "session.paged_attention.skip_input_sanitizer", mode.skip_sanitizer ? "1" : "0");

    auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
    if (mode.graph) {
      model->config_->model.decoder.session_options.providers.push_back("cuda");
      model->config_->model.decoder.session_options.provider_options.push_back(
          Config::ProviderOptions{"cuda", {{"enable_cuda_graph", "1"}}});
    }
    Dflash2Drafter drafter{model, /*paged_block_size=*/4,
                           Dflash2Drafter::PoolBlocks(config, /*paged_block_size=*/4, /*max_batch_size=*/3),
                           /*max_requests=*/3, /*fixed_single_request=*/false};
    if (mode.graph) drafter.SetPinnedBlockTableWidth(true);
    if (mode.padded_steps) drafter.SetPaddedDecodeSteps(true);

    std::unordered_map<Request*, size_t> pos;
    RunResult out;
    int step_idx = 0;
    for (const auto& spec : steps) {
      ++step_idx;
      std::vector<float> aux_vals;
      std::vector<Dflash2Drafter::Feed> feeds;
      for (size_t i = 0; i < spec.req_counts.size(); ++i) {
        Request* req = spec.req_counts[i].first;
        const size_t cnt = spec.req_counts[i].second;
        const size_t begin = aux_vals.size();
        for (size_t j = 0; j < cnt; ++j) {
          aux_vals.push_back(static_cast<float>(step_idx * 1000 + static_cast<int>(i) * 100 + static_cast<int>(j)));
        }
        feeds.push_back(Dflash2Drafter::Feed{
            .request = req,
            .aux_row_begin = begin,
            .aux_row_count = cnt,
            .first_position = pos[req],
            .anchor_token = spec.base_anchor + static_cast<int32_t>(i),
            .draft_eligible = true,
            .wants_drafts = true});
        pos[req] += cnt;
      }
      auto aux = std::make_unique<Tensor>(device, Ort::TypeToTensorType<float>);
      aux->CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(aux_vals.size()), 1});
      aux->GetDeviceSpan<float>().CopyFromCpu(aux_vals);
      std::vector<std::vector<int32_t>> drafts;
      EXPECT_TRUE(drafter.Propose(*aux, feeds, drafts)) << "step " << step_idx;
      out.drafts_per_step.push_back(std::move(drafts));
      out.graph_ids.push_back(drafter.LastGraphAnnotationId());
    }
    return out;
  };

  const RunResult unpadded = run_sequence({/*skip_sanitizer=*/false, /*graph=*/false, /*padded_steps=*/false});
  const bool padding_enabled = Ort::runtime_api_version >= 32;
  for (const bool graph : {false, true}) {
    SCOPED_TRACE(graph ? "graph" : "eager");
    const RunResult padded = run_sequence({/*skip_sanitizer=*/true, graph, /*padded_steps=*/true});
    ASSERT_EQ(padded.drafts_per_step.size(), steps.size());
    for (size_t s = 0; s < steps.size(); ++s) {
      const size_t batch = steps[s].req_counts.size();
      ASSERT_EQ(padded.drafts_per_step[s].size(), batch);
      ASSERT_EQ(unpadded.drafts_per_step[s].size(), batch);
      size_t actual_ctx_rows = 0;
      for (const auto& rc : steps[s].req_counts) actual_ctx_rows += rc.second;
      const int32_t pad_rows = padding_enabled ? static_cast<int32_t>(batch * 8 - actual_ctx_rows) : 0;
      const int32_t block_rows = static_cast<int32_t>(batch * 8);
      for (size_t r = 0; r < batch; ++r) {
        const auto& pd = padded.drafts_per_step[s][r];
        const auto& ud = unpadded.drafts_per_step[s][r];
        ASSERT_EQ(pd.size(), 7u);
        ASSERT_EQ(ud.size(), 7u);
        EXPECT_EQ(pd[0], ud[0]) << "step " << s << " req " << r << " anchor_row";
        EXPECT_EQ(pd[1], ud[1]) << "step " << s << " req " << r << " anchor_aux";
        EXPECT_EQ(pd[2], ud[2]) << "step " << s << " req " << r << " prev_anchor_aux (KV state)";
        EXPECT_EQ(pd[3], ud[3] + pad_rows) << "step " << s << " req " << r << " padded q_row_map check";
        EXPECT_EQ(pd[4], ud[4] + pad_rows * block_rows) << "step " << s << " req " << r << " padded qkv_row_map sum";
        EXPECT_EQ(pd[5], ud[5]) << "step " << s << " req " << r << " logical block_row_sum";
        EXPECT_EQ(pd[6], ud[6]) << "step " << s << " req " << r << " seq_check";
      }
    }
    if (graph && padding_enabled) {
      EXPECT_GT(padded.graph_ids[0], 0);
      EXPECT_EQ(padded.graph_ids[0], padded.graph_ids[1]) << "B=2 replays must reuse the graph id";
      EXPECT_EQ(padded.graph_ids[0], padded.graph_ids[5]) << "B=2 replays must reuse the graph id";
      EXPECT_GT(padded.graph_ids[2], 0);
      EXPECT_EQ(padded.graph_ids[2], padded.graph_ids[4]) << "B=3 replays must reuse the graph id";
      EXPECT_GT(padded.graph_ids[3], 0);
      EXPECT_NE(padded.graph_ids[0], padded.graph_ids[2]);
      EXPECT_NE(padded.graph_ids[0], padded.graph_ids[3]);
      EXPECT_NE(padded.graph_ids[2], padded.graph_ids[3]);
    }
  }
}

TEST_P(Dflash2StorageRestoreTest, ExecutesWindowedRestoreAcrossRingWrap) {
  auto config = MakeDflash2Config();
  if (GetParam()) {
    config.engine.dynamic_batching->snapshot_cache.ram_bytes = 0;
    config.engine.dynamic_batching->snapshot_cache.disk_bytes = 1024 * 1024;
  }
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  config.model.decoder.session_options.providers = {"AMDGPU"};
  config.model.decoder.session_options.provider_options.push_back({"AMDGPU", {{"profile", "hip"}}});
  draft.session_options.emplace();
  draft.session_options->providers = {"CPU"};
  draft.session_options->provider_options.push_back({"CPU", {}});

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  EXPECT_FALSE(model->UsesAmdgpuKvCache());
  const size_t ring_blocks = Dflash2Drafter::PoolBlocks(config, 4, 1, model->UsesAmdgpuKvCache());
  ASSERT_LT(ring_blocks * 4, 24u);
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, ring_blocks * 2,
                         /*max_requests=*/2};
  drafter.InitializeSnapshotCache(MakeSnapshotCache(config));
  int source_id = 0, restored_id = 0, peer_id = 0, extra_id = 0, remap_id = 0;
  auto* source = reinterpret_cast<Request*>(&source_id);
  auto* restored = reinterpret_cast<Request*>(&restored_id);
  auto* peer = reinterpret_cast<Request*>(&peer_id);
  auto* extra = reinterpret_cast<Request*>(&extra_id);
  auto* remap = reinterpret_cast<Request*>(&remap_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{16, 1});
  Tensor isolated_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  isolated_aux.CreateTensor(std::array<int64_t, 2>{8, 1});
  Dflash2Drafter isolated_source{model, /*paged_block_size=*/4, ring_blocks, /*max_requests=*/1};
  Dflash2Drafter isolated_peer{model, /*paged_block_size=*/4, ring_blocks, /*max_requests=*/1};
  const std::array isolated{&isolated_source, &isolated_peer};
  std::vector<std::vector<int32_t>> proposals;
  std::vector<std::vector<int32_t>> isolated_proposals;

  for (size_t position = 0; position < 24; position += 8) {
    std::array<float, 16> values{};
    for (size_t row = 0; row < 8; ++row) {
      values[8 + row] = static_cast<float>(position + row + 1);
    }
    aux.GetDeviceSpan<float>().CopyFromCpu(values);
    const std::array feeds{
        Dflash2Drafter::Feed{.request = source, .aux_row_count = 8, .first_position = position, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true},
        Dflash2Drafter::Feed{.request = peer, .aux_row_begin = 8, .aux_row_count = 8, .first_position = position, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true}};
    ASSERT_TRUE(drafter.Propose(aux, feeds, proposals));
    ASSERT_EQ(proposals.size(), feeds.size());
    for (size_t row = 0; row < feeds.size(); ++row) {
      auto feed = feeds[row];
      isolated_aux.GetDeviceSpan<float>().CopyFromCpu(std::span{values}.subspan(feed.aux_row_begin, 8));
      feed.aux_row_begin = 0;
      ASSERT_TRUE(isolated[row]->Propose(isolated_aux, std::span{&feed, 1}, isolated_proposals));
      ASSERT_EQ(isolated_proposals.size(), 1u);
      ASSERT_FALSE(isolated_proposals.front().empty());
      EXPECT_EQ(proposals[row], isolated_proposals.front());
    }
  }
  drafter.Release(peer);
  model->config_->engine.dynamic_batching->prefix_caching.reset();
  auto checkpoint = drafter.CapturePrefix(source, 24);
  ASSERT_NE(checkpoint, nullptr);
  model->config_->engine.dynamic_batching->prefix_caching = false;
  EXPECT_EQ(drafter.CapturePrefix(source, 24), nullptr);
  model->config_->engine.dynamic_batching->prefix_caching.reset();
  EXPECT_EQ(checkpoint->ring_blocks, ring_blocks);
  Tensor next_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  next_aux.CreateTensor(std::array<int64_t, 2>{1, 1});
  next_aux.GetByteSpan().Zero();
  const std::array target_only{Dflash2Drafter::Feed{
      .request = peer, .aux_row_count = 1, .first_position = 24, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, target_only, proposals));
  EXPECT_TRUE(proposals.front().empty());
  EXPECT_TRUE(drafter.CanCapturePrefix(source, 24));
  EXPECT_FALSE(drafter.CanCapturePrefix(source, 23));
  EXPECT_FALSE(drafter.CanCapturePrefix(peer, 25));
  std::weak_ptr<const Dflash2PrefixCheckpoint> indexed_checkpoint = checkpoint;
  if (drafter.CanCapturePrefix(peer, 25)) {
    checkpoint.reset();
  }
  ASSERT_FALSE(indexed_checkpoint.expired());
  drafter.Release(peer);

  const std::array uninterrupted{Dflash2Drafter::Feed{
      .request = source, .aux_row_count = 1, .first_position = 24, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, uninterrupted, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  const auto expected = proposals.front();
  ASSERT_FALSE(expected.empty());
  EXPECT_EQ(expected.front(), 24);

  drafter.Release(source);
  const std::array remap_feed{Dflash2Drafter::Feed{
      .request = remap, .aux_row_count = 1, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, remap_feed, proposals));
  const std::array resumed{Dflash2Drafter::Feed{
      .request = restored, .prefix_checkpoint = checkpoint, .aux_row_count = 1, .first_position = 24, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, resumed, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  EXPECT_EQ(proposals.front(), expected);
  EXPECT_EQ(drafter.AdmissionMisses(), 0u);

  drafter.Release(remap);
  drafter.Release(restored);
  ASSERT_TRUE(drafter.Propose(next_aux, resumed, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  EXPECT_EQ(proposals.front(), expected);
  drafter.Release(restored);

  auto wrong_position = resumed;
  wrong_position.front().first_position = 23;
  const std::array with_peer{
      wrong_position.front(),
      Dflash2Drafter::Feed{
          .request = peer, .aux_row_count = 1, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true}};
  EXPECT_TRUE(drafter.Propose(next_aux, with_peer, proposals));
  EXPECT_TRUE(proposals.front().empty());
  EXPECT_FALSE(proposals.back().empty());
  const std::array second_peer{Dflash2Drafter::Feed{
      .request = extra, .aux_row_count = 1, .anchor_token = 14, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, second_peer, proposals));
  const std::array full_pool{
      Dflash2Drafter::Feed{
          .request = peer, .aux_row_count = 1, .first_position = 1, .anchor_token = 15, .draft_eligible = true, .wants_drafts = true},
      resumed.front()};
  EXPECT_TRUE(drafter.Propose(next_aux, full_pool, proposals));
  EXPECT_FALSE(proposals.front().empty());
  EXPECT_TRUE(proposals.back().empty());
  EXPECT_EQ(drafter.AdmissionMisses(), 1u);

  drafter.Release(extra);
  Tensor replacement_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  replacement_aux.CreateTensor(std::array<int64_t, 2>{2, 1});
  replacement_aux.GetByteSpan().Zero();
  auto with_replacement = full_pool;
  with_replacement.front().first_position = 2;
  with_replacement.back().aux_row_begin = 1;
  ASSERT_TRUE(drafter.Propose(replacement_aux, with_replacement, proposals));
  ASSERT_EQ(proposals.size(), 2u);
  ASSERT_FALSE(proposals.front().empty());
  EXPECT_EQ(proposals.front().front(), 2);
  EXPECT_EQ(proposals.back(), expected);
  EXPECT_EQ(drafter.AdmissionMisses(), 1u);

  drafter.ReleaseAll();
  auto alternate = resumed;
  alternate.front().request = remap;
  alternate.front().anchor_token = 13;
  alternate.front().aux_row_count = 2;
  Tensor alternate_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  alternate_aux.CreateTensor(std::array<int64_t, 2>{2, 1});
  alternate_aux.GetByteSpan().Zero();
  ASSERT_TRUE(drafter.Propose(alternate_aux, alternate, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  const auto alternate_expected = proposals.front();
  ASSERT_FALSE(alternate_expected.empty());
  ASSERT_NE(alternate_expected, expected);
  drafter.ReleaseAll();

  Tensor paired_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  paired_aux.CreateTensor(std::array<int64_t, 2>{3, 1});
  paired_aux.GetByteSpan().Zero();
  auto paired_alternate = alternate.front();
  paired_alternate.aux_row_begin = 1;
  const std::array paired{resumed.front(), paired_alternate};
  ASSERT_TRUE(drafter.Propose(paired_aux, paired, proposals));
  ASSERT_EQ(proposals.size(), 2u);
  EXPECT_EQ(proposals[0], expected);
  EXPECT_EQ(proposals[1], alternate_expected);
  drafter.ReleaseAll();

  auto missing_state = std::make_shared<Dflash2PrefixCheckpoint>();
  missing_state->token_count = checkpoint->token_count;
  missing_state->ring_blocks = checkpoint->ring_blocks;
  missing_state->shapes = checkpoint->shapes;
  missing_state->type = checkpoint->type;
  auto damaged_cache = MakeSnapshotCache(config);
  ASSERT_TRUE(damaged_cache->Allocate(missing_state, model->p_device_kvcache_));
  for (size_t layer = 0; layer < checkpoint->shapes.size(); ++layer) {
    Tensor copy{GetDeviceInterface(DeviceType::CPU), checkpoint->type};
    copy.CreateTensor(checkpoint->shapes[layer]);
    checkpoint->Read(layer, 0, copy, 0, copy.GetByteSpan().size());
    if (layer == 0) copy.GetByteSpan().Zero();
    missing_state->Write(layer, 0, copy, 0, copy.GetByteSpan().size());
  }
  drafter.ReleaseAll();
  auto damaged = resumed;
  damaged.front().prefix_checkpoint = missing_state;
  ASSERT_TRUE(drafter.Propose(next_aux, damaged, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  ASSERT_FALSE(proposals.front().empty());
  EXPECT_NE(proposals.front().front(), expected.front());

  drafter.ReleaseAll();
  ++missing_state->shapes.front().back();
  EXPECT_THROW(drafter.Propose(next_aux, damaged, proposals), std::logic_error);

  auto invalid = std::make_shared<Dflash2PrefixCheckpoint>();
  invalid->token_count = checkpoint->token_count;
  invalid->ring_blocks = checkpoint->ring_blocks;
  damaged.front().prefix_checkpoint = std::move(invalid);
  EXPECT_FALSE(drafter.Propose(next_aux, damaged, proposals));
  EXPECT_TRUE(proposals.front().empty());
}

INSTANTIATE_TEST_SUITE_P(RamAndDisk, Dflash2StorageRestoreTest, ::testing::Bool());

TEST(Dflash2ConfigTest, SnapshotRestoreIoFailurePreservesHealthyDraftContextAndAllowsRetry) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  ScopedSnapshotDirectory test_directory{"oga-dflash-io"};
  const auto& parent = test_directory.Path();
  auto& limits = config.engine.dynamic_batching->snapshot_cache;
  limits.ram_bytes = 0;
  limits.disk_bytes = 1024 * 1024;
  limits.directory = parent.string();
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  const size_t ring = Dflash2Drafter::PoolBlocks(config, 4, 1);
  auto storage = MakeSnapshotCache(config);
  Dflash2Drafter drafter{model, 4, ring * 2, 2};
  drafter.InitializeSnapshotCache(storage);
  int source_id = 0, restored_id = 0;
  auto* source = reinterpret_cast<Request*>(&source_id);
  auto* restored = reinterpret_cast<Request*>(&restored_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{8, 1});
  aux.GetByteSpan().Zero();
  std::vector<std::vector<int32_t>> proposals;
  const std::array initial{Dflash2Drafter::Feed{
      .request = source, .aux_row_count = 8, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(aux, initial, proposals));
  auto checkpoint = drafter.CapturePrefix(source, 8);
  ASSERT_NE(checkpoint, nullptr);
  const auto directory = fs_std::directory_iterator(parent)->path();
  fs_std::resize_file(directory / "payload", 0);

  Tensor next_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  next_aux.CreateTensor(std::array<int64_t, 2>{1, 1});
  next_aux.GetByteSpan().Zero();
  const std::array failed_restore{Dflash2Drafter::Feed{
      .request = restored, .prefix_checkpoint = checkpoint, .aux_row_count = 1, .first_position = 8, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, failed_restore, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  EXPECT_TRUE(proposals.front().empty());
  EXPECT_TRUE(drafter.CanCapturePrefix(source, 8));
  EXPECT_EQ(checkpoint->state, PrefixSnapshotCache::State::Evicted);
  const std::array healthy{Dflash2Drafter::Feed{
      .request = source, .aux_row_count = 1, .first_position = 8, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, healthy, proposals));
  ASSERT_EQ(proposals.size(), 1u);
  EXPECT_FALSE(proposals.front().empty());
  EXPECT_TRUE(drafter.CanCapturePrefix(source, 9));
  auto retried = drafter.CapturePrefix(source, 9);
  ASSERT_NE(retried, nullptr);
  retried.reset();
  EXPECT_TRUE(fs_std::remove(parent));
}

TEST(Dflash2ConfigTest, MissingWindowedPrefixRebuildsBeforeDraftingOrCheckpointing) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1};
  drafter.InitializeSnapshotCache(MakeSnapshotCache(config));
  int request_id = 0;
  auto* request = reinterpret_cast<Request*>(&request_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{4, 1});
  aux.GetByteSpan().Zero();
  std::vector<std::vector<int32_t>> proposals;
  for (size_t position = 24; position < 36; position += 4) {
    const std::array feeds{Dflash2Drafter::Feed{
        .request = request, .aux_row_count = 4, .first_position = position, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
    ASSERT_TRUE(drafter.Propose(aux, feeds, proposals));
    ASSERT_EQ(proposals.size(), 1u);
    if (position < 32) {
      EXPECT_TRUE(proposals.front().empty());
      EXPECT_FALSE(drafter.CanCapturePrefix(request, position + 4));
      EXPECT_EQ(drafter.CapturePrefix(request, position + 4), nullptr);
    } else {
      EXPECT_FALSE(proposals.front().empty());
      EXPECT_TRUE(drafter.CanCapturePrefix(request, position + 4));
      EXPECT_NE(drafter.CapturePrefix(request, position + 4), nullptr);
    }
  }
  drafter.ReleaseAll();
  const std::array restarted{Dflash2Drafter::Feed{
      .request = request, .aux_row_count = 4, .first_position = 64, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(aux, restarted, proposals));
  EXPECT_TRUE(proposals.front().empty());
  EXPECT_FALSE(drafter.CanCapturePrefix(request, 68));
}

TEST(Dflash2ConfigTest, CapturesAndRestoresExtendedWindowedPrefix) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  const size_t ring_blocks = Dflash2Drafter::PoolBlocks(config, 4, 1);
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, ring_blocks * 2, /*max_requests=*/2};
  drafter.InitializeSnapshotCache(MakeSnapshotCache(config));
  int source_id = 0, replay_id = 0;
  auto* source = reinterpret_cast<Request*>(&source_id);
  auto* replay = reinterpret_cast<Request*>(&replay_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{8, 1});
  std::vector<std::vector<int32_t>> proposals;

  for (size_t position = 0; position < 24; position += 8) {
    const std::array feeds{Dflash2Drafter::Feed{
        .request = source, .aux_row_count = 8, .first_position = position, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true}};
    ASSERT_TRUE(drafter.Propose(aux, feeds, proposals));
  }
  auto initial = drafter.CapturePrefix(source, 24);
  ASSERT_NE(initial, nullptr);
  initial.reset();
  const std::array extension{Dflash2Drafter::Feed{
      .request = source, .aux_row_count = 8, .first_position = 24, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(aux, extension, proposals));
  auto extended = drafter.CapturePrefix(source, 32);
  ASSERT_NE(extended, nullptr);

  Tensor next_aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  next_aux.CreateTensor(std::array<int64_t, 2>{1, 1});
  next_aux.GetByteSpan().Zero();
  const std::array uninterrupted{Dflash2Drafter::Feed{
      .request = source, .aux_row_count = 1, .first_position = 32, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, uninterrupted, proposals));
  const auto expected = proposals.front();
  ASSERT_FALSE(expected.empty());

  drafter.Release(source);
  const std::array restored{Dflash2Drafter::Feed{
      .request = replay, .prefix_checkpoint = extended, .aux_row_count = 1, .first_position = 32, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  ASSERT_TRUE(drafter.Propose(next_aux, restored, proposals));
  EXPECT_EQ(proposals.front(), expected);
  drafter.Release(replay);
  ASSERT_TRUE(drafter.Propose(next_aux, restored, proposals));
  EXPECT_EQ(proposals.front(), expected);
}

TEST(Dflash2ConfigTest, CapturesUniformShapesWithinBlockTableLimit) {
  EXPECT_TRUE(Dflash2GraphCaptureAllowed(true, true, 8, 8));
  EXPECT_FALSE(Dflash2GraphCaptureAllowed(true, false, 8, 8));
  EXPECT_FALSE(Dflash2GraphCaptureAllowed(false, true, 8, 8));
  EXPECT_FALSE(Dflash2GraphCaptureAllowed(true, true, 9, 8));
}

TEST(Dflash2ConfigTest, PinsTheBlockTableWidthOnlyWhenOptedInOrDeviceSelected) {
  // Generic Engine drafters (even with max_requests == 1) keep bucketed widths unless opted in.
  EXPECT_FALSE(Dflash2PinsBlockTableWidth(/*capture_enabled=*/true, /*windowed=*/true,
                                          /*pinned_policy=*/false, /*device_selection=*/false));
  EXPECT_TRUE(Dflash2PinsBlockTableWidth(true, true, /*pinned_policy=*/true, /*device_selection=*/false));
  EXPECT_TRUE(Dflash2PinsBlockTableWidth(true, true, /*pinned_policy=*/false, /*device_selection=*/true));
  EXPECT_FALSE(Dflash2PinsBlockTableWidth(false, true, true, true));
  EXPECT_FALSE(Dflash2PinsBlockTableWidth(true, false, true, true));

  constexpr size_t kBlock = 16;
  EXPECT_TRUE(Dflash2CapturesPinnedStep(/*drafts_wanted=*/true, /*num_ctx_rows=*/kBlock, kBlock,
                                        /*served=*/1, /*device_selection=*/true));
  EXPECT_FALSE(Dflash2CapturesPinnedStep(false, 1, kBlock, 1, true));
  EXPECT_FALSE(Dflash2CapturesPinnedStep(true, kBlock + 1, kBlock, 1, true));
  EXPECT_FALSE(Dflash2CapturesPinnedStep(true, 4 * kBlock, kBlock, /*served=*/4,
                                         /*device_selection=*/true, /*padded_batch=*/false));
  EXPECT_TRUE(Dflash2CapturesPinnedStep(true, 4 * kBlock, kBlock, /*served=*/4,
                                        /*device_selection=*/true, /*padded_batch=*/true));
  EXPECT_FALSE(Dflash2CapturesPinnedStep(true, 4 * kBlock + 1, kBlock, /*served=*/4,
                                         /*device_selection=*/true, /*padded_batch=*/true));
}

TEST(Dflash2ConfigTest, TrackedDsparkIngestsSampledTurnsAndResumesDrafting) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& dspark = config.model.dflash2;
  dspark.filename = "dspark.onnx";
  dspark.is_dspark = true;
  dspark.num_hidden_layers = 1;
  dspark.num_key_value_heads = 1;
  dspark.head_size = 1;
  dspark.block_size = 4;
  dspark.num_draft_tokens = 4;
  dspark.sliding_window = 0;

  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  Dflash2Drafter drafter{model, /*paged_block_size=*/4, /*num_blocks=*/6,
                         /*max_requests=*/1};

  int tracked_id = 0;
  int untracked_id = 0;
  auto* tracked = reinterpret_cast<Request*>(&tracked_id);
  auto* untracked = reinterpret_cast<Request*>(&untracked_id);
  auto* device = GetDeviceInterface(DeviceType::CPU);
  Tensor aux{device, Ort::TypeToTensorType<float>};
  const std::array<int64_t, 2> aux_shape{1, 1};
  aux.CreateTensor(aux_shape);
  std::vector<std::vector<int32_t>> drafts;

  const std::array initial{
      Dflash2Drafter::Feed{.request = tracked, .aux_row_count = 1, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true},
  };
  EXPECT_TRUE(drafter.Propose(aux, initial, drafts));
  ASSERT_EQ(drafts.size(), 1u);
  EXPECT_FALSE(drafts[0].empty());

  const std::array sampled{
      Dflash2Drafter::Feed{.request = tracked, .aux_row_count = 1, .first_position = 1, .anchor_token = 12, .draft_eligible = false, .wants_drafts = false},
  };
  EXPECT_TRUE(drafter.Propose(aux, sampled, drafts));
  ASSERT_EQ(drafts.size(), 1u);
  EXPECT_TRUE(drafts[0].empty());

  const std::array resumed{
      Dflash2Drafter::Feed{.request = tracked, .aux_row_count = 1, .first_position = 2, .anchor_token = 13, .draft_eligible = true, .wants_drafts = true},
  };
  EXPECT_TRUE(drafter.Propose(aux, resumed, drafts));
  ASSERT_EQ(drafts.size(), 1u);
  EXPECT_FALSE(drafts[0].empty());

  drafter.Release(tracked);
  const std::array ineligible{
      Dflash2Drafter::Feed{.request = untracked, .aux_row_count = 1, .anchor_token = 14, .draft_eligible = false, .wants_drafts = false},
  };
  EXPECT_FALSE(drafter.Propose(aux, ineligible, drafts));
  EXPECT_EQ(drafter.AdmissionMisses(), 0u);
  EXPECT_FALSE(drafter.Propose(aux, {}, drafts));
}

TEST(Dflash2ConfigTest, RequiresMatchingCacheTypes) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput("past_key_values.1.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                   {-1, 8, 2, 8});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresDynamicCachePoolDimension) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddInput("past_key_values.1.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                   {32, 8, 2, 8});
  drafter.AddOutput("present.1.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    {32, 8, 2, 8});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RejectsUnsupportedCacheType) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  for (int layer = 0; layer < 3; ++layer) {
    for (const auto* kind : {"key", "value"}) {
      drafter.AddInput("past_key_values." + std::to_string(layer) + "." + kind,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 8, 2, 8});
      drafter.AddOutput("present." + std::to_string(layer) + "." + kind,
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 8, 2, 8});
    }
  }
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresUniqueCacheBindings) {
  auto config = MakeDflash2Config();
  config.model.dflash2.inputs.past_value_names = config.model.dflash2.inputs.past_key_names;
  const auto [target, drafter] = MakeCompatibleMetadata();
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresUniqueRuntimeOutputNames) {
  auto config = MakeDflash2Config();
  config.model.dflash2.block_size = 9;
  config.model.dflash2.num_draft_tokens = 8;
  config.model.dflash2.head_size = 2;
  config.model.dflash2.outputs.scores = "present.0.key";
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddOutput("draft_candidate_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 8, 2});
  for (int layer = 0; layer < 3; ++layer) {
    for (const auto* kind : {"key", "value"}) {
      drafter.AddInput("past_key_values." + std::to_string(layer) + "." + kind,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 8, 2, 2});
      drafter.AddOutput("present." + std::to_string(layer) + "." + kind,
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 8, 2, 2});
    }
  }
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  config = MakeDflash2Config();
  config.model.dflash2.outputs.scores = config.model.dflash2.outputs.candidate_ids;
  std::tie(target, drafter) = MakeCompatibleMetadata();
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresMatchingPagedBlockSize) {
  const auto config = MakeDflash2Config();
  const auto [target, drafter] = MakeCompatibleMetadata();
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 16),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresMatchingLatticeGeometry) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddOutput("draft_candidate_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1, 4, 2});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RequiresDynamicMatchingLatticeBatchDimension) {
  const auto config = MakeDflash2Config();
  auto [target, drafter] = MakeCompatibleMetadata();
  drafter.AddOutput("draft_candidate_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {4, 3, 2});
  drafter.AddOutput("draft_scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {4, 3, 2, 2});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);

  std::tie(target, drafter) = MakeCompatibleMetadata();
  drafter.AddOutput("draft_scores", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-2, 3, 2, 2});
  EXPECT_THROW(ValidateDflash2ModelCompatibility(config, target, drafter, 8), std::runtime_error);
}

TEST(Dflash2ConfigTest, RejectsInvalidCachePoolGeometry) {
  const auto config = MakeDflash2Config();
  EXPECT_THROW(Dflash2Drafter::PoolBlocks(config, 0, 3), std::runtime_error);
  EXPECT_THROW(Dflash2Drafter::PoolBlocks(config, 8, std::numeric_limits<size_t>::max()),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, CapsDraftWidthBySessionAndTurnLimits) {
  EXPECT_EQ(Dflash2DraftWidth(7, 5, 8, 10, 9), 1u);
  EXPECT_EQ(Dflash2DraftWidth(7, 5, 8, 20, 3), 2u);
  EXPECT_EQ(Dflash2DraftWidth(7, 5, 8, 20, 1), 0u);
  EXPECT_EQ(Dflash2DraftWidth(7, 5, 9, 10, 9), 0u);
}

TEST(Dflash2ConfigTest, GraphBlockTableLimitIncludesWorstCaseQuerySpill) {
  EXPECT_EQ(Dflash2GraphBlockTableColumnLimit(/*context_length=*/1024,
                                              /*paged_block_size=*/128,
                                              /*query_block_size=*/8),
            9u);
  EXPECT_EQ(Dflash2GraphBlockTableColumnLimit(/*context_length=*/1024,
                                              /*paged_block_size=*/128,
                                              /*query_block_size=*/129),
            10u);
}

TEST(Dflash2ConfigTest, ReusesProposalBufferUntilAStepOutgrowsIt) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  constexpr auto type = Ort::TypeToTensorType<int32_t>;
  std::unique_ptr<Tensor> slot;

  Dflash2StepTensor(slot, device, type, {2, 4});
  EXPECT_EQ(slot->GetElementCount(), 8u);
  const void* buffer = slot->buffer_;
  ASSERT_NE(buffer, nullptr);

  // A narrower step reshapes a view over the same buffer instead of allocating.
  Dflash2StepTensor(slot, device, type, {1, 3});
  EXPECT_EQ(slot->GetElementCount(), 3u);
  EXPECT_EQ(slot->GetShape(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(slot->buffer_, buffer);

  // Tensor rejects a static shape larger than its buffer, so growth must start a new one.
  EXPECT_NO_THROW(Dflash2StepTensor(slot, device, type, {4, 8}));
  EXPECT_EQ(slot->GetElementCount(), 32u);
  const void* grown = slot->buffer_;

  Dflash2StepTensor(slot, device, type, {2, 4});
  EXPECT_EQ(slot->buffer_, grown);
}

TEST(Dflash2ConfigTest, ReportsWhenAProposalBufferMoves) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  constexpr auto type = Ort::TypeToTensorType<int32_t>;
  std::unique_ptr<Tensor> slot;

  // A CUDA graph records the address it was captured against, so the caller has to learn about
  // every move to stop replaying a graph that now points at a freed buffer.
  bool reallocated = false;
  Dflash2StepTensor(slot, device, type, {2, 4}, &reallocated);
  EXPECT_TRUE(reallocated);
  const void* buffer = slot->buffer_;

  reallocated = false;
  Dflash2StepTensor(slot, device, type, {1, 3}, &reallocated);
  EXPECT_FALSE(reallocated);

  std::unique_ptr<Tensor> displaced;
  Dflash2StepTensor(slot, device, type, {4, 8}, &reallocated, &displaced);
  EXPECT_TRUE(reallocated);
  ASSERT_NE(displaced, nullptr);
  EXPECT_EQ(displaced->buffer_, buffer);

  reallocated = false;
  Dflash2StepTensor(slot, device, type, {2, 4}, &reallocated);
  EXPECT_FALSE(reallocated);
}

TEST(Dflash2ConfigTest, FailedReplacementPreservesTheLiveProposalBuffer) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  std::unique_ptr<Tensor> slot;
  Dflash2StepTensor(slot, device, Ort::TypeToTensorType<int32_t>, {2, 4});
  const void* buffer = slot->buffer_;

  // The type change stages a replacement, while the invalid dimension makes CreateTensor fail.
  EXPECT_ANY_THROW(
      Dflash2StepTensor(slot, device, Ort::TypeToTensorType<float>, {0, -1}));
  EXPECT_EQ(slot->GetType(), Ort::TypeToTensorType<int32_t>);
  EXPECT_EQ(slot->buffer_, buffer);
}

TEST(Dflash2ConfigTest, AmortizesProposalBufferGrowth) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  constexpr auto type = Ort::TypeToTensorType<int32_t>;
  std::unique_ptr<Tensor> slot;

  Dflash2StepTensor(slot, device, type, {2, 4});
  // A full-attention drafter's block table gains one column every `block_size` committed tokens,
  // so growth doubles the buffer instead of tracking the shape exactly.
  Dflash2StepTensor(slot, device, type, {2, 5});
  const void* grown = slot->buffer_;
  ASSERT_NE(grown, nullptr);

  Dflash2StepTensor(slot, device, type, {2, 6});
  EXPECT_EQ(slot->buffer_, grown);
  Dflash2StepTensor(slot, device, type, {2, 8});
  EXPECT_EQ(slot->buffer_, grown);
  EXPECT_EQ(slot->GetElementCount(), 16u);
}

TEST(Dflash2ConfigTest, ReusesProposalBufferForAnEmptyStep) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  constexpr auto type = Ort::TypeToTensorType<int32_t>;
  std::unique_ptr<Tensor> slot;

  // A step can serve feeds that carry a query block but no context rows.
  EXPECT_NO_THROW(Dflash2StepTensor(slot, device, type, {0, 64}));
  EXPECT_EQ(slot->GetElementCount(), 0u);
  EXPECT_NO_THROW(Dflash2StepTensor(slot, device, type, {2, 64}));
  EXPECT_EQ(slot->GetElementCount(), 128u);
}

TEST(Dflash2ConfigTest, RejectsProposalShapesThatOverflow) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  std::unique_ptr<Tensor> slot;
  const int64_t huge = std::numeric_limits<int64_t>::max();
  EXPECT_THROW(Dflash2StepTensor(slot, device, Ort::TypeToTensorType<int32_t>, {huge, huge}),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, ReplacesProposalBufferWhenTheElementTypeChanges) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  std::unique_ptr<Tensor> slot;

  Dflash2StepTensor(slot, device, Ort::TypeToTensorType<int32_t>, {8});
  // A static Tensor keeps the type it was constructed with, so reusing the buffer for another type
  // would silently hand the session the wrong element type.
  Dflash2StepTensor(slot, device, Ort::TypeToTensorType<float>, {4});
  EXPECT_EQ(slot->GetType(), Ort::TypeToTensorType<float>);
  EXPECT_EQ(slot->GetElementCount(), 4u);
}

TEST(Dflash2ConfigTest, JoinsEligibleTurnsAtZeroOrWithWindowedContext) {
  EXPECT_TRUE(Dflash2CanJoin(/*draft_eligible=*/true, /*first_position=*/0));
  EXPECT_FALSE(Dflash2CanJoin(/*draft_eligible=*/false, /*first_position=*/0));
  EXPECT_FALSE(Dflash2CanJoin(/*draft_eligible=*/true, /*first_position=*/1));
  EXPECT_TRUE(Dflash2CanJoin(/*draft_eligible=*/true, /*first_position=*/1, /*context_window=*/12));
  EXPECT_FALSE(Dflash2CanJoin(/*draft_eligible=*/false, /*first_position=*/1, /*context_window=*/12));
}

class PrefixSnapshotTransferTest : public ::testing::TestWithParam<bool> {};

TEST_P(PrefixSnapshotTransferTest, RemapsSelectedBlocksAndPreservesUntouchedBytes) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, GetParam()};
  PrefixSnapshotCache storage{{0, 12, 0}, 1};
  constexpr auto type = Ort::TypeToTensorType<uint8_t>;
  auto checkpoint = std::make_shared<PrefixSnapshotCache::Entry>();
  checkpoint->shapes = {{3, 4}};
  checkpoint->type = type;
  ASSERT_TRUE(storage.Allocate(checkpoint, &device));
  Tensor source{&device, type}, restored{&device, type};
  source.CreateTensor(std::array<int64_t, 2>{6, 4});
  restored.CreateTensor(std::array<int64_t, 2>{5, 4});
  std::array<uint8_t, 24> values{};
  std::iota(values.begin(), values.end(), uint8_t{1});
  source.GetByteSpan().CopyFromCpu(values);
  std::memset(restored.GetMutableRawData(), 99, 20);
  const std::array<int32_t, 3> original{4, 1, 3}, relocated{2, 0, 4};
  for (size_t block = 0; block < original.size(); ++block) {
    checkpoint->Write(0, block * 4, source, original[block] * 4, 4);
    checkpoint->Read(0, block * 4, restored, relocated[block] * 4, 4);
  }
  EXPECT_EQ(device.downloaded_bytes, GetParam() ? 12u : 0u);
  EXPECT_EQ(device.uploaded_bytes, GetParam() ? 12u : 0u);
  const auto* copied = restored.GetData<uint8_t>();
  for (size_t block = 0; block < original.size(); ++block) {
    for (size_t byte = 0; byte < 4; ++byte) {
      EXPECT_EQ(copied[relocated[block] * 4 + byte], values[original[block] * 4 + byte]);
    }
  }
  for (size_t offset : {4u, 5u, 6u, 7u, 12u, 13u, 14u, 15u}) {
    EXPECT_EQ(copied[offset], 99);
  }
  EXPECT_THROW(checkpoint->Write(0, 0, source, 24, 4), std::out_of_range);
  EXPECT_EQ(device.downloaded_bytes, GetParam() ? 12u : 0u);
}

INSTANTIATE_TEST_SUITE_P(CpuAndHostTransfers, PrefixSnapshotTransferTest, ::testing::Bool());

TEST(Dflash2ConfigTest, OptionalSnapshotPublicationUsesSpareCapacityWithoutEviction) {
  auto* device = GetDeviceInterface(DeviceType::CPU);
  for (const auto& [bytes, max_entries, component_entries] :
       {std::tuple<size_t, size_t, size_t>{16, 2, 2}, {32, 1, 2}, {32, 2, 1}, {32, 2, 2}}) {
    SCOPED_TRACE(bytes);
    SCOPED_TRACE(max_entries);
    SCOPED_TRACE(component_entries);
    PrefixSnapshotCache storage{{0, bytes, 0}, max_entries};
    const auto make_entry = [] {
      auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
      entry->type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
      entry->shapes = {{16}};
      return entry;
    };
    auto earlier = make_entry();
    ASSERT_TRUE(storage.Allocate(earlier, device, "window", component_entries, true));
    auto terminal = make_entry();
    const bool spare = bytes == 32 && max_entries == 2 && component_entries == 2;
    EXPECT_EQ(storage.Allocate(terminal, device, "window", component_entries, true), spare);
    EXPECT_EQ(earlier->state, PrefixSnapshotCache::State::Resident);
    EXPECT_EQ(storage.Used()[1], spare ? 32u : 16u);
    if (!spare) {
      ASSERT_TRUE(storage.Allocate(terminal, device, "window", component_entries));
      EXPECT_EQ(earlier->state, PrefixSnapshotCache::State::Evicted);
    }
  }
}

TEST(Dflash2ConfigTest, HostSnapshotProtectsLeasesAndOutlivesDrafter) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  auto* cpu = model->p_device_kvcache_;
  CheckpointAllocationDevice device{*cpu, true};
  std::shared_ptr<const Dflash2PrefixCheckpoint> checkpoint;
  std::weak_ptr<void> memory;
  {
    Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1};
    drafter.InitializeSnapshotCache(MakeSnapshotCache(config));
    int request_id{};
    auto* request = reinterpret_cast<Request*>(&request_id);
    Tensor aux{cpu, Ort::TypeToTensorType<float>};
    aux.CreateTensor(std::array<int64_t, 2>{8, 1});
    aux.GetByteSpan().Zero();
    const std::array feeds{Dflash2Drafter::Feed{
        .request = request, .aux_row_count = 8, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true}};
    std::vector<std::vector<int32_t>> drafts;
    ASSERT_TRUE(drafter.Propose(aux, feeds, drafts));
    model->p_device_kvcache_ = &device;
    device.fail_host_allocation = true;
    EXPECT_THROW(drafter.CapturePrefix(request, 8), std::bad_alloc);
    device.fail_host_allocation = false;
    checkpoint = drafter.CapturePrefix(request, 8);
    ASSERT_NE(checkpoint, nullptr);
    ASSERT_EQ(checkpoint->caches.size(), 2u);
    EXPECT_EQ(checkpoint->caches.front()->p_device_->GetType(), DeviceType::CPU);
    memory = checkpoint->block;
    const auto* address = checkpoint->block.get();
    const auto allocations = device.host_allocations;
    auto lease = checkpoint;
    EXPECT_EQ(drafter.CapturePrefix(request, 8), nullptr);
    lease.reset();
    checkpoint = drafter.CapturePrefix(request, 8);
    ASSERT_NE(checkpoint, nullptr);
    EXPECT_EQ(checkpoint->block.get(), address);
    EXPECT_EQ(device.host_allocations, allocations);
    memory = checkpoint->block;
    model->p_device_kvcache_ = cpu;
  }
  EXPECT_FALSE(memory.expired());
  EXPECT_NE(checkpoint->caches.front()->GetRawData(), nullptr);
  checkpoint.reset();
  EXPECT_TRUE(memory.expired());
}

TEST(Dflash2ConfigTest, SnapshotProducersShareCountBudgetAndLeaseProtection) {
  auto config = MakeDflash2Config();
  config.config_path = fs::path{MODEL_PATH "engine/synthetic-dspark"};
  config.engine.dynamic_batching->max_snapshots = 1;
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2.onnx";
  draft.num_hidden_layers = 1;
  draft.num_key_value_heads = 1;
  draft.head_size = 1;
  draft.block_size = 4;
  draft.num_draft_tokens = 3;
  draft.selector_top_k = 2;
  draft.sliding_window = 8;
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  const size_t pool_blocks = Dflash2Drafter::PoolBlocks(config, 4, 1);
  Dflash2Drafter first{model, 4, pool_blocks, 1};
  Dflash2Drafter second{model, 4, pool_blocks, 1};
  auto cache = MakeSnapshotCache(config);
  EXPECT_THROW(first.InitializeSnapshotCache(nullptr), std::invalid_argument);
  first.InitializeSnapshotCache(cache);
  second.InitializeSnapshotCache(cache);
  EXPECT_THROW(first.InitializeSnapshotCache(cache), std::logic_error);
  int first_id{}, second_id{};
  auto* first_request = reinterpret_cast<Request*>(&first_id);
  auto* second_request = reinterpret_cast<Request*>(&second_id);
  Tensor aux{GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<float>};
  aux.CreateTensor(std::array<int64_t, 2>{8, 1});
  aux.GetByteSpan().Zero();
  const std::array first_feeds{Dflash2Drafter::Feed{
      .request = first_request, .aux_row_count = 8, .anchor_token = 11, .draft_eligible = true, .wants_drafts = true}};
  const std::array second_feeds{Dflash2Drafter::Feed{
      .request = second_request, .aux_row_count = 8, .anchor_token = 12, .draft_eligible = true, .wants_drafts = true}};
  std::vector<std::vector<int32_t>> proposals;
  ASSERT_TRUE(first.Propose(aux, first_feeds, proposals));
  ASSERT_TRUE(second.Propose(aux, second_feeds, proposals));
  auto checkpoint = first.CapturePrefix(first_request, 8);
  ASSERT_NE(checkpoint, nullptr);
  ASSERT_EQ(checkpoint->caches.size(), 2u);
  auto lease = checkpoint;
  EXPECT_EQ(second.CapturePrefix(second_request, 8), nullptr);
  EXPECT_EQ(cache->Used(), (std::array<size_t, 3>{0, checkpoint->bytes, 0}));
  const auto* address = checkpoint->caches.front()->GetRawData();
  lease.reset();
  auto replacement = second.CapturePrefix(second_request, 8);
  ASSERT_NE(replacement, nullptr);
  ASSERT_EQ(replacement->caches.size(), 2u);
  EXPECT_EQ(checkpoint->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(replacement->caches.front()->GetRawData(), address);
  EXPECT_EQ(cache->Used(), (std::array<size_t, 3>{0, replacement->bytes, 0}));
}

namespace {

std::shared_ptr<PrefixSnapshotCache::Entry> MakeStorageEntry(PrefixSnapshotCache& cache,
                                                             DeviceInterface* device,
                                                             std::string_view component = {},
                                                             size_t component_limit =
                                                                 std::numeric_limits<size_t>::max(),
                                                             bool preserve_existing = false) {
  auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
  entry->shapes = {{16}};
  entry->type = Ort::TypeToTensorType<uint8_t>;
  if (!cache.Allocate(entry, device, component, component_limit, preserve_existing)) return nullptr;
  Tensor source{GetDeviceInterface(DeviceType::CPU), entry->type};
  source.CreateTensor(std::array<int64_t, 1>{32});
  std::array<uint8_t, 32> values{};
  std::iota(values.begin(), values.end(), uint8_t{1});
  source.GetByteSpan().CopyFromCpu(values);
  entry->Write(0, 0, source, 7, 16);
  device->Synchronize();
  return entry;
}

void CheckStorageEntry(const PrefixSnapshotCache::Entry& entry) {
  Tensor restored{GetDeviceInterface(DeviceType::CPU), entry.type};
  restored.CreateTensor(std::array<int64_t, 1>{32});
  std::memset(restored.GetMutableRawData(), 99, 32);
  entry.Read(0, 0, restored, 5, 16);
  const auto* bytes = restored.GetData<uint8_t>();
  for (size_t index = 0; index < 32; ++index) {
    EXPECT_EQ(bytes[index], index >= 5 && index < 21 ? index + 3 : 99);
  }
}

}  // namespace

TEST(PrefixSnapshotCacheTest, ZeroAndUndersizedBudgetsRefuseStorage) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache disabled{{0, 0, 0}, 8};
  EXPECT_EQ(MakeStorageEntry(disabled, cpu), nullptr);
  PrefixSnapshotCache undersized{{0, 15, 15}, 8};
  EXPECT_EQ(MakeStorageEntry(undersized, cpu), nullptr);
  PrefixSnapshotCache no_entries{{0, 1024, 1024}, 0};
  EXPECT_EQ(MakeStorageEntry(no_entries, cpu), nullptr);
  PrefixSnapshotCache invalid_vram{{16, 0, 0}, 1};
  EXPECT_THROW(MakeStorageEntry(invalid_vram, cpu), std::runtime_error);
}

TEST(PrefixSnapshotCacheTest, DiagnosticsReportTierMovesAndLeasedCapacityOnlyWhenEnabled) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  for (bool enabled : {false, true}) {
    const auto previous_logging = g_log;
    SetLogBool("enabled", enabled);
    testing::internal::CaptureStderr();
    PrefixSnapshotCache cache{{16, 16, 16}, 8};
    auto first = MakeStorageEntry(cache, &device);
    auto second = MakeStorageEntry(cache, &device);
    auto third = MakeStorageEntry(cache, &device);
    auto fourth = MakeStorageEntry(cache, &device);
    auto second_lease = second;
    auto third_lease = third;
    auto fourth_lease = fourth;
    auto refused = MakeStorageEntry(cache, &device);
    const auto log = testing::internal::GetCapturedStderr();
    g_log = previous_logging;
    EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
    EXPECT_EQ(refused, nullptr);
    CheckStorageEntry(*second_lease);
    CheckStorageEntry(*third_lease);
    CheckStorageEntry(*fourth_lease);
    if (!enabled) {
      EXPECT_EQ(log.find("engine_snapshot_cache"), std::string::npos);
      continue;
    }
    EXPECT_NE(log.find("action=configured"), std::string::npos);
    EXPECT_NE(log.find("action=demoted reason=tier_capacity tier=1 bytes=16"), std::string::npos);
    EXPECT_NE(log.find("action=demoted reason=tier_capacity tier=2 bytes=16"), std::string::npos);
    EXPECT_NE(log.find("action=move_staged"), std::string::npos);
    EXPECT_NE(log.find("used_vram_bytes=16 used_ram_bytes=16 used_disk_bytes=16"), std::string::npos);
    EXPECT_NE(log.find("limit_vram_bytes=16 limit_ram_bytes=16 limit_disk_bytes=16"), std::string::npos);
    EXPECT_NE(log.find("action=evicted reason=tier_capacity"), std::string::npos);
    EXPECT_NE(log.find("action=refused reason=tier_capacity_leased"), std::string::npos);
    EXPECT_NE(log.find("elapsed_us="), std::string::npos);
  }
}

TEST(PrefixSnapshotCacheTest, DiagnosticsDistinguishBudgetAndCountRefusals) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  const auto previous_logging = g_log;
  SetLogBool("enabled", true);
  testing::internal::CaptureStderr();
  PrefixSnapshotCache undersized{{0, 15, 0}, 8};
  auto too_large = MakeStorageEntry(undersized, cpu);
  PrefixSnapshotCache count_limited{{0, 64, 0}, 1};
  auto first = MakeStorageEntry(count_limited, cpu, "dflash2", 1);
  auto lease = first;
  auto component_refused = MakeStorageEntry(count_limited, cpu, "dflash2", 1);
  auto shared_refused = MakeStorageEntry(count_limited, cpu, "other");
  lease.reset();
  auto replacement = MakeStorageEntry(count_limited, cpu, "other");
  const auto log = testing::internal::GetCapturedStderr();
  g_log = previous_logging;
  EXPECT_EQ(too_large, nullptr);
  EXPECT_EQ(component_refused, nullptr);
  EXPECT_EQ(shared_refused, nullptr);
  ASSERT_NE(replacement, nullptr);
  CheckStorageEntry(*replacement);
  EXPECT_NE(log.find("action=refused reason=payload_exceeds_tiers"), std::string::npos);
  EXPECT_NE(log.find("action=refused reason=component_count_leased"), std::string::npos);
  EXPECT_NE(log.find("action=refused reason=shared_count_leased"), std::string::npos);
  EXPECT_NE(log.find("action=reused reason=count"), std::string::npos);
}

TEST(PrefixSnapshotCacheTest, WebGpuIgnoresByteBudgetsButProtectsLeasesAndCountLimits) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, DeviceType::WEBGPU};
  for (const auto limits : {std::array<size_t, 3>{0, 0, 0}, std::array<size_t, 3>{1, 1, 1}}) {
    PrefixSnapshotCache cache{limits, 2};
    auto first = MakeStorageEntry(cache, &device, "dflash2", 1);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Vram);
    EXPECT_EQ(first->caches.front()->p_device_, &device);
    CheckStorageEntry(*first);
    auto lease = first;
    EXPECT_EQ(MakeStorageEntry(cache, &device, "dflash2", 1), nullptr);
    lease.reset();
    auto replacement = MakeStorageEntry(cache, &device, "dflash2", 1);
    ASSERT_NE(replacement, nullptr);
    EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
    CheckStorageEntry(*replacement);

    auto other = MakeStorageEntry(cache, &device, "other");
    ASSERT_NE(other, nullptr);
    auto third = MakeStorageEntry(cache, &device, "third");
    ASSERT_NE(third, nullptr);
    EXPECT_EQ(replacement->state, PrefixSnapshotCache::State::Evicted);
    EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{32, 0, 0}));
  }
  PrefixSnapshotCache no_entries{{1, 1, 1}, 0};
  EXPECT_EQ(MakeStorageEntry(no_entries, &device), nullptr);
  PrefixSnapshotCache cache{{0, 0, 0}, 1};
  EXPECT_EQ(MakeStorageEntry(cache, &device, "dflash2", 0), nullptr);
}

TEST(PrefixSnapshotCacheTest, WebGpuRangedCopiesPreserveBufferHandles) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, DeviceType::WEBGPU};
  PrefixSnapshotCache cache{{0, 0, 0}, 1};
  auto entry = MakeStorageEntry(cache, &device);
  ASSERT_NE(entry, nullptr);
  Tensor source{&device, Ort::TypeToTensorType<uint8_t>};
  Tensor destination{&device, Ort::TypeToTensorType<uint8_t>};
  source.CreateTensor(std::array<int64_t, 1>{32});
  destination.CreateTensor(std::array<int64_t, 1>{32});
  std::iota(source.GetMutableData<uint8_t>(), source.GetMutableData<uint8_t>() + 32, uint8_t{1});
  std::memset(destination.GetMutableRawData(), 99, 32);
  device.wrapped_memory.clear();
  entry->Write(0, 3, source, 7, 8);
  entry->Read(0, 3, destination, 5, 8);
  for (void* memory : device.wrapped_memory) {
    EXPECT_TRUE(memory == source.GetMutableRawData() ||
                memory == destination.GetMutableRawData() ||
                memory == entry->caches.front()->GetMutableRawData());
  }
  const auto* bytes = destination.GetData<uint8_t>();
  for (size_t index = 0; index < 32; ++index) {
    EXPECT_EQ(bytes[index], index >= 5 && index < 13 ? index + 3 : 99);
  }
}

TEST(PrefixSnapshotCacheTest, WebGpuBatchesBlockCopiesOncePerBackingBuffer) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, DeviceType::WEBGPU};
  PrefixSnapshotCache cache{{0, 0, 0}, 1};
  auto entry = MakeStorageEntry(cache, &device);
  ASSERT_NE(entry, nullptr);
  Tensor source{&device, Ort::TypeToTensorType<uint8_t>};
  Tensor destination{&device, Ort::TypeToTensorType<uint8_t>};
  source.CreateTensor(std::array<int64_t, 1>{32});
  destination.CreateTensor(std::array<int64_t, 1>{32});
  std::iota(source.GetMutableData<uint8_t>(), source.GetMutableData<uint8_t>() + 32, uint8_t{1});
  std::memset(destination.GetMutableRawData(), 99, 32);
  const std::array ranges{PrefixSnapshotCache::Entry::Range{0, 16, 8},
                          PrefixSnapshotCache::Entry::Range{8, 0, 8}};
  device.buffer_downloads = device.buffer_uploads = 0;
  entry->Write(0, source, ranges);
  EXPECT_EQ(device.buffer_downloads, 1u);
  EXPECT_EQ(device.buffer_uploads, 1u);
  device.buffer_downloads = device.buffer_uploads = 0;
  entry->Read(0, destination, ranges);
  EXPECT_EQ(device.buffer_downloads, 2u);
  EXPECT_EQ(device.buffer_uploads, 1u);
  const auto* values = destination.GetData<uint8_t>();
  for (size_t index = 0; index < 32; ++index) {
    EXPECT_EQ(values[index], index < 8 || (index >= 16 && index < 24) ? index + 1 : 99);
  }
}

TEST(PrefixSnapshotCacheTest, DiskBatchesRemappedBlocksAcrossTransferBufferBoundaries) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  constexpr size_t block_bytes = 4096, blocks = 513, bytes = block_bytes * blocks;
  PrefixSnapshotCache cache{{0, 0, bytes}, 1};
  auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
  entry->shapes = {{static_cast<int64_t>(bytes)}};
  entry->type = Ort::TypeToTensorType<uint8_t>;
  ASSERT_TRUE(cache.Allocate(entry, &device));
  Tensor source{&device, entry->type};
  Tensor destination{&device, entry->type};
  source.CreateTensor(std::array<int64_t, 1>{static_cast<int64_t>(bytes + 32)});
  destination.CreateTensor(source.GetShape());
  std::iota(source.GetMutableData<uint8_t>(), source.GetMutableData<uint8_t>() + bytes + 32, uint8_t{1});
  std::memset(destination.GetMutableRawData(), 99, bytes + 32);
  std::vector<PrefixSnapshotCache::Entry::Range> ranges;
  for (size_t block = 0; block < blocks; ++block) {
    ranges.push_back({block * block_bytes, (blocks - block - 1) * block_bytes + 16, block_bytes});
  }
  entry->Write(0, source, ranges);
  entry->Flush();
  EXPECT_EQ(device.downloaded_bytes, bytes);
  EXPECT_EQ(device.synchronizations, 3u);
  device.synchronizations = 0;
  entry->Read(0, destination, ranges);
  EXPECT_EQ(device.uploaded_bytes, bytes);
  EXPECT_EQ(device.synchronizations, 3u);
  EXPECT_TRUE(std::equal(source.GetData<uint8_t>() + 16, source.GetData<uint8_t>() + bytes + 16,
                         destination.GetData<uint8_t>() + 16));
  for (size_t index = 0; index < 16; ++index) {
    EXPECT_EQ(destination.GetData<uint8_t>()[index], 99);
    EXPECT_EQ(destination.GetData<uint8_t>()[bytes + 16 + index], 99);
  }
}

TEST(PrefixSnapshotCacheTest, LegacyDeviceStorageReusesSnapshotsWithoutTierBudgets) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  for (const bool cuda : {false, true}) {
    CheckpointAllocationDevice device{*cpu, cuda};
    PrefixSnapshotCache cache{{0, 0, 0}, 1, {}, true};
    auto first = MakeStorageEntry(cache, &device);
    ASSERT_NE(first, nullptr);
    CheckStorageEntry(*first);
    auto replacement = MakeStorageEntry(cache, &device);
    ASSERT_NE(replacement, nullptr);
    EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
    CheckStorageEntry(*replacement);
    EXPECT_EQ(device.host_allocations, 0u);
  }
}

TEST(PrefixSnapshotCacheTest, ACudaSnapshotTakesOverTheBlockOfThePreviousOneIfItFits) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  constexpr int64_t kib = 1024;
  for (const bool vram : {false, true}) {
    SCOPED_TRACE(vram);
    CheckpointAllocationDevice device{*cpu, true};
    PrefixSnapshotCache cache{{vram ? size_t{1} << 20 : 0, vram ? 0 : size_t{1} << 20, 0}, 1};
    const size_t tier = vram ? 0 : 1;
    std::shared_ptr<PrefixSnapshotCache::Entry> previous;
    const auto capture = [&](std::vector<std::vector<int64_t>> shapes, bool takes_over, int64_t used) {
      auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
      entry->type = Ort::TypeToTensorType<uint8_t>;
      entry->shapes = std::move(shapes);
      const void* block = previous ? previous->block.get() : nullptr;
      const std::weak_ptr<void> owner = previous ? previous->block : nullptr;
      ASSERT_TRUE(cache.Allocate(entry, &device));
      EXPECT_EQ(block != nullptr && !owner.expired() && entry->block.get() == block, takes_over);
      EXPECT_EQ(cache.Used()[tier], static_cast<size_t>(used));
      if (previous) {
        EXPECT_EQ(previous->state, PrefixSnapshotCache::State::Evicted);
      }
      // Every tensor has a place of its own.
      for (size_t layer = 0; layer < entry->shapes.size(); ++layer) {
        Tensor source{cpu, entry->type};
        source.CreateTensor(std::array<int64_t, 1>{1});
        *source.GetMutableData<uint8_t>() = static_cast<uint8_t>(layer + 1);
        for (const int64_t offset : {int64_t{0}, entry->shapes[layer][0] - 1})
          entry->Write(layer, static_cast<size_t>(offset), source, 0, 1);
      }
      for (size_t layer = 0; layer < entry->shapes.size(); ++layer) {
        const auto stored = entry->caches[layer]->GetByteSpan().CpuSpan();
        ASSERT_EQ(stored.size(), static_cast<size_t>(entry->shapes[layer][0]));
        EXPECT_EQ(stored.front(), layer + 1);
        EXPECT_EQ(stored.back(), layer + 1);
        EXPECT_TRUE(stored.size() < 64 * kib || reinterpret_cast<uintptr_t>(stored.data()) % 256 ==
                                                    reinterpret_cast<uintptr_t>(entry->block.get()) % 256);
      }
      previous = std::move(entry);
    };
    constexpr int64_t first = 256 + 70 * kib + 256 + 80 * kib;
    capture({{100}, {70 * kib}, {3}, {80 * kib}}, false, first);
    capture({{100}, {60 * kib}, {3}, {64 * kib}, {5}}, true, first);
    capture({{first + 1}}, false, first + 1);  // too long for the block
    capture({{first / 4 + 1}}, true, first + 1);
    capture({{first / 4 - 1}}, false, first / 4 - 1);  // too short for so much memory
  }
}

TEST(PrefixSnapshotCacheTest, ACudaSnapshotDoesNotFollowThePreviousOneToHostMemoryWithoutNeed) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  for (const bool device_is_full : {false, true}) {
    SCOPED_TRACE(device_is_full);
    PrefixSnapshotCache cache{{64, 64, 0}, 1};
    auto previous = MakeStorageEntry(cache, &device);
    ASSERT_NE(previous, nullptr);
    ASSERT_TRUE(cache.SetDeviceMemoryLimit(0, &device));
    ASSERT_EQ(previous->tier, PrefixSnapshotCache::Tier::Ram);
    if (!device_is_full) {
      ASSERT_TRUE(cache.SetDeviceMemoryLimit(64, &device));
    }
    auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
    entry->type = Ort::TypeToTensorType<uint8_t>;
    entry->shapes = {{8}, {4}};
    ASSERT_TRUE(cache.Allocate(entry, &device));
    EXPECT_EQ(entry->tier, device_is_full ? PrefixSnapshotCache::Tier::Ram : PrefixSnapshotCache::Tier::Vram);
    EXPECT_EQ(cache.Used(), (device_is_full ? std::array<size_t, 3>{0, 16, 0} : std::array<size_t, 3>{12, 0, 0}));
  }
}

TEST(PrefixSnapshotCacheTest, DeviceMemoryCapBoundsResidentStorageAndCompatibleReuse) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 0, 0}, 1, {}, true};
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(16, cpu));
  auto first = MakeStorageEntry(cache, cpu);
  ASSERT_NE(first, nullptr);
  auto replacement = MakeStorageEntry(cache, cpu);
  ASSERT_NE(replacement, nullptr);
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(cache.Used()[0], 16u);
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(15, cpu));
  EXPECT_EQ(replacement->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(MakeStorageEntry(cache, cpu), nullptr);
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(0, cpu));
  EXPECT_EQ(MakeStorageEntry(cache, cpu), nullptr);
  EXPECT_EQ(cache.Used()[0], 0u);
}

TEST(PrefixSnapshotCacheTest, DeviceMemoryCapDemotesToHostTiersWithoutWideningConfiguredVram) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  PrefixSnapshotCache cache{{16, 32, 0}, 3};
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(32, &device));
  auto first = MakeStorageEntry(cache, &device);
  auto second = MakeStorageEntry(cache, &device);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Vram);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{16, 16, 0}));
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(0, &device));
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 32, 0}));
  CheckStorageEntry(*first);
  CheckStorageEntry(*second);
}

TEST(PrefixSnapshotCacheTest, ShrinkingDeviceMemoryCapDoesNotEvictLeasedStorageOrUnderflow) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 0, 0}, 1, {}, true};
  auto first = MakeStorageEntry(cache, cpu);
  ASSERT_NE(first, nullptr);
  auto lease = first;
  EXPECT_FALSE(cache.SetDeviceMemoryLimit(0, cpu));
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(MakeStorageEntry(cache, cpu), nullptr);
  CheckStorageEntry(*first);
  lease.reset();
  EXPECT_TRUE(cache.SetDeviceMemoryLimit(0, cpu));
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(cache.Used()[0], 0u);
}

TEST(PrefixSnapshotCacheTest, ShrinkingDeviceMemoryCapFallsBackOrEvictsWhenPinnedAllocationFails) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  for (size_t disk_bytes : {size_t{0}, size_t{16}}) {
    SCOPED_TRACE(disk_bytes);
    CheckpointAllocationDevice device{*cpu, true};
    PrefixSnapshotCache cache{{16, 16, disk_bytes}, 1};
    auto entry = MakeStorageEntry(cache, &device);
    ASSERT_NE(entry, nullptr);
    ASSERT_EQ(entry->tier, PrefixSnapshotCache::Tier::Vram);
    device.fail_host_allocation_number = device.host_allocations + 1;
    ASSERT_TRUE(cache.SetDeviceMemoryLimit(0, &device));
    if (disk_bytes) {
      EXPECT_EQ(entry->state, PrefixSnapshotCache::State::Resident);
      EXPECT_EQ(entry->tier, PrefixSnapshotCache::Tier::Disk);
      EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 16}));
      CheckStorageEntry(*entry);
    } else {
      EXPECT_EQ(entry->state, PrefixSnapshotCache::State::Evicted);
      EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 0}));
    }
  }
}

TEST(PrefixSnapshotCacheTest, ShrinkingDeviceMemoryCapStillPropagatesTransferFailures) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  PrefixSnapshotCache cache{{16, 16, 0}, 1};
  auto entry = MakeStorageEntry(cache, &device);
  ASSERT_NE(entry, nullptr);
  device.fail_download = true;
  EXPECT_THROW(cache.SetDeviceMemoryLimit(0, &device), std::runtime_error);
  EXPECT_EQ(entry->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(entry->tier, PrefixSnapshotCache::Tier::Vram);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{16, 0, 0}));
  device.fail_download = false;
  ASSERT_TRUE(cache.SetDeviceMemoryLimit(0, &device));
  EXPECT_EQ(entry->tier, PrefixSnapshotCache::Tier::Ram);
  CheckStorageEntry(*entry);
}

TEST(PrefixSnapshotCacheTest, WebGpuReservationHonorsCountsAndPreservesTargetCapacity) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  auto* cpu = model->p_device_kvcache_;
  CheckpointAllocationDevice device{*cpu, DeviceType::WEBGPU};
  model->p_device_kvcache_ = &device;
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 8;
  batching.dflash2_max_snapshots = 4;
  batching.num_blocks = 7;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  for (const size_t budget : {0u, 1u}) {
    batching.snapshot_cache.vram_bytes = budget;
    batching.snapshot_cache.ram_bytes = budget;
    batching.snapshot_cache.disk_bytes = budget;
    for (const size_t count : {0u, 1u, 4u}) {
      batching.max_snapshots = count;
      auto manager = CacheManager::Create(model, 0, 0, 2 * block_bytes);
      const size_t expected_count = std::min(count, size_t{3});
      EXPECT_EQ(manager->DraftCheckpointCapacity(), expected_count);
      EXPECT_EQ(manager->DraftCheckpointVramBytes(), expected_count * 2 * block_bytes);
      EXPECT_EQ(manager->Snapshot().total_blocks, 7 - expected_count * 2);
    }
    batching.prefix_caching = false;
    auto disabled = CacheManager::Create(model, 0, 0, 2 * block_bytes);
    EXPECT_EQ(disabled->DraftCheckpointCapacity(), 0u);
    EXPECT_EQ(disabled->Snapshot().total_blocks, 7u);
    batching.prefix_caching = true;
  }
  model->p_device_kvcache_ = cpu;
}

TEST(PrefixSnapshotCacheTest, WebGpuIgnoredBudgetsWarnOncePerEngineWhenEnabled) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  auto* cpu = model->p_device_kvcache_;
  CheckpointAllocationDevice device{*cpu, DeviceType::WEBGPU};
  model->p_device_kvcache_ = &device;
  auto& batching = *model->config_->engine.dynamic_batching;
  for (const auto [enabled, warning, budget] :
       {std::tuple{false, true, 1u}, std::tuple{true, false, 1u},
        std::tuple{true, true, 0u}, std::tuple{true, true, 1u}}) {
    batching.snapshot_cache.vram_bytes = budget;
    batching.snapshot_cache.ram_bytes = budget;
    batching.snapshot_cache.disk_bytes = budget;
    const auto previous_logging = g_log;
    SetLogBool("enabled", enabled);
    SetLogBool("warning", warning);
    testing::internal::CaptureStderr();
    {
      Engine engine{model};
    }
    const auto log = testing::internal::GetCapturedStderr();
    g_log = previous_logging;
    const auto message = log.find("WebGPU does not support tiered prefix snapshot byte budgets");
    if (enabled && warning && budget != 0) {
      EXPECT_NE(message, std::string::npos);
      EXPECT_EQ(log.find("WebGPU does not support tiered prefix snapshot byte budgets", message + 1),
                std::string::npos);
    } else {
      EXPECT_EQ(message, std::string::npos);
    }
  }
  model->p_device_kvcache_ = cpu;
}

TEST(PrefixSnapshotCacheTest, OrtAllocationFailurePreservesAccountingAndAllowsRetry) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(
      CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite"));
  ASSERT_NE(model, nullptr);
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  auto allocator = Ort::Allocator::Create(*model->session_decoder_, cpu->GetAllocator().GetInfo());
  static_cast<OrtAllocator&>(*allocator).Alloc =
      [](OrtAllocator*, size_t) -> void* { throw std::bad_alloc{}; };
  static_cast<OrtAllocator&>(*allocator).Reserve =
      [](OrtAllocator*, size_t) -> void* { throw std::bad_alloc{}; };
  CheckpointAllocationDevice failing_device{*cpu, true, allocator.get()};
  PrefixSnapshotCache cache{{16, 0, 0}, 1};
  auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
  entry->shapes = {{16}};
  entry->type = Ort::TypeToTensorType<uint8_t>;
  EXPECT_THROW(cache.Allocate(entry, &failing_device), std::bad_alloc);
  EXPECT_EQ(entry->state, PrefixSnapshotCache::State::Empty);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 0}));

  CheckpointAllocationDevice device{*cpu, true};
  ASSERT_TRUE(cache.Allocate(entry, &device));
  EXPECT_EQ(entry->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{16, 0, 0}));
}

#if USE_CUDA
TEST(PrefixSnapshotCacheTest, CudaSizeChurnReclaimsPhysicalBackingBeforeBudgetRefresh) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  ClearProviders(*config);
  SetProviderOption(*config, "cuda", {}, {});
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto* device = model->p_device_;
  ASSERT_EQ(device->GetType(), DeviceType::CUDA);
  size_t initial_free, total;
  device->Synchronize();
  device->GetAvailableMemory(initial_free, total);
  model->device_memory_budget_initial_free_bytes_ = initial_free;
  constexpr size_t mib = 1024 * 1024;
  Config::Engine::DynamicBatching settings;
  settings.device_memory_budget_bytes = 64 * mib;
  settings.device_memory_headroom_bytes = 4 * mib;
  auto cache = std::make_shared<PrefixSnapshotCache>(
      std::array<size_t, 3>{64 * mib, 64 * mib, 0}, 1);
  NativeDeviceMemoryBudget budget{*model};
  budget.Configure(settings, cache);
  for (size_t size : {16 * mib, 32 * mib, 8 * mib, 24 * mib}) {
    SCOPED_TRACE(size);
    ASSERT_NO_THROW(budget.Refresh());
    auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
    entry->type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    entry->shapes = {{static_cast<int64_t>(size)}};
    ASSERT_TRUE(cache->Allocate(entry, device));
    ASSERT_EQ(entry->tier, PrefixSnapshotCache::Tier::Vram);
    device->Synchronize();
    size_t resident_free;
    device->GetAvailableMemory(resident_free, total);
    const auto allowance = NativeSnapshotDeviceMemoryLimit(
        settings, initial_free, resident_free, cache->Used()[0]);
    std::cout << "snapshot_churn bytes=" << size << " physical_free=" << resident_free
              << " logical_vram=" << cache->Used()[0] << " limit=" << *allowance << '\n';
    ASSERT_NO_THROW(budget.Refresh());
    ASSERT_TRUE(cache->SetDeviceMemoryLimit(0, device));
    device->Synchronize();
    size_t reclaimed_free;
    device->GetAvailableMemory(reclaimed_free, total);
    std::cout << "snapshot_reclaimed physical_free=" << reclaimed_free
              << " logical_vram=" << cache->Used()[0] << " limit=0\n";
    EXPECT_EQ(cache->Used()[0], 0u);
    EXPECT_GE(reclaimed_free, resident_free + size);
    EXPECT_NO_THROW(budget.Refresh());
  }
}
#endif

TEST(PrefixSnapshotCacheTest, VramReservationPreservesTargetBlockAndConfiguredLimit) {
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 8;
  batching.max_snapshots = 8;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  const size_t snapshot_bytes = 2 * block_bytes;
  batching.snapshot_cache.vram_bytes = 16 * block_bytes;
  auto* cpu = model->p_device_kvcache_;
  CheckpointAllocationDevice device{*cpu, true};
  model->p_device_kvcache_ = &device;
  bool enabled = false;
  for (const size_t blocks : {4u, 3u, 2u}) {
    batching.num_blocks = blocks;
    auto manager = CacheManager::Create(model, 0, 0, snapshot_bytes, &enabled);
    EXPECT_EQ(enabled, blocks >= 3);
    EXPECT_EQ(manager->DraftCheckpointVramBytes(), blocks >= 3 ? snapshot_bytes : 0u);
    EXPECT_EQ(manager->Snapshot().total_blocks, blocks >= 3 ? blocks - 2 : blocks);
    EXPECT_EQ(batching.snapshot_cache.vram_bytes, 16 * block_bytes);
  }
  model->p_device_kvcache_ = cpu;
}

TEST(PagedKeyValueCacheManifestTest, SnapshotSizingReportsOneBlockMinimumAndBudgetReduction) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
  model->p_device_kvcache_ = &device;
  auto& batching = *model->config_->engine.dynamic_batching;
  batching.prefix_caching = true;
  batching.max_batch_size = 4;
  batching.num_blocks = 9;
  const size_t block_bytes = PagedKeyValueCacheBytesPerBlock(model);
  batching.snapshot_cache.vram_bytes = 8 * block_bytes;
  const auto previous_logging = g_log.enabled;
  SetLogBool("enabled", true);
  testing::internal::CaptureStderr();
  batching.dflash2_max_snapshots = 1;
  auto smaller = CacheManager::Create(model, 0, 0, 2 * block_bytes);
  batching.dflash2_max_snapshots = 4;
  auto larger = CacheManager::Create(model, 0, 0, 2 * block_bytes);
  auto reduced = CacheManager::Create(model, 0, 0, 3 * block_bytes);
  const auto log = testing::internal::GetCapturedStderr();
  SetLogBool("enabled", previous_logging);

  EXPECT_EQ(smaller->DraftCheckpointCapacity(), 1u);
  EXPECT_EQ(smaller->Snapshot().total_blocks, 7u);
  EXPECT_EQ(larger->DraftCheckpointCapacity(), 4u);
  EXPECT_EQ(larger->Snapshot().total_blocks, 1u);
  EXPECT_EQ(reduced->DraftCheckpointCapacity(), 2u);
  EXPECT_EQ(reduced->Snapshot().total_blocks, 3u);
  EXPECT_NE(log.find("requested=1, effective=1; target cache: blocks=7, block_size=4, bytes=" +
                     std::to_string(7 * block_bytes)),
            std::string::npos);
  EXPECT_NE(log.find("requested=4, effective=4; target cache: blocks=1, block_size=4, bytes=" +
                     std::to_string(block_bytes)),
            std::string::npos);
  EXPECT_NE(log.find("requested=4, effective=2; target cache: blocks=3, block_size=4, bytes=" +
                     std::to_string(3 * block_bytes)),
            std::string::npos);
  EXPECT_NE(log.find("draft snapshot reservation: bytes=" + std::to_string(8 * block_bytes)),
            std::string::npos);
}

TEST(PrefixSnapshotCacheTest, DemotesVramToRamToDiskAndEvictsLeastRecentlyUsed) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  CheckpointAllocationDevice device{*cpu, true};
  PrefixSnapshotCache cache{{16, 16, 16}, 8};
  auto first = MakeStorageEntry(cache, &device);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Vram);
  auto second = MakeStorageEntry(cache, &device);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Vram);
  auto third = MakeStorageEntry(cache, &device);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Disk);
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(third->tier, PrefixSnapshotCache::Tier::Vram);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{16, 16, 16}));
  CheckStorageEntry(*first);
  CheckStorageEntry(*second);
  CheckStorageEntry(*third);
  auto fourth = MakeStorageEntry(cache, &device);
  ASSERT_NE(fourth, nullptr);
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Disk);
  EXPECT_EQ(third->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(fourth->tier, PrefixSnapshotCache::Tier::Vram);
  CheckStorageEntry(*second);
  CheckStorageEntry(*third);
  CheckStorageEntry(*fourth);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{16, 16, 16}));
  second.reset();
  third.reset();
  fourth.reset();
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 0}));
}

TEST(PrefixSnapshotCacheTest, LeasesProtectTierAndCountCapacity) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 16, 16}, 2};
  auto first = MakeStorageEntry(cache, cpu);
  auto lease = first;
  auto second = MakeStorageEntry(cache, cpu);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(first->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(second->tier, PrefixSnapshotCache::Tier::Disk);
  auto second_lease = second;
  EXPECT_EQ(MakeStorageEntry(cache, cpu), nullptr);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 16, 16}));
  CheckStorageEntry(*lease);
  lease.reset();
  auto third = MakeStorageEntry(cache, cpu);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(second->state, PrefixSnapshotCache::State::Resident);
  CheckStorageEntry(*second_lease);
}

TEST(PrefixSnapshotCacheTest, ComponentCountsAreIndependentWithinSharedBudgetsAndGlobalCount) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 64, 0}, 3};
  auto dflash = MakeStorageEntry(cache, cpu, "dflash2", 1);
  auto other_first = MakeStorageEntry(cache, cpu, "other", 2);
  ASSERT_NE(dflash, nullptr);
  ASSERT_NE(other_first, nullptr);
  auto dflash_lease = dflash;
  EXPECT_EQ(MakeStorageEntry(cache, cpu, "dflash2", 1), nullptr);
  auto other_second = MakeStorageEntry(cache, cpu, "other", 2);
  ASSERT_NE(other_second, nullptr);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 48, 0}));

  auto other_lease = other_first;
  auto global_replacement = MakeStorageEntry(cache, cpu, "third", 2);
  ASSERT_NE(global_replacement, nullptr);
  EXPECT_EQ(other_second->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(dflash->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(other_first->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 48, 0}));
}

TEST(PrefixSnapshotCacheTest, CommittedUseRefreshesCountEvictionRecency) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 64, 0}, 2};
  auto first = MakeStorageEntry(cache, cpu);
  auto second = MakeStorageEntry(cache, cpu);
  cache.Touch(*first);
  auto third = MakeStorageEntry(cache, cpu);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(second->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 32, 0}));
  EXPECT_THROW(cache.Allocate(second, cpu), std::logic_error);
}

TEST(PrefixSnapshotCacheTest, CountEvictionPrefersRecencyOverCompatibleStorage) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  PrefixSnapshotCache cache{{0, 64, 0}, 2};
  auto oldest = MakeStorageEntry(cache, cpu);
  ASSERT_NE(oldest, nullptr);
  auto recent = std::make_shared<PrefixSnapshotCache::Entry>();
  recent->shapes = {{8, 2}};
  recent->type = oldest->type;
  ASSERT_TRUE(cache.Allocate(recent, cpu));
  Tensor source{cpu, recent->type};
  source.CreateTensor(std::array<int64_t, 1>{16});
  oldest->Read(0, 0, source, 0, 16);
  recent->Write(0, 0, source, 0, 16);
  cache.Touch(*recent);

  auto replacement = std::make_shared<PrefixSnapshotCache::Entry>();
  replacement->shapes = recent->shapes;
  replacement->type = recent->type;
  ASSERT_TRUE(cache.Allocate(replacement, cpu));
  EXPECT_EQ(oldest->state, PrefixSnapshotCache::State::Evicted);
  ASSERT_EQ(recent->state, PrefixSnapshotCache::State::Resident);
  CheckStorageEntry(*recent);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 32, 0}));
}

TEST(PrefixSnapshotCacheTest, DiskOnlyStorageOutlivesManagerAndCleansUpAfterLastLease) {
#ifndef _WIN32
  struct ScopedUmask {
    mode_t previous{::umask(0)};
    ~ScopedUmask() { ::umask(previous); }
  } scoped_umask;
#endif
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  ScopedSnapshotDirectory test_directory{"oga-snapshot-test"};
  const auto& parent = test_directory.Path();
  std::shared_ptr<PrefixSnapshotCache::Entry> entry;
  {
    PrefixSnapshotCache cache{{0, 0, 16}, 1, parent};
    entry = MakeStorageEntry(cache, cpu);
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 16}));
#ifndef _WIN32
    const auto directory = fs_std::directory_iterator(parent)->path();
    EXPECT_EQ(fs_std::status(directory).permissions() & fs_std::perms::mask, fs_std::perms::owner_all);
    EXPECT_EQ(fs_std::status(directory / "payload").permissions() & fs_std::perms::mask,
              fs_std::perms::owner_read | fs_std::perms::owner_write);
#endif
  }
  CheckStorageEntry(*entry);
  EXPECT_FALSE(fs_std::is_empty(parent));
  entry.reset();
  EXPECT_TRUE(fs_std::is_empty(parent));
  EXPECT_TRUE(fs_std::remove(parent));
}

TEST(PrefixSnapshotCacheTest, CleanupFailureRespectsLoggingAndWarningSettings) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  ScopedSnapshotDirectory test_directory{"oga-snapshot-cleanup"};
  const auto& parent = test_directory.Path();
  for (const auto [enabled, warning] :
       {std::pair{false, true}, std::pair{true, false}, std::pair{true, true}}) {
    SCOPED_TRACE(testing::Message() << "enabled=" << enabled << ", warning=" << warning);
    PrefixSnapshotCache cache{{0, 0, 16}, 1, parent};
    auto entry = MakeStorageEntry(cache, cpu);
    ASSERT_NE(entry, nullptr);
    const auto directory = fs_std::directory_iterator(parent)->path();
    ASSERT_TRUE(fs_std::create_directory(directory / "blocker"));

    const auto previous_logging = g_log;
    SetLogBool("enabled", enabled);
    SetLogBool("warning", warning);
    testing::internal::CaptureStderr();
    entry.reset();
    const auto log = testing::internal::GetCapturedStderr();
    g_log = previous_logging;

    if (enabled && warning) {
      EXPECT_NE(log.find("Unable to remove prefix snapshot spill storage"), std::string::npos);
    } else {
      EXPECT_TRUE(log.empty());
    }
    EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 0, 0}));
    EXPECT_FALSE(fs_std::exists(directory / "payload"));
    EXPECT_TRUE(fs_std::remove(directory / "blocker"));
    EXPECT_TRUE(fs_std::remove(directory));
  }
  EXPECT_TRUE(fs_std::remove(parent));
}

TEST(PrefixSnapshotCacheTest, FailedDemotionDisablesDiskAndReclaimsUnleasedVictims) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  ScopedSnapshotDirectory test_directory{"oga-snapshot-failure"};
  const auto& parent = test_directory.Path();
  PrefixSnapshotCache cache{{0, 16, 16}, 8, parent};
  auto first = MakeStorageEntry(cache, cpu);
  ASSERT_NE(first, nullptr);
  ASSERT_TRUE(fs_std::remove(parent));
  auto second = MakeStorageEntry(cache, cpu);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(first->state, PrefixSnapshotCache::State::Evicted);
  CheckStorageEntry(*second);

  ASSERT_TRUE(fs_std::create_directory(parent));
  auto third = MakeStorageEntry(cache, cpu);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(second->state, PrefixSnapshotCache::State::Evicted);
  EXPECT_EQ(third->tier, PrefixSnapshotCache::Tier::Ram);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 16, 0}));
  EXPECT_TRUE(fs_std::is_empty(parent));
  CheckStorageEntry(*third);
  EXPECT_EQ(MakeStorageEntry(cache, cpu, {}, 8, true), nullptr);
  EXPECT_TRUE(fs_std::is_empty(parent));
  first.reset();
  second.reset();
  third.reset();
  EXPECT_TRUE(fs_std::remove(parent));
}

TEST(PrefixSnapshotCacheTest, DiskAllocationFailureIsNotRetriedUntilRecreation) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  for (bool preserve_existing : {false, true}) {
    SCOPED_TRACE(preserve_existing);
    ScopedSnapshotDirectory test_directory{"oga-snapshot-allocation-failure"};
    const auto& parent = test_directory.Path();
    PrefixSnapshotCache cache{{0, 0, 16}, 1, parent};
    ASSERT_TRUE(fs_std::remove(parent));
    EXPECT_THROW(MakeStorageEntry(cache, cpu, {}, 1, preserve_existing), std::system_error);
    ASSERT_TRUE(fs_std::create_directory(parent));
    EXPECT_EQ(MakeStorageEntry(cache, cpu, {}, 1, preserve_existing), nullptr);
    EXPECT_TRUE(fs_std::is_empty(parent));
    PrefixSnapshotCache recreated{{0, 0, 16}, 1, parent};
    auto entry = MakeStorageEntry(recreated, cpu, {}, 1, preserve_existing);
    ASSERT_NE(entry, nullptr);
    CheckStorageEntry(*entry);
  }
}

#ifndef _WIN32
// Windows cannot rename a directory containing an open spill file.
TEST(PrefixSnapshotCacheTest, DiskFailurePreservesExistingDiskReadsAndLeases) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  ScopedSnapshotDirectory test_directory{"oga-snapshot-leased-failure"};
  const auto parent = test_directory.Path() / "spill";
  const auto moved = test_directory.Path() / "moved";
  ASSERT_TRUE(fs_std::create_directory(parent));
  PrefixSnapshotCache cache{{0, 16, 32}, 8, parent};
  auto first = MakeStorageEntry(cache, cpu);
  auto second = MakeStorageEntry(cache, cpu);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_EQ(first->tier, PrefixSnapshotCache::Tier::Disk);
  auto disk_lease = first;
  fs_std::rename(parent, moved);
  auto third = MakeStorageEntry(cache, cpu);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(second->state, PrefixSnapshotCache::State::Evicted);
  CheckStorageEntry(*disk_lease);
  auto ram_lease = third;
  EXPECT_EQ(MakeStorageEntry(cache, cpu), nullptr);
  EXPECT_EQ(disk_lease->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(ram_lease->state, PrefixSnapshotCache::State::Resident);
  EXPECT_EQ(cache.Used(), (std::array<size_t, 3>{0, 16, 16}));
  CheckStorageEntry(*ram_lease);
  fs_std::rename(moved, parent);
}
#endif

TEST(PrefixSnapshotCacheTest, InvalidDiskParentFailsBeforeTheEngineServesRequests) {
  ScopedSnapshotDirectory test_directory{"oga-snapshot-invalid-parent"};
  const auto missing = test_directory.Path() / "missing";
  const auto file = test_directory.Path() / "file";
  std::ofstream{file}.put('x');
  for (const auto& parent : {missing, file}) {
    auto model = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-composite");
    auto& limits = model->config_->engine.dynamic_batching->snapshot_cache;
    limits.disk_bytes = 1024 * 1024;
    limits.directory = parent.string();
    try {
      Engine engine{model};
      FAIL() << "Expected invalid disk directory to fail Engine construction";
    } catch (const std::system_error& error) {
      EXPECT_NE(std::string{error.what()}.find("engine.dynamic_batching.snapshot_cache.directory"),
                std::string::npos);
      EXPECT_NE(std::string{error.what()}.find(parent.string()), std::string::npos);
    }
  }
  EXPECT_NO_THROW((PrefixSnapshotCache{{0, 16, 0}, 1, missing}));
  EXPECT_NO_THROW((PrefixSnapshotCache{{0, 0, 16}, 1, missing, true}));
}

#ifndef _WIN32
TEST(PrefixSnapshotCacheTest, UnwritableDiskParentFailsDuringConstruction) {
  if (::geteuid() == 0) GTEST_SKIP() << "Root bypasses directory write permissions.";
  ScopedSnapshotDirectory test_directory{"oga-snapshot-unwritable"};
  fs_std::permissions(test_directory.Path(), fs_std::perms::owner_read | fs_std::perms::owner_exec);
  EXPECT_THROW((PrefixSnapshotCache{{0, 0, 16}, 1, test_directory.Path()}), std::system_error);
  fs_std::permissions(test_directory.Path(), fs_std::perms::owner_all);
}
#endif

TEST(PrefixSnapshotCacheTest, RelativeDiskParentIsResolvedBeforeTheWorkingDirectoryChanges) {
  ScopedSnapshotDirectory test_directory{"oga-snapshot-relative"};
  ScopedSnapshotDirectory other_directory{"oga-snapshot-working-directory"};
  struct ScopedWorkingDirectory {
    fs_std::path previous{fs_std::current_path()};
    ~ScopedWorkingDirectory() { fs_std::current_path(previous); }
  } working_directory;
  fs_std::current_path(test_directory.Path().parent_path());
  const auto relative = fs_std::relative(test_directory.Path(), fs_std::current_path());
  ASSERT_FALSE(relative.empty());
  ASSERT_TRUE(relative.is_relative());
  PrefixSnapshotCache cache{{0, 0, 16}, 1, relative};
  fs_std::current_path(other_directory.Path());
  auto entry = MakeStorageEntry(cache, GetDeviceInterface(DeviceType::CPU));
  ASSERT_NE(entry, nullptr);
  EXPECT_FALSE(fs_std::is_empty(test_directory.Path()));
  EXPECT_TRUE(fs_std::is_empty(other_directory.Path()));
  CheckStorageEntry(*entry);
}

TEST(PrefixSnapshotCacheTest, RejectsInvalidRangesAndReportsTruncatedDiskPayload) {
  auto* cpu = GetDeviceInterface(DeviceType::CPU);
  ScopedSnapshotDirectory test_directory{"oga-snapshot-truncate"};
  const auto& parent = test_directory.Path();
  PrefixSnapshotCache cache{{0, 0, 16}, 1, parent};
  auto entry = MakeStorageEntry(cache, cpu);
  ASSERT_NE(entry, nullptr);
  Tensor restored{cpu, entry->type};
  restored.CreateTensor(std::array<int64_t, 1>{16});
  EXPECT_THROW(entry->Read(1, 0, restored, 0, 1), std::out_of_range);
  EXPECT_THROW(entry->Read(0, 15, restored, 0, 2), std::out_of_range);
  EXPECT_THROW(entry->Read(0, 0, restored, 16, 1), std::out_of_range);
  const auto directory = fs_std::directory_iterator(parent)->path();
  fs_std::resize_file(directory / "payload", 0);
  EXPECT_THROW(entry->Read(0, 0, restored, 0, 16), std::ios_base::failure);
  entry.reset();
  EXPECT_TRUE(fs_std::remove(parent));
}

namespace {

// Captures whatever the action logs as a warning.
template <typename Action>
std::string CapturedWarnings(Action&& action) {
  ScopedSnapshotDirectory test_directory{"draft-width-warning"};
  const auto log_path = test_directory.Path() / "warnings.log";
  SetLogString("filename", log_path.string());
  SetLogBool("enabled", true);
  SetLogBool("warning", true);

  action();

  SetLogString("filename", "");
  SetLogBool("enabled", false);
  std::ifstream stream{log_path};
  std::stringstream contents;
  contents << stream.rdbuf();
  stream.close();
  fs_std::remove(log_path);
  return contents.str();
}

// Captures whatever WarnOnClampedDraftWidth logs for one config.
std::string CapturedDraftWidthWarnings(const Config& config) {
  return CapturedWarnings([&] { WarnOnClampedDraftWidth(config); });
}

}  // namespace

TEST(Dflash2ConfigTest, WarnsWhenTheDrafterCannotSupplyTheConfiguredDraftWidth) {
  Config config = MakeDflash2Config();
  config.speculative.max_draft_tokens = 3;  // equals num_draft_tokens, nothing is clamped
  EXPECT_EQ(CapturedDraftWidthWarnings(config), "");

  config.speculative.max_draft_tokens = 5;
  EXPECT_NE(CapturedDraftWidthWarnings(config).find("model.dflash2.num_draft_tokens"),
            std::string::npos);

  config.model.dflash2.is_dspark = true;
  EXPECT_NE(CapturedDraftWidthWarnings(config).find("model.dspark.num_draft_tokens"),
            std::string::npos);
}

TEST(Dflash2ConfigTest, WarnsWhenARuntimeProfileRaisesDraftWidthBeyondTheDrafter) {
  Config config = MakeDflash2Config();
  config.speculative.max_draft_tokens = 3;
  Config::RuntimeProfile profile;
  profile.id = "large";
  profile.eligibility.minimum_total_device_memory_bytes = 1;
  profile.overlay.speculative.max_draft_tokens = 5;
  config.runtime_profiles.push_back(profile);

  const auto warnings = CapturedWarnings([&] { ApplyRuntimeProfile(config, 1); });
  EXPECT_EQ(config.speculative.max_draft_tokens, 5);
  EXPECT_NE(warnings.find("model.dflash2.num_draft_tokens"), std::string::npos);
}

TEST(Dflash2ConfigTest, ProjectionKeepsResolvedDualKvProfileButNeverReplaysTargetFilenameOverlay) {
  Config config = MakeDflash2Config();
  Config::RuntimeProfile profile;
  profile.id = "dual-kv";
  profile.eligibility.minimum_total_device_memory_bytes = 1;
  profile.overlay.model.decoder_filename = "target_dual_kv.onnx";
  profile.overlay.model.dflash2_filename = "dflash2_dual_kv.onnx";
  profile.overlay.dynamic_batching.num_blocks = 96;
  profile.overlay.search.chunk_size = 64;
  config.runtime_profiles.push_back(profile);

  // Resolve the target package the way the target model does before projecting its drafter.
  ApplyRuntimeProfile(config, 1);
  ASSERT_EQ(config.model.decoder.filename, "target_dual_kv.onnx");
  ASSERT_EQ(config.model.dflash2.filename, "dflash2_dual_kv.onnx");

  auto projected = CreateDflash2Config(config);
  EXPECT_TRUE(projected->runtime_profiles.empty());
  EXPECT_EQ(projected->model.decoder.filename, "dflash2_dual_kv.onnx");
  EXPECT_EQ(projected->engine.dynamic_batching->num_blocks, std::optional<size_t>{96});
  EXPECT_EQ(projected->search.chunk_size, std::optional<size_t>{64});

  // Constructing the drafter model applies whatever profiles its config carries; none may swap the
  // drafter graph for the target's decoder filename.
  ApplyRuntimeProfile(*projected, 1);
  EXPECT_EQ(projected->model.decoder.filename, "dflash2_dual_kv.onnx");
}

TEST(Dflash2ConfigTest, DoesNotWarnAboutHostingLimitsAtConfigLoad) {
  Config config = MakeDflash2Config();
  // These bounds depend on which speculative path the Engine hosts, so the Engine reports them.
  config.model.dflash2.num_draft_tokens = 16;
  config.model.decoder.state_update_capacity = 1;
  config.speculative.max_draft_tokens = 16;
  EXPECT_EQ(CapturedDraftWidthWarnings(config), "");
}

TEST(Dflash2ConfigTest, DoesNotWarnAboutDraftWidthWithoutABlockDrafter) {
  Config config = MakeDflash2Config();
  // MTP's ceiling is an ONNX output that no session has loaded yet, so it cannot be checked here.
  config.model.dflash2.filename.clear();
  config.model.mtp.filename = "mtp.onnx";
  config.speculative.max_draft_tokens = 16;
  EXPECT_EQ(CapturedDraftWidthWarnings(config), "");
}

TEST(Dflash2ConfigTest, AdaptiveDraftWidthSelectsBucketByConfidenceAndCost) {
  const std::array<float, 3> spark_cost{24.0f, 32.0f, 40.0f};
  const std::array<float, 7> high_conf{0.97f, 0.96f, 0.95f, 0.95f, 0.94f, 0.94f, 0.93f};
  const std::array<float, 7> mid_conf{0.95f, 0.92f, 0.88f, 0.85f, 0.35f, 0.25f, 0.20f};
  const std::array<float, 7> low_conf{0.55f, 0.45f, 0.35f, 0.30f, 0.25f, 0.20f, 0.15f};
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(high_conf, /*is_dspark=*/false, spark_cost, 8192), 7u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(mid_conf, /*is_dspark=*/false, spark_cost, 8192), 4u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(low_conf, /*is_dspark=*/false, spark_cost, 8192), 2u);
}

TEST(Dflash2ConfigTest, AdaptiveDraftWidthUsesLongContextCalibration) {
  const std::array<float, 3> relative_cost{1.0f, 1.3f, 1.6f};
  const std::array<float, 7> medium_conf{0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(medium_conf, /*is_dspark=*/false, relative_cost, 16383), 4u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(medium_conf, /*is_dspark=*/false, relative_cost, 16384), 7u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(medium_conf, /*is_dspark=*/false, relative_cost, 16383, 1.0f), 7u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(medium_conf, /*is_dspark=*/false, relative_cost, 16384, 1.25f), 4u);
}

TEST(Dflash2ConfigTest, AdaptiveDraftWidthKeepsDsparkCalibrationIndependent) {
  const std::array<float, 3> relative_cost{1.0f, 1.21f, 1.6f};
  std::array<float, 7> confidence;
  confidence.fill(0.9f);
  // DSpark selects four; also applying gamma 1.25 or 2.0 would select two.
  for (const size_t context : {16383u, 16384u}) {
    EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(confidence, /*is_dspark=*/true, relative_cost, context), 4u);
    EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(confidence, /*is_dspark=*/true, relative_cost, context, 2.0f), 4u);
  }
}

TEST(Dflash2ConfigTest, AdaptiveDraftingRequiresASingleFullWidthGreedyRequest) {
  auto config = MakeDflash2Config().model.dflash2;
  config.block_size = 8;
  config.num_draft_tokens = 7;
  config.selector_top_k = 16;
  ASSERT_TRUE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 7));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 2, true, 7));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, false, 7));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 4));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 6));
}

TEST(Dflash2ConfigTest, FifteenDraftBlocksAdaptGreedyAndLatticeSampledTurns) {
  using Proposal = Config::Model::Dflash2::SampledProposal;
  auto config = MakeDflash2Config().model.dflash2;
  config.block_size = 16;
  config.num_draft_tokens = 15;
  config.selector_top_k = 16;
  config.sampled_proposal = Proposal::Lattice;
  EXPECT_TRUE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 15));
  EXPECT_TRUE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, false, 15));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 2, false, 15));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 7));
  config.sampled_proposal = Proposal::Independent;
  EXPECT_TRUE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, true, 15));
  EXPECT_FALSE(BlockDrafter::IsAdaptiveDraftEnabled(config, 1, false, 15));

  // Verify rows 4 / 8 / 16 at the H200 round-cost ratios: a confident block keeps 15 drafts, a block whose
  // confidence collapses after a few steps verifies 8 rows, and an unconfident one 4.
  const auto buckets = BlockDrafter::AdaptiveDraftBuckets(15);
  ASSERT_EQ(std::vector<size_t>(buckets.begin(), buckets.end()), (std::vector<size_t>{3, 7, 15}));
  const std::array<float, 3> cost{0.86f, 0.88f, 1.0f};
  std::array<float, 15> high{}, mid{}, low{};
  high.fill(0.99f);
  mid.fill(0.2f);
  std::fill(mid.begin(), mid.begin() + 6, 0.97f);
  low.fill(0.3f);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(high, false, cost, 8192, 1.25f, buckets), 15u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(mid, false, cost, 8192, 1.25f, buckets), 7u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(low, false, cost, 8192, 1.25f, buckets), 3u);
}

TEST(Dflash2ConfigTest, LatticeGreedyConfidenceFollowsTheArgmaxWalk) {
  // Step 0's leader is candidate 1; step 1 then reads row 1, whose leader holds 1 / (1 + e^-1). The walk reads no
  // sampled candidate, so a width chosen from it cannot depend on the drafts it keeps.
  Dflash2Lattice lattice;
  lattice.top_k = 2;
  lattice.candidate_ids = {10, 11, 20, 21};
  lattice.scores = {-100.0f, 0.0f, -100.0f, 0.0f,
                    0.0f, 0.0f, -1.0f, 0.0f};
  std::vector<float> confidence;
  Dflash2LatticeGreedyConfidence(lattice, 2, confidence);
  ASSERT_EQ(confidence.size(), 2u);
  EXPECT_NEAR(confidence[0], 1.0f, 1e-6f);
  EXPECT_NEAR(confidence[1], 1.0f / (1.0f + std::exp(-1.0f)), 1e-6f);
  Dflash2LatticeGreedyConfidence(lattice, 5, confidence);
  EXPECT_EQ(confidence.size(), 2u);
}

TEST(Dflash2ConfigTest, ConcurrencyCapBoundsTheRowsAMultiRequestStepVerifies) {
  constexpr size_t kUnlimited = std::numeric_limits<size_t>::max();
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(1, 0, 0), kUnlimited);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(1, 0, 16), 15u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(2, 0, 16), 7u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(3, 0, 16), 4u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(8, 0, 16), 1u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(16, 0, 16), 0u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(32, 0, 16), 0u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(2, 2, 0), kUnlimited);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(3, 2, 0), 0u);
  EXPECT_EQ(Dflash2ConcurrencyDraftCap(2, 2, 16), 7u);
}

TEST(Dflash2ConfigTest, AdaptiveVerifyCostsDoNotMixContextsOrLearnFromWarmup) {
  ScopedSnapshotDirectory directory{"ortgenai-dflash-verify-cost"};
  const auto root = WriteAnchorRowIndexDrafterModel(8, 8, /*calibrated_scores=*/true, directory.Path());
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.native()};
  config.model.context_length = 32768;
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = draft.num_key_value_heads = draft.head_size = 1;
  draft.block_size = 8;
  draft.num_draft_tokens = 7;
  draft.selector_top_k = 8;
  draft.sliding_window = 8;
  draft.inputs.anchor_row_index = "anchor_row_index";
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};

  constexpr size_t short_context = 16383;
  constexpr size_t long_context = 16384;
  const auto costs = [&](size_t length) { return BlockDrafterTestAccess::AdaptiveVerifyCosts(drafter, length); };
  drafter.RecordDflash2VerifyStepLatency(3, 10.0f, short_context - 1, short_context, false);
  drafter.RecordDflash2VerifyStepLatency(8, 80.0f, long_context, long_context + 1, false);
  drafter.RecordDflash2VerifyStepLatency(8, 1000.0f, short_context, long_context, false);
  drafter.RecordDflash2VerifyStepLatency(3, 1000.0f, long_context, long_context + 1, true);
  drafter.RecordDflash2VerifyStepLatency(6, 1000.0f, long_context, long_context + 1, false);

  // With one width measured in each context the other widths still follow their local priors.
  const std::array<float, 3> expected_short{10.0f, 13.0f, 16.0f};
  const std::array<float, 3> expected_long{50.0f, 65.0f, 80.0f};
  for (size_t i = 0; i < expected_short.size(); ++i) {
    EXPECT_FLOAT_EQ(costs(short_context)[i], expected_short[i]);
    EXPECT_FLOAT_EQ(costs(long_context)[i], expected_long[i]);
  }

  // This is the bias with shared timings: comparing the 10ms short width to the 80ms long
  // width makes the long request choose four even though the long-context ratios favor seven.
  std::array<float, 7> confidence;
  confidence.fill(0.8f);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(confidence, false, {10.0f, 13.0f, 80.0f}, long_context), 4u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(confidence, false, costs(long_context), long_context), 7u);
  EXPECT_EQ(BlockDrafter::SelectAdaptiveDraftWidth(confidence, false, costs(short_context), short_context), 4u);

  drafter.RecordDflash2VerifyStepLatency(5, 60.0f, long_context + 1, long_context + 2, false);
  EXPECT_FLOAT_EQ(costs(long_context)[1], 60.0f);
  EXPECT_FLOAT_EQ(costs(short_context)[1], 13.0f);

  // Exercise actual choices as alternating requests join and leave one live drafter. Use a
  // wide timing spread so the outcome is independent of any process-level gamma override.
  Dflash2Drafter alternating{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};
  for (size_t width : {3u, 5u, 8u}) {
    alternating.RecordDflash2VerifyStepLatency(width, width == 3 ? 1.0f : 100.0f, 8192, 8193, false);
    alternating.RecordDflash2VerifyStepLatency(width, width == 8 ? 1.0f : 100.0f, 32000, 32001, false);
  }
  Tensor aux{GetDeviceInterface(DeviceType::CPU), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  aux.CreateTensor(std::array<int64_t, 2>{16, 1});
  auto rows = aux.GetDeviceSpan<float>().CpuSpan();
  std::fill(rows.begin(), rows.end(), 100.0f);
  std::vector<std::vector<int32_t>> drafts;
  std::array<int, 4> request_ids{};
  for (size_t i = 0; i < request_ids.size(); ++i) {
    const size_t context = i % 2 == 0 ? 8192 : 32000;
    auto* request = reinterpret_cast<Request*>(&request_ids[i]);
    const std::array feeds{Dflash2Drafter::Feed{
        .request = request,
        .aux_row_count = 16,
        .first_position = context - 17,
        .anchor_token = 20,
        .draft_eligible = true,
        .wants_drafts = true,
        .adaptive_draft_width = true,
    }};
    ASSERT_TRUE(alternating.Propose(aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 1u);
    EXPECT_EQ(drafts.front().size(), i % 2 == 0 ? 2u : 7u);
    alternating.Release(request);
  }
}

TEST(Dflash2ConfigTest, ProposalsKeepEveryDraftUnlessTheFeedOptsIntoAdaptiveWidth) {
  // Nemotron Bolt's LiLiCorr shape (seven drafts, top-k 8) satisfies the adaptive configuration gate,
  // but its executor, like the Qwen3.8 graph executor, requires all seven drafts.
  const auto root = WriteAnchorRowIndexDrafterModel(8, 8);
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.string()};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = draft.num_key_value_heads = draft.head_size = 1;
  draft.block_size = 8;
  draft.num_draft_tokens = 7;
  draft.selector_top_k = 8;
  draft.sliding_window = 8;
  draft.inputs.anchor_row_index = "anchor_row_index";
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  auto* device = GetDeviceInterface(DeviceType::CPU);
  int request_id{};
  for (const bool adaptive : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "adaptive=" << adaptive);
    Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};
    Tensor aux{device, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    aux.CreateTensor(std::array<int64_t, 2>{1, 1});
    aux.GetDeviceSpan<float>().CpuSpan()[0] = 100.0f;
    const std::array feeds{
        Dflash2Drafter::Feed{.request = reinterpret_cast<Request*>(&request_id),
                             .aux_row_begin = 0,
                             .aux_row_count = 1,
                             .first_position = 0,
                             .anchor_token = 20,
                             .draft_eligible = true,
                             .wants_drafts = true,
                             .adaptive_draft_width = adaptive}};
    std::vector<std::vector<int32_t>> drafts;
    ASSERT_TRUE(drafter.Propose(aux, feeds, drafts));
    ASSERT_EQ(drafts.size(), 1u);
    // Uniform scores give each step 1/8 confidence, so an opted-in proposal shrinks to two drafts.
    EXPECT_EQ(drafts[0].size(), adaptive ? 2u : 7u);
    const auto proposal = drafter.LastAdaptiveProposal(feeds[0].request);
    EXPECT_EQ(proposal.draft_width, adaptive ? 2u : 0u);
    EXPECT_EQ(proposal.context_length, adaptive ? 2u : 0u);
    drafter.Release(feeds[0].request);
    EXPECT_EQ(drafter.LastAdaptiveProposal(feeds[0].request).draft_width, 0u);
  }
}

TEST(LogCallbackTest, NestedLogsArriveOnceAndLaterLogsSurviveAThrowingCallback) {
  static size_t outer_logs;
  static size_t nested_logs;
  static size_t later_logs;
  outer_logs = 0;
  nested_logs = 0;
  later_logs = 0;
  {
    const ScopedLogCallback logging{[](const char* text, size_t length) {
      const std::string_view message{text, length};
      if (message.find("log callback nested log") != std::string_view::npos) {
        ++nested_logs;
      }
      if (message.find("log callback later log") != std::string_view::npos) {
        ++later_logs;
      }
      if (message.find("log callback outer log") != std::string_view::npos && ++outer_logs == 1) {
        // A nested log must not replay the message still being delivered.
        Log("warning", "log callback nested log");
        throw std::runtime_error("test log callback failed");
      }
    }};
    EXPECT_TRUE(Log("warning", "log callback outer log").good());
    // A throwing callback must leave the stream usable without any manual clear().
    EXPECT_TRUE(Log("warning", "log callback later log").good());
  }
  EXPECT_EQ(outer_logs, 1u);
  EXPECT_EQ(nested_logs, 1u);
  EXPECT_EQ(later_logs, 1u);
}

TEST(LogCallbackTest, ThreadsKeepPartialMessagesSeparate) {
  static std::vector<std::string> messages;
  messages.clear();
  const ScopedLogCallback logging{[](const char* text, size_t length) { messages.emplace_back(text, length); }};

  auto& stream = Log("warning");
  stream << "first part";
  std::thread worker{[] { Log("warning", "second thread"); }};
  worker.join();
  stream << ", then the rest" << std::endl;

  ASSERT_EQ(messages.size(), 2u);
  EXPECT_NE(messages[0].find("second thread"), std::string::npos);
  EXPECT_EQ(messages[0].find("first part"), std::string::npos);
  EXPECT_NE(messages[1].find("first part, then the rest"), std::string::npos);
}

TEST(Dflash2ConfigTest, AdaptiveDraftWidthProposalCountsAnchorAtContextThreshold) {
  const char* mode = std::getenv("ORTGENAI_TEST_DFLASH2_GAMMA_MODE");
  if (!mode) {
    GTEST_SKIP() << "Run the DFlash2AdaptiveGamma CTests to configure the process environment.";
  }
  const bool expect_override = std::string_view{mode} == "override";
  const bool oversized = std::string_view{mode} == "oversized";
  const bool seeded = std::string_view{mode} == "seeded";
  ASSERT_TRUE(expect_override || oversized || seeded || std::string_view{mode} == "default");
  std::optional<std::string> value;
  if (expect_override) value = "2.0";
  if (oversized) value.emplace(kMaxEnvironmentVariableBytes + 1, 'x');
  const ScopedEnvironmentVariable gamma_override{"ORTGENAI_DFLASH2_ADAPTIVE_GAMMA", value};
  ScopedSnapshotDirectory directory{"ortgenai-dflash-gamma"};
  const auto root = WriteAnchorRowIndexDrafterModel(8, 8, /*calibrated_scores=*/true, directory.Path());
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.native()};
  config.model.context_length = 32768;
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = draft.num_key_value_heads = draft.head_size = 1;
  draft.block_size = 8;
  draft.num_draft_tokens = 7;
  draft.selector_top_k = 8;
  draft.sliding_window = 8;
  draft.inputs.anchor_row_index = "anchor_row_index";
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  auto* device = GetDeviceInterface(DeviceType::CPU);
  Tensor aux{device, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  // A late join needs the full sliding window plus one draft block of context.
  const size_t context_rows = draft.sliding_window + draft.block_size;
  aux.CreateTensor(std::array<int64_t, 2>{static_cast<int64_t>(context_rows), 1});
  auto aux_rows = aux.GetDeviceSpan<float>().CpuSpan();
  std::fill(aux_rows.begin(), aux_rows.end(), 100.0f);
  int request_id{};
  // Feeds the trailing `row_count` auxiliary rows ending just before the anchor at `committed - 1`.
  const auto propose_width = [&](Dflash2Drafter& drafter, size_t row_count, size_t committed) {
    const std::array feeds{
        Dflash2Drafter::Feed{.request = reinterpret_cast<Request*>(&request_id),
                             .aux_row_begin = 0,
                             .aux_row_count = row_count,
                             .first_position = committed - row_count - 1,
                             .anchor_token = 20,
                             .draft_eligible = true,
                             .wants_drafts = true,
                             .adaptive_draft_width = true}};
    std::vector<std::vector<int32_t>> drafts;
    EXPECT_TRUE(drafter.Propose(aux, feeds, drafts));
    EXPECT_EQ(drafts.size(), 1u);
    EXPECT_EQ(drafter.LastAdaptiveProposal(feeds[0].request).context_length, committed);
    return drafts.size() == 1 ? drafts.front().size() : size_t{0};
  };
  const auto expected_width = [&](size_t committed) {
    return expect_override ? size_t{2} : (committed >= 16384 ? size_t{7} : size_t{4});
  };
  if (!oversized && !seeded) {
    // One drafter and request cross the threshold, so a cached exponent would keep the first width.
    Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};
    EXPECT_EQ(propose_width(drafter, context_rows, 16383), expected_width(16383));
    // The previous anchor's hidden state becomes the next step's only auxiliary row.
    EXPECT_EQ(propose_width(drafter, 1, 16384), expected_width(16384));
    EXPECT_FALSE(drafter.TakeUnreadableGammaObservation());
    return;
  }

  static thread_local OgaEngine* running_engine{};
  static thread_local OgaEngineEventBuffer* step_buffer{};
  static bool first_run_returned;
  static bool backlog_drained;
  static bool events_visible;
  static bool nested_run_rejected;
  static bool events_kept;
  static bool callback_finished;
  static bool run_returned;
  static size_t logs;
  static size_t warnings;
  static size_t nested_logs;
  static size_t later_logs;
  first_run_returned = false;
  backlog_drained = false;
  events_visible = false;
  nested_run_rejected = false;
  events_kept = false;
  callback_finished = false;
  run_returned = false;
  logs = 0;
  warnings = 0;
  nested_logs = 0;
  later_logs = 0;
  const ScopedLogCallback logging{[](const char* text, size_t length) {
    ++logs;
    const std::string_view message{text, length};
    if (message.find("dflash2 gamma nested log") != std::string_view::npos) {
      ++nested_logs;
    }
    if (message.find("dflash2 gamma later log") != std::string_view::npos) {
      ++later_logs;
    }
    if (message.find("Could not read ORTGENAI_DFLASH2_ADAPTIVE_GAMMA") == std::string_view::npos ||
        ++warnings != 1) {
      return;
    }
    ASSERT_NE(running_engine, nullptr);
    ASSERT_NE(step_buffer, nullptr);
    // The warning waits for the run that drains the step's last queued event.
    backlog_drained = first_run_returned;
    // The committed step's token event is already visible through the C API.
    const auto token = [] {
      const auto* event = step_buffer->Count() == 1 ? step_buffer->Get(0) : nullptr;
      return event && (event->Flags() & OgaEngineEventFlag_Token) != 0 ? event->Token() : -1;
    };
    const int32_t delivered = token();
    events_visible = delivered >= 0;
    Log("warning", "dflash2 gamma nested log");
    // Reusing the populated buffer must fail before it invalidates the outer run's events.
    OgaResult* nested = OgaEngineRun(running_engine, step_buffer);
    nested_run_rejected = nested &&
                          std::string_view{OgaResultGetError(nested)}.find("log callback invoked by Engine::Run") !=
                              std::string_view::npos;
    OgaDestroyResult(nested);
    events_kept = events_visible && token() == delivered;
    callback_finished = true;
#if defined(__GLIBCXX__) && defined(__linux__)
    pthread_exit(nullptr);
#else
    throw std::runtime_error("test warning callback failed");
#endif
  }};

  auto drafter = std::make_unique<Dflash2Drafter>(model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true);
  if (seeded) {
    BlockDrafterTestAccess::SeedUnreadableGammaObservation(*drafter);
  } else {
    EXPECT_EQ(propose_width(*drafter, context_rows, 16383), expected_width(16383));
    EXPECT_EQ(propose_width(*drafter, 1, 16384), expected_width(16384));
  }
  // Proposals run inside the Engine's catch-all step handlers, so they only record the failure.
  EXPECT_EQ(logs, 0u);
  // The Engine adopts the drafter with its observation but none of the proposals' request state.
  drafter->ReleaseAll();
  auto target = CreateModel(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  std::thread step{[&] {
    try {
      // The Engine owning the observing drafter logs the warning once Run has published its events.
      auto dependencies = Engine::CreateDependencies(target);
      dependencies.dflash2_drafter = std::move(drafter);
      const auto engine = std::make_shared<Engine>(target, std::move(dependencies));
      auto* c_engine = reinterpret_cast<OgaEngine*>(engine.get());
      auto buffer = c_engine->CreateEventBuffer(1);
      const std::array<int32_t, 3> prompt{2, 3, 4};
      auto first = engine->CreateRequest();
      auto second = engine->CreateRequest();
      first->BeginTurn(prompt, size_t{2});
      second->BeginTurn(prompt, size_t{2});
      running_engine = c_engine;
      step_buffer = buffer.get();
      struct ClearCallbackHandles {
        ~ClearCallbackHandles() {
          step_buffer = nullptr;
          running_engine = nullptr;
        }
      } clear_callback_handles;
      // The step emits one event per request, so the one-slot buffer leaves an event queued.
      EXPECT_EQ(c_engine->Run(*buffer), 1u);
      EXPECT_EQ(warnings, 0u);
      first_run_returned = true;
      EXPECT_EQ(c_engine->Run(*buffer), 1u);
      run_returned = true;
    } catch (const std::exception& error) {
      ADD_FAILURE() << error.what();
    }
  }};
  step.join();
  // A callback that threw or exited its thread must not affect logging on this thread.
  EXPECT_TRUE(Log("warning", "dflash2 gamma later log").good());
#if defined(__GLIBCXX__) && defined(__linux__)
  // pthread_exit() unwound out of Engine::Run and joined instead of aborting the process.
  EXPECT_FALSE(run_returned);
#else
  EXPECT_TRUE(run_returned);
#endif
  EXPECT_TRUE(backlog_drained);
  EXPECT_TRUE(events_visible);
  EXPECT_TRUE(nested_run_rejected);
  EXPECT_TRUE(events_kept);
  EXPECT_TRUE(callback_finished);
  ASSERT_EQ(warnings, 1u);
  EXPECT_EQ(nested_logs, 1u);
  EXPECT_EQ(later_logs, 1u);

  // A second Engine whose drafter also observed the unreadable override must stay silent, so the
  // warning is suppressed once per process rather than once per Engine or per pending observation.
  auto second_drafter =
      std::make_unique<Dflash2Drafter>(model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true);
  if (seeded) {
    BlockDrafterTestAccess::SeedUnreadableGammaObservation(*second_drafter);
  } else {
    EXPECT_EQ(propose_width(*second_drafter, context_rows, 16383), expected_width(16383));
  }
  second_drafter->ReleaseAll();
  auto* second_observer = second_drafter.get();
  bool second_observation_consumed = false;
  std::thread second_step{[&] {
    try {
      auto dependencies = Engine::CreateDependencies(target);
      dependencies.dflash2_drafter = std::move(second_drafter);
      const auto engine = std::make_shared<Engine>(target, std::move(dependencies));
      auto* c_engine = reinterpret_cast<OgaEngine*>(engine.get());
      auto buffer = c_engine->CreateEventBuffer(2);
      const std::array<int32_t, 3> prompt{2, 3, 4};
      auto request = engine->CreateRequest();
      request->BeginTurn(prompt, size_t{2});
      // One event fits the buffer, so this Run drains the queue and reaches deferred delivery.
      EXPECT_EQ(c_engine->Run(*buffer), 1u);
      // The Engine took the drafter's observation, so only the process-wide guard suppressed it.
      second_observation_consumed = !second_observer->TakeUnreadableGammaObservation();
    } catch (const std::exception& error) {
      ADD_FAILURE() << error.what();
    }
  }};
  second_step.join();
  EXPECT_TRUE(second_observation_consumed);
  EXPECT_EQ(warnings, 1u);
}

TEST(Dflash2ConfigTest, UBTreeConfigAliasParsesTreeFieldsAndWarnsAgainstTreeBudget) {
  Config config;
  OverlayConfig(config, R"({
    "model": {
      "decoder": {
        "inputs": {"tree_parent_ids": "tree_parent_ids"}
      },
      "ubtree": {
        "filename": "ubtree.onnx",
        "num_hidden_layers": 5,
        "num_key_value_heads": 4,
        "head_size": 256,
        "block_size": 16,
        "num_draft_tokens": 15,
        "selector_top_k": 64,
        "mask_token_id": 248319,
        "sliding_window": -1,
        "tree_budget": 15,
        "tree_budget_multibatch": 7,
        "supertree_width": 12,
        "tree_depth_bonus": -0.05
      }
    },
    "speculative": {"max_draft_tokens": 15}
  })");

  EXPECT_TRUE(config.model.dflash2.is_ubtree);
  EXPECT_EQ(config.model.dflash2.filename, "ubtree.onnx");
  EXPECT_EQ(config.model.dflash2.tree_budget, 15);
  EXPECT_EQ(config.model.dflash2.tree_budget_multibatch, 7);
  EXPECT_EQ(config.model.dflash2.supertree_width, 12);
  EXPECT_NEAR(config.model.dflash2.tree_depth_bonus, -0.05f, 1e-6f);
  EXPECT_EQ(config.model.decoder.inputs.tree_parent_ids, "tree_parent_ids");
  EXPECT_EQ(CapturedDraftWidthWarnings(config), "");

  config.speculative.max_draft_tokens = 31;
  EXPECT_NE(CapturedDraftWidthWarnings(config).find("model.ubtree.tree_budget"),
            std::string::npos);

  Config conflict_cfg;
  EXPECT_THROW(OverlayConfig(conflict_cfg, R"({
    "model": {
      "dflash2": {"filename": "a.onnx"},
      "ubtree": {"filename": "b.onnx"}
    }
  })"),
               std::runtime_error);

  Config range_cfg;
  EXPECT_THROW(OverlayConfig(range_cfg, R"({
    "model": {
      "ubtree": {"tree_budget": 32}
    }
  })"),
               std::runtime_error);
  EXPECT_THROW(OverlayConfig(range_cfg, R"({
    "model": {
      "ubtree": {"tree_budget_long_context": 32}
    }
  })"),
               std::runtime_error);
  EXPECT_NO_THROW(OverlayConfig(range_cfg, R"({
    "model": {
      "ubtree": {"tree_budget": 15, "tree_budget_long_context": 9}
    }
  })"));
  EXPECT_EQ(range_cfg.model.dflash2.tree_budget_long_context, 9);

  // is_ubtree resolves after the section regardless of key order, and contradictions are rejected.
  for (const char* json : {R"({"model": {"dflash2": {"tree_budget": 7, "is_ubtree": false}}})",
                           R"({"model": {"dflash2": {"is_ubtree": false, "tree_budget": 7}}})",
                           R"({"model": {"ubtree": {"is_ubtree": false}}})"}) {
    Config order_cfg;
    EXPECT_THROW(OverlayConfig(order_cfg, json), std::runtime_error) << json;
  }
  for (const char* json : {R"({"model": {"dflash2": {"tree_budget": 7, "is_ubtree": true}}})",
                           R"({"model": {"dflash2": {"is_ubtree": true, "tree_budget": 7}}})"}) {
    Config order_cfg;
    OverlayConfig(order_cfg, json);
    EXPECT_TRUE(order_cfg.model.dflash2.is_ubtree) << json;
  }
  Config linear_cfg;
  OverlayConfig(linear_cfg, R"({"model": {"dflash2": {"is_ubtree": false}}})");
  EXPECT_FALSE(linear_cfg.model.dflash2.is_ubtree);

  // Tree verification has no independent-proposal path.
  Config independent_cfg;
  EXPECT_THROW(OverlayConfig(independent_cfg, R"({
    "model": {"ubtree": {"tree_budget": 7, "sampled_proposal": "independent"}}
  })"),
               std::runtime_error);

  // Only engine-hosted drafters use the wider draft bound; n-gram keeps its own limit of 16.
  Config ngram_cfg;
  EXPECT_THROW(OverlayConfig(ngram_cfg, R"({"speculative": {"ngram_size": 3, "max_draft_tokens": 20}})"),
               std::runtime_error);
  EXPECT_NO_THROW(OverlayConfig(ngram_cfg, R"({"speculative": {"ngram_size": 3, "max_draft_tokens": 16}})"));
  Config hosted_cfg;
  EXPECT_NO_THROW(OverlayConfig(hosted_cfg, R"({"speculative": {"max_draft_tokens": 20}})"));

  // tree_budget_multibatch caps the base budget instead of replacing it.
  Config multibatch_cfg;
  OverlayConfig(multibatch_cfg, R"({"model": {"ubtree": {"tree_budget": 5, "tree_budget_multibatch": 7}}})");
  EXPECT_EQ(EffectiveUbTreeDraftCap(multibatch_cfg, /*batch_size=*/4, /*committed_seq_len=*/64), 5u);
  EXPECT_EQ(EffectiveUbTreeDraftCap(multibatch_cfg, /*batch_size=*/1, /*committed_seq_len=*/64), 5u);

  Config trellis_cfg;
  OverlayConfig(trellis_cfg, R"({
    "model": {
      "decoder": {
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "shared_initializers": [{"name": "lm_head.trellis", "data_file": "model_exl3.safetensors", "offset": "0", "length": "16", "data_type": 2, "shape": [4, 4]}]
      },
      "ubtree": {"tree_budget": 15, "tree_budget_multibatch": 7}
    }
  })");
  EXPECT_EQ(EffectiveUbTreeDraftCap(trellis_cfg, /*batch_size=*/1, /*committed_seq_len=*/8192), 15u);
  EXPECT_EQ(EffectiveUbTreeDraftCap(trellis_cfg, /*batch_size=*/1, /*committed_seq_len=*/16384), 9u);
  EXPECT_EQ(EffectiveUbTreeDraftCap(trellis_cfg, /*batch_size=*/4, /*committed_seq_len=*/32768), 7u);

  Config int4_cfg;
  OverlayConfig(int4_cfg, R"({
    "model": {
      "decoder": {
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "shared_initializers": [{"name": "lm_head.MatMul.weight_Q4", "data_file": "model.onnx.data", "offset": "0", "length": "16", "data_type": 2, "shape": [4, 4]}]
      },
      "ubtree": {"tree_budget": 15}
    }
  })");
  EXPECT_EQ(EffectiveUbTreeDraftCap(int4_cfg, /*batch_size=*/1, /*committed_seq_len=*/32768), 15u);
}

TEST(Dflash2ConfigTest, BuildUbTreeProposalConstructsValidTopologicalTree) {
  BlockDrafterLattice lattice;
  lattice.top_k = 4;
  // Depth 0: candidates {100, 101, 102, 103}; Depth 1: {200, 201, 202, 203}; Depth 2: {300, 301, 302, 303}
  lattice.candidate_ids = {
      100,
      101,
      102,
      103,
      200,
      201,
      202,
      203,
      300,
      301,
      302,
      303,
  };
  lattice.scores.assign(lattice.Steps() * lattice.top_k * lattice.top_k, std::log(0.25f));
  const auto set_row = [&](size_t depth, size_t parent, const std::array<float, 4>& probabilities) {
    std::transform(probabilities.begin(), probabilities.end(),
                   lattice.scores.begin() + (depth * 4 + parent) * 4,
                   [](float probability) { return std::log(probability); });
  };
  set_row(0, 0, {0.60f, 0.30f, 0.07f, 0.03f});
  set_row(1, 0, {0.80f, 0.12f, 0.04f, 0.04f});
  set_row(1, 1, {0.05f, 0.05f, 0.85f, 0.05f});
  set_row(2, 0, {0.90f, 0.04f, 0.03f, 0.03f});

  std::vector<int32_t> draft_tokens;
  std::vector<int32_t> parent_ids;
  std::vector<int32_t> depths;
  BuildUbTreeProposal(lattice, /*anchor_token=*/42, /*max_draft_nodes=*/5,
                      /*supertree_width=*/3, /*depth_bonus=*/0.0f,
                      draft_tokens, parent_ids, depths);

  ASSERT_EQ(draft_tokens.size(), 5u);
  ASSERT_EQ(parent_ids.size(), 6u);
  ASSERT_EQ(depths.size(), 6u);
  EXPECT_EQ(parent_ids[0], -1);
  EXPECT_EQ(depths[0], 0);

  // Verify topological parent ordering (0 <= parent[u] < u), depth consistency, and distinct sibling tokens.
  for (size_t u = 1; u < parent_ids.size(); ++u) {
    ASSERT_GE(parent_ids[u], 0);
    ASSERT_LT(static_cast<size_t>(parent_ids[u]), u);
    EXPECT_EQ(depths[u], depths[static_cast<size_t>(parent_ids[u])] + 1);
    for (size_t v = u + 1; v < parent_ids.size(); ++v) {
      if (parent_ids[v] == parent_ids[u]) {
        EXPECT_NE(draft_tokens[v - 1], draft_tokens[u - 1]);
      }
    }
  }
  // Select the highest joint probabilities: 100 (.60), 200 (.48), 300 (.432), 101 (.30), 202 (.255).
  const std::vector<int32_t> expected_sorted_drafts{100, 101, 200, 202, 300};
  std::vector<int32_t> sorted_drafts = draft_tokens;
  std::sort(sorted_drafts.begin(), sorted_drafts.end());
  EXPECT_EQ(sorted_drafts, expected_sorted_drafts);

  // Verify NaN/Inf resilience, duplicate sibling deduplication, and positive-score prefix closure.
  BlockDrafterLattice edge_lattice;
  edge_lattice.top_k = 4;
  edge_lattice.candidate_ids = {7, 7, 8, 9, 20, 21, 22, 23};
  edge_lattice.scores.assign(2 * 16, std::numeric_limits<float>::quiet_NaN());
  edge_lattice.scores[0 * 16 + 0 * 4 + 0] = -0.1f;
  edge_lattice.scores[0 * 16 + 0 * 4 + 1] = -0.2f;  // duplicate token 7 under root 0
  edge_lattice.scores[0 * 16 + 0 * 4 + 2] = -0.5f;  // token 8
  edge_lattice.scores[1 * 16 + 2 * 4 + 0] = 1e-5f;  // slight positive fast-math log_softmax noise
  std::vector<int32_t> edge_tokens, edge_parents, edge_depths;
  EXPECT_NO_THROW(BuildUbTreeProposal(edge_lattice, 1, /*budget=*/2, /*supertree_width=*/4, 0.0f,
                                      edge_tokens, edge_parents, edge_depths));
  ASSERT_EQ(edge_tokens.size(), 2u);
  EXPECT_NE(edge_tokens[0], edge_tokens[1]);
}

TEST(Dflash2ConfigTest, BuildUbTreeProposalNormalizesRawSelectorLogits) {
  const BlockDrafterLattice lattice{
      2,
      {10, 11, 20, 21},
      {1.0f, 1.25f, 0.0f, 0.0f,
       100.0f, 91.0f, 1.0f, 1.0f},
  };
  std::vector<int32_t> tokens, parents, depths;
  BuildUbTreeProposal(lattice, 42, /*budget=*/1, /*supertree_width=*/2, 0.0f, tokens, parents, depths);
  EXPECT_EQ(tokens, (std::vector<int32_t>{11}));

  // Token 20 under 10 has ~0.438 joint probability, more than either child under 11 (~0.281).
  BuildUbTreeProposal(lattice, 42, /*budget=*/3, /*supertree_width=*/2, 0.0f, tokens, parents, depths);
  EXPECT_EQ(tokens, (std::vector<int32_t>{11, 10, 20}));
  EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 0, 2}));
  EXPECT_EQ(depths, (std::vector<int32_t>{0, 1, 1, 2}));
}

TEST(Dflash2ConfigTest, UbTreeTemperatureWidensTheTreeAndReportsPathProbabilities) {
  // Depth 0 prefers 10 (logit 3) over 11 (logit 0); each depth-1 row is peaked on candidate 20.
  const BlockDrafterLattice lattice{
      2,
      {10, 11, 20, 21},
      {3.0f, 0.0f, 0.0f, 0.0f,
       2.0f, 0.0f, 2.0f, 0.0f},
  };
  std::vector<int32_t> tokens, parents, depths;
  std::vector<float> log_probs, scores;
  // At temperature 1 both continuations of 10 (p = 0.953 * 0.881 = 0.839 and 0.953 * 0.119 = 0.113) outrank the
  // sibling 11 (p = 0.047).
  BuildUbTreeProposal(lattice, 42, /*budget=*/3, /*supertree_width=*/2, 0.0f, tokens, parents, depths, 1.0f,
                      &log_probs, &scores);
  EXPECT_EQ(tokens, (std::vector<int32_t>{10, 20, 21}));
  EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 1, 1}));
  // At temperature 4 the sibling (1 / (exp(0.75) + 1) = 0.32) outranks 10 -> 21 (0.68 * 0.38 = 0.26).
  BuildUbTreeProposal(lattice, 42, /*budget=*/3, /*supertree_width=*/2, 0.0f, tokens, parents, depths, 4.0f,
                      &log_probs, &scores);
  EXPECT_EQ(tokens, (std::vector<int32_t>{10, 11, 20}));
  EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 0, 1}));
  // The reported log-probabilities stay at temperature 1, whatever ranked the paths; scores never rise to a child.
  ASSERT_EQ(log_probs.size(), 3u);
  const double p10 = 1.0 / (1.0 + std::exp(-3.0));
  const double p20 = 1.0 / (1.0 + std::exp(-2.0));
  EXPECT_NEAR(std::exp(log_probs[0]), p10, 1e-5);
  EXPECT_NEAR(std::exp(log_probs[1]), 1.0 - p10, 1e-5);
  EXPECT_NEAR(std::exp(log_probs[2]), p10 * p20, 1e-5);
  ASSERT_EQ(scores.size(), 3u);
  EXPECT_GE(scores[0], scores[2]);
}

TEST(Dflash2ConfigTest, WideUbTreeBeamSelectsTheBestFirstTree) {
  // With a beam as wide as the budget, no path the budget selects can fall out of the beam, so the selection is the
  // budget's best nodes over all lattice paths, which a best-first search finds directly. The builder drops beam paths
  // that the budget's nodes already outscore, so this also checks that dropping them never changes the tree.
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  for (int trial = 0; trial < 300; ++trial) {
    const size_t top_k = 2 + static_cast<size_t>(trial % 15);
    const size_t steps = 1 + static_cast<size_t>(trial % 6);
    const size_t budget = 1 + static_cast<size_t>(trial % 7) % top_k;
    BlockDrafterLattice lattice;
    lattice.top_k = top_k;
    lattice.candidate_ids.resize(steps * top_k);
    lattice.scores.resize(steps * top_k * top_k);
    for (size_t i = 0; i < lattice.candidate_ids.size(); ++i) lattice.candidate_ids[i] = static_cast<int32_t>(i);
    for (float& score : lattice.scores) score = normal(rng);
    std::vector<int32_t> tokens, parents, depths;
    BuildUbTreeProposal(lattice, 1, budget, /*supertree_width=*/budget, 0.0f, tokens, parents, depths);

    // Best-first reference: expand the open path of highest log-probability, `budget` times.
    struct Path {
      float log_prob;
      std::vector<size_t> slots;  // candidate slot per depth
    };
    std::vector<Path> open{{0.0f, {}}};
    std::vector<std::vector<int32_t>> expected;
    std::vector<Path> chosen;
    while (expected.size() < budget) {
      // Children of every chosen path and of the root, not yet chosen.
      std::vector<Path> frontier;
      std::vector<Path> parents_to_expand{{0.0f, {}}};
      parents_to_expand.insert(parents_to_expand.end(), chosen.begin(), chosen.end());
      for (const Path& parent : parents_to_expand) {
        const size_t depth = parent.slots.size();
        if (depth >= steps) continue;
        const size_t prev = depth == 0 ? 0 : parent.slots.back();
        const float* row = lattice.scores.data() + (depth * top_k + prev) * top_k;
        const float max_v = *std::max_element(row, row + top_k);
        float sum = 0.0f;
        for (size_t c = 0; c < top_k; ++c) sum += std::exp(row[c] - max_v);
        for (size_t c = 0; c < top_k; ++c) {
          Path child{parent.log_prob + (row[c] - max_v) - std::log(sum), parent.slots};
          child.slots.push_back(c);
          const bool taken = std::any_of(chosen.begin(), chosen.end(),
                                         [&](const Path& p) { return p.slots == child.slots; });
          if (!taken) frontier.push_back(std::move(child));
        }
      }
      if (frontier.empty()) break;
      const auto best = std::max_element(frontier.begin(), frontier.end(),
                                         [](const Path& a, const Path& b) { return a.log_prob < b.log_prob; });
      chosen.push_back(*best);
      std::vector<int32_t> path_tokens;
      for (size_t d = 0; d < best->slots.size(); ++d) {
        path_tokens.push_back(lattice.candidate_ids[d * top_k + best->slots[d]]);
      }
      expected.push_back(std::move(path_tokens));
    }
    std::vector<std::vector<int32_t>> actual;
    for (size_t node = 1; node <= tokens.size(); ++node) {
      std::vector<int32_t> path_tokens;
      for (int32_t cur = static_cast<int32_t>(node); cur > 0; cur = parents[static_cast<size_t>(cur)]) {
        path_tokens.insert(path_tokens.begin(), tokens[static_cast<size_t>(cur) - 1]);
      }
      actual.push_back(std::move(path_tokens));
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, expected) << "trial " << trial;
  }
}

TEST(Dflash2ConfigTest, SampledUbTreeTailTemperatureSharpensTheTailDistribution) {
  // One depth whose row ranks 10 > 11 > 12 > 13; a 2-node budget gives the root two children: the first is the
  // deterministic top candidate and the second is drawn from the tail {11, 12, 13}.
  const BlockDrafterLattice lattice{
      4,
      {10, 11, 12, 13},
      {3.0f, 2.0f, 1.0f, 0.0f,
       0.0f, 0.0f, 0.0f, 0.0f,
       0.0f, 0.0f, 0.0f, 0.0f,
       0.0f, 0.0f, 0.0f, 0.0f},
  };
  const auto tail_of = [&](float tail_temperature) {
    std::mt19937 rng(3);
    std::vector<int32_t> tokens, parents, depths;
    std::vector<TargetTokenSelection> distributions;
    SampleUbTreeProposal(lattice, 1, /*budget=*/2, /*supertree_width=*/4, 0.0f, /*temperature=*/1.0f,
                         /*top_k=*/0, /*top_p=*/1.0f, rng, tokens, parents, depths, distributions, 1.0f,
                         tail_temperature);
    EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 0}));
    return distributions.at(1);
  };
  const auto plain = tail_of(1.0f);
  const auto sharp = tail_of(0.5f);
  ASSERT_EQ(plain.indices, (std::vector<int32_t>{11, 12, 13}));
  ASSERT_EQ(sharp.indices, plain.indices);
  // At tail temperature 0.5 each tail probability is proportional to the square of the plain one.
  float sum = 0.0f;
  for (float p : plain.probs) sum += p * p;
  for (size_t i = 0; i < plain.probs.size(); ++i) {
    EXPECT_NEAR(sharp.probs[i], plain.probs[i] * plain.probs[i] / sum, 1e-6f);
  }
}

TEST(Dflash2ConfigTest, ParsesUbTreeTemperatures) {
  Config config;
  OverlayConfig(config, R"({"model": {"ubtree": {"tree_temperature": 1.5, "tree_tail_temperature": 0.5}}})");
  EXPECT_FLOAT_EQ(config.model.dflash2.tree_temperature, 1.5f);
  EXPECT_FLOAT_EQ(config.model.dflash2.tree_tail_temperature, 0.5f);
  Config bad;
  EXPECT_THROW(OverlayConfig(bad, R"({"model": {"ubtree": {"tree_tail_temperature": 0}}})"), std::runtime_error);
}

TEST(Dflash2ConfigTest, TrimmedUbTreeEqualsTheTreeBuiltForTheSmallerBudget) {
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  for (int trial = 0; trial < 200; ++trial) {
    const size_t top_k = 4 + static_cast<size_t>(trial % 13);
    const size_t steps = 1 + static_cast<size_t>(trial % 15);
    BlockDrafterLattice lattice;
    lattice.top_k = top_k;
    lattice.candidate_ids.resize(steps * top_k);
    lattice.scores.resize(steps * top_k * top_k);
    for (size_t i = 0; i < lattice.candidate_ids.size(); ++i) lattice.candidate_ids[i] = static_cast<int32_t>(i);
    for (float& score : lattice.scores) score = normal(rng);
    const float temperature = trial % 2 == 0 ? 1.0f : 1.5f;
    const float depth_bonus = trial % 3 == 0 ? -0.1f : 0.0f;
    std::vector<int32_t> tokens, parents, depths;
    std::vector<float> log_probs, scores;
    BuildUbTreeProposal(lattice, 1, /*budget=*/15, /*supertree_width=*/12, depth_bonus, tokens, parents, depths,
                        temperature, &log_probs, &scores);
    std::vector<int32_t> small_tokens, small_parents, small_depths;
    std::vector<float> small_log_probs;
    BuildUbTreeProposal(lattice, 1, /*budget=*/7, /*supertree_width=*/12, depth_bonus, small_tokens, small_parents,
                        small_depths, temperature, &small_log_probs);
    TrimUbTreeProposal(7, tokens, parents, depths, log_probs, scores);
    EXPECT_EQ(tokens, small_tokens) << trial;
    EXPECT_EQ(parents, small_parents) << trial;
    EXPECT_EQ(depths, small_depths) << trial;
    EXPECT_EQ(log_probs, small_log_probs) << trial;
  }
  EXPECT_NEAR(UbTreeExpectedTokens(std::vector<float>{0.0f, std::log(0.5f)}), 2.5f, 1e-6f);
}

TEST(Dflash2ConfigTest, SharedNodesGoToTheBestScoresOfAllTrees) {
  const std::vector<std::vector<float>> scores{{-0.1f, -2.0f, -3.0f}, {-1.0f, -1.5f}, {}, {-5.0f, -2.0f}};
  EXPECT_EQ(ShareUbTreeNodes(scores, 3), (std::vector<size_t>{1, 2, 0, 0}));
  EXPECT_EQ(ShareUbTreeNodes(scores, 4), (std::vector<size_t>{2, 2, 0, 0}));  // of equal scores, the first
  EXPECT_EQ(ShareUbTreeNodes(scores, 5), (std::vector<size_t>{2, 2, 0, 1}));
  EXPECT_EQ(ShareUbTreeNodes(scores, 50), (std::vector<size_t>{3, 2, 0, 2}));
  EXPECT_EQ(ShareUbTreeNodes(scores, 0), (std::vector<size_t>{0, 0, 0, 0}));
}

TEST(Dflash2ConfigTest, UbTreeBudgetWeighsTheExpectedTokensAgainstTheRowCost) {
  // In order of their score, the nodes add 0.8, 0.5, 0.2 and 0.05 tokens.
  const std::vector<float> scores{std::log(0.5f), std::log(0.8f), std::log(0.05f), std::log(0.2f)};
  const auto budget = [&](float row_cost) { return BestUbTreeBudget(scores, scores, row_cost); };
  EXPECT_EQ(budget(0.001f), 4u);
  EXPECT_EQ(budget(0.05f), 3u);  // 2.5 / 1.15 is more than 2.3 / 1.1 and 2.55 / 1.2
  EXPECT_EQ(budget(0.12f), 2u);  // 2.3 / 1.24 is more than 1.8 / 1.12 and 2.5 / 1.36
  EXPECT_EQ(budget(4.0f), 1u);
  EXPECT_EQ(BestUbTreeBudget({}, {}, 0.03f), 0u);
  EXPECT_THROW(BestUbTreeBudget(scores, {}, 0.03f), std::logic_error);
}

TEST(Dflash2ConfigTest, ParsesAdaptiveUbTreeOptions) {
  Config config;
  OverlayConfig(config, R"({"model": {"ubtree": {"tree_budget": 15, "adaptive_tree_budget": 7,
                                                 "adaptive_tree_cost_ratio": 1.22}}})");
  EXPECT_EQ(config.model.dflash2.adaptive_tree_budget, 7);
  EXPECT_FLOAT_EQ(config.model.dflash2.adaptive_tree_cost_ratio, 1.22f);
  // The smaller tree of a single request replays a captured graph; other partial widths do not.
  EXPECT_TRUE(IsAdaptiveUbTreeStep(config.model.dflash2, 1, 16, 8));
  EXPECT_FALSE(IsAdaptiveUbTreeStep(config.model.dflash2, 2, 16, 8));
  EXPECT_FALSE(IsAdaptiveUbTreeStep(config.model.dflash2, 1, 16, 7));

  Config no_ratio;
  EXPECT_THROW(OverlayConfig(no_ratio, R"({"model": {"ubtree": {"tree_budget": 15, "adaptive_tree_budget": 7}}})"),
               std::runtime_error);
  Config too_wide;
  EXPECT_THROW(OverlayConfig(too_wide, R"({"model": {"ubtree": {"tree_budget": 7, "adaptive_tree_budget": 7,
                                                                 "adaptive_tree_cost_ratio": 1.2}}})"),
               std::runtime_error);
}

TEST(Dflash2ConfigTest, RuntimeProfileOverlaysDrafterSettings) {
  const auto make = [](const char* drafter, const char* overlay) {
    Config config;
    OverlayConfig(config, std::string{R"({"model": {"ubtree": {)"} + drafter +
                              R"(}}, "runtime_profiles": [{"id": "32gb", "eligibility": {
                                "minimum_total_device_memory_bytes": 30, "maximum_total_device_memory_bytes": 36},
                                "overlay": {"model": {"dflash2": {)" +
                              overlay + "}}}}]}");
    return config;
  };
  constexpr auto kDrafter = R"("tree_budget": 15, "adaptive_tree_budget": 7, "adaptive_tree_cost_ratio": 1.2,
                               "session_options": {"ep.cuda.a": "0", "ep.cuda.b": "1"})";
  constexpr auto kOverlay = R"("adaptive_tree_budget": 0, "session_options": {"ep.cuda.a": "2", "ep.cuda.c": "3"})";
  auto config = make(kDrafter, kOverlay);
  ApplyRuntimeProfile(config, 40);  // not selected
  EXPECT_EQ(config.model.dflash2.adaptive_tree_budget, 7);
  ApplyRuntimeProfile(config, 32);
  EXPECT_EQ(config.model.dflash2.adaptive_tree_budget, 0);
  const auto& entries = config.model.dflash2.session_options->config_entries;
  EXPECT_EQ((std::map<std::string, std::string>(entries.begin(), entries.end())),
            (std::map<std::string, std::string>{{"ep.cuda.a", "2"}, {"ep.cuda.b", "1"}, {"ep.cuda.c", "3"}}));

  auto no_options = make(R"("tree_budget": 15)", kOverlay);
  EXPECT_THROW(ApplyRuntimeProfile(no_options, 32), std::runtime_error);
  auto too_wide = make(kDrafter, R"("adaptive_tree_budget": 15)");
  EXPECT_THROW(ApplyRuntimeProfile(too_wide, 32), std::runtime_error);
}

TEST(Dflash2ConfigTest, CopyDrafterContinuesRepeatedText) {
  Config config;
  OverlayConfig(config, R"({"model": {"ubtree": {"tree_budget": 15, "copy_min_match": 12}}})");
  EXPECT_EQ(config.model.dflash2.copy_min_match, 12);
  Config invalid;
  EXPECT_THROW(OverlayConfig(invalid, R"({"model": {"ubtree": {"tree_budget": 15, "copy_min_match": 3}}})"),
               std::runtime_error);

  const auto tokens = [](const CopyDrafter::Proposal& proposal) {
    return std::vector<int32_t>(proposal.tokens.begin(), proposal.tokens.end());
  };
  // 100 .. 139, a separator, then the text again from 110 on.
  std::vector<int32_t> history(40);
  std::iota(history.begin(), history.end(), 100);
  history.push_back(7);
  for (int32_t token = 110; token < 113; ++token) history.push_back(token);
  CopyDrafter drafter(4);
  EXPECT_TRUE(drafter.Propose(history, 5).tokens.empty());  // three tokens match
  history.push_back(113);
  auto proposal = drafter.Propose(history, 5);
  EXPECT_EQ(tokens(proposal), (std::vector<int32_t>{114, 115, 116, 117, 118}));
  EXPECT_FALSE(proposal.proven);

  // Five of five tokens held, and the copy goes on behind them.
  for (int32_t token = 114; token < 120; ++token) history.push_back(token);
  proposal = drafter.Propose(history, 3);
  EXPECT_EQ(tokens(proposal), (std::vector<int32_t>{120, 121, 122}));
  EXPECT_TRUE(proposal.proven);
  // The text ends after 139, which the separator follows.
  for (int32_t token = 120; token < 139; ++token) history.push_back(token);
  EXPECT_EQ(tokens(drafter.Propose(history, 4)), (std::vector<int32_t>{139, 7, 110, 111}));

  // A rewind drops the positions that no longer exist.
  history.resize(45);
  EXPECT_EQ(tokens(drafter.Propose(history, 2)), (std::vector<int32_t>{114, 115}));
}

TEST(Dflash2ConfigTest, CopyDrafterRestsAfterMisses) {
  // Every record repeats the same six tokens and continues with a new one.
  std::vector<int32_t> history;
  CopyDrafter drafter(4);
  std::vector<bool> proposed;
  for (int32_t record = 0; record < 10; ++record) {
    for (int32_t token = 1; token <= 6; ++token) history.push_back(token);
    proposed.push_back(!drafter.Propose(history, 8).tokens.empty());
    history.push_back(1000 + record);
  }
  // Two misses in a row stop the copies for two rounds, the next one for four.
  EXPECT_EQ(proposed, (std::vector<bool>{false, true, true, false, false, true, false, false, false, false}));
}

TEST(Dflash2ConfigTest, AddDraftPathSharesTreeNodes) {
  // The root has the children 10 and 20, and 10 has the child 11.
  std::vector<int32_t> tokens{10, 20, 11};
  std::vector<int32_t> parents{-1, 0, 0, 1};
  std::vector<int32_t> depths{0, 1, 1, 2};
  AddDraftPath(std::vector<int32_t>{10, 11, 12, 13, 14}, 5, tokens, parents, depths);
  EXPECT_EQ(tokens, (std::vector<int32_t>{10, 20, 11, 12, 13}));
  EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 0, 1, 3, 4}));
  EXPECT_EQ(depths, (std::vector<int32_t>{0, 1, 1, 2, 3, 4}));

  tokens.clear();
  parents.clear();
  depths.clear();
  AddDraftPath(std::vector<int32_t>{5, 6}, 5, tokens, parents, depths);
  EXPECT_EQ(tokens, (std::vector<int32_t>{5, 6}));
  EXPECT_EQ(parents, (std::vector<int32_t>{-1, 0, 1}));
  EXPECT_EQ(depths, (std::vector<int32_t>{0, 1, 2}));
}

TEST(Dflash2ConfigTest, VerifyTreeNodeChildrenPreservesTargetDistribution) {
  // A hybrid node: two deterministic children (point masses on 10 and 12) and a sampled child from a tail over
  // {11, 13, 14}; the emitted token must follow p = {0.35, 0.30, 0.25, 0.10} over {10, 11, 12, 13} whichever child
  // (or residual) produced it. Token 14 lies outside p's support.
  const std::vector<int32_t> p_ids{10, 11, 12, 13};
  const std::vector<float> p_probs{0.35f, 0.30f, 0.25f, 0.10f};
  const TargetTokenSelection det_a{-1, {10}, {1.0f}};
  const TargetTokenSelection det_b{-1, {12}, {1.0f}};
  const TargetTokenSelection tail{-1, {11, 13, 14}, {0.2f, 0.5f, 0.3f}};
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  const std::function<float()> uniform = [&]() { return unit(rng); };
  constexpr int kTrials = 200000;
  std::map<int32_t, int> counts;
  int accepted = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    std::vector<int32_t> tokens{10, 12, 0};
    tokens[2] = tail.indices[std::discrete_distribution<size_t>(tail.probs.begin(), tail.probs.end())(rng)];
    const std::vector<const TargetTokenSelection*> proposals{&det_a, &det_b, &tail};
    int child = -1;
    const int32_t token = VerifyTreeNodeChildren(p_ids, p_probs, tokens, proposals, uniform, child);
    if (child >= 0) {
      EXPECT_EQ(token, tokens[static_cast<size_t>(child)]);
      ++accepted;
    }
    ++counts[token];
  }
  EXPECT_EQ(counts.count(14), 0u);
  for (size_t i = 0; i < p_ids.size(); ++i) {
    EXPECT_NEAR(static_cast<double>(counts[p_ids[i]]) / kTrials, p_probs[i], 0.005) << "token " << p_ids[i];
  }
  // 0.35 + 0.25 from the point masses, then the sampled tail child against the residual {11: 0.75, 13: 0.25}:
  // sum_x min(p_res(x), q(x)) = min(0.75, 0.2) + min(0.25, 0.5) = 0.45 of the remaining 0.40.
  EXPECT_NEAR(static_cast<double>(accepted) / kTrials, 0.60 + 0.40 * 0.45, 0.005);
}

TEST(Dflash2ConfigTest, SampleUbTreeProposalAndResidualVerificationPreserveTargetDistribution) {
  // 2-depth lattice over 4 candidate tokens {10, 11, 12, 13} with a skewed / mismatched drafter
  // vs target p_target = {0.35, 0.30, 0.25, 0.10}, verifying:
  //   1. Topological invariants and distinct sibling tokens without replacement.
  //   2. Multi-round residual tree rejection sampling reproduces p_target to statistical precision.
  //   3. Multi-sibling stochastic acceptance beats single-child deterministic matching.
  BlockDrafterLattice lattice;
  lattice.top_k = 4;
  lattice.candidate_ids = {10, 11, 12, 13, 20, 21, 22, 23};
  lattice.scores.assign(2 * 16, -5.0f);
  // Root draft log-probs intentionally differ from p_target so rejection + residual rounds fire often:
  lattice.scores[0 * 16 + 0 * 4 + 0] = -0.60f;  // tok 10
  lattice.scores[0 * 16 + 0 * 4 + 1] = -1.40f;  // tok 11
  lattice.scores[0 * 16 + 0 * 4 + 2] = -1.60f;  // tok 12
  lattice.scores[0 * 16 + 0 * 4 + 3] = -2.20f;  // tok 13
  for (size_t p = 0; p < 4; ++p) {
    lattice.scores[1 * 16 + p * 4 + 0] = -0.5f;
    lattice.scores[1 * 16 + p * 4 + 1] = -1.0f;
  }

  const std::vector<int32_t> target_indices{10, 11, 12, 13};
  const std::vector<float> target_probs{0.35f, 0.30f, 0.25f, 0.10f};

  std::mt19937 draft_rng(12345);
  std::mt19937 verify_rng(67890);
  std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

  constexpr int kTrials = 25000;
  std::array<int, 4> emitted_counts{};
  int accepted_root_count = 0;

  std::vector<int32_t> tokens, parents, depths;
  std::vector<TargetTokenSelection> dists;
  for (int trial = 0; trial < kTrials; ++trial) {
    SampleUbTreeProposal(lattice, /*anchor_token=*/1, /*budget=*/3, /*supertree_width=*/2,
                         /*depth_bonus=*/0.0f,
                         /*temperature=*/1.0f, /*top_k=*/4, /*top_p=*/1.0f,
                         draft_rng, tokens, parents, depths, dists);
    ASSERT_FALSE(tokens.empty());
    ASSERT_EQ(parents.size(), tokens.size() + 1);
    ASSERT_EQ(depths.size(), tokens.size() + 1);
    ASSERT_EQ(dists.size(), tokens.size());
    for (size_t u = 1; u < parents.size(); ++u) {
      ASSERT_GE(parents[u], 0);
      ASSERT_LT(static_cast<size_t>(parents[u]), u);
      for (size_t v = u + 1; v < parents.size(); ++v) {
        if (parents[v] == parents[u]) {
          EXPECT_NE(tokens[v - 1], tokens[u - 1]);
        }
      }
    }

    // Run the exact root-level multi-round residual tree verification step.
    std::vector<float> residual = target_probs;
    int32_t out_tok = -1;
    for (size_t node = 1; node <= tokens.size(); ++node) {
      if (parents[node] != 0) continue;
      const int32_t d_tok = tokens[node - 1];
      const auto& q_dist = dists[node - 1];
      const float p_x = GetSparseTokenProbability(target_indices, residual, d_tok);
      const float q_x = GetSparseTokenProbability(q_dist.indices, q_dist.probs, d_tok);
      const float acc = q_x > 0.0f ? std::min(1.0f, p_x / q_x) : 0.0f;
      if (uniform(verify_rng) < acc) {
        out_tok = d_tok;
        ++accepted_root_count;
        break;
      }
      float sum_res = 0.0f;
      for (size_t k = 0; k < target_indices.size(); ++k) {
        const float q_yk = GetSparseTokenProbability(q_dist.indices, q_dist.probs, target_indices[k]);
        residual[k] = std::max(0.0f, residual[k] - q_yk);
        sum_res += residual[k];
      }
      if (sum_res > 0.0f) {
        for (float& v : residual) v /= sum_res;
      } else {
        out_tok = d_tok;
        ++accepted_root_count;
        break;
      }
    }
    if (out_tok < 0) {
      out_tok = SampleSparseToken(target_indices, residual, verify_rng);
    }
    ASSERT_GE(out_tok, 10);
    ASSERT_LE(out_tok, 13);
    ++emitted_counts[static_cast<size_t>(out_tok - 10)];
  }

  for (size_t k = 0; k < 4; ++k) {
    EXPECT_NEAR(static_cast<double>(emitted_counts[k]) / kTrials, target_probs[k], 0.012)
        << "Token index " << k << " diverged from exact target distribution";
  }
  // Single deterministic argmax child (tok 10) could accept at most p(10) = 0.35; SpecInfer
  // multi-sibling without-replacement sampling accepts > 0.80 here.
  EXPECT_GT(static_cast<double>(accepted_root_count) / kTrials, 0.78);
}

TEST(Dflash2ConfigTest, FifteenDraftAdaptiveCostsUseTheirWidthsAndPriors) {
  const auto root = WriteAnchorRowIndexDrafterModel(16, 16);
  auto config = MakeDflash2Config();
  config.config_path = fs::path{root.string()};
  auto& draft = config.model.dflash2;
  draft.filename = "dflash2_anchor.onnx";
  draft.num_hidden_layers = draft.num_key_value_heads = draft.head_size = 1;
  draft.block_size = 16;
  draft.num_draft_tokens = 15;
  draft.selector_top_k = 16;
  draft.sliding_window = 16;
  draft.inputs.anchor_row_index = "anchor_row_index";
  auto model = std::make_shared<Dflash2Model>(CreateDflash2Config(config), GetOrtEnv());
  Dflash2Drafter drafter{model, 4, Dflash2Drafter::PoolBlocks(config, 4, 1), 1, true};
  const auto costs = [&] { return BlockDrafterTestAccess::AdaptiveVerifyCosts(drafter, 8192); };
  const std::array<float, 3> priors{0.86f, 0.88f, 1.0f};
  EXPECT_EQ(costs(), priors);
  // Verify rows 3 and 5 are 7-draft widths only, so they train nothing here.
  drafter.RecordDflash2VerifyStepLatency(3, 5.0f, 8192, 8193, false);
  drafter.RecordDflash2VerifyStepLatency(5, 5.0f, 8192, 8193, false);
  EXPECT_EQ(costs(), priors);
  // 16 verify rows train the 15-draft width; the unseen 3- and 7-draft widths follow it at the priors' ratios.
  drafter.RecordDflash2VerifyStepLatency(16, 10.0f, 8192, 8193, false);
  EXPECT_FLOAT_EQ(costs()[0], 8.6f);
  EXPECT_FLOAT_EQ(costs()[1], 8.8f);
  EXPECT_FLOAT_EQ(costs()[2], 10.0f);
  drafter.RecordDflash2VerifyStepLatency(8, 9.5f, 8192, 8193, false);
  EXPECT_FLOAT_EQ(costs()[1], 9.5f);
}

#if USE_CUDA
TEST(PrefixSnapshotCacheTest, CudaSizeChurnReclaimsPhysicalBacking) {
  if (!std::getenv("ORTGENAI_TEST_CUDA_SNAPSHOT_CHURN")) {
    GTEST_SKIP() << "Set ORTGENAI_TEST_CUDA_SNAPSHOT_CHURN with an admitted CUDA device and registered CUDA EP";
  }
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged");
  ClearProviders(*config);
  SetProviderOption(*config, "cuda", {}, {});
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto* device = model->p_device_;
  ASSERT_EQ(device->GetType(), DeviceType::CUDA);
  size_t initial_free, total;
  device->Synchronize();
  device->GetAvailableMemory(initial_free, total);
  constexpr size_t mib = 1024 * 1024;
  auto cache = std::make_shared<PrefixSnapshotCache>(
      std::array<size_t, 3>{64 * mib, 64 * mib, 0}, 1);
  for (size_t size : {16 * mib, 32 * mib, 8 * mib, 24 * mib}) {
    SCOPED_TRACE(size);
    ASSERT_TRUE(cache->SetDeviceMemoryLimit(64 * mib, device));
    auto entry = std::make_shared<PrefixSnapshotCache::Entry>();
    entry->type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    entry->shapes = {{static_cast<int64_t>(size)}};
    ASSERT_TRUE(cache->Allocate(entry, device));
    ASSERT_EQ(entry->tier, PrefixSnapshotCache::Tier::Vram);
    device->Synchronize();
    size_t resident_free;
    device->GetAvailableMemory(resident_free, total);
    std::cout << "snapshot_churn bytes=" << size << " physical_free=" << resident_free
              << " logical_vram=" << cache->Used()[0] << '\n';
    ASSERT_TRUE(cache->SetDeviceMemoryLimit(0, device));
    device->Synchronize();
    size_t reclaimed_free;
    device->GetAvailableMemory(reclaimed_free, total);
    std::cout << "snapshot_reclaimed physical_free=" << reclaimed_free
              << " logical_vram=" << cache->Used()[0] << " limit=0\n";
    EXPECT_EQ(cache->Used()[0], 0u);
    EXPECT_GE(reclaimed_free, resident_free + size);
  }
}
#endif

}  // namespace Generators::test
