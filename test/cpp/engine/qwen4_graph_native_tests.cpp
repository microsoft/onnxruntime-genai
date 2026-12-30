// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engine_test_helpers.h"
#include "logging.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/qwen4_graph.h"
#include "scoped-environment-variable.h"

#if USE_CUDA

namespace Generators {

struct Qwen4GraphEngineTestPeer {
  struct SidePlane {
    std::string name;
    void* input{};
    std::vector<void*> outputs;
    std::vector<uint8_t> data;
  };

  static std::vector<SidePlane> Stage0SidePlanes(Qwen4GraphEngine& engine) {
    engine.SyncStream();
    auto& stage = *engine.stage0_;
    std::vector<SidePlane> result;
    for (const auto& [name, tensor] : stage.store) {
      if (!name.ends_with("_side")) continue;
      SidePlane plane;
      plane.name = name;
      plane.input = tensor->value->GetTensorMutableRawData();
      const auto output_name = "present." + name.substr(std::string{"past_key_values."}.size());
      for (int phase = 0; phase < engine.num_banks_; ++phase) {
        const auto& binding = stage.dirs[engine.verify_rows_ - 1][phase].binding;
        const auto names = binding->GetOutputNames();
        const auto values = binding->GetOutputValues();
        const auto found = std::find(names.begin(), names.end(), output_name);
        plane.outputs.push_back(values.at(static_cast<size_t>(found - names.begin()))->GetTensorMutableRawData());
      }
      // Only inspect the mapped first-head prefix, not uncommitted VMM pages.
      const size_t rows = std::min<int64_t>(512, tensor->shape.at(2));
      plane.data.resize(rows * static_cast<size_t>(tensor->shape.at(3)) * Ort::SizeOf(tensor->type));
      result.push_back(std::move(plane));
    }
    engine.plane_.Check(engine.plane_.set_device(stage.device_id), "select Stage 0 for side-plane inspection");
    for (auto& plane : result) {
      engine.plane_.Check(engine.plane_.memcpy_d2h(plane.data.data(), plane.input, plane.data.size(), stage.stream),
                          "read Stage 0 side plane");
    }
    engine.plane_.Check(engine.plane_.stream_sync(stage.stream), "synchronize Stage 0 side-plane inspection");
    engine.plane_.Check(engine.plane_.set_device(engine.stage1_device_id_), "restore Stage 1 after side-plane inspection");
    return result;
  }

  // The index keys of the closed blocks (one 128-channel key per four committed tokens) of each QSA layer of slot 0.
  static std::map<std::string, std::vector<float>> CommittedIndexKeys(Qwen4GraphEngine& engine) {
    engine.SyncStream();
    std::map<std::string, std::vector<float>> result;
    for (const auto& [name, tensor] : engine.shared_) {
      if (!name.ends_with(".index_key")) continue;
      auto& keys = result[name];
      keys.resize(engine.ledger_.Length() / 4 * 128);
      engine.plane_.Check(engine.plane_.memcpy_d2h(keys.data(), tensor->ptr, keys.size() * sizeof(float), engine.stream_),
                          "read index keys");
    }
    engine.SyncStream();
    return result;
  }

  static auto ActiveRowsStats(const Qwen4GraphEngine& engine) { return engine.active_rows_stats_; }
  static int VerifyRows(const Qwen4GraphEngine& engine) { return engine.verify_rows_; }
  static int ActiveVerifyRows(const Qwen4GraphEngine& engine) { return engine.active_verify_rows_; }
  static int RuleMode(const Qwen4GraphEngine& engine) { return engine.active_rows_rule_mode_; }
  static int ParamMilli(const Qwen4GraphEngine& engine) { return engine.active_rows_cost_milli_; }
  static void EnableActiveRowsStats(Qwen4GraphEngine& engine, bool enabled) {
    engine.active_rows_stats_enabled_ = enabled;
  }

  // Switches the automatic selector (floor 2, no margin) between requests, or turns it off with std::nullopt, without
  // rebuilding the captured verify graphs.
  static void UseActiveRows(Qwen4GraphEngine& engine, std::optional<Qwen4DflashRule> rule, int param_milli) {
    if (!rule) {
      engine.active_verify_rows_ = 0;
      return;
    }
    engine.active_rows_rule_mode_ = static_cast<int>(*rule);
    engine.active_rows_cost_milli_ = param_milli;
    engine.active_rows_floor_ = 2;
    engine.active_rows_margin_ = 0;
    engine.active_verify_rows_ = engine.verify_rows_;
  }
};

}  // namespace Generators

namespace Generators::test {
namespace {

std::shared_ptr<Model> LoadCounterModel(bool warmup = true) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-qwen4");
  config->model.qwen4_graph.warmup = warmup;
  return CreateModel(GetOrtEnv(), std::move(config));
}

std::array<EngineEvent, 2> RunTwoLiveSteps(const std::shared_ptr<Model>& model) {
  auto engine = std::make_shared<Engine>(model);
  TurnOptions options;
  options.max_generated_tokens = 2;
  const std::array<int32_t, 2> prompt{0, 0};
  const auto request = CreateRequestWithPrompt(engine, prompt, options);
  return {RunOne(*engine), RunOne(*engine)};
}

void ExpectOneStateUpdatePerLiveStep(const std::array<EngineEvent, 2>& events) {
  for (size_t step = 0; step < events.size(); ++step) {
    SCOPED_TRACE(step);
    EXPECT_NE(events[step].flags & EngineEventFlagToken, 0u);
    EXPECT_EQ(events[step].error_code, EngineErrorCode::None);
    EXPECT_EQ(events[step].token, static_cast<int32_t>(step + 1));
  }
}

class Qwen4GraphNativeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    Qwen4Plane plane{std::filesystem::path{}};
    const int error = plane.set_device(0);
    if (error != 0) GTEST_SKIP() << "CUDA device unavailable: " << plane.error_string(error);
  }
};

TEST_F(Qwen4GraphNativeTest, ModelLoadedOnAnotherThreadAdvancesOncePerLiveEngineStep) {
  const auto model = std::async(std::launch::async, [] { return LoadCounterModel(); }).get();
  ExpectOneStateUpdatePerLiveStep(RunTwoLiveSteps(model));
}

TEST_F(Qwen4GraphNativeTest, SameThreadWarmupAdvancesOncePerLiveEngineStep) {
  ExpectOneStateUpdatePerLiveStep(RunTwoLiveSteps(LoadCounterModel()));
}

TEST_F(Qwen4GraphNativeTest, SampledTurnsReadTheNativeTargetLogits) {
  auto engine = std::make_shared<Engine>(LoadCounterModel());
  TurnOptions options;
  options.max_generated_tokens = 2;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;
  options.temperature = 0.7f;
  const std::array<int32_t, 2> prompt{0, 0};
  const auto request = CreateRequestWithPrompt(engine, prompt, options);
  ExpectOneStateUpdatePerLiveStep({RunOne(*engine), RunOne(*engine)});
}

TEST_F(Qwen4GraphNativeTest, SequentialEngineThreadsAndTheLoadingThreadAdvanceOncePerLiveStep) {
  const auto model = LoadCounterModel();
  for (int lease = 0; lease < 3; ++lease) {
    SCOPED_TRACE(lease);
    const auto events = std::async(std::launch::async, [&] { return RunTwoLiveSteps(model); }).get();
    ExpectOneStateUpdatePerLiveStep(events);
  }
  ExpectOneStateUpdatePerLiveStep(RunTwoLiveSteps(model));
  ExpectOneStateUpdatePerLiveStep(RunTwoLiveSteps(model));
}

TEST_F(Qwen4GraphNativeTest, DeviceMemoryBudgetValidatesFixedStateWithOrWithoutPrefixCaching) {
  for (bool prefix_caching : {false, true}) {
    for (bool fits : {false, true}) {
      SCOPED_TRACE(prefix_caching);
      SCOPED_TRACE(fits);
      auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-qwen4");
      config->engine.dynamic_batching.emplace();
      auto& batching = *config->engine.dynamic_batching;
      batching.max_batch_size = 1;
      batching.prefix_caching = prefix_caching;
      batching.device_memory_budget_bytes = fits ? uint64_t{1} << 40 : 1;
      batching.device_memory_headroom_bytes = 0;
      if (fits) {
        auto model = CreateModel(GetOrtEnv(), std::move(config));
        EXPECT_FALSE(model->config_->engine.dynamic_batching);
        ExpectOneStateUpdatePerLiveStep(RunTwoLiveSteps(model));
      } else {
        try {
          (void)CreateModel(GetOrtEnv(), std::move(config));
          FAIL() << "A one-byte budget cannot fit the native state";
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string{error.what()}.find("device_memory_budget_bytes is too small"), std::string::npos);
        }
      }
    }
  }
}

TEST_F(Qwen4GraphNativeTest, UtilizationLimitControlsDefaultOnSnapshotReuseAfterNormalization) {
  for (bool retain_snapshots : {false, true}) {
    SCOPED_TRACE(retain_snapshots);
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-qwen4");
    config->engine.dynamic_batching.emplace();
    auto& batching = *config->engine.dynamic_batching;
    batching.max_batch_size = 1;
    ASSERT_FALSE(batching.prefix_caching.has_value());
    batching.gpu_utilization_factor = retain_snapshots ? 1.0f : std::numeric_limits<float>::min();
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    ASSERT_FALSE(model->config_->engine.dynamic_batching);
    auto engine = std::make_shared<Engine>(model);
    TurnOptions options;
    options.max_generated_tokens = 2;
    const std::array<int32_t, 2> prompt{0, 0};
    for (int repeat = 0; repeat < 2; ++repeat) {
      auto request = CreateRequestWithPrompt(engine, prompt, options);
      ExpectOneStateUpdatePerLiveStep({RunOne(*engine), RunOne(*engine)});
      EXPECT_EQ(request->TurnCachedPromptTokens(), retain_snapshots && repeat != 0 ? prompt.size() : 0u);
      request->Close();
    }
    ASSERT_TRUE(engine->PrefixCacheStats());
    EXPECT_EQ(engine->PrefixCacheStats()->hits, retain_snapshots ? 1u : 0u);
  }
}

TEST_F(Qwen4GraphNativeTest, AdaptiveBudgetEnvironmentDefaultsAndOptOutReachTheNativeSession) {
  struct Case {
    std::optional<std::string> value;
    const char* reserve;
  };
  constexpr const char* kAdaptiveReserve = "5901778944";
  constexpr const char* kOptOutReserve = "6442450944";
  const Case cases[] = {
      {std::nullopt, kAdaptiveReserve},
      {"", kAdaptiveReserve},
      {"1", kAdaptiveReserve},
      {"true", kAdaptiveReserve},
      {"0", kOptOutReserve},
      {"false", kOptOutReserve},
  };
  for (const auto& [value, reserve] : cases) {
    SCOPED_TRACE(value ? *value : "<unset>");
    const ScopedEnvironmentVariable env{"ORT_QWEN4_ADAPTIVE_CTX_BUDGET", value};
    const auto model = LoadCounterModel(false);
    size_t size = 0;
    constexpr const char* key = "session.moe.offload.reserve_device_bytes";
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(model->session_options_.get(), key, nullptr, &size));
    std::string actual(size, '\0');
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(model->session_options_.get(), key, actual.data(), &size));
    if (!actual.empty() && actual.back() == '\0') actual.pop_back();
    EXPECT_EQ(actual, reserve);
  }
}

TEST_F(Qwen4GraphNativeTest, InvalidAdaptiveBudgetEnvironmentValuesFailModelCreation) {
  for (const char* value : {"2", "yes"}) {
    SCOPED_TRACE(value);
    const ScopedEnvironmentVariable env{"ORT_QWEN4_ADAPTIVE_CTX_BUDGET", std::string{value}};
    try {
      LoadCounterModel(false);
      ADD_FAILURE() << "model creation accepted an invalid ORT_QWEN4_ADAPTIVE_CTX_BUDGET";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string{error.what()}.find("ORT_QWEN4_ADAPTIVE_CTX_BUDGET"), std::string::npos) << error.what();
    }
  }
}

namespace {

std::string EncodeVarint(uint64_t v) {
  std::string out;
  do {
    uint8_t byte = static_cast<uint8_t>(v & 0x7Fu);
    v >>= 7;
    if (v != 0) byte |= 0x80u;
    out.push_back(static_cast<char>(byte));
  } while (v != 0);
  return out;
}

std::string EncodeVarintField(uint32_t field, uint64_t v) {
  return EncodeVarint((static_cast<uint64_t>(field) << 3) | 0u) + EncodeVarint(v);
}

std::string EncodeBytesField(uint32_t field, const std::string& bytes) {
  return EncodeVarint((static_cast<uint64_t>(field) << 3) | 2u) + EncodeVarint(bytes.size()) + bytes;
}

std::string EncodeValueInfo(const std::string& name, int elem_type, const std::vector<int64_t>& dims) {
  std::string shape;
  for (int64_t d : dims) {
    std::string dim = (d >= 0) ? EncodeVarintField(1, static_cast<uint64_t>(d)) : EncodeBytesField(2, "sequence");
    shape += EncodeBytesField(1, dim);
  }
  const std::string tensor = EncodeVarintField(1, static_cast<uint64_t>(elem_type)) + EncodeBytesField(2, shape);
  return EncodeBytesField(1, name) + EncodeBytesField(2, EncodeBytesField(1, tensor));
}

std::string EncodeAttrInt(const std::string& name, int64_t value) {
  return EncodeBytesField(1, name) + EncodeVarintField(3, static_cast<uint64_t>(value)) + EncodeVarintField(20, 2);
}

std::string EncodeNode(const std::string& op_type, const std::vector<std::string>& inputs,
                       const std::vector<std::string>& outputs, const std::vector<std::string>& attrs = {}) {
  std::string out;
  for (const auto& in : inputs) out += EncodeBytesField(1, in);
  for (const auto& o : outputs) out += EncodeBytesField(2, o);
  out += EncodeBytesField(4, op_type);
  for (const auto& a : attrs) out += EncodeBytesField(5, a);
  return out;
}

std::string EncodeTensorI64(const std::string& name, const std::vector<int64_t>& dims,
                            const std::vector<int64_t>& vals) {
  std::string out;
  for (int64_t d : dims) out += EncodeVarintField(1, static_cast<uint64_t>(d));
  out += EncodeVarintField(2, 7);  // INT64
  out += EncodeBytesField(8, name);
  std::string raw(vals.size() * sizeof(int64_t), '\0');
  std::memcpy(raw.data(), vals.data(), raw.size());
  out += EncodeBytesField(9, raw);
  return out;
}

std::string EncodeTensorF32(const std::string& name, const std::vector<int64_t>& dims,
                            const std::vector<float>& vals) {
  std::string out;
  for (int64_t d : dims) out += EncodeVarintField(1, static_cast<uint64_t>(d));
  out += EncodeVarintField(2, 1);  // FLOAT
  out += EncodeBytesField(8, name);
  std::string raw(vals.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), vals.data(), raw.size());
  out += EncodeBytesField(9, raw);
  return out;
}

// Builds a minimal valid 2-layer Qwen4 ONNX target graph whose two QSA KV caches (`past_key_values.{0,1}.key`)
// increment by +1 on every run and determine the greedy output token (`2` on step 1, `4` on step 2), exposing any
// host-mapped streaming or Reset() bug across consecutive requests. The counter is read at sequence position
// `read_position` of the caches (every position holds the same count). `increment` replaces the +1, so that the tokens
// tell which graph ran.
std::string BuildSyntheticTwoLayerKvOnnx(int kv_elem_type, int64_t read_position = 0, float increment = 1.0f) {
  std::string graph;
  // Nodes
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_position_ids"}, {"present_position_ids"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.0.value"}, {"present.0.value"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.0.index_key"}, {"present.0.index_key"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.1.value"}, {"present.1.value"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.1.index_key"}, {"present.1.index_key"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"past_key_values.0.key"}, {"k0_in_f"}, {EncodeAttrInt("to", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Add", {"k0_in_f", "one_f"}, {"k0_out_f"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"k0_out_f"}, {"present.0.key"}, {EncodeAttrInt("to", kv_elem_type)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"past_key_values.1.key"}, {"k1_in_f"}, {EncodeAttrInt("to", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Add", {"k1_in_f", "one_f"}, {"k1_out_f"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"k1_out_f"}, {"present.1.key"}, {EncodeAttrInt("to", kv_elem_type)}));
  graph += EncodeBytesField(1, EncodeNode("Add", {"k0_out_f", "k1_out_f"}, {"ksum_f"}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"ksum_f", "zero_i64"}, {"g1"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"g1", "read_pos_i64"}, {"g2"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"g2", "zero_i64"}, {"g3"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Reshape", {"g3", "one_shape"}, {"counter_f"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"counter_f"}, {"counter_i64"}, {EncodeAttrInt("to", 7)}));
  graph += EncodeBytesField(1, EncodeNode("Mul", {"input_ids", "zero_i64"}, {"zero_tokens"}));
  graph += EncodeBytesField(1, EncodeNode("Add", {"zero_tokens", "counter_i64"}, {"next_tokens"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"next_tokens"}, {"float_tokens"}, {EncodeAttrInt("to", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {"float_tokens", "axis2"}, {"hidden_float"}));
  graph += EncodeBytesField(1, EncodeNode("Sub", {"vocab_ids", "hidden_float"}, {"dist"}));
  graph += EncodeBytesField(1, EncodeNode("Mul", {"dist", "dist"}, {"dist_sq"}));
  graph += EncodeBytesField(1, EncodeNode("Neg", {"dist_sq"}, {"float_logits"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"float_logits"}, {"logits"}, {EncodeAttrInt("to", 16)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"hidden_float"}, {"hidden_states"}, {EncodeAttrInt("to", 16)}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"zero_tokens", "zero_i64"}, {"zero_status"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Reshape", {"zero_status", "one_shape"}, {"status"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"status"}, {"validation.aggregate"}, {EncodeAttrInt("to", 6)}));

  graph += EncodeBytesField(2, "synthetic-qwen4-kv-stream");

  // Initializers
  std::vector<float> vocab(128);
  for (int i = 0; i < 128; ++i) vocab[static_cast<size_t>(i)] = static_cast<float>(i);
  graph += EncodeBytesField(5, EncodeTensorI64("one_shape", {1}, {1}));
  graph += EncodeBytesField(5, EncodeTensorI64("zero_i64", {}, {0}));
  graph += EncodeBytesField(5, EncodeTensorI64("read_pos_i64", {}, {read_position}));
  graph += EncodeBytesField(5, EncodeTensorI64("axis2", {1}, {2}));
  graph += EncodeBytesField(5, EncodeTensorF32("one_f", {1}, {increment}));
  graph += EncodeBytesField(5, EncodeTensorF32("vocab_ids", {128}, vocab));

  // Inputs
  graph += EncodeBytesField(11, EncodeValueInfo("input_ids", 7, {1, -1}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_position_ids", 7, {1, 32}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.0.key", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.0.value", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.0.index_key", 1, {1, 8, 128}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.1.key", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.1.value", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(11, EncodeValueInfo("past_key_values.1.index_key", 1, {1, 8, 128}));
  graph += EncodeBytesField(11, EncodeValueInfo("ple_embeddings.0", 16, {1, -1, 1}));

  // Outputs
  graph += EncodeBytesField(12, EncodeValueInfo("present_position_ids", 7, {1, 32}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.0.key", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.0.value", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.0.index_key", 1, {1, 8, 128}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.1.key", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.1.value", kv_elem_type, {1, 2, 32, 256}));
  graph += EncodeBytesField(12, EncodeValueInfo("present.1.index_key", 1, {1, 8, 128}));
  graph += EncodeBytesField(12, EncodeValueInfo("next_tokens", 7, {1, -1}));
  graph += EncodeBytesField(12, EncodeValueInfo("logits", 16, {1, -1, 128}));
  graph += EncodeBytesField(12, EncodeValueInfo("hidden_states", 16, {1, -1, 1}));
  graph += EncodeBytesField(12, EncodeValueInfo("validation.aggregate", 6, {1}));

  const std::string opset = EncodeBytesField(1, "") + EncodeVarintField(2, 17);
  const std::string meta = EncodeBytesField(1, "experiment.validation_status_names") +
                           EncodeBytesField(2, R"(["status"])");
  return EncodeVarintField(1, 8) + EncodeBytesField(7, graph) + EncodeBytesField(8, opset) + EncodeBytesField(14, meta);
}

}  // namespace

namespace {

// A unique temporary directory, removed with everything in it when the owner goes (also when a test assertion throws).
class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& prefix) {
    std::random_device random;
    for (int attempt = 0; attempt < 64; ++attempt) {
      auto candidate = std::filesystem::temp_directory_path() /
                       (prefix + std::to_string(random()) + "_" + std::to_string(random()));
      std::error_code ec;
      if (std::filesystem::create_directory(candidate, ec)) {
        path_ = std::move(candidate);
        return;
      }
    }
    throw std::runtime_error("could not create a unique temporary directory for " + prefix);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

// The synthetic counter package with the decoder `onnx_bytes`.
void WriteSyntheticKvPackage(const std::filesystem::path& dir, const std::string& onnx_bytes) {
  const std::filesystem::path src_dir{MODEL_PATH "engine/synthetic-qwen4"};
  for (const char* name : {"genai_config.json", "ple.txt", "ple.data"}) {
    std::filesystem::copy_file(src_dir / name, dir / name, std::filesystem::copy_options::overwrite_existing);
  }
  std::ofstream out{dir / "decoder.onnx", std::ios::binary};
  out.write(onnx_bytes.data(), static_cast<std::streamsize>(onnx_bytes.size()));
}

struct KvMode {
  const char* label;
  std::optional<std::string> streaming_env;
  std::optional<std::string> hot_tokens;
  std::optional<std::string> layers_env;
  bool streamed;
};

const std::array<KvMode, 3>& KvModes() {
  static const std::array<KvMode, 3> modes{{
      {"resident", std::string{"off"}, std::nullopt, std::nullopt, false},
      {"full_streamed", std::nullopt, std::string{"16"}, std::string{"12"}, true},
      {"partial_streamed", std::nullopt, std::string{"16"}, std::string{"1"}, true},
  }};
  return modes;
}

// Loads the package in `dir` in `mode` and runs `requests` consecutive greedy requests of `prompt_length` tokens that
// generate `generated` tokens each; returns every request's tokens. `hot_cache_tokens` receives the hot window of the
// loaded model (0 when it does not stream).
std::vector<std::vector<int32_t>> RunKvMode(const std::filesystem::path& dir, const KvMode& mode, size_t prompt_length,
                                            size_t generated, int requests, int& hot_cache_tokens) {
  const ScopedEnvironmentVariable env_mode{"ORT_QWEN4_KV_STREAMING", mode.streaming_env};
  const ScopedEnvironmentVariable env_hot{"ORT_DSA_KV_HOT_CACHE_TOKENS", std::nullopt};
  const ScopedEnvironmentVariable env_res{"ORT_QWEN4_KV_RESIDENT", std::nullopt};
  const ScopedEnvironmentVariable env_layers{"ORT_QWEN4_KV_STREAM_LAYERS", mode.layers_env};

  auto config = CreateConfig(GetOrtEnv(), dir.string().c_str());
  config->model.qwen4_graph.warmup = true;
  if (mode.hot_tokens.has_value()) {
    config->model.decoder.session_options.config_entries.emplace_back("ep.cuda.dsa_kv_hot_cache_tokens",
                                                                      *mode.hot_tokens);
  }
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  const auto* qwen4 = dynamic_cast<const Qwen4GraphModel*>(model.get());
  hot_cache_tokens = qwen4 ? qwen4->kv_hot_cache_tokens_ : -1;
  auto engine = std::make_shared<Engine>(model);

  std::vector<std::vector<int32_t>> streams;
  for (int r = 0; r < requests; ++r) {
    TurnOptions options;
    options.max_generated_tokens = static_cast<int>(generated);
    const std::vector<int32_t> prompt(prompt_length, 0);
    auto request = CreateRequestWithPrompt(engine, prompt, options);
    std::vector<int32_t> tokens;
    std::array<EngineEvent, 8> events;
    for (int run = 0; run < 256 && engine->HasPendingRequests(); ++run) {
      const size_t count = engine->Run(events);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(events[i].error_code, EngineErrorCode::None);
        if (events[i].request == request && (events[i].flags & EngineEventFlagToken)) tokens.push_back(events[i].token);
      }
    }
    EXPECT_FALSE(engine->HasPendingRequests());
    streams.push_back(std::move(tokens));
    request->Close();
  }
  return streams;
}

}  // namespace

TEST_F(Qwen4GraphNativeTest, StreamedKvMatchesResidentAcrossConsecutiveRequests) {
  for (int kv_elem_type : {static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
                           static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8)}) {
    SCOPED_TRACE(kv_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? "FP16" : "INT8");
    const ScopedTempDir dir{"genai_qwen4_kv_stream_"};
    WriteSyntheticKvPackage(dir.path(), BuildSyntheticTwoLayerKvOnnx(kv_elem_type));
    for (const auto& mode : KvModes()) {
      SCOPED_TRACE(mode.label);
      int hot_cache_tokens = 0;
      // Two consecutive requests on the same engine: streamed and resident KV reset identically.
      const auto streams = RunKvMode(dir.path(), mode, /*prompt_length=*/2, /*generated=*/2, /*requests=*/2,
                                     hot_cache_tokens);
      EXPECT_EQ(hot_cache_tokens > 0, mode.streamed);
      for (const auto& tokens : streams) EXPECT_EQ(tokens, (std::vector<int32_t>{2, 4}));
    }
  }
}

TEST_F(Qwen4GraphNativeTest, StrictKvLayoutChecksTheSelectedTargetGraph) {
  const ScopedTempDir dir{"genai_qwen4_strict_selected_"};
  WriteSyntheticKvPackage(dir.path(), BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  std::filesystem::copy_file(dir.path() / "decoder.onnx", dir.path() / "model_s2.onnx");
  for (const std::string drafts : {"0", "1"}) {
    SCOPED_TRACE(drafts);
    const ScopedEnvironmentVariable env{"ORT_QWEN4_MTP_DRAFTS", drafts};
    auto config = CreateConfig(GetOrtEnv(), dir.path().string().c_str());
    config->model.decoder.num_hidden_layers = 2;
    config->model.decoder.head_size = 256;
    config->model.decoder.kv_cache.emplace();
    config->model.decoder.kv_cache->format.preset = "int8";
    try {
      static_cast<void>(CreateModel(GetOrtEnv(), std::move(config)));
      FAIL() << "The selected graph's float16 layout must be rejected";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("declares float16 storage instead of int8"), std::string::npos)
          << error.what();
    }
  }
}

namespace {

constexpr const char* kStaticInt8Pair =
    "k=linear;elem=int8;scale=channel;st=f32|v=linear;elem=int8;scale=channel;st=f32";

// Selects `filename` through a runtime profile that also declares its KV cache format.
void AddKvVariantProfile(Config& config, const std::string& filename, const std::string& preset) {
  OverlayConfig(config, R"({"runtime_profiles":[{
    "id":"kv-variant","eligibility":{"minimum_total_device_memory_bytes":0},
    "overlay":{"model":{"decoder":{"filename":")" +
                            filename + R"(","kv_cache":{"format":{"preset":")" + preset + R"("}}}}}
  }]})");
}

// The tokens of one greedy request: a prefill of `prompt` and `generated` decoded tokens.
std::vector<int32_t> GenerateGreedy(const std::shared_ptr<Model>& model, const std::vector<int32_t>& prompt,
                                    int generated) {
  auto engine = std::make_shared<Engine>(model);
  TurnOptions options;
  options.max_generated_tokens = generated;
  const auto request = CreateRequestWithPrompt(engine, prompt, options);
  std::vector<int32_t> tokens;
  std::array<EngineEvent, 8> events;
  for (int run = 0; run < 1024 && engine->HasPendingRequests(); ++run) {
    const size_t count = engine->Run(events);
    for (size_t i = 0; i < count; ++i) {
      EXPECT_EQ(events[i].error_code, EngineErrorCode::None);
      if (events[i].flags & EngineEventFlagToken) tokens.push_back(events[i].token);
    }
  }
  EXPECT_FALSE(engine->HasPendingRequests());
  request->Close();
  return tokens;
}

std::vector<int32_t> GenerateGreedyOnAnotherThread(const std::shared_ptr<Model>& model,
                                                   const std::vector<int32_t>& prompt, int generated) {
  return std::async(std::launch::async, [&] { return GenerateGreedy(model, prompt, generated); }).get();
}

}  // namespace

// The profile's graph counts by 2 and the others by 1, so the tokens show that prefill and decode ran the profile's
// graph, before and after a thread handoff recreates its session.
TEST_F(Qwen4GraphNativeTest, RuntimeProfileRunsTheGraphVariantItSelects) {
  const ScopedTempDir dir{"genai_qwen4_profile_variant_"};
  WriteSyntheticKvPackage(dir.path(), BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  std::filesystem::copy_file(dir.path() / "decoder.onnx", dir.path() / "model_s2.onnx");
  {
    const std::string variant = BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, 0, 2.0f);
    std::ofstream out{dir.path() / "decoder_int8.onnx", std::ios::binary};
    out.write(variant.data(), static_cast<std::streamsize>(variant.size()));
  }
  const std::vector<int32_t> prompt{0, 0};
  // ORT_QWEN4_MTP_DRAFTS=1 offers model_s2.onnx, which stores FP16 caches and must not replace the variant.
  for (const std::string drafts : {"0", "1"}) {
    for (const bool selected : {false, true}) {
      SCOPED_TRACE("drafts=" + drafts + " selected=" + std::to_string(selected));
      const ScopedEnvironmentVariable env{"ORT_QWEN4_MTP_DRAFTS", drafts};
      const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE",
                                              std::string{selected ? "kv-variant" : "none"}};
      auto config = CreateConfig(GetOrtEnv(), dir.path().string().c_str());
      config->model.decoder.num_hidden_layers = 2;
      config->model.decoder.head_size = 256;
      AddKvVariantProfile(*config, "decoder_int8.onnx", kStaticInt8Pair);
      const auto model = CreateModel(GetOrtEnv(), std::move(config));
      const auto expected = selected ? std::vector<int32_t>{4, 8} : std::vector<int32_t>{2, 4};
      EXPECT_EQ(model->session_info_.GetInputDataType("past_key_values.0.key"),
                selected ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
      EXPECT_EQ(GenerateGreedy(model, prompt, 2), expected);
      EXPECT_EQ(GenerateGreedyOnAnotherThread(model, prompt, 2), expected);
    }
  }
}

// A thread handoff reopens the package file, which can differ from the bytes the caller loaded the model from.
TEST_F(Qwen4GraphNativeTest, HandoffRejectsAPackageFileWithAnotherCacheContract) {
  const std::string int8 = BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
  const std::string fp16 = BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  const std::vector<int32_t> prompt{0, 0};
  for (const bool same_file : {true, false}) {
    SCOPED_TRACE(same_file);
    const ScopedTempDir dir{"genai_qwen4_handoff_"};
    WriteSyntheticKvPackage(dir.path(), same_file ? int8 : fp16);
    auto config = CreateConfig(GetOrtEnv(), dir.path().string().c_str());
    config->model_data_spans_["decoder.onnx"] = std::as_bytes(std::span<const char>(int8.data(), int8.size()));
    const auto model = CreateModel(GetOrtEnv(), std::move(config));
    EXPECT_EQ(GenerateGreedy(model, prompt, 2), (std::vector<int32_t>{2, 4}));
    if (same_file) {
      EXPECT_EQ(GenerateGreedyOnAnotherThread(model, prompt, 2), (std::vector<int32_t>{2, 4}));
      continue;
    }
    try {
      static_cast<void>(GenerateGreedyOnAnotherThread(model, prompt, 2));
      FAIL() << "the FP16 file replaced the INT8 graph";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find("other KV cache formats"), std::string::npos) << error.what();
    }
  }
}

// The S=1 and S=2 heads bind one INT8 cache, so the model must not load when they quantize it with other scales. The
// check runs before a head session is created.
TEST_F(Qwen4GraphNativeTest, HeadGraphsWithOtherStaticScalesDoNotLoad) {
  const auto head_graph = [](float value_scale) {
    std::vector<std::string> inputs(20);
    inputs[3] = "past_key_values.0.key";
    inputs[4] = "past_key_values.0.value";
    inputs[18] = "k_scale";
    inputs[19] = "v_scale";
    std::string graph = EncodeBytesField(1, EncodeNode("DynamicSparseAttention", inputs, {"output"}));
    graph += EncodeBytesField(5, EncodeTensorF32("k_scale", {512}, std::vector<float>(512, 0.5f)));
    graph += EncodeBytesField(5, EncodeTensorF32("v_scale", {512}, std::vector<float>(512, value_scale)));
    for (const char* name : {"past_key_values.0.key", "past_key_values.0.value"}) {
      graph += EncodeBytesField(11, EncodeValueInfo(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {1, 2, 32, 256}));
    }
    return EncodeVarintField(1, 8) + EncodeBytesField(7, graph);
  };
  const ScopedTempDir dir{"genai_qwen4_head_scales_"};
  WriteSyntheticKvPackage(dir.path(), BuildSyntheticTwoLayerKvOnnx(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  for (const auto& [name, value_scale] : {std::pair("head_s1.onnx", 0.25f), std::pair("head_s2.onnx", 0.125f)}) {
    const std::string head = head_graph(value_scale);
    std::ofstream out{dir.path() / name, std::ios::binary};
    out.write(head.data(), static_cast<std::streamsize>(head.size()));
  }
  auto config = CreateConfig(GetOrtEnv(), dir.path().string().c_str());
  config->model.qwen4_graph.mtp.enabled = true;
  config->model.qwen4_graph.head.filename_s1 = "head_s1.onnx";
  config->model.qwen4_graph.head.filename_s2 = "head_s2.onnx";
  try {
    static_cast<void>(CreateModel(GetOrtEnv(), std::move(config)));
    FAIL() << "head graphs with other value scales share a cache";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("static value scales for 'past_key_values.0.value' differ"),
              std::string::npos)
        << error.what();
  }
}

// Runs a variant that onnxruntime.tools.kv_cache_format_variant wrote into a real package: selected through a profile,
// prefill plus decode, then again after a thread handoff recreates the session.
TEST_F(Qwen4GraphNativeTest, RuntimeProfileRunsARealKvFormatVariant) {
  const char* package = std::getenv("ORT_QWEN4_TEST_MODEL");
  const char* variant = std::getenv("ORT_QWEN4_TEST_KV_VARIANT");
  if (!package || !variant) {
    GTEST_SKIP() << "Set ORT_QWEN4_TEST_MODEL to a real QSA package and ORT_QWEN4_TEST_KV_VARIANT to its k8v4 graph "
                    "variant";
  }
  const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE", std::nullopt};
  auto config = CreateConfig(GetOrtEnv(), package);
  if (config->runtime_profiles.empty()) {
    AddKvVariantProfile(*config, variant, "k8v4");
  } else {
    // Keep the memory settings the package has for this device: whichever profile matches it selects the variant.
    for (auto& runtime_profile : config->runtime_profiles) {
      auto& overlay = runtime_profile.overlay.model;
      overlay.decoder_filename = variant;
      overlay.decoder_kv_cache.emplace().format.preset = "k8v4";
    }
  }
  const auto model = CreateModel(GetOrtEnv(), std::move(config));
  ASSERT_EQ(model->config_->model.decoder.filename, variant) << "no runtime profile matched the device";
  const auto expect_k8v4 = [&] {
    size_t caches = 0;
    for (const auto& name : model->session_info_.GetInputNames()) {
      if (name.rfind("past_key_values.", 0) != 0 || !name.ends_with(".key")) continue;
      ++caches;
      EXPECT_EQ(model->session_info_.GetInputDataType(name), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) << name;
      EXPECT_TRUE(model->session_info_.HasInput(name + "_side")) << name;
    }
    EXPECT_GT(caches, 0u);
  };
  expect_k8v4();
  const auto text = model->CreateTokenizer()->Encode("The quick brown fox visits a different city every day. ");
  ASSERT_FALSE(text.empty());
  std::vector<int32_t> prompt(293);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = text[i % text.size()];
  const auto tokens = GenerateGreedy(model, prompt, 16);
  EXPECT_EQ(tokens.size(), 16u);
  EXPECT_EQ(GenerateGreedyOnAnotherThread(model, prompt, 16), tokens);
  expect_k8v4();
}

TEST_F(Qwen4GraphNativeTest, CudaPluginStage0AttentionUpdatesTheNextDecodeSidePlaneInput) {
  const char* package = std::getenv("ORT_QWEN4_TEST_MODEL");
  const char* variant = std::getenv("ORT_QWEN4_TEST_KV_VARIANT");
  const char* devices = std::getenv("ORT_QWEN4_TEST_PIPELINE_DEVICES");
  if (!package || !variant || !devices) {
    GTEST_SKIP() << "Set ORT_QWEN4_TEST_MODEL to a real QSA package, ORT_QWEN4_TEST_KV_VARIANT to its k8v4 graph "
                    "variant, and ORT_QWEN4_TEST_PIPELINE_DEVICES=1,0";
  }
  const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE", "none"};
  const ScopedEnvironmentVariable pipeline{"ORT_QWEN4_PIPELINE_DEVICES", devices};
  const ScopedEnvironmentVariable streaming{"ORT_QWEN4_KV_STREAMING", "off"};
  // Isolate the binding from speculative acceptance while still running successive target decodes.
  const ScopedEnvironmentVariable reject{"ORT_QWEN4_FORCE_REJECT", "1"};
  auto config = CreateConfig(GetOrtEnv(), package);
  config->model.decoder.filename = variant;  // the graph stores the format; the declaration alone converts nothing
  OverlayConfig(*config, R"({
    "model": {
      "decoder": {
        "kv_cache": {"format": {"preset": "k8v4", "strict": true}},
        "session_options": {
          "ep.cuda.gemm_tactic_cache_to_model": "0",
          "session.moe.offload.mode": "required",
          "session.moe.offload.device_expert_bytes": "4294967296"
        }
      },
      "qwen4_graph": {
        "max_batch_size": 1,
        "prefill": {"enabled": true, "chunk": 128, "warmup_lengths": [128]}
      },
      "dflash2": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}}
    },
    "engine": {"dynamic_batching": {"max_batch_size": 1, "prefix_caching": false}}
  })");
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto* qwen = dynamic_cast<Qwen4GraphModel*>(model.get());
  ASSERT_NE(qwen, nullptr);
  ASSERT_TRUE(qwen->dual_gpu_);
  auto before = Qwen4GraphEngineTestPeer::Stage0SidePlanes(*qwen->engine_);
  ASSERT_FALSE(before.empty()) << "The k8v4 variant must have side planes in Stage 0";
  const auto text = model->CreateTokenizer()->Encode("The quick brown fox visits a different city every day. ");
  ASSERT_FALSE(text.empty());
  std::vector<int32_t> prompt(293);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = text[i % text.size()];
  auto engine = std::make_shared<Engine>(model);
  TurnOptions options;
  options.max_generated_tokens = 8;
  const auto request = CreateRequestWithPrompt(engine, prompt, options);
  for (int step = 0; step < 3; ++step) {
    SCOPED_TRACE(step);
    const auto event = RunOne(*engine);
    ASSERT_EQ(event.error_code, EngineErrorCode::None);
    ASSERT_NE(event.flags & EngineEventFlagToken, 0u);
    auto after = Qwen4GraphEngineTestPeer::Stage0SidePlanes(*qwen->engine_);
    ASSERT_EQ(after.size(), before.size());
    for (size_t i = 0; i < after.size(); ++i) {
      SCOPED_TRACE(after[i].name);
      EXPECT_EQ(after[i].input, before[i].input);
      ASSERT_FALSE(after[i].outputs.empty());
      for (void* output : after[i].outputs) EXPECT_EQ(output, after[i].input);
      EXPECT_NE(after[i].data, before[i].data) << "Attention must update the input reused by the next decode";
    }
    before = std::move(after);
  }
}

// The counter graph above only reads position 0, inside the hot window. This one reads its KV counter at a position past
// the configured 16-token hot window, and the requests grow the sequence past that window, so the streamed (host-mapped)
// cold region must hold exactly what the resident cache holds. The synthetic graph has no QSA attention kernel, so this
// checks the cold-KV storage and binding, not the EP's hot/cold attention arithmetic.
TEST_F(Qwen4GraphNativeTest, StreamedKvMatchesResidentPastTheHotWindow) {
  constexpr int kHotWindow = 16;
  constexpr int64_t kColdPosition = kHotWindow + 4;
  constexpr size_t kPromptLength = 18;
  constexpr size_t kGenerated = 6;
  static_assert(kPromptLength + kGenerated > static_cast<size_t>(kColdPosition));
  for (int kv_elem_type : {static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
                           static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8)}) {
    SCOPED_TRACE(kv_elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? "FP16" : "INT8");
    const ScopedTempDir dir{"genai_qwen4_kv_window_"};
    WriteSyntheticKvPackage(dir.path(), BuildSyntheticTwoLayerKvOnnx(kv_elem_type, kColdPosition));
    std::vector<std::vector<int32_t>> resident;
    for (const auto& mode : KvModes()) {
      SCOPED_TRACE(mode.label);
      int hot_cache_tokens = 0;
      const auto streams = RunKvMode(dir.path(), mode, kPromptLength, kGenerated, /*requests=*/2, hot_cache_tokens);
      ASSERT_EQ(streams.size(), 2u);
      for (const auto& tokens : streams) ASSERT_EQ(tokens.size(), kGenerated);
      if (!mode.streamed) {
        EXPECT_EQ(hot_cache_tokens, 0);
        // The counter grows with every target Run, and a second request starts from a reset cache.
        EXPECT_EQ(streams[0], streams[1]);
        for (size_t i = 1; i < kGenerated; ++i) EXPECT_GT(streams[0][i], streams[0][i - 1]);
        resident = streams;
        continue;
      }
      ASSERT_EQ(hot_cache_tokens, kHotWindow);
      EXPECT_EQ(streams, resident);
    }
  }
}

#if USE_GUIDANCE
TEST_F(Qwen4GraphNativeTest, GuidedTokensAndEosMatchAfterMixedBatchBankRotation) {
  const char* package = std::getenv("ORT_QWEN4_TEST_DFLASH2_MODEL");
  if (!package) GTEST_SKIP() << "Set ORT_QWEN4_TEST_DFLASH2_MODEL to a Qwen DFlash2 package that fits on the GPU";
  const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE", "none"};
  const ScopedEnvironmentVariable log_runs{"ORT_QWEN4_TEST_LOG_BATCH_TARGET_RUNS", "1"};
  const ScopedEnvironmentVariable slots{"ORT_QWEN4_MAX_BATCH_SIZE", "2"};
  auto config = CreateConfig(GetOrtEnv(), package);
  OverlayConfig(*config, R"({
    "model": {
      "decoder": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}},
      "dflash2": {"session_options": {"ep.cuda.gemm_tactic_cache_to_model": "0"}},
      "qwen4_graph": {"max_batch_size": 2}
    },
    "engine": {"dynamic_batching": {"max_batch_size": 2, "prefix_caching": false, "num_blocks": 96}}
  })");
  const auto model = CreateModel(GetOrtEnv(), std::move(config));
  const auto engine = std::make_shared<Engine>(model);
  ASSERT_EQ(engine->GetCapabilities().configured_max_batch_size, 2u);
  const auto tokenizer = model->CreateTokenizer();
  const auto neighbor_prompt = tokenizer->Encode("Count upwards from 1, each on a new line. Start now: 1\n2\n3\n");
  const auto guided_prompt = tokenizer->Encode("Continue with the requested token sequence:");
  TurnOptions neighbor_options;
  neighbor_options.do_sample = false;
  neighbor_options.max_generated_tokens = 48;
  TurnOptions guided_options;
  guided_options.do_sample = false;
  guided_options.max_generated_tokens = 32;
  guided_options.guidance_type = "lark_grammar";
  guided_options.guidance_data = "start: digit~24\ndigit: <[16]> | <[17]> | <[18]> | <[19]> | <[20]> | <[21]>";

  struct Output {
    std::vector<int32_t> tokens;
    GenerationFinishReason finish{GenerationFinishReason::None};
    int32_t terminal_token{-1};
    bool operator==(const Output&) const = default;
  };
  const auto run = [&](bool neighbor_enabled, bool guided_enabled) {
    std::array<std::shared_ptr<Request>, 2> requests;
    if (neighbor_enabled) requests[0] = CreateRequestWithPrompt(engine, neighbor_prompt, neighbor_options);
    if (guided_enabled) requests[1] = CreateRequestWithPrompt(engine, guided_prompt, guided_options);
    std::array<Output, 2> outputs;
    std::array<EngineEvent, 32> events;
    for (int step = 0; step < 256 && engine->HasPendingRequests(); ++step) {
      for (const auto& event : std::span{events}.first(engine->Run(events))) {
        EXPECT_EQ(event.error_code, EngineErrorCode::None);
        for (size_t row = 0; row < requests.size(); ++row) {
          if (!requests[row] || event.request != requests[row]) continue;
          if (event.flags & EngineEventFlagToken) outputs[row].tokens.push_back(event.token);
          if (event.flags & EngineEventFlagTurnFinished) {
            outputs[row].finish = event.finish_reason;
            outputs[row].terminal_token = event.terminal_token_id;
          }
        }
      }
    }
    EXPECT_FALSE(engine->HasPendingRequests());
    for (const auto& request : requests) {
      if (request) request->Close();
    }
    return outputs;
  };

  const auto guided = run(false, true)[1];
  ASSERT_EQ(guided.finish, GenerationFinishReason::EosToken);
  ASSERT_GE(guided.terminal_token, 0);
  ASSERT_EQ(guided.tokens.size(), 24u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_proposed, 0u);
  const auto neighbor = run(true, false)[0];
  const auto control_drafts = engine->GetSpeculativeStats().draft_tokens_proposed;
  EXPECT_GT(control_drafts, 0u);

  const auto previous_logging = g_log;
  testing::internal::CaptureStderr();
  g_log.enabled = true;
  std::array<Output, 2> mixed;
  try {
    mixed = run(true, true);
  } catch (...) {
    g_log = previous_logging;
    testing::internal::GetCapturedStderr();
    throw;
  }
  g_log = previous_logging;
  const auto log = testing::internal::GetCapturedStderr();
  EXPECT_NE(log.find("realigned sampled state bank: slot=1"), std::string::npos);
  EXPECT_EQ(mixed[0], neighbor);
  EXPECT_EQ(mixed[1], guided);
  EXPECT_GT(engine->GetSpeculativeStats().draft_tokens_proposed, control_drafts);
}
#endif

// The tree tests need a real Qwen4 tree package (ORT_QWEN4_TEST_TREE_MODEL, tools/python/qwen4_ubtree).
std::shared_ptr<Model> LoadTreePackage(const char* package) {
  auto config = CreateConfig(GetOrtEnv(), package);
  OverlayConfig(*config, R"({"engine": {"dynamic_batching": {"prefix_caching": false}}})");
  return CreateModel(GetOrtEnv(), std::move(config));
}

std::vector<int32_t> RunTurn(Engine& engine, const std::shared_ptr<Request>& request) {
  std::vector<int32_t> tokens;
  std::array<EngineEvent, 16> events;
  while (engine.HasPendingRequests()) {
    for (const auto& event : std::span{events}.first(engine.Run(events))) {
      EXPECT_EQ(event.error_code, EngineErrorCode::None);
      if (event.request == request && (event.flags & EngineEventFlagToken)) tokens.push_back(event.token);
    }
  }
  return tokens;
}

#if USE_GUIDANCE
// Guided turns run a tree target on linear rows, whose captures hold a finished index key where a token closes a QSA block
// (a tree step captures raw keys). Committing such a step must keep the key the graph pooled: every index key then equals
// the one a prefill of the same tokens computes, up to the rounding of the other kernels.
TEST_F(Qwen4GraphNativeTest, GuidedTurnsOfATreeTargetCommitTheIndexKeysOfALinearRun) {
  const char* package = std::getenv("ORT_QWEN4_TEST_TREE_MODEL");
  if (!package) GTEST_SKIP() << "Set ORT_QWEN4_TEST_TREE_MODEL to a Qwen4 tree package that fits on the GPU";
  const ScopedEnvironmentVariable reject{"ORT_QWEN4_FORCE_REJECT", std::nullopt};
  const auto model = LoadTreePackage(package);
  auto& device = *dynamic_cast<Qwen4GraphModel&>(*model).engine_;
  const auto engine = std::make_shared<Engine>(model);
  auto sequence = model->CreateTokenizer()->Encode("Continue with the requested token sequence:");
  const size_t prompt_blocks = sequence.size() / 4;

  TurnOptions options;
  options.max_generated_tokens = 24;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: digit~24\ndigit: <[16]> | <[17]> | <[18]> | <[19]> | <[20]> | <[21]>";
  auto request = CreateRequestWithPrompt(engine, sequence, options);
  const auto guided = RunTurn(*engine, request);
  ASSERT_EQ(guided.size(), 24u);
  const auto committed = Qwen4GraphEngineTestPeer::CommittedIndexKeys(device);
  request->Close();

  sequence.insert(sequence.end(), guided.begin(), guided.end());
  TurnOptions prefill_only;
  prefill_only.max_generated_tokens = 1;
  request = CreateRequestWithPrompt(engine, sequence, prefill_only);
  RunTurn(*engine, request);
  const auto expected = Qwen4GraphEngineTestPeer::CommittedIndexKeys(device);
  request->Close();

  // Compares the keys of the blocks that the guided tokens closed; the prompt's come from the same prefill.
  ASSERT_FALSE(committed.empty());
  double distance = 0;
  size_t compared = 0;
  for (const auto& [name, keys] : committed) {
    const auto& reference = expected.at(name);
    const size_t blocks = std::min(keys.size(), reference.size()) / 128;
    ASSERT_GE(blocks, prompt_blocks + 5);
    for (size_t block = prompt_blocks; block < blocks; ++block) {
      double dot = 0, key_norm = 0, reference_norm = 0;
      for (size_t c = block * 128; c < (block + 1) * 128; ++c) {
        dot += static_cast<double>(keys[c]) * reference[c];
        key_norm += static_cast<double>(keys[c]) * keys[c];
        reference_norm += static_cast<double>(reference[c]) * reference[c];
      }
      distance += 1.0 - dot / std::sqrt(key_norm * reference_norm);
      ++compared;
    }
  }
  // About 0.004 from rounding, and 0.018 when the commit pools the finished keys again (Qwen4-35B-A3B INT4 on H200).
  EXPECT_LT(distance / static_cast<double>(compared), 0.008);
}
#endif

// ORT_QWEN4_FORCE_REJECT replaces every draft: a tree step then verifies its root alone, in greedy and in sampled turns.
TEST_F(Qwen4GraphNativeTest, ForcedRejectVerifiesOnlyTheRootOfATree) {
  const char* package = std::getenv("ORT_QWEN4_TEST_TREE_MODEL");
  if (!package) GTEST_SKIP() << "Set ORT_QWEN4_TEST_TREE_MODEL to a Qwen4 tree package that fits on the GPU";
  const ScopedEnvironmentVariable reject{"ORT_QWEN4_FORCE_REJECT", "1"};
  const auto model = LoadTreePackage(package);
  const auto engine = std::make_shared<Engine>(model);
  const auto prompt = model->CreateTokenizer()->Encode("Count upwards from 1, each on a new line. Start now: 1\n2\n3\n");
  for (const bool sampled : {false, true}) {
    SCOPED_TRACE(sampled ? "sampled" : "greedy");
    TurnOptions options;
    options.max_generated_tokens = 32;
    options.do_sample = sampled;
    if (sampled) {
      options.top_k = 20;
      options.top_p = 0.95f;
      options.temperature = 1.0f;
    }
    const auto request = CreateRequestWithPrompt(engine, prompt, options);
    EXPECT_EQ(RunTurn(*engine, request).size(), 32u);
    EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_proposed, 0u);
    request->Close();
  }
}

// The device selector only trims the verify window: the target still verifies every committed token, so greedy output
// and the committed length must match a run with every verify row, whichever rule chooses the window. Needs a real
// full-GPU Qwen4 DFlash2 package (ORT_QWEN4_TEST_DFLASH2_MODEL) and a CUDA EP that exports the active-row run config
// key.
// The verify Runs replay the CUDA graphs captured during warmup with the window changing per cycle, and a second Engine
// on the same model re-checks a request after the first Engine released the device.
TEST_F(Qwen4GraphNativeTest, DflashActiveVerifyRowsTrimTheWindowWithoutChangingTheOutput) {
  const char* package = std::getenv("ORT_QWEN4_TEST_DFLASH2_MODEL");
  if (!package) GTEST_SKIP() << "Set ORT_QWEN4_TEST_DFLASH2_MODEL to a Qwen4 DFlash2 package that fits on the GPU";
  const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE", "none"};
  const ScopedEnvironmentVariable rows_env{"ORT_QWEN4_VERIFY_ACTIVE_ROWS", std::nullopt};
  const ScopedEnvironmentVariable rule_env{"ORT_QWEN4_DFLASH_RULE", std::nullopt};
  const ScopedEnvironmentVariable cost_env{"ORT_QWEN4_VERIFY_ROW_COST", std::nullopt};
  const ScopedEnvironmentVariable scale_env{"ORT_QWEN4_DFLASH_CURVE_SCALE", std::nullopt};
  const ScopedEnvironmentVariable margin_env{"ORT_QWEN4_VERIFY_ACTIVE_ROWS_MARGIN", std::nullopt};
  const ScopedEnvironmentVariable reject_env{"ORT_QWEN4_FORCE_REJECT", std::nullopt};
  auto config = CreateConfig(GetOrtEnv(), package);
  OverlayConfig(*config, R"({
    "model": {
      "decoder": {"session_options": {"session.moe.offload.mode": "disabled"}},
      "qwen4_graph": {"max_batch_size": 1, "prefill": {"enabled": true, "chunk": 128, "warmup_lengths": [128]}}
    },
    "engine": {"dynamic_batching": {"max_batch_size": 1, "prefix_caching": false}}
  })");
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  auto* qwen = dynamic_cast<Qwen4GraphModel*>(model.get());
  ASSERT_NE(qwen, nullptr);
  if (!Qwen4FindCudaEpSymbol("OrtCudaDecodeActiveRowsRunConfigKey")) {
    GTEST_SKIP() << "The CUDA EP does not export OrtCudaDecodeActiveRowsRunConfigKey";
  }
  using Peer = Qwen4GraphEngineTestPeer;
  Qwen4GraphEngine& device = *qwen->engine_;
  ASSERT_EQ(qwen->expert_placement_, Qwen4ExpertPlacement::kFullGpu);
  const int verify_rows = Peer::VerifyRows(device);
  ASSERT_GT(verify_rows, 3);
  // The automatic default of a resolved full-GPU placement.
  ASSERT_EQ(Peer::ActiveVerifyRows(device), verify_rows);
  EXPECT_EQ(Peer::RuleMode(device), static_cast<int>(Qwen4DflashRule::kCalRate));
  EXPECT_EQ(Peer::ParamMilli(device), kQwen4CalibratedFullGpuVerifyRowCostMilli);

  const auto tokenizer = model->CreateTokenizer();
  const std::vector<std::vector<int32_t>> prompts{
      tokenizer->Encode("Write a short story about a lighthouse keeper who finds a message in a bottle."),
      tokenizer->Encode("def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"),
  };
  constexpr size_t kGenerated = 96;
  // The device ledger advances by the whole final verify cycle while the Request drops the tail past EOS or the token
  // limit, so the request's committed sequence is the length every verify width must agree on.
  struct Output {
    std::vector<int32_t> tokens;
    int64_t committed{};
  };
  const auto generate = [&](const std::shared_ptr<Engine>& engine, const std::vector<int32_t>& prompt) {
    TurnOptions options;
    options.max_generated_tokens = kGenerated;
    options.do_sample = false;
    auto request = CreateRequestWithPrompt(engine, prompt, options);
    Output output;
    std::array<EngineEvent, 16> events;
    for (int run = 0; run < 4096 && engine->HasPendingRequests(); ++run) {
      const size_t count = engine->Run(events);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(events[i].error_code, EngineErrorCode::None);
        if (events[i].request == request && (events[i].flags & EngineEventFlagToken)) {
          output.tokens.push_back(events[i].token);
        }
      }
    }
    EXPECT_FALSE(engine->HasPendingRequests());
    EXPECT_EQ(request->TurnGeneratedTokens(), output.tokens.size());
    output.committed = request->CommittedSequenceLength();
    EXPECT_EQ(output.committed, static_cast<int64_t>(prompt.size() + output.tokens.size()));
    request->Close();
    return output;
  };

  struct Mode {
    const char* name;
    std::optional<Qwen4DflashRule> rule;
    int param_milli;
  };
  const Mode modes[] = {
      {"off", std::nullopt, 0},
      {"raw_rate", Qwen4DflashRule::kRawRate, kQwen4FullGpuVerifyRowCostMilli},
      {"cal_rate", Qwen4DflashRule::kCalRate, kQwen4CalibratedFullGpuVerifyRowCostMilli},
      {"cal_curve", Qwen4DflashRule::kCalCurve, kQwen4DefaultCurveScaleMilli},
  };
  // The statistics are opt-in because they read back the selected row count of every cycle.
  Peer::EnableActiveRowsStats(device, true);
  std::vector<Output> reference;
  {
    auto engine = std::make_shared<Engine>(model);
    for (const Mode& mode : modes) {
      SCOPED_TRACE(mode.name);
      Peer::UseActiveRows(device, mode.rule, mode.param_milli);
      const auto before = Peer::ActiveRowsStats(device);
      for (size_t p = 0; p < prompts.size(); ++p) {
        SCOPED_TRACE(p);
        const Output output = generate(engine, prompts[p]);
        ASSERT_FALSE(output.tokens.empty());
        ASSERT_LE(output.tokens.size(), kGenerated);
        if (!mode.rule) {
          reference.push_back(output);
          continue;
        }
        EXPECT_EQ(output.tokens, reference[p].tokens);
        EXPECT_EQ(output.committed, reference[p].committed);
      }
      const auto after = Peer::ActiveRowsStats(device);
      const size_t cycles = after.cycles - before.cycles;
      if (!mode.rule) {
        EXPECT_EQ(cycles, 0u);
        continue;
      }
      // The window shrank on some cycles and some of those cycles still rejected a draft inside the shrunk window.
      EXPECT_GT(cycles, 2u);
      EXPECT_GT(after.trimmed_cycles - before.trimmed_cycles, 0u);
      EXPECT_LT(after.selected_rows - before.selected_rows, cycles * static_cast<size_t>(verify_rows));
      EXPECT_GT(after.rejected_cycles - before.rejected_cycles, 0u);
    }
  }
  // A new Engine leases the drained device again; the trimmed run still matches the untrimmed reference. With the
  // statistics off (the default) and no margin, the cycles queue no selected-row readback and record nothing.
  Peer::EnableActiveRowsStats(device, false);
  const auto before_reuse = Peer::ActiveRowsStats(device);
  auto engine = std::make_shared<Engine>(model);
  Peer::UseActiveRows(device, Qwen4DflashRule::kCalRate, kQwen4CalibratedFullGpuVerifyRowCostMilli);
  for (size_t p = 0; p < prompts.size(); ++p) {
    SCOPED_TRACE(p);
    const Output output = generate(engine, prompts[p]);
    EXPECT_EQ(output.tokens, reference[p].tokens);
    EXPECT_EQ(output.committed, reference[p].committed);
  }
  EXPECT_EQ(Peer::ActiveRowsStats(device).cycles, before_reuse.cycles);
}
}  // namespace
}  // namespace Generators::test

#endif
