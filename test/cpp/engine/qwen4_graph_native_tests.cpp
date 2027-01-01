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
#include <string_view>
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
  static bool DeferredStateUpdates(const Qwen4GraphEngine& engine) { return engine.deferred_state_updates_; }
  static size_t AlternateStateUpdateTensorCount(const Qwen4GraphEngine& engine) {
    return engine.state_update_alternate_tensors_.size();
  }
  static int StateUpdateCapacity(const Qwen4GraphEngine& engine, const std::string& name) {
    return engine.su_capacity_.at(name);
  }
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

  static bool DraftQueued(const Qwen4GraphEngine& engine) { return engine.drafted_ahead_; }
  // Without this function of the plane library, no draft is queued.
  static auto& SelectDraftInputs(Qwen4GraphEngine& engine) { return engine.plane_.select_draft_inputs; }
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

// A draft that is queued behind a verify step gets its inputs on the device, before the host knows how many rows the step
// commits. It has to be the draft that the host would start afterwards: after rejected rows, and in the turn that follows one
// that ended while a draft was queued.
TEST_F(Qwen4GraphNativeTest, ADraftQueuedBehindTheVerifyStepIsTheOneThatFollowsIt) {
  const char* package = std::getenv("ORT_QWEN4_TEST_DFLASH2_MODEL");
  if (!package) GTEST_SKIP() << "Set ORT_QWEN4_TEST_DFLASH2_MODEL to a Qwen4 DFlash2 package that fits on the GPU";
  const ScopedEnvironmentVariable profile{"ORTGENAI_ENABLE_RUNTIME_PROFILE", "none"};
  const ScopedEnvironmentVariable trace{"ORT_GENAI_TRACE_SPECULATIVE", std::nullopt};
  auto config = CreateConfig(GetOrtEnv(), package);
  OverlayConfig(*config, R"({
    "model": {
      "decoder": {"session_options": {"session.moe.offload.mode": "disabled"}},
      "qwen4_graph": {
        "max_batch_size": 1,
        "verify_active_rows_margin": 0,
        "prefill": {"enabled": true, "chunk": 128, "warmup_lengths": [128]}
      }
    },
    "engine": {"dynamic_batching": {"max_batch_size": 1, "prefix_caching": false}}
  })");
  const auto model = CreateModel(GetOrtEnv(), std::move(config));
  using Peer = Qwen4GraphEngineTestPeer;
  auto& device = *dynamic_cast<Qwen4GraphModel&>(*model).engine_;
  auto& select_draft_inputs = Peer::SelectDraftInputs(device);
  if (!select_draft_inputs) GTEST_SKIP() << "The plane library cannot select the inputs of a draft";

  const auto engine = std::make_shared<Engine>(model);
  const auto tokenizer = model->CreateTokenizer();
  const auto options = [](size_t limit, std::vector<std::string> stop_strings) {
    TurnOptions result;
    result.max_generated_tokens = limit;
    result.do_sample = false;
    result.stop_strings = std::move(stop_strings);
    return result;
  };
  const std::vector<std::pair<std::string, TurnOptions>> first_turns{
      {"Write a short story about a lighthouse keeper who finds a message in a bottle.", options(200, {"."})},
      {"def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", options(200, {"return"})},
      {"Count upwards from 1, each on a new line. Start now: 1\n2\n3\n", options(37, {})},
  };
  struct Result {
    std::vector<std::vector<int32_t>> tokens;
    std::vector<size_t> drafts;  // rounds, proposed and accepted drafts after every turn
    size_t queued{};
    size_t turns_ended_with_a_queued_draft{};
  };
  const auto run = [&] {
    Result result;
    const auto before = engine->GetSpeculativeStats();
    for (const auto& [prompt, first_turn] : first_turns) {
      std::shared_ptr<Request> request;
      for (int turn = 0; turn < 2; ++turn) {
        if (turn == 0) {
          request = CreateRequestWithPrompt(engine, tokenizer->Encode(prompt.c_str()), first_turn);
        } else {
          request->BeginTurn(tokenizer->Encode("\nPlease continue."), options(64, {}));
        }
        auto& tokens = result.tokens.emplace_back();
        std::array<EngineEvent, 16> events;
        while (engine->HasPendingRequests()) {
          const size_t count = engine->Run(events);
          for (size_t i = 0; i < count; ++i) {
            EXPECT_EQ(events[i].error_code, EngineErrorCode::None);
            if (events[i].flags & EngineEventFlagToken) tokens.push_back(events[i].token);
          }
          if (Peer::DraftQueued(device)) {
            ++result.queued;
            if (!engine->HasPendingRequests()) ++result.turns_ended_with_a_queued_draft;
          }
        }
        const auto stats = engine->GetSpeculativeStats();
        for (const auto count : {&SpeculativeStats::rounds, &SpeculativeStats::draft_tokens_proposed,
                                 &SpeculativeStats::draft_tokens_accepted}) {
          result.drafts.push_back(static_cast<size_t>(stats.*count - before.*count));
        }
      }
      request->Close();
    }
    return result;
  };

  const auto queued = run();
  EXPECT_GT(queued.queued, 20u);
  EXPECT_GT(queued.turns_ended_with_a_queued_draft, 0u);
  EXPECT_LT(queued.drafts.back(), queued.drafts.at(queued.drafts.size() - 2));  // some drafts were rejected
  const auto select = std::exchange(select_draft_inputs, nullptr);
  const auto expected = run();
  select_draft_inputs = select;
  EXPECT_EQ(expected.queued, 0u);
  EXPECT_EQ(queued.tokens, expected.tokens);
  EXPECT_EQ(queued.drafts, expected.drafts);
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

namespace {

std::string EncodeNodeWithDomain(const std::string& op_type, const std::string& domain,
                                 const std::vector<std::string>& inputs, const std::vector<std::string>& outputs,
                                 const std::vector<std::string>& attrs = {}) {
  std::string out;
  for (const auto& in : inputs) out += EncodeBytesField(1, in);
  for (const auto& o : outputs) out += EncodeBytesField(2, o);
  out += EncodeBytesField(4, op_type);
  for (const auto& a : attrs) out += EncodeBytesField(5, a);
  if (!domain.empty()) out += EncodeBytesField(7, domain);
  return out;
}

std::string EncodeTensorI32(const std::string& name, const std::vector<int64_t>& dims,
                            const std::vector<int32_t>& vals) {
  std::string out;
  for (int64_t d : dims) out += EncodeVarintField(1, static_cast<uint64_t>(d));
  out += EncodeVarintField(2, 6);  // INT32
  out += EncodeBytesField(8, name);
  std::string raw(vals.size() * sizeof(int32_t), '\0');
  std::memcpy(raw.data(), vals.data(), raw.size());
  out += EncodeBytesField(9, raw);
  return out;
}

std::string EncodeValueInfoSym(const std::string& name, int elem_type, const std::vector<std::string>& sym_dims,
                               const std::vector<int64_t>& static_dims) {
  std::string shape;
  for (size_t i = 0; i < static_dims.size(); ++i) {
    std::string dim = (static_dims[i] >= 0) ? EncodeVarintField(1, static_cast<uint64_t>(static_dims[i]))
                                            : EncodeBytesField(2, sym_dims[i]);
    shape += EncodeBytesField(1, dim);
  }
  const std::string tensor = EncodeVarintField(1, static_cast<uint64_t>(elem_type)) + EncodeBytesField(2, shape);
  return EncodeBytesField(1, name) + EncodeBytesField(2, EncodeBytesField(1, tensor));
}

// Host reference of the 4-row synthetic recurrent + conv + indexer state machine used below.
struct SyntheticDeferredState {
  std::array<float, 16> rec{};   // [1, 4, 4]
  std::array<float, 12> conv{};  // [4, 3] channel-first
  std::array<float, 12> ibuf{};  // [3, 4]
  std::array<int32_t, 2> ilen{};

  int32_t Step(int32_t token) {
    const float v = static_cast<float>(token) + 1.0f;
    constexpr float kW[4] = {1.0f, 0.5f, 0.25f, 0.125f};
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        rec[r * 4 + c] = 0.5f * rec[r * 4 + c] + (v * kW[r]) * kW[c];
      }
    }
    constexpr float kCW[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    for (int ch = 0; ch < 4; ++ch) {
      conv[ch * 3 + 0] = conv[ch * 3 + 1];
      conv[ch * 3 + 1] = conv[ch * 3 + 2];
      conv[ch * 3 + 2] = v * kCW[ch];
    }
    if (ilen[1] == 3) {
      ilen[0] += 1;
      ilen[1] = 0;
    } else {
      for (int c = 0; c < 4; ++c) ibuf[static_cast<size_t>(ilen[1]) * 4 + c] = v;
      ilen[1] += 1;
    }
    // Depend on rec, conv (oldest and newest), ibuf, and ilen so any stale/replayed/missed update changes the token.
    const float sum = rec[0] + conv[0] + conv[2] + ibuf[0] + static_cast<float>(ilen[0] * 7 + ilen[1] * 3);
    const int64_t iv = static_cast<int64_t>(std::floor(sum));
    return static_cast<int32_t>(((iv % 97) + 97) % 97 + 1);
  }
};

// Builds a folded 4-verify-row target graph with one GatedDeltaNet recurrent+conv layer and one replay-only indexer
// layer (capacity 3). When `deferred` is true, the recurrent and conv outputs have capacity 4 and matching
// pending_state_update.* + pending_state_update_count inputs, exercising mixed capacities (4 deferred + 3 replay-only)
// and the exact deferred-update contract against the replay path.
std::string BuildSyntheticDeferredTargetOnnx(bool deferred) {
  constexpr int kRows = 4;
  const int gdn_cap = deferred ? 4 : 3;
  constexpr int kIdxCap = 3;
  std::string graph;
  int tmp_id = 0;
  auto next = [&](const char* prefix) { return std::string{prefix} + "_" + std::to_string(tmp_id++); };

  // Pass-through KV / position tensors
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_position_ids"}, {"present_position_ids"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.1.key"}, {"present.1.key"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.1.value"}, {"present.1.value"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.1.index_key"}, {"present.1.index_key"}));

  // Initializers
  constexpr int kVocab = 1024;
  std::vector<float> vocab(kVocab);
  for (int i = 0; i < kVocab; ++i) vocab[static_cast<size_t>(i)] = static_cast<float>(i);
  graph += EncodeBytesField(5, EncodeTensorF32("vocab_ids", {kVocab}, vocab));
  graph += EncodeBytesField(5, EncodeTensorF32("zero_f", {1}, {0.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("one_f", {1}, {1.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("half_f", {1}, {0.5f}));
  graph += EncodeBytesField(5, EncodeTensorF32("three_f", {1}, {3.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("seven_f", {1}, {7.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("neg_half_f", {1}, {-0.5f}));
  graph += EncodeBytesField(5, EncodeTensorF32("idx_slots_f", {1, 3, 1}, {0.0f, 1.0f, 2.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("key_vec", {1, 1, 1, 4}, {1.0f, 0.5f, 0.25f, 0.125f}));
  graph += EncodeBytesField(5, EncodeTensorF32("key_flat", {1, 4}, {1.0f, 0.5f, 0.25f, 0.125f}));
  graph += EncodeBytesField(5, EncodeTensorF32("delta_w", {1, 1, 4, 1}, {1.0f, 0.5f, 0.25f, 0.125f}));
  graph += EncodeBytesField(5, EncodeTensorF32("delta_w_flat", {1, 4}, {1.0f, 0.5f, 0.25f, 0.125f}));
  graph += EncodeBytesField(5, EncodeTensorF32("conv_w", {1, 4, 1}, {1.0f, 2.0f, 3.0f, 4.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("ones4_row", {1, 1, 4}, {1.0f, 1.0f, 1.0f, 1.0f}));
  graph += EncodeBytesField(5, EncodeTensorF32("ninety_seven_f", {1}, {97.0f}));
  graph += EncodeBytesField(5, EncodeTensorI64("zero_i64", {}, {0}));
  graph += EncodeBytesField(5, EncodeTensorI64("one_i64", {}, {1}));
  graph += EncodeBytesField(5, EncodeTensorI64("two_i64", {}, {2}));
  graph += EncodeBytesField(5, EncodeTensorI64("three_i64", {}, {3}));
  graph += EncodeBytesField(5, EncodeTensorI64("s0", {1}, {0}));
  graph += EncodeBytesField(5, EncodeTensorI64("s1", {1}, {1}));
  graph += EncodeBytesField(5, EncodeTensorI64("s2", {1}, {2}));
  graph += EncodeBytesField(5, EncodeTensorI64("s3", {1}, {3}));
  graph += EncodeBytesField(5, EncodeTensorI64("s4", {1}, {4}));
  graph += EncodeBytesField(5, EncodeTensorI64("s20", {1}, {20}));
  graph += EncodeBytesField(5, EncodeTensorI64("s36", {1}, {36}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b44", {3}, {-1, 4, 4}));
  graph += EncodeBytesField(5, EncodeTensorI64("axis1", {1}, {1}));
  graph += EncodeBytesField(5, EncodeTensorI64("axis2", {1}, {2}));
  graph += EncodeBytesField(5, EncodeTensorI64("axes12", {2}, {1, 2}));
  graph += EncodeBytesField(5, EncodeTensorI64("axes123", {3}, {1, 2, 3}));
  graph += EncodeBytesField(5, EncodeTensorI32("zero_i32", {1}, {0}));
  graph += EncodeBytesField(5, EncodeTensorI32("one_i32", {1}, {1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b1", {2}, {-1, 1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b111", {4}, {-1, 1, 1, 1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b114", {4}, {-1, 1, 1, 4}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b141", {4}, {-1, 1, 4, 1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b41", {3}, {-1, 4, 1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b14", {3}, {-1, 1, 4}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b11", {3}, {-1, 1, 1}));
  graph += EncodeBytesField(5, EncodeTensorI64("shape_b4", {2}, {-1, 4}));

  std::string rec = "past_key_values.0.recurrent_state";
  std::string conv = "past_key_values.0.conv_state";
  std::string ibuf = "past_key_values.1.index_buffer";
  std::string ilen = "past_key_values.1.index_lengths";

  if (deferred) {
    graph += EncodeBytesField(
        1, EncodeNode("Cast", {"pending_state_update_count"}, {"pending_cnt_f"}, {EncodeAttrInt("to", 1)}));
    // Split capsule [B, 36] into 3 parts (<= 4 outputs so Split avoids host buffer allocation under CUDA graph capture).
    graph += EncodeBytesField(
        1, EncodeNode("Slice", {"pending_state_update.0.recurrent_capsule", "s0", "s4", "axis1"}, {"p_all_dec"}));
    graph += EncodeBytesField(
        1, EncodeNode("Slice", {"pending_state_update.0.recurrent_capsule", "s4", "s20", "axis1"}, {"p_all_key_flat"}));
    graph += EncodeBytesField(
        1, EncodeNode("Slice", {"pending_state_update.0.recurrent_capsule", "s20", "s36", "axis1"}, {"p_all_del_flat"}));
    graph += EncodeBytesField(1, EncodeNode("Reshape", {"p_all_key_flat", "shape_b44"}, {"p_all_key"}));
    graph += EncodeBytesField(1, EncodeNode("Reshape", {"p_all_del_flat", "shape_b44"}, {"p_all_del"}));
    for (int p = 0; p < kRows; ++p) {
      const std::string p_const = "p_f_" + std::to_string(p);
      graph += EncodeBytesField(5, EncodeTensorF32(p_const, {1}, {static_cast<float>(p)}));
      const std::string apply = next("apply");
      graph += EncodeBytesField(1, EncodeNode("Greater", {"pending_cnt_f", p_const}, {apply}));
      const std::string apply4d = next("apply4d");
      const std::string apply3d = next("apply3d");
      graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {apply, "axes123"}, {apply4d}));
      graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {apply, "axes12"}, {apply3d}));

      const std::string p_idx = (p == 0) ? "zero_i64" : (p == 1) ? "one_i64"
                                                    : (p == 2)   ? "two_i64"
                                                                 : "three_i64";
      const std::string p_dec = next("pdec");
      const std::string p_key = next("pkey");
      const std::string p_del = next("pdel");
      graph += EncodeBytesField(1, EncodeNode("Gather", {"p_all_dec", p_idx}, {p_dec}, {EncodeAttrInt("axis", 1)}));
      graph += EncodeBytesField(1, EncodeNode("Gather", {"p_all_key", p_idx}, {p_key}, {EncodeAttrInt("axis", 1)}));
      graph += EncodeBytesField(1, EncodeNode("Gather", {"p_all_del", p_idx}, {p_del}, {EncodeAttrInt("axis", 1)}));
      const std::string p_dec4 = next("pdec4");
      const std::string p_key4 = next("pkey4");
      const std::string p_del4 = next("pdel4");
      graph += EncodeBytesField(1, EncodeNode("Reshape", {p_dec, "shape_b111"}, {p_dec4}));
      graph += EncodeBytesField(1, EncodeNode("Reshape", {p_key, "shape_b114"}, {p_key4}));
      graph += EncodeBytesField(1, EncodeNode("Reshape", {p_del, "shape_b141"}, {p_del4}));
      const std::string scaled = next("pscaled");
      const std::string outer = next("pouter");
      const std::string rec_cand = next("prec_cand");
      const std::string rec_next = next("prec_next");
      graph += EncodeBytesField(1, EncodeNode("Mul", {rec, p_dec4}, {scaled}));
      graph += EncodeBytesField(1, EncodeNode("Mul", {p_del4, p_key4}, {outer}));
      graph += EncodeBytesField(1, EncodeNode("Add", {scaled, outer}, {rec_cand}));
      graph += EncodeBytesField(1, EncodeNode("Where", {apply4d, rec_cand, rec}, {rec_next}));
      rec = rec_next;

      // Fold pending conv row p: pending_state_update.0.conv_value [B, 4, 4] -> [B, 4, 1]
      const std::string p_conv_sl = next("pconv_sl");
      const std::string p_conv_col = next("pconv_col");
      const std::string conv_tail = next("pconv_tail");
      const std::string conv_cand = next("pconv_cand");
      const std::string conv_next = next("pconv_next");
      graph += EncodeBytesField(
          1, EncodeNode("Gather", {"pending_state_update.0.conv_value", p_idx}, {p_conv_sl}, {EncodeAttrInt("axis", 1)}));
      graph += EncodeBytesField(1, EncodeNode("Reshape", {p_conv_sl, "shape_b41"}, {p_conv_col}));
      graph += EncodeBytesField(1, EncodeNode("Slice", {conv, "s1", "s3", "axis2"}, {conv_tail}));
      graph += EncodeBytesField(1, EncodeNode("Concat", {conv_tail, p_conv_col}, {conv_cand}, {EncodeAttrInt("axis", 2)}));
      graph += EncodeBytesField(1, EncodeNode("Where", {apply3d, conv_cand, conv}, {conv_next}));
      conv = conv_next;
    }
  }
  const std::string folded_rec = rec;
  const std::string folded_conv = conv;

  std::vector<std::string> cap_decays, cap_keys, cap_deltas, cap_convs, cap_idx, row_tokens;
  for (int t = 0; t < kRows; ++t) {
    const std::string t_idx = (t == 0) ? "zero_i64" : (t == 1) ? "one_i64"
                                                  : (t == 2)   ? "two_i64"
                                                               : "three_i64";
    const std::string tok_b = next("tok");
    const std::string tok_f = next("tokf");
    const std::string val_b = next("val");
    graph += EncodeBytesField(1, EncodeNode("Gather", {"input_ids", t_idx}, {tok_b}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Cast", {tok_b}, {tok_f}, {EncodeAttrInt("to", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Add", {tok_f, "one_f"}, {val_b}));

    // Recurrent update: S = 0.5 * S + (val * delta_w) * key_vec
    const std::string val4d = next("val4d");
    const std::string del4d = next("del4d");
    const std::string outer = next("outer");
    const std::string scaled = next("scaled");
    const std::string rec_next = next("rec");
    graph += EncodeBytesField(1, EncodeNode("Reshape", {val_b, "shape_b111"}, {val4d}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {val4d, "delta_w"}, {del4d}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {del4d, "key_vec"}, {outer}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {rec, "half_f"}, {scaled}));
    graph += EncodeBytesField(1, EncodeNode("Add", {scaled, outer}, {rec_next}));
    rec = rec_next;

    // Conv update: shift left by 1, append val * conv_w
    const std::string val3d = next("val3d");
    const std::string ccol = next("ccol");
    const std::string ctail = next("ctail");
    const std::string conv_next = next("conv");
    graph += EncodeBytesField(1, EncodeNode("Reshape", {val_b, "shape_b11"}, {val3d}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {val3d, "conv_w"}, {ccol}));
    graph += EncodeBytesField(1, EncodeNode("Slice", {conv, "s1", "s3", "axis2"}, {ctail}));
    graph += EncodeBytesField(1, EncodeNode("Concat", {ctail, ccol}, {conv_next}, {EncodeAttrInt("axis", 2)}));
    conv = conv_next;

    // Capture recurrent & conv transitions
    if (t < gdn_cap) {
      const std::string val_b1 = next("vb1");
      const std::string dec_b1 = next("dec");
      const std::string key_b4 = next("key");
      const std::string del_b4 = next("del");
      const std::string ccap = next("ccap");
      graph += EncodeBytesField(1, EncodeNode("Reshape", {val_b, "shape_b1"}, {val_b1}));
      graph += EncodeBytesField(1, EncodeNode("Mul", {val_b1, "zero_f"}, {dec_b1}));
      // Wait: decay is constant 0.5f shaped [B, 1]; compute as 0*val + 0.5
      const std::string dec_half = next("dech");
      graph += EncodeBytesField(1, EncodeNode("Add", {dec_b1, "half_f"}, {dec_half}));
      const std::string key_z = next("keyz");
      graph += EncodeBytesField(1, EncodeNode("Add", {dec_b1, "key_flat"}, {key_z}));
      graph += EncodeBytesField(1, EncodeNode("Mul", {val_b1, "delta_w_flat"}, {del_b4}));
      graph += EncodeBytesField(1, EncodeNode("Reshape", {ccol, "shape_b14"}, {ccap}));
      cap_decays.push_back(dec_half);
      cap_keys.push_back(key_z);
      cap_deltas.push_back(del_b4);
      cap_convs.push_back(ccap);
    }

    // Indexer update (always capacity 3, replay-only)
    const std::string iv = next("iv");
    graph += EncodeBytesField(1, EncodeNode("Mul", {val3d, "ones4_row"}, {iv}));  // [B, 1, 4]
    if (t < kIdxCap) cap_idx.push_back(iv);
    const std::string len0 = next("len0");
    const std::string len1 = next("len1");
    const std::string len1_f = next("len1f");
    const std::string is_full = next("ifull");
    const std::string len0_p1 = next("l0p1");
    const std::string len1_p1 = next("l1p1");
    const std::string new_len0 = next("nl0");
    const std::string new_len1 = next("nl1");
    const std::string ilen_next = next("ilen");
    graph += EncodeBytesField(1, EncodeNode("Slice", {ilen, "s0", "s1", "axis1"}, {len0}));
    graph += EncodeBytesField(1, EncodeNode("Slice", {ilen, "s1", "s2", "axis1"}, {len1}));
    graph += EncodeBytesField(1, EncodeNode("Cast", {len1}, {len1_f}, {EncodeAttrInt("to", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Equal", {len1_f, "three_f"}, {is_full}));
    graph += EncodeBytesField(1, EncodeNode("Add", {len0, "one_i32"}, {len0_p1}));
    graph += EncodeBytesField(1, EncodeNode("Add", {len1, "one_i32"}, {len1_p1}));
    graph += EncodeBytesField(1, EncodeNode("Where", {is_full, len0_p1, len0}, {new_len0}));
    graph += EncodeBytesField(1, EncodeNode("Where", {is_full, "zero_i32", len1_p1}, {new_len1}));
    graph += EncodeBytesField(1, EncodeNode("Concat", {new_len0, new_len1}, {ilen_next}, {EncodeAttrInt("axis", 1)}));

    // Write iv into ibuf[:, len1, :] when len1 < 3 (which equals !is_full since len1 in 0..3)
    const std::string len1_3d = next("l13d");
    const std::string eq_slot = next("eqs");
    const std::string ibuf_next = next("ibuf");
    graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {len1_f, "axis2"}, {len1_3d}));
    graph += EncodeBytesField(1, EncodeNode("Equal", {len1_3d, "idx_slots_f"}, {eq_slot}));
    graph += EncodeBytesField(1, EncodeNode("Where", {eq_slot, iv, ibuf}, {ibuf_next}));
    ibuf = ibuf_next;
    ilen = ilen_next;

    // Derive deterministic next token from rec[0,0,0,0], conv[0,0,0], conv[0,0,2], ibuf[0,0,0], ilen
    const std::string r0a = next("r0a"), r0b = next("r0b"), r0c = next("r0c");
    const std::string c0a = next("c0a"), c0 = next("c0"), c2 = next("c2");
    const std::string i0a = next("i0a"), i0 = next("i0");
    const std::string l0f = next("l0f"), l1f = next("l1f"), l0s = next("l0s"), l1s = next("l1s");
    const std::string sum1 = next("sum1"), sum2 = next("sum2"), sum3 = next("sum3"), sum4 = next("sum4"),
                      sum5 = next("sum5"), flr = next("flr"), quot_f = next("qf"), quot_flr = next("qflr"),
                      prod_f = next("pf"), rem_f = next("rf"), tok_f_out = next("tfo"), tok_out = next("tokout");
    graph += EncodeBytesField(1, EncodeNode("Gather", {rec, "zero_i64"}, {r0a}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {r0a, "zero_i64"}, {r0b}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {r0b, "zero_i64"}, {r0c}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {conv, "zero_i64"}, {c0a}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {c0a, "zero_i64"}, {c0}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {c0a, "two_i64"}, {c2}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {ibuf, "zero_i64"}, {i0a}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Gather", {i0a, "zero_i64"}, {i0}, {EncodeAttrInt("axis", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Cast", {new_len0}, {l0f}, {EncodeAttrInt("to", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Cast", {new_len1}, {l1f}, {EncodeAttrInt("to", 1)}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {l0f, "seven_f"}, {l0s}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {l1f, "three_f"}, {l1s}));
    const std::string r0_b1 = next("r0b1"), c0_b1 = next("c0b1"), c2_b1 = next("c2b1"), i0_b1 = next("i0b1");
    graph += EncodeBytesField(1, EncodeNode("Reshape", {r0c, "shape_b1"}, {r0_b1}));
    graph += EncodeBytesField(1, EncodeNode("Reshape", {c0, "shape_b1"}, {c0_b1}));
    graph += EncodeBytesField(1, EncodeNode("Reshape", {c2, "shape_b1"}, {c2_b1}));
    graph += EncodeBytesField(1, EncodeNode("Reshape", {i0, "shape_b1"}, {i0_b1}));
    graph += EncodeBytesField(1, EncodeNode("Add", {r0_b1, c0_b1}, {sum1}));
    graph += EncodeBytesField(1, EncodeNode("Add", {sum1, c2_b1}, {sum2}));
    graph += EncodeBytesField(1, EncodeNode("Add", {sum2, i0_b1}, {sum3}));
    graph += EncodeBytesField(1, EncodeNode("Add", {sum3, l0s}, {sum4}));
    graph += EncodeBytesField(1, EncodeNode("Add", {sum4, l1s}, {sum5}));
    graph += EncodeBytesField(1, EncodeNode("Floor", {sum5}, {flr}));
    graph += EncodeBytesField(1, EncodeNode("Div", {flr, "ninety_seven_f"}, {quot_f}));
    graph += EncodeBytesField(1, EncodeNode("Floor", {quot_f}, {quot_flr}));
    graph += EncodeBytesField(1, EncodeNode("Mul", {quot_flr, "ninety_seven_f"}, {prod_f}));
    graph += EncodeBytesField(1, EncodeNode("Sub", {flr, prod_f}, {rem_f}));
    graph += EncodeBytesField(1, EncodeNode("Add", {rem_f, "one_f"}, {tok_f_out}));
    graph += EncodeBytesField(1, EncodeNode("Cast", {tok_f_out}, {tok_out}, {EncodeAttrInt("to", 7)}));
    row_tokens.push_back(tok_out);
  }

  // Pack state_update.* outputs (keep each Concat <= 4 inputs so CUDA graph capture uses no host pointer table).
  graph += EncodeBytesField(1, EncodeNode("Concat", cap_decays, {"cap_dec_all"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Concat", cap_keys, {"cap_key_all"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Concat", cap_deltas, {"cap_del_all"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(
      1, EncodeNode("Concat", {"cap_dec_all", "cap_key_all", "cap_del_all"}, {"state_update.0.recurrent_capsule"},
                    {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(
      1, EncodeNode("Concat", cap_convs, {"state_update.0.conv_value"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(
      1, EncodeNode("Concat", cap_idx, {"state_update.1.indexer_value"}, {EncodeAttrInt("axis", 1)}));

  // Present states: when deferred && pending_state_update_count >= 0, keep the folded (pre-step) state for layer 0.
  if (deferred) {
    graph += EncodeBytesField(1, EncodeNode("Greater", {"pending_cnt_f", "neg_half_f"}, {"defer_b"}));
    graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {"defer_b", "axes123"}, {"defer4d"}));
    graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {"defer_b", "axes12"}, {"defer3d"}));
    graph += EncodeBytesField(1, EncodeNode("Where", {"defer4d", folded_rec, rec}, {"present.0.recurrent_state"}));
    graph += EncodeBytesField(1, EncodeNode("Where", {"defer3d", folded_conv, conv}, {"present.0.conv_state"}));
  } else {
    graph += EncodeBytesField(1, EncodeNode("Identity", {rec}, {"present.0.recurrent_state"}));
    graph += EncodeBytesField(1, EncodeNode("Identity", {conv}, {"present.0.conv_state"}));
  }
  graph += EncodeBytesField(1, EncodeNode("Identity", {ibuf}, {"present.1.index_buffer"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {ilen}, {"present.1.index_lengths"}));

  // Logits, next_tokens, hidden_states, aux_hidden_states, validation.aggregate, SpeculativePrefixCommit
  graph += EncodeBytesField(1, EncodeNode("Concat", row_tokens, {"pred_tokens"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"pred_tokens"}, {"pred_f"}, {EncodeAttrInt("to", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {"pred_f", "axis2"}, {"hidden_f"}));
  graph += EncodeBytesField(1, EncodeNode("Sub", {"vocab_ids", "hidden_f"}, {"dist"}));
  graph += EncodeBytesField(1, EncodeNode("Mul", {"dist", "dist"}, {"dist_sq"}));
  graph += EncodeBytesField(1, EncodeNode("Neg", {"dist_sq"}, {"logits_f"}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"logits_f"}, {"logits"}, {EncodeAttrInt("to", 16)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"hidden_f"}, {"hidden_states"}, {EncodeAttrInt("to", 16)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"hidden_f"}, {"aux_hidden_states"}, {EncodeAttrInt("to", 16)}));
  graph += EncodeBytesField(1, EncodeNode("ArgMax", {"logits"}, {"next_tokens"}, {EncodeAttrInt("axis", -1), EncodeAttrInt("keepdims", 0)}));
  graph += EncodeBytesField(1, EncodeNode("Mul", {"input_ids", "zero_i64"}, {"zero_tokens"}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"zero_tokens", "zero_i64"}, {"zero_t0"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"zero_t0"}, {"validation.aggregate"}, {EncodeAttrInt("to", 6)}));
  graph += EncodeBytesField(
      1, EncodeNodeWithDomain("SpeculativePrefixCommit", "com.microsoft",
                              {"next_tokens", "input_ids", "validation.aggregate", "fold.ctl", "fold.ctx_commit",
                               "fold.ctx_a", "fold.ptrs"},
                              {"fold.tail_done", "fold.ctl_out", "fold.ctx_commit_out"},
                              {EncodeAttrInt("head_rows", kRows)}));

  graph += EncodeBytesField(2, deferred ? "synthetic-qwen4-deferred" : "synthetic-qwen4-replay");

  // Inputs
  graph += EncodeBytesField(11, EncodeValueInfoSym("input_ids", 7, {"batch", "seq"}, {-1, -1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_position_ids", 7, {"batch", "kv_cap"}, {-1, -1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("ple_embeddings.0", 16, {"batch", "seq", ""}, {-1, -1, 1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("state_update_capture_count", 6, {"batch"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.0.recurrent_state", 1, {"batch", "", "", ""},
                                                   {-1, 1, 4, 4}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.0.conv_state", 1, {"batch", "", ""}, {-1, 4, 3}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.1.key", 10, {"batch", "", "kv_cap", ""},
                                                   {-1, 2, -1, 256}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.1.value", 10, {"batch", "", "kv_cap", ""},
                                                   {-1, 2, -1, 256}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.1.index_key", 1, {"batch", "idx_cap", ""},
                                                   {-1, -1, 128}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.1.index_buffer", 1, {"batch", "", ""},
                                                   {-1, 3, 4}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.1.index_lengths", 6, {"batch", ""}, {-1, 2}));
  if (deferred) {
    graph += EncodeBytesField(
        11, EncodeValueInfoSym("pending_state_update.0.conv_value", 1, {"batch", "", ""}, {-1, 4, 4}));
    graph += EncodeBytesField(
        11, EncodeValueInfoSym("pending_state_update.0.recurrent_capsule", 1, {"batch", ""}, {-1, 36}));
    graph += EncodeBytesField(11, EncodeValueInfoSym("pending_state_update_count", 6, {"batch"}, {-1}));
  }
  graph += EncodeBytesField(11, EncodeValueInfoSym("fold.ctl", 7, {"ctl"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("fold.ctx_commit", 7, {"ctx"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("fold.ctx_a", 7, {"ctxa"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("fold.ptrs", 7, {"ptrs"}, {-1}));

  // Outputs
  graph += EncodeBytesField(12, EncodeValueInfoSym("present_position_ids", 7, {"batch", "kv_cap"}, {-1, -1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.0.recurrent_state", 1, {"batch", "", "", ""},
                                                   {-1, 1, 4, 4}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.0.conv_state", 1, {"batch", "", ""}, {-1, 4, 3}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.1.key", 10, {"batch", "", "kv_cap", ""},
                                                   {-1, 2, -1, 256}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.1.value", 10, {"batch", "", "kv_cap", ""},
                                                   {-1, 2, -1, 256}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.1.index_key", 1, {"batch", "idx_cap", ""},
                                                   {-1, -1, 128}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.1.index_buffer", 1, {"batch", "", ""}, {-1, 3, 4}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.1.index_lengths", 6, {"batch", ""}, {-1, 2}));
  graph += EncodeBytesField(
      12, EncodeValueInfoSym("state_update.0.conv_value", 1, {"batch", "", ""}, {-1, gdn_cap, 4}));
  graph += EncodeBytesField(
      12, EncodeValueInfoSym("state_update.0.recurrent_capsule", 1, {"batch", ""}, {-1, gdn_cap * 9}));
  graph += EncodeBytesField(
      12, EncodeValueInfoSym("state_update.1.indexer_value", 1, {"batch", "", ""}, {-1, kIdxCap, 4}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("next_tokens", 7, {"batch", "seq"}, {-1, -1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("logits", 16, {"batch", "seq", ""}, {-1, -1, kVocab}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("hidden_states", 16, {"batch", "seq", ""}, {-1, -1, 1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("aux_hidden_states", 16, {"batch", "seq", ""}, {-1, -1, 1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("validation.aggregate", 6, {"status"}, {-1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("fold.tail_done", 6, {"batch"}, {-1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("fold.ctl_out", 7, {"ctl"}, {-1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("fold.ctx_commit_out", 7, {"ctx"}, {-1}));

  const std::string opset_std = EncodeBytesField(1, "") + EncodeVarintField(2, 17);
  const std::string opset_ms = EncodeBytesField(1, "com.microsoft") + EncodeVarintField(2, 1);
  const std::string meta =
      EncodeBytesField(1, "experiment.validation_status_names") + EncodeBytesField(2, R"(["status"])");
  return EncodeVarintField(1, 8) + EncodeBytesField(7, graph) + EncodeBytesField(8, opset_std) +
         EncodeBytesField(8, opset_ms) + EncodeBytesField(14, meta);
}

// Builds a synthetic DFlash2 drafter that proposes scripted 3-token drafts indexed by each slot's pending token
// (input_ids[b * 4]), so the test deterministically hits partial acceptance (1, 2, 3) and full acceptance (4).
std::string BuildSyntheticDflash2Onnx(const std::vector<int32_t>& draft_table_128x3) {
  constexpr int kTableLen = 128;
  constexpr int kDrafts = 3;
  constexpr int kTopK = 2;
  std::vector<int32_t> cand_table(kTableLen * kDrafts * kTopK, 99);
  for (int tok = 0; tok < kTableLen; ++tok) {
    for (int d = 0; d < kDrafts; ++d) {
      cand_table[(tok * kDrafts + d) * kTopK + 0] = draft_table_128x3[static_cast<size_t>(tok * kDrafts + d)];
      cand_table[(tok * kDrafts + d) * kTopK + 1] = 99;
    }
  }
  std::vector<float> scores_one(kDrafts * kTopK * kTopK, -10.0f);
  for (int d = 0; d < kDrafts; ++d) scores_one[(d * kTopK + 0) * kTopK + 0] = 10.0f;

  std::string graph;
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.0.key"}, {"present.0.key"}));
  graph += EncodeBytesField(1, EncodeNode("Identity", {"past_key_values.0.value"}, {"present.0.value"}));
  graph += EncodeBytesField(1, EncodeNode("Reshape", {"input_ids", "shape_b4"}, {"ids_2d"}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"ids_2d", "zero_i64"}, {"pending_tok_raw"}, {EncodeAttrInt("axis", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Cast", {"pending_tok_raw"}, {"pos_f"}, {EncodeAttrInt("to", 1)}));
  graph += EncodeBytesField(1, EncodeNode("Greater", {"pos_f", "max_tok_f"}, {"oob"}));
  graph += EncodeBytesField(1, EncodeNode("Where", {"oob", "zero_i64", "pending_tok_raw"}, {"pending_tok"}));
  graph += EncodeBytesField(1, EncodeNode("Gather", {"cand_table", "pending_tok"}, {"draft_candidate_ids"},
                                          {EncodeAttrInt("axis", 0)}));
  graph += EncodeBytesField(1, EncodeNode("Mul", {"pos_f", "zero_f"}, {"pos_z"}));
  graph += EncodeBytesField(1, EncodeNode("Unsqueeze", {"pos_z", "axes123"}, {"pos_z4"}));
  graph += EncodeBytesField(1, EncodeNode("Add", {"pos_z4", "scores_one"}, {"draft_scores"}));
  graph += EncodeBytesField(2, "synthetic-dflash2");

  graph += EncodeBytesField(5, EncodeTensorI64("shape_b4", {2}, {-1, 4}));
  graph += EncodeBytesField(5, EncodeTensorI64("zero_i64", {}, {0}));
  graph += EncodeBytesField(5, EncodeTensorF32("max_tok_f", {1}, {static_cast<float>(kTableLen - 1)}));
  graph += EncodeBytesField(5, EncodeTensorI32("cand_table", {kTableLen, kDrafts, kTopK}, cand_table));
  graph += EncodeBytesField(5, EncodeTensorF32("scores_one", {1, kDrafts, kTopK, kTopK}, scores_one));
  graph += EncodeBytesField(5, EncodeTensorF32("zero_f", {1}, {0.0f}));
  graph += EncodeBytesField(5, EncodeTensorI64("axes123", {3}, {1, 2, 3}));

  graph += EncodeBytesField(11, EncodeValueInfoSym("aux_hidden_states", 16, {"num_ctx", ""}, {-1, 1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("input_ids", 7, {"num_block"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("qkv_row_map", 6, {"num_tokens"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("block_row_index", 6, {"num_block"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("cumulative_sequence_lengths", 6, {"b_plus_1"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_sequence_lengths", 6, {"batch"}, {-1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("block_table", 6, {"batch", "max_blocks"}, {-1, -1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("attention_metadata", 6, {""}, {3}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.0.key", 16, {"num_blocks", "", "", ""},
                                                   {-1, 16, 1, 1}));
  graph += EncodeBytesField(11, EncodeValueInfoSym("past_key_values.0.value", 16, {"num_blocks", "", "", ""},
                                                   {-1, 16, 1, 1}));

  graph += EncodeBytesField(
      12, EncodeValueInfoSym("draft_candidate_ids", 6, {"batch", "", ""}, {-1, kDrafts, kTopK}));
  graph += EncodeBytesField(
      12, EncodeValueInfoSym("draft_scores", 1, {"batch", "", "", ""}, {-1, kDrafts, kTopK, kTopK}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.0.key", 16, {"num_blocks", "", "", ""}, {-1, 16, 1, 1}));
  graph += EncodeBytesField(12, EncodeValueInfoSym("present.0.value", 16, {"num_blocks", "", "", ""}, {-1, 16, 1, 1}));

  const std::string opset = EncodeBytesField(1, "") + EncodeVarintField(2, 17);
  return EncodeVarintField(1, 8) + EncodeBytesField(7, graph) + EncodeBytesField(8, opset);
}

void WriteSyntheticDeferredPackage(const std::filesystem::path& dir, const std::string& target_onnx,
                                   const std::string& dflash_onnx, int max_batch_size) {
  const std::filesystem::path src_dir{MODEL_PATH "engine/synthetic-qwen4"};
  for (const char* name : {"ple.txt", "ple.data"}) {
    std::filesystem::copy_file(src_dir / name, dir / name, std::filesystem::copy_options::overwrite_existing);
  }
  {
    std::ofstream out{dir / "decoder.onnx", std::ios::binary};
    out.write(target_onnx.data(), static_cast<std::streamsize>(target_onnx.size()));
  }
  {
    std::ofstream out{dir / "dflash2.onnx", std::ios::binary};
    out.write(dflash_onnx.data(), static_cast<std::streamsize>(dflash_onnx.size()));
  }
  const std::string cfg = R"({
    "model": {
      "type": "qwen4_graph",
      "bos_token_id": 0,
      "eos_token_id": 1023,
      "pad_token_id": 0,
      "vocab_size": 1024,
      "context_length": 64,
      "decoder": {
        "filename": "decoder.onnx",
        "hidden_size": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_size": 256,
        "num_hidden_layers": 2,
        "session_options": {
          "session.use_device_allocator_for_initializers": "1",
          "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}]
        }
      },
      "qwen4_graph": {
        "kv_capacity": 64,
        "ple_table": "ple.txt",
        "warmup": true,
        "max_batch_size": )" +
                          std::to_string(max_batch_size) + R"(,
        "fold": {"enabled": true},
        "mtp": {"enabled": true, "prefill_head": false},
        "prefill": {"enabled": true, "chunk": 4, "warmup_lengths": [4]}
      },
      "dflash2": {
        "filename": "dflash2.onnx",
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "head_size": 1,
        "block_size": 4,
        "num_draft_tokens": 3,
        "selector_top_k": 2,
        "mask_token_id": 126,
        "sliding_window": 64,
        "main_aux_hidden_states": "aux_hidden_states",
        "session_options": {
          "session.use_device_allocator_for_initializers": "1",
          "provider_options": [{"cuda": {"enable_cuda_graph": "0"}}]
        },
        "inputs": {
          "aux_hidden_states": "aux_hidden_states",
          "input_ids": "input_ids",
          "qkv_row_map": "qkv_row_map",
          "block_row_index": "block_row_index",
          "cumulative_sequence_lengths": "cumulative_sequence_lengths",
          "past_sequence_lengths": "past_sequence_lengths",
          "block_table": "block_table",
          "attention_metadata": "attention_metadata",
          "past_key_names": "past_key_values.%d.key",
          "past_value_names": "past_key_values.%d.value"
        },
        "outputs": {
          "candidate_ids": "draft_candidate_ids",
          "scores": "draft_scores",
          "present_key_names": "present.%d.key",
          "present_value_names": "present.%d.value"
        }
      }
    },
    "engine": {
      "dynamic_batching": {
        "max_batch_size": )" +
                          std::to_string(max_batch_size) + R"(,
        "max_scheduled_tokens": 64,
        "prefix_caching": false,
        "block_size": 16,
        "num_blocks": 16
      }
    },
    "search": {"max_length": 64, "do_sample": false}
  })";
  std::ofstream out{dir / "genai_config.json"};
  out << cfg;
}

}  // namespace

// Compares deferred state updates against replay on CUDA with CUDA graphs enabled, covering partial acceptance (1, 2, 3),
// full acceptance (4), alternating bank switches, mixed capture capacities (4 deferred + 3 replay-only indexer), slot
// reuse across consecutive requests, and batched execution without extra alternate state-update buffers.
TEST_F(Qwen4GraphNativeTest, DeferredStateUpdatesMatchReplayOnCudaAcrossAcceptanceBanksSlotReuseAndBatching) {
  const std::vector<int32_t> prompt_a{3, 5, 7, 11};
  const std::vector<int32_t> prompt_b{2, 9, 4, 6};
  constexpr int kGenerated = 20;

  // Compute exact ground-truth token stream for prompt_a and script drafts so the engine exercises
  // acceptance counts 1, 2, 3, 4 (full), 4 (full), 2, 1, 3 across alternating banks.
  SyntheticDeferredState ref_a;
  int32_t tok = 0;
  for (int32_t p : prompt_a) tok = ref_a.Step(p);
  std::vector<int32_t> expected_a{tok};
  for (int i = 1; i < kGenerated; ++i) expected_a.push_back(ref_a.Step(expected_a.back()));

  SyntheticDeferredState ref_b;
  for (int32_t p : prompt_b) tok = ref_b.Step(p);
  std::vector<int32_t> expected_b{tok};
  for (int i = 1; i < kGenerated; ++i) expected_b.push_back(ref_b.Step(expected_b.back()));

  std::vector<int32_t> draft_table(128 * 3, 98);
  const std::array<int, 7> scripted_accepts{1, 2, 3, 4, 4, 2, 3};
  size_t gen_pos = 0;
  std::set<int32_t> scripted_keys;
  for (int accept : scripted_accepts) {
    if (gen_pos < expected_a.size()) {
      const int32_t pending_tok = expected_a[gen_pos];
      ASSERT_TRUE(scripted_keys.insert(pending_tok).second) << "duplicate scripted pending token " << pending_tok;
      for (int d = 0; d < 3; ++d) {
        const bool match = d < accept - 1;
        const int32_t truth = (gen_pos + 1 + static_cast<size_t>(d) < expected_a.size())
                                  ? expected_a[gen_pos + 1 + static_cast<size_t>(d)]
                                  : 1;
        draft_table[static_cast<size_t>(pending_tok) * 3 + static_cast<size_t>(d)] =
            match ? truth : ((truth % 97) + 1);
      }
    }
    gen_pos += static_cast<size_t>(accept);
  }
  const std::string dflash_onnx = BuildSyntheticDflash2Onnx(draft_table);

  const ScopedTempDir replay_dir{"genai_qwen4_replay_parity_"};
  const ScopedTempDir deferred_dir{"genai_qwen4_deferred_parity_"};
  WriteSyntheticDeferredPackage(replay_dir.path(), BuildSyntheticDeferredTargetOnnx(/*deferred=*/false), dflash_onnx, 1);
  WriteSyntheticDeferredPackage(deferred_dir.path(), BuildSyntheticDeferredTargetOnnx(/*deferred=*/true), dflash_onnx, 1);

  const ScopedEnvironmentVariable reject_env{"ORT_QWEN4_FORCE_REJECT", std::nullopt};
  const ScopedEnvironmentVariable profile_env{"ORTGENAI_ENABLE_RUNTIME_PROFILE", "none"};

  auto load_and_run = [&](const std::filesystem::path& dir, bool expect_deferred) {
    auto config = CreateConfig(GetOrtEnv(), dir.string().c_str());
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    auto* qwen = dynamic_cast<Qwen4GraphModel*>(model.get());
    EXPECT_NE(qwen, nullptr);
    using Peer = Qwen4GraphEngineTestPeer;
    EXPECT_EQ(Peer::DeferredStateUpdates(*qwen->engine_), expect_deferred);
    EXPECT_EQ(Peer::VerifyRows(*qwen->engine_), 4);
    EXPECT_EQ(Peer::StateUpdateCapacity(*qwen->engine_, "state_update.0.conv_value"), expect_deferred ? 4 : 3);
    EXPECT_EQ(Peer::StateUpdateCapacity(*qwen->engine_, "state_update.0.recurrent_capsule"), expect_deferred ? 4 : 3);
    EXPECT_EQ(Peer::StateUpdateCapacity(*qwen->engine_, "state_update.1.indexer_value"), 3);
    EXPECT_EQ(Peer::AlternateStateUpdateTensorCount(*qwen->engine_), expect_deferred ? 2u : 0u);

    auto engine = std::make_shared<Engine>(model);
    std::vector<std::vector<int32_t>> streams;
    for (const auto& prompt : {prompt_a, prompt_b, prompt_a}) {
      TurnOptions options;
      options.max_generated_tokens = kGenerated;
      options.do_sample = false;
      auto request = CreateRequestWithPrompt(engine, prompt, options);
      streams.push_back(RunTurn(*engine, request));
      request->Close();
    }
    EXPECT_GT(engine->GetSpeculativeStats().draft_tokens_accepted, 0u);
    return streams;
  };

  std::vector<std::vector<int32_t>> replay_streams, deferred_streams;
  try {
    replay_streams = load_and_run(replay_dir.path(), false);
  } catch (const std::exception& e) {
    const std::string_view msg{e.what()};
    if (msg.find("SpeculativePrefixCommit") != std::string_view::npos &&
        (msg.find("not a registered") != std::string_view::npos ||
         msg.find("Could not find an implementation") != std::string_view::npos)) {
      GTEST_SKIP() << "ONNX Runtime / CUDA EP lacks com.microsoft:SpeculativePrefixCommit: " << msg;
    }
    FAIL() << "replay path failed: " << msg;
  }
  try {
    deferred_streams = load_and_run(deferred_dir.path(), true);
  } catch (const std::exception& e) {
    FAIL() << "deferred path failed: " << e.what();
  }
  ASSERT_EQ(replay_streams.size(), 3u);
  EXPECT_EQ(replay_streams[0], expected_a);
  EXPECT_EQ(replay_streams[1], expected_b);
  EXPECT_EQ(replay_streams[2], expected_a);
  EXPECT_EQ(deferred_streams, replay_streams);

  // Batched runs (max_batch_size == 2) keep deferral off, skip alternate state-update buffers, and match replay.
  const ScopedTempDir batched_dir{"genai_qwen4_deferred_batched_"};
  WriteSyntheticDeferredPackage(batched_dir.path(), BuildSyntheticDeferredTargetOnnx(/*deferred=*/true), dflash_onnx, 2);
  try {
    auto batched_config = CreateConfig(GetOrtEnv(), batched_dir.path().string().c_str());
    auto batched_model = CreateModel(GetOrtEnv(), std::move(batched_config));
    auto* batched_qwen = dynamic_cast<Qwen4GraphModel*>(batched_model.get());
    ASSERT_NE(batched_qwen, nullptr);
    EXPECT_TRUE(Qwen4GraphEngineTestPeer::DeferredStateUpdates(*batched_qwen->engine_));
    EXPECT_EQ(Qwen4GraphEngineTestPeer::AlternateStateUpdateTensorCount(*batched_qwen->engine_), 0u);

    auto batched_engine = std::make_shared<Engine>(batched_model);
    TurnOptions opts;
    opts.max_generated_tokens = kGenerated;
    opts.do_sample = false;
    auto req0 = CreateRequestWithPrompt(batched_engine, prompt_a, opts);
    std::shared_ptr<Request> req1;
    std::vector<int32_t> out0, out1;
    std::array<EngineEvent, 32> events;
    auto drain = [&](size_t count) {
      for (const auto& ev : std::span{events}.first(count)) {
        if (ev.error_code != EngineErrorCode::None) {
          (void)batched_engine->Run(events);  // rethrows fatal_error_ with full message
        }
        EXPECT_EQ(ev.error_code, EngineErrorCode::None);
        if (ev.flags & EngineEventFlagToken) {
          if (ev.request == req0) out0.push_back(ev.token);
          if (ev.request == req1) out1.push_back(ev.token);
        }
      }
    };
    // Prefill req0 (4 tokens, chunk=4) before admitting req1 so both decode concurrently in B=2.
    drain(batched_engine->Run(events));
    req1 = CreateRequestWithPrompt(batched_engine, prompt_b, opts);
    while (batched_engine->HasPendingRequests()) {
      drain(batched_engine->Run(events));
    }
    req0->Close();
    req1->Close();
    EXPECT_EQ(out0, expected_a);
    EXPECT_EQ(out1, expected_b);
  } catch (const std::exception& e) {
    FAIL() << "batched deferred path failed: " << e.what();
  }
}
}  // namespace
}  // namespace Generators::test

#endif
