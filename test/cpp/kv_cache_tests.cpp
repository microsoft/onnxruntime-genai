// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

#include "constrained_logits_processor.h"
#include "generator/generators.h"
#include "models/decoder_only_pipeline.h"
#include "models/io/dynamic_kv_cache.h"
#include "models/io/logits.h"
#include "models/io/shared_kv_cache.h"
#include "models/io/static_kv_cache.h"
#include "models/io/windowed_kv_cache.h"
#include "search.h"
#include "telemetry_test_environment.h"
#include "windowed_kv_test_graphs.h"

namespace {

std::unique_ptr<Generators::Config> MakeConfig(bool is_pipeline) {
  auto config = std::make_unique<Generators::Config>();
  config->model.decoder.sliding_window.emplace();
  config->model.decoder.sliding_window->window_size = 64;
  if (is_pipeline)
    config->model.decoder.pipeline.emplace_back();
  return config;
}

struct CacheTestModel : Generators::Model {
  explicit CacheTestModel(bool is_pipeline) : Model{MakeConfig(is_pipeline)} {}

  std::unique_ptr<Generators::State> CreateState(
      Generators::DeviceSpan<int32_t>, const Generators::GeneratorParams&) const override {
    return nullptr;
  }
};

struct CacheTestState : Generators::State {
  CacheTestState(const Generators::GeneratorParams& params, const Generators::Model& model)
      : State{params, model} {}

  Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                    Generators::DeviceSpan<int32_t>) override {
    return {};
  }
};

TEST(KvCacheTests, UsesDeviceWindowSizeForSingleSessionModel) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  EXPECT_TRUE(Generators::UsesNonRewindableWindowedKeyValueCache(
      model, model.config_->model.decoder));
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 80);
}

TEST(KvCacheTests, IgnoresTopLevelDeviceWindowSizeForPipelineModel) {
  CacheTestModel model{true};
  Generators::Config::Search search;
  EXPECT_FALSE(Generators::UsesNonRewindableWindowedKeyValueCache(
      model, model.config_->model.decoder));
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 0);

  CacheTestModel qnn_stateful{false};
  qnn_stateful.config_->model.decoder.session_options.provider_options.push_back(
      Generators::Config::ProviderOptions{"QNN", {{"genie_model", "true"}}});
  EXPECT_FALSE(Generators::UsesNonRewindableWindowedKeyValueCache(
      qnn_stateful, qnn_stateful.config_->model.decoder));
  EXPECT_FALSE(Generators::SelectsWindowedKeyValueCache(qnn_stateful));
}

struct WindowedKvDeviceAdapter : Generators::DeviceInterface {
  explicit WindowedKvDeviceAdapter(Generators::DeviceInterface& base) : base_{base} {}

  Generators::DeviceType GetType() const override { return base_.GetType(); }
  void InitOrt(const OrtApi& api, Ort::Allocator& allocator) override { base_.InitOrt(api, allocator); }
  Ort::Allocator& GetAllocator() override { return base_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return base_.GetMemoryInfo(); }
  std::string GetExecutionProviderName() const override { return base_.GetExecutionProviderName(); }
  std::shared_ptr<Generators::DeviceBuffer> AllocateBase(size_t size) override { return base_.AllocateBase(size); }
  std::shared_ptr<Generators::DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return base_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Generators::Search> CreateGreedy(const Generators::GeneratorParams& params) override {
    return base_.CreateGreedy(params);
  }
  std::unique_ptr<Generators::Search> CreateBeam(const Generators::GeneratorParams& params) override {
    return base_.CreateBeam(params);
  }
  void Synchronize() override { base_.Synchronize(); }
  bool IsHostAccessible() const override { return base_.IsHostAccessible(); }
  bool Cast(void* input, void* output, ONNXTensorElementDataType input_type,
            ONNXTensorElementDataType output_type, size_t element_count) override {
    return base_.Cast(input, output, input_type, output_type, element_count);
  }
  bool UpdatePositionIds(void* position_ids, int batch_beam_size, int total_length,
                         int new_kv_length, ONNXTensorElementDataType type) override {
    return base_.UpdatePositionIds(position_ids, batch_beam_size, total_length, new_kv_length, type);
  }
  bool UpdateAttentionMask(void* next_mask_data, void* mask_data, int batch_beam_size,
                           int new_kv_length, int total_length, int max_length,
                           bool update_only, ONNXTensorElementDataType type) override {
    return base_.UpdateAttentionMask(next_mask_data, mask_data, batch_beam_size,
                                     new_kv_length, total_length, max_length, update_only, type);
  }
  std::unique_ptr<Generators::KeyValueCache> CreateKeyValueCache(Generators::State& state) override {
    return std::make_unique<Generators::WindowedKeyValueCache>(state);
  }

 private:
  Generators::DeviceInterface& base_;
};

TEST(KvCacheTests, DecoderOnlyPipelineDrainsAsyncPartialUpdateAcrossContinuations) {
  using Generators::test::kWindowedKvGraph;

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  auto run_pipeline_case = [&](const std::string& suffix, const std::string& alignment) {
    ScopedDir pkg{std::filesystem::temp_directory_path() / ("ortgenai_windowed_kv_pipe_" + suffix)};
    std::error_code ec;
    std::filesystem::remove_all(pkg.path, ec);
    std::filesystem::create_directories(pkg.path);
    {
      std::ofstream model_out(pkg.path / "backbone.onnx", std::ios::binary);
      model_out.write(reinterpret_cast<const char*>(kWindowedKvGraph), sizeof(kWindowedKvGraph));
    }
    {
      std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
      cfg_out << R"({
  "model": {
    "type": "decoder-pipeline",
    "vocab_size": 16,
    "context_length": 14,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 3,
        "pad_value": 0,
        "alignment": ")"
              << alignment << R"(",
        "slide_key_value_cache": true,
        "slide_inputs": true
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      },
      "pipeline": [
        {
          "backbone": {
            "filename": "backbone.onnx",
            "is_lm_head": true,
            "inputs": [
              "input_ids",
              "position_ids",
              "attention_mask",
              "past_key_values.0.key",
              "past_key_values.0.value"
            ],
            "outputs": [
              "logits",
              "present.0.key",
              "present.0.value"
            ]
          }
        }
      ]
    }
  },
  "search": {
    "do_sample": false,
    "max_length": 14
  }
})";
    }

    auto base_model = Generators::CreateModel(Generators::GetOrtEnv(), pkg.path.string().c_str());
    WindowedKvDeviceAdapter windowed_kv_device{*base_model->p_device_kvcache_};
    base_model->p_device_kvcache_ = &windowed_kv_device;

    if (alignment == "right") {
      // 1. Multi-window prefill -> decode -> decode-to-prefill continuation -> decode.
      auto params = std::make_shared<Generators::GeneratorParams>(*base_model);
      auto gen = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 4> prompt1{2, 3, 4, 5};
      gen->AppendTokens(prompt1);
      gen->GenerateNextToken();  // 11
      gen->GenerateNextToken();  // 13
      auto seq = gen->GetSequence(0).CopyDeviceToCpu();
      ASSERT_EQ(seq.size(), 8u);
      EXPECT_EQ(seq[6], 11);
      EXPECT_EQ(seq[7], 13);

      const std::array<int32_t, 2> prompt2{6, 7};
      gen->AppendTokens(prompt2);
      auto logits = gen->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(logits[0], 7.0f);
      EXPECT_FLOAT_EQ(logits[1], 7.0f);
      EXPECT_FLOAT_EQ(logits[2], 510.0f);
      EXPECT_FLOAT_EQ(logits[3], 360.0f);

      gen->GenerateNextToken();  // 12
      gen->GenerateNextToken();  // 5
      seq = gen->GetSequence(0).CopyDeviceToCpu();
      ASSERT_EQ(seq.size(), 13u);
      EXPECT_EQ(seq[11], 12);
      EXPECT_EQ(seq[12], 5);

      // 2. Consecutive AppendTokens without intervening decode when async PartialUpdate is pending.
      auto gen_consecutive = Generators::CreateGenerator(*base_model, *params);
      gen_consecutive->AppendTokens(prompt1);
      gen_consecutive->AppendTokens(prompt2);
      logits = gen_consecutive->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(logits[0], 7.0f);
      EXPECT_FLOAT_EQ(logits[1], 5.0f);
      EXPECT_FLOAT_EQ(logits[2], 270.0f);
      EXPECT_FLOAT_EQ(logits[3], 210.0f);

      gen_consecutive->GenerateNextToken();  // 6
      gen_consecutive->GenerateNextToken();  // 13
      seq = gen_consecutive->GetSequence(0).CopyDeviceToCpu();
      ASSERT_EQ(seq.size(), 11u);
      EXPECT_EQ(seq[9], 6);
      EXPECT_EQ(seq[10], 13);
    } else {
      // 3. Left-aligned pipeline: prefill -> decode -> multi-window continuation AppendTokens -> decode.
      auto params = std::make_shared<Generators::GeneratorParams>(*base_model);
      auto gen = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 4> prompt1{0, 3, 4, 5};
      gen->AppendTokens(prompt1);
      gen->GenerateNextToken();  // 9

      const std::array<int32_t, 4> prompt2{2, 3, 4, 6};
      gen->AppendTokens(prompt2);
      auto logits = gen->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(logits[0], 6.0f);
      EXPECT_FLOAT_EQ(logits[1], 8.0f);
      EXPECT_FLOAT_EQ(logits[2], 360.0f);
      EXPECT_FLOAT_EQ(logits[3], 450.0f);

      gen->GenerateNextToken();  // 8
      auto seq = gen->GetSequence(0).CopyDeviceToCpu();
      EXPECT_EQ(seq.back(), 8);

      // 4. Exact-window and opt-in known-length vs caller-padded parity on DecoderOnlyPipelineState.
      auto gen_pad_token = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 2> eos_prompt{4, 0};
      std::array<std::span<const int32_t>, 1> eos_prompt_seqs{std::span<const int32_t>{eos_prompt}};
      const std::array<size_t, 1> eos_prompt_len{eos_prompt.size()};
      gen_pad_token->AppendTokenSequences(eos_prompt_seqs, eos_prompt_len);
      logits = gen_pad_token->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(logits[0], 0.0f);
      EXPECT_FLOAT_EQ(logits[1], 1.0f);
      EXPECT_FLOAT_EQ(logits[2], 40.0f);
      EXPECT_FLOAT_EQ(logits[3], 30.0f);

      auto gen_pad_default_seq = Generators::CreateGenerator(*base_model, *params);
      gen_pad_default_seq->AppendTokenSequences(eos_prompt_seqs);
      auto default_seq_logits = gen_pad_default_seq->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(default_seq_logits[0], 4.0f);
      EXPECT_FLOAT_EQ(default_seq_logits[1], 0.0f);

      auto gen_pad_explicit = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 3> eos_padded{4, 0, 0};
      gen_pad_explicit->AppendTokens(eos_padded, Generators::ValidTokenRange{0, 2});
      auto explicit_logits = gen_pad_explicit->GetLogits().CopyDeviceToCpu();
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(explicit_logits[i], logits[i]);
      }

      // Flat AppendTokens([4, 0, 0]) preserves caller-supplied right-padding inference (selects token 4).
      auto gen_flat_prepadded = Generators::CreateGenerator(*base_model, *params);
      gen_flat_prepadded->AppendTokens(eos_padded);
      auto flat_prepadded_logits = gen_flat_prepadded->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(flat_prepadded_logits[0], 4.0f);
      EXPECT_FLOAT_EQ(flat_prepadded_logits[1], 0.0f);
      EXPECT_FLOAT_EQ(flat_prepadded_logits[2], 40.0f);
      EXPECT_FLOAT_EQ(flat_prepadded_logits[3], 10.0f);

      auto gen_eos_exact = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 3> eos_exact{2, 5, 0};
      std::array<std::span<const int32_t>, 1> eos_exact_seqs{std::span<const int32_t>{eos_exact}};
      const std::array<size_t, 1> eos_exact_len{eos_exact.size()};
      gen_eos_exact->AppendTokenSequences(eos_exact_seqs, eos_exact_len);
      auto exact_logits = gen_eos_exact->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(exact_logits[0], 0.0f);
      EXPECT_FLOAT_EQ(exact_logits[1], 2.0f);
      EXPECT_FLOAT_EQ(exact_logits[2], 70.0f);
      EXPECT_FLOAT_EQ(exact_logits[3], 60.0f);

      // Fused KV + is_lm_head stage with a trailing all-pad window ([2, 3, 4, 0, 0, 0]):
      // preserves logits from Window 0 (token 4 at pos 2), runs the fused stage on Window 1 so KV
      // stays aligned with attention_mask, and continues decoding cleanly.
      auto gen_trailing_window = Generators::CreateGenerator(*base_model, *params);
      const std::array<int32_t, 6> trailing_window{2, 3, 4, 0, 0, 0};
      gen_trailing_window->AppendTokens(trailing_window, Generators::ValidTokenRange{0, 3});
      const auto* mask_ptr = gen_trailing_window->state_->GetInput("attention_mask")->GetTensorData<int64_t>();
      EXPECT_EQ(std::vector<int64_t>(mask_ptr + 8, mask_ptr + 14),
                (std::vector<int64_t>{1, 1, 1, 0, 0, 0}));
      const auto* pos_ptr = gen_trailing_window->state_->GetInput("position_ids")->GetTensorData<int64_t>();
      EXPECT_EQ(std::vector<int64_t>(pos_ptr, pos_ptr + 3), (std::vector<int64_t>{0, 0, 0}));
      auto trailing_logits = gen_trailing_window->GetLogits().CopyDeviceToCpu();
      EXPECT_FLOAT_EQ(trailing_logits[0], 4.0f);
      EXPECT_FLOAT_EQ(trailing_logits[1], 2.0f);
      EXPECT_FLOAT_EQ(trailing_logits[2], 90.0f);
      EXPECT_FLOAT_EQ(trailing_logits[3], 60.0f);

      gen_trailing_window->GenerateNextToken();                                          // Samples 4 + ((2 + 9) % 10) = 5
      auto trailing_decode_logits = gen_trailing_window->GetLogits().CopyDeviceToCpu();  // Runs 5 at pos=3
      EXPECT_FLOAT_EQ(trailing_decode_logits[0], 5.0f);
      EXPECT_FLOAT_EQ(trailing_decode_logits[1], 3.0f);
      EXPECT_FLOAT_EQ(trailing_decode_logits[2], 140.0f);
      EXPECT_FLOAT_EQ(trailing_decode_logits[3], 100.0f);
      gen_trailing_window->GenerateNextToken();  // Samples 4 + ((3 + 14) % 10) = 11
      auto trailing_seq = gen_trailing_window->GetSequence(0).CopyDeviceToCpu();
      ASSERT_EQ(trailing_seq.size(), 8u);
      EXPECT_EQ(trailing_seq[6], 5);
      EXPECT_EQ(trailing_seq[7], 11);
    }
  };

  run_pipeline_case("right", "right");
  run_pipeline_case("left", "left");

  // 5. Direct WindowedKeyValueCache::Update compatibility across prefill (width=3) -> decode (delta=1).
  {
    ScopedDir pkg{std::filesystem::temp_directory_path() / "ortgenai_windowed_kv_legacy_update"};
    std::error_code ec;
    std::filesystem::remove_all(pkg.path, ec);
    std::filesystem::create_directories(pkg.path);
    {
      std::ofstream model_out(pkg.path / "backbone.onnx", std::ios::binary);
      model_out.write(reinterpret_cast<const char*>(kWindowedKvGraph), sizeof(kWindowedKvGraph));
    }
    {
      std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
      cfg_out << R"({
  "model": {
    "type": "llama",
    "vocab_size": 16,
    "context_length": 6,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "filename": "backbone.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 3,
        "pad_value": 0,
        "alignment": "right",
        "slide_key_value_cache": true,
        "slide_inputs": true
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      }
    }
  },
  "search": {
    "do_sample": false,
    "max_length": 6
  }
})";
    }
    struct DummyState : Generators::State {
      using Generators::State::State;
      Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                        Generators::DeviceSpan<int32_t>) override { return {}; }
    };
    auto single_model = Generators::CreateModel(Generators::GetOrtEnv(), pkg.path.string().c_str());
    auto single_params = std::make_shared<Generators::GeneratorParams>(*single_model);
    DummyState dummy_state{*single_params, *single_model};
    Generators::WindowedKeyValueCache cache{dummy_state};
    cache.Add();

    cache.Update({}, 3);
    ASSERT_EQ(dummy_state.outputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[3], 3);
    auto* out_key = dummy_state.outputs_[0]->GetTensorMutableData<uint8_t>();
    out_key[0] = 7;
    out_key[1] = 8;
    out_key[2] = 9;

    cache.Update({}, 4);
    EXPECT_EQ(dummy_state.inputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[3], 5);
    EXPECT_EQ(dummy_state.outputs_[0]->GetTensorTypeAndShapeInfo()->GetShape()[3], 1);
    const auto* in_key = dummy_state.inputs_[0]->GetTensorData<uint8_t>();
    EXPECT_EQ(in_key[2], 7);
    EXPECT_EQ(in_key[3], 8);
    EXPECT_EQ(in_key[4], 9);
  }
}

TEST(KvCacheTests, CacheOnlyWindowedKvHandlesShortPromptAcrossGeneratorAndPipeline) {
  using Generators::test::kCacheOnlyWindowedKvGraph;

  struct ScopedDir {
    std::filesystem::path path;
    ~ScopedDir() {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  };

  auto verify_cache_only = [&](bool use_pipeline) {
    ScopedDir pkg{std::filesystem::temp_directory_path() /
                  (use_pipeline ? "ortgenai_cache_only_pipe" : "ortgenai_cache_only_dec")};
    std::error_code ec;
    std::filesystem::remove_all(pkg.path, ec);
    std::filesystem::create_directories(pkg.path);
    {
      std::ofstream model_out(pkg.path / "backbone.onnx", std::ios::binary);
      model_out.write(reinterpret_cast<const char*>(kCacheOnlyWindowedKvGraph),
                      sizeof(kCacheOnlyWindowedKvGraph));
    }
    {
      std::ofstream cfg_out(pkg.path / "genai_config.json", std::ios::binary);
      if (use_pipeline) {
        cfg_out << R"({
  "model": {
    "type": "decoder-pipeline",
    "vocab_size": 16,
    "context_length": 16,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 8,
        "pad_value": 0,
        "alignment": "right",
        "slide_key_value_cache": true,
        "slide_inputs": false
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      },
      "pipeline": [
        {
          "backbone": {
            "filename": "backbone.onnx",
            "is_lm_head": true,
            "inputs": [
              "input_ids",
              "position_ids",
              "attention_mask",
              "past_key_values.0.key",
              "past_key_values.0.value"
            ],
            "outputs": [
              "logits",
              "present.0.key",
              "present.0.value"
            ]
          }
        }
      ]
    }
  },
  "search": { "do_sample": false, "max_length": 16 }
})";
      } else {
        cfg_out << R"({
  "model": {
    "type": "llama",
    "vocab_size": 16,
    "context_length": 16,
    "pad_token_id": 0,
    "bos_token_id": 0,
    "eos_token_id": 15,
    "decoder": {
      "filename": "backbone.onnx",
      "num_hidden_layers": 1,
      "num_key_value_heads": 2,
      "head_size": 2,
      "sliding_window": {
        "window_size": 8,
        "pad_value": 0,
        "alignment": "right",
        "slide_key_value_cache": true,
        "slide_inputs": false
      },
      "inputs": {
        "input_ids": "input_ids",
        "position_ids": "position_ids",
        "attention_mask": "attention_mask",
        "past_key_names": "past_key_values.%d.key",
        "past_value_names": "past_key_values.%d.value"
      },
      "outputs": {
        "logits": "logits",
        "present_key_names": "present.%d.key",
        "present_value_names": "present.%d.value"
      }
    }
  },
  "search": { "do_sample": false, "max_length": 16 }
})";
      }
    }

    auto model = Generators::CreateModel(Generators::GetOrtEnv(), pkg.path.string().c_str());
    WindowedKvDeviceAdapter windowed_kv_device{*model->p_device_kvcache_};
    if (use_pipeline) {
      model->p_device_kvcache_ = &windowed_kv_device;
    }
    auto params = std::make_shared<Generators::GeneratorParams>(*model);
    auto gen = Generators::CreateGenerator(*model, *params);

    // 3 prompt tokens (< window_size=8) keep input_ids width 3 while preparing 8 KV slots.
    const std::array<int32_t, 3> short_prompt{2, 3, 4};
    gen->AppendTokens(short_prompt);
    EXPECT_EQ(gen->state_->GetInput("input_ids")->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{1, 3}));
    if (!use_pipeline) {
      EXPECT_EQ(gen->state_->GetOutput("present.0.key")->GetTensorTypeAndShapeInfo()->GetShape(),
                (std::vector<int64_t>{2, 1, 2, 8}));
    }
    auto logits = gen->GetLogits().CopyDeviceToCpu();
    EXPECT_FLOAT_EQ(logits[0], 4.0f);
    EXPECT_FLOAT_EQ(logits[1], 2.0f);
    EXPECT_FLOAT_EQ(logits[2], 9.0f);  // 2 + 3 + 4 committed into 8 KV slots
    EXPECT_FLOAT_EQ(logits[3], 3.0f);

    gen->GenerateNextToken();                                 // Samples 4 + ((4 + 9) % 10) = 7
    auto decode_logits = gen->GetLogits().CopyDeviceToCpu();  // Runs 7 on 1 KV slot (token_sum = 9 + 7 = 16)
    if (!use_pipeline) {
      EXPECT_EQ(gen->state_->GetOutput("present.0.key")->GetTensorTypeAndShapeInfo()->GetShape(),
                (std::vector<int64_t>{2, 1, 2, 1}));
    }
    EXPECT_FLOAT_EQ(decode_logits[0], 7.0f);
    EXPECT_FLOAT_EQ(decode_logits[1], 3.0f);
    EXPECT_FLOAT_EQ(decode_logits[2], 16.0f);
    EXPECT_FLOAT_EQ(decode_logits[3], 4.0f);
    gen->GenerateNextToken();  // Samples 4 + ((7 + 16) % 10) = 7
    auto seq = gen->GetSequence(0).CopyDeviceToCpu();
    ASSERT_EQ(seq.size(), 5u);
    EXPECT_EQ(seq[3], 7);
    EXPECT_EQ(seq[4], 7);

    // Grammar fast-forward tokens on cache-only sliding-window models:
    // - 2 forced tokens ({5, 6}) prepare window_size=8 KV slots while keeping input_ids width 2.
    // - 1 forced token ({8}) stays on the 1-slot decode path.
    struct StubFFProcessor final : Generators::ConstrainedLogitsProcessor {
      std::vector<std::vector<int32_t>> scripted_ff{{5, 6}, {8}};
      size_t call_idx{0};
      void CommitTokens(std::span<int32_t>) override {}
      void ProcessLogits(Generators::DeviceSpan<float>) override {}
      bool AllowsOnlyTokens(size_t, std::span<const int>) override { return false; }
      void Reset() override {}
      std::vector<int32_t> GetFFTokens(size_t) override {
        if (call_idx < scripted_ff.size()) {
          return scripted_ff[call_idx++];
        }
        return {};
      }
      std::unique_ptr<Generators::ConstrainedLogitsProcessor> Clone() const override {
        return std::make_unique<StubFFProcessor>(*this);
      }
    };

    auto ff_gen = Generators::CreateGenerator(*model, *params);
    ff_gen->guidance_logits_processor_ = std::make_unique<StubFFProcessor>();
    ff_gen->AppendTokens(short_prompt);
    ff_gen->GenerateNextToken();  // Samples 7; next ComputeLogits runs 7 then fast-forwards {5, 6}
    auto ff2_logits = ff_gen->GetLogits().CopyDeviceToCpu();
    EXPECT_EQ(ff_gen->state_->GetInput("input_ids")->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{1, 2}));
    if (!use_pipeline) {
      EXPECT_EQ(ff_gen->state_->GetOutput("present.0.key")->GetTensorTypeAndShapeInfo()->GetShape(),
                (std::vector<int64_t>{2, 1, 2, 8}));
    }
    EXPECT_FLOAT_EQ(ff2_logits[0], 6.0f);

    ff_gen->GenerateNextToken();  // Next ComputeLogits runs sampled token then fast-forwards {8} (1 token)
    auto ff1_logits = ff_gen->GetLogits().CopyDeviceToCpu();
    EXPECT_EQ(ff_gen->state_->GetInput("input_ids")->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{1, 1}));
    if (!use_pipeline) {
      EXPECT_EQ(ff_gen->state_->GetOutput("present.0.key")->GetTensorTypeAndShapeInfo()->GetShape(),
                (std::vector<int64_t>{2, 1, 2, 1}));
    }
    EXPECT_FLOAT_EQ(ff1_logits[0], 8.0f);
  };

  verify_cache_only(/*use_pipeline=*/false);
  verify_cache_only(/*use_pipeline=*/true);
}

TEST(KvCacheTests, GuidanceFastForwardFailureClearsCachedLogitsAndRequiresFullRewind) {
  Generators::test::ScopedPipelineModelDir model_dir;
  auto model = Generators::CreateModel(Generators::GetOrtEnv(), model_dir.path.string().c_str());
  auto params = Generators::CreateGeneratorParams(*model);

  struct FailingFastForwardProcessor final : Generators::ConstrainedLogitsProcessor {
    Generators::Generator* generator{nullptr};
    bool fail_next_ff{true};
    bool emit_ff{true};
    void CommitTokens(std::span<int32_t>) override {}
    void ProcessLogits(Generators::DeviceSpan<float>) override {}
    bool AllowsOnlyTokens(size_t, std::span<const int>) override { return false; }
    void Reset() override {
      fail_next_ff = false;
      emit_ff = true;
    }
    std::vector<int32_t> GetFFTokens(size_t) override {
      if (!emit_ff) {
        return {};
      }
      emit_ff = false;
      if (fail_next_ff) {
        fail_next_ff = false;
        generator->SetRuntimeOption("terminate_session", "1");
      }
      return {5, 6};
    }
    std::unique_ptr<Generators::ConstrainedLogitsProcessor> Clone() const override {
      return std::make_unique<FailingFastForwardProcessor>(*this);
    }
  };

  auto ff_gen = Generators::CreateGenerator(*model, *params);
  auto processor = std::make_unique<FailingFastForwardProcessor>();
  processor->generator = ff_gen.get();
  ff_gen->guidance_logits_processor_ = std::move(processor);

  const std::vector<int32_t> prompt{2, 4, 6};
  ff_gen->AppendTokens(prompt);
  ff_gen->GenerateNextToken();  // Next ComputeLogits runs sampled token (sets logits), then fails on ff_tokens {5, 6}.
  EXPECT_THROW(ff_gen->GetLogits(), std::runtime_error);
  ff_gen->SetRuntimeOption("terminate_session", "0");

  EXPECT_FALSE(ff_gen->computed_logits_);
  EXPECT_THROW(ff_gen->GetLogits(), std::runtime_error);
  EXPECT_THROW(ff_gen->GenerateNextToken(), std::runtime_error);
  EXPECT_THROW(ff_gen->RewindToLength(ff_gen->TokenCount()), std::runtime_error);
  EXPECT_THROW(ff_gen->RewindToLength(1), std::runtime_error);

  ASSERT_NO_THROW(ff_gen->RewindToLength(0));
  ff_gen->AppendTokens(prompt);
  ff_gen->GenerateNextToken();
  EXPECT_NO_THROW(ff_gen->GetLogits());
}

TEST(KvCacheTests, StorageSupportsAdditionalFixedWidthTypes) {
  EXPECT_EQ(Ort::SizeOf(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16), sizeof(uint16_t));
  EXPECT_EQ(Ort::SizeOf(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2), sizeof(uint8_t));
}

TEST(KvCacheTests, BFloat16BeamReorderPreservesValues) {
  auto& device = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  const std::array<int64_t, 4> shape{2, 1, 1, 4};
  auto source = OrtValue::CreateTensor(
      device.GetAllocator(), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto destination = OrtValue::CreateTensor(
      device.GetAllocator(), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto* source_data = source->GetTensorMutableData<Ort::BFloat16_t>();
  for (uint16_t i = 0; i < 8; ++i) source_data[i] = Ort::BFloat16_t{i};

  auto source_span = Generators::KeyValueCacheDetail::WrapKvCacheTensor<Ort::BFloat16_t>(
      device, *source, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  auto destination_span = Generators::KeyValueCacheDetail::WrapKvCacheTensor<Ort::BFloat16_t>(
      device, *destination, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
  const std::array<int32_t, 2> indices{1, 0};
  Generators::KeyValueCacheDetail::CopyReorderedBlocks(
      destination_span, source_span, indices, 4);

  const auto* reordered = destination->GetTensorData<Ort::BFloat16_t>();
  for (uint16_t i = 0; i < 4; ++i) {
    EXPECT_EQ(reordered[i], Ort::BFloat16_t{static_cast<uint16_t>(i + 4)});
    EXPECT_EQ(reordered[i + 4], Ort::BFloat16_t{i});
  }
}

TEST(KvCacheTests, BeamReorderAndRewindPreserveUint16RowsInUncappedLayers) {
  // Metadata-only ONNX graph: UINT16 inputs k.0 [1,2,s,2] and k.1 [1,1,s,3].
  constexpr uint8_t graph[]{
      0x08, 0x08, 0x3a, 0x84, 0x01, 0x12, 0x02, 0x6b, 0x76,
      0x5a, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x30, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x02,
      0x5a, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x31, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x03,
      0x62, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x30, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x02, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x02,
      0x62, 0x1e, 0x0a, 0x03, 0x6b, 0x2e, 0x31, 0x12, 0x17, 0x0a, 0x15, 0x08, 0x04, 0x12, 0x11,
      0x0a, 0x02, 0x08, 0x01, 0x0a, 0x02, 0x08, 0x01, 0x0a, 0x03, 0x12, 0x01, 0x73, 0x0a, 0x02, 0x08, 0x03,
      0x42, 0x04, 0x0a, 0x00, 0x10, 0x11};

  auto model = std::make_shared<CacheTestModel>(false);
  auto& config = *model->config_;
  config.model.decoder.sliding_window.reset();
  config.model.decoder.num_hidden_layers = 2;
  config.model.decoder.num_key_value_heads = 2;
  config.model.decoder.head_size = 2;
  config.model.decoder.inputs.past_key_names = "k.%d";
  config.model.decoder.inputs.past_value_names = "v.%d";
  config.model.decoder.outputs.present_key_names = "pk.%d";
  config.model.decoder.outputs.present_value_names = "pv.%d";
  config.search.batch_size = 1;
  config.search.num_beams = 2;
  config.search.past_present_share_buffer = false;
  auto session = OrtSession::Create(Generators::GetOrtEnv(), graph, sizeof(graph), model->session_options_.get());
  model->session_info_.Add(*session);

  struct CacheTestState : Generators::State {
    using State::State;
    Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                      Generators::DeviceSpan<int32_t>) override { return {}; }
  };
  auto params = std::make_shared<Generators::GeneratorParams>(*model);
  CacheTestState state{*params, *model};
  Generators::DynamicKeyValueCache cache{state};
  cache.Add();
  cache.Update({}, 4);

  auto& presents = cache.GetPresents();
  ASSERT_EQ(presents.size(), 4u);
  for (size_t tensor = 0; tensor < presents.size(); ++tensor) {
    auto& present = *presents[tensor];
    auto* data = present.GetTensorMutableData<uint16_t>();
    auto count = present.GetTensorTypeAndShapeInfo()->GetElementCount();
    const size_t elements_per_beam = count / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      for (size_t i = 0; i < elements_per_beam; ++i) {
        data[beam * elements_per_beam + i] =
            static_cast<uint16_t>(0x8100 + tensor * 0x100 + beam * 0x40 + i);
      }
    }
  }

  EXPECT_THROW(cache.RewindTo(4), std::runtime_error);
  auto& cpu_device = *Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  const std::array<int64_t, 1> beam_indices_shape{2};
  auto beam_indices_value = OrtValue::CreateTensor(
      cpu_device.GetAllocator(), beam_indices_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32);
  auto* beam_indices_data = beam_indices_value->GetTensorMutableData<int32_t>();
  beam_indices_data[0] = 1;
  beam_indices_data[1] = 0;
  auto beam_indices = Generators::WrapTensor<int32_t>(cpu_device, *beam_indices_value);
  cache.Update(beam_indices, 4);

  const std::array<const char*, 4> names{"k.0", "v.0", "k.1", "v.1"};
  for (size_t tensor = 0; tensor < names.size(); ++tensor) {
    const auto* reordered_past = state.GetInput(names[tensor]);
    ASSERT_NE(reordered_past, nullptr);
    auto info = reordered_past->GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info->GetShape(), (tensor < 2 ? std::vector<int64_t>{2, 2, 4, 2}
                                            : std::vector<int64_t>{2, 1, 4, 3}));
    EXPECT_EQ(info->GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    const auto* data = reordered_past->GetTensorData<uint16_t>();
    const size_t elements_per_beam = info->GetElementCount() / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      const size_t source_beam = 1 - beam;
      const auto expected_base = static_cast<uint16_t>(
          0x8100 + tensor * 0x100 + source_beam * 0x40);
      for (size_t i = 0; i < elements_per_beam; ++i) {
        EXPECT_EQ(data[beam * elements_per_beam + i],
                  static_cast<uint16_t>(expected_base + i));
      }
    }
  }

  for (size_t tensor = 0; tensor < presents.size(); ++tensor) {
    auto& present = *presents[tensor];
    auto* data = present.GetTensorMutableData<uint16_t>();
    const auto count = present.GetTensorTypeAndShapeInfo()->GetElementCount();
    const size_t elements_per_beam = count / 2;
    for (size_t beam = 0; beam < 2; ++beam) {
      for (size_t i = 0; i < elements_per_beam; ++i) {
        data[beam * elements_per_beam + i] =
            static_cast<uint16_t>(0x9100 + tensor * 0x100 + beam * 0x40 + i);
      }
    }
  }

  cache.RewindTo(2);
  for (size_t tensor = 0; tensor < names.size(); ++tensor) {
    const auto* past = state.GetInput(names[tensor]);
    ASSERT_NE(past, nullptr);
    auto info = past->GetTensorTypeAndShapeInfo();
    ASSERT_EQ(info->GetShape(), (tensor < 2 ? std::vector<int64_t>{2, 2, 2, 2}
                                            : std::vector<int64_t>{2, 1, 2, 3}));
    EXPECT_EQ(info->GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16);
    const auto* data = past->GetTensorData<uint16_t>();
    const size_t head_count = tensor < 2 ? 2 : 1;
    const size_t head_size = tensor < 2 ? 2 : 3;
    const size_t target_elements_per_beam = head_count * 2 * head_size;
    for (size_t beam = 0; beam < 2; ++beam) {
      const auto base = static_cast<uint16_t>(0x9100 + tensor * 0x100 + beam * 0x40);
      for (size_t head = 0; head < head_count; ++head) {
        for (size_t token = 0; token < 2; ++token) {
          for (size_t feature = 0; feature < head_size; ++feature) {
            const size_t target_index =
                beam * target_elements_per_beam + head * 2 * head_size + token * head_size + feature;
            const size_t source_index =
                head * 4 * head_size + token * head_size + feature;
            EXPECT_EQ(data[target_index], static_cast<uint16_t>(base + source_index));
          }
        }
      }
    }
  }
}

TEST(LogitsTests, ValidatesSupportedElementTypes) {
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
  EXPECT_NO_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16));
  EXPECT_THROW(Generators::ValidateLogitsType(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8), std::runtime_error);
}

TEST(KvCacheTests, KeepsFullWindowWhenMaxLengthIsShorter) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  for (const int max_length : {16, 63, 64}) {
    EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, max_length), 64);
  }
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 70), 70);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 80), 80);

  model.config_->model.decoder.sliding_window.reset();
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);
}

TEST(KvCacheTests, LimitsSlackWithoutTruncatingWindow) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  search.chunk_size = 33;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 80), 80);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 96);

  model.config_->model.decoder.sliding_window->cache_slack = 48;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 100), 100);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 4096), 112);
}

// Packages exported before the builder omitted sliding_window for full-attention graphs still carry
// e.g. Phi-4-mini's window_size 262144 with no layers. A short request must not be sized to that window.
TEST(KvCacheTests, TreatsWindowLongerThanContextAsFullAttention) {
  CacheTestModel model{false};
  Generators::Config::Search search;
  auto& sliding_window = *model.config_->model.decoder.sliding_window;
  model.config_->model.context_length = 131072;

  sliding_window.window_size = 262144;
  ASSERT_TRUE(sliding_window.layers.empty());
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 131072), 0);

  // A window exactly as long as the context cannot evict either.
  sliding_window.window_size = 131072;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 0);

  // A window shorter than the context is a real sliding window and keeps the GQA minimum.
  sliding_window.window_size = 64;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 16), 64);
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 80);

  // Without a known context length the window is trusted as before.
  model.config_->model.context_length = 0;
  sliding_window.window_size = 262144;
  EXPECT_EQ(Generators::GetWindowedKeyValueCacheSize(model, search, 200), 262144);
}

TEST(KvCacheTests, AllocatesFullAndSlidingCachesWithGraphDerivedHeadShapes) {
  struct TestCase {
    bool windowed;
    bool explicit_layers;
    int max_length;
    int capacity;
    int window_size = 64;
    int context_length = 0;
  };
  for (const auto& test : {TestCase{false, false, 200, 200},
                           TestCase{true, false, 16, 64},
                           TestCase{true, true, 16, 64},
                           // Legacy full-attention package: stale window metadata, bounded by max_length.
                           TestCase{true, false, 200, 200, 262144, 131072},
                           // Real sliding window with a short max_length keeps the full window.
                           TestCase{true, true, 200, 80, 64, 131072}}) {
    SCOPED_TRACE(test.windowed);
    SCOPED_TRACE(test.explicit_layers);
    SCOPED_TRACE(test.window_size);
    CacheTestModel model{false};
    auto& decoder = model.config_->model.decoder;
    model.config_->model.context_length = test.context_length;
    if (decoder.sliding_window)
      decoder.sliding_window->window_size = test.window_size;
    decoder.num_hidden_layers = 1;
    decoder.num_key_value_heads = 1;
    decoder.head_size = 128;
    if (!test.windowed)
      decoder.sliding_window.reset();
    else if (test.explicit_layers)
      decoder.sliding_window->layers = {0};
    auto session = OrtSession::Create(
        Generators::GetOrtEnv(), std::filesystem::path{MODEL_PATH "gemma4/dummy_text.onnx"}.c_str(),
        model.session_options_.get());
    model.session_info_.Add(*session);
    auto params = std::make_shared<Generators::GeneratorParams>(*model.config_);
    params->search.max_length = test.max_length;
    params->search.past_present_share_buffer = true;
    CacheTestState state{*params, model};
    Generators::SharedKeyValueCache cache{state};

    ASSERT_EQ(cache.GetPresents().size(), 2U);
    for (const auto& present : cache.GetPresents()) {
      EXPECT_EQ(present->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{1, 4, test.capacity, 256}));
    }
    cache.Update({}, 16);
    EXPECT_NO_THROW(cache.RewindTo(4));
  }
}

TEST(KvCacheTests, AllowsQnnSharedPipelineContinuationAndRejectsUnsupportedQnnContinuation) {
  struct QnnStubDevice final : Generators::DeviceInterface {
    explicit QnnStubDevice(Generators::DeviceInterface& cpu) : cpu_{cpu} {}
    Generators::DeviceType GetType() const override { return Generators::DeviceType::QnnHtp; }
    void InitOrt(const OrtApi& /*api*/, Ort::Allocator& /*allocator*/) override {}
    Ort::Allocator& GetAllocator() override { return cpu_.GetAllocator(); }
    std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override { return cpu_.GetMemoryInfo(); }
    std::string GetExecutionProviderName() const override { return "QNN"; }
    std::shared_ptr<Generators::DeviceBuffer> AllocateBase(size_t size) override {
      return cpu_.AllocateBase(size);
    }
    std::shared_ptr<Generators::DeviceBuffer> WrapMemoryBase(void* p, size_t size) override {
      return cpu_.WrapMemoryBase(p, size);
    }
    std::unique_ptr<Generators::Search> CreateGreedy(const Generators::GeneratorParams& params) override {
      return cpu_.CreateGreedy(params);
    }
    std::unique_ptr<Generators::Search> CreateBeam(const Generators::GeneratorParams& params) override {
      return cpu_.CreateBeam(params);
    }
    void Synchronize() override { cpu_.Synchronize(); }
    std::unique_ptr<Generators::KeyValueCache> CreateKeyValueCache(Generators::State& state) override {
      return cpu_.CreateKeyValueCache(state);
    }
    bool IsHostAccessible() const override { return true; }

   private:
    Generators::DeviceInterface& cpu_;
  };

  auto* cpu_device = Generators::GetDeviceInterface(Generators::DeviceType::CPU);
  ASSERT_NE(cpu_device, nullptr);
  QnnStubDevice qnn_device{*cpu_device};

  auto make_pipeline_model = [&](std::string_view alignment, bool share_buffer,
                                 bool conv_layers, bool slide_kv_cache = false) {
    Generators::test::ScopedPipelineModelDir dir;
    auto config = std::make_unique<Generators::Config>(fs::path{dir.path.string()}, std::string_view{});
    config->model.decoder.sliding_window->alignment = std::string(alignment);
    config->model.decoder.sliding_window->slide_key_value_cache = slide_kv_cache;
    config->search.past_present_share_buffer = share_buffer;
    if (conv_layers) {
      config->model.decoder.layer_types = {"full_attention"};
    }
    if (slide_kv_cache) {
      // WindowedKeyValueCache requires fixed window-sized KV shapes; exercise rejection via stub model.
      config->model.decoder.sliding_window->window_size = 8;
    }
    return std::make_shared<Generators::DecoderOnlyPipelineModel>(std::move(config), Generators::GetOrtEnv());
  };

  // 1. Safe left-aligned shared-KV windowed QNN pipeline supports RewindToLength + AppendTokens
  //    prefix reuse (matching a fresh generator) and multi-turn AppendTokens across cpu_span and DeviceSpan.
  auto model = make_pipeline_model("left", /*share_buffer=*/true, /*conv_layers=*/false);
  auto* orig_kv_device = model->p_device_kvcache_;
  model->p_device_kvcache_ = &qnn_device;
  {
    auto params = std::make_shared<Generators::GeneratorParams>(*model);
    auto gen = Generators::CreateGenerator(*model, *params);
    const std::array<int32_t, 3> prompt{2, 4, 6};
    const std::array<int32_t, 2> prefix_only{2, 4};
    const std::array<int32_t, 2> cont{9, 11};
    gen->AppendTokens(prompt);
    EXPECT_NO_THROW(gen->RewindToLength(2));
    EXPECT_NO_THROW(gen->AppendTokens(cont));

    auto ref_gen = Generators::CreateGenerator(*model, *params);
    ref_gen->AppendTokens(prefix_only);
    ref_gen->AppendTokens(cont);
    auto rewound_logits = gen->GetLogits().CopyDeviceToCpu();
    auto ref_logits = ref_gen->GetLogits().CopyDeviceToCpu();
    ASSERT_EQ(rewound_logits.size(), ref_logits.size());
    for (size_t i = 0; i < ref_logits.size(); ++i) {
      EXPECT_FLOAT_EQ(rewound_logits[i], ref_logits[i]) << "mismatch at vocab index " << i;
    }

    // DeviceSpan AppendTokens routes sliding-input pipelines cleanly through window padding and continuation.
    auto dev_cont = params->p_device->Allocate<int32_t>(cont.size());
    std::copy(cont.begin(), cont.end(), dev_cont.CpuSpan().begin());
    dev_cont.CopyCpuToDevice();
    EXPECT_NO_THROW(gen->AppendTokens(dev_cont));

    // Mid-AppendTokens stage failure after partial rewind marks pipeline state unusable until RewindToLength(0).
    gen->RewindToLength(0);
    gen->AppendTokens(prompt);
    gen->RewindToLength(1);
    auto saved_ctx_session = std::move(model->sessions_[1]);
    model->sessions_[1] = OrtSession::Create(
        Generators::GetOrtEnv(), Generators::test::kPipelineEmbeddingsOnnx,
        sizeof(Generators::test::kPipelineEmbeddingsOnnx), model->session_options_.get());
    EXPECT_ANY_THROW(gen->AppendTokens(cont));
    model->sessions_[1] = std::move(saved_ctx_session);
    EXPECT_THROW(gen->GenerateNextToken(), std::runtime_error);
    EXPECT_THROW(gen->AppendTokens(cont), std::runtime_error);
    EXPECT_THROW(gen->RewindToLength(1), std::runtime_error);
    EXPECT_NO_THROW(gen->RewindToLength(0));
    EXPECT_NO_THROW(gen->AppendTokens(prompt));
  }
  model->p_device_kvcache_ = orig_kv_device;

  // DeviceSpan AppendTokens does not trigger a host readback (CopyDeviceToCpu) when slide_inputs is false.
  {
    struct CountingDeviceBuffer final : Generators::DeviceBuffer {
      explicit CountingDeviceBuffer(std::vector<int32_t> tokens) : storage(std::move(tokens)) {
        size_in_bytes_ = storage.size() * sizeof(int32_t);
        p_device_ = reinterpret_cast<uint8_t*>(storage.data());
      }
      const char* GetType() const override { return "cpu"; }
      void AllocateCpu() override { p_cpu_ = p_device_; }
      void CopyDeviceToCpu() override {
        ++copy_to_cpu_calls;
        p_cpu_ = p_device_;
      }
      void CopyCpuToDevice() override {}
      void CopyFrom(size_t begin_dest, Generators::DeviceBuffer& source, size_t begin_source,
                    size_t size_in_bytes) override {
        std::memcpy(p_device_ + begin_dest, source.p_device_ + begin_source, size_in_bytes);
      }
      void Zero() override { std::memset(p_device_, 0, size_in_bytes_); }

      std::vector<int32_t> storage;
      int copy_to_cpu_calls{0};
    };

    struct StubLogitsModel final : Generators::Model {
      explicit StubLogitsModel() : Model{MakeConfig(false)} {
        config_->model.type = "llama";
        config_->model.vocab_size = 16;
        config_->model.context_length = 16;
        config_->search.max_length = 16;
        config_->model.decoder.sliding_window->window_size = 4;
        config_->model.decoder.sliding_window->slide_inputs = false;
        config_->model.decoder.sliding_window->slide_key_value_cache = false;
      }
      std::unique_ptr<Generators::State> CreateState(
          Generators::DeviceSpan<int32_t>, const Generators::GeneratorParams& params) const override {
        struct StubState final : Generators::State {
          StubState(const Generators::GeneratorParams& p, const StubLogitsModel& m)
              : State{p, m}, logits{p.p_device->Allocate<float>(16)} {
            logits.Zero();
          }
          Generators::DeviceSpan<float> Run(int, Generators::DeviceSpan<int32_t>&,
                                            Generators::DeviceSpan<int32_t>) override {
            return logits;
          }
          Generators::DeviceSpan<float> logits;
        };
        return std::make_unique<StubState>(params, *this);
      }
    };

    auto no_slide_model = std::make_shared<StubLogitsModel>();
    auto no_slide_params = std::make_shared<Generators::GeneratorParams>(*no_slide_model);
    auto no_slide_gen = Generators::CreateGenerator(*no_slide_model, *no_slide_params);
    auto no_slide_buf = std::make_shared<CountingDeviceBuffer>(std::vector<int32_t>{2, 4});
    no_slide_gen->AppendTokens(
        Generators::DeviceSpan<int32_t>{std::shared_ptr<Generators::DeviceBuffer>(no_slide_buf)});
    EXPECT_EQ(no_slide_buf->copy_to_cpu_calls, 0);
  }

  auto expect_continuation_rejected = [](Generators::Generator& gen, Generators::cpu_span<const int32_t> cont) {
    EXPECT_THROW(gen.AppendTokens(cont), std::runtime_error);
    auto dev_cont = gen.state_->params_->p_device->Allocate<int32_t>(cont.size());
    std::copy(cont.begin(), cont.end(), dev_cont.CpuSpan().begin());
    dev_cont.CopyCpuToDevice();
    EXPECT_THROW(gen.AppendTokens(dev_cont), std::runtime_error);
  };

  // 2. Right-aligned QNN pipeline remains rejected on continuation AppendTokens.
  auto right_model = make_pipeline_model("right", /*share_buffer=*/true, /*conv_layers=*/false);
  orig_kv_device = right_model->p_device_kvcache_;
  right_model->p_device_kvcache_ = &qnn_device;
  {
    auto params = std::make_shared<Generators::GeneratorParams>(*right_model);
    auto gen = Generators::CreateGenerator(*right_model, *params);
    const std::array<int32_t, 2> prompt{2, 4};
    const std::array<int32_t, 1> cont{6};
    gen->AppendTokens(prompt);
    expect_continuation_rejected(*gen, cont);
  }
  right_model->p_device_kvcache_ = orig_kv_device;

  // 3. ConvKeyValueCache QNN pipeline remains rejected on continuation AppendTokens.
  auto conv_model = make_pipeline_model("left", /*share_buffer=*/true, /*conv_layers=*/true);
  orig_kv_device = conv_model->p_device_kvcache_;
  conv_model->p_device_kvcache_ = &qnn_device;
  {
    auto params = std::make_shared<Generators::GeneratorParams>(*conv_model);
    auto gen = Generators::CreateGenerator(*conv_model, *params);
    const std::array<int32_t, 2> prompt{2, 4};
    const std::array<int32_t, 1> cont{6};
    gen->AppendTokens(prompt);
    expect_continuation_rejected(*gen, cont);
  }
  conv_model->p_device_kvcache_ = orig_kv_device;

  // 4. Non-shared DynamicKeyValueCache QNN pipeline remains rejected on continuation AppendTokens.
  auto dyn_model = make_pipeline_model("left", /*share_buffer=*/false, /*conv_layers=*/false);
  orig_kv_device = dyn_model->p_device_kvcache_;
  dyn_model->p_device_kvcache_ = &qnn_device;
  {
    auto params = std::make_shared<Generators::GeneratorParams>(*dyn_model);
    auto gen = Generators::CreateGenerator(*dyn_model, *params);
    auto logits = params->p_device->Allocate<float>(16);
    std::fill(logits.CpuSpan().begin(), logits.CpuSpan().end(), 0.0f);
    logits.CpuSpan()[2] = 5.0f;
    gen->SetLogits(logits);
    gen->GenerateNextToken();
    const std::array<int32_t, 1> cont{6};
    expect_continuation_rejected(*gen, cont);
  }
  dyn_model->p_device_kvcache_ = orig_kv_device;
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
