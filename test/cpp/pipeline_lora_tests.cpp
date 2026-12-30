// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <onnxruntime_c_api.h>
#include <ort_genai.h>

#ifndef MODEL_PATH
#define MODEL_PATH "../../test/models/"
#endif

namespace {

constexpr const char* kPipelineLoraModelDir = MODEL_PATH "pipeline-lora";
constexpr const char* kAdapterToken3Path = MODEL_PATH "pipeline-lora/adapter_token3.onnx_adapter";
constexpr const char* kAdapterToken2Path = MODEL_PATH "pipeline-lora/adapter_token2.onnx_adapter";

int32_t RunTwoStepsAndGetLastToken(OgaModel& model, OgaAdapters* adapters = nullptr,
                                   const char* first_adapter = nullptr,
                                   const char* second_adapter = nullptr) {
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("max_length", 6);
  params->SetSearchOptionBool("do_sample", false);

  auto generator = OgaGenerator::Create(model, *params);
  if (adapters && first_adapter) {
    generator->SetActiveAdapter(*adapters, first_adapter);
  }
  if (adapters && second_adapter) {
    generator->SetActiveAdapter(*adapters, second_adapter);
  }

  const std::array<int32_t, 2> prompt{0, 2};
  generator->AppendTokens(prompt.data(), prompt.size());

  // Run both prefill and one decode step so multi-stage pipeline execution is tested across both phases.
  generator->GenerateNextToken();
  EXPECT_EQ(generator->GetSequenceCount(0), 3u);
  const int32_t prefill_token = generator->GetSequenceData(0)[2];

  generator->GenerateNextToken();
  EXPECT_EQ(generator->GetSequenceCount(0), 4u);
  const int32_t decode_token = generator->GetSequenceData(0)[3];
  EXPECT_EQ(prefill_token, decode_token);
  return decode_token;
}

TEST(PipelineLoraTests, SetActiveAdapterUpdatesTransformerOutputAndSurvivesSessionReset) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  // Without an active adapter, default lora_delta=[0,0,0,0] selects token 1 across both context and iterator stages.
  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model), 1);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");
  adapters->LoadAdapter(kAdapterToken2Path, "shift_to_2");

  // iterator resets context (reset_session_idx=1) on decode; run two full generator lifecycles to verify
  // both prompt/decode stages and lazy session recreation preserve LoRA activation and extra_inputs metadata.
  for (int iteration = 0; iteration < 2; ++iteration) {
    SCOPED_TRACE(iteration);
    EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_3"), 3);
  }
  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_2"), 2);

  // Each adapter binds a distinct input (lora_delta vs lora_delta_2); token 4 (15 + 15 = 30) wins
  // on both prefill and decode only when both adapters remain active together in staged OrtRunOptions.
  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_3", "shift_to_2"), 4);
}

TEST(PipelineLoraTests, RefCountingBalancesAcrossMultipleStagesAndAdapters) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");
  adapters->LoadAdapter(kAdapterToken2Path, "shift_to_2");

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetActiveAdapter(*adapters, "shift_to_3");
  generator->SetActiveAdapter(*adapters, "shift_to_2");

  // Active adapters cannot be unloaded while the generator owns active stage references.
  EXPECT_THROW(adapters->UnloadAdapter("shift_to_3"), std::runtime_error);
  EXPECT_THROW(adapters->UnloadAdapter("shift_to_2"), std::runtime_error);

  // Destroying the generator must release the exact stage reference count (no leak and no double-release).
  generator.reset();
  EXPECT_NO_THROW(adapters->UnloadAdapter("shift_to_3"));
  EXPECT_NO_THROW(adapters->UnloadAdapter("shift_to_2"));
}

TEST(PipelineLoraTests, RejectsUnknownAdapterAndDifferentAdaptersContainers) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  auto adapters_a = OgaAdapters::Create(*model);
  adapters_a->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  auto adapters_b = OgaAdapters::Create(*model);
  adapters_b->LoadAdapter(kAdapterToken2Path, "shift_to_2");

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);

  // Unknown adapter fails before latching the Adapters container on either the outer or stage states.
  EXPECT_THROW(generator->SetActiveAdapter(*adapters_a, "does_not_exist"), std::runtime_error);

  // Because the failed activation did not latch adapters_a, activating from adapters_b succeeds,
  // and subsequently mixing adapters_a is rejected.
  EXPECT_NO_THROW(generator->SetActiveAdapter(*adapters_b, "shift_to_2"));
  EXPECT_THROW(generator->SetActiveAdapter(*adapters_a, "shift_to_3"), std::runtime_error);
}

TEST(PipelineLoraTests, RejectsPipelineWithoutLoraCapableStages) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  // Mark lora_delta as a pipeline-managed input on both context and iterator so 0 stages have unbound slots.
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "context": {
              "inputs": [
                "hidden_in",
                "attention_mask",
                "position_ids",
                "past_key_values.0.key",
                "past_key_values.0.value",
                "lora_delta"
              ]
            },
            "iterator": {
              "inputs": [
                "hidden_in",
                "attention_mask",
                "position_ids",
                "past_key_values.0.key",
                "past_key_values.0.value",
                "lora_delta"
              ]
            }
          }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  EXPECT_THROW(generator->SetActiveAdapter(*adapters, "shift_to_3"), std::runtime_error);
}

TEST(PipelineLoraTests, SupportsRequiredLoraInputsWithoutDefaultInitializers) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "context": { "filename": "transformer_undefaulted.onnx" },
            "iterator": { "filename": "transformer_undefaulted.onnx" }
          }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_3"), 3);
}

TEST(PipelineLoraTests, SkipsUnboundExtraInputStageAndForwardsExtraInputsAcrossSessionReset) {
  // lm_head_with_extra_inputs.onnx declares required preset inputs (num_logits_to_keep, onnx::Neg_67,
  // onnx::Neg_68) and caller-supplied custom_extra (listed in lm_head.inputs so RunPipeline forwards them),
  // plus unbound_graph_input and unrelated_optional_init omitted from lm_head.inputs:
  //   - SetActiveAdapter must inspect actual adapter parameter names and skip lm_head despite its unbound inputs.
  //   - PresetExtraInputs binds 0 for all three preset inputs so preset_scale = 0 + 0 + 0 + 1 = 1.
  //   - shift_to_3 contributes [0, 0, 0, 20, 15, 0, 0, 0] on context and iterator, while custom_extra
  //     contributes [0, 0, 0, 0, 8, 0, 0, 0] on lm_head, selecting token 4 (15 + 8 = 23) across two
  //     full prompt+decode lifecycles (after iterator unloads context via reset_session_idx=1).
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "lm_head": {
              "filename": "lm_head_with_extra_inputs.onnx",
              "inputs": [
                "hidden_out",
                "num_logits_to_keep",
                "onnx::Neg_67",
                "onnx::Neg_68",
                "custom_extra"
              ]
            }
          }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  std::array<float, 8> extra_vals{0.0f, 0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f};
  const std::array<int64_t, 1> extra_shape{static_cast<int64_t>(extra_vals.size())};
  auto extra_tensor =
      OgaTensor::Create(extra_vals.data(), extra_shape.data(), extra_shape.size(), OgaElementType_float32);

  for (int iteration = 0; iteration < 2; ++iteration) {
    SCOPED_TRACE(iteration);
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 6);
    params->SetSearchOptionBool("do_sample", false);

    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetModelInput("custom_extra", *extra_tensor);
    generator->SetActiveAdapter(*adapters, "shift_to_3");

    const std::array<int32_t, 2> prompt{0, 2};
    generator->AppendTokens(prompt.data(), prompt.size());
    generator->GenerateNextToken();
    ASSERT_EQ(generator->GetSequenceCount(0), 3u);
    EXPECT_EQ(generator->GetSequenceData(0)[2], 4);

    generator->GenerateNextToken();
    ASSERT_EQ(generator->GetSequenceCount(0), 4u);
    EXPECT_EQ(generator->GetSequenceData(0)[3], 4);
  }
}

TEST(PipelineLoraTests, RejectsPartialAdapterParameterOverlapAcrossStages) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  // Keep both lora_delta and lora_delta_2 unbound on context, but mark lora_delta_2 as a managed
  // stage input on iterator so iterator only exposes 1 of the 2 adapter parameters.
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "iterator": {
              "inputs": [
                "hidden_in",
                "attention_mask",
                "position_ids",
                "past_key_values.0.key",
                "past_key_values.0.value",
                "lora_delta_2"
              ]
            }
          }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(MODEL_PATH "pipeline-lora/adapter_both.onnx_adapter", "both_params");

  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  EXPECT_THROW(generator->SetActiveAdapter(*adapters, "both_params"), std::runtime_error);

  // Pin reference must be released cleanly when partial-overlap validation rejects activation.
  generator.reset();
  EXPECT_NO_THROW(adapters->UnloadAdapter("both_params"));
}

TEST(PipelineLoraTests, LoadsMultiParameterAdapterExceedingMetadataReadWindow) {
  // adapter_large_metadata.onnx_adapter contains two 768-byte (> 512-byte window) float32[24, 8] parameters,
  // including a 560-byte (> 512-byte window) parameter name, exercising both direct reads for oversized names
  // and 512-byte window refills across distant Parameter tables/names. Token 4 wins on prompt and decode only
  // when both parameters match unbound stage inputs and execute across context and iterator.
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(MODEL_PATH "pipeline-lora/adapter_large_metadata.onnx_adapter", "large_metadata");

  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "large_metadata"), 4);
}

TEST(PipelineLoraTests, SkipsInactiveStagesAndSupportsPromptScopedAdapter) {
  auto inactive_cfg = OgaConfig::Create(kPipelineLoraModelDir);
  inactive_cfg->ClearProviders();
  inactive_cfg->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          { "context": { "run_on_prompt": false, "run_on_token_gen": false } },
          { "iterator": { "run_on_prompt": false, "run_on_token_gen": false } }
        ]
      }
    }
  })");
  auto inactive_model = OgaModel::Create(*inactive_cfg);
  auto inactive_adapters = OgaAdapters::Create(*inactive_model);
  inactive_adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");
  auto inactive_params = OgaGeneratorParams::Create(*inactive_model);
  auto inactive_gen = OgaGenerator::Create(*inactive_model, *inactive_params);
  EXPECT_THROW(inactive_gen->SetActiveAdapter(*inactive_adapters, "shift_to_3"), std::runtime_error);
  EXPECT_NO_THROW(inactive_adapters->UnloadAdapter("shift_to_3"));

  // A prompt-scoped adapter (e.g., modality LoRA present on context but absent on iterator)
  // binds to context cleanly while leaving iterator unadapted on decode.
  auto prompt_cfg = OgaConfig::Create(kPipelineLoraModelDir);
  prompt_cfg->ClearProviders();
  prompt_cfg->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "iterator": {
              "inputs": [
                "hidden_in",
                "attention_mask",
                "position_ids",
                "past_key_values.0.key",
                "past_key_values.0.value",
                "lora_delta"
              ]
            }
          }
        ]
      }
    }
  })");
  auto prompt_model = OgaModel::Create(*prompt_cfg);
  auto prompt_adapters = OgaAdapters::Create(*prompt_model);
  prompt_adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  auto params = OgaGeneratorParams::Create(*prompt_model);
  params->SetSearchOption("max_length", 6);
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(*prompt_model, *params);
  generator->SetActiveAdapter(*prompt_adapters, "shift_to_3");

  const std::array<int32_t, 2> prompt{0, 2};
  generator->AppendTokens(prompt.data(), prompt.size());
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 3u);
  EXPECT_EQ(generator->GetSequenceData(0)[2], 3);

  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 4u);
  EXPECT_EQ(generator->GetSequenceData(0)[3], 1);
}

TEST(PipelineLoraTests, RejectsDuplicateAndOverlappingAdaptersWithoutMutatingState) {
  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");
  adapters->LoadAdapter(MODEL_PATH "pipeline-lora/adapter_both.onnx_adapter", "both_params");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 6);
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(*model, *params);

  generator->SetActiveAdapter(*adapters, "shift_to_3");
  // Duplicate activation of the same adapter and activation of a second adapter overlapping on lora_delta
  // must both fail up front without leaking references or corrupting the already-active adapter.
  EXPECT_THROW(generator->SetActiveAdapter(*adapters, "shift_to_3"), std::runtime_error);
  EXPECT_THROW(generator->SetActiveAdapter(*adapters, "both_params"), std::runtime_error);
  EXPECT_NO_THROW(adapters->UnloadAdapter("both_params"));

  const std::array<int32_t, 2> prompt{0, 2};
  generator->AppendTokens(prompt.data(), prompt.size());
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 3u);
  EXPECT_EQ(generator->GetSequenceData(0)[2], 3);

  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 4u);
  EXPECT_EQ(generator->GetSequenceData(0)[3], 3);

  generator.reset();
  EXPECT_NO_THROW(adapters->UnloadAdapter("shift_to_3"));
}

TEST(PipelineLoraTests, LoadsAdapterFromUtf8UnicodePathAndPreservesStageRunOptions) {
  std::random_device rd;
  std::filesystem::path temp_dir;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const uint64_t nonce = (static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
    auto candidate = std::filesystem::temp_directory_path() /
                     (std::filesystem::path(u8"ort_genai_lora_\u6D4B\u8BD5_\U0001F9EA_") +=
                      std::to_string(nonce));
    std::error_code ec;
    if (std::filesystem::create_directory(candidate, ec)) {
      temp_dir = std::move(candidate);
      break;
    }
  }
  ASSERT_FALSE(temp_dir.empty());
  const auto unicode_adapter = temp_dir / std::filesystem::path(u8"adapter_\u6D4B\u8BD5.onnx_adapter");
  struct ScopedCleanup {
    std::filesystem::path dir;
    ~ScopedCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{temp_dir};
  std::filesystem::copy_file(std::filesystem::path(kAdapterToken3Path), unicode_adapter);

  const auto u8_str = unicode_adapter.u8string();
  const std::string utf8_path(reinterpret_cast<const char*>(u8_str.data()), u8_str.size());

  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          {
            "iterator": {
              "run_options": {
                "terminate_session": "bad_value"
              }
            }
          }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(utf8_path.c_str(), "unicode_shift_to_3");

  // Invalid run_options on iterator (the second matching stage, after context acquires a reference)
  // must roll back context's acquired reference without partial commit while bad_gen is still alive.
  auto bad_params = OgaGeneratorParams::Create(*model);
  auto bad_gen = OgaGenerator::Create(*model, *bad_params);
  EXPECT_THROW(bad_gen->SetActiveAdapter(*adapters, "unicode_shift_to_3"), std::runtime_error);
  EXPECT_NO_THROW(adapters->UnloadAdapter("unicode_shift_to_3"));
  bad_gen.reset();

  auto valid_config = OgaConfig::Create(kPipelineLoraModelDir);
  valid_config->ClearProviders();
  auto valid_model = OgaModel::Create(*valid_config);
  auto valid_adapters = OgaAdapters::Create(*valid_model);
  valid_adapters->LoadAdapter(utf8_path.c_str(), "unicode_shift_to_3");
  EXPECT_EQ(RunTwoStepsAndGetLastToken(*valid_model, valid_adapters.get(), "unicode_shift_to_3"), 3);
}

TEST(PipelineLoraTests, PreservesRuntimeOptionsBeforeAndAfterSetActiveAdapter) {
#if ORT_API_VERSION < 25
  GTEST_SKIP() << "Run-level enable_profiling requires ONNX Runtime 1.25 or later.";
#else
  std::random_device rd;
  std::filesystem::path temp_dir;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const uint64_t nonce = (static_cast<uint64_t>(rd()) << 32) | static_cast<uint64_t>(rd());
    auto candidate = std::filesystem::temp_directory_path() /
                     ("ort_genai_lora_profile_" + std::to_string(nonce));
    std::error_code ec;
    if (std::filesystem::create_directory(candidate, ec)) {
      temp_dir = std::move(candidate);
      break;
    }
  }
  ASSERT_FALSE(temp_dir.empty());
  struct ScopedCleanup {
    std::filesystem::path dir;
    ~ScopedCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{temp_dir};

  const auto prefix_u8 = (temp_dir / "stage_run_profile").u8string();
  const std::string profile_prefix(reinterpret_cast<const char*>(prefix_u8.data()), prefix_u8.size());
  const auto count_adapted_stage_profiles = [&]() {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(temp_dir)) {
      const auto fname = entry.path().filename().string();
      if (entry.is_regular_file() && entry.path().extension() == ".json" &&
          (fname.rfind("stage_run_profile_context_", 0) == 0 ||
           fname.rfind("stage_run_profile_iterator_", 0) == 0)) {
        ++count;
      }
    }
    return count;
  };

  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  // Explicitly disable profiling on non-LoRA stages so profile files can only come from the adapted
  // context/iterator stages whose OrtRunOptions are rebuilt during SetActiveAdapter.
  config->Overlay(R"({
    "model": {
      "decoder": {
        "pipeline": [
          { "embeddings": { "run_options": { "enable_profiling": "0" } } },
          { "lm_head": { "run_options": { "enable_profiling": "0" } } }
        ]
      }
    }
  })");
  auto model = OgaModel::Create(*config);
  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 6);
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(*model, *params);

  // Setting a runtime option before SetActiveAdapter must forward to stage run_options and survive
  // staged OrtRunOptions replacement during adapter activation.
  generator->SetRuntimeOption("enable_profiling", profile_prefix.c_str());
  generator->SetActiveAdapter(*adapters, "shift_to_3");

  const std::array<int32_t, 2> prompt{0, 2};
  generator->AppendTokens(prompt.data(), prompt.size());
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 3u);
  EXPECT_EQ(generator->GetSequenceData(0)[2], 3);
  const size_t profiles_after_prefill = count_adapted_stage_profiles();
  EXPECT_GT(profiles_after_prefill, 0u);

  // Updating a runtime option after SetActiveAdapter must update stage run_options in place without
  // dropping the active adapter on decode.
  generator->SetRuntimeOption("enable_profiling", "0");
  generator->GenerateNextToken();
  ASSERT_EQ(generator->GetSequenceCount(0), 4u);
  EXPECT_EQ(generator->GetSequenceData(0)[3], 3);
  EXPECT_EQ(count_adapted_stage_profiles(), profiles_after_prefill);
#endif
}

TEST(PipelineLoraTests, RejectsRecreatedStageWhoseInputsDriftFromLoadedModelContract) {
  // Supply transformer_undefaulted.onnx (6 inputs) in memory under "transformer.onnx" while the
  // on-disk "transformer.onnx" declares 9 inputs. After iterator resets context (reset_session_idx=1),
  // recreating context from disk must fail closed rather than running with stale cached stage metadata.
  std::ifstream file(MODEL_PATH "pipeline-lora/transformer_undefaulted.onnx", std::ios::binary | std::ios::ate);
  ASSERT_TRUE(file.is_open());
  const auto size = static_cast<size_t>(file.tellg());
  std::vector<std::byte> undefaulted_bytes(size);
  file.seekg(0, std::ios::beg);
  file.read(reinterpret_cast<char*>(undefaulted_bytes.data()), static_cast<std::streamsize>(size));
  ASSERT_TRUE(file.good());

  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  config->AddModelData("transformer.onnx", undefaulted_bytes);
  auto model = OgaModel::Create(*config);
  config.reset();
  std::fill(undefaulted_bytes.begin(), undefaulted_bytes.end(), std::byte{0});

  auto adapters = OgaAdapters::Create(*model);
  adapters->LoadAdapter(kAdapterToken3Path, "shift_to_3");

  // First generator runs context from the initial session and unloads it during iterator decode.
  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_3"), 3);

  // Second generator triggers context recreation from disk, whose input list differs from load time.
  auto params = OgaGeneratorParams::Create(*model);
  params->SetSearchOption("max_length", 6);
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(*model, *params);
  generator->SetActiveAdapter(*adapters, "shift_to_3");
  const std::array<int32_t, 2> prompt{0, 2};
  EXPECT_THROW(
      {
        generator->AppendTokens(prompt.data(), prompt.size());
        generator->GenerateNextToken();
      },
      std::runtime_error);
}

TEST(PipelineLoraTests, ActivatesLoadedAdapterAfterSourceFileRemoved) {
  // Simulate post-load pathname unavailability (directory change, unlinked temp file, or sandbox
  // lockdown after OgaLoadAdapter): once LoadAdapter succeeds on a pipeline model, SetActiveAdapter
  // must not reopen the pathname on disk.
  const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path dir_a = std::filesystem::temp_directory_path() / ("ort_genai_lora_a_" + stamp);
  const std::filesystem::path original_cwd = std::filesystem::current_path();
  struct ScopedCleanup {
    std::filesystem::path cwd;
    std::filesystem::path a;
    ~ScopedCleanup() {
      std::error_code ec;
      std::filesystem::current_path(cwd, ec);
      std::filesystem::remove_all(a, ec);
    }
  } cleanup{original_cwd, dir_a};

  std::filesystem::create_directories(dir_a);
  const std::filesystem::path copied_adapter = dir_a / "rel_adapter.onnx_adapter";
  std::filesystem::copy_file(kAdapterToken3Path, copied_adapter, std::filesystem::copy_options::overwrite_existing);

  auto config = OgaConfig::Create(kPipelineLoraModelDir);
  config->ClearProviders();
  auto model = OgaModel::Create(*config);
  auto adapters = OgaAdapters::Create(*model);

  std::filesystem::current_path(dir_a);
  adapters->LoadAdapter("rel_adapter.onnx_adapter", "shift_to_3");
  std::filesystem::current_path(original_cwd);
#ifndef _WIN32
  ASSERT_TRUE(std::filesystem::remove(copied_adapter));
#endif
  ASSERT_FALSE(std::filesystem::exists("rel_adapter.onnx_adapter"));

  EXPECT_EQ(RunTwoStepsAndGetLastToken(*model, adapters.get(), "shift_to_3"), 3);
}

}  // namespace
