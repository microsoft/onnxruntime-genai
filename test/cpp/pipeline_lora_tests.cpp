// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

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

}  // namespace
