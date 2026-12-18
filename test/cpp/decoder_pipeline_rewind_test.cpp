// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// End-to-end tests for windowed decoder-pipeline generator RewindTo, SetLogits seeding,
// and pipeline-scoped run-failure recovery.

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ort_genai.h"
#include "windowed_kv_test_graphs.h"

namespace Generators::test {
namespace {

std::vector<int32_t> CollectGeneratedTokens(OgaGenerator& generator, size_t decode_steps) {
  std::vector<int32_t> generated;
  generated.reserve(decode_steps);
  for (size_t i = 0; i < decode_steps; ++i) {
    generator.GenerateNextToken();
    const size_t count = generator.GetSequenceCount(0);
    generated.push_back(generator.GetSequenceData(0)[count - 1]);
  }
  return generated;
}

}  // namespace

TEST(DecoderPipelineRewindTest, RewindToZeroAndPrefixPreservesExactKvStateAndGeneration) {
  ScopedPipelineModelDir model_dir;
  auto cfg = OgaConfig::Create(model_dir.path.string().c_str());
  auto model = OgaModel::Create(*cfg);

  // Reference fresh generator on [system_prefix=(2, 4), user_turn_2=(9, 11, 3)].
  const std::vector<int32_t> combined_prompt{2, 4, 9, 11, 3};
  auto ref_params = OgaGeneratorParams::Create(*model);
  auto ref_gen = OgaGenerator::Create(*model, *ref_params);
  ref_gen->AppendTokens(combined_prompt.data(), combined_prompt.size());
  const auto expected_turn2_tokens = CollectGeneratedTokens(*ref_gen, 4);

  // Turn 1 on reusable generator: [system_prefix=(2, 4), user_turn_1=6] (padded to 8: [2, 4, 6, 0, ...]).
  const std::vector<int32_t> turn1_prompt{2, 4, 6};
  auto params = OgaGeneratorParams::Create(*model);
  auto gen = OgaGenerator::Create(*model, *params);
  gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
  const auto turn1_tokens = CollectGeneratedTokens(*gen, 3);

  // Full RewindTo(0) reproduces Turn 1 identically.
  gen->RewindTo(0);
  gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
  EXPECT_EQ(CollectGeneratedTokens(*gen, 3), turn1_tokens);

  // Partial prefix RewindTo(2) followed directly by GenerateNextToken replays token[2]=6 via the
  // 1-token decode graph and reproduces Turn 1 identically.
  gen->RewindTo(2);
  EXPECT_EQ(CollectGeneratedTokens(*gen, 3), turn1_tokens);

  // Partial prefix RewindTo(2) retains system_prefix=(2, 4) in KV cache and appends user_turn_2=(9, 11, 3).
  gen->RewindTo(2);
  const std::vector<int32_t> user_turn2{9, 11, 3};
  gen->AppendTokens(user_turn2.data(), user_turn2.size());
  EXPECT_EQ(CollectGeneratedTokens(*gen, 4), expected_turn2_tokens);

  // Rewind to exact end of real prompt (index 3 of padded [2, 4, 6, PAD...]) succeeds for multi-turn
  // AppendTokens, rejects direct GenerateNextToken/GetLogits before mutating search state so a subsequent
  // AppendTokens still succeeds cleanly, and rewinding into a pad slot (index 4) throws cleanly.
  gen->RewindTo(0);
  gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
  gen->GenerateNextToken();
  gen->GenerateNextToken();
  EXPECT_THROW(gen->RewindTo(4), std::runtime_error);
  ASSERT_NO_THROW(gen->RewindTo(3));
  EXPECT_THROW(gen->GenerateNextToken(), std::runtime_error);
  EXPECT_THROW(gen->GetLogits(), std::runtime_error);
  EXPECT_EQ(gen->GetSequenceCount(0), 3U);

  gen->AppendTokens(user_turn2.data(), user_turn2.size());
  const std::vector<int32_t> full_chat{2, 4, 6, 9, 11, 3};
  auto chat_ref_gen = OgaGenerator::Create(*model, *ref_params);
  chat_ref_gen->AppendTokens(full_chat.data(), full_chat.size());
  EXPECT_EQ(CollectGeneratedTokens(*gen, 4), CollectGeneratedTokens(*chat_ref_gen, 4));

  // Multi-turn AppendTokens without an intervening RewindTo resets window_index_ cleanly after the
  // first prompt window and matches a single-turn generator over the concatenated unpadded conversation.
  gen->RewindTo(0);
  gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
  gen->GenerateNextToken();
  gen->AppendTokens(user_turn2.data(), user_turn2.size());
  const std::vector<int32_t> cont_chat{2, 4, 6, turn1_tokens[0], 9, 11, 3};
  auto cont_ref_gen = OgaGenerator::Create(*model, *ref_params);
  cont_ref_gen->AppendTokens(cont_chat.data(), cont_chat.size());
  EXPECT_EQ(CollectGeneratedTokens(*gen, 3), CollectGeneratedTokens(*cont_ref_gen, 3));

  // Preflight termination check before post-rewind replay mutates nothing, so clearing termination recovers.
  gen->RewindTo(0);
  gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
  gen->GenerateNextToken();
  gen->RewindTo(2);
  gen->SetRuntimeOption("terminate_session", "1");
  EXPECT_THROW(gen->GetLogits(), std::runtime_error);
  EXPECT_EQ(gen->GetSequenceCount(0), 2U);
  gen->SetRuntimeOption("terminate_session", "0");
  const std::vector<int32_t> prefix2{2, 4, 6};
  auto prefix2_ref = OgaGenerator::Create(*model, *ref_params);
  prefix2_ref->AppendTokens(prefix2.data(), prefix2.size());
  EXPECT_EQ(CollectGeneratedTokens(*gen, 2), CollectGeneratedTokens(*prefix2_ref, 2));

  // Leading/embedded token equal to pad_token_id is preserved as a real KV entry on flat AppendTokens,
  // caller-supplied trailing pad_token_id slots are inferred as padding, and opt-in
  // AppendTokenSequencesWithLengths preserves trailing tokens equal to pad_token_id (e.g. EOS == PAD).
  {
    const std::vector<int32_t> leading_bos_prompt{0, 2, 4};
    gen->RewindTo(0);
    gen->AppendTokens(leading_bos_prompt.data(), leading_bos_prompt.size());
    EXPECT_NO_THROW(gen->RewindTo(3));
    EXPECT_EQ(gen->GetSequenceCount(0), 3U);
    gen->RewindTo(0);
    gen->AppendTokens(leading_bos_prompt.data(), leading_bos_prompt.size());
    EXPECT_THROW(gen->RewindTo(4), std::runtime_error);

    const std::vector<int32_t> prepadded_prompt{2, 4, 0, 0, 0, 0, 0, 0};
    gen->RewindTo(0);
    gen->AppendTokens(prepadded_prompt.data(), prepadded_prompt.size());
    EXPECT_NO_THROW(gen->RewindTo(2));
    EXPECT_EQ(gen->GetSequenceCount(0), 2U);
    gen->RewindTo(0);
    gen->AppendTokens(prepadded_prompt.data(), prepadded_prompt.size());
    EXPECT_THROW(gen->RewindTo(3), std::runtime_error);

    const std::vector<int32_t> trailing_eos_as_pad{2, 4, 0};
    auto seqs = OgaSequences::Create();
    seqs->Append(trailing_eos_as_pad.data(), trailing_eos_as_pad.size());
    const size_t valid_len = trailing_eos_as_pad.size();
    gen->RewindTo(0);
    OgaCheckResult(OgaGenerator_AppendTokenSequencesWithLengths(gen.get(), seqs.get(), &valid_len, 1));
    EXPECT_NO_THROW(gen->RewindTo(3));
    EXPECT_EQ(gen->GetSequenceCount(0), 3U);
  }

  // GetLogits on an unseeded fresh generator is rejected before running inference.
  auto empty_gen = OgaGenerator::Create(*model, *ref_params);
  EXPECT_THROW(empty_gen->GetLogits(), std::runtime_error);

  // Mid-replay stage exception (after search_->AppendTokens has already mutated on replay) marks the
  // rewind-eligible pipeline unusable until RewindTo(0) resets it cleanly.
  {
    ScopedPipelineModelDir broken_iter_dir;
    broken_iter_dir.WriteBytes("iterator_0.onnx", kPipelineContext8Onnx, sizeof(kPipelineContext8Onnx));
    auto broken_model = OgaModel::Create(broken_iter_dir.path.string().c_str());
    auto broken_params = OgaGeneratorParams::Create(*broken_model);
    auto broken_gen = OgaGenerator::Create(*broken_model, *broken_params);
    broken_gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
    broken_gen->RewindTo(2);
    EXPECT_THROW(broken_gen->GenerateNextToken(), std::runtime_error);
    EXPECT_THROW(broken_gen->GenerateNextToken(), std::runtime_error);
    EXPECT_THROW(broken_gen->GetLogits(), std::runtime_error);
    EXPECT_THROW(broken_gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size()), std::runtime_error);
    EXPECT_THROW(broken_gen->RewindTo(1), std::runtime_error);
    EXPECT_NO_THROW(broken_gen->RewindTo(0));
    EXPECT_NO_THROW(broken_gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size()));
  }

  // Non-shared KV caches and ConvKeyValueCache pipelines are rejected upfront by SupportsRewind().
  auto non_shared_params = OgaGeneratorParams::Create(*model);
  non_shared_params->SetSearchOptionBool("past_present_share_buffer", false);
  auto non_shared_gen = OgaGenerator::Create(*model, *non_shared_params);
  EXPECT_THROW(non_shared_gen->RewindTo(0), std::runtime_error);

  auto conv_cfg = OgaConfig::Create(model_dir.path.string().c_str());
  conv_cfg->Overlay(R"({"model": {"decoder": {"layer_types": ["full_attention"]}}})");
  auto conv_model = OgaModel::Create(*conv_cfg);
  auto conv_params = OgaGeneratorParams::Create(*conv_model);
  auto conv_gen = OgaGenerator::Create(*conv_model, *conv_params);
  EXPECT_THROW(conv_gen->RewindTo(0), std::runtime_error);

  // Prompt-only stage output forwarded via output_names_forwarder and consumed on decode without an
  // earlier decode-stage producer is rejected upfront by SupportsRewind() before mutating search state.
  {
    ScopedPipelineModelDir fwd_dir;
    std::string patched_lm_head(reinterpret_cast<const char*>(kPipelineLmHeadOnnx), sizeof(kPipelineLmHeadOnnx));
    for (size_t pos = 0; (pos = patched_lm_head.find("out_hidden_states", pos)) != std::string::npos;) {
      patched_lm_head.replace(pos, 3, "fwd");
      pos += 17;
    }
    fwd_dir.WriteBytes("lm_head.onnx", patched_lm_head.data(), patched_lm_head.size());
    const std::string fwd_cfg_str = R"({
      "model": {
        "bos_token_id": 1,
        "context_length": 32,
        "eos_token_id": 15,
        "pad_token_id": 0,
        "type": "decoder-pipeline",
        "vocab_size": 16,
        "decoder": {
          "head_size": 4,
          "hidden_size": 4,
          "num_attention_heads": 1,
          "num_hidden_layers": 1,
          "num_key_value_heads": 1,
          "session_options": {"provider_options": []},
          "inputs": {
            "input_ids": "input_ids",
            "past_key_names": "past_key_values.%d.key",
            "past_value_names": "past_key_values.%d.value",
            "past_sequence_length": "past_seq_len",
            "total_sequence_length": "total_seq_len"
          },
          "outputs": {
            "logits": "logits",
            "present_key_names": "present.%d.key",
            "present_value_names": "present.%d.value"
          },
          "sliding_window": {
            "window_size": 8,
            "pad_value": 0,
            "alignment": "left",
            "slide_key_value_cache": false,
            "slide_inputs": true
          },
          "pipeline": [{
            "embeddings": {
              "filename": "model.onnx",
              "inputs": ["input_ids"],
              "outputs": ["hidden_states", "last_valid_token_mask"],
              "session_options": {"provider_options": []}
            },
            "context_0": {
              "filename": "context_0.onnx",
              "inputs": ["hidden_states", "last_valid_token_mask", "past_seq_len", "total_seq_len", "past_key_values.0.key", "past_key_values.0.value"],
              "outputs": ["out_hidden_states", "present.0.key", "present.0.value"],
              "output_names_forwarder": {"out_hidden_states": "fwd_hidden_states"},
              "run_on_token_gen": false
            },
            "lm_head": {
              "filename": "lm_head.onnx",
              "inputs": ["fwd_hidden_states"],
              "outputs": ["logits"],
              "is_lm_head": true,
              "session_options": {"provider_options": []}
            }
          }]
        }
      },
      "search": {"do_sample": false, "max_length": 32, "num_beams": 1, "past_present_share_buffer": true}
    })";
    fwd_dir.WriteBytes("genai_config.json", fwd_cfg_str.data(), fwd_cfg_str.size());
    auto fwd_model = OgaModel::Create(fwd_dir.path.string().c_str());
    auto fwd_params = OgaGeneratorParams::Create(*fwd_model);
    auto fwd_gen = OgaGenerator::Create(*fwd_model, *fwd_params);
    fwd_gen->AppendTokens(turn1_prompt.data(), turn1_prompt.size());
    EXPECT_THROW(fwd_gen->RewindTo(2), std::runtime_error);
    EXPECT_EQ(fwd_gen->GetSequenceCount(0), 8U);
  }
}

TEST(DecoderPipelineRewindTest, SetLogitsAndOrdinaryDecoderTerminateRecovery) {
  ScopedPipelineModelDir ref_dir;
  auto ref_model = OgaModel::Create(ref_dir.path.string().c_str());
  auto ref_params = OgaGeneratorParams::Create(*ref_model);

  // 1. SetLogits on fresh and RewindTo(0) generators with window_size > 1 enters decode cleanly.
  std::vector<float> forced_logits(16, -100.0f);
  forced_logits[9] = 10.0f;
  const std::vector<int64_t> logits_shape{1, 16};
  const std::vector<int32_t> single_tok_prompt{9};
  auto single_ref_gen = OgaGenerator::Create(*ref_model, *ref_params);
  single_ref_gen->AppendTokens(single_tok_prompt.data(), single_tok_prompt.size());
  const auto expected_from_tok9 = CollectGeneratedTokens(*single_ref_gen, 3);

  auto set_logits_gen = OgaGenerator::Create(*ref_model, *ref_params);
  set_logits_gen->SetLogits(*OgaTensor::Create(forced_logits.data(), logits_shape));
  set_logits_gen->GenerateNextToken();
  EXPECT_EQ(CollectGeneratedTokens(*set_logits_gen, 2),
            (std::vector<int32_t>{expected_from_tok9[0], expected_from_tok9[1]}));
  ASSERT_NO_THROW(set_logits_gen->RewindTo(1));
  EXPECT_EQ(CollectGeneratedTokens(*set_logits_gen, 2),
            (std::vector<int32_t>{expected_from_tok9[1], expected_from_tok9[2]}));
  ASSERT_NO_THROW(set_logits_gen->RewindTo(0));
  ASSERT_NO_THROW(set_logits_gen->SetLogits(*OgaTensor::Create(forced_logits.data(), logits_shape)));
  set_logits_gen->GenerateNextToken();
  EXPECT_EQ(CollectGeneratedTokens(*set_logits_gen, 2),
            (std::vector<int32_t>{expected_from_tok9[0], expected_from_tok9[1]}));

  // 2. Partial sliding_window + object-style pipeline stage overlay (matching prefill_N.config.json)
  //    preserves slide_key_value_cache=false and pad_value while replacing stage filename/inputs,
  //    and with window_size == 1, SetLogits seeding token 0 (== pad_token_id) stays on decode.
  auto win1_cfg = OgaConfig::Create(ref_dir.path.string().c_str());
  win1_cfg->Overlay(R"({
    "model": {
      "decoder": {
        "sliding_window": {"window_size": 1, "alignment": "left"},
        "pipeline": {
          "context_0": {
            "filename": "iterator_0.onnx",
            "inputs": [
              "hidden_states",
              "past_key_values.0.key",
              "past_key_values.0.value",
              "past_seq_len",
              "total_seq_len"
            ]
          }
        }
      }
    }
  })");
  auto win1_model = OgaModel::Create(*win1_cfg);
  auto win1_params = OgaGeneratorParams::Create(*win1_model);
  std::vector<float> forced_pad_id_logits(16, -100.0f);
  forced_pad_id_logits[0] = 10.0f;

  auto win1_gen = OgaGenerator::Create(*win1_model, *win1_params);
  win1_gen->SetLogits(*OgaTensor::Create(forced_pad_id_logits.data(), logits_shape));
  win1_gen->GenerateNextToken();
  ASSERT_NO_THROW(win1_gen->GenerateNextToken());
  EXPECT_NO_THROW(win1_gen->RewindTo(1));

  win1_gen->RewindTo(0);
  const std::vector<int32_t> multi_chunk_prompt{2, 4, 6};
  win1_gen->AppendTokens(multi_chunk_prompt.data(), multi_chunk_prompt.size());
  auto full_ref_gen = OgaGenerator::Create(*ref_model, *ref_params);
  full_ref_gen->AppendTokens(multi_chunk_prompt.data(), multi_chunk_prompt.size());
  EXPECT_EQ(CollectGeneratedTokens(*win1_gen, 3), CollectGeneratedTokens(*full_ref_gen, 3));

  // 3. Ordinary non-pipeline DecoderOnly models interrupted inside ComputeLogits by decoder.run_options
  //    terminate_session="1" are NOT poisoned by pipeline run_failed_ state once terminate_session is cleared.
  auto decoder_cfg = OgaConfig::Create(MODEL_PATH "engine/dummy-decoder");
  decoder_cfg->Overlay(R"({"model":{"type":"llama","decoder":{"run_options":{"terminate_session":"1"}}}})");
  auto decoder_model = OgaModel::Create(*decoder_cfg);
  auto decoder_params = OgaGeneratorParams::Create(*decoder_model);
  decoder_params->SetSearchOption("max_length", 16);
  auto decoder_gen = OgaGenerator::Create(*decoder_model, *decoder_params);
  const std::vector<int32_t> decoder_prompt{1, 2, 3};
  EXPECT_THROW(decoder_gen->AppendTokens(decoder_prompt.data(), decoder_prompt.size()), std::runtime_error);
  EXPECT_TRUE(decoder_gen->IsSessionTerminated());
  decoder_gen->SetRuntimeOption("terminate_session", "0");
  EXPECT_FALSE(decoder_gen->IsSessionTerminated());
  std::vector<float> decoder_logits(32, -100.0f);
  decoder_logits[5] = 10.0f;
  const std::vector<int64_t> decoder_logits_shape{1, 32};
  ASSERT_NO_THROW(decoder_gen->SetLogits(*OgaTensor::Create(decoder_logits.data(), decoder_logits_shape)));
  ASSERT_NO_THROW(decoder_gen->GenerateNextToken());
  ASSERT_NO_THROW(decoder_gen->RewindTo(0));
  // 4. First-chunk AppendTokens failure inside context_0 on a rewind-eligible pipeline (where
  //    search logits were never allocated) blocks public SetLogits and RewindTo(current_length)
  //    until RewindTo(0), after which 1-token SetLogits + decode via iterator_0 recovers cleanly.
  auto fail_cfg = OgaConfig::Create(ref_dir.path.string().c_str());
  fail_cfg->Overlay(
      R"({"model":{"decoder":{"pipeline":{"context_0":{"run_options":{"terminate_session":"1"}}}}}})");
  auto fail_model = OgaModel::Create(*fail_cfg);
  auto fail_params = OgaGeneratorParams::Create(*fail_model);
  auto oga_gen = OgaGenerator::Create(*fail_model, *fail_params);
  const std::vector<int32_t> prompt{2, 4, 6};
  EXPECT_THROW(oga_gen->AppendTokens(prompt.data(), prompt.size()), std::runtime_error);
  ASSERT_EQ(oga_gen->GetSequenceCount(0), 8U);

  EXPECT_THROW(oga_gen->SetLogits(*OgaTensor::Create(forced_logits.data(), logits_shape)),
               std::runtime_error);
  EXPECT_THROW(oga_gen->RewindTo(oga_gen->GetSequenceCount(0)), std::runtime_error);

  ASSERT_NO_THROW(oga_gen->RewindTo(0));
  ASSERT_NO_THROW(oga_gen->SetLogits(*OgaTensor::Create(forced_logits.data(), logits_shape)));
  ASSERT_NO_THROW(oga_gen->GenerateNextToken());
}

}  // namespace Generators::test
