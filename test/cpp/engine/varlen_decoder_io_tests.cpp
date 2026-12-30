// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "engine/decoders/varlen_decoder_io.h"
#include "engine/model_executor.h"
#include "engine/paged_key_value_cache.h"
#include "engine/scheduled_requests.h"
#include "engine/scheduler.h"
#include "engine/step_plan.h"
#include "engine_test_doubles.h"
#include "engine_test_helpers.h"
#include "models/cpu_engram.h"
#include "models/io/rotary_position_history.h"
#include "models/utils.h"

namespace Generators {
namespace test {
namespace {

TEST(RotaryPositionHistoryTest, RetainsPromptCoordinatesAndForecastsGeneratedTokens) {
  RotaryPositionHistory history{1, 8};
  const std::array<int64_t, 9> prompt{0, 1, 1, 0, 2, 2, 0, 1, 4};
  history.Update(prompt, 0, 3);
  const auto values = history.Values();
  EXPECT_EQ(values[1], 1);
  EXPECT_EQ(values[8 + 1], 2);
  EXPECT_EQ(values[16 + 2], 4);
  for (size_t plane = 0; plane < 3; ++plane) {
    for (size_t token = 3; token < 8; ++token)
      EXPECT_EQ(values[plane * 8 + token], static_cast<int64_t>(token + 2));
  }
  const std::array<int64_t, 3> decode{5, 5, 5};
  history.Update(decode, 3, 1);
  EXPECT_EQ(values[16 + 2], 4);
  EXPECT_EQ(values[8 + 4], 6);
  history.Forecast(2);
  EXPECT_EQ(values[2], 3);
  EXPECT_EQ(values[8 + 2], 3);
  EXPECT_EQ(values[16 + 2], 3);
  history.Forecast(0);
  for (size_t plane = 0; plane < 3; ++plane)
    EXPECT_EQ(values[plane * 8 + 7], 7);
}

TEST(RotaryPositionHistoryTest, ExpandsEachPromptRowAcrossItsBeams) {
  RotaryPositionHistory history{4, 4};
  const std::array<int64_t, 12> prompt{0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6};
  history.Update(prompt, 0, 2, 2);
  for (size_t plane = 0; plane < 3; ++plane) {
    EXPECT_EQ(history.Values()[(plane * 4 + 0) * 4 + 1], prompt[plane * 4 + 1]);
    EXPECT_EQ(history.Values()[(plane * 4 + 1) * 4 + 1], prompt[plane * 4 + 1]);
    EXPECT_EQ(history.Values()[(plane * 4 + 2) * 4 + 1], prompt[plane * 4 + 3]);
    EXPECT_EQ(history.Values()[(plane * 4 + 3) * 4 + 1], prompt[plane * 4 + 3]);
  }
}

TEST(RotaryPositionHistoryTest, MtpCopiesBothRowsAndFutureCoordinatesWithoutAliasing) {
  RotaryPositionHistory main{2, 8};
  RotaryPositionHistory head{2, 6};
  const std::array<int64_t, 12> prompt{0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6};
  main.Update(prompt, 0, 2);
  head.CopyFrom(main.Values(), 8);
  for (size_t row = 0; row < 6; ++row)
    for (size_t token = 0; token < 6; ++token)
      EXPECT_EQ(head.Values()[row * 6 + token], main.Values()[row * 8 + token]);
  const auto old = head.Values()[0];
  main.Values()[0] = 42;
  EXPECT_EQ(head.Values()[0], old);
}

TEST(RotaryPositionHistoryTest, RejectsMalformedOrOutOfCapacityCoordinates) {
  EXPECT_THROW((RotaryPositionHistory{0, 4}), std::runtime_error);
  RotaryPositionHistory history{1, 4};
  EXPECT_THROW(history.Update(std::array<int64_t, 3>{0, 0, 0}, 4, 1), std::runtime_error);
  EXPECT_THROW(history.Update(std::array<int64_t, 3>{0, -1, 0}, 0, 1), std::runtime_error);
  EXPECT_THROW(history.Update(std::array<int64_t, 3>{0, 0, 0}, 0, 1, 2), std::runtime_error);
  EXPECT_THROW(history.CopyFrom(std::array<int64_t, 3>{0, 0, 0}, 1), std::runtime_error);
  EXPECT_THROW(history.Forecast(5), std::runtime_error);
}

TEST(RotaryPositionHistoryTest, PadsUnusedForecastRowsWithinTheRotaryTable) {
  RotaryPositionHistory history{1, 8, 7};
  history.Update(std::array<int64_t, 3>{4, 5, 6}, 0, 1);
  for (size_t plane = 0; plane < 3; ++plane)
    for (size_t token = 1; token < 8; ++token)
      EXPECT_EQ(history.Values()[plane * 8 + token], 7);
  EXPECT_THROW(history.Update(std::array<int64_t, 3>{8, 8, 8}, 1, 1), std::runtime_error);
}

TEST(VarlenDecoderIOTest, PackedHybridPositionIdsAcceptTokenVectorOrMropeMatrix) {
  EXPECT_NO_THROW(ValidatePackedPositionIdsInput(
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
      std::array<int64_t, 1>{-1},
      std::array<const char*, 1>{"num_tokens"}));
  EXPECT_NO_THROW(ValidatePackedPositionIdsInput(
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
      std::array<int64_t, 2>{3, -1},
      std::array<const char*, 2>{nullptr, "num_tokens"}));
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                   std::array<int64_t, 1>{-1},
                   std::array<const char*, 1>{"batch_size"}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                   std::array<int64_t, 2>{2, -1}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                   std::array<int64_t, 2>{3, 1}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                   std::array<int64_t, 1>{-1}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                   std::array<int64_t, 1>{1}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedPositionIdsInput(
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                   std::array<int64_t, 1>{0}),
               std::runtime_error);
}

TEST(VarlenDecoderIOTest, PackedHiddenStatesUseExportedInputWidth) {
  EXPECT_NO_THROW(ValidatePackedHiddenStatesInputShape(
      std::array<int64_t, 2>{3, 10240}, 3,
      std::array<int64_t, 2>{-1, 10240}));
  EXPECT_THROW(ValidatePackedHiddenStatesInputShape(
                   std::array<int64_t, 2>{3, 2560}, 3,
                   std::array<int64_t, 2>{-1, 10240}),
               std::runtime_error);
  EXPECT_THROW(ValidatePackedHiddenStatesInputShape(
                   std::array<int64_t, 2>{2, 10240}, 3,
                   std::array<int64_t, 2>{-1, 10240}),
               std::runtime_error);
}

TEST(VarlenDecoderIOTest, PacksThreePlanePositionsInScheduledRequestOrder) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  auto cache = std::shared_ptr<CacheManager>{CacheManager::Create(model)};
  auto engine = MakeDoublesEngine(model, 2, EosToken(*model)).engine;
  auto first = CreateRequestWithPrompt(engine, std::array<int32_t, 7>{2, 3, 4, 5, 6, 7, 8});
  auto second = CreateRequestWithPrompt(engine, std::array<int32_t, 5>{9, 8, 7, 6, 5});
  for (const auto& request : {first, second}) {
    request->Schedule();
    RequestStepPlan prefix;
    prefix.request = request;
    prefix.request_id = request.get();
    prefix.sequence_length_before = request->CurrentSequenceLength();
    prefix.unprocessed_token_count = request == first ? 5 : 1;
    prefix.target_cache_slots = prefix.unprocessed_token_count;
    PrepareRequestStep(model, prefix);
    request->CommitStep(prefix, {});
  }
  for (bool reversed : {true, false}) {
    StepPlan plan;
    const std::array<std::shared_ptr<Request>, 2> order =
        reversed ? std::array{second, first} : std::array{first, second};
    for (const auto& request : order) {
      RequestStepPlan entry;
      entry.request = request;
      entry.request_id = request.get();
      entry.sequence_length_before = request->CurrentSequenceLength();
      entry.unprocessed_token_count = request == first ? 2 : 3;
      entry.packed_token_offset = plan.token_count;
      entry.logits_row_index = plan.token_count + entry.unprocessed_token_count - 1;
      entry.target_cache_slots = request->ProcessedSequenceLength() + entry.unprocessed_token_count;
      plan.token_count += entry.unprocessed_token_count;
      plan.requests.push_back(entry);
    }
    ScheduledRequests scheduled{plan, model, nullptr, nullptr};
    ExecutionContext context{&plan};
    VarlenDecoderIO io{model, scheduled, cache, &context, nullptr, 3};
    const auto position = std::find_if(io.input_names_.begin(), io.input_names_.end(), [&](const char* name) {
      return model->config_->model.decoder.inputs.position_ids == name;
    });
    ASSERT_NE(position, io.input_names_.end());
    auto& tensor = *io.inputs_[position - io.input_names_.begin()];
    EXPECT_EQ(tensor.GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{3, 5}));
    const std::array<int64_t, 5> expected = reversed ? std::array<int64_t, 5>{1, 2, 3, 5, 6}
                                                     : std::array<int64_t, 5>{5, 6, 1, 2, 3};
    const auto* data = tensor.GetTensorData<int64_t>();
    for (size_t plane = 0; plane < 3; ++plane) {
      EXPECT_TRUE(std::equal(expected.begin(), expected.end(), data + plane * expected.size()));
    }
  }
}

TEST(VarlenDecoderIOTest, RotaryHistoryBoundsMediaCoordinatesAndOverwritesUnusedCaptureRows) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  auto session = model->CreateSession(GetOrtEnv(), "../synthetic-rotary-history/positions.onnx",
                                      model->session_options_.get());
  model->session_info_.Add(*session);
  model->config_->model.decoder.inputs.rotary_position_ids = "rotary_position_ids";
  model->config_->model.context_length = 32;
  auto cache = std::shared_ptr<CacheManager>{CacheManager::Create(model)};
  auto engine = MakeDoublesEngine(model, 2, EosToken(*model)).engine;
  auto first = std::make_shared<MediaItem>();
  first->grid = {1, 4, 6};
  first->positions = {{0, 0, 0}, 3, 3};
  first->rows = 6;
  auto second = std::make_shared<MediaItem>();
  second->grid = {1, 4, 4};
  second->positions = {{0, 0, 0}, 2, 2};
  second->rows = 4;
  const std::array<MediaSpan, 2> media{{{1, first}, {8, second}}};
  const std::array<std::array<int64_t, 11>, 3> expected{{
      {0, 1, 1, 1, 1, 1, 1, 4, 5, 5, 5},
      {0, 1, 1, 1, 2, 2, 2, 4, 5, 5, 6},
      {0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 5},
  }};
  for (const bool persistent : {false, true}) {
    auto buffers = persistent ? std::make_unique<VarlenGraphBuffers>(*model, 0, 3) : nullptr;
    for (const size_t past : {8u, 0u}) {
      auto request = CreateRequestWithPrompt(engine, std::array<int32_t, 13>{2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4});
      request->ReserveMedia(2);
      request->AppendMedia(media);
      if (past != 0) {
        request->StagePrefixAdoption(past);
        request->CommitPrefixAdoption();
      }
      StepPlan plan;
      RequestStepPlan entry;
      entry.request = request;
      entry.request_id = request.get();
      entry.sequence_length_before = request->CurrentSequenceLength();
      entry.unprocessed_token_count = 3;
      entry.target_cache_slots = past + 3;
      entry.logits_row_index = 2;
      plan.token_count = 3;
      plan.requests.push_back(entry);
      ScheduledRequests scheduled{plan, model, nullptr, nullptr};
      ExecutionContext context{&plan};
      context.block_table_columns = 4;
      VarlenDecoderIO io{model, scheduled, cache, &context, buffers.get()};
      const auto input = std::find_if(io.input_names_.begin(), io.input_names_.end(),
                                      [](const char* name) { return std::string_view{name} == "rotary_position_ids"; });
      ASSERT_NE(input, io.input_names_.end());
      const auto& tensor = *io.inputs_[input - io.input_names_.begin()];
      EXPECT_EQ(tensor.GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{3, 1, 32}));
      const auto* values = tensor.GetTensorData<int64_t>();
      for (size_t plane = 0; plane < 3; ++plane)
        for (size_t row = 0; row < 32; ++row)
          EXPECT_EQ(values[plane * 32 + row], row < past + 3 ? expected[plane][row] : static_cast<int64_t>(row));
      request->Close();
    }
  }
}

TEST(VarlenDecoderIOTest, EagerMetadataUsesExactStepBounds) {
  StepPlan plan;
  RequestStepPlan first;
  first.unprocessed_token_count = 3;
  first.target_cache_slots = 259;
  RequestStepPlan second;
  second.unprocessed_token_count = 1;
  second.target_cache_slots = 513;
  plan.requests = {first, second};

  const auto metadata = GetAttentionMetadataForPlan(plan);

  EXPECT_EQ(metadata.max_query_len_bound, 3);
  EXPECT_EQ(metadata.max_kv_len_bound, 513);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 513);
}

TEST(VarlenDecoderIOTest, MinimumGraphBucketHasOnlyTrivialLowerBound) {
  const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/8, /*block_size=*/128);

  EXPECT_EQ(metadata.max_query_len_bound, 1);
  EXPECT_EQ(metadata.max_kv_len_bound, 1024);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 1);
}

TEST(VarlenDecoderIOTest, PowerOfTwoGraphBucketUsesPrecedingBoundary) {
  const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/16, /*block_size=*/128);

  EXPECT_EQ(metadata.max_kv_len_bound, 2048);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 1025);
}

TEST(VarlenDecoderIOTest, TruncatedFinalGraphBucketUsesPrecedingPowerOfTwoBoundary) {
  const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/100, /*block_size=*/128);

  EXPECT_EQ(metadata.max_kv_len_bound, 12800);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 8193);
}

TEST(VarlenDecoderIOTest, FirstTruncatedGraphBucketUsesMinimumBoundary) {
  const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/9, /*block_size=*/256);

  EXPECT_EQ(metadata.max_kv_len_bound, 2304);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 2049);
}

TEST(VarlenDecoderIOTest, GraphCapacityBelowMinimumBucketHasTrivialLowerBound) {
  const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/4, /*block_size=*/256);

  EXPECT_EQ(metadata.max_kv_len_bound, 1024);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 1);
}

TEST(VarlenDecoderIOTest, GraphBucketingAndMetadataBoundsStayConsistent) {
  constexpr size_t block_size = 256;
  constexpr size_t max_columns = 100;
  for (size_t blocks = 1; blocks <= max_columns; ++blocks) {
    const size_t columns = GetGraphBlockTableColumns(blocks, max_columns);
    const auto metadata = GetAttentionMetadataForGraph(/*max_query_len=*/1, columns, block_size);
    const size_t minimum_tokens_for_blocks = (blocks - 1) * block_size + 1;

    EXPECT_GE(static_cast<size_t>(metadata.max_kv_len_bound), minimum_tokens_for_blocks);
    EXPECT_LE(static_cast<size_t>(metadata.max_kv_len_lower_bound), minimum_tokens_for_blocks);
  }
}

TEST(VarlenDecoderIOTest, GraphStepFallsBackWhenReservationExceedsLiveKvLength) {
  StepPlan plan;
  RequestStepPlan request;
  request.unprocessed_token_count = 1;
  request.target_cache_slots = 513;
  plan.requests = {request};

  const auto metadata =
      GetAttentionMetadataForGraphStep(plan, /*block_table_columns=*/16, /*block_size=*/128);

  EXPECT_EQ(metadata.max_query_len_bound, 1);
  EXPECT_EQ(metadata.max_kv_len_bound, 2048);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 1);
}

TEST(VarlenDecoderIOTest, GraphStepFallsBackForMixedKvLengthsBelowTheBucketBoundary) {
  const AttentionMetadataValues exact_metadata{
      /*max_query_len_bound=*/4,
      /*max_kv_len_bound=*/1800,
      /*max_kv_len_lower_bound=*/700};

  const auto metadata = GetAttentionMetadataForGraphStep(
      exact_metadata, /*block_table_columns=*/16, /*block_size=*/128);

  EXPECT_EQ(metadata.max_query_len_bound, 4);
  EXPECT_EQ(metadata.max_kv_len_bound, 2048);
  EXPECT_EQ(metadata.max_kv_len_lower_bound, 1);
}

TEST(VarlenDecoderIOTest, GraphStepRejectsInsufficientUpperBounds) {
  StepPlan plan;
  RequestStepPlan request;
  request.unprocessed_token_count = 2;
  request.target_cache_slots = 2049;
  plan.requests = {request};

  EXPECT_THROW(
      GetAttentionMetadataForGraphStep(plan, /*block_table_columns=*/16, /*block_size=*/128),
      std::runtime_error);
}

TEST(VarlenDecoderIOTest, GraphBucketCarriesTheVerifiedBlockQueryLength) {
  const auto metadata =
      GetAttentionMetadataForGraph(/*max_query_len=*/8, /*block_table_columns=*/8, /*block_size=*/128);

  EXPECT_EQ(metadata.max_query_len_bound, 8);
  EXPECT_EQ(metadata.max_kv_len_bound, 1024);
}

TEST(VarlenDecoderIOTest, GraphStepTakesItsQueryBoundFromTheStep) {
  StepPlan plan;
  RequestStepPlan first;
  first.unprocessed_token_count = 4;
  first.target_cache_slots = 600;
  RequestStepPlan second;
  second.unprocessed_token_count = 4;
  second.target_cache_slots = 700;
  plan.requests = {first, second};

  const auto metadata =
      GetAttentionMetadataForGraphStep(plan, /*block_table_columns=*/16, /*block_size=*/128);

  EXPECT_EQ(metadata.max_query_len_bound, 4);
  EXPECT_EQ(metadata.max_kv_len_bound, 2048);
}

TEST(VarlenDecoderIOTest, SharedTreeStepsHaveOneQueryBoundAndOneGraph) {
  StepPlan plan;
  RequestStepPlan first;
  first.unprocessed_token_count = 5;
  first.target_cache_slots = 600;
  RequestStepPlan second;
  second.unprocessed_token_count = 3;
  second.target_cache_slots = 700;
  plan.requests = {first, second};
  plan.token_count = plan.shared_rows = 8;
  plan.max_shared_rows_per_request = 7;

  const auto metadata =
      GetAttentionMetadataForGraphStep(plan, /*block_table_columns=*/16, /*block_size=*/128);

  // Another step of this graph may give one request seven of the eight rows.
  EXPECT_EQ(metadata.max_query_len_bound, 7);
  const auto shared = DecodeGraphKey(2, 7, 16, 0, 0, nullptr, false, 0, /*shared_rows=*/8);
  EXPECT_NE(shared, DecodeGraphKey(2, 7, 16, 0));
  EXPECT_NE(shared, DecodeGraphKey(2, 7, 16, 0, 0, nullptr, false, 0, /*shared_rows=*/14));
}

TEST(GraphAnnotationIdsTest, AnExhaustedBudgetReleasesTheGraphThatIdledLongest) {
  GraphAnnotationIds ids;
  std::vector<int> released;
  const auto release = [&](int id) {
    released.push_back(id);
    return true;
  };
  std::vector<int> assigned;
  for (size_t shape = 1; shape <= GraphAnnotationIds::kMaxCapturedShapes; ++shape) {
    assigned.push_back(ids.GetOrReplace({shape}, release)->id);
  }
  // Every graph ran a moment ago: replacing one would only move the capture to another shape.
  EXPECT_EQ(ids.GetOrReplace({1000}, release), nullptr);
  for (uint64_t use = 0; use < GraphAnnotationIds::kMinIdleUses; ++use) ids.GetOrReplace({1}, release);
  EXPECT_TRUE(released.empty());
  // A session that cannot drop graphs keeps all of them.
  EXPECT_EQ(ids.GetOrReplace({1000}, [](int) { return false; }), nullptr);
  EXPECT_EQ(ids.size(), GraphAnnotationIds::kMaxCapturedShapes);
  ASSERT_NE(ids.GetOrReplace({1000}, release), nullptr);
  EXPECT_EQ(released, (std::vector<int>{assigned[1]}));
  EXPECT_EQ(ids.GetOrReplace({1}, release)->id, assigned[0]);
  EXPECT_EQ(ids.size(), GraphAnnotationIds::kMaxCapturedShapes);
}

TEST(VarlenDecoderIOTest, SelectsOnlyConsumedLogitsRowsInRequestOrder) {
  StepPlan plan;
  RequestStepPlan verified;
  verified.packed_token_offset = 0;
  verified.logits_row_index = 3;
  verified.draft_token_count = 3;
  RequestStepPlan decode;
  decode.packed_token_offset = 4;
  decode.logits_row_index = 4;
  RequestStepPlan prefill;
  prefill.packed_token_offset = 5;
  prefill.logits_row_index = 14;
  plan.requests = {verified, decode, prefill};
  plan.token_count = 15;

  EXPECT_EQ(GetSelectedLogitsIndices(plan),
            (std::vector<size_t>{0, 1, 2, 3, 4, 14}));
}

TEST(VarlenDecoderIOTest, RejectsVerificationRowsOutsideTheRequestRange) {
  StepPlan plan;
  RequestStepPlan invalid;
  invalid.packed_token_offset = 4;
  invalid.logits_row_index = 5;
  invalid.draft_token_count = 2;
  plan.requests = {invalid};
  plan.token_count = 6;

  EXPECT_THROW(GetSelectedLogitsIndices(plan), std::runtime_error);
}

TEST(VarlenDecoderIOTest, RejectsSelectedRowsPastThePackedStep) {
  StepPlan plan;
  RequestStepPlan invalid;
  invalid.packed_token_offset = 0;
  invalid.logits_row_index = 2;
  plan.requests = {invalid};
  plan.token_count = 2;

  EXPECT_THROW(GetSelectedLogitsIndices(plan), std::runtime_error);
}

TEST(VarlenDecoderIOTest, SelectedLogitsModelGetsAPersistentIndicesBuffer) {
  auto selected = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedSelectedLogitsModel());
  auto per_token = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  ASSERT_TRUE(selected);
  ASSERT_TRUE(per_token);

  EXPECT_TRUE(DecoderLogitsArePerToken(*selected));
  EXPECT_TRUE(DecoderLogitsAreSelected(*selected));
  EXPECT_FALSE(DecoderLogitsAreSelected(*per_token));

  VarlenGraphBuffers selected_buffers{*selected, PackedPositionIdPlanes(*selected), kMaxDraftTokensPerStep + 1};
  VarlenGraphBuffers per_token_buffers{*per_token, PackedPositionIdPlanes(*per_token), kMaxDraftTokensPerStep + 1};
  ASSERT_NE(selected_buffers.logits_indices, nullptr);
  EXPECT_EQ(selected_buffers.logits_indices->GetShape(),
            (std::vector<int64_t>{static_cast<int64_t>(selected_buffers.max_token_rows)}));
  EXPECT_EQ(per_token_buffers.logits_indices, nullptr);
}

TEST(VarlenDecoderIOTest, SkipsOnlyIntermediateSelectedPrefillLogitsWhenDeclared) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedSelectedLogitsModel());
  ASSERT_TRUE(model);
  auto cache = std::shared_ptr<CacheManager>{CacheManager::Create(model)};
  auto engine = MakeDoublesEngine(model, 1, EosToken(*model)).engine;
  auto request = CreateRequestWithPrompt(engine, std::array<int32_t, 4>{2, 3, 4, 5});
  request->Schedule();

  const auto check = [&](bool declared_safe, size_t count, int64_t expected_rows) {
    model->config_->model.decoder.allow_zero_selected_logits = declared_safe;
    StepPlan plan;
    plan.token_count = count;
    auto& entry = plan.requests.emplace_back();
    entry.request = request;
    entry.request_id = request.get();
    entry.sequence_length_before = request->CurrentSequenceLength();
    entry.is_prefill = true;
    entry.unprocessed_token_count = count;
    entry.logits_row_index = count - 1;
    entry.target_cache_slots = count;
    ScheduledRequests scheduled{plan, model, nullptr, nullptr};
    ExecutionContext context{&plan};
    VarlenDecoderIO io{model, scheduled, cache, &context, nullptr, PackedPositionIdPlanes(*model)};

    const auto indices_it = std::find_if(io.input_names_.begin(), io.input_names_.end(), [&](const char* name) {
      return model->config_->model.decoder.inputs.logits_indices == name;
    });
    ASSERT_NE(indices_it, io.input_names_.end());
    auto* indices = io.inputs_[indices_it - io.input_names_.begin()];
    EXPECT_EQ(indices->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{expected_rows}));

    const auto logits_it = std::find_if(io.output_names_.begin(), io.output_names_.end(), [&](const char* name) {
      return model->config_->model.decoder.outputs.logits == name;
    });
    ASSERT_NE(logits_it, io.output_names_.end());
    auto* logits_tensor = io.outputs_[logits_it - io.output_names_.begin()];
    EXPECT_EQ(logits_tensor->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{expected_rows, model->config_->model.vocab_size}));

    if (expected_rows == 0) {
      const auto logits = io.ProcessLogits();
      ASSERT_EQ(logits.size(), 1u);
      EXPECT_TRUE(logits.front().empty());
    } else {
      EXPECT_EQ(indices->GetTensorData<int32_t>()[0], static_cast<int32_t>(count - 1));
    }
  };
  // Without explicit model declaration, dynamic shapes must still retain 1 row.
  check(false, 2, 1);
  check(true, 2, 0);
  check(true, 4, 1);
}

TEST(VarlenDecoderIOTest, RetainsSelectedLogitsForDecodeAndMultiRequestIntermediatePrefill) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedSelectedLogitsModel());
  ASSERT_TRUE(model);
  model->config_->model.decoder.allow_zero_selected_logits = true;
  auto cache = std::shared_ptr<CacheManager>{CacheManager::Create(model)};
  auto engine = MakeDoublesEngine(model, 4, EosToken(*model)).engine;
  const int64_t vocab_size = model->config_->model.vocab_size;

  const auto assert_retained_logits = [&](const StepPlan& plan,
                                          std::span<const int32_t> expected_indices) {
    ScheduledRequests scheduled{plan, model, nullptr, nullptr};
    ExecutionContext context{&plan};
    VarlenDecoderIO io{model, scheduled, cache, &context, nullptr, PackedPositionIdPlanes(*model)};

    const auto indices_it = std::find_if(io.input_names_.begin(), io.input_names_.end(), [&](const char* name) {
      return model->config_->model.decoder.inputs.logits_indices == name;
    });
    ASSERT_NE(indices_it, io.input_names_.end());
    auto* indices = io.inputs_[indices_it - io.input_names_.begin()];
    EXPECT_EQ(indices->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{static_cast<int64_t>(expected_indices.size())}));
    const auto* index_data = indices->GetTensorData<int32_t>();
    for (size_t i = 0; i < expected_indices.size(); ++i) {
      EXPECT_EQ(index_data[i], expected_indices[i]);
    }

    const auto logits_it = std::find_if(io.output_names_.begin(), io.output_names_.end(), [&](const char* name) {
      return model->config_->model.decoder.outputs.logits == name;
    });
    ASSERT_NE(logits_it, io.output_names_.end());
    auto* logits_tensor = io.outputs_[logits_it - io.output_names_.begin()];
    EXPECT_EQ(logits_tensor->GetTensorTypeAndShapeInfo()->GetShape(),
              (std::vector<int64_t>{static_cast<int64_t>(expected_indices.size()), vocab_size}));

    const auto logits = io.ProcessLogits();
    ASSERT_EQ(logits.size(), expected_indices.size());
    for (const auto& span : logits) {
      EXPECT_FALSE(span.empty());
      EXPECT_EQ(span.size(), static_cast<size_t>(vocab_size));
    }
  };

  // Single-request decode retains its logits row even with allow_zero_selected_logits enabled.
  {
    auto decode_request = CreateRequestWithPrompt(engine, std::array<int32_t, 4>{2, 3, 4, 5});
    decode_request->Schedule();
    RequestStepPlan prefill_step;
    prefill_step.request = decode_request;
    prefill_step.request_id = decode_request.get();
    prefill_step.is_prefill = true;
    prefill_step.sequence_length_before = decode_request->CurrentSequenceLength();
    prefill_step.unprocessed_token_count = 4;
    prefill_step.logits_row_index = 3;
    prefill_step.target_cache_slots = 4;
    PrepareRequestStep(model, prefill_step);
    auto logits_buffer = model->p_device_->Allocate<float>(static_cast<size_t>(vocab_size));
    std::fill(logits_buffer.CpuSpan().begin(), logits_buffer.CpuSpan().end(), 0.0f);
    const int32_t next_token = EosToken(*model) == 2 ? 3 : 2;
    logits_buffer.CpuSpan()[static_cast<size_t>(next_token)] = 10.0f;
    logits_buffer.CopyCpuToDevice();
    decode_request->SaveStateForTransaction();
    const auto prefill_result = decode_request->ApplyLogitsForTransaction(logits_buffer);
    ASSERT_FALSE(prefill_result.done);
    decode_request->CommitStateForTransaction();
    decode_request->CommitStep(prefill_step, prefill_result);

    StepPlan decode_plan;
    decode_plan.token_count = 1;
    auto& entry = decode_plan.requests.emplace_back();
    entry.request = decode_request;
    entry.request_id = decode_request.get();
    entry.sequence_length_before = decode_request->CurrentSequenceLength();
    entry.is_prefill = false;
    entry.unprocessed_token_count = 1;
    entry.logits_row_index = 0;
    entry.target_cache_slots = static_cast<size_t>(decode_request->ProcessedSequenceLength()) + 1;
    assert_retained_logits(decode_plan, std::array<int32_t, 1>{0});
    decode_request->Close();
  }

  // Explicitly guard the `is_prefill` check even when the request has remaining tokens.
  {
    auto non_prefill_request = CreateRequestWithPrompt(engine, std::array<int32_t, 4>{2, 3, 4, 5});
    non_prefill_request->Schedule();
    StepPlan plan;
    plan.token_count = 2;
    auto& entry = plan.requests.emplace_back();
    entry.request = non_prefill_request;
    entry.request_id = non_prefill_request.get();
    entry.sequence_length_before = non_prefill_request->CurrentSequenceLength();
    entry.is_prefill = false;
    entry.unprocessed_token_count = 2;
    entry.logits_row_index = 1;
    entry.target_cache_slots = 2;
    assert_retained_logits(plan, std::array<int32_t, 1>{1});
    non_prefill_request->Close();
  }

  // A two-request batch with intermediate prefill retains one non-empty logits span per request.
  {
    auto request_a = CreateRequestWithPrompt(engine, std::array<int32_t, 4>{2, 3, 4, 5});
    auto request_b = CreateRequestWithPrompt(engine, std::array<int32_t, 4>{6, 7, 8, 9});
    request_a->Schedule();
    request_b->Schedule();
    StepPlan batch_plan;
    batch_plan.token_count = 4;
    auto& entry_a = batch_plan.requests.emplace_back();
    entry_a.request = request_a;
    entry_a.request_id = request_a.get();
    entry_a.sequence_length_before = request_a->CurrentSequenceLength();
    entry_a.is_prefill = true;
    entry_a.unprocessed_token_count = 2;
    entry_a.packed_token_offset = 0;
    entry_a.logits_row_index = 1;
    entry_a.target_cache_slots = 2;
    auto& entry_b = batch_plan.requests.emplace_back();
    entry_b.request = request_b;
    entry_b.request_id = request_b.get();
    entry_b.sequence_length_before = request_b->CurrentSequenceLength();
    entry_b.is_prefill = true;
    entry_b.unprocessed_token_count = 2;
    entry_b.packed_token_offset = 2;
    entry_b.logits_row_index = 3;
    entry_b.target_cache_slots = 2;
    assert_retained_logits(batch_plan, std::array<int32_t, 2>{1, 3});
    request_a->Close();
    request_b->Close();
  }
}

TEST(VarlenDecoderIOTest, IntermediateZeroSelectedLogitsPreservesFinalChunkStateAndLogits) {
  auto run_chunked_prefill = [](bool allow_zero_selected_logits, std::vector<float>& final_logits) {
    final_logits.clear();
    auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/synthetic-paged-selected-logits");
    config->search.chunk_size = 2;
    config->model.decoder.allow_zero_selected_logits = allow_zero_selected_logits;
    auto model = CreateModel(GetOrtEnv(), std::move(config));
    auto cache = std::shared_ptr<CacheManager>{CacheManager::Create(model)};
    auto scheduler = Scheduler::Create(model, cache);
    auto executor = ModelExecutor::Create(model, cache);
    auto assign_target = MakeDoublesEngine(model, /*capacity=*/8, EosToken(*model)).engine;
    auto request = CreateRequestWithPrompt(assign_target, std::array<int32_t, 4>{2, 3, 4, 5});
    scheduler->AddRequest(request);

    // Chunk 1: intermediate prefill (2 of 4 prompt tokens).
    {
      StepPlan plan;
      ASSERT_TRUE(scheduler->PlanStep(plan).executable);
      ASSERT_EQ(plan.requests.size(), 1u);
      ASSERT_EQ(plan.requests[0].unprocessed_token_count, 2u);
      auto reservation = cache->ReserveStep(plan);
      auto scheduled = scheduler->CreateScheduledRequests(plan);
      ExecutionContext context{&plan};
      context.cache_reservation = reservation->PagedReservation();
      scheduled.BeginTransaction();
      executor->Decode(scheduled, context);
      auto logits = scheduled.ProcessLogits();
      ASSERT_EQ(logits.size(), 1u);
      EXPECT_EQ(logits[0].empty(), allow_zero_selected_logits);
      scheduled.CommitStateForTransaction();
      reservation->Commit();
      request->CommitStep(plan.requests[0], RequestStepResult{});
    }

    // Chunk 2: final prefill chunk must emit identical logits regardless of chunk 1 row count.
    {
      StepPlan plan;
      ASSERT_TRUE(scheduler->PlanStep(plan).executable);
      ASSERT_EQ(plan.requests.size(), 1u);
      ASSERT_EQ(plan.requests[0].unprocessed_token_count, 2u);
      auto reservation = cache->ReserveStep(plan);
      auto scheduled = scheduler->CreateScheduledRequests(plan);
      ExecutionContext context{&plan};
      context.cache_reservation = reservation->PagedReservation();
      scheduled.BeginTransaction();
      executor->Decode(scheduled, context);
      auto logits = scheduled.ProcessLogits();
      ASSERT_EQ(logits.size(), 1u);
      ASSERT_FALSE(logits[0].empty());
      auto span = logits[0].CopyDeviceToCpu();
      final_logits.assign(span.begin(), span.end());
      scheduled.CommitStateForTransaction();
      reservation->Commit();
      request->CommitStep(plan.requests[0], RequestStepResult{});
    }
  };

  std::vector<float> baseline;
  std::vector<float> skipped;
  ASSERT_NO_FATAL_FAILURE(run_chunked_prefill(/*allow_zero_selected_logits=*/false, baseline));
  ASSERT_NO_FATAL_FAILURE(run_chunked_prefill(/*allow_zero_selected_logits=*/true, skipped));
  ASSERT_FALSE(baseline.empty());
  EXPECT_EQ(skipped, baseline);
}

TEST(VarlenDecoderIOTest, RejectsLogitsIndicesOnAPerRequestLogitsModel) {
  auto model = LoadSyntheticPagedModel();
  // Any real session input makes the model look like it accepts selected rows.
  model->config_->model.decoder.inputs.logits_indices = "attention_metadata";

  EXPECT_THROW(DecoderLogitsAreSelected(*model), std::runtime_error);
  EXPECT_THROW(VarlenGraphBufferBytes(*model, PackedPositionIdPlanes(*model), 1), std::runtime_error);
}

TEST(VarlenDecoderIOTest, GraphBufferBytesIgnoreAWidthTheModelCannotUse) {
  // A model whose logits carry one row per request can never verify drafts, so a wider capture
  // window must not enlarge the buffers the engine has to reserve for it.
  auto model = LoadSyntheticPagedModel();
  const size_t planes = PackedPositionIdPlanes(*model);

  EXPECT_EQ(VarlenGraphBufferBytes(*model, planes, /*max_query_tokens_per_request=*/1),
            VarlenGraphBufferBytes(*model, planes, kMaxDraftTokensPerStep + 1));
}

TEST(VarlenDecoderIOTest, GraphBufferBytesGrowWithTheVerifiedBlock) {
  auto model = LoadSyntheticPagedPerTokenModel();
  const size_t planes = PackedPositionIdPlanes(*model);

  const size_t single_token = VarlenGraphBufferBytes(*model, planes, 1);
  const size_t verified_block = VarlenGraphBufferBytes(*model, planes, kMaxDraftTokensPerStep + 1);

  // The packed rows a verify step needs are what the engine has to take off the cache budget.
  EXPECT_GT(verified_block, single_token);
}

TEST(VarlenDecoderIOTest, GraphBuffersRejectStepsWiderThanTheyWereSizedFor) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  ASSERT_TRUE(model);
  const size_t max_batch_size = model->config_->engine.dynamic_batching->max_batch_size;
  VarlenGraphBuffers buffers{*model, PackedPositionIdPlanes(*model), kMaxDraftTokensPerStep + 1};

  EXPECT_TRUE(buffers.Fits(max_batch_size, 1));
  EXPECT_TRUE(buffers.Fits(1, kMaxDraftTokensPerStep + 1));
  // A step the buffers cannot hold runs eagerly rather than overflowing a static view mid-step.
  EXPECT_FALSE(buffers.Fits(max_batch_size + 1, 1));
  EXPECT_FALSE(buffers.Fits(1, kMaxDraftTokensPerStep + 2));
}

TEST(VarlenDecoderIOTest, GraphBuffersRejectInvalidPackedRowCounts) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  ASSERT_TRUE(model);
  const size_t planes = PackedPositionIdPlanes(*model);
  const size_t width = kMaxDraftTokensPerStep + 1;
  for (const size_t batch : std::array<size_t, 3>{
           0, static_cast<size_t>(std::numeric_limits<int64_t>::max()), std::numeric_limits<size_t>::max()}) {
    model->config_->engine.dynamic_batching->max_batch_size = batch;
    EXPECT_THROW(VarlenGraphBufferBytes(*model, planes, width), std::runtime_error);
    EXPECT_THROW((VarlenGraphBuffers{*model, planes, width}), std::runtime_error);
  }
  model->config_->engine.dynamic_batching->max_batch_size =
      static_cast<size_t>(std::numeric_limits<int64_t>::max()) / width;
  model->config_->engine.dynamic_batching->max_scheduled_tokens = 0;
  EXPECT_THROW(VarlenGraphBufferBytes(*model, 3, width), std::runtime_error);
  EXPECT_THROW((VarlenGraphBuffers{*model, 3, width}), std::runtime_error);
}

TEST(VarlenDecoderIOTest, GraphBuffersRejectPackedRowOverflowBeforeScheduledTokenCap) {
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(LoadSyntheticPagedPerTokenModel());
  ASSERT_TRUE(model);
  const size_t planes = PackedPositionIdPlanes(*model);
  const size_t width = static_cast<size_t>(std::numeric_limits<int64_t>::max()) / 2 + 1;
  model->config_->engine.dynamic_batching->max_batch_size = 2;
  model->config_->engine.dynamic_batching->max_scheduled_tokens = 2;

  EXPECT_NO_THROW(VarlenGraphBufferBytes(*model, planes, width - 1));
  EXPECT_NO_THROW((VarlenGraphBuffers{*model, planes, width - 1}));
  EXPECT_THROW(VarlenGraphBufferBytes(*model, planes, width), std::runtime_error);
  EXPECT_THROW((VarlenGraphBuffers{*model, planes, width}), std::runtime_error);
}

TEST(VarlenDecoderIOTest, GraphIdSeparatesEveryCapturedShape) {
  GraphAnnotationIds ids;
  const auto id = [&](size_t batch, size_t tokens, size_t columns, size_t binding) {
    const auto key = DecodeGraphKey(batch, tokens, columns, binding);
    return key ? ids.Id(*key) : -1;
  };

  const int single = id(1, 1, 8, 0);
  const int block = id(1, 8, 8, 0);
  const int wider_batch = id(2, 8, 8, 0);
  const int wider_table = id(1, 8, 16, 0);
  // The persistent state bank flips on every commit, which moves the addresses the graph recorded.
  const int flipped_bank = id(1, 8, 8, 2);

  // A shape that shares a graph with a different shape would replay the wrong launch dimensions.
  EXPECT_NE(single, block);
  EXPECT_NE(single, wider_batch);
  EXPECT_NE(single, wider_table);
  EXPECT_NE(block, wider_batch);
  EXPECT_NE(block, wider_table);
  EXPECT_NE(wider_batch, wider_table);
  EXPECT_NE(block, flipped_bank);
  EXPECT_GT(single, 0);
  EXPECT_GT(flipped_bank, 0);
  EXPECT_EQ(ids.size(), 5u);
}

TEST(VarlenDecoderIOTest, GraphIdSeparatesMtpScratchBanksFromCommittedState) {
  GraphAnnotationIds ids;
  const auto committed = DecodeGraphKey(1, 1, 8, 3);
  const auto first_bank = DecodeGraphKey(1, 1, 8, 3, 1);
  const auto second_bank = DecodeGraphKey(1, 1, 8, 3, 2);
  ASSERT_TRUE(committed.has_value());
  ASSERT_TRUE(first_bank.has_value());
  ASSERT_TRUE(second_bank.has_value());
  const int committed_id = ids.Id(*committed);
  const int first_id = ids.Id(*first_bank);
  const int second_id = ids.Id(*second_bank);
  EXPECT_NE(committed_id, first_id);
  EXPECT_NE(committed_id, second_id);
  EXPECT_NE(first_id, second_id);
  EXPECT_EQ(ids.Id(*DecodeGraphKey(1, 1, 8, 3, 1)), first_id);
  EXPECT_EQ(ids.Id(*DecodeGraphKey(1, 1, 8, 3, 2)), second_id);
}

TEST(VarlenDecoderIOTest, GraphIdIsStableForARepeatedShape) {
  GraphAnnotationIds ids;
  const auto key = DecodeGraphKey(/*batch_size=*/2, /*tokens_per_request=*/8,
                                  /*block_table_columns=*/16, /*state_binding_key=*/3);
  ASSERT_TRUE(key.has_value());

  int assigned = ids.Id(*key);

  // The EP only captures on the second occurrence of an id, so a shape must map to one id forever.
  ASSERT_GT(assigned, 0);
  EXPECT_EQ(ids.Id(*key), assigned);
  EXPECT_EQ(ids.Id(*key), assigned);
  EXPECT_EQ(ids.size(), 1u);
}

TEST(VarlenDecoderIOTest, GraphKeyBucketsNeighbouringBlockTableWidths) {
  // Widths inside one power-of-two bucket map to one key. A single cache never offers both 9 and 16
  // columns, so this only ever merges a truncated final bucket with the boundary above it.
  const auto narrow = DecodeGraphKey(1, 1, /*block_table_columns=*/9, 0);
  const auto wide = DecodeGraphKey(1, 1, /*block_table_columns=*/16, 0);
  const auto next_bucket = DecodeGraphKey(1, 1, /*block_table_columns=*/17, 0);

  ASSERT_TRUE(narrow.has_value());
  EXPECT_EQ(*narrow, *wide);
  EXPECT_NE(*wide, *next_bucket);
}

TEST(VarlenDecoderIOTest, GraphKeyRejectsShapesItCannotCapture) {
  EXPECT_FALSE(DecodeGraphKey(/*batch_size=*/0, 1, 8, 0).has_value());
  EXPECT_FALSE(DecodeGraphKey(1, /*tokens_per_request=*/0, 8, 0).has_value());
  EXPECT_FALSE(DecodeGraphKey(1, 1, /*block_table_columns=*/0, 0).has_value());
}

TEST(VarlenDecoderIOTest, GraphIdStopsHandingOutIdsPastItsBudget) {
  GraphAnnotationIds ids;

  for (size_t shape = 1; shape <= GraphAnnotationIds::kMaxCapturedShapes; ++shape) {
    EXPECT_GT(ids.Id(*DecodeGraphKey(shape, 1, 8, 0)), 0);
  }

  // Past the budget a new shape runs eagerly instead of growing capture memory without bound.
  EXPECT_EQ(ids.Id(*DecodeGraphKey(GraphAnnotationIds::kMaxCapturedShapes + 1, 1, 8, 0)), -1);
  EXPECT_EQ(ids.size(), GraphAnnotationIds::kMaxCapturedShapes);
}

TEST(VarlenDecoderIOTest, GraphIdsNeverCollideAcrossLiveAllocators) {
  // Two Engines may share one Model and therefore one session, and the session is what stores the
  // captured graphs. A shared id would replay one decoder's graph against the other's buffers.
  GraphAnnotationIds first;
  GraphAnnotationIds second;
  const auto key = DecodeGraphKey(/*batch_size=*/1, 1, 8, 0);
  ASSERT_TRUE(key.has_value());

  EXPECT_NE(first.Id(*key), second.Id(*key));
}

TEST(VarlenDecoderIOTest, GraphWarmupIsTrackedPerAnnotationNotPerVerifyWidth) {
  GraphAnnotationIds ids;
  Config::SessionOptions options;
  EXPECT_EQ(GraphTimingWarmupRuns(options), 3u);
  options.config_entries.emplace_back("ep.cuda.min_num_runs_before_cuda_graph_capture", "4");
  ASSERT_EQ(GraphTimingWarmupRuns(options), 5u);
  ids.SetTimingWarmupRuns(GraphTimingWarmupRuns(options));
  const auto first = *DecodeGraphKey(1, 5, 8, 0);
  const auto second = *DecodeGraphKey(1, 5, 16, 0);
  auto* a = ids.GetOrAssign(first);
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(ids.GetOrAssign(first), a);
  for (size_t run = 0; run < 5; ++run) EXPECT_TRUE(a->NoteSuccessfulRun());
  EXPECT_FALSE(a->NoteSuccessfulRun());
  auto* b = ids.GetOrAssign(second);
  ASSERT_NE(b, nullptr);
  EXPECT_NE(a->id, b->id);
  for (size_t run = 0; run < 5; ++run) EXPECT_TRUE(b->NoteSuccessfulRun());
  EXPECT_FALSE(a->NoteSuccessfulRun());
  EXPECT_FALSE(b->NoteSuccessfulRun());
}

TEST(VarlenDecoderIOTest, GraphIdsAreNotReusedAfterAnAllocatorIsDestroyed) {
  // Destroying an Engine and building another over the same Model must not hand the new decoder an
  // id whose graph the session may still hold.
  const auto key = DecodeGraphKey(/*batch_size=*/2, 1, 8, 0);
  ASSERT_TRUE(key.has_value());
  int retired = 0;
  {
    GraphAnnotationIds ids;
    retired = ids.Id(*key);
  }
  ASSERT_GT(retired, 0);

  GraphAnnotationIds fresh;
  EXPECT_NE(fresh.Id(*key), retired);
}

TEST(VarlenDecoderIOTest, GraphIdsReportEveryAssignedIdForRelease) {
  GraphAnnotationIds ids;
  std::vector<int> handed_out;
  for (size_t batch = 1; batch <= 3; ++batch) {
    handed_out.push_back(ids.Id(*DecodeGraphKey(batch, 1, 8, 0)));
  }

  // The decoder releases these before freeing the buffers the graphs recorded, so missing one would
  // leave the session replaying against freed memory.
  auto assigned = ids.AssignedIds();
  std::sort(assigned.begin(), assigned.end());
  std::sort(handed_out.begin(), handed_out.end());
  EXPECT_EQ(assigned, handed_out);
}

TEST(VarlenDecoderIOTest, ClearingRetiredGraphIdsRestoresTheOwnerBudget) {
  GraphAnnotationIds ids;
  std::vector<int> retired;
  for (size_t shape = 1; shape <= GraphAnnotationIds::kMaxCapturedShapes; ++shape) {
    retired.push_back(ids.Id(*DecodeGraphKey(shape, 1, 8, 0)));
  }

  std::vector<int> visited;
  ids.ForEachAssignedId([&visited](int annotation_id) { visited.push_back(annotation_id); });
  std::sort(retired.begin(), retired.end());
  std::sort(visited.begin(), visited.end());
  EXPECT_EQ(visited, retired);

  ids.Clear();
  EXPECT_EQ(ids.size(), 0u);
  const int next = ids.Id(*DecodeGraphKey(1, 1, 8, 0));
  EXPECT_GT(next, 0);
  EXPECT_FALSE(std::binary_search(retired.begin(), retired.end(), next));
}

TEST(VarlenDecoderIOTest, PacksMetadataInOperatorContractOrder) {
  AttentionMetadataValues metadata;
  metadata.max_query_len_bound = 3;
  metadata.max_kv_len_bound = 513;
  metadata.max_kv_len_lower_bound = 257;
  const auto packed = PackAttentionMetadata(metadata);

  static_assert(packed.size() == kAttentionMetadataElementCount);
  EXPECT_EQ(packed[0], 3);
  EXPECT_EQ(packed[1], 513);
  EXPECT_EQ(packed[2], 257);
}

TEST(VarlenDecoderIOTest, PacksSelectedOnlySparseMetadataInOperatorContractOrder) {
  AttentionMetadataValues metadata;
  metadata.max_query_len_bound = 3;
  metadata.max_kv_len_bound = 513;
  metadata.max_kv_len_lower_bound = 257;
  const auto packed = PackSparseAttentionMetadata(metadata);

  static_assert(packed.size() == kSparseAttentionMetadataElementCount);
  EXPECT_EQ(packed[0], 3);
  EXPECT_EQ(packed[1], 0);
  EXPECT_EQ(packed[2], 513);
  EXPECT_EQ(packed[3], 0);
  EXPECT_EQ(packed[4], 513);
}

TEST(VarlenDecoderIOTest, RejectsZeroSizedGraphBounds) {
  EXPECT_THROW(GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/0, /*block_size=*/128),
               std::runtime_error);
  EXPECT_THROW(GetAttentionMetadataForGraph(/*max_query_len=*/1, /*block_table_columns=*/8, /*block_size=*/0),
               std::runtime_error);
  EXPECT_THROW(GetAttentionMetadataForGraph(/*max_query_len=*/0, /*block_table_columns=*/8, /*block_size=*/128),
               std::runtime_error);
}

TEST(VarlenDecoderIOTest, RejectsZeroGraphBlockTableCapacity) {
  EXPECT_THROW(GetGraphBlockTableColumns(/*max_blocks=*/1, /*max_columns=*/0),
               std::runtime_error);
}

TEST(VarlenDecoderIOTest, RejectsGraphBoundsOutsideInt32Range) {
  const size_t overflowing_columns =
      static_cast<size_t>(std::numeric_limits<int32_t>::max()) / 128 + 1;

  EXPECT_THROW(GetAttentionMetadataForGraph(/*max_query_len=*/1, overflowing_columns, /*block_size=*/128),
               std::runtime_error);
}

TEST(VarlenDecoderIOTest, RejectsDraftTreeWhenTargetLacksTreeParentIds) {
  auto base_model = LoadSyntheticPagedPerTokenModel();
  auto model = std::dynamic_pointer_cast<DecoderOnly_Model>(base_model);
  ASSERT_NE(model, nullptr);
  ASSERT_FALSE(model->session_info_.HasInput(model->config_->model.decoder.inputs.tree_parent_ids));

  auto engine = MakeDoublesEngine(base_model, /*capacity=*/4, EosToken(*base_model) == 5 ? 6 : 5);
  engine.cache->SetMaxDraftTokensPerStep(3);
  auto request = CreateRequestWithPrompt(engine.engine, std::array<int32_t, 2>{2, 3});
  ASSERT_EQ(RunOne(*engine.engine).request, request);

  auto cache = std::make_shared<RecordingCacheManager>(base_model, /*capacity=*/4);
  cache->Allocate({request});

  const std::array<int32_t, 2> drafts{11, 12};
  const std::array<int32_t, 3> parents{-1, 0, 0};
  const std::array<int32_t, 3> depths{0, 1, 1};
  request->SetDraftTree(drafts, parents, depths);
  const int64_t seq_before = request->CurrentSequenceLength();
  request->AppendDraftsForTransaction(2);

  StepPlan plan;
  RequestStepPlan entry;
  entry.request = request;
  entry.request_id = request.get();
  entry.sequence_length_before = seq_before;
  entry.unprocessed_token_count = 3;
  entry.draft_token_count = 2;
  entry.packed_token_offset = 0;
  entry.logits_row_index = 2;
  entry.target_cache_slots = static_cast<size_t>(request->ProcessedSequenceLength()) + 3;
  plan.token_count = 3;
  plan.requests.push_back(entry);

  ScheduledRequests scheduled{plan, base_model, nullptr, nullptr};
  ExecutionContext context{&plan};
  EXPECT_THROW(
      {
        try {
          VarlenDecoderIO io(model, scheduled, cache, &context);
        } catch (const std::runtime_error& error) {
          EXPECT_NE(std::string{error.what()}.find("tree_parent_ids"), std::string::npos)
              << error.what();
          throw;
        }
      },
      std::runtime_error);
}

TEST(VarlenDecoderIOTest, Fp16ArgMaxMatchesConvertedFp32FallbackAcrossEdgeCases) {
  auto expect_parity = [](const std::vector<uint16_t>& fp16_scores, int32_t expected_index) {
    std::vector<float> fp32_scores(fp16_scores.size());
    ConvertFloat16ToFloat32(fp16_scores.data(), fp32_scores.data(), fp16_scores.size());
    const int32_t fast_index = HostVerificationArgMaxFp16(fp16_scores);
    const int32_t fallback_index = HostVerificationArgMax(fp32_scores);
    EXPECT_EQ(fast_index, fallback_index);
    EXPECT_EQ(fast_index, expected_index);
  };

  constexpr uint16_t kPosZero = 0x0000u;
  constexpr uint16_t kNegZero = 0x8000u;
  constexpr uint16_t kSubnormal1 = 0x0001u;
  constexpr uint16_t kSubnormal2 = 0x0002u;
  constexpr uint16_t kNegSubnormal = 0x8001u;
  constexpr uint16_t kOne = 0x3C00u;
  constexpr uint16_t kTwo = 0x4000u;
  constexpr uint16_t kNegOne = 0xBC00u;
  constexpr uint16_t kPosInf = 0x7C00u;
  constexpr uint16_t kNegInf = 0xFC00u;
  constexpr uint16_t kQuietNaN = 0x7E00u;
  constexpr uint16_t kSignalingNaN = 0x7D00u;
  constexpr uint16_t kNegNaN = 0xFE00u;

  float pos_inf_f32 = 0.0f;
  ConvertFloat16ToFloat32(&kPosInf, &pos_inf_f32, 1);
  const bool ieee_fp16_specials = std::isinf(pos_inf_f32);

  // Test both short (<32, scalar) and long (>=32, NEON vector + tail) lengths.
  for (const size_t len : std::array<size_t, 3>{9u, 32u, 77u}) {
    // Leading NaN: `best < x` never triggers in IEEE mode, and FastFloat16ToFloat32 maps 0x7E00 > 0x7C00.
    {
      std::vector<uint16_t> v(len, kOne);
      v[0] = kQuietNaN;
      v[len - 1] = kPosInf;
      expect_parity(v, 0);
    }
    // Embedded NaNs: ignored in IEEE mode; mapped to +98304.0f at index 1 under FastFloat16ToFloat32.
    {
      std::vector<uint16_t> v(len, kNegOne);
      v[1] = kQuietNaN;
      v[len / 2] = kSignalingNaN;
      v[len - 2] = kTwo;
      v[len - 1] = kNegNaN;
      expect_parity(v, ieee_fp16_specials ? static_cast<int32_t>(len - 2) : 1);
    }
    // All -Inf with embedded NaN: index 0 in IEEE mode; index len - 1 under FastFloat16ToFloat32.
    {
      std::vector<uint16_t> v(len, kNegInf);
      v[len - 1] = kQuietNaN;
      expect_parity(v, ieee_fp16_specials ? 0 : static_cast<int32_t>(len - 1));
    }
    // +Inf ties select the first occurrence.
    {
      std::vector<uint16_t> v(len, kTwo);
      v[3] = kPosInf;
      v[len - 1] = kPosInf;
      expect_parity(v, 3);
    }
    // Subnormals strictly ordered above signed zeros and negative subnormals.
    {
      std::vector<uint16_t> v(len, kNegSubnormal);
      v[0] = kNegZero;
      v[1] = kPosZero;
      v[2] = kSubnormal1;
      v[len - 1] = kSubnormal2;
      expect_parity(v, static_cast<int32_t>(len - 1));
    }
    // Signed zero ties: -0.0 == +0.0, so earliest index wins.
    {
      std::vector<uint16_t> v(len, kNegOne);
      v[4] = kNegZero;
      v[5] = kPosZero;
      expect_parity(v, 4);
    }
    // Equal finite ties across vector / tail boundaries select the first occurrence.
    {
      std::vector<uint16_t> v(len, kOne);
      v[len - 3] = kTwo;
      v[len - 1] = kTwo;
      expect_parity(v, static_cast<int32_t>(len - 3));
    }
  }
}

#if defined(__APPLE__)
namespace {

void AppendVarint(std::vector<uint8_t>& out, uint64_t v) {
  while (v >= 0x80u) {
    out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  out.push_back(static_cast<uint8_t>(v));
}

void AppendTag(std::vector<uint8_t>& out, uint32_t field, uint32_t wire) {
  AppendVarint(out, (static_cast<uint64_t>(field) << 3) | wire);
}

void AppendBytes(std::vector<uint8_t>& out, uint32_t field, std::span<const uint8_t> data) {
  AppendTag(out, field, 2);
  AppendVarint(out, data.size());
  out.insert(out.end(), data.begin(), data.end());
}

void AppendString(std::vector<uint8_t>& out, uint32_t field, std::string_view s) {
  AppendBytes(out, field,
              std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

void AppendIntAttr(std::vector<uint8_t>& node, std::string_view name, int64_t value) {
  std::vector<uint8_t> attr;
  AppendString(attr, 1, name);
  AppendTag(attr, 3, 0);
  AppendVarint(attr, static_cast<uint64_t>(value));
  AppendTag(attr, 20, 0);
  AppendVarint(attr, 2);  // AttributeProto::INT
  AppendBytes(node, 5, attr);
}

std::vector<uint8_t> MakeNodeProto(std::string_view op_type,
                                   std::string_view domain,
                                   std::initializer_list<std::string_view> inputs,
                                   std::initializer_list<std::string_view> outputs,
                                   std::initializer_list<std::pair<std::string_view, int64_t>> attrs) {
  std::vector<uint8_t> n;
  for (auto in : inputs) AppendString(n, 1, in);
  for (auto out : outputs) AppendString(n, 2, out);
  AppendString(n, 4, op_type);
  if (!domain.empty()) AppendString(n, 7, domain);
  for (const auto& [k, v] : attrs) AppendIntAttr(n, k, v);
  return n;
}

void AppendExternalKv(std::vector<uint8_t>& tensor, std::string_view key, std::string_view val) {
  std::vector<uint8_t> kv;
  AppendString(kv, 1, key);
  AppendString(kv, 2, val);
  AppendBytes(tensor, 13, kv);
}

std::vector<uint8_t> MakeInlineInt64Tensor(std::string_view name,
                                           const std::vector<int64_t>& dims,
                                           const std::vector<int64_t>& values,
                                           int32_t data_type = 7) {
  std::vector<uint8_t> t;
  for (int64_t d : dims) {
    AppendTag(t, 1, 0);
    AppendVarint(t, static_cast<uint64_t>(d));
  }
  AppendTag(t, 2, 0);
  AppendVarint(t, static_cast<uint64_t>(data_type));
  AppendString(t, 8, name);
  std::vector<uint8_t> raw(values.size() * sizeof(int64_t));
  if (!raw.empty()) std::memcpy(raw.data(), values.data(), raw.size());
  AppendBytes(t, 9, raw);
  return t;
}

std::vector<uint8_t> MakeInlineFloatTensor(std::string_view name,
                                           const std::vector<int64_t>& dims,
                                           const std::vector<float>& values,
                                           int32_t data_type = 1) {
  std::vector<uint8_t> t;
  for (int64_t d : dims) {
    AppendTag(t, 1, 0);
    AppendVarint(t, static_cast<uint64_t>(d));
  }
  AppendTag(t, 2, 0);
  AppendVarint(t, static_cast<uint64_t>(data_type));
  AppendString(t, 8, name);
  std::vector<uint8_t> raw(values.size() * sizeof(float));
  if (!raw.empty()) std::memcpy(raw.data(), values.data(), raw.size());
  AppendBytes(t, 9, raw);
  return t;
}

std::vector<uint8_t> MakeExternalTensor(std::string_view name,
                                        const std::vector<int64_t>& dims,
                                        int32_t data_type,
                                        std::string_view location,
                                        uint64_t offset,
                                        uint64_t length) {
  std::vector<uint8_t> t;
  for (int64_t d : dims) {
    AppendTag(t, 1, 0);
    AppendVarint(t, static_cast<uint64_t>(d));
  }
  AppendTag(t, 2, 0);
  AppendVarint(t, static_cast<uint64_t>(data_type));
  AppendString(t, 8, name);
  AppendExternalKv(t, "location", location);
  AppendExternalKv(t, "offset", std::to_string(offset));
  AppendExternalKv(t, "length", std::to_string(length));
  AppendTag(t, 14, 0);
  AppendVarint(t, 1);  // TensorProto::EXTERNAL
  return t;
}

std::vector<uint8_t> WrapModelProto(const std::vector<std::vector<uint8_t>>& nodes,
                                    const std::vector<std::vector<uint8_t>>& inits) {
  std::vector<uint8_t> graph;
  for (const auto& n : nodes) AppendBytes(graph, 1, n);
  for (const auto& init : inits) AppendBytes(graph, 5, init);
  std::vector<uint8_t> model;
  AppendTag(model, 1, 0);
  AppendVarint(model, 10);  // ir_version
  AppendBytes(model, 7, graph);
  return model;
}

void WriteBinaryFile(const std::filesystem::path& path, std::span<const uint8_t> bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  ASSERT_TRUE(out.good());
  if (!bytes.empty()) {
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  ASSERT_TRUE(out.good());
}

struct ScopedTestDir {
  std::filesystem::path path;
  explicit ScopedTestDir(const std::string& name)
      : path(std::filesystem::current_path() / name) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }
  ~ScopedTestDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct ScopedEnvVar {
  std::string key;
  std::optional<std::string> prev;
  ScopedEnvVar(std::string k, const char* value) : key(std::move(k)) {
    if (const char* old = std::getenv(key.c_str())) {
      prev = std::string(old);
    }
    if (value) {
      ::setenv(key.c_str(), value, 1);
    } else {
      ::unsetenv(key.c_str());
    }
  }
  ~ScopedEnvVar() {
    if (prev) {
      ::setenv(key.c_str(), prev->c_str(), 1);
    } else {
      ::unsetenv(key.c_str());
    }
  }
};

struct SyntheticEngramSpec {
  int64_t max_ngram_size{3};
  int64_t n_head_per_ngram{2};
  int64_t num_rows{32};
  int64_t row_width{4};
  int64_t pad_id{0};
  int64_t eos_id{99};
  std::vector<int64_t> multipliers{101, 211, 307};
  std::vector<int64_t> vocab_sizes{7, 11, 13, 17};
  std::vector<int64_t> head_offsets{0, 5, 10, 15};
  float scale{0.5f};
  bool external_metadata{false};
  std::string weight_location{"weights.bin"};
  int32_t vocab_data_type{7};
  int32_t scale_data_type{1};
  bool add_zero_points{false};
  bool add_segment_ids{false};
  bool duplicate_cast{false};
  bool mismatch_cast_input{false};
  bool truncate_weights_file{false};
};

void WriteSyntheticEngramModel(const std::filesystem::path& dir,
                               const std::string& onnx_name,
                               const SyntheticEngramSpec& spec,
                               std::vector<uint8_t>& out_weight_table) {
  out_weight_table.resize(static_cast<size_t>(spec.num_rows * spec.row_width));
  // Use valid non-NaN FP8 E4M3FN byte patterns (avoid 0x7F/0xFF NaN).
  for (size_t i = 0; i < out_weight_table.size(); ++i) {
    uint8_t b = static_cast<uint8_t>((i * 19u + 7u) & 0x7Fu);
    if (b == 0x7Fu) b = 0x38u;  // 1.0 in E4M3FN
    out_weight_table[i] = b;
  }

  std::vector<uint8_t> weight_file_bytes;
  // Add a 64-byte header before the table to exercise non-zero external offsets.
  weight_file_bytes.assign(64, 0xAAu);
  const uint64_t weight_offset = weight_file_bytes.size();
  weight_file_bytes.insert(weight_file_bytes.end(), out_weight_table.begin(), out_weight_table.end());
  if (spec.truncate_weights_file) {
    weight_file_bytes.resize(weight_offset + out_weight_table.size() - 1);
  }
  WriteBinaryFile(dir / "weights.bin", weight_file_bytes);

  std::vector<uint8_t> meta_file_bytes(16, 0x55u);
  auto append_meta = [&](const void* data, size_t nbytes) -> uint64_t {
    const uint64_t off = meta_file_bytes.size();
    const auto* p = static_cast<const uint8_t*>(data);
    meta_file_bytes.insert(meta_file_bytes.end(), p, p + nbytes);
    return off;
  };

  std::vector<std::vector<uint8_t>> inits;
  if (spec.external_metadata) {
    const uint64_t mult_off = append_meta(spec.multipliers.data(), spec.multipliers.size() * sizeof(int64_t));
    const uint64_t vocab_off = append_meta(spec.vocab_sizes.data(), spec.vocab_sizes.size() * sizeof(int64_t));
    const uint64_t hoff_off = append_meta(spec.head_offsets.data(), spec.head_offsets.size() * sizeof(int64_t));
    const uint64_t eos_off = append_meta(&spec.eos_id, sizeof(int64_t));
    const uint64_t scale_off = append_meta(&spec.scale, sizeof(float));
    WriteBinaryFile(dir / "meta.bin", meta_file_bytes);

    inits.push_back(MakeExternalTensor("multipliers", {static_cast<int64_t>(spec.multipliers.size())},
                                       7, "meta.bin", mult_off, spec.multipliers.size() * sizeof(int64_t)));
    inits.push_back(MakeExternalTensor("vocab_sizes", {static_cast<int64_t>(spec.vocab_sizes.size())},
                                       spec.vocab_data_type, "meta.bin", vocab_off,
                                       spec.vocab_sizes.size() * sizeof(int64_t)));
    inits.push_back(MakeExternalTensor("head_offsets", {static_cast<int64_t>(spec.head_offsets.size())},
                                       7, "meta.bin", hoff_off, spec.head_offsets.size() * sizeof(int64_t)));
    inits.push_back(MakeExternalTensor("eos_id", {}, 7, "meta.bin", eos_off, sizeof(int64_t)));
    inits.push_back(MakeExternalTensor("weight_scale", {1, 1}, spec.scale_data_type, "meta.bin",
                                       scale_off, sizeof(float)));
  } else {
    inits.push_back(MakeInlineInt64Tensor("multipliers", {static_cast<int64_t>(spec.multipliers.size())},
                                          spec.multipliers));
    inits.push_back(MakeInlineInt64Tensor("vocab_sizes", {static_cast<int64_t>(spec.vocab_sizes.size())},
                                          spec.vocab_sizes, spec.vocab_data_type));
    inits.push_back(MakeInlineInt64Tensor("head_offsets", {static_cast<int64_t>(spec.head_offsets.size())},
                                          spec.head_offsets));
    inits.push_back(MakeInlineInt64Tensor("eos_id", {}, {spec.eos_id}));
    inits.push_back(MakeInlineFloatTensor("weight_scale", {1, 1}, {spec.scale}, spec.scale_data_type));
  }
  inits.push_back(MakeExternalTensor("table_weight", {spec.num_rows, spec.row_width}, 17,
                                     spec.weight_location, weight_offset, out_weight_table.size()));
  const int64_t num_heads = (spec.max_ngram_size - 1) * spec.n_head_per_ngram;
  inits.push_back(MakeInlineInt64Tensor("reshape_shape", {3}, {0, 0, num_heads * spec.row_width}));

  std::vector<std::vector<uint8_t>> nodes;
  if (spec.add_segment_ids) {
    nodes.push_back(MakeNodeProto(
        "NGramHashMapping", "com.microsoft",
        {"input_ids", "multipliers", "vocab_sizes", "past_tokens", "head_offsets", "eos_id", "segment_ids"},
        {"ngram_ids", "present_tokens"},
        {{"max_ngram_size", spec.max_ngram_size},
         {"n_head_per_ngram", spec.n_head_per_ngram},
         {"pad_id", spec.pad_id},
         {"reset_on_eos", 1}}));
  } else {
    nodes.push_back(MakeNodeProto(
        "NGramHashMapping", "com.microsoft",
        {"input_ids", "multipliers", "vocab_sizes", "past_tokens", "head_offsets", "eos_id"},
        {"ngram_ids", "present_tokens"},
        {{"max_ngram_size", spec.max_ngram_size},
         {"n_head_per_ngram", spec.n_head_per_ngram},
         {"pad_id", spec.pad_id},
         {"reset_on_eos", 1}}));
  }
  if (spec.add_zero_points) {
    nodes.push_back(MakeNodeProto(
        "GatherBlockQuantized", "com.microsoft",
        {"table_weight", "ngram_ids", "weight_scale", "zero_points"},
        {"gathered"},
        {{"gather_axis", 0}, {"quantize_axis", 1}, {"block_size", 0}}));
  } else {
    nodes.push_back(MakeNodeProto(
        "GatherBlockQuantized", "com.microsoft",
        {"table_weight", "ngram_ids", "weight_scale"},
        {"gathered"},
        {{"gather_axis", 0}, {"quantize_axis", 1}, {"block_size", 0}}));
  }
  nodes.push_back(MakeNodeProto(
      "Cast", "", {spec.mismatch_cast_input ? "wrong_input" : "gathered"}, {"cast_out"}, {{"to", 10}}));
  if (spec.duplicate_cast) {
    nodes.push_back(MakeNodeProto("Cast", "", {"cast_out"}, {"cast_out_2"}, {{"to", 10}}));
  }
  nodes.push_back(MakeNodeProto("Reshape", "", {"cast_out", "reshape_shape"}, {"engram_embeddings"}, {}));

  const auto model_bytes = WrapModelProto(nodes, inits);
  WriteBinaryFile(dir / onnx_name, model_bytes);
}

}  // namespace

TEST(VarlenDecoderIOTest, FastCpuEngramSupportsInlineAndExternalMetadataInitializers) {
  ScopedEnvVar env_enable("ORTGENAI_FAST_ENGRAM", "true");
  ScopedTestDir dir("engram_fast_path_meta_test_tmp");

  SyntheticEngramSpec inline_spec;
  std::vector<uint8_t> table_inline;
  WriteSyntheticEngramModel(dir.path, "inline.onnx", inline_spec, table_inline);

  SyntheticEngramSpec ext_spec = inline_spec;
  ext_spec.external_metadata = true;
  std::vector<uint8_t> table_ext;
  WriteSyntheticEngramModel(dir.path, "external.onnx", ext_spec, table_ext);

  const int64_t expected_width = (inline_spec.max_ngram_size - 1) * inline_spec.n_head_per_ngram * inline_spec.row_width;
  auto inline_handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "inline.onnx", expected_width, 2);
  auto ext_handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "external.onnx", expected_width, 2);
  ASSERT_NE(inline_handle, nullptr);
  ASSERT_NE(ext_handle, nullptr);

  const std::vector<FastCpuEngramTestRequest> requests{
      {{10, 99, 25}, {3, 7, 10, 99, 25}, 2},
      {{42}, {1, 2, 42}, 2},
  };
  constexpr size_t kTotalTokens = 4;
  std::vector<uint8_t> out_inline_cold(kTotalTokens * static_cast<size_t>(expected_width) * sizeof(uint16_t), 0);
  std::vector<uint8_t> out_inline_warm(out_inline_cold.size(), 0);
  std::vector<uint8_t> out_external(out_inline_cold.size(), 0);
  std::vector<int64_t> present_inline(requests.size() * 2, -1);
  std::vector<int64_t> present_external(requests.size() * 2, -1);

  inline_handle->Run(requests, out_inline_cold, present_inline, 2, inline_spec.pad_id);
  inline_handle->Run(requests, out_inline_warm, present_inline, 2, inline_spec.pad_id);
  ext_handle->Run(requests, out_external, present_external, 2, ext_spec.pad_id);

  // Cold miss, warm cache hit, and external-metadata model must all be bit-for-bit identical.
  EXPECT_EQ(out_inline_cold, out_inline_warm);
  EXPECT_EQ(out_inline_cold, out_external);
  EXPECT_EQ(present_inline, (std::vector<int64_t>{99, 25, 2, 42}));
  EXPECT_EQ(present_external, present_inline);
  // Sanity-check that non-zero embeddings were produced.
  EXPECT_TRUE(std::any_of(out_inline_cold.begin(), out_inline_cold.end(), [](uint8_t b) { return b != 0; }));
}

TEST(VarlenDecoderIOTest, FastCpuEngramRejectsTraversalInvalidMetadataBadWiringAndEnvDisable) {
  ScopedTestDir dir("engram_fast_path_reject_test_tmp");
  ScopedTestDir outside_dir("engram_fast_path_outside_test_tmp");

  SyntheticEngramSpec base;
  const int64_t width = (base.max_ngram_size - 1) * base.n_head_per_ngram * base.row_width;
  std::vector<uint8_t> table;

  // Env var parsing: strict GetEnv boolean ("0"/"false" disable, "1"/"true" enable,
  // anything else throws std::invalid_argument); strict uint64 cache rows.
  {
    WriteSyntheticEngramModel(dir.path, "valid.onnx", base, table);
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "0");
      std::string reason;
      EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2, &reason), nullptr);
      EXPECT_EQ(reason, "disabled by ORTGENAI_FAST_ENGRAM");
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "false");
      std::string reason;
      EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2, &reason), nullptr);
      EXPECT_EQ(reason, "disabled by ORTGENAI_FAST_ENGRAM");
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "FALSE");
      EXPECT_THROW(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2),
                   std::invalid_argument);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "off");
      EXPECT_THROW(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2),
                   std::invalid_argument);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "true");
      ScopedEnvVar cache_bad("ORTGENAI_ENGRAM_CACHE_ROWS", "not-a-number");
      EXPECT_THROW(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2),
                   std::invalid_argument);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "true");
      ScopedEnvVar cache_neg("ORTGENAI_ENGRAM_CACHE_ROWS", "-1");
      EXPECT_THROW(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2),
                   std::invalid_argument);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "true");
      ScopedEnvVar cache_zero("ORTGENAI_ENGRAM_CACHE_ROWS", "0");
      auto handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2);
      ASSERT_NE(handle, nullptr);
      EXPECT_EQ(handle->CacheCapacityRows(), 0u);
      EXPECT_EQ(handle->CacheBytes(), 0u);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "true");
      auto handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2);
      ASSERT_NE(handle, nullptr);
      // Small synthetic table (128 rows) must not over-allocate beyond num_rows.
      EXPECT_LE(handle->CacheCapacityRows(), 128u);
      EXPECT_GT(handle->CacheCapacityRows(), 0u);
      EXPECT_LE(handle->CacheBytes(), 32u * 1024u * 1024u);
    }
    {
      ScopedEnvVar env("ORTGENAI_FAST_ENGRAM", "true");
      ScopedEnvVar cache_huge("ORTGENAI_ENGRAM_CACHE_ROWS", "999999999");
      auto handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "valid.onnx", width, 2);
      ASSERT_NE(handle, nullptr);
      EXPECT_LE(handle->CacheCapacityRows(), 128u);
      EXPECT_LE(handle->CacheBytes(), 512u * 1024u * 1024u);
    }
  }

  ScopedEnvVar env_on("ORTGENAI_FAST_ENGRAM", "true");

  // Path traversal: ".." relative escape, absolute path, and symlink escaping config_dir.
  {
    WriteBinaryFile(outside_dir.path / "secret.bin", std::vector<uint8_t>(512, 0x38u));
    auto spec_dotdot = base;
    spec_dotdot.weight_location = "../engram_fast_path_outside_test_tmp/secret.bin";
    WriteSyntheticEngramModel(dir.path, "dotdot.onnx", spec_dotdot, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "dotdot.onnx", width, 2), nullptr);

    auto spec_abs = base;
    spec_abs.weight_location = (outside_dir.path / "secret.bin").string();
    WriteSyntheticEngramModel(dir.path, "abs.onnx", spec_abs, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "abs.onnx", width, 2), nullptr);

    std::error_code ec;
    std::filesystem::create_symlink(outside_dir.path / "secret.bin", dir.path / "escape_link.bin", ec);
    if (!ec) {
      auto spec_link = base;
      spec_link.weight_location = "escape_link.bin";
      WriteSyntheticEngramModel(dir.path, "symlink.onnx", spec_link, table);
      EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "symlink.onnx", width, 2), nullptr);
    }
  }

  // Invalid vocab_sizes (<= 0), wrong data_type, truncated external data file.
  {
    auto spec_zero_vocab = base;
    spec_zero_vocab.vocab_sizes[2] = 0;
    WriteSyntheticEngramModel(dir.path, "zero_vocab.onnx", spec_zero_vocab, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "zero_vocab.onnx", width, 2), nullptr);

    auto spec_neg_vocab = base;
    spec_neg_vocab.vocab_sizes[1] = -3;
    WriteSyntheticEngramModel(dir.path, "neg_vocab.onnx", spec_neg_vocab, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "neg_vocab.onnx", width, 2), nullptr);

    auto spec_neg_offset = base;
    spec_neg_offset.head_offsets[1] = -1;
    WriteSyntheticEngramModel(dir.path, "neg_offset.onnx", spec_neg_offset, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "neg_offset.onnx", width, 2), nullptr);

    auto spec_overflow_offset = base;
    spec_overflow_offset.head_offsets[2] =
        std::numeric_limits<int64_t>::max() - spec_overflow_offset.vocab_sizes[2] + 1;
    WriteSyntheticEngramModel(dir.path, "overflow_offset.onnx", spec_overflow_offset, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "overflow_offset.onnx", width, 2), nullptr);

    auto spec_bad_vocab_type = base;
    spec_bad_vocab_type.vocab_data_type = 1;  // FLOAT instead of INT64
    WriteSyntheticEngramModel(dir.path, "bad_vocab_type.onnx", spec_bad_vocab_type, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "bad_vocab_type.onnx", width, 2), nullptr);

    auto spec_bad_scale_type = base;
    spec_bad_scale_type.scale_data_type = 7;  // INT64 instead of FLOAT
    WriteSyntheticEngramModel(dir.path, "bad_scale_type.onnx", spec_bad_scale_type, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "bad_scale_type.onnx", width, 2), nullptr);

    auto spec_trunc = base;
    spec_trunc.truncate_weights_file = true;
    WriteSyntheticEngramModel(dir.path, "trunc.onnx", spec_trunc, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "trunc.onnx", width, 2), nullptr);
  }

  // Invalid graph wiring: zero_points, segment_ids, duplicate Cast, mismatched Cast input.
  {
    auto spec_zp = base;
    spec_zp.add_zero_points = true;
    WriteSyntheticEngramModel(dir.path, "zp.onnx", spec_zp, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "zp.onnx", width, 2), nullptr);

    auto spec_seg = base;
    spec_seg.add_segment_ids = true;
    WriteSyntheticEngramModel(dir.path, "seg.onnx", spec_seg, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "seg.onnx", width, 2), nullptr);

    auto spec_dup = base;
    spec_dup.duplicate_cast = true;
    WriteSyntheticEngramModel(dir.path, "dup.onnx", spec_dup, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "dup.onnx", width, 2), nullptr);

    auto spec_cast = base;
    spec_cast.mismatch_cast_input = true;
    WriteSyntheticEngramModel(dir.path, "cast.onnx", spec_cast, table);
    EXPECT_EQ(FastCpuEngramTestHandle::TryCreate(dir.path.string(), "cast.onnx", width, 2), nullptr);
  }
}

TEST(VarlenDecoderIOTest, FastCpuEngramChecksRunBoundsAndDoesNotPoisonCacheOnReadError) {
  ScopedEnvVar env_on("ORTGENAI_FAST_ENGRAM", "true");
  ScopedTestDir dir("engram_fast_path_io_test_tmp");

  SyntheticEngramSpec spec;
  const int64_t width = (spec.max_ngram_size - 1) * spec.n_head_per_ngram * spec.row_width;
  std::vector<uint8_t> table;
  WriteSyntheticEngramModel(dir.path, "model.onnx", spec, table);

  // Save valid weights file bytes so we can truncate and later restore it.
  std::vector<uint8_t> valid_weights_file;
  {
    std::ifstream in(dir.path / "weights.bin", std::ios::binary | std::ios::ate);
    ASSERT_TRUE(in.good());
    const auto sz = in.tellg();
    valid_weights_file.resize(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(valid_weights_file.data()), sz);
  }

  auto handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "model.onnx", width, 2);
  ASSERT_NE(handle, nullptr);

  const std::vector<FastCpuEngramTestRequest> req{{{5, 6}, {1, 2, 5, 6}, 2}};
  const size_t expected_bytes = 2 * static_cast<size_t>(width) * sizeof(uint16_t);
  std::vector<uint8_t> out(expected_bytes, 0);
  std::vector<int64_t> present(2, 0);

  // Bounds validation failures.
  {
    std::vector<uint8_t> small_out(expected_bytes - 2, 0);
    EXPECT_THROW(handle->Run(req, small_out, present, 2, 0), std::runtime_error);

    std::vector<int64_t> small_present(1, 0);
    EXPECT_THROW(handle->Run(req, out, small_present, 2, 0), std::runtime_error);

    EXPECT_THROW(handle->Run(req, out, present, 1, 0), std::runtime_error);

    const std::vector<FastCpuEngramTestRequest> bad_processed{{{5}, {1, 2}, 5}};
    EXPECT_THROW(handle->Run(bad_processed, out, present, 2, 0), std::runtime_error);
  }

  // Runtime pread EOF must throw and MUST NOT poison the row cache.
  std::filesystem::resize_file(dir.path / "weights.bin", 0);
  EXPECT_THROW(handle->Run(req, out, present, 2, 0), std::runtime_error);

  // Restore the weights file and verify subsequent Run succeeds with real (non-zero) data.
  WriteBinaryFile(dir.path / "weights.bin", valid_weights_file);
  std::fill(out.begin(), out.end(), 0);
  ASSERT_NO_THROW(handle->Run(req, out, present, 2, 0));
  EXPECT_TRUE(std::any_of(out.begin(), out.end(), [](uint8_t b) { return b != 0; }));
}

TEST(VarlenDecoderIOTest, FastCpuEngramConfigGatingRespectsExplicitSessionAndRunOverrides) {
  auto make_base_config = []() {
    Config cfg;
    cfg.config_path = fs::path{"/tmp/qwen4-model"};
    cfg.model.engram.filename = "engram.onnx";
    Config::SessionOptions engram_opts;
    Config::ProviderOptions cpu_po;
    cpu_po.name = "cpu";
    engram_opts.provider_options.push_back(std::move(cpu_po));
    cfg.model.engram.session_options = std::move(engram_opts);
    return cfg;
  };

  // Default Qwen4 CPU Engram config must allow the fast path.
  EXPECT_TRUE(FastCpuEngramTestHandle::CanUseDiskFastPath(make_base_config()));

  // Non-empty engram.run_options must disable the fast path with a specific reason.
  {
    auto cfg = make_base_config();
    cfg.model.engram.run_options = Config::RunOptions{{"run.tag", "engram"}};
    std::string reason;
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg, &reason));
    EXPECT_NE(reason.find("run_options"), std::string::npos);
  }

  // Non-CPU provider or non-empty provider options must disable the fast path.
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->providers = {"CPUExecutionProvider"};
    EXPECT_TRUE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
    cfg.model.engram.session_options->providers = {"cuda"};
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->provider_options[0].name = "MLXExecutionProvider";
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->provider_options[0].options.push_back({"use_arena", "0"});
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }

  // Custom ops, profiling, and explicit engram config_entries must disable the fast path.
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->custom_ops_library = "libcustom.dylib";
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->custom_ops_libraries = {"libcustom.dylib"};
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->enable_profiling = "engram_profile";
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options->config_entries.push_back({"session.layer_assignment_settings", "cpu(=x)"});
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }

  // Unset engram.session_options inheriting non-CPU decoder provider must disable the fast path.
  {
    auto cfg = make_base_config();
    cfg.model.engram.session_options.reset();
    Config::ProviderOptions mlx_po;
    mlx_po.name = "MLXExecutionProvider";
    cfg.model.decoder.session_options.provider_options.push_back(std::move(mlx_po));
    EXPECT_FALSE(FastCpuEngramTestHandle::CanUseDiskFastPath(cfg));
  }
}

TEST(VarlenDecoderIOTest, FastCpuEngramMatchesIndependentReferenceAcrossChunkingEosHashWrapAndFp8EdgeValues) {
  ScopedEnvVar env_on("ORTGENAI_FAST_ENGRAM", "true");
  ScopedTestDir dir("engram_fast_path_ref_parity_test_tmp");

  SyntheticEngramSpec spec;
  spec.max_ngram_size = 3;
  spec.n_head_per_ngram = 2;
  spec.num_rows = 40;
  spec.row_width = 8;
  spec.pad_id = 7;
  spec.eos_id = 99;
  // Large 64-bit multipliers that exercise signed int64 multiplication wrap and negative modulo fixup.
  spec.multipliers = {0x517cc1b727220a95LL, 0x2545f4914f6cdd1dLL, -0x3f50624dd2f1a9fcLL};
  spec.vocab_sizes = {9, 11, 7, 13};
  spec.head_offsets = {0, 9, 20, 27};
  spec.scale = 0.375f;

  // Populate table with explicit FP8 E4M3FN edge values across rows (0, -0, subnormals, normals, max, NaN).
  std::vector<uint8_t> table;
  WriteSyntheticEngramModel(dir.path, "ref.onnx", spec, table);
  constexpr std::array<uint8_t, 12> kFp8EdgeBytes{
      0x00u, 0x80u, 0x01u, 0x07u, 0x08u, 0x38u, 0x7Eu, 0xFEu, 0x7Fu, 0xFFu, 0x40u, 0xC0u};
  for (size_t i = 0; i < table.size(); ++i) {
    table[i] = kFp8EdgeBytes[(i * 5u + i / static_cast<size_t>(spec.row_width)) % kFp8EdgeBytes.size()];
  }
  {
    std::vector<uint8_t> weight_file_bytes(64, 0xAAu);
    weight_file_bytes.insert(weight_file_bytes.end(), table.begin(), table.end());
    WriteBinaryFile(dir.path / "weights.bin", weight_file_bytes);
  }

  const int64_t num_heads = (spec.max_ngram_size - 1) * spec.n_head_per_ngram;
  const int64_t width = num_heads * spec.row_width;
  auto handle = FastCpuEngramTestHandle::TryCreate(dir.path.string(), "ref.onnx", width, 2);
  ASSERT_NE(handle, nullptr);

  // Independent FP8 E4M3FN -> FP32 -> scaled FP16 oracle.
  auto ref_fp8_to_f32 = [](uint8_t b) -> float {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float mag = (exp == 0u) ? std::ldexp(static_cast<float>(mant), -9)
                            : std::ldexp(static_cast<float>(8u + mant), static_cast<int>(exp) - 10);
    return sign ? -mag : mag;
  };
  auto ref_f32_to_f16 = [](float x) -> uint16_t {
    uint16_t out = 0;
    ConvertFloat32ToFloat16(&x, &out, 1);
    return out;
  };

  // Multi-request batch exercising:
  // 0) First chunk (processed=0, left-padded with pad_id) with embedded EOS reset
  // 1) Short history (processed=1 < state_length=2) with large token IDs triggering int64 wrap
  // 2) Full history (processed=4 >= state_length=2) with EOS in past history window
  const std::vector<FastCpuEngramTestRequest> requests{
      {{1000003, 99, 500000001, 42}, {1000003, 99, 500000001, 42}, 0},
      {{2147483647, -12345}, {987654321, 2147483647, -12345}, 1},
      {{77, 88}, {11, 22, 99, 33, 77, 88}, 4},
  };
  size_t total_tokens = 0;
  for (const auto& r : requests) total_tokens += r.tokens.size();

  std::vector<uint16_t> expected_fp16(total_tokens * static_cast<size_t>(width), 0);
  std::vector<int64_t> expected_present(requests.size() * 2, 0);

  size_t tok_off = 0;
  for (size_t r_idx = 0; r_idx < requests.size(); ++r_idx) {
    const auto& req = requests[r_idx];
    const int64_t state_len = spec.max_ngram_size - 1;
    std::vector<int64_t> combined(static_cast<size_t>(state_len) + req.tokens.size(), spec.pad_id);
    const int64_t avail = std::min<int64_t>(state_len, req.processed);
    for (int64_t j = 0; j < avail; ++j) {
      combined[static_cast<size_t>(state_len - avail + j)] =
          static_cast<int64_t>(req.history[static_cast<size_t>(req.processed - avail + j)]);
    }
    for (size_t t = 0; t < req.tokens.size(); ++t) {
      combined[static_cast<size_t>(state_len) + t] = static_cast<int64_t>(req.tokens[t]);
    }
    for (int64_t j = 0; j < state_len; ++j) {
      expected_present[r_idx * 2 + static_cast<size_t>(j)] =
          combined[combined.size() - static_cast<size_t>(state_len) + static_cast<size_t>(j)];
    }

    for (size_t t = 0; t < req.tokens.size(); ++t) {
      const int64_t idx = state_len + static_cast<int64_t>(t);
      int64_t last_reset = -(state_len + 2);
      for (int64_t j = idx - 1; j >= idx - state_len && j >= 0; --j) {
        if (combined[static_cast<size_t>(j)] == spec.eos_id) {
          last_reset = j;
          break;
        }
      }
      for (int64_t n = 2; n <= spec.max_ngram_size; ++n) {
        uint64_t mix = 0;
        for (int64_t k = 0; k < n; ++k) {
          const int64_t src = idx - k;
          const int64_t tok = (last_reset >= src) ? spec.eos_id : combined[static_cast<size_t>(src)];
          const uint64_t prod = static_cast<uint64_t>(tok) * static_cast<uint64_t>(spec.multipliers[static_cast<size_t>(k)]);
          mix = (k == 0) ? prod : (mix ^ prod);
        }
        const int64_t smix = static_cast<int64_t>(mix);
        for (int64_t h = 0; h < spec.n_head_per_ngram; ++h) {
          const int64_t oh = (n - 2) * spec.n_head_per_ngram + h;
          const int64_t vsz = spec.vocab_sizes[static_cast<size_t>(oh)];
          int64_t rem = smix % vsz;
          if (rem < 0) rem += vsz;
          const int64_t row = rem + spec.head_offsets[static_cast<size_t>(oh)];
          ASSERT_GE(row, 0);
          ASSERT_LT(row, spec.num_rows);
          for (int64_t j = 0; j < spec.row_width; ++j) {
            const uint8_t fp8 = table[static_cast<size_t>(row * spec.row_width + j)];
            const size_t dst = ((tok_off + t) * static_cast<size_t>(num_heads) + static_cast<size_t>(oh)) *
                                   static_cast<size_t>(spec.row_width) +
                               static_cast<size_t>(j);
            expected_fp16[dst] = ref_f32_to_f16(ref_fp8_to_f32(fp8) * spec.scale);
          }
        }
      }
    }
    tok_off += req.tokens.size();
  }

  std::vector<uint8_t> out_cold(expected_fp16.size() * sizeof(uint16_t), 0);
  std::vector<uint8_t> out_warm(expected_fp16.size() * sizeof(uint16_t), 0);
  std::vector<int64_t> present_cold(requests.size() * 2, -1);
  std::vector<int64_t> present_warm(requests.size() * 2, -1);
  handle->Run(requests, out_cold, present_cold, 2, spec.pad_id);
  handle->Run(requests, out_warm, present_warm, 2, spec.pad_id);

  EXPECT_EQ(present_cold, expected_present);
  EXPECT_EQ(present_warm, expected_present);
  EXPECT_EQ(out_cold, out_warm);
  for (size_t i = 0; i < expected_fp16.size(); ++i) {
    uint16_t actual = 0;
    std::memcpy(&actual, out_cold.data() + i * sizeof(uint16_t), sizeof(uint16_t));
    const uint16_t exp = expected_fp16[i];
    const bool exp_nan = ((exp & 0x7C00u) == 0x7C00u) && ((exp & 0x03FFu) != 0u);
    const bool act_nan = ((actual & 0x7C00u) == 0x7C00u) && ((actual & 0x03FFu) != 0u);
    if (exp_nan) {
      EXPECT_TRUE(act_nan) << "index " << i;
    } else {
      EXPECT_EQ(actual, exp) << "index " << i;
    }
  }
}
#endif

}  // namespace
}  // namespace test
}  // namespace Generators
