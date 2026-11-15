// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include "engine_test_doubles.h"
#include "engine_test_helpers.h"
#include "telemetry/engine_telemetry.h"
#include "telemetry/telemetry.h"

#if defined(ORTGENAI_ENABLE_TELEMETRY)

namespace Generators::test {
namespace {

struct CapturedTurn {
  uint32_t request_id;
  EngineRequestInfo info;
};

std::vector<CapturedTurn> captured_turns;

class EngineTurnTelemetryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    captured_turns.clear();
    EngineRequestTelemetry::SetFinalizeCallbackForTest(
        [](uint32_t, uint32_t, uint32_t request_id, const EngineRequestInfo& info, int64_t) {
          captured_turns.push_back({request_id, info});
        });
  }

  void TearDown() override {
    EngineRequestTelemetry::SetFinalizeCallbackForTest(nullptr);
  }
};

TEST_F(EngineTurnTelemetryTest, StaticAndDynamicTurnsHaveIndependentCommittedMetrics) {
  for (bool dynamic : {false, true}) {
    auto model = LoadDummyDecoderModel();
    const int32_t token = EosToken(*model) == 5 ? 6 : 5;
    auto engine = dynamic ? MakeDoublesEngine(model, 2, token)
                          : MakeStaticDoublesEngine(model, 2, token);
    auto request = engine.engine->CreateRequest();
    TurnOptions options;
    options.max_generated_tokens = 1;
    const std::array<int32_t, 3> prompt{10, 11, 12};
    const size_t initial_events = captured_turns.size();
    request->BeginTurn(prompt, options);
    RunOne(*engine.engine);
    ASSERT_TRUE(request->IsTurnComplete());
    EXPECT_EQ(captured_turns.size(), initial_events);
    request->BeginTurn(std::array<int32_t, 1>{13}, options);
    ASSERT_EQ(captured_turns.size(), initial_events + 1);
    const auto first = captured_turns.back();
    EXPECT_EQ(first.info.prompt_tokens, 3);
    EXPECT_EQ(first.info.generated_tokens, 1);
    EXPECT_EQ(first.info.step_count, 1);
    EXPECT_DOUBLE_EQ(first.info.average_batch_size, 1.0);
    EXPECT_EQ(first.info.dynamic_batching, dynamic);
    EXPECT_EQ(first.info.outcome, "completed");
    RunOne(*engine.engine);
    ASSERT_TRUE(request->IsTurnComplete());
    request->Close();
    ASSERT_EQ(captured_turns.size(), initial_events + 2);
    const auto& second = captured_turns.back();
    EXPECT_NE(first.request_id, second.request_id);
    EXPECT_EQ(second.info.prompt_tokens, 1);
    EXPECT_EQ(second.info.generated_tokens, 1);
    EXPECT_EQ(second.info.step_count, 1);
  }
}

TEST_F(EngineTurnTelemetryTest, RolledBackStepsDoNotEnterTurnAggregates) {
  auto model = LoadDummyDecoderModel();
  auto engine = MakeDoublesEngine(model, 2, EosToken(*model));
  const std::array<int32_t, 3> prompt{10, 11, 12};
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetNextFailure(ScriptedExecutionFailure::CapacityExceeded);
  EXPECT_EQ(RunOne(*engine.engine).flags, EngineEventFlagCapacityBlocked);
  EXPECT_TRUE(captured_turns.empty());
  RunOne(*engine.engine);
  ASSERT_TRUE(request->IsTurnComplete());
  request->Close();
  ASSERT_EQ(captured_turns.size(), 1U);
  EXPECT_EQ(captured_turns[0].info.step_count, 1);
  EXPECT_EQ(captured_turns[0].info.generated_tokens, 0);
  EXPECT_EQ(captured_turns[0].info.outcome, "completed");
}

TEST_F(EngineTurnTelemetryTest, CompletedRowsDoNotInflateActiveBatchMetrics) {
  for (bool dynamic : {false, true}) {
    auto model = LoadDummyDecoderModel();
    const int32_t token = EosToken(*model) == 5 ? 6 : 5;
    auto engine = dynamic ? MakeDoublesEngine(model, 2, token)
                          : MakeStaticDoublesEngine(model, 2, token);
    const std::array<int32_t, 3> prompt{10, 11, 12};
    TurnOptions options;
    options.max_generated_tokens = 1;
    auto first = CreateRequestWithPrompt(engine.engine, prompt, options);
    options.max_generated_tokens = 2;
    auto second = CreateRequestWithPrompt(engine.engine, prompt, options);
    std::array<EngineEvent, 8> events;
    engine.engine->Run(events);
    ASSERT_TRUE(first->IsTurnComplete());
    ASSERT_FALSE(second->IsTurnComplete());
    engine.engine->Run(events);
    ASSERT_TRUE(second->IsTurnComplete());
    first->Close();
    EXPECT_DOUBLE_EQ(captured_turns.back().info.average_batch_size, 2.0);
    EXPECT_EQ(captured_turns.back().info.step_count, 1);
    second->Close();
    EXPECT_DOUBLE_EQ(captured_turns.back().info.average_batch_size, 1.5);
    EXPECT_EQ(captured_turns.back().info.step_count, 2);
    EXPECT_EQ(captured_turns.back().info.max_batch_size, 2);
  }
}

TEST_F(EngineTurnTelemetryTest, CancellationAndFailedTurnsRetainTheirTerminalOutcome) {
  auto model = LoadDummyDecoderModel();
  auto engine = MakeDoublesEngine(model, 2, EosToken(*model));
  const std::array<int32_t, 3> prompt{10, 11, 12};
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  ASSERT_TRUE(request->Cancel(request->CurrentTurnId()));
  EXPECT_TRUE(captured_turns.empty());
  request->Close();
  ASSERT_EQ(captured_turns.size(), 1U);
  EXPECT_EQ(captured_turns.back().info.outcome, "canceled");

  auto failed = CreateRequestWithPrompt(engine.engine, prompt);
  engine.executor->SetNextFailure(ScriptedExecutionFailure::Fatal);
  EXPECT_NE(RunOne(*engine.engine).flags & EngineEventFlagFailed, 0U);
  failed->Close();
  ASSERT_EQ(captured_turns.size(), 2U);
  EXPECT_EQ(captured_turns.back().info.outcome, "failed");
}

TEST_F(EngineTurnTelemetryTest, EngineTeardownFinalizesAnActiveTurnAsAbandoned) {
  auto model = LoadDummyDecoderModel();
  auto engine = MakeDoublesEngine(model, 2, EosToken(*model));
  const std::array<int32_t, 3> prompt{10, 11, 12};
  auto request = CreateRequestWithPrompt(engine.engine, prompt);
  engine.engine.reset();
  ASSERT_EQ(captured_turns.size(), 1U);
  EXPECT_EQ(captured_turns.back().info.outcome, "abandoned");
  EXPECT_EQ(captured_turns.back().info.generated_tokens, 0);
  request->Close();
  EXPECT_EQ(captured_turns.size(), 1U);
}

}  // namespace
}  // namespace Generators::test

#endif
