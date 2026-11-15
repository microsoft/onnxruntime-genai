// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include "telemetry/engine_telemetry.h"
#include "telemetry/sha256.h"
#include "telemetry/telemetry.h"

#if defined(ORTGENAI_ENABLE_TELEMETRY)

#include <new>
#include <optional>
#include <string>

namespace Generators::test {

namespace {

TEST(TelemetryHashTest, SharedDeviceIdUsesUnsaltedSha256) {
  EXPECT_EQ(TelemetryInternal::Sha256::HashStringHex(""),
            "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855");
  EXPECT_EQ(TelemetryInternal::Sha256::HashStringHex("abc"),
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD");
  EXPECT_EQ(TelemetryInternal::Sha256::HashStringHex("01234567-89ab-4def-8123-456789abcdef"),
            "6225BD190D6CCF87766A49C9986D174DEF3391FE175A61525E49A1D2334D6A43");
}

struct CapturedEngineRequest {
  uint32_t session_id{};
  uint32_t engine_id{};
  uint32_t request_id{};
  EngineRequestInfo info;
  std::string outcome;
  int64_t end_timestamp_ms{};
};

std::optional<CapturedEngineRequest> g_capture;
size_t g_capture_count{};

void CaptureEngineRequest(uint32_t session_id, uint32_t engine_id, uint32_t request_id,
                          const EngineRequestInfo& info, int64_t end_timestamp_ms) {
  g_capture = CapturedEngineRequest{
      session_id,
      engine_id,
      request_id,
      info,
      std::string{info.outcome},
      end_timestamp_ms,
  };
  g_capture->info.outcome = g_capture->outcome;
  ++g_capture_count;
}

class EngineTelemetryTests : public ::testing::Test {
 protected:
  void SetUp() override {
    g_capture.reset();
    g_capture_count = 0;
    EngineRequestTelemetry::SetFinalizeCallbackForTest(CaptureEngineRequest);
  }

  void TearDown() override {
    EngineRequestTelemetry::SetFinalizeCallbackForTest(nullptr);
  }
};

TEST_F(EngineTelemetryTests, CompletedRequestAggregatesMetricsOnce) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(7, 11, true, 10);
  telemetry.OnScheduled();
  telemetry.OnStep(1, 3, false);
  telemetry.OnStep(4, 2, true);
  telemetry.OnRemoved(true);

  ASSERT_TRUE(g_capture.has_value());
  EXPECT_EQ(g_capture_count, 1U);
  EXPECT_EQ(g_capture->session_id, 7U);
  EXPECT_EQ(g_capture->engine_id, 11U);
  EXPECT_NE(g_capture->request_id, 0U);
  EXPECT_TRUE(g_capture->info.dynamic_batching);
  EXPECT_EQ(g_capture->info.prompt_tokens, 10);
  EXPECT_EQ(g_capture->info.generated_tokens, 4);
  EXPECT_EQ(g_capture->info.step_count, 2);
  EXPECT_DOUBLE_EQ(g_capture->info.average_batch_size, 2.5);
  EXPECT_EQ(g_capture->info.max_batch_size, 3);
  EXPECT_EQ(g_capture->outcome, "completed");
  EXPECT_GE(g_capture->info.queue_time_ms, 0.0);
  EXPECT_GE(g_capture->info.time_to_first_token_ms, g_capture->info.queue_time_ms);
  EXPECT_GE(g_capture->info.total_time_ms, g_capture->info.time_to_first_token_ms);
  EXPECT_GT(g_capture->end_timestamp_ms, 0);
}

TEST_F(EngineTelemetryTests, ExplicitRemovalIsNotAbandonment) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(1, 2, false, 5);
  telemetry.OnScheduled();
  telemetry.OnStep(1, 1, false);
  telemetry.OnRemoved(false);

  ASSERT_TRUE(g_capture.has_value());
  EXPECT_EQ(g_capture_count, 1U);
  EXPECT_EQ(g_capture->outcome, "removed");
  EXPECT_FALSE(g_capture->info.dynamic_batching);
  EXPECT_EQ(g_capture->info.generated_tokens, 1);
}

TEST_F(EngineTelemetryTests, DestructionWithoutRemovalIsAbandoned) {
  {
    EngineRequestTelemetry telemetry;
    telemetry.Begin(1, 2, false, 5);
    telemetry.OnScheduled();
    telemetry.OnStep(1, 1, false);
  }

  ASSERT_TRUE(g_capture.has_value());
  EXPECT_EQ(g_capture_count, 1U);
  EXPECT_EQ(g_capture->outcome, "abandoned");
}

TEST_F(EngineTelemetryTests, NewTurnFlushesPriorTurnAndResetsCounters) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(1, 2, true, 5);
  telemetry.OnScheduled();
  telemetry.OnStep(3, 2, true);
  EXPECT_EQ(g_capture_count, 0U);
  telemetry.Begin(1, 2, true, 2);
  ASSERT_TRUE(g_capture.has_value());
  const auto first_id = g_capture->request_id;
  EXPECT_EQ(g_capture->info.prompt_tokens, 5);
  EXPECT_EQ(g_capture->info.generated_tokens, 3);
  EXPECT_EQ(g_capture->outcome, "completed");
  telemetry.OnScheduled();
  telemetry.OnStep(1, 1, true);
  telemetry.OnRemoved(true);
  ASSERT_EQ(g_capture_count, 2U);
  EXPECT_NE(g_capture->request_id, first_id);
  EXPECT_EQ(g_capture->info.prompt_tokens, 2);
  EXPECT_EQ(g_capture->info.generated_tokens, 1);
  EXPECT_EQ(g_capture->info.step_count, 1);
  EXPECT_DOUBLE_EQ(g_capture->info.average_batch_size, 1.0);
}

TEST_F(EngineTelemetryTests, PrefillWithoutTokensDoesNotRecordFirstToken) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(1, 2, false, 5);
  telemetry.OnScheduled();
  telemetry.OnStep(0, 1, false);
  telemetry.OnCanceled();
  EXPECT_EQ(g_capture_count, 0U);
  telemetry.OnRemoved(false);
  ASSERT_TRUE(g_capture.has_value());
  EXPECT_EQ(g_capture->outcome, "canceled");
  EXPECT_EQ(g_capture->info.generated_tokens, 0);
  EXPECT_DOUBLE_EQ(g_capture->info.time_to_first_token_ms, 0.0);
}

TEST_F(EngineTelemetryTests, FailedTurnKeepsItsOutcomeThroughClose) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(1, 2, false, 5);
  telemetry.OnScheduled();
  telemetry.OnStep(2, 1, false);
  telemetry.OnFailed();
  EXPECT_EQ(g_capture_count, 0U);
  telemetry.OnRemoved(false);
  ASSERT_TRUE(g_capture.has_value());
  EXPECT_EQ(g_capture->outcome, "failed");
  EXPECT_EQ(g_capture->info.generated_tokens, 2);
}

TEST_F(EngineTelemetryTests, ThrowingFinalizerDoesNotBreakCloseOrDuplicateEvents) {
  EngineRequestTelemetry telemetry;
  telemetry.Begin(1, 2, false, 5);
  EngineRequestTelemetry::SetFinalizeCallbackForTest(
      [](uint32_t, uint32_t, uint32_t, const EngineRequestInfo&, int64_t) {
        throw std::bad_alloc{};
      });
  telemetry.OnRemoved(false);
  EngineRequestTelemetry::SetFinalizeCallbackForTest(CaptureEngineRequest);
  telemetry.OnRemoved(false);
  EXPECT_EQ(g_capture_count, 0U);
}

}  // namespace

}  // namespace Generators::test

#endif
