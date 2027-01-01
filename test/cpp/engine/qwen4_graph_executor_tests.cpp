// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Engine-level tests of the static single-slot Qwen3.8-Flash CUDA-graph backend. A scripted device replaces the CUDA
// loop (see qwen4_graph_test_doubles.h); everything else is the real Engine: StaticBatchScheduler, the single-slot
// cache manager, the executor, Request::CommitExternalTokens and the Engine event path. The fixture model is the
// synthetic-paged one because it carries a tiny tokenizer for the stop-string cases (token 5 -> "ST", 6 -> "OP",
// 0/1 special, EOS is 1).

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engine/qwen4_graph_executor.h"
#include "engine_test_doubles.h"
#include "engine_test_helpers.h"
#include "models/qwen4_ort_env.h"
#include "models/qwen4_graph.h"
#include "qwen4_graph_test_doubles.h"

namespace Generators::test {
namespace {

constexpr int32_t kEos = 1;

// A reusable barrier for a fixed number of threads. It gives up (instead of hanging the test) when a peer is gone.
class Rendezvous {
 public:
  explicit Rendezvous(size_t parties) : parties_{parties} {}

  // Blocks until every party has arrived; false when the rendezvous was abandoned or the peers never came.
  bool ArriveAndWait() {
    std::unique_lock<std::mutex> lock{mutex_};
    if (abandoned_) return false;
    const size_t generation = generation_;
    if (++arrived_ == parties_) {
      arrived_ = 0;
      ++generation_;
      cv_.notify_all();
      return true;
    }
    cv_.wait_for(lock, std::chrono::seconds(30), [&] { return generation_ != generation || abandoned_; });
    return generation_ != generation;
  }

  void Abandon() {
    {
      std::lock_guard<std::mutex> lock{mutex_};
      abandoned_ = true;
    }
    cv_.notify_all();
  }

  size_t Completed() {
    std::lock_guard<std::mutex> lock{mutex_};
    return generation_;
  }

 private:
  const size_t parties_;
  std::mutex mutex_;
  std::condition_variable cv_;
  size_t arrived_{};
  size_t generation_{};
  bool abandoned_{};
};

// Sets a process environment variable for its lifetime and restores the previous state: the stand-in for the variable a
// process-wide publication of the prompt length would write.
class ScopedProcessEnv {
 public:
  ScopedProcessEnv(const char* name, const char* value) : name_{name} {
    if (const char* previous = std::getenv(name)) previous_ = previous;
    Write(value);
  }
  ~ScopedProcessEnv() {
    if (previous_) {
      Write(previous_->c_str());
    } else {
      Unset();
    }
  }
  ScopedProcessEnv(const ScopedProcessEnv&) = delete;
  ScopedProcessEnv& operator=(const ScopedProcessEnv&) = delete;

 private:
  void Write(const char* value) const {
#if defined(_WIN32)
    _putenv_s(name_, value);
#else
    setenv(name_, value, 1);
#endif
  }
  void Unset() const {
#if defined(_WIN32)
    _putenv_s(name_, "");  // an empty value removes the variable
#else
    unsetenv(name_);
#endif
  }

  const char* name_;
  std::optional<std::string> previous_;
};

struct Outcome {
  std::vector<int32_t> tokens;
  GenerationFinishReason finish_reason{GenerationFinishReason::None};
  int32_t matched_stop_string_index{-1};
  int32_t terminal_token_id{-1};
  TurnUsage usage{};
  size_t runs{};
  size_t finished_events{};
  uint32_t failure_flags{};
};

class Qwen4GraphEngineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_ = LoadSyntheticPagedModel();
    model_->config_->engine.dynamic_batching.reset();
    model_->config_->model.qwen4_graph.prefill.chunk = 4;
    device_ = std::make_shared<ScriptedQwen4Device>();
  }

  std::shared_ptr<Engine> MakeEngine() {
    return std::make_shared<Engine>(model_, CreateQwen4GraphDependencies(model_, device_));
  }

  static std::vector<int32_t> Prompt(size_t count, int32_t first = 12) {
    std::vector<int32_t> prompt(count);
    for (size_t i = 0; i < count; ++i) prompt[i] = first + static_cast<int32_t>(i % 20);
    return prompt;
  }

  // Runs the Engine until it has no work and returns what `request` produced.
  static Outcome RunToCompletion(Engine& engine, const std::shared_ptr<Request>& request, size_t max_runs = 10000) {
    Outcome outcome;
    std::array<EngineEvent, 8> buffer;
    while (engine.HasPendingRequests()) {
      if (++outcome.runs > max_runs) {
        ADD_FAILURE() << "the Engine did not finish";
        break;
      }
      const size_t count = engine.Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        const EngineEvent& event = buffer[i];
        if (event.request != request) continue;
        if (event.flags & EngineEventFlagToken) outcome.tokens.push_back(event.token);
        if (event.flags & (EngineEventFlagFailed | EngineEventFlagRetryable | EngineEventFlagCapacityBlocked)) {
          outcome.failure_flags |= event.flags;
        }
        if (event.flags & EngineEventFlagTurnFinished) {
          ++outcome.finished_events;
          outcome.finish_reason = event.finish_reason;
          outcome.matched_stop_string_index = event.matched_stop_string_index;
          outcome.terminal_token_id = event.terminal_token_id;
          outcome.usage = event.usage;
        }
      }
    }
    return outcome;
  }

  // The same for several Requests: what each of them produced, in the order given.
  static std::vector<Outcome> RunAllToCompletion(Engine& engine, const std::vector<std::shared_ptr<Request>>& requests,
                                                 size_t max_runs = 10000) {
    std::vector<Outcome> outcomes(requests.size());
    std::array<EngineEvent, 16> buffer;
    for (size_t runs = 0; engine.HasPendingRequests(); ++runs) {
      if (runs >= max_runs) {
        ADD_FAILURE() << "the Engine did not finish";
        break;
      }
      const size_t count = engine.Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        const EngineEvent& event = buffer[i];
        const auto found = std::find(requests.begin(), requests.end(), event.request);
        if (found == requests.end()) continue;
        Outcome& outcome = outcomes[static_cast<size_t>(found - requests.begin())];
        if (event.flags & EngineEventFlagToken) outcome.tokens.push_back(event.token);
        if (event.flags & (EngineEventFlagFailed | EngineEventFlagRetryable | EngineEventFlagCapacityBlocked)) {
          outcome.failure_flags |= event.flags;
        }
        if (event.flags & EngineEventFlagTurnFinished) {
          ++outcome.finished_events;
          outcome.finish_reason = event.finish_reason;
        }
      }
    }
    return outcomes;
  }

  std::vector<int32_t> Expected(size_t first_position, size_t count) const {
    std::vector<int32_t> tokens;
    for (size_t i = 0; i < count; ++i) tokens.push_back(device_->TokenAt(first_position + i));
    return tokens;
  }

  // Runs the Engine until an event reports a failure and returns its error code (nullopt: none did).
  static std::optional<EngineErrorCode> RunUntilFailure(Engine& engine, size_t max_runs = 100) {
    std::array<EngineEvent, 8> buffer;
    for (size_t run = 0; run < max_runs && engine.HasPendingRequests(); ++run) {
      const size_t count = engine.Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        if (buffer[i].flags & EngineEventFlagFailed) return buffer[i].error_code;
      }
    }
    return std::nullopt;
  }

  static TurnOptions Limit(size_t max_generated_tokens) {
    TurnOptions options;
    options.max_generated_tokens = max_generated_tokens;
    return options;
  }

  std::shared_ptr<Request> Begin(Engine& engine, std::span<const int32_t> prompt, size_t max_generated_tokens,
                                 std::optional<size_t> max_session_tokens = std::nullopt) {
    RequestOptions request_options;
    request_options.max_session_tokens = max_session_tokens;
    auto request = engine.CreateRequest(request_options);
    auto options = Limit(max_generated_tokens);
    options.request = request;
    request->BeginTurn(prompt, options);
    return request;
  }

  std::shared_ptr<Request> BeginWithStopString(Engine& engine, std::span<const int32_t> prompt, size_t max_generated_tokens) {
    auto request = engine.CreateRequest();
    auto options = Limit(max_generated_tokens);
    options.request = request;
    options.stop_strings = {"STOP"};
    request->BeginTurn(prompt, options);
    return request;
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<ScriptedQwen4Device> device_;
};

// ---- token path ------------------------------------------------------------------------------

TEST_F(Qwen4GraphEngineTest, GeneratesTheScriptedStreamAndEndsAtTheTurnLimit) {
  auto engine = MakeEngine();
  const auto prompt = Prompt(5);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/7);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 7));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.finished_events, 1u);
  EXPECT_EQ(outcome.usage.prompt_tokens, 5u);
  EXPECT_EQ(outcome.usage.generated_tokens, 7u);
  EXPECT_EQ(request->TokensCpu().size(), 12u);

  // Accept pattern {accept, reject}: tokens 1 | 2 | 1 | 2 | 1 = 7 over 4 cycles; the last cycle was waited for and
  // no further cycle was enqueued.
  EXPECT_EQ(device_->CallCount("wait"), 4u);
  EXPECT_EQ(device_->cycles_enqueued, 4u);
  EXPECT_FALSE(device_->inflight());
  EXPECT_EQ(device_->calls.back(), "advance:0");
  EXPECT_EQ(device_->ingested, prompt);

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 4u);
  EXPECT_EQ(stats.draft_tokens_proposed, 4u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
  EXPECT_EQ(stats.bonus_tokens, 2u);
  EXPECT_EQ(stats.correction_tokens, 2u);
  EXPECT_EQ(stats.tokens_emitted, 7u);
  EXPECT_EQ(stats.acceptance_length_histogram[0], 2u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 2u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 0.5f);
  EXPECT_FLOAT_EQ(stats.avg_draft_tokens_per_round, 1.0f);
}

TEST_F(Qwen4GraphEngineTest, TheTurnLimitCutsAnAcceptedCycleAndEndsTheLoop) {
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);

  const auto outcome = RunToCompletion(*engine, request);

  // First token + the accepted first cycle would commit 3 tokens; only 2 are allowed.
  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(device_->calls.back(), "advance:0");
  EXPECT_FALSE(device_->inflight());
  EXPECT_EQ(engine->GetSpeculativeStats().tokens_discarded, 1u);
}

TEST_F(Qwen4GraphEngineTest, ATurnLimitOfOneEndsOnThePromptPredictionWithoutStartingACycle) {
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/1);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 1));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.finished_events, 1u);
  EXPECT_EQ(device_->cycles_enqueued, 0u);
  EXPECT_EQ(device_->CallCount("wait"), 0u);
  EXPECT_EQ(engine->GetSpeculativeStats().rounds, 0u);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceTokenFirstInACycleEndsTheTurnWithoutBeingDelivered) {
  device_->overrides[6] = kEos;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 1));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcome.usage.generated_tokens, 1u);
  EXPECT_EQ(device_->calls.back(), "advance:0");
  EXPECT_FALSE(device_->inflight());
  EXPECT_EQ(device_->CallCount("wait"), 1u);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.tokens_emitted, 1u);
  EXPECT_EQ(stats.tokens_discarded, 2u);
  EXPECT_EQ(stats.draft_tokens_accepted, 0u);
  EXPECT_EQ(stats.bonus_tokens, 0u);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceTokenSecondInAnAcceptedCycleKeepsTheFirstToken) {
  device_->overrides[7] = kEos;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));  // positions 5 and 6; the EOS at 7 is not delivered
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcome.usage.generated_tokens, 2u);
  EXPECT_EQ(device_->calls.back(), "advance:0");
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.tokens_emitted, 2u);
  EXPECT_EQ(stats.tokens_discarded, 1u);
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_EQ(stats.bonus_tokens, 0u);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceFirstTokenNeverStartsACycle) {
  device_->overrides[5] = kEos;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_TRUE(outcome.tokens.empty());
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcome.finished_events, 1u);
  EXPECT_EQ(device_->CallCount("begin:0"), 1u);
  EXPECT_EQ(device_->CallCount("wait"), 0u);
  EXPECT_EQ(device_->cycles_enqueued, 0u);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.tokens_emitted, 0u);
  EXPECT_EQ(stats.tokens_discarded, 0u);
  EXPECT_EQ(stats.rounds, 0u);
}

TEST_F(Qwen4GraphEngineTest, TheSessionLimitEndsTheTurnWithTheContextLimitReason) {
  auto engine = MakeEngine();
  // 5 prompt tokens, room for 3 more.
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/50, /*max_session_tokens=*/8);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 3));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::ContextLimit);
  EXPECT_EQ(request->CurrentSequenceLength(), 8);
  EXPECT_EQ(device_->calls.back(), "advance:0");
}

TEST_F(Qwen4GraphEngineTest, ASessionThatFillsTheWholeKvCapacityEndsWithTheContextLimitReason) {
  auto engine = MakeEngine();
  const size_t limit = engine->GetCapabilities().max_request_length;
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/limit, /*max_session_tokens=*/limit);

  const auto outcome = RunToCompletion(*engine, request);

  // The device ledger throws when a cycle does not fit, so reaching the limit cleanly proves the reserved tail is honored.
  EXPECT_EQ(outcome.failure_flags, 0u);
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::ContextLimit);
  EXPECT_EQ(outcome.tokens, Expected(5, limit - 5));
  EXPECT_EQ(request->CurrentSequenceLength(), static_cast<int64_t>(limit));
}

TEST_F(Qwen4GraphEngineTest, AStopStringEndsTheTurnAndTheWastedLookAheadCycleIsHarmless) {
  // Tokens 5 and 6 decode to "ST" and "OP": the stop string "STOP" completes on the first token of the first cycle.
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  request->BeginTurn(Prompt(5), options);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);
  EXPECT_EQ(outcome.matched_stop_string_index, 0);
  EXPECT_EQ(outcome.tokens, (std::vector<int32_t>{5, 6}));
  const auto stop_stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stop_stats.tokens_emitted, 2u);
  EXPECT_EQ(stop_stats.tokens_discarded, 1u);
  EXPECT_EQ(stop_stats.draft_tokens_accepted, 1u);
  EXPECT_EQ(stop_stats.bonus_tokens, 0u);
  // The device cannot know about stop strings: the cycle after the one that matched is still in flight...
  EXPECT_TRUE(device_->inflight());
  EXPECT_TRUE(device_->running());

  // ...and a new request waits for it (Reset) before reusing the device.
  const size_t resets = device_->CallCount("reset");
  device_->overrides.clear();
  auto next = Begin(*engine, Prompt(5), /*max_generated_tokens=*/3);
  const auto next_outcome = RunToCompletion(*engine, next);
  EXPECT_EQ(device_->CallCount("reset"), resets + 1);
  EXPECT_EQ(device_->status_checks, 2u);
  EXPECT_EQ(next_outcome.tokens, Expected(5, 3));
}

TEST_F(Qwen4GraphEngineTest, StopStringsSpanningTheTwoTokensOfACycleAreMatched) {
  device_->overrides[6] = 5;
  device_->overrides[7] = 6;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.stop_strings = {"STOP"};
  request->BeginTurn(Prompt(5), options);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);
  EXPECT_EQ(outcome.tokens, (std::vector<int32_t>{device_->TokenAt(5), 5, 6}));
}

TEST_F(Qwen4GraphEngineTest, EveryDraftRejectedCommitsTheGreedyTokenOfEachCycleOnly) {
  device_->accept_pattern = {false};  // the fold.force_reject hook: no draft ever survives its verify
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/6);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 6));  // the same stream as with any other accept pattern
  EXPECT_EQ(device_->CallCount("wait"), 5u);  // the first token comes from the prompt, then one token per cycle
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 5u);
  EXPECT_EQ(stats.draft_tokens_accepted, 0u);
  EXPECT_EQ(stats.zero_accept_rounds, 5u);
  EXPECT_EQ(stats.acceptance_length_histogram[0], 5u);
  EXPECT_EQ(device_->ledger_length(), 5u + 5u);
}

TEST_F(Qwen4GraphEngineTest, EveryDraftAcceptedCommitsTwoTokensPerCycle) {
  device_->accept_pattern = {true};
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/9);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 9));
  EXPECT_EQ(device_->CallCount("wait"), 4u);  // 1 + 4 * 2 tokens
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_accepted, 4u);
  EXPECT_EQ(stats.full_accept_rounds, 4u);
  EXPECT_EQ(device_->ledger_length(), 5u + 8u);
  EXPECT_EQ(device_->ledger_bank(), static_cast<int>(device_->ledger_length() % 3));
}

TEST_F(Qwen4GraphEngineTest, WithoutMtpEveryCycleCommitsOneToken) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/false);
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(4), /*max_generated_tokens=*/5);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(4, 5));
  EXPECT_EQ(device_->CallCount("wait"), 4u);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_proposed, 0u);
  EXPECT_EQ(stats.target_forward_passes, 4u);
  EXPECT_EQ(stats.tokens_emitted, 5u);
}

// ---- speculative statistics of multi-draft cycles --------------------------------------------
//
// The verify of every cycle proposes 3 drafts and accepts the next entry of the given counts of them. The prompt has 5
// tokens: position 5 is the first token (it comes from the prompt), the first cycle delivers positions 6.. in order
// (accepted drafts, then the correction or, with all three accepted, the bonus). Engine::RecordSpeculativeCommit is the
// reference: a draft counts as evaluated when the turn examined it before its terminal token.

TEST_F(Qwen4GraphEngineTest, ATurnLimitInsideTheAcceptedDraftsOnlyCountsTheDraftItConsumed) {
  device_->SetDrafts(3, {3});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);  // room for one token of the first cycle

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 1u);
  EXPECT_EQ(stats.draft_tokens_proposed, 3u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 1u);  // not accepted + 1: the second draft was never examined
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
  EXPECT_EQ(stats.tokens_discarded, 3u);
}

TEST_F(Qwen4GraphEngineTest, ATurnLimitAfterSeveralAcceptedDraftsCountsExactlyTheDraftsItConsumed) {
  device_->SetDrafts(3, {3});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/3);  // room for two tokens of the first cycle

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 3));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
  EXPECT_EQ(stats.acceptance_length_histogram[2], 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
}

TEST_F(Qwen4GraphEngineTest, AChainOfDraftsCountsOneDrafterForwardPerProposedToken) {
  device_->SetDrafts(7, {7});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/8);

  RunToCompletion(*engine, request);

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 1u);
  EXPECT_EQ(stats.draft_tokens_proposed, 7u);
  EXPECT_EQ(stats.draft_forward_passes, 7u);
}

TEST_F(Qwen4GraphEngineTest, ABlockDrafterCountsOneDrafterForwardPerCycleWhateverItProposes) {
  device_->SetDrafts(7, {7, 3});
  device_->single_drafter_forward = true;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/12);

  RunToCompletion(*engine, request);

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 2u);
  EXPECT_EQ(stats.draft_tokens_proposed, 14u);
  EXPECT_EQ(stats.draft_forward_passes, 2u);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotBlockDrafterCountsIndependentSeedsAndSharedSteadyStateForwards) {
  for (const size_t slots : {size_t{2}, size_t{4}, size_t{8}}) {
    SCOPED_TRACE(slots);
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, slots);
    device_->dense_prefill = true;
    device_->preferred_chunk = 16;
    device_->SetDrafts(7, {7});
    device_->single_drafter_forward = true;
    auto engine = MakeEngine();
    std::vector<std::shared_ptr<Request>> requests;
    for (size_t s = 0; s < slots; ++s) requests.push_back(Begin(*engine, Prompt(3), /*max_generated_tokens=*/17));

    std::array<EngineEvent, 64> buffer;
    ASSERT_EQ(engine->Run(buffer), slots);
    ASSERT_EQ(engine->Run(buffer), slots * 8);
    auto stats = engine->GetSpeculativeStats();
    EXPECT_EQ(stats.draft_forward_passes, slots) << "startup proposals are independent forwards";
    EXPECT_EQ(stats.target_forward_passes, 1u);

    ASSERT_EQ(engine->Run(buffer), slots * 8);
    stats = engine->GetSpeculativeStats();
    EXPECT_EQ(stats.draft_forward_passes, slots + 1) << "the continuing batch ran the drafter only once";
    EXPECT_EQ(stats.target_forward_passes, 2u);
    EXPECT_EQ(stats.draft_tokens_proposed, slots * 14);
    EXPECT_EQ(stats.draft_tokens_accepted, slots * 14);
    EXPECT_EQ(stats.rounds, slots * 2);
    EXPECT_FALSE(engine->HasPendingRequests());
  }
}

TEST_F(Qwen4GraphEngineTest, MultiSlotDeferredDrafterSeedsRemainIndependent) {
  std::array<EngineEvent, 64> buffer;
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/3);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  device_->SetDrafts(7, {7});
  device_->single_drafter_forward = true;
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(3), /*max_generated_tokens=*/25);
  auto second = Begin(*engine, Prompt(3), /*max_generated_tokens=*/25);
  ASSERT_EQ(engine->Run(buffer), 2u);
  auto newcomer = Begin(*engine, Prompt(20), /*max_generated_tokens=*/1);
  ASSERT_EQ(engine->Run(buffer), 16u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 2u);
  ASSERT_EQ(engine->Run(buffer), 16u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 4u) << "two deferred proposals, not a shared forward";
  RunToCompletion(*engine, newcomer);
}

TEST_F(Qwen4GraphEngineTest, AnExplicitZeroDrafterForwardCountIsNotReplacedByOne) {
  device_->SetDrafts(7, {7});
  device_->draft_forward_override = 0;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(3), /*max_generated_tokens=*/9);
  EXPECT_EQ(RunToCompletion(*engine, request).failure_flags, 0u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 0u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_proposed, 7u);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotSharedDrafterForwardSurvivesCancellationOfEitherRow) {
  for (const size_t canceled : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(canceled);
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    device_->SetDrafts(7, {7});
    device_->single_drafter_forward = true;
    auto engine = MakeEngine();
    std::array<std::shared_ptr<Request>, 2> requests;
    std::array<uint64_t, 2> turns;
    for (size_t s = 0; s < requests.size(); ++s) {
      requests[s] = engine->CreateRequest();
      auto options = Limit(25);
      options.request = requests[s];
      turns[s] = requests[s]->BeginTurn(Prompt(3), options);
    }
    std::array<EngineEvent, 64> buffer;
    ASSERT_EQ(engine->Run(buffer), 2u);
    ASSERT_EQ(engine->Run(buffer), 16u);
    ASSERT_TRUE(engine->CancelRequest(requests[canceled], turns[canceled]));
    engine->Run(buffer);  // publish cancellation before collecting the look-ahead
    ASSERT_EQ(engine->Run(buffer), 8u);
    EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 3u);
    EXPECT_EQ(engine->GetSpeculativeStats().target_forward_passes, 2u);
    EXPECT_EQ(RunToCompletion(*engine, requests[1 - canceled]).failure_flags, 0u);
  }
}

TEST_F(Qwen4GraphEngineTest, MultiSlotDecodersOnBothSidesOfAPromptCountSeparateTargetRuns) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/3);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(3), /*max_generated_tokens=*/4);
  auto middle = Begin(*engine, Prompt(40), /*max_generated_tokens=*/4);
  auto last = Begin(*engine, Prompt(3), /*max_generated_tokens=*/4);
  std::array<EngineEvent, 64> buffer;
  ASSERT_EQ(engine->Run(buffer), 2u);
  ASSERT_EQ(engine->Run(buffer), 4u);
  EXPECT_EQ(engine->GetSpeculativeStats().target_forward_passes, 2u);
  EXPECT_EQ(device_->CallCount("prefill_slot:1:8"), 2u);
  EXPECT_EQ(RunToCompletion(*engine, middle).failure_flags, 0u);
}

// Adjacent slots whose prompt chunks have the same length share one batched prefill call per step, including a short
// final subchunk and a run that does not start at slot 0; a slot with a different chunk length is prefilled alone.
TEST_F(Qwen4GraphEngineTest, MultiSlotEqualPromptChunksArePrefilledAsOneContiguousBatch) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/3);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();
  auto lone = Begin(*engine, Prompt(3), /*max_generated_tokens=*/4);
  auto left = Begin(*engine, Prompt(20), /*max_generated_tokens=*/4);
  auto right = Begin(*engine, Prompt(20), /*max_generated_tokens=*/4);
  const auto results = RunAllToCompletion(*engine, {lone, left, right});
  ASSERT_EQ(results.size(), 3u);
  for (const auto& result : results) EXPECT_EQ(result.failure_flags, 0u);
  EXPECT_EQ(results[0].tokens, Expected(3, 4));
  EXPECT_EQ(results[1].tokens, Expected(20, 4));
  EXPECT_EQ(results[2].tokens, Expected(20, 4));
  EXPECT_EQ(device_->CallCount("prefill_slot:0:3"), 1u);
  EXPECT_EQ(device_->CallCount("prefill_batch:1:2:8"), 2u) << testing::PrintToString(device_->calls);
  EXPECT_EQ(device_->CallCount("prefill_batch:1:2:4"), 1u) << testing::PrintToString(device_->calls);
  EXPECT_EQ(device_->CallCount("prefill_slot:1:8"), 2u);
  EXPECT_EQ(device_->CallCount("prefill_slot:2:8"), 2u);
  EXPECT_EQ(device_->CallCount("prefill_slot:1:4"), 1u);
  EXPECT_EQ(device_->CallCount("prefill_slot:2:4"), 1u);
  for (const auto& call : device_->calls) {
    EXPECT_NE(call.rfind("prefill_batch:0:", 0), 0u) << "slot 0's 3-token chunk must not join the 8-token run";
  }
}

TEST_F(Qwen4GraphEngineTest, ATurnLimitOnTheCorrectionTokenCountsTheRejectedPositionToo) {
  device_->SetDrafts(3, {1});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/3);  // the accepted draft and the correction

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 3));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);  // the accepted draft and the position that was rejected
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 0.5f);
}

TEST_F(Qwen4GraphEngineTest, ATurnLimitRightAfterTheLastAcceptedDraftDoesNotReachTheRejectedPosition) {
  device_->SetDrafts(3, {1});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);  // only the accepted draft fits

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 1u);
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
}

TEST_F(Qwen4GraphEngineTest, TheSessionLimitTruncatesTheEvaluatedDraftsLikeTheTurnLimit) {
  device_->SetDrafts(3, {3});
  auto engine = MakeEngine();
  // 5 prompt tokens, room for 2 more: the first token and one token of the cycle.
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/50, /*max_session_tokens=*/7);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::ContextLimit);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 1u);
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
}

TEST_F(Qwen4GraphEngineTest, AStopStringInsideTheAcceptedDraftsOnlyCountsTheDraftsUpToTheMatch) {
  device_->SetDrafts(3, {3});
  device_->overrides[6] = 5;  // "ST", "OP": the stop string completes on the second accepted draft
  device_->overrides[7] = 6;
  auto engine = MakeEngine();
  auto request = BeginWithStopString(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);
  EXPECT_EQ(outcome.tokens, (std::vector<int32_t>{device_->TokenAt(5), 5, 6}));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
  EXPECT_EQ(stats.tokens_discarded, 2u);
}

TEST_F(Qwen4GraphEngineTest, AStopStringOnTheCorrectionTokenCountsTheRejectedPositionToo) {
  device_->SetDrafts(3, {1});
  device_->overrides[6] = 5;  // the accepted draft
  device_->overrides[7] = 6;  // the correction completes the stop string
  auto engine = MakeEngine();
  auto request = BeginWithStopString(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 0.5f);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceDraftIsExaminedButNotAccepted) {
  device_->SetDrafts(3, {3});
  device_->overrides[7] = kEos;  // the second accepted draft
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);  // like Request::CommitAcceptedDraftsForTransaction: the EOS was examined
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);   // ...but nothing was appended for it
  EXPECT_EQ(stats.acceptance_length_histogram[1], 1u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 0.5f);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceCorrectionTokenCountsTheRejectedPositionToo) {
  device_->SetDrafts(3, {1});
  device_->overrides[7] = kEos;  // the correction
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 2u);
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_EQ(stats.correction_tokens, 0u);  // it was not delivered
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceBonusTokenIsNotAnExaminedDraft) {
  device_->SetDrafts(3, {3});
  device_->overrides[9] = kEos;  // the bonus token after three accepted drafts
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 4));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 3u);
  EXPECT_EQ(stats.draft_tokens_accepted, 3u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 1.0f);
}

TEST_F(Qwen4GraphEngineTest, RoundsAreClassifiedByTheNumberOfDraftsThatWereAccepted) {
  device_->SetDrafts(3, {0, 1, 2, 3});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/11);  // the first token, then 1 + 2 + 3 + 4 tokens

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 11));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 4u);
  EXPECT_EQ(stats.draft_tokens_proposed, 12u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 9u);  // 1 + 2 + 3 + 3: every round but the full one examined its rejected draft
  EXPECT_EQ(stats.draft_tokens_accepted, 6u);
  EXPECT_FLOAT_EQ(stats.acceptance_rate, 6.0f / 9.0f);
  EXPECT_EQ(stats.zero_accept_rounds, 1u);
  EXPECT_EQ(stats.partial_accept_rounds, 2u);
  EXPECT_EQ(stats.full_accept_rounds, 1u);
  for (size_t accepted = 0; accepted <= 3; ++accepted) {
    EXPECT_EQ(stats.acceptance_length_histogram[accepted], 1u) << "accepted=" << accepted;
  }
  EXPECT_EQ(stats.correction_tokens, 3u);
  EXPECT_EQ(stats.bonus_tokens, 1u);
  EXPECT_EQ(stats.tokens_emitted, 11u);
  EXPECT_EQ(stats.tokens_discarded, 0u);
}

TEST_F(Qwen4GraphEngineTest, APartialAcceptRoundIsCountedEvenWhenTheTurnEndsBeforeItsCorrectionToken) {
  device_->SetDrafts(3, {1});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);  // the accepted draft fits, the correction does not

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 2));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.partial_accept_rounds, 1u);
  EXPECT_EQ(stats.zero_accept_rounds, 0u);
  EXPECT_EQ(stats.full_accept_rounds, 0u);
  EXPECT_EQ(stats.correction_tokens, 0u);  // no correction was delivered, but the round is partial all the same
  EXPECT_EQ(stats.bonus_tokens, 0u);
}

TEST_F(Qwen4GraphEngineTest, ARoundTruncatedInsideItsAcceptedDraftsIsClassifiedByTheDraftsItDelivered) {
  device_->SetDrafts(3, {3});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);  // one of the three accepted drafts fits

  RunToCompletion(*engine, request);

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_accepted, 1u);
  EXPECT_EQ(stats.partial_accept_rounds, 1u);
  EXPECT_EQ(stats.full_accept_rounds, 0u);
  EXPECT_EQ(stats.bonus_tokens, 0u);
}

TEST_F(Qwen4GraphEngineTest, AnEndOfSequenceFirstDraftIsAZeroAcceptRound) {
  device_->SetDrafts(3, {3});
  device_->overrides[6] = kEos;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 1));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.draft_tokens_evaluated, 1u);
  EXPECT_EQ(stats.draft_tokens_accepted, 0u);
  EXPECT_EQ(stats.zero_accept_rounds, 1u);
  EXPECT_EQ(stats.partial_accept_rounds, 0u);
  EXPECT_EQ(stats.acceptance_length_histogram[0], 1u);
}

TEST_F(Qwen4GraphEngineTest, RoundCountersOfSeveralRequestsAddUp) {
  device_->SetDrafts(3, {1});
  auto engine = MakeEngine();
  for (int i = 0; i < 2; ++i) {
    auto request = Begin(*engine, Prompt(5, 12 + i), /*max_generated_tokens=*/3);  // first token, accepted draft, correction
    ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(5, 3));
  }

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 2u);
  EXPECT_EQ(stats.partial_accept_rounds, 2u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 2u);
  EXPECT_EQ(stats.correction_tokens, 2u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 4u);
  EXPECT_EQ(stats.draft_tokens_accepted, 2u);
}

TEST_F(Qwen4GraphEngineTest, SevenDraftVerifyCyclesDeliverFullPartialEosAndBudgetTruncatedPredictions) {
  // Cycle 1 accepts all 7 drafts (8 tokens emitted, reaching pred7), cycle 2 accepts 5 drafts (6 tokens, reaching pred5).
  device_->SetDrafts(7, {7, 5});
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(4), /*max_generated_tokens=*/15);  // 1 (prompt) + 8 (cycle 1) + 6 (cycle 2)

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.tokens, Expected(4, 15));
  EXPECT_EQ(device_->ledger_bank(), 0);  // two ping-pong cycles return to bank 0
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 2u);
  EXPECT_EQ(stats.full_accept_rounds, 1u);
  EXPECT_EQ(stats.partial_accept_rounds, 1u);
  EXPECT_EQ(stats.draft_tokens_proposed, 14u);
  EXPECT_EQ(stats.draft_tokens_accepted, 12u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 13u);  // 7 in cycle 1 + (5 accepted + 1 rejected) in cycle 2
  EXPECT_EQ(stats.acceptance_length_histogram[7], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[5], 1u);
  EXPECT_EQ(stats.bonus_tokens, 1u);
  EXPECT_EQ(stats.correction_tokens, 1u);

  // Token-budget truncation inside pred4..pred7: 7 drafts accepted, but max_generated_tokens=6 stops at pred4 (the 5th draft).
  device_->overrides.clear();
  device_->SetDrafts(7, {7});
  auto budget_engine = MakeEngine();
  auto budget_req = Begin(*budget_engine, Prompt(4), /*max_generated_tokens=*/6);  // 1 (prompt) + 5 drafts (pred0..pred4)
  const auto budget_outcome = RunToCompletion(*budget_engine, budget_req);
  EXPECT_EQ(budget_outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(budget_outcome.tokens, Expected(4, 6));
  const auto budget_stats = budget_engine->GetSpeculativeStats();
  EXPECT_EQ(budget_stats.draft_tokens_accepted, 5u);
  EXPECT_EQ(budget_stats.draft_tokens_evaluated, 5u);
  EXPECT_EQ(budget_stats.partial_accept_rounds, 1u);
  EXPECT_EQ(budget_stats.full_accept_rounds, 0u);

  // EOS at pred6 (position 4 + 1 + 6 = 11, the 7th draft) stops the turn on EOS without delivering pred7.
  device_->overrides[11] = kEos;
  auto eos_engine = MakeEngine();
  auto eos_req = Begin(*eos_engine, Prompt(4), /*max_generated_tokens=*/20);
  const auto eos_outcome = RunToCompletion(*eos_engine, eos_req);
  EXPECT_EQ(eos_outcome.finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(eos_outcome.tokens, Expected(4, 7));  // first token + pred0..pred5 (pred6 is EOS)
  const auto eos_stats = eos_engine->GetSpeculativeStats();
  EXPECT_EQ(eos_stats.draft_tokens_accepted, 6u);
  EXPECT_EQ(eos_stats.draft_tokens_evaluated, 7u);
  EXPECT_EQ(eos_stats.partial_accept_rounds, 1u);
}

// ---- prefill, cancellation, queueing ---------------------------------------------------------

TEST_F(Qwen4GraphEngineTest, ThePromptIsIngestedInChunksOverSeveralSteps) {
  auto engine = MakeEngine();  // prefill.chunk = 4
  const auto prompt = Prompt(11);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/2);

  std::array<EngineEvent, 8> buffer;
  EXPECT_EQ(engine->Run(buffer), 0u);  // chunk 1: no event
  EXPECT_EQ(engine->Run(buffer), 0u);  // chunk 2
  EXPECT_TRUE(engine->HasPendingRequests());
  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:4"), 2u);
  EXPECT_EQ(device_->CallCount("prefill:3"), 1u);
  EXPECT_EQ(device_->ingested, prompt);
  EXPECT_EQ(outcome.tokens, Expected(11, 2));
}

TEST_F(Qwen4GraphEngineTest, AnUnsetChunkUsesTheDefaultOfTheDecodeGraphPath) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/4200);
  model_->config_->model.context_length = 4200;
  model_->config_->model.qwen4_graph.prefill.chunk = 0;
  auto engine = MakeEngine();
  const auto prompt = Prompt(2050);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/2, /*max_session_tokens=*/4100);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:2048"), 1u);  // EffectiveQwen4PrefillChunkTokens of the unset key
  EXPECT_EQ(device_->CallCount("prefill:2"), 1u);
  EXPECT_EQ(outcome.tokens, Expected(2050, 2));
}

TEST_F(Qwen4GraphEngineTest, AnInvalidChunkConfigurationIsRejectedWhenTheBackendIsAssembled) {
  auto& prefill = model_->config_->model.qwen4_graph.prefill;
  for (const int chunk : {1, 5, -2}) {  // an odd chunk would shift the S=2 pairs of everything after it
    prefill.chunk = chunk;
    EXPECT_THROW(CreateQwen4GraphDependencies(model_, device_), std::runtime_error) << "prefill.chunk=" << chunk;
  }
  prefill.chunk = 0;
  EXPECT_NO_THROW(CreateQwen4GraphDependencies(model_, device_));
}

// A context tier makes the model synchronize model.qwen4_graph.kv_capacity with its graph, which can leave it below the chunk
// the package asks for (8192 is the default of the dense prefill). The model checked the chunk against the configured
// capacity and the device clamps it to the capacity of the graph, so assembling the backend leaves it alone.
TEST_F(Qwen4GraphEngineTest, AChunkAboveTheCapacityOfTheLoadedGraphIsLeftToTheDeviceWhenTheBackendIsAssembled) {
  auto& q = model_->config_->model.qwen4_graph;
  q.prefill.enabled = true;
  q.kv_capacity = 2056;  // the positions of a 2K graph: 2048 of context and the verify rows
  for (const int chunk : {0, 4096, 8192}) {
    q.prefill.chunk = chunk;  // 0 is the 8192 default of the dense prefill
    EXPECT_NO_THROW(CreateQwen4GraphDependencies(model_, device_)) << "prefill.chunk=" << chunk;
  }
  q.prefill.chunk = -2;  // what does not depend on the capacity is still refused
  EXPECT_THROW(CreateQwen4GraphDependencies(model_, device_), std::runtime_error);
}

TEST(Qwen4GraphSessionTest, AnOddChunkOfTheOptionsIsRoundedDownToAnEvenOne) {
  auto device = std::make_shared<ScriptedQwen4Device>();
  Qwen4GraphSession::Options options;
  options.prefill_chunk_tokens = 5;  // reachable by direct construction only: the configuration rejects odd chunks
  Qwen4GraphSession session{device, options};
  std::vector<int32_t> prompt(11);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 12 + static_cast<int32_t>(i);
  Qwen4StepRequest request;
  request.owner = &prompt;
  request.turn_id = 1;
  request.tokens = prompt;
  request.token_budget = 2;
  request.session_budget = 50;

  EXPECT_EQ(session.Step(request).count, 0u);  // chunk 1
  EXPECT_EQ(session.Step(request).count, 0u);  // chunk 2
  EXPECT_EQ(session.Step(request).count, 1u);  // the last chunk returns the first token

  EXPECT_EQ(device->CallCount("prefill:4"), 2u);
  EXPECT_EQ(device->CallCount("prefill:3"), 1u);
}

TEST(Qwen4GraphSessionTest, DrainedLookAheadCycleIsAccountedExactlyOnceInWorkMetrics) {
  auto device = std::make_shared<ScriptedQwen4Device>();
  Qwen4GraphSession::Options options;
  options.prefill_chunk_tokens = 64;
  Qwen4GraphSession session{device, options};
  const std::vector<int32_t> prompt{12, 13, 14, 15};
  Qwen4StepRequest request;
  request.owner = &prompt;
  request.turn_id = 1;
  request.tokens = prompt;
  request.token_budget = 4;
  request.session_budget = 50;

  // The first token is returned before the first cycle is launched.
  const auto first = session.Step(request);
  EXPECT_EQ(first.count, 1u);
  EXPECT_FALSE(device->inflight());
  EXPECT_EQ(session.WorkMetrics().work_records, 1u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 0u);
  EXPECT_EQ(session.WorkMetrics().prefill_tokens, 4u);
  // The next step launches it via BeginDecode(true), consumes it, and launches the look-ahead cycle.
  EXPECT_GE(session.Step(request).count, 1u);
  EXPECT_TRUE(device->running());
  EXPECT_EQ(session.WorkMetrics().work_records, 2u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 1u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 0u);

  // Release() before WaitCycle() drains and accounts for the unconsumed look-ahead cycle once.
  session.Release();
  EXPECT_FALSE(device->running());
  EXPECT_EQ(session.WorkMetrics().work_records, 3u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
  EXPECT_EQ(session.WorkMetrics().prefill_tokens, 4u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 1u);

  // A repeated Release() or a subsequent Begin() must not double-count the already-retired cycle.
  session.Release();
  EXPECT_EQ(session.WorkMetrics().work_records, 3u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 1u);

  request.turn_id = 2;
  request.token_budget = 1;  // BeginDecode(false): no look-ahead cycle launched
  EXPECT_EQ(session.Step(request).count, 1u);
  EXPECT_EQ(session.WorkMetrics().work_records, 4u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
  EXPECT_EQ(session.WorkMetrics().prefill_tokens, 8u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 1u);

  // API-visible speculative stats remain separate from raw backend work metrics.
  SpeculativeStats stats;
  session.AddStats(stats);
  EXPECT_EQ(stats.rounds, 0u);
  EXPECT_EQ(stats.completed_rounds, 0u);
  EXPECT_EQ(stats.target_forward_passes, 0u);
}

TEST(Qwen4GraphSessionTest, BeginRetiresAndAccountsForAnUnconsumedLookAheadCycleFromThePreviousTurn) {
  auto device = std::make_shared<ScriptedQwen4Device>();
  Qwen4GraphSession::Options options;
  options.prefill_chunk_tokens = 64;
  Qwen4GraphSession session{device, options};
  const std::vector<int32_t> prompt{12, 13, 14, 15};
  Qwen4StepRequest request;
  request.owner = &prompt;
  request.turn_id = 1;
  request.tokens = prompt;
  request.token_budget = 4;
  request.session_budget = 50;

  // Turn 1 prefills, launches cycle 1, then consumes cycle 1 in Step() and launches look-ahead cycle 2.
  ASSERT_EQ(session.Step(request).count, 1u);
  ASSERT_GE(session.Step(request).count, 1u);
  EXPECT_TRUE(device->running());
  EXPECT_EQ(session.WorkMetrics().work_records, 2u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 1u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 0u);

  // Turn 2 starts directly without an intervening Release() (e.g. a stop-string match on the same resident Request).
  request.turn_id = 2;
  request.token_budget = 1;
  ASSERT_EQ(session.Step(request).count, 1u);
  EXPECT_EQ(session.WorkMetrics().work_records, 4u);
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
  EXPECT_EQ(session.WorkMetrics().prefill_tokens, 8u);
  EXPECT_EQ(session.WorkMetrics().discarded_completions, 1u);
}

// A session over a device with two slots. Both slots decode through batched cycles; then one of them is handed to a new
// request while the next batched cycle of both is still running on the device.
class TwoSlotSession {
 public:
  explicit TwoSlotSession(std::map<size_t, size_t> fail_slot_cycle = {})
      : device{std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2)} {
    device->dense_prefill = true;
    device->fail_slot_cycle = std::move(fail_slot_cycle);
    Qwen4GraphSession::Options options;
    options.prefill_chunk_tokens = 16;
    session = std::make_unique<Qwen4GraphSession>(device, options);
    for (size_t i = 0; i < prompts.size(); ++i) {
      for (size_t t = 0; t < 5 + i; ++t) prompts[i].push_back(12 + static_cast<int32_t>(10 * i + t));
    }
  }

  // One batched step; slot s serves prompts[assignment[s]] (the Request identity is the prompt).
  void Step(std::array<size_t, 2> assignment) {
    std::array<Qwen4StepRequest, 2> requests;
    for (size_t s = 0; s < requests.size(); ++s) {
      requests[s].slot = s;
      requests[s].owner = &prompts[assignment[s]];
      requests[s].turn_id = 1;
      requests[s].tokens = prompts[assignment[s]];
      requests[s].token_budget = 50;
      requests[s].session_budget = 60;
    }
    std::array<Qwen4StepResult, 2> results;
    session->StepBatch(requests, results);
  }

  // Slots 0 and 1 serve prompts 0 and 1: both prompts, the first token of each, batched cycle 1; then cycle 1 is committed
  // and cycle 2 is in flight.
  void RunTwoCycles() {
    Step({0, 1});
    Step({0, 1});
  }

  // The request of `replaced` is canceled (the device is not touched) and prompt 2 takes its slot; the step that runs it
  // is the one that resets the slot.
  void ReplaceAndStep(size_t replaced) {
    const size_t calls_before = device->calls.size();
    session->ReleaseSlotForTeardown(replaced);
    EXPECT_EQ(device->calls.size(), calls_before);
    EXPECT_TRUE(device->running()) << "a cancellation does not wait for the device";
    Step({replaced == 0 ? size_t{2} : size_t{0}, replaced == 1 ? size_t{2} : size_t{1}});
  }

  std::shared_ptr<ScriptedQwen4Device> device;
  std::unique_ptr<Qwen4GraphSession> session;
  std::array<std::vector<int32_t>, 3> prompts;
};

// ResetSlot() clears the error bits of its slot, and the bits of a batched cycle that a canceled request left in flight are
// reported nowhere else: the session must drain the stream and read the decode status of the device before it resets the
// slot of a new request, whichever slot that is and whichever slot holds the bits (the slots beyond 0 included).
TEST(Qwen4GraphSessionTest, DeferredErrorBitsOfAnySlotAreReportedBeforeAReplacedSlotIsReset) {
  for (const size_t failing : {size_t{0}, size_t{1}}) {
    for (const size_t replaced : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE("replaced slot " + std::to_string(replaced) + ", error bits in slot " + std::to_string(failing));
      TwoSlotSession two{{{failing, 2}}};
      two.RunTwoCycles();
      EXPECT_THROW(two.ReplaceAndStep(replaced), std::runtime_error);
      EXPECT_EQ(two.device->CallCount("reset_slot:" + std::to_string(replaced)), 0u)
          << "the slot was reset before the error bits were read";
      EXPECT_EQ(two.device->order, (std::vector<std::string>{"reset", "drain", "status"}));
      EXPECT_FALSE(two.device->running());
    }
  }
}

TEST(Qwen4GraphSessionTest, AReplacedSlotIsResetAfterTheStreamWasDrainedAndTheStatusOfEverySlotWasRead) {
  for (const size_t replaced : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE("replaced slot " + std::to_string(replaced));
    TwoSlotSession two;  // no error bits
    two.RunTwoCycles();
    EXPECT_NO_THROW(two.ReplaceAndStep(replaced));
    EXPECT_EQ(two.device->order,
              (std::vector<std::string>{"reset", "drain", "status", "reset_slot:" + std::to_string(replaced)}));
    EXPECT_EQ(two.device->slot_ingested(replaced), two.prompts[2]);
    EXPECT_EQ(two.device->slot_prefill_totals.back(), (std::pair<size_t, size_t>{replaced, two.prompts[2].size()}));
  }
}

TEST_F(Qwen4GraphEngineTest, TheDeviceIsToldThePromptLengthAfterTheResetAndBeforeTheFirstChunkOfEveryTurn) {
  auto engine = MakeEngine();  // prefill.chunk = 4
  const auto prompt = Prompt(11);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/3);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(11, 3));

  EXPECT_EQ(device_->CallCount("expect:11"), 1u);
  EXPECT_EQ(device_->prefill_totals, (std::vector<size_t>{11, 11, 11}));  // chunks 4, 4, 3 all see the whole length
  const auto position = [&](const std::string& call) {
    return std::find(device_->calls.begin(), device_->calls.end(), call) - device_->calls.begin();
  };
  EXPECT_LT(position("reset"), position("expect:11"));
  EXPECT_LT(position("expect:11"), position("prefill:4"));

  // The continued turn re-ingests the whole history (11 + 3 + 2 tokens) and announces its new length.
  const std::vector<int32_t> follow_up{30, 31};
  TurnOptions options = Limit(2);
  options.request = request;
  request->BeginTurn(follow_up, options);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(16, 2));
  EXPECT_EQ(device_->CallCount("expect:16"), 1u);
  EXPECT_EQ(device_->prefill_totals, (std::vector<size_t>{11, 11, 11, 16, 16, 16, 16}));
}

// The prompt length of a turn belongs to its device. Two Engines on two owner threads (each with its own model and device)
// are held between the publication of the length and the first chunk of the turn, so the schedule "A publishes, B
// publishes, A ingests" of a process-wide variable happens at every turn start. Each device must see the length of its own
// turn in every chunk, after a Reset (continued turn) and after a cancellation, and nothing may travel through the process
// environment.
TEST_F(Qwen4GraphEngineTest, EnginesOnTwoOwnerThreadsKeepTheirOwnExpectedPrefillTotals) {
  struct Owner {
    size_t prompt;           // the first turn; a continued turn follows it
    size_t canceled_prompt;  // canceled after its first chunk
    size_t last_prompt;
    std::shared_ptr<Model> model;
    std::shared_ptr<ScriptedQwen4Device> device;
    std::vector<std::vector<int32_t>> tokens;
    std::vector<GenerationFinishReason> finish_reasons;
    std::string error;
  };
  const auto make_owner = [](size_t prompt, size_t canceled_prompt, size_t last_prompt) {
    Owner owner{prompt, canceled_prompt, last_prompt, LoadSyntheticPagedModel(), std::make_shared<ScriptedQwen4Device>(/*capacity=*/128), {}, {}, {}};
    owner.model->config_->engine.dynamic_batching.reset();
    owner.model->config_->model.qwen4_graph.prefill.chunk = 4;
    return owner;
  };
  Owner a = make_owner(21, 15, 6);
  Owner b = make_owner(7, 9, 10);

  Rendezvous rendezvous{2};
  for (Owner* owner : {&a, &b}) {
    owner->device->on_expect_prefill = [&rendezvous](size_t) {
      if (!rendezvous.ArriveAndWait()) throw std::runtime_error("the other owner thread never reached its publication");
    };
  }

  const auto run_owner = [&rendezvous](Owner& owner) {
    try {
      auto engine = std::make_shared<Engine>(owner.model, CreateQwen4GraphDependencies(owner.model, owner.device));
      const auto drive = [&](const std::shared_ptr<Request>& request) {
        std::vector<int32_t> tokens;
        auto reason = GenerationFinishReason::None;
        std::array<EngineEvent, 8> buffer;
        for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
          if (runs > 10000) throw std::runtime_error("the Engine did not finish");
          const size_t count = engine->Run(buffer);
          for (size_t i = 0; i < count; ++i) {
            if (buffer[i].request != request) continue;
            if (buffer[i].flags & EngineEventFlagFailed) throw std::runtime_error("the request failed");
            if (buffer[i].flags & EngineEventFlagToken) tokens.push_back(buffer[i].token);
            if (buffer[i].flags & EngineEventFlagTurnFinished) reason = buffer[i].finish_reason;
          }
        }
        owner.tokens.push_back(std::move(tokens));
        owner.finish_reasons.push_back(reason);
      };

      auto request = engine->CreateRequest();
      TurnOptions first = Limit(3);
      first.request = request;
      request->BeginTurn(Prompt(owner.prompt), first);
      drive(request);

      const std::vector<int32_t> follow_up{30, 31};  // the continued turn re-ingests the whole history after a Reset
      TurnOptions second = Limit(2);
      second.request = request;
      request->BeginTurn(follow_up, second);
      drive(request);

      auto canceled = engine->CreateRequest();
      TurnOptions canceled_options;
      canceled_options.request = canceled;
      const uint64_t turn = canceled->BeginTurn(Prompt(owner.canceled_prompt), canceled_options);
      std::array<EngineEvent, 8> buffer;
      engine->Run(buffer);  // the first chunk of the prompt only
      engine->CancelRequest(canceled, turn);
      drive(canceled);

      auto last = engine->CreateRequest();
      TurnOptions last_options = Limit(2);
      last_options.request = last;
      last->BeginTurn(Prompt(owner.last_prompt), last_options);
      drive(last);
    } catch (const std::exception& error) {
      owner.error = error.what();
      rendezvous.Abandon();
    }
  };

  ScopedProcessEnv sentinel{Qwen4OrtEnv::kPrefillTotalTokens, "424242"};
  std::thread thread_a{[&] { run_owner(a); }};
  std::thread thread_b{[&] { run_owner(b); }};
  thread_a.join();
  thread_b.join();

  EXPECT_EQ(rendezvous.Completed(), 4u);  // one publication per turn on each device
  const auto totals = [](size_t total, size_t chunk) { return std::vector<size_t>((total + chunk - 1) / chunk, total); };
  for (Owner* owner : {&a, &b}) {
    SCOPED_TRACE("prompt of " + std::to_string(owner->prompt) + " tokens");
    EXPECT_EQ(owner->error, "");
    auto expected = totals(owner->prompt, 4);
    for (const auto& part : {totals(owner->prompt + 3 + 2, 4), std::vector<size_t>{owner->canceled_prompt},
                             totals(owner->last_prompt, 4)}) {
      expected.insert(expected.end(), part.begin(), part.end());
    }
    EXPECT_EQ(owner->device->prefill_totals, expected);

    const auto& device = *owner->device;
    ASSERT_EQ(owner->tokens.size(), 4u);
    EXPECT_EQ(owner->tokens[0], (std::vector<int32_t>{device.TokenAt(owner->prompt), device.TokenAt(owner->prompt + 1),
                                                      device.TokenAt(owner->prompt + 2)}));
    EXPECT_EQ(owner->tokens[1],
              (std::vector<int32_t>{device.TokenAt(owner->prompt + 5), device.TokenAt(owner->prompt + 6)}));
    EXPECT_TRUE(owner->tokens[2].empty());
    EXPECT_EQ(owner->tokens[3],
              (std::vector<int32_t>{device.TokenAt(owner->last_prompt), device.TokenAt(owner->last_prompt + 1)}));
    EXPECT_EQ(owner->finish_reasons,
              (std::vector<GenerationFinishReason>{GenerationFinishReason::TurnLimit, GenerationFinishReason::TurnLimit,
                                                   GenerationFinishReason::Canceled, GenerationFinishReason::TurnLimit}));
  }

  const char* published = std::getenv(Qwen4OrtEnv::kPrefillTotalTokens);
  ASSERT_NE(published, nullptr);
  EXPECT_STREQ(published, "424242") << "the executor must not publish the prompt length in the process environment";
}

TEST_F(Qwen4GraphEngineTest, CancelDuringPrefillStopsBeforeDecodingAndTheNextRequestStartsClean) {
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  const uint64_t turn = request->BeginTurn(Prompt(11), options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_EQ(engine->Run(buffer), 0u);  // first chunk only

  EXPECT_TRUE(engine->CancelRequest(request, turn));
  const size_t count = engine->Run(buffer);
  ASSERT_EQ(count, 1u);
  EXPECT_EQ(buffer[0].finish_reason, GenerationFinishReason::Canceled);
  EXPECT_FALSE(engine->HasPendingRequests());
  EXPECT_EQ(device_->CallCount("begin:1") + device_->CallCount("begin:0"), 0u);

  auto next = Begin(*engine, Prompt(6, 20), /*max_generated_tokens=*/3);
  const auto outcome = RunToCompletion(*engine, next);
  EXPECT_EQ(outcome.tokens, Expected(6, 3));
  EXPECT_EQ(device_->ingested, Prompt(6, 20));  // the canceled prompt is gone from the device
}

// A request canceled while it was still ingesting its prompt made no progress, so its next turn restarts it from scratch,
// possibly after another request took the device. The Engine does not enroll such a request in the scheduler again, so the
// scheduler that displaced it must have kept it.
TEST_F(Qwen4GraphEngineTest, ACanceledPrefillRequestRunsAgainAfterAnotherRequestTookTheSlot) {
  auto engine = MakeEngine();
  auto first = engine->CreateRequest();
  TurnOptions first_options;
  first_options.request = first;
  const uint64_t turn = first->BeginTurn(Prompt(11), first_options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_EQ(engine->Run(buffer), 0u);  // first chunk only
  ASSERT_TRUE(engine->CancelRequest(first, turn));
  while (engine->HasPendingRequests()) engine->Run(buffer);

  auto second = Begin(*engine, Prompt(6, 20), /*max_generated_tokens=*/3);
  EXPECT_EQ(RunToCompletion(*engine, second).tokens, Expected(6, 3));

  // The restarted turn replays the canceled prompt ahead of its own input.
  auto restart = Limit(3);
  restart.request = first;
  first->BeginTurn(Prompt(5, 40), restart);
  ASSERT_TRUE(engine->HasPendingRequests()) << "the restarted request is not known to the scheduler";
  const auto outcome = RunToCompletion(*engine, first);
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.tokens, Expected(16, 3));
  auto replayed = Prompt(11);
  const auto input = Prompt(5, 40);
  replayed.insert(replayed.end(), input.begin(), input.end());
  EXPECT_EQ(device_->ingested, replayed);
}

// While the slot is still the canceled request's own the next turn continues from what the request kept, which is the
// documented behavior of cancellation: the canceled prompt is followed by the new input.
TEST_F(Qwen4GraphEngineTest, ACanceledPrefillRequestRunsAgainWhileItsSlotIsStillItsOwn) {
  auto engine = MakeEngine();
  auto first = engine->CreateRequest();
  TurnOptions first_options;
  first_options.request = first;
  const uint64_t turn = first->BeginTurn(Prompt(11), first_options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_EQ(engine->Run(buffer), 0u);  // first chunk only
  ASSERT_TRUE(engine->CancelRequest(first, turn));
  while (engine->HasPendingRequests()) engine->Run(buffer);

  auto restart = Limit(3);
  restart.request = first;
  first->BeginTurn(Prompt(5, 40), restart);
  const auto outcome = RunToCompletion(*engine, first);
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.tokens, Expected(16, 3));
  auto replayed = Prompt(11);
  const auto input = Prompt(5, 40);
  replayed.insert(replayed.end(), input.begin(), input.end());
  EXPECT_EQ(device_->ingested, replayed);
}

TEST_F(Qwen4GraphEngineTest, CancelWithACycleInFlightIsSafeAndTheNextRequestWaitsForIt) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;  // the first step ingests the whole prompt
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_GE(engine->Run(buffer), 1u);  // prefill + first token
  ASSERT_GE(engine->Run(buffer), 1u);  // the first cycle (the second one is now in flight)
  ASSERT_TRUE(device_->inflight());

  EXPECT_TRUE(engine->CancelRequest(request, turn));
  ASSERT_EQ(engine->Run(buffer), 1u);
  EXPECT_EQ(buffer[0].finish_reason, GenerationFinishReason::Canceled);
  EXPECT_TRUE(device_->inflight());  // still running on the device

  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  const auto outcome = RunToCompletion(*engine, next);
  EXPECT_EQ(outcome.tokens, Expected(5, 4));
  EXPECT_GE(device_->CallCount("reset"), 1u);
}

// After the prompt the device has no work until the host has captured the snapshot and enqueued the first cycle, so the
// first token does not wait for them.
TEST_F(Qwen4GraphEngineTest, TheFirstTokenIsReturnedBeforeTheSnapshotAndTheFirstCycle) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;
  for (const bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    device_ = std::make_shared<ScriptedQwen4Device>();
    device_->prefix_caching = true;
    auto engine = MakeEngine();
    auto request = engine->CreateRequest();
    TurnOptions options;
    options.request = request;
    const uint64_t turn = request->BeginTurn(Prompt(5), options);
    std::array<EngineEvent, 8> buffer;
    ASSERT_GE(engine->Run(buffer), 1u);
    EXPECT_EQ(buffer[0].token, device_->TokenAt(5));
    EXPECT_EQ(device_->calls.back(), "prefill:5");

    if (cancel) {
      // Nothing was started for the turn, and nothing is left for the next one.
      EXPECT_TRUE(engine->CancelRequest(request, turn));
      ASSERT_EQ(engine->Run(buffer), 1u);
      const auto outcome = RunToCompletion(*engine, Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4));
      EXPECT_EQ(outcome.tokens, Expected(5, 4));
      EXPECT_EQ(device_->CallCount("capture"), 1u);
      EXPECT_EQ(device_->CallCount("begin:1"), 1u);
    } else {
      ASSERT_GE(engine->Run(buffer), 1u);
      ASSERT_GE(device_->calls.size(), 4u);
      EXPECT_EQ((std::vector<std::string>{device_->calls.end() - 4, device_->calls.end()}),
                (std::vector<std::string>{"capture", "begin:1", "wait", "advance:1"}));
      const auto retained = request->TokensCpu();
      EXPECT_EQ(device_->ingested, Prompt(5));
      EXPECT_GT(retained.size(), 6u);
    }
  }
}

TEST_F(Qwen4GraphEngineTest, AFurtherRequestQueuesBehindTheResidentOneAndRunsAfterIt) {
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(5), /*max_generated_tokens=*/4);
  auto second = Begin(*engine, Prompt(6, 25), /*max_generated_tokens=*/3);

  std::array<EngineEvent, 8> buffer;
  std::vector<int32_t> first_tokens, second_tokens;
  std::vector<const Request*> order;
  while (engine->HasPendingRequests()) {
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      if (!(buffer[i].flags & EngineEventFlagToken)) continue;
      (buffer[i].request == first ? first_tokens : second_tokens).push_back(buffer[i].token);
      order.push_back(buffer[i].request.get());
    }
  }

  EXPECT_EQ(first_tokens, Expected(5, 4));
  EXPECT_EQ(second_tokens, Expected(6, 3));
  // Every event of the first request precedes every event of the second.
  const auto last_first = std::find(order.rbegin(), order.rend(), first.get());
  const auto first_second = std::find(order.begin(), order.end(), second.get());
  EXPECT_LT(std::distance(order.begin(), last_first.base()), std::distance(order.begin(), first_second) + 1);
  EXPECT_GE(device_->CallCount("reset"), 1u);
  EXPECT_EQ(device_->ingested, Prompt(6, 25));
  EXPECT_EQ(engine->GetCapabilities().configured_max_batch_size, 1u);
}

// ---- continuation, rewind --------------------------------------------------------------------

TEST_F(Qwen4GraphEngineTest, AContinuedTurnReIngestsTheWholeHistory) {
  auto engine = MakeEngine();
  const auto prompt = Prompt(5);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/3);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(5, 3));
  const size_t resets = device_->CallCount("reset");

  const std::vector<int32_t> follow_up{30, 31};
  TurnOptions options = Limit(2);
  options.request = request;
  request->BeginTurn(follow_up, options);
  const auto outcome = RunToCompletion(*engine, request);

  std::vector<int32_t> history = prompt;
  for (const int32_t token : Expected(5, 3)) history.push_back(token);
  history.insert(history.end(), follow_up.begin(), follow_up.end());
  EXPECT_EQ(device_->CallCount("reset"), resets + 1);
  EXPECT_EQ(device_->ingested, history);
  EXPECT_EQ(outcome.tokens, Expected(history.size(), 2));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
}

TEST_F(Qwen4GraphEngineTest, RewindToTheStartOfATurnReleasesTheSlotAndReplaysTheRetainedPrefix) {
  auto engine = MakeEngine();
  const auto prompt = Prompt(5);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/3);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(5, 3));
  TurnOptions options = Limit(2);
  options.request = request;
  const uint64_t discarded_turn = request->BeginTurn(std::array<int32_t, 2>{30, 31}, options);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(10, 2));

  request->RewindToStartOfTurn(discarded_turn);
  EXPECT_FALSE(engine->HasPendingRequests());
  EXPECT_EQ(request->CurrentSequenceLength(), 8);

  const std::vector<int32_t> replacement{40};
  options = Limit(2);
  options.request = request;
  request->BeginTurn(replacement, options);
  const auto outcome = RunToCompletion(*engine, request);

  std::vector<int32_t> history = prompt;
  for (const int32_t token : Expected(5, 3)) history.push_back(token);
  history.push_back(40);
  EXPECT_EQ(device_->ingested, history);
  EXPECT_EQ(outcome.tokens, Expected(history.size(), 2));
}

// ---- dense (fast) prefill: chunk streaming and hand-off ---------------------------------------

TEST_F(Qwen4GraphEngineTest, ADeviceWithAPreferredChunkReceivesThePromptInChunksOfThatSizeAndHandsOffOnce) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;  // replaces the chunk of the configuration (prefill.chunk = 4)
  auto engine = MakeEngine();
  const auto prompt = Prompt(20);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/5);

  std::array<EngineEvent, 8> buffer;
  EXPECT_EQ(engine->Run(buffer), 0u);  // chunk 1 of 3: no event, no hand-off yet
  EXPECT_EQ(device_->handoffs, 0u);
  EXPECT_EQ(engine->Run(buffer), 0u);  // chunk 2
  EXPECT_EQ(device_->handoffs, 0u);
  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:8"), 2u);
  EXPECT_EQ(device_->CallCount("prefill:4"), 1u);
  EXPECT_EQ(device_->ingested, prompt);
  EXPECT_EQ(device_->handoffs, 1u);
  EXPECT_EQ(device_->handoff_length, 20u);
  EXPECT_EQ(outcome.tokens, Expected(20, 5));
}

TEST_F(Qwen4GraphEngineTest, ALongPromptIsSplitIntoSimilarChunksInsteadOfFullOnesAndAShortRest) {
  const std::pair<size_t, std::vector<size_t>> cases[] = {
      {256, {256}}, {257, {192, 65}}, {512, {256, 256}}, {520, {192, 192, 136}}, {1000, {256, 256, 256, 232}}};
  for (const auto& [tokens, expected] : cases) {
    SCOPED_TRACE(tokens);
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/1100);
    device_->dense_prefill = true;
    device_->preferred_chunk = 256;
    model_->config_->model.context_length = 1100;
    auto engine = MakeEngine();
    const auto prompt = Prompt(tokens);
    const auto outcome =
        RunToCompletion(*engine, Begin(*engine, prompt, /*max_generated_tokens=*/3, /*max_session_tokens=*/1050));

    std::vector<size_t> chunks;
    for (const auto& call : device_->calls)
      if (call.rfind("prefill:", 0) == 0) chunks.push_back(std::stoul(call.substr(8)));
    EXPECT_EQ(chunks, expected);
    EXPECT_EQ(device_->ingested, prompt);
    ASSERT_EQ(device_->ple_hints.size(), expected.size() - 1);
    for (size_t i = 0; i + 1 < expected.size(); ++i) EXPECT_EQ(device_->ple_hints[i].tokens.size(), expected[i + 1]);
    EXPECT_EQ(outcome.tokens, Expected(tokens, 3));
  }
}

TEST_F(Qwen4GraphEngineTest, DenseChunksMayHaveAnOddSizeAndTheLastChunkEndsTheStreamExactly) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 7;
  auto engine = MakeEngine();
  const auto prompt = Prompt(15);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/3);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:7"), 2u);
  EXPECT_EQ(device_->CallCount("prefill:1"), 1u);
  EXPECT_EQ(device_->ingested, prompt);
  EXPECT_EQ(outcome.tokens, Expected(15, 3));
}

TEST_F(Qwen4GraphEngineTest, ADensePromptShorterThanTheChunkIsOneChunk) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 64;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/2);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:5"), 1u);
  EXPECT_EQ(outcome.tokens, Expected(5, 2));
}

TEST_F(Qwen4GraphEngineTest, ADensePromptOfExactlyTheChunkSizeHasNoEmptyTailChunk) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(16), /*max_generated_tokens=*/2);

  RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("prefill:8"), 2u);
  EXPECT_EQ(device_->CallCount("prefill:0"), 0u);
}

TEST_F(Qwen4GraphEngineTest, ContinuationAndRewindReIngestTheHistoryThroughTheDenseChunksAndHandOffAgain) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 4;
  auto engine = MakeEngine();
  const auto prompt = Prompt(5);
  auto request = Begin(*engine, prompt, /*max_generated_tokens=*/3);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(5, 3));
  ASSERT_EQ(device_->handoffs, 1u);

  TurnOptions options = Limit(2);
  options.request = request;
  const uint64_t turn = request->BeginTurn(std::array<int32_t, 2>{30, 31}, options);
  ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(10, 2));
  EXPECT_EQ(device_->handoffs, 2u);
  EXPECT_EQ(device_->handoff_length, 10u);  // 5 prompt + 3 generated + 2 follow-up

  request->RewindToStartOfTurn(turn);
  options = Limit(2);
  options.request = request;
  request->BeginTurn(std::array<int32_t, 1>{40}, options);
  const auto outcome = RunToCompletion(*engine, request);
  std::vector<int32_t> history = prompt;
  for (const int32_t token : Expected(5, 3)) history.push_back(token);
  history.push_back(40);
  EXPECT_EQ(device_->ingested, history);
  EXPECT_EQ(device_->handoffs, 3u);
  EXPECT_EQ(device_->handoff_length, history.size());
  EXPECT_EQ(outcome.tokens, Expected(history.size(), 2));
}

TEST_F(Qwen4GraphEngineTest, AFirstTokenThatEndsTheTurnSkipsTheHandOff) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 4;
  device_->overrides[5] = kEos;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/20);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_TRUE(outcome.tokens.empty());
  EXPECT_EQ(device_->handoffs, 0u);
  EXPECT_EQ(device_->CallCount("begin:0"), 1u);
  EXPECT_EQ(device_->status_checks, 0u);
}

TEST_F(Qwen4GraphEngineTest, CancelBetweenDenseChunksNeverHandsOffAndTheNextRequestStartsClean) {
  device_->dense_prefill = true;
  device_->preferred_chunk = 4;
  auto engine = MakeEngine();
  auto first = engine->CreateRequest();
  TurnOptions first_options;
  first_options.request = first;
  const uint64_t turn = first->BeginTurn(Prompt(12), first_options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_EQ(engine->Run(buffer), 0u);  // chunk 1 of 3
  EXPECT_TRUE(engine->CancelRequest(first, turn));
  while (engine->HasPendingRequests()) engine->Run(buffer);
  EXPECT_EQ(device_->handoffs, 0u);

  const auto prompt = Prompt(9, 20);
  auto second = Begin(*engine, prompt, /*max_generated_tokens=*/3);
  const auto outcome = RunToCompletion(*engine, second);
  EXPECT_EQ(device_->ingested, prompt);  // the chunk of the cancelled request is gone
  EXPECT_EQ(device_->handoffs, 1u);
  EXPECT_EQ(outcome.tokens, Expected(9, 3));
}

// ---- end-of-decode device status ---------------------------------------------------------------

TEST_F(Qwen4GraphEngineTest, TheDeviceStatusIsCheckedOnceWhenATurnEndsWithNothingInFlight) {
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/7);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.tokens, Expected(5, 7));
  EXPECT_EQ(device_->status_checks, 1u);
}

TEST_F(Qwen4GraphEngineTest, DeviceErrorBitsAtTheEndOfATurnAreReportedAsAnExecutionFailure) {
  device_->fail_status_check = true;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/3);

  std::array<EngineEvent, 8> buffer;
  bool saw_failure = false;
  for (int i = 0; i < 100 && engine->HasPendingRequests() && !saw_failure; ++i) {
    const size_t count = engine->Run(buffer);
    for (size_t j = 0; j < count; ++j) {
      if (buffer[j].flags & EngineEventFlagFailed) {
        saw_failure = true;
        EXPECT_EQ(buffer[j].error_code, EngineErrorCode::EngineExecutionFailure);
      }
    }
  }
  EXPECT_TRUE(saw_failure);
}

TEST_F(Qwen4GraphEngineTest, DeviceErrorBitsAfterAStopStringTurnAreSurfacedBeforeReset) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_status_check = true;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  const uint64_t turn = request->BeginTurn(Prompt(5), options);

  const auto outcome = RunToCompletion(*engine, request);
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);

  // Releasing the slot for rewind (or starting a new turn/request) drains the look-ahead cycle and checks decode status.
  EXPECT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_EQ(device_->status_checks, 1u);
}

// The status check of a rewind runs outside a step, where RunStatic's fatal handler does not see its failure. The error bits
// are erased by the next Reset(), so the failure must outlive the exception the caller caught: the context is marked failed
// and the next step fails, instead of the context resuming as if the bits had never been read.
TEST_F(Qwen4GraphEngineTest, ADeviceErrorFoundWhileRewindingStaysFatalAfterTheCallerCaughtIt) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_status_check = true;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  ASSERT_EQ(RunToCompletion(*engine, request).finish_reason, GenerationFinishReason::StopString);

  ASSERT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_FALSE(device_->context_healthy);

  // What a caller that went on would find: bits that no longer exist and a request that is ready to run.
  device_->fail_status_check = false;
  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  EXPECT_EQ(RunUntilFailure(*engine), EngineErrorCode::EngineExecutionFailure);
}

// The failure belongs to the device, not to the attempt that found it: a caller that retries the rewind must keep failing
// instead of consuming the error, or a later retry would succeed on a poisoned device and the next step would reset away
// the error bits.
TEST_F(Qwen4GraphEngineTest, RetryingAFailedRewindCannotConsumeTheDeviceFailure) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_status_check = true;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  ASSERT_EQ(RunToCompletion(*engine, request).finish_reason, GenerationFinishReason::StopString);

  ASSERT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  device_->fail_status_check = false;
  EXPECT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_FALSE(device_->context_healthy);

  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  EXPECT_EQ(RunUntilFailure(*engine), EngineErrorCode::EngineExecutionFailure);
}

// The same rewind of a slot of a batch: the look-ahead cycle of the stopped turn fails, and the rewind must fail before it
// mutates the Request, not at the next BeginSlot.
TEST_F(Qwen4GraphEngineTest, MultiSlotAFailingLookAheadFailsAnExplicitRewindBeforeTheRequestIsMutated) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_status_check = true;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  ASSERT_EQ(RunToCompletion(*engine, request).finish_reason, GenerationFinishReason::StopString);

  ASSERT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_FALSE(device_->context_healthy);

  // A retry keeps failing, and so does the next step.
  device_->fail_status_check = false;
  EXPECT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  EXPECT_EQ(RunUntilFailure(*engine), EngineErrorCode::EngineExecutionFailure);
}

TEST_F(Qwen4GraphEngineTest, DeviceErrorBitsAfterACanceledTurnAreSurfacedOnTheNextRun) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_GE(engine->Run(buffer), 1u);
  ASSERT_GE(engine->Run(buffer), 1u);
  ASSERT_TRUE(device_->inflight());

  device_->fail_status_check = true;
  EXPECT_TRUE(engine->CancelRequest(request, turn));
  ASSERT_EQ(engine->Run(buffer), 1u);
  EXPECT_EQ(buffer[0].finish_reason, GenerationFinishReason::Canceled);

  // When the next request claims the slot, Release() drains the canceled cycle and surfaces the device status error.
  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  bool saw_failure = false;
  for (int i = 0; i < 10 && engine->HasPendingRequests() && !saw_failure; ++i) {
    const size_t count = engine->Run(buffer);
    for (size_t j = 0; j < count; ++j) {
      if (buffer[j].flags & EngineEventFlagFailed) {
        saw_failure = true;
        EXPECT_EQ(buffer[j].error_code, EngineErrorCode::EngineExecutionFailure);
      }
    }
  }
  EXPECT_TRUE(saw_failure);
  EXPECT_EQ(device_->status_checks, 1u);
}

// The wasted look-ahead cycle of a stop-string or canceled turn is never waited for, so its record stays unconsumed: the
// device reports its validation failure only once it was drained, and a Reset() would erase it. The executor must
// therefore drain and check before it lets anything reset the device.
TEST_F(Qwen4GraphEngineTest, AFailureOfTheLookAheadCycleVisibleOnlyAfterDrainSurfacesWhenAStopStringTurnIsRewound) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_cycle = 2;  // cycle 1 completes the stop string; cycle 2 is the look-ahead nobody waits for
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  const uint64_t turn = request->BeginTurn(Prompt(5), options);

  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::StopString);  // the turn itself is fine
  EXPECT_EQ(outcome.failure_flags, 0u);
  EXPECT_TRUE(device_->inflight());  // the record of the look-ahead cycle is unconsumed...
  EXPECT_TRUE(device_->running());   // ...and nothing has synchronized the stream yet
  EXPECT_EQ(device_->status_checks, 0u);

  EXPECT_THROW(request->RewindToStartOfTurn(turn), std::runtime_error);
  EXPECT_TRUE(device_->inflight());  // Drain() completed the cycle without consuming its record
  EXPECT_FALSE(device_->running());
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status"}));  // the only Reset was the first turn's
}

TEST_F(Qwen4GraphEngineTest, AFailureOfTheLookAheadCycleVisibleOnlyAfterDrainFailsTheNextRequestInsteadOfBeingResetAway) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  device_->fail_cycle = 2;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  request->BeginTurn(Prompt(5), options);
  ASSERT_EQ(RunToCompletion(*engine, request).finish_reason, GenerationFinishReason::StopString);
  ASSERT_TRUE(device_->inflight());

  // The next request claims the slot: Release() drains the unconsumed cycle and checks the device before any Reset().
  device_->overrides.clear();
  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  const auto failure = RunUntilFailure(*engine);

  ASSERT_TRUE(failure.has_value()) << "the error bits of the drained cycle were never reported";
  EXPECT_EQ(*failure, EngineErrorCode::EngineExecutionFailure);
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status"}));  // no Reset() erased the bits first
  EXPECT_EQ(device_->CallCount("expect:5"), 1u);                                      // only the first request's announcement
}

TEST_F(Qwen4GraphEngineTest, AFailureOfTheLookAheadCycleVisibleOnlyAfterDrainSurfacesAfterACancellation) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;
  device_->fail_cycle = 2;  // the cycle Advance enqueued
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  const uint64_t turn = request->BeginTurn(Prompt(5), options);
  std::array<EngineEvent, 8> buffer;
  ASSERT_GE(engine->Run(buffer), 1u);  // prefill and the first token
  ASSERT_GE(engine->Run(buffer), 1u);  // cycle 1; cycle 2 is running
  ASSERT_TRUE(device_->running());

  EXPECT_TRUE(engine->CancelRequest(request, turn));
  ASSERT_EQ(engine->Run(buffer), 1u);
  EXPECT_EQ(buffer[0].finish_reason, GenerationFinishReason::Canceled);
  EXPECT_EQ(buffer[0].flags & EngineEventFlagFailed, 0u);  // cancellation does not wait for the device
  EXPECT_TRUE(device_->running());

  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/4);
  const auto failure = RunUntilFailure(*engine);

  ASSERT_TRUE(failure.has_value()) << "the error bits of the canceled cycle were never reported";
  EXPECT_EQ(*failure, EngineErrorCode::EngineExecutionFailure);
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status"}));
}

TEST_F(Qwen4GraphEngineTest, ADrainedLookAheadCycleWithoutErrorBitsIsCheckedAndTheNextRequestRuns) {
  device_->overrides[5] = 5;
  device_->overrides[6] = 6;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options;
  options.request = request;
  options.max_generated_tokens = 20;
  options.stop_strings = {"STOP"};
  request->BeginTurn(Prompt(5), options);
  ASSERT_EQ(RunToCompletion(*engine, request).finish_reason, GenerationFinishReason::StopString);

  device_->overrides.clear();
  auto next = Begin(*engine, Prompt(5, 25), /*max_generated_tokens=*/3);
  const auto outcome = RunToCompletion(*engine, next);

  EXPECT_EQ(outcome.failure_flags, 0u);
  EXPECT_EQ(outcome.tokens, Expected(5, 3));
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status", "reset", "status"}));
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheReusesExactPromptAcrossClosedRequests) {
  device_->prefix_caching = true;
  auto engine = MakeEngine();
  const auto prompt = Prompt(13);
  auto cold = Begin(*engine, prompt, 7);
  const auto cold_result = RunToCompletion(*engine, cold);
  EXPECT_EQ(cold_result.usage.cached_prompt_tokens, 0u);
  cold->Close();
  const auto calls = device_->calls.size();

  auto warm = Begin(*engine, prompt, 7);
  const auto warm_result = RunToCompletion(*engine, warm);
  EXPECT_EQ(warm_result.tokens, cold_result.tokens);
  EXPECT_EQ(warm_result.usage.cached_prompt_tokens, prompt.size());
  EXPECT_EQ(device_->CallCount("restore:13"), 1u);
  for (size_t i = calls; i < device_->calls.size(); ++i)
    EXPECT_NE(device_->calls[i].find("prefill:"), 0u);
  ASSERT_TRUE(engine->PrefixCacheStats());
  EXPECT_EQ(engine->PrefixCacheStats()->hits, 1u);
  EXPECT_EQ(engine->PrefixCacheStats()->matched_tokens, prompt.size());
  EXPECT_EQ(device_->CallCount("capture"), 1u);
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheRestoresLongestPrefixAndOnlyIngestsSuffix) {
  device_->prefix_caching = true;
  device_->dense_prefill = true;
  device_->preferred_chunk = 4;
  auto engine = MakeEngine();
  auto cold = Begin(*engine, Prompt(5), 3);
  RunToCompletion(*engine, cold);
  cold->Close();
  const auto prefill_calls = device_->prefill_totals.size();

  auto warm = Begin(*engine, Prompt(14), 3);
  const auto result = RunToCompletion(*engine, warm);
  EXPECT_EQ(result.tokens, Expected(14, 3));
  EXPECT_EQ(result.usage.cached_prompt_tokens, 5u);
  EXPECT_EQ(device_->CallCount("restore:5"), 1u);
  EXPECT_EQ(device_->prefill_totals.size() - prefill_calls, 3u);
  EXPECT_EQ(device_->prefill_totals.back(), 14u);
  EXPECT_EQ(engine->PrefixCacheStats()->matched_tokens, 5u);
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheDoesNotRestoreDivergentState) {
  device_->prefix_caching = true;
  device_->max_prefix_snapshots = 1;
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(13), 2);
  RunToCompletion(*engine, first);
  first->Close();

  auto different = Prompt(13);
  different.back() += 1;
  auto second = Begin(*engine, different, 2);
  EXPECT_EQ(RunToCompletion(*engine, second).usage.cached_prompt_tokens, 0u);
  second->Close();

  auto original = Begin(*engine, Prompt(13), 2);
  EXPECT_EQ(RunToCompletion(*engine, original).usage.cached_prompt_tokens, 0u);
  EXPECT_EQ(device_->CallCount("restore:13"), 0u);
  EXPECT_EQ(engine->PrefixCacheStats()->hits, 0u);
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCachePrunesEvictedStateEvenWhenPublicationFails) {
  for (bool allocation_failure : {false, true}) {
    device_ = std::make_shared<ScriptedQwen4Device>();
    device_->prefix_caching = true;
    device_->max_prefix_snapshots = 1;
    auto engine = MakeEngine();
    auto first = Begin(*engine, Prompt(13), 2);
    RunToCompletion(*engine, first);
    first->Close();

    device_->fail_capture_after_eviction = allocation_failure;
    device_->refuse_capture_after_eviction = !allocation_failure;
    auto different = Prompt(13);
    different.back() += 1;
    auto second = Begin(*engine, different, 2);
    EXPECT_EQ(RunToCompletion(*engine, second).usage.cached_prompt_tokens, 0u);
    EXPECT_EQ(engine->PrefixCacheStats()->evictions, 1u);
    EXPECT_EQ(engine->PrefixCacheStats()->publication_refusals, 1u);
    second->Close();

    device_->fail_capture_after_eviction = false;
    device_->refuse_capture_after_eviction = false;
    auto original = Begin(*engine, Prompt(13), 2);
    const auto result = RunToCompletion(*engine, original);
    EXPECT_EQ(result.tokens, Expected(13, 2));
    EXPECT_EQ(result.usage.cached_prompt_tokens, 0u);
    EXPECT_EQ(device_->CallCount("restore:13"), 0u);
    EXPECT_EQ(engine->PrefixCacheStats()->evictions, 1u);
    EXPECT_TRUE(device_->ContextIsHealthy());
  }
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheDoesNotCreditReusedPriorTurnHistoryAsNewInput) {
  device_->prefix_caching = true;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), 3);
  RunToCompletion(*engine, request);
  TurnOptions options = Limit(2);
  options.request = request;
  request->BeginTurn(std::array<int32_t, 2>{30, 31}, options);
  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.tokens, Expected(10, 2));
  EXPECT_EQ(result.usage.cached_prompt_tokens, 0u);
  EXPECT_EQ(device_->CallCount("restore:5"), 1u);
  EXPECT_EQ(engine->PrefixCacheStats()->matched_tokens, 5u);
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheExactHitHonorsEosAndOneTokenBudget) {
  for (bool eos : {false, true}) {
    device_ = std::make_shared<ScriptedQwen4Device>();
    device_->prefix_caching = true;
    if (eos) device_->overrides[5] = kEos;
    auto engine = MakeEngine();
    auto cold = Begin(*engine, Prompt(5), 1);
    const auto expected = RunToCompletion(*engine, cold);
    cold->Close();
    auto warm = Begin(*engine, Prompt(5), 1);
    const auto result = RunToCompletion(*engine, warm);
    EXPECT_EQ(result.tokens, expected.tokens);
    EXPECT_EQ(result.finish_reason, expected.finish_reason);
    EXPECT_EQ(result.finished_events, 1u);
    EXPECT_EQ(result.usage.cached_prompt_tokens, 5u);
    EXPECT_EQ(device_->CallCount("prefill:0"), 0u);
    EXPECT_EQ(device_->cycles_enqueued, 0u);
  }
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheCreditsOnlyTheNewInputInsideASharedCheckpoint) {
  device_->prefix_caching = true;
  auto engine = MakeEngine();
  auto shared_prompt = Prompt(5);
  const auto generated = Expected(5, 3);
  shared_prompt.insert(shared_prompt.end(), generated.begin(), generated.end());
  shared_prompt.insert(shared_prompt.end(), {30, 31, 32});
  auto other = Begin(*engine, shared_prompt, 1);
  RunToCompletion(*engine, other);
  other->Close();

  auto request = Begin(*engine, Prompt(5), 3);
  RunToCompletion(*engine, request);
  TurnOptions options = Limit(2);
  options.request = request;
  request->BeginTurn(std::array<int32_t, 5>{30, 31, 32, 33, 34}, options);
  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.tokens, Expected(13, 2));
  EXPECT_EQ(result.usage.cached_prompt_tokens, 3u);
  EXPECT_EQ(device_->CallCount("restore:11"), 1u);
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheAllocationFailureLeavesGenerationUsable) {
  device_->prefix_caching = true;
  device_->fail_capture_allocation = true;
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(5), 3);
  EXPECT_EQ(RunToCompletion(*engine, first).tokens, Expected(5, 3));
  first->Close();
  auto next = Begin(*engine, Prompt(5), 3);
  EXPECT_EQ(RunToCompletion(*engine, next).tokens, Expected(5, 3));
  EXPECT_EQ(engine->PrefixCacheStats()->hits, 0u);
  EXPECT_GT(engine->PrefixCacheStats()->publication_refusals, 0u);
  EXPECT_TRUE(device_->ContextIsHealthy());
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheRefusedCaptureIsCountedWithoutBreakingGeneration) {
  device_->prefix_caching = true;
  device_->max_prefix_snapshots = 0;
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(13), 3);
  EXPECT_EQ(RunToCompletion(*engine, request).tokens, Expected(13, 3));
  EXPECT_EQ(engine->PrefixCacheStats()->publication_refusals, 1u);
  EXPECT_EQ(device_->CallCount("capture"), 1u);
  EXPECT_TRUE(device_->ContextIsHealthy());
}

TEST_F(Qwen4GraphEngineTest, NativePrefixCacheTransferFailureRemainsFatal) {
  device_->prefix_caching = true;
  auto engine = MakeEngine();
  auto first = Begin(*engine, Prompt(5), 3);
  RunToCompletion(*engine, first);
  first->Close();
  device_->fail_restore = true;
  auto next = Begin(*engine, Prompt(5), 3);
  EXPECT_EQ(RunUntilFailure(*engine), EngineErrorCode::EngineExecutionFailure);
  EXPECT_FALSE(device_->ContextIsHealthy());
  EXPECT_EQ(engine->PrefixCacheStats()->hits, 0u);
}

TEST_F(Qwen4GraphEngineTest, CapabilitiesAreHonest) {
  auto engine = MakeEngine();
  const auto capabilities = engine->GetCapabilities();
  EXPECT_EQ(capabilities.configured_max_batch_size, 1u);
  EXPECT_EQ(capabilities.max_request_length, static_cast<uint64_t>(device_->Capacity() - Qwen4DecodeDevice::kReservedTail));
  EXPECT_EQ(engine->MaxDraftTokensPerStep(), 0u);
  EXPECT_FALSE(engine->PrefixCacheStats().has_value());

  RequestOptions too_long;
  too_long.max_session_tokens = capabilities.max_request_length + 1;
  try {
    engine->CreateRequest(too_long);
    FAIL() << "a session longer than the KV capacity must be rejected";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("max_request_length"), std::string::npos) << error.what();
  }
  RequestOptions at_limit;
  at_limit.max_session_tokens = capabilities.max_request_length;
  EXPECT_NO_THROW(engine->CreateRequest(at_limit));
}

TEST_F(Qwen4GraphEngineTest, MaxRequestLengthIsTheSmallerOfTheModelContextLengthAndTheKvCapacity) {
  const int kv_limit = device_->Capacity() - Qwen4DecodeDevice::kReservedTail;

  model_->config_->model.context_length = kv_limit - 10;
  EXPECT_EQ(MakeEngine()->GetCapabilities().max_request_length, static_cast<uint64_t>(kv_limit - 10));

  model_->config_->model.context_length = kv_limit + 10;
  EXPECT_EQ(MakeEngine()->GetCapabilities().max_request_length, static_cast<uint64_t>(kv_limit));
}

// A verify step of several rows keeps a longer tail of the store free than the default one, and a store no longer than that
// tail holds no request at all: the session reports 0 and not a length that wrapped around from the negative difference.
TEST_F(Qwen4GraphEngineTest, TheLongestRequestFollowsTheTailTheDeviceKeepsFree) {
  const auto longest = [](const std::shared_ptr<ScriptedQwen4Device>& device) {
    return Qwen4GraphSession{device, Qwen4GraphSession::Options{}}.MaxRequestLength();
  };
  EXPECT_EQ(longest(device_), 64u);  // capacity 68, the default tail of 4
  device_->reserved_tail = 8;        // a verify step of 8 rows
  EXPECT_EQ(longest(device_), 60u);

  const auto small = std::make_shared<ScriptedQwen4Device>(6);
  small->reserved_tail = 5;
  EXPECT_EQ(longest(small), 1u);
  small->reserved_tail = 6;
  EXPECT_EQ(longest(small), 0u);
  small->reserved_tail = 8;
  EXPECT_EQ(longest(small), 0u) << "the store is shorter than the tail";
}

TEST_F(Qwen4GraphEngineTest, UnsupportedTurnOptionsAreRejectedBeforeTheRequestChanges) {
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  const auto prompt = Prompt(4);
  const auto expect_rejected = [&](const char* label, TurnOptions options, const char* expected_fragment) {
    options.request = request;
    try {
      request->BeginTurn(prompt, options);
      ADD_FAILURE() << label << " must be rejected";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string{error.what()}.find(expected_fragment), std::string::npos) << label << ": " << error.what();
    }
    EXPECT_TRUE(request->IsAwaitingFirstTurn()) << label << " mutated the request";
  };

  TurnOptions sampled;
  sampled.do_sample = true;
  sampled.top_k = 5;
  sampled.temperature = 0.7f;
  expect_rejected("sampling", sampled, "cannot sample on this device");

  TurnOptions penalty;
  penalty.repetition_penalty = 1.2f;
  expect_rejected("repetition_penalty", penalty, "repetition_penalty");

  TurnOptions ngram;
  ngram.no_repeat_ngram_size = 3;
  expect_rejected("no_repeat_ngram_size", ngram, "no_repeat_ngram_size");

  TurnOptions minimum;
  minimum.min_generated_tokens = 4;
  expect_rejected("min_generated_tokens", minimum, "min_generated_tokens");

  TurnOptions seeded;
  seeded.seed = 7;
  expect_rejected("seed", seeded, "seed");

  TurnOptions guided;
  guided.guidance_type = "lark_grammar";
  guided.guidance_data = "start: \"a\"";
  expect_rejected("guidance", guided, "guidance");

  // The same request still starts a plain greedy turn.
  TurnOptions greedy = Limit(2);
  greedy.request = request;
  EXPECT_NO_THROW(request->BeginTurn(prompt, greedy));
  EXPECT_EQ(RunToCompletion(*engine, request).tokens, Expected(4, 2));
}

TEST_F(Qwen4GraphEngineTest, UnsupportedGuidanceIsRejectedBeforeTheTurnStarts) {
  // In a guidance build test a backend without a logits callback; otherwise test a capable backend.
  device_->sampling_supported = !USE_GUIDANCE;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  const auto prompt = Prompt(4);
  auto options = Limit(2);
  options.request = request;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: <[32]>";
  EXPECT_THROW(request->BeginTurn(prompt, options), std::runtime_error);
  EXPECT_TRUE(request->IsAwaitingFirstTurn());
  EXPECT_TRUE(device_->calls.empty());

  options.guidance_type.clear();
  options.guidance_data.clear();
  request->BeginTurn(prompt, options);
  EXPECT_EQ(RunToCompletion(*engine, request).tokens, Expected(4, 2));
}

#if USE_GUIDANCE
TEST_F(Qwen4GraphEngineTest, GuidedAdmissionRejectsUnsupportedOptionsWithoutMutatingRequest) {
  model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  model_->config_->engine.dynamic_batching.reset();
  device_->sampling_supported = true;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  const auto prompt = Prompt(4);
  auto options = Limit(8);
  options.request = request;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: <[32]>";
  options.do_sample = true;
  options.top_k = 5;
  EXPECT_THROW(request->BeginTurn(prompt, options), std::runtime_error);
  options.do_sample = false;
  options.top_k.reset();
  options.guidance_fast_forward = true;
  EXPECT_THROW(request->BeginTurn(prompt, options), std::runtime_error);
  options.guidance_fast_forward = false;
  options.guidance_data = "start: missing_rule";
  EXPECT_THROW(request->BeginTurn(prompt, options), std::runtime_error);
  EXPECT_TRUE(request->IsAwaitingFirstTurn());
  EXPECT_TRUE(device_->calls.empty());
}

TEST_F(Qwen4GraphEngineTest, GuidedTurnsMaskPrefillAndDecodeUntilAnEosAliasIsLegal) {
  model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  model_->config_->engine.dynamic_batching.reset();
  model_->config_->model.eos_token_id = {98, 57};
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[57] = 5.0f;
  device_->sampled_logits[98] = 4.0f;
  device_->sampled_logits[32] = 3.0f;  // A is preferred even after it has already been consumed.
  device_->sampled_logits[34] = 2.0f;  // C
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(8);
  options.request = request;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: <[32]> <[34]>";
  request->BeginTurn(Prompt(4), options);

  const auto outcome = RunToCompletion(*engine, request);
  EXPECT_EQ(outcome.failure_flags, 0u);
  EXPECT_EQ(outcome.tokens, (std::vector<int32_t>{32, 34}));
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcome.terminal_token_id, 57);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_proposed, 0u);
}

TEST_F(Qwen4GraphEngineTest, GuidedTurnBypassesSharedPrefixAndCanContinueAfterItsLimit) {
  model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  model_->config_->engine.dynamic_batching.reset();
  device_->prefix_caching = true;
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[32] = 3.0f;
  auto engine = MakeEngine();
  const auto prompt = Prompt(5);
  auto unguided = Begin(*engine, prompt, 1);
  RunToCompletion(*engine, unguided);
  unguided->Close();
  ASSERT_EQ(device_->CallCount("capture"), 1u);

  auto request = engine->CreateRequest();
  auto guided = Limit(1);
  guided.request = request;
  guided.guidance_type = "lark_grammar";
  guided.guidance_data = "start: <[32]> <[34]>";
  request->BeginTurn(prompt, guided);
  const auto limited = RunToCompletion(*engine, request);
  EXPECT_EQ(limited.tokens, (std::vector<int32_t>{32}));
  EXPECT_EQ(limited.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(limited.usage.cached_prompt_tokens, 0u);
  EXPECT_EQ(device_->CallCount("restore:5"), 0u);

  auto follow_up = Limit(2);
  follow_up.request = request;
  const std::vector<int32_t> input{40};
  request->BeginTurn(input, follow_up);
  EXPECT_EQ(RunToCompletion(*engine, request).tokens, Expected(prompt.size() + 2, 2));
}

TEST_F(Qwen4GraphEngineTest, GuidanceDeadEndAtPrefillDoesNotStartDecode) {
  model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  model_->config_->engine.dynamic_batching.reset();
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -std::numeric_limits<float>::infinity());
  device_->sampled_logits[32] = 1.0f;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(8);
  options.request = request;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: <[34]>";
  const auto turn = request->BeginTurn(Prompt(4), options);

  EXPECT_EQ(RunUntilFailure(*engine), EngineErrorCode::GuidanceDeadEnd);
  EXPECT_EQ(device_->cycles_enqueued, 0u);
  EXPECT_THROW(request->BeginTurn(Prompt(4), options), std::runtime_error);
  EXPECT_THROW(engine->RewindRequestToStartOfTurn(request, turn), std::runtime_error);
  EXPECT_EQ(RunToCompletion(*engine, Begin(*engine, Prompt(4), 2)).tokens, Expected(4, 2));
}

TEST_F(Qwen4GraphEngineTest, GuidedSlotJoinsNeighborsAndFailsWithoutRetiringThem) {
  model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  model_->config_->engine.dynamic_batching.reset();
  device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -std::numeric_limits<float>::infinity());
  device_->sampled_logits[32] = 1.0f;
  auto engine = MakeEngine();
  auto guided = engine->CreateRequest();
  auto options = Limit(12);
  options.request = guided;
  options.guidance_type = "lark_grammar";
  options.guidance_data = "start: <[32]> <[32]> <[34]>";
  guided->BeginTurn(Prompt(4), options);
  auto neighbor = Begin(*engine, Prompt(4, 20), 12);

  const auto outcomes = RunAllToCompletion(*engine, {guided, neighbor});
  EXPECT_EQ(outcomes[0].tokens, (std::vector<int32_t>{32, 32}));
  EXPECT_NE(outcomes[0].failure_flags & EngineEventFlagFailed, 0u);
  EXPECT_EQ(outcomes[1].failure_flags, 0u);
  EXPECT_EQ(outcomes[1].tokens, Expected(4, 12));
  EXPECT_GT(engine->GetSpeculativeStats().draft_tokens_proposed, 0u);
  EXPECT_EQ(RunToCompletion(*engine, Begin(*engine, Prompt(4), 3)).tokens, Expected(4, 3));
}

TEST_F(Qwen4GraphEngineTest, GuidedSlotResumesAfterItsOnlyPeerIsRetired) {
  for (const bool close : {false, true}) {
    SCOPED_TRACE(close ? "close peer" : "cancel peer");
    model_ = CreateModel(GetOrtEnv(), MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
    model_->config_->engine.dynamic_batching.reset();
    model_->config_->model.eos_token_id = {98};
    device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
    device_->sampling_supported = true;
    device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
    device_->sampled_logits[98] = 5.0f;
    device_->sampled_logits[32] = 3.0f;
    device_->sampled_logits[34] = 2.0f;
    auto engine = MakeEngine();
    auto guided = engine->CreateRequest();
    auto options = Limit(8);
    options.request = guided;
    options.guidance_type = "lark_grammar";
    options.guidance_data = "start: <[32]> <[34]>";
    guided->BeginTurn(Prompt(4), options);

    auto peer = engine->CreateRequest();
    options = Limit(12);
    options.request = peer;
    const auto turn = peer->BeginTurn(Prompt(4, 20), options);
    std::array<EngineEvent, 16> events;
    ASSERT_EQ(engine->Run(events), 2u);
    EXPECT_EQ(device_->CallCount("enqueue_batch:1"), 1u);
    if (close) {
      peer->Close();
    } else {
      ASSERT_TRUE(engine->CancelRequest(peer, turn));
    }

    const auto outcome = RunToCompletion(*engine, guided);
    EXPECT_EQ(outcome.failure_flags, 0u);
    EXPECT_EQ(outcome.tokens, (std::vector<int32_t>{34}));
    EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::EosToken);
    EXPECT_EQ(RunToCompletion(*engine, Begin(*engine, Prompt(4), 3)).tokens, Expected(4, 3));
  }
}
#endif

TEST_F(Qwen4GraphEngineTest, SampledTurnsUseTheTargetDistributionAndDoNotCountDrafts) {
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 2.0f;
  device_->sampled_logits[13] = 1.0f;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions options = Limit(8);
  options.request = request;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;
  options.temperature = 0.7f;
  ASSERT_NO_THROW(request->BeginTurn(Prompt(9), options));
  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.failure_flags, 0u);
  EXPECT_EQ(result.tokens, std::vector<int32_t>(8, 12));
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_proposed, 0u);
  EXPECT_EQ(engine->GetSpeculativeStats().draft_forward_passes, 0u);
  request->Close();

  auto greedy = Begin(*engine, Prompt(4), 2);
  EXPECT_EQ(RunToCompletion(*engine, greedy).tokens, Expected(4, 2));
}

TEST_F(Qwen4GraphEngineTest, SampledRequestsHaveIndependentReproducibleRandomStreams) {
  model_->config_->search.random_seed = 17;
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = device_->sampled_logits[13] = 0.0f;
  auto engine = MakeEngine();
  std::vector<int32_t> first;
  for (int i = 0; i < 2; ++i) {
    auto request = engine->CreateRequest();
    auto options = Limit(24);
    options.request = request;
    options.do_sample = true;
    options.top_k = 2;
    options.top_p = 1.0f;
    options.temperature = 1.0f;
    request->BeginTurn(Prompt(4), options);
    const auto result = RunToCompletion(*engine, request);
    ASSERT_EQ(result.failure_flags, 0u);
    ASSERT_EQ(result.tokens.size(), 24u);
    EXPECT_NE(std::find(result.tokens.begin(), result.tokens.end(), 12), result.tokens.end());
    EXPECT_NE(std::find(result.tokens.begin(), result.tokens.end(), 13), result.tokens.end());
    if (i == 0)
      first = result.tokens;
    else
      EXPECT_EQ(result.tokens, first);
    request->Close();
  }
}

TEST_F(Qwen4GraphEngineTest, SampledAndGreedySlotsKeepIndependentTokenPolicies) {
  device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 2.0f;
  device_->sampled_logits[13] = 1.0f;
  auto engine = MakeEngine();
  auto sampled = engine->CreateRequest();
  auto options = Limit(6);
  options.request = sampled;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;
  sampled->BeginTurn(Prompt(4), options);
  auto greedy = Begin(*engine, Prompt(4), 6);
  const auto results = RunAllToCompletion(*engine, {sampled, greedy});
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].failure_flags, 0u);
  EXPECT_EQ(results[1].failure_flags, 0u);
  EXPECT_EQ(results[0].tokens, std::vector<int32_t>(6, 12));
  EXPECT_EQ(results[1].tokens, Expected(4, 6));
}

TEST_F(Qwen4GraphEngineTest, CancelingSampledLookAheadDoesNotSampleARetiredRequest) {
  device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 0.0f;
  auto engine = MakeEngine();
  auto sampled = engine->CreateRequest();
  auto options = Limit(20);
  options.request = sampled;
  options.do_sample = true;
  options.top_k = 2;
  const auto turn = sampled->BeginTurn(Prompt(4), options);
  auto greedy = Begin(*engine, Prompt(4), 20);
  std::array<EngineEvent, 64> events;
  ASSERT_GT(engine->Run(events), 0u);
  ASSERT_GT(engine->Run(events), 0u);
  ASSERT_TRUE(engine->CancelRequest(sampled, turn));
  engine->Run(events);
  const auto remaining = RunToCompletion(*engine, greedy);
  EXPECT_EQ(remaining.failure_flags, 0u) << testing::PrintToString(device_->calls);
}

TEST_F(Qwen4GraphEngineTest, SampledStopStringRetiresSamplerBeforeDrainingLookAhead) {
  device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[5] = 0.0f;  // "ST"
  auto engine = MakeEngine();
  auto sampled = engine->CreateRequest();
  auto options = Limit(20);
  options.request = sampled;
  options.do_sample = true;
  options.top_k = 2;
  options.stop_strings = {"ST"};
  sampled->BeginTurn(Prompt(4), options);
  auto greedy = Begin(*engine, Prompt(4), 20);
  std::array<EngineEvent, 64> events;
  ASSERT_GT(engine->Run(events), 0u);
  EXPECT_FALSE(device_->samplers[0]);
  EXPECT_FALSE(device_->sampled_draft_callbacks[0]);
  EXPECT_EQ(RunToCompletion(*engine, greedy).failure_flags, 0u);
  EXPECT_EQ(sampled->FinishReason(), GenerationFinishReason::StopString);
}

TEST_F(Qwen4GraphEngineTest, SampledDraftRatioVerificationAcceptsMatchingDraftsAndReportsStats) {
  model_->config_->search.random_seed = 42;
  device_->SetDrafts(3, {3});
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 4.0f;
  device_->sampled_logits[13] = 0.0f;
  // Draft distribution matches target support tightly on token 12 -> every draft is accepted.
  device_->sampled_draft_tokens = {12, 12, 12};
  device_->sampled_draft_dist_indices = {{12}, {12}, {12}};
  device_->sampled_draft_dist_probs = {{1.0f}, {1.0f}, {1.0f}};
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(9);
  options.request = request;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;  // nucleus collapses to token 12 (p_target(12) == 1.0)
  options.temperature = 1.0f;
  request->BeginTurn(Prompt(4), options);
  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.failure_flags, 0u);
  EXPECT_EQ(result.tokens, std::vector<int32_t>(9, 12));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 2u);
  EXPECT_EQ(stats.draft_tokens_proposed, 6u);
  EXPECT_EQ(stats.draft_tokens_accepted, 6u);
  EXPECT_EQ(stats.draft_forward_passes, 2u);
  EXPECT_FALSE(device_->sampled_draft_callbacks[0]);
  request->Close();
}

TEST_F(Qwen4GraphEngineTest, SampledDraftRatioVerificationRejectsOutOfSupportDraftAndResamplesTarget) {
  model_->config_->search.random_seed = 7;
  device_->SetDrafts(2, {0});
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[14] = 5.0f;
  // Proposed draft token 15 has zero probability under target narrow nucleus -> always rejected,
  // and correction token must come from target support (token 14).
  device_->sampled_draft_tokens = {15, 15};
  device_->sampled_draft_dist_indices = {{15}, {15}};
  device_->sampled_draft_dist_probs = {{1.0f}, {1.0f}};
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(5);
  options.request = request;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;
  options.temperature = 1.0f;
  request->BeginTurn(Prompt(4), options);
  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.failure_flags, 0u);
  EXPECT_EQ(result.tokens, std::vector<int32_t>(5, 14));
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 4u);
  EXPECT_EQ(stats.draft_tokens_proposed, 8u);
  EXPECT_EQ(stats.draft_tokens_accepted, 0u);
  request->Close();
}

TEST_F(Qwen4GraphEngineTest, SampledDraftLatticeAndGreedyPathCallbacksWorkAndRespectStopTokens) {
  model_->config_->search.random_seed = 99;
  device_->SetDrafts(2, {2});
  device_->sampling_supported = true;
  const int32_t eos = model_->config_->model.eos_token_id.front();
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 5.0f;
  // Empty draft_dist_* exercises GreedyPath verification (sample target and match).
  device_->sampled_draft_tokens = {12, 12};
  device_->sampled_draft_dist_indices.clear();
  device_->sampled_draft_dist_probs.clear();
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(4);
  options.request = request;
  options.do_sample = true;
  options.top_k = 2;
  options.top_p = 0.01f;
  options.temperature = 1.0f;
  request->BeginTurn(Prompt(4), options);

  // Run one step so the request transitions from Pending to Executing (prefill + first token).
  std::array<EngineEvent, 16> events;
  const size_t first_events = engine->Run(events);
  ASSERT_GT(first_events, 0u);

  // Directly exercise Request::SampleExternalDraftLattice and SampleExternalDraftDistribution
  // while the sampled turn is active.
  std::vector<int32_t> cand_ids = {12, 13, 12, 13};  // [steps=2, top_k=2]
  std::vector<float> scores = {4.0f, 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 0.0f, 4.0f};
  std::vector<int32_t> lattice_tokens;
  std::vector<std::vector<int32_t>> lattice_idx;
  std::vector<std::vector<float>> lattice_probs;
  request->SampleExternalDraftLattice(2, cand_ids, scores, 2, lattice_tokens, lattice_idx, lattice_probs);
  EXPECT_EQ(lattice_tokens, (std::vector<int32_t>{12, 12}));
  ASSERT_EQ(lattice_idx.size(), 2u);
  EXPECT_EQ(lattice_idx[0], (std::vector<int32_t>{12}));
  EXPECT_EQ(request->SampleExternalDraftDistribution(std::array<int32_t, 1>{12}, std::array<float, 1>{1.0f}), 12);

  // Stop token verification reports is_stop=true.
  std::vector<float> eos_logits(model_->config_->model.vocab_size, -1000.0f);
  eos_logits[eos] = 5.0f;
  const auto eos_ver = request->VerifyExternalSampledDraftRow(eos_logits, eos, {}, {});
  EXPECT_EQ(eos_ver.token, eos);
  EXPECT_TRUE(eos_ver.accepted);
  EXPECT_TRUE(eos_ver.is_stop);

  const auto result = RunToCompletion(*engine, request);
  EXPECT_EQ(result.failure_flags, 0u);
  EXPECT_EQ(result.tokens, std::vector<int32_t>(3, 12));  // 1 token already emitted above + 3 remaining
  EXPECT_EQ(engine->GetSpeculativeStats().draft_tokens_accepted, 2u);
  request->Close();
}

// ---- tree verify steps -------------------------------------------------------------------------
TEST(Qwen4TreeWalkTest, FollowsTheConfirmedChildrenAndReportsWhatItExamined) {
  // 0 -> {1: 5, 2: 6}, 2 -> {3: 7, 4: 8}, 4 -> {5: 9}
  const std::vector<int32_t> tokens{0, 5, 6, 7, 8, 9};
  const std::vector<int32_t> parents{-1, 0, 0, 2, 2, 4};
  struct Case {
    const char* name;
    std::vector<int32_t> target;  // the tokens the target selects along the walk
    size_t max_tokens;
    int32_t stop;
    std::vector<int32_t> path;
    std::vector<int> examined;
    bool ends_on_draft;
    bool ends_past_leaf;
  };
  const Case cases[] = {
      {"past the deepest leaf", {6, 8, 9, 3}, 8, -1, {0, 2, 4, 5}, {2, 4, 5, 5}, false, true},
      {"past a sibling leaf", {5, 3}, 8, -1, {0, 1}, {1, 1}, false, true},
      {"no child matches", {6, 3}, 8, -1, {0, 2}, {2, 4}, false, false},
      {"nothing accepted", {3}, 8, -1, {0}, {2}, false, false},
      {"out of tokens on a draft", {6, 8}, 2, -1, {0, 2}, {2, 4}, true, false},
      {"out of tokens on a correction", {6, 3}, 2, -1, {0, 2}, {2, 4}, false, false},
      {"a stop token among the drafts", {6, 8}, 8, 8, {0, 2}, {2, 4}, true, false},
      {"a stop token as the correction", {6, 3}, 8, 3, {0, 2}, {2, 4}, false, false},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    size_t selected = 0;
    const auto walk = WalkQwen4Tree(
        parents, c.max_tokens,
        [&](int, std::span<const int> children, int& accepted) {
          const int32_t token = c.target.at(selected++);  // throws when the walk asks for a token too many
          for (size_t i = 0; i < children.size() && accepted < 0; ++i) {
            if (tokens[static_cast<size_t>(children[i])] == token) accepted = static_cast<int>(i);
          }
          return token;
        },
        [&](int32_t token) { return token == c.stop; });
    EXPECT_EQ(walk.tokens, c.target);
    EXPECT_EQ(walk.path, c.path);
    EXPECT_EQ(std::vector<int>(walk.verification.examined.begin(),
                               walk.verification.examined.begin() + static_cast<std::ptrdiff_t>(walk.tokens.size())),
              c.examined);
    EXPECT_EQ(walk.verification.ends_on_draft, c.ends_on_draft);
    EXPECT_EQ(walk.verification.ends_past_leaf, c.ends_past_leaf);
    EXPECT_EQ(walk.verification.ends_turn, c.target.back() == c.stop);
  }
}

TEST_F(Qwen4GraphEngineTest, ASeededTreeTurnThatEndsOnAnAcceptedBranchContinuesLikeATurnWithoutDrafts) {
  SpeculativeStats first_stats;
  const auto two_turns = [&](bool tree, int32_t a, int32_t b, const TurnOptions& first) {
    device_ = std::make_shared<ScriptedQwen4Device>();
    // Both tokens of the target's support at every node: a walk accepts two drafts and draws a bonus token.
    if (tree) device_->SetTree({0, a, b, a, b, a, b}, {-1, 0, 0, 1, 1, 2, 2});
    device_->sampling_supported = true;
    device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
    device_->sampled_logits[a] = device_->sampled_logits[b] = 0.0f;
    auto engine = MakeEngine();
    auto request = engine->CreateRequest();
    std::vector<int32_t> tokens;
    for (auto options : {first, Limit(12)}) {
      options.request = request;
      options.do_sample = true;
      options.top_k = 2;
      options.top_p = 1.0f;
      options.temperature = 1.0f;
      request->BeginTurn(Prompt(4), options);
      const auto turn = RunToCompletion(*engine, request);
      EXPECT_EQ(turn.failure_flags, 0u);
      if (options.stop_strings.empty()) {
        EXPECT_EQ(turn.tokens.size(), *options.max_generated_tokens);
      } else {
        EXPECT_EQ(turn.finish_reason, GenerationFinishReason::StopString);
        // The walk or the first token has shown that the turn is over: no cycle runs ahead.
        if (tree) EXPECT_FALSE(device_->inflight());
      }
      if (tokens.empty()) first_stats = engine->GetSpeculativeStats();
      tokens.insert(tokens.end(), turn.tokens.begin(), turn.tokens.end());
    }
    request->Close();
    return tokens;
  };
  {
    SCOPED_TRACE("the token limit");
    model_->config_->search.random_seed = 17;
    // 1 token from the prompt, 3 from a whole walk and 2 from one that the limit ends on its second draft.
    const auto tokens = two_turns(true, 12, 13, Limit(6));
    EXPECT_EQ(first_stats.draft_tokens_accepted, 4u);
    EXPECT_EQ(first_stats.bonus_tokens, 1u);
    EXPECT_EQ(first_stats.correction_tokens, 0u);
    EXPECT_EQ(first_stats.tokens_discarded, 0u);
    EXPECT_EQ(tokens, two_turns(false, 12, 13, Limit(6)));
  }
  // Tokens 5 and 6 decode to "ST" and "OP". Over the seeds, the stop strings complete on the first token of a turn, on a
  // draft and on a bonus token.
  for (const char* stop : {"STOP", "ST"}) {
    for (int seed = 1; seed <= 8; ++seed) {
      SCOPED_TRACE(std::string{stop} + ", seed " + std::to_string(seed));
      model_->config_->search.random_seed = seed;
      auto first = Limit(50);
      first.stop_strings = {stop};
      const auto tokens = two_turns(true, 5, 6, first);
      EXPECT_EQ(first_stats.tokens_discarded, 0u);
      EXPECT_EQ(tokens, two_turns(false, 5, 6, first));
    }
  }
}

TEST_F(Qwen4GraphEngineTest, TreeRoundsCountTheSiblingsTheyExaminedAndTheKindOfTheirLastToken) {
  const auto run = [&](std::vector<int32_t> tokens, std::vector<int32_t> parents, size_t limit) {
    device_ = std::make_shared<ScriptedQwen4Device>();
    device_->SetTree(std::move(tokens), std::move(parents));
    auto engine = MakeEngine();
    auto request = Begin(*engine, Prompt(4), limit);
    EXPECT_EQ(RunToCompletion(*engine, request).tokens, Expected(4, limit));
    request->Close();
    return engine->GetSpeculativeStats();
  };
  const int32_t first = device_->TokenAt(5);
  const int32_t second = device_->TokenAt(6);
  {
    SCOPED_TRACE("the second of two sibling leaves, then a bonus");
    const auto stats = run({0, 3, first}, {-1, 0, 0}, 3);
    EXPECT_EQ(stats.rounds, 1u);
    EXPECT_EQ(stats.draft_tokens_proposed, 2u);
    EXPECT_EQ(stats.draft_tokens_evaluated, 2u);
    EXPECT_EQ(stats.draft_tokens_accepted, 1u);
    EXPECT_EQ(stats.bonus_tokens, 1u);
    EXPECT_EQ(stats.correction_tokens, 0u);
  }
  {
    SCOPED_TRACE("no child of the accepted draft matches");
    const auto stats = run({0, first, 3, 4, 5}, {-1, 0, 0, 1, 1}, 3);
    EXPECT_EQ(stats.draft_tokens_evaluated, 3u);
    EXPECT_EQ(stats.draft_tokens_accepted, 1u);
    EXPECT_EQ(stats.bonus_tokens, 0u);
    EXPECT_EQ(stats.correction_tokens, 1u);
  }
  {
    SCOPED_TRACE("the turn ends on a draft");
    const auto stats = run({0, first, 3, 4, second}, {-1, 0, 0, 1, 1}, 3);
    EXPECT_EQ(stats.draft_tokens_evaluated, 3u);
    EXPECT_EQ(stats.draft_tokens_accepted, 2u);
    EXPECT_EQ(stats.bonus_tokens, 0u);
    EXPECT_EQ(stats.correction_tokens, 0u);
    EXPECT_EQ(stats.tokens_discarded, 0u);
  }
  {
    SCOPED_TRACE("the drafter runs but proposes no node");
    const auto stats = run({0}, {-1}, 3);
    EXPECT_EQ(stats.rounds, 2u);
    EXPECT_EQ(stats.draft_forward_passes, 2u);
    EXPECT_EQ(stats.draft_tokens_proposed, 0u);
    EXPECT_EQ(stats.target_verify_forward_passes, 0u);
  }
}

TEST_F(Qwen4GraphEngineTest, SampledTurnsAreAdmittedWhileAPerTurnSeedIsStillRejected) {
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 0.0f;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  TurnOptions seeded = Limit(2);
  seeded.request = request;
  seeded.do_sample = true;
  seeded.top_k = 2;
  seeded.seed = 7;
  try {
    request->BeginTurn(Prompt(4), seeded);
    ADD_FAILURE() << "a per-turn seed must be rejected";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("per-turn seed"), std::string::npos) << message;
    EXPECT_EQ(message.find("cannot sample"), std::string::npos) << message;
  }
  EXPECT_TRUE(request->IsAwaitingFirstTurn());

  TurnOptions sampled = Limit(2);
  sampled.request = request;
  sampled.do_sample = true;
  sampled.top_k = 2;
  ASSERT_NO_THROW(request->BeginTurn(Prompt(4), sampled));
  EXPECT_EQ(RunToCompletion(*engine, request).tokens, std::vector<int32_t>(2, 12));
}

TEST_F(Qwen4GraphEngineTest, DraftSamplersReportUnsampleableProposalsAsRecoverable) {
  device_->SetDrafts(2, {2});
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 5.0f;
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(4);
  options.request = request;
  options.do_sample = true;
  options.top_k = 2;
  options.temperature = 1.0f;
  request->BeginTurn(Prompt(4), options);
  std::array<EngineEvent, 16> events;
  ASSERT_GT(engine->Run(events), 0u);
  const auto callbacks = device_->sampled_draft_callbacks[0];
  ASSERT_TRUE(callbacks.sample_lattice);
  ASSERT_TRUE(callbacks.sample_distribution);

  std::vector<int32_t> tokens;
  std::vector<std::vector<int32_t>> indices;
  std::vector<std::vector<float>> probs;
  const std::vector<int32_t> candidates{12, 13, 12, 13};  // [steps=2, top_k=2]
  // A malformed lattice (top_k 0) and one with non-finite scores are proposal failures the device recovers from.
  EXPECT_THROW(callbacks.sample_lattice(0, candidates, {}, 2, tokens, indices, probs), Qwen4DraftProposalError);
  const std::vector<float> nan_scores(8, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW(callbacks.sample_lattice(2, candidates, nan_scores, 2, tokens, indices, probs), Qwen4DraftProposalError);
  // Even a NaN outside the kept top-k must be rejected before the sort comparator sees it.
  const std::vector<int32_t> wide_candidates{12, 13, 14, 12, 13, 14};
  std::vector<float> mixed_scores(18, 0.0f);
  mixed_scores[0] = 4.0f;
  mixed_scores[2] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(callbacks.sample_lattice(3, wide_candidates, mixed_scores, 2, tokens, indices, probs),
               Qwen4DraftProposalError);
  for (const auto& invalid : std::vector<std::vector<float>>{
           {0.0f, 0.0f}, {-1.0f, 2.0f}, {1.0f, std::numeric_limits<float>::quiet_NaN()}, {1.0f, std::numeric_limits<float>::infinity()}}) {
    EXPECT_THROW(callbacks.sample_distribution(std::array<int32_t, 2>{12, 13}, invalid), Qwen4DraftProposalError);
  }
  EXPECT_THROW(callbacks.sample_distribution({}, {}), Qwen4DraftProposalError);
  EXPECT_THROW(callbacks.sample_distribution(std::array<int32_t, 2>{12, 13}, std::array<float, 1>{1.0f}),
               Qwen4DraftProposalError);

  // A Request that no longer runs a sampled turn is a state error: it stays fatal (not a proposal failure).
  ASSERT_EQ(RunToCompletion(*engine, request).failure_flags, 0u);
  const std::vector<float> scores{4.0f, 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 0.0f, 4.0f};
  try {
    callbacks.sample_lattice(2, candidates, scores, 2, tokens, indices, probs);
    ADD_FAILURE() << "sampling for a finished turn must fail";
  } catch (const Qwen4DraftProposalError& error) {
    ADD_FAILURE() << "a finished turn was reported as a recoverable proposal failure: " << error.what();
  } catch (const std::logic_error&) {
  }
}

TEST_F(Qwen4GraphEngineTest, InvalidDraftDistributionFallsBackOnlyItsLiveSlot) {
  device_ = std::make_shared<ScriptedQwen4Device>(68, true, 2);
  device_->SetDrafts(2, {2});
  device_->sampling_supported = true;
  device_->sampled_logits.assign(model_->config_->model.vocab_size, -1000.0f);
  device_->sampled_logits[12] = 5.0f;
  std::array<size_t, 2> proposals{};
  device_->sample_proposal = [&](size_t slot, const Qwen4DecodeDevice::SampledDraftCallbacks& callbacks,
                                 auto& tokens, auto& indices, auto& probs) {
    std::vector<std::vector<TargetTokenSelection>> distributions(1, std::vector<TargetTokenSelection>(2));
    for (auto& row : distributions[0]) {
      row.indices = {12};
      row.probs = {slot == 0 ? 0.0f : 1.0f};
    }
    std::string failure;
    const bool sampled = SampleQwen4DraftProposal(Config::Model::Dflash2::SampledProposal::Independent, 2,
                                                  {}, distributions, {}, callbacks, tokens, indices, probs, failure);
    ++proposals[slot];
    EXPECT_EQ(sampled, slot != 0);
    EXPECT_EQ(tokens.size(), slot == 0 ? 0u : 2u);
    EXPECT_EQ(failure.empty(), slot != 0);
  };
  auto engine = MakeEngine();
  std::vector<std::shared_ptr<Request>> requests;
  for (int slot = 0; slot < 2; ++slot) {
    auto request = engine->CreateRequest();
    auto options = Limit(8);
    options.request = request;
    options.do_sample = true;
    options.top_k = 2;
    request->BeginTurn(Prompt(4), options);
    requests.push_back(std::move(request));
  }
  const auto results = RunAllToCompletion(*engine, requests);
  for (const auto& result : results) {
    EXPECT_EQ(result.failure_flags, 0u);
    EXPECT_EQ(result.tokens, std::vector<int32_t>(8, 12));
  }
  EXPECT_GT(proposals[0], 0u);
  EXPECT_GT(proposals[1], 0u);
  EXPECT_GT(engine->GetSpeculativeStats().draft_tokens_accepted, 0u);
}

TEST_F(Qwen4GraphEngineTest, ADeviceFailureIsFatalAndReportedThroughTheEngineErrorTaxonomy) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;  // the first step ingests the whole prompt
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/10);
  std::array<EngineEvent, 8> buffer;
  ASSERT_GE(engine->Run(buffer), 1u);  // prefill and the first token succeed
  device_->fail_wait = true;

  const size_t count = engine->Run(buffer);
  ASSERT_GE(count, 1u);
  bool saw_failure = false;
  for (size_t i = 0; i < count; ++i) {
    if (buffer[i].flags & EngineEventFlagFailed) {
      saw_failure = true;
      EXPECT_EQ(buffer[i].error_code, EngineErrorCode::EngineExecutionFailure);
    }
  }
  EXPECT_TRUE(saw_failure);
  EXPECT_THROW(engine->Run(buffer), std::exception);  // the Engine is no longer healthy
}

TEST_F(Qwen4GraphEngineTest, DestroyingTheEngineDrainsTheDevice) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;  // the first step ingests the whole prompt
  {
    auto engine = MakeEngine();
    auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/10);
    std::array<EngineEvent, 8> buffer;
    ASSERT_GE(engine->Run(buffer), 1u);
    ASSERT_GE(engine->Run(buffer), 1u);
    ASSERT_TRUE(device_->running());
  }
  EXPECT_FALSE(device_->running());  // the cycle was waited for (its record stays unconsumed)
  EXPECT_GE(device_->CallCount("drain"), 1u);
}

TEST_F(Qwen4GraphEngineTest, ANewEngineOverAUsedDeviceStartsFromACleanDevice) {
  model_->config_->model.qwen4_graph.prefill.chunk = 64;
  {
    auto engine = MakeEngine();
    auto request = Begin(*engine, Prompt(5), /*max_generated_tokens=*/3);
    ASSERT_EQ(RunToCompletion(*engine, request).tokens, Expected(5, 3));
  }
  const size_t resets = device_->CallCount("reset");

  // The device kept the first Engine's decode state; the next Engine must not prefill on top of it.
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(6, 20), /*max_generated_tokens=*/3);
  const auto outcome = RunToCompletion(*engine, request);

  EXPECT_EQ(device_->CallCount("reset"), resets + 1);
  EXPECT_EQ(device_->ingested, Prompt(6, 20));
  EXPECT_EQ(outcome.tokens, Expected(6, 3));
}

TEST_F(Qwen4GraphEngineTest, MalformedCycleWidthFailsBeforeAnyCandidateCanMutateTheRequest) {
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(3), 10);
  std::array<EngineEvent, 16> events;
  ASSERT_GT(engine->Run(events), 0u);  // prompt prediction
  const auto retained = request->TokensCpu();
  const std::vector<int32_t> before(retained.begin(), retained.end());
  device_->malformed_cycle_count = true;
  engine->Run(events);
  const auto after = request->TokensCpu();
  EXPECT_EQ(std::vector<int32_t>(after.begin(), after.end()), before);
  EXPECT_FALSE(device_->context_healthy);
}

TEST_F(Qwen4GraphEngineTest, FailureHealthPersistsWhenANewEngineTriesToLeaseTheSameContext) {
  auto engine = MakeEngine();
  auto request = Begin(*engine, Prompt(3), 10);
  std::array<EngineEvent, 16> events;
  engine->Run(events);
  device_->fail_wait = true;
  engine->Run(events);
  EXPECT_FALSE(device_->context_healthy);
  engine.reset();
  device_->fail_wait = false;
  EXPECT_THROW(MakeEngine(), std::runtime_error);
}

// ---- cache manager contract ------------------------------------------------------------------

TEST_F(Qwen4GraphEngineTest, TheCacheManagerHoldsExactlyOneRow) {
  auto engine = MakeEngine();
  auto session = std::make_shared<Qwen4GraphSession>(device_, Qwen4GraphSession::Options{});
  Qwen4GraphCacheManager cache{model_, session};
  auto a = engine->CreateRequest();
  auto b = engine->CreateRequest();
  a->BeginTurn(Prompt(3));
  b->BeginTurn(Prompt(3));

  EXPECT_FALSE(cache.CanAllocate({}));
  EXPECT_FALSE(cache.CanAllocate({a, b}));
  ASSERT_TRUE(cache.CanAllocate({a}));
  cache.Allocate({a});
  EXPECT_EQ(cache.ResidentRequestCount(), 1u);
  EXPECT_TRUE(cache.IsResident(a));
  EXPECT_FALSE(cache.IsResident(b));
  EXPECT_FALSE(cache.CanAllocate({b})) << "an active resident row cannot be replaced";
  EXPECT_THROW(cache.Allocate({b}), std::runtime_error);

  std::vector<std::shared_ptr<Request>> wrong{b};
  EXPECT_THROW(cache.Deallocate(wrong), std::runtime_error);
  std::vector<std::shared_ptr<Request>> right{a};
  cache.Deallocate(right);
  EXPECT_EQ(cache.ResidentRequestCount(), 0u);
  EXPECT_TRUE(cache.CanAllocate({b}));
  EXPECT_EQ(cache.MaxBatchSize(), 1u);
  EXPECT_EQ(cache.MaxStaticRequestLength(), static_cast<size_t>(device_->Capacity() - Qwen4DecodeDevice::kReservedTail));
  EXPECT_FALSE(cache.SupportsDynamicBatching());
}

TEST_F(Qwen4GraphEngineTest, DynamicBatchingConfigurationIsRejected) {
  model_->config_->engine.dynamic_batching = Config::Engine::DynamicBatching{};
  EXPECT_THROW(CreateQwen4GraphDependencies(model_, device_), std::runtime_error);
}

TEST_F(Qwen4GraphEngineTest, InvalidPromptTokenIdsAreRejectedAtTurnAdmissionWithoutPoisoningTheDevice) {
  auto engine = MakeEngine();
  auto request = engine->CreateRequest();
  auto options = Limit(3);
  options.request = request;
  const int32_t vocab_size = model_->config_->model.vocab_size;

  for (const int32_t bad_id : {int32_t{-1}, vocab_size}) {
    const std::array<int32_t, 3> bad_prompt = {12, bad_id, 14};
    EXPECT_THROW(request->BeginTurn(bad_prompt, options), std::invalid_argument) << bad_id;
    EXPECT_TRUE(request->IsAwaitingFirstTurn());
    EXPECT_EQ(request->CurrentSequenceLength(), 0);
    EXPECT_TRUE(device_->ContextIsHealthy());
    EXPECT_TRUE(device_->calls.empty());
  }

  // The caller can immediately retry with a valid prompt on the same Request and Engine.
  request->BeginTurn(Prompt(5), options);
  const auto outcome = RunToCompletion(*engine, request);
  EXPECT_EQ(outcome.finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcome.tokens, Expected(5, 3));
}

TEST_F(Qwen4GraphEngineTest, MultiSlotRaggedBatchDecodesConcurrentRequestsOfDifferentPromptAndDecodeLengths) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/4);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();
  EXPECT_EQ(engine->GetCapabilities().configured_max_batch_size, 4u);

  const auto p0 = Prompt(3, 12);
  const auto p1 = Prompt(11, 20);  // 2 prefill chunks (8 + 3)
  const auto p2 = Prompt(6, 30);
  const auto p3 = Prompt(8, 40);

  auto r0 = Begin(*engine, p0, /*max_generated_tokens=*/4);
  auto r1 = Begin(*engine, p1, /*max_generated_tokens=*/7);
  auto r2 = Begin(*engine, p2, /*max_generated_tokens=*/2);
  auto r3 = Begin(*engine, p3, /*max_generated_tokens=*/5);

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  std::map<const Request*, GenerationFinishReason> reasons;
  while (engine->HasPendingRequests()) {
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      const EngineEvent& ev = buffer[i];
      ASSERT_EQ(ev.flags & EngineEventFlagFailed, 0u);
      if (ev.flags & EngineEventFlagToken) {
        emitted[ev.request.get()].push_back(ev.token);
      }
      if (ev.flags & EngineEventFlagTurnFinished) {
        reasons[ev.request.get()] = ev.finish_reason;
      }
    }
  }

  EXPECT_EQ(emitted[r0.get()], Expected(3, 4));
  EXPECT_EQ(emitted[r1.get()], Expected(11, 7));
  EXPECT_EQ(emitted[r2.get()], Expected(6, 2));
  EXPECT_EQ(emitted[r3.get()], Expected(8, 5));
  EXPECT_EQ(reasons[r0.get()], GenerationFinishReason::TurnLimit);
  EXPECT_EQ(reasons[r1.get()], GenerationFinishReason::TurnLimit);
  EXPECT_EQ(reasons[r2.get()], GenerationFinishReason::TurnLimit);
  EXPECT_EQ(reasons[r3.get()], GenerationFinishReason::TurnLimit);
  EXPECT_EQ(device_->slot_ingested(0), p0);
  EXPECT_EQ(device_->slot_ingested(1), p1);
  EXPECT_EQ(device_->slot_ingested(2), p2);
  EXPECT_EQ(device_->slot_ingested(3), p3);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotEvictsCompletedSlotsForQueuedRequests) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  auto engine = MakeEngine();
  EXPECT_EQ(engine->GetCapabilities().configured_max_batch_size, 2u);

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/6);
  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);  // queues until r0 finishes

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  while (engine->HasPendingRequests()) {
    const size_t count = engine.get()->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      if (buffer[i].flags & EngineEventFlagToken) {
        emitted[buffer[i].request.get()].push_back(buffer[i].token);
      }
    }
  }

  EXPECT_EQ(emitted[r0.get()], Expected(4, 2));
  EXPECT_EQ(emitted[r1.get()], Expected(5, 6));
  EXPECT_EQ(emitted[r2.get()], Expected(7, 3));
}

// While a slot of the batch waits for its prompt the next cycle must not start: the executor passes defer_next_cycle to the
// advance of the finished cycle (the device would otherwise enqueue the next one on its own, over the idle rows of the
// newcomer's slot) and enqueues the cycle of every slot after the newcomer's prompt. Without a newcomer the device is left to
// enqueue it during the advance.
TEST_F(Qwen4GraphEngineTest, MultiSlotTheNextCycleIsDeferredOnlyWhileASlotStillNeedsItsPrompt) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  auto engine = MakeEngine();

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/6);
  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);  // takes the slot of r0 once it has finished

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
    }
  }
  EXPECT_EQ(emitted[r0.get()], Expected(4, 2));
  EXPECT_EQ(emitted[r1.get()], Expected(5, 6));
  EXPECT_EQ(emitted[r2.get()], Expected(7, 3));

  const auto& calls = device_->calls;
  const auto is_enqueue = [](const std::string& call) { return call.rfind("enqueue_batch:", 0) == 0; };

  // r0 finishes while r1 goes on and nobody waits for a prompt yet: the device enqueues r1's next cycle itself.
  const auto plain = std::find(calls.begin(), calls.end(), "advance_batch:1");
  ASSERT_NE(plain, calls.end());
  ASSERT_NE(plain + 1, calls.end());
  EXPECT_EQ(*(plain + 1), "enqueue_batch:1");

  // r2 has taken the slot of r0: the cycle of r1 is advanced but not followed by another, r2's prompt is ingested, and the
  // next cycle runs both slots.
  const auto deferred = std::find(calls.begin(), calls.end(), "advance_batch:1:deferred");
  ASSERT_NE(deferred, calls.end());
  EXPECT_EQ(std::count(calls.begin(), calls.end(), "advance_batch:1:deferred"), 1);
  const auto prompt = std::find(deferred, calls.end(), "prefill_slot:0:7");
  ASSERT_NE(prompt, calls.end());
  EXPECT_EQ(std::find_if(deferred, prompt, is_enqueue), prompt) << "a cycle was enqueued before the newcomer's prompt";
  ASSERT_NE(prompt + 1, calls.end());
  const auto next_cycle = std::find_if(prompt, calls.end(), is_enqueue);
  ASSERT_NE(next_cycle, calls.end());
  EXPECT_EQ(*next_cycle, "enqueue_batch:2");
}

// Three slots end three different ways (end-of-sequence token, stop string, turn limit) while a fourth request waits for a
// slot. The scripted stream is a function of the position, so the prompt lengths keep the overrides of the slots apart. The
// end of a slot must neither change the tokens of the others nor reset a slot that is still decoding, and the cycle that was
// already running for the slot that stopped by a stop string (the device cannot know about it) is dropped harmlessly.
TEST_F(Qwen4GraphEngineTest, MultiSlotEosStopStringAndTurnLimitEndsLeaveTheOtherSlotsUntouched) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/3);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  device_->overrides[8] = kEos;  // the request of 5 prompt tokens: positions 5..7 are delivered, 8 ends the turn
  device_->overrides[15] = 5;    // the request of 12 prompt tokens: tokens 5 and 6 decode to "ST" and "OP"
  device_->overrides[16] = 6;
  auto engine = MakeEngine();

  const auto eos_prompt = Prompt(5, 12);
  const auto stop_prompt = Prompt(12, 20);
  const auto limit_prompt = Prompt(20, 30);
  const auto queued_prompt = Prompt(3, 40);
  auto eos = Begin(*engine, eos_prompt, /*max_generated_tokens=*/20);
  auto stop = BeginWithStopString(*engine, stop_prompt, /*max_generated_tokens=*/20);
  auto limit = Begin(*engine, limit_prompt, /*max_generated_tokens=*/10);
  auto queued = Begin(*engine, queued_prompt, /*max_generated_tokens=*/4);  // takes the slot of the first request to end

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  std::map<const Request*, GenerationFinishReason> reasons;
  std::map<const Request*, int32_t> matched_stop_string;
  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
      if (buffer[i].flags & EngineEventFlagTurnFinished) {
        reasons[buffer[i].request.get()] = buffer[i].finish_reason;
        matched_stop_string[buffer[i].request.get()] = buffer[i].matched_stop_string_index;
      }
    }
  }

  EXPECT_EQ(emitted[eos.get()], Expected(5, 3));
  EXPECT_EQ(reasons[eos.get()], GenerationFinishReason::EosToken);
  EXPECT_EQ(emitted[stop.get()],
            (std::vector<int32_t>{device_->TokenAt(12), device_->TokenAt(13), device_->TokenAt(14), 5, 6}));
  EXPECT_EQ(reasons[stop.get()], GenerationFinishReason::StopString);
  EXPECT_EQ(matched_stop_string[stop.get()], 0);
  EXPECT_EQ(emitted[limit.get()], Expected(20, 10));
  EXPECT_EQ(reasons[limit.get()], GenerationFinishReason::TurnLimit);
  EXPECT_EQ(emitted[queued.get()], Expected(3, 4));
  EXPECT_EQ(reasons[queued.get()], GenerationFinishReason::TurnLimit);

  EXPECT_EQ(device_->slot_ingested(0), queued_prompt) << "the queued request must take the slot of the first one to end";
  EXPECT_EQ(device_->slot_ingested(1), stop_prompt);
  EXPECT_EQ(device_->slot_ingested(2), limit_prompt);
  EXPECT_EQ(device_->CallCount("reset_slot:0"), 1u);
  EXPECT_EQ(device_->CallCount("reset_slot:1"), 0u) << "a slot that was never handed over is not reset";
  EXPECT_EQ(device_->CallCount("reset_slot:2"), 0u) << "a slot that was never handed over is not reset";
}

TEST_F(Qwen4GraphEngineTest, MultiSlotReadyDecodersAdvanceBetweenPromptChunksInEitherSlotOrder) {
  for (const size_t long_slot : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE("long prompt in slot " + std::to_string(long_slot));
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    auto engine = MakeEngine();

    const size_t short_slot = 1 - long_slot;
    const auto long_prompt = Prompt(40, 12);  // five chunks, enough for the short request to finish first
    const auto short_prompt = Prompt(3, 30);
    auto first = Begin(*engine, long_slot == 0 ? std::span<const int32_t>{long_prompt} : std::span<const int32_t>{short_prompt},
                       /*max_generated_tokens=*/4);
    auto second = Begin(*engine, long_slot == 0 ? std::span<const int32_t>{short_prompt} : std::span<const int32_t>{long_prompt},
                        /*max_generated_tokens=*/4);
    const Request* long_request = (long_slot == 0 ? first : second).get();
    const Request* short_request = (long_slot == 0 ? second : first).get();

    std::array<EngineEvent, 16> buffer;
    std::map<const Request*, std::vector<int32_t>> emitted;
    for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
      ASSERT_LT(runs, 1000u) << "the Engine did not finish";
      const size_t count = engine->Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
        if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
      }
      if (runs == 0) {
        EXPECT_EQ(emitted[short_request], Expected(3, 1)) << "the short prompt's first token comes with its own prompt";
        EXPECT_TRUE(emitted[long_request].empty());
      }
      if (runs == 1) {
        EXPECT_GT(emitted[short_request].size(), 1u) << "ready decoding stalled behind a prompt chunk";
        EXPECT_TRUE(emitted[long_request].empty());
      }
      if (runs == 2) {
        EXPECT_EQ(emitted[short_request], Expected(3, 4));
        EXPECT_TRUE(emitted[long_request].empty());
      }
    }
    EXPECT_EQ(emitted[long_request], Expected(40, 4));
    EXPECT_EQ(emitted[short_request], Expected(3, 4));

    const auto& calls = device_->calls;
    const std::string last_chunk = "begin_slot:" + std::to_string(long_slot) + ":1";
    const auto chunk = std::find(calls.begin(), calls.end(), last_chunk);
    ASSERT_NE(chunk, calls.end());
    const auto cycle = std::find_if(calls.begin(), calls.end(), [](const std::string& c) { return c.rfind("enqueue_batch:", 0) == 0; });
    ASSERT_NE(cycle, calls.end());
    EXPECT_LT(cycle - calls.begin(), chunk - calls.begin()) << "decoding waited for the longest prompt";
    EXPECT_EQ(device_->CallCount("prefill_slot:" + std::to_string(short_slot) + ":3"), 1u);
    EXPECT_EQ(device_->CallCount("prefill_slot:" + std::to_string(long_slot) + ":8"), 5u);
  }
}

// Cancel a partially ingested prompt while its peer has a decode cycle in flight.
TEST_F(Qwen4GraphEngineTest, MultiSlotCancelingTheOnlySlotStillIngestingItsPromptLetsTheOtherSlotGoOn) {
  for (const size_t long_slot : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE("long prompt in slot " + std::to_string(long_slot));
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    auto engine = MakeEngine();

    const auto long_prompt = Prompt(20, 12);
    const auto short_prompt = Prompt(3, 30);
    std::shared_ptr<Request> requests[2];
    uint64_t turns[2]{};
    for (size_t slot = 0; slot < 2; ++slot) {
      const auto& prompt = slot == long_slot ? long_prompt : short_prompt;
      requests[slot] = engine->CreateRequest();
      auto options = Limit(4);
      options.request = requests[slot];
      turns[slot] = requests[slot]->BeginTurn(prompt, options);
    }

    std::array<EngineEvent, 16> buffer;
    std::map<const Request*, std::vector<int32_t>> emitted;
    const auto drain = [&](size_t count) {
      for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u) << "the Engine failed";
        if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
      }
    };
    drain(engine->Run(buffer));
    ASSERT_TRUE(engine->CancelRequest(requests[long_slot], turns[long_slot]));
    for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
      ASSERT_LT(runs, 1000u) << "the Engine did not finish";
      drain(engine->Run(buffer));
    }
    EXPECT_EQ(emitted[requests[1 - long_slot].get()], Expected(3, 4));
    EXPECT_TRUE(emitted[requests[long_slot].get()].empty());
    EXPECT_EQ(device_->CallCount("prefill_slot:" + std::to_string(long_slot) + ":8"), 1u);
    EXPECT_EQ(device_->CallCount("prefill_slot:" + std::to_string(long_slot) + ":4"), 0u) << "the canceled prompt went on";
    EXPECT_EQ(device_->CallCount("enqueue_batch:2"), 0u) << "the canceled slot was part of a cycle";
    EXPECT_GE(device_->CallCount("enqueue_batch:1"), 1u);
  }
}

// The same cancellation when the survivor has been decoding since before the long prompt arrived.
TEST_F(Qwen4GraphEngineTest, MultiSlotCancelingALongPromptThatArrivedWhileASlotWasDecodingLetsThatSlotGoOn) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();

  auto decoder = Begin(*engine, Prompt(3, 30), /*max_generated_tokens=*/30);
  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  const auto drain = [&](size_t count) {
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u) << "the Engine failed";
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
    }
  };
  drain(engine->Run(buffer));  // the prompt, its first token and the first cycle
  drain(engine->Run(buffer));  // that cycle's tokens and the next cycle
  ASSERT_TRUE(engine->HasPendingRequests());

  auto newcomer = engine->CreateRequest();
  auto options = Limit(4);
  options.request = newcomer;
  const uint64_t newcomer_turn = newcomer->BeginTurn(Prompt(20, 12), options);
  drain(engine->Run(buffer));  // collects the cycle, defers the next one and ingests the first chunk of the newcomer
  ASSERT_EQ(device_->CallCount("prefill_slot:1:8"), 1u);
  ASSERT_EQ(device_->CallCount("advance_batch:1:deferred"), 1u);
  ASSERT_TRUE(engine->CancelRequest(newcomer, newcomer_turn));

  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    drain(engine->Run(buffer));
  }
  EXPECT_EQ(emitted[decoder.get()], Expected(3, 30));
  EXPECT_TRUE(emitted[newcomer.get()].empty());
  EXPECT_EQ(device_->CallCount("prefill_slot:1:4"), 0u) << "the canceled prompt went on";
}

// A request canceled part way through its prompt is displaced when two newcomers need both slots, and its next turn then
// restarts it from scratch. The scheduler must still know it, or the request would never run again.
TEST_F(Qwen4GraphEngineTest, MultiSlotACanceledPrefillRequestRunsAgainAfterNewcomersTookItsSlot) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();

  auto canceled = engine->CreateRequest();
  auto canceled_options = Limit(3);
  canceled_options.request = canceled;
  const uint64_t canceled_turn = canceled->BeginTurn(Prompt(20, 12), canceled_options);
  std::array<EngineEvent, 16> buffer;
  ASSERT_EQ(engine->Run(buffer), 0u);  // the first chunk of the prompt
  ASSERT_TRUE(engine->CancelRequest(canceled, canceled_turn));
  while (engine->HasPendingRequests()) engine->Run(buffer);

  auto first = Begin(*engine, Prompt(4, 30), /*max_generated_tokens=*/3);
  auto second = Begin(*engine, Prompt(5, 50), /*max_generated_tokens=*/3);
  std::map<const Request*, std::vector<int32_t>> emitted;
  const auto drain = [&] {
    for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
      ASSERT_LT(runs, 1000u) << "the Engine did not finish";
      const size_t count = engine->Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u) << "the Engine failed";
        if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
      }
    }
  };
  drain();
  EXPECT_EQ(emitted[first.get()], Expected(4, 3));
  EXPECT_EQ(emitted[second.get()], Expected(5, 3));

  auto restart = Limit(3);
  restart.request = canceled;
  canceled->BeginTurn(Prompt(5, 40), restart);
  ASSERT_TRUE(engine->HasPendingRequests()) << "the restarted request is not known to the scheduler";
  drain();
  EXPECT_EQ(emitted[canceled.get()], Expected(25, 3));  // the canceled prompt of 20 tokens, then the 5 of the new turn
}

// The prompt length of a slot is the slot's own state of the device. Slot 0 announces 20 tokens and ingests its first
// chunk, slot 1 then announces 5 tokens, and slot 0's later chunks must still be told 20 (a process-wide variable would
// have been overwritten by slot 1). The executor must not touch the process environment at all.
TEST_F(Qwen4GraphEngineTest, MultiSlotPromptLengthsAreAnnouncedPerSlotThroughTheDeviceAndNeverThroughTheEnvironment) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();

  ScopedProcessEnv sentinel{Qwen4OrtEnv::kPrefillTotalTokens, "424242"};
  const auto p0 = Prompt(20, 12);  // chunks of 8, 8 and 4
  const auto p1 = Prompt(5, 30);   // one chunk, in the step of slot 0's first one
  auto r0 = Begin(*engine, p0, /*max_generated_tokens=*/3);
  auto r1 = Begin(*engine, p1, /*max_generated_tokens=*/3);

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
    }
  }
  EXPECT_EQ(emitted[r0.get()], Expected(20, 3));
  EXPECT_EQ(emitted[r1.get()], Expected(5, 3));
  ASSERT_EQ(device_->slot_ingested(0), p0);
  ASSERT_EQ(device_->slot_ingested(1), p1);

  // Every chunk was told the length of its own slot's prompt, in the order the slots ran.
  using SlotTotal = std::pair<size_t, size_t>;
  EXPECT_EQ(device_->slot_prefill_totals, (std::vector<SlotTotal>{{0, 20}, {1, 5}, {0, 20}, {0, 20}}));
  const auto position = [&](const std::string& call) {
    return std::find(device_->calls.begin(), device_->calls.end(), call) - device_->calls.begin();
  };
  ASSERT_EQ(device_->CallCount("expect_slot:0:20"), 1u);
  ASSERT_EQ(device_->CallCount("expect_slot:1:5"), 1u);
  EXPECT_LT(position("expect_slot:0:20"), position("prefill_slot:0:8"));
  EXPECT_LT(position("expect_slot:1:5"), position("prefill_slot:1:5"));
  EXPECT_EQ(device_->slot_expected_prefill(0), 0u) << "the length is spent when the slot starts decoding";
  EXPECT_EQ(device_->slot_expected_prefill(1), 0u);

  const char* published = std::getenv(Qwen4OrtEnv::kPrefillTotalTokens);
  ASSERT_NE(published, nullptr);
  EXPECT_STREQ(published, "424242") << "the executor must not publish the prompt length in the process environment";
}

// A slot that a queued Request takes over is reset first, then told the length of the new prompt before its first chunk.
TEST_F(Qwen4GraphEngineTest, MultiSlotAReplacedSlotIsAnnouncedTheLengthOfItsNewPromptAfterItsReset) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  auto engine = MakeEngine();

  ScopedProcessEnv sentinel{Qwen4OrtEnv::kPrefillTotalTokens, "424242"};
  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/6);
  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);  // takes slot 0 when r0 is over

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
    }
  }
  EXPECT_EQ(emitted[r0.get()], Expected(4, 2));
  EXPECT_EQ(emitted[r1.get()], Expected(5, 6));
  EXPECT_EQ(emitted[r2.get()], Expected(7, 3));

  using SlotTotal = std::pair<size_t, size_t>;
  EXPECT_EQ(device_->slot_prefill_totals, (std::vector<SlotTotal>{{0, 4}, {1, 5}, {0, 7}}));
  const auto last = [&](const std::string& call) {
    return std::find(device_->calls.rbegin(), device_->calls.rend(), call) - device_->calls.rbegin();
  };
  ASSERT_EQ(device_->CallCount("expect_slot:0:7"), 1u);
  EXPECT_GT(last("reset_slot:0"), last("expect_slot:0:7")) << "the reset of the slot comes before the announcement";
  EXPECT_GT(last("expect_slot:0:7"), last("prefill_slot:0:7")) << "and the announcement before the first chunk";

  const char* published = std::getenv(Qwen4OrtEnv::kPrefillTotalTokens);
  ASSERT_NE(published, nullptr);
  EXPECT_STREQ(published, "424242");
}

// ---- multi-slot device status ----------------------------------------------------------------

// The error bits of a batched cycle live in the slot that ran it. A request that is canceled while its cycle is in flight
// leaves them unreported, and the next request that takes the slot must not reset them away: the Engine fails with the
// device error instead.
TEST_F(Qwen4GraphEngineTest, MultiSlotDeferredErrorBitsOfACanceledSlotAreReportedBeforeANewRequestTakesIt) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  device_->fail_slot_cycle = {{1, 2}};  // the second batched cycle leaves error bits in slot 1
  auto engine = MakeEngine();

  auto r0 = Begin(*engine, Prompt(5, 10), /*max_generated_tokens=*/30);
  auto r1 = engine->CreateRequest();
  TurnOptions options = Limit(30);
  options.request = r1;
  const uint64_t turn = r1->BeginTurn(Prompt(6, 20), options);

  std::array<EngineEvent, 8> buffer;
  ASSERT_GE(engine->Run(buffer), 1u);  // both prompts, batched cycle 1 in flight
  ASSERT_GE(engine->Run(buffer), 1u);  // cycle 1 committed, cycle 2 in flight
  ASSERT_TRUE(device_->inflight());

  EXPECT_TRUE(engine->CancelRequest(r1, turn));
  bool canceled = false;
  for (int i = 0; i < 4 && !canceled; ++i) {
    const size_t count = engine->Run(buffer);
    for (size_t j = 0; j < count; ++j) {
      ASSERT_EQ(buffer[j].flags & EngineEventFlagFailed, 0u) << "cancellation does not wait for the device";
      canceled = canceled || (buffer[j].request == r1 && buffer[j].finish_reason == GenerationFinishReason::Canceled);
    }
  }
  ASSERT_TRUE(canceled);
  EXPECT_EQ(device_->CallCount("reset_slot:1"), 0u);

  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/4);  // takes the free slot 1
  const auto failure = RunUntilFailure(*engine);

  ASSERT_TRUE(failure.has_value()) << "the error bits of the canceled slot were reset away";
  EXPECT_EQ(*failure, EngineErrorCode::EngineExecutionFailure);
  EXPECT_EQ(device_->CallCount("reset_slot:1"), 0u);
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status"}));
}

// Slot 0 finishes and a queued request takes it while the request of slot 1 decodes on: the status check before the reset of
// slot 0 covers slot 1 too.
TEST_F(Qwen4GraphEngineTest, MultiSlotErrorBitsOfANonZeroSlotAreReportedWhenSlotZeroIsHandedOver) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  device_->fail_slot_cycle = {{1, 2}};
  auto engine = MakeEngine();

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);  // done after its first batched cycle
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/30);
  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);  // takes slot 0 when r0 is over
  const auto failure = RunUntilFailure(*engine);

  ASSERT_TRUE(failure.has_value()) << "the error bits of slot 1 were never reported";
  EXPECT_EQ(*failure, EngineErrorCode::EngineExecutionFailure);
  EXPECT_EQ(device_->CallCount("reset_slot:0"), 0u) << "slot 0 was reset before the status of slot 1 was read";
  EXPECT_EQ(device_->order, (std::vector<std::string>{"reset", "drain", "status"}));
}

// No error bits: the status of the device is read once before the slot is reset and the requests all complete.
TEST_F(Qwen4GraphEngineTest, MultiSlotAHandedOverSlotIsResetAfterTheStatusOfTheDeviceWasRead) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  auto engine = MakeEngine();

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/12);
  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);

  std::array<EngineEvent, 16> buffer;
  std::map<const Request*, std::vector<int32_t>> emitted;
  for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
    ASSERT_LT(runs, 1000u) << "the Engine did not finish";
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      if (buffer[i].flags & EngineEventFlagToken) emitted[buffer[i].request.get()].push_back(buffer[i].token);
    }
  }
  EXPECT_EQ(emitted[r0.get()], Expected(4, 2));
  EXPECT_EQ(emitted[r1.get()], Expected(5, 12));
  EXPECT_EQ(emitted[r2.get()], Expected(7, 3));

  const auto& order = device_->order;
  const auto reset = std::find(order.begin(), order.end(), "reset_slot:0");
  ASSERT_NE(reset, order.end());
  ASSERT_GE(reset - order.begin(), 3);
  EXPECT_EQ(*(reset - 1), "status");
  EXPECT_EQ(*(reset - 2), "drain");
}

// After every request of the chain finished the status was checked at the end of the chain: the slot that the next request
// takes is reset without another drain.
TEST_F(Qwen4GraphEngineTest, MultiSlotAHandedOverSlotNeedsNoSecondStatusCheckAfterTheChainEnded) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  auto engine = MakeEngine();

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/2);
  auto r1 = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/3);
  ASSERT_EQ(RunToCompletion(*engine, r0).failure_flags, 0u);
  ASSERT_FALSE(engine->HasPendingRequests());
  const size_t checks = device_->status_checks;
  ASSERT_GE(checks, 1u);
  EXPECT_EQ(device_->order.back(), "status") << "the end of the chain checked the status";

  auto r2 = Begin(*engine, Prompt(7, 30), /*max_generated_tokens=*/3);
  const auto outcome = RunToCompletion(*engine, r2);
  EXPECT_EQ(outcome.failure_flags, 0u);
  EXPECT_EQ(outcome.tokens, Expected(7, 3));
  const auto& order = device_->order;
  const auto reset = std::find(order.begin(), order.end(), "reset_slot:0");
  ASSERT_NE(reset, order.end());
  EXPECT_EQ(*(reset - 1), "status");
  EXPECT_EQ(std::count(order.begin(), reset, "drain"), 0) << "the status was already read: nothing to drain for";
}

// Host cost of one Engine step (Run) with a device that answers instantly: everything the Engine adds around a cycle. Run
// manually: engine_unit_tests --gtest_also_run_disabled_tests --gtest_filter='*RunOverhead*'.
TEST_F(Qwen4GraphEngineTest, DISABLED_RunOverheadPerCycle) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/33028);
  model_->config_->model.context_length = 33028;
  model_->config_->model.qwen4_graph.prefill.chunk = 2048;
  auto engine = MakeEngine();
  const size_t generated = 20000;
  auto request = Begin(*engine, Prompt(16), generated, /*max_session_tokens=*/33024);
  std::array<EngineEvent, 16> buffer;
  size_t runs = 0, tokens = 0;
  const auto start = std::chrono::steady_clock::now();
  while (engine->HasPendingRequests()) {
    const size_t count = engine->Run(buffer);
    ++runs;
    tokens += count;
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << "Engine::Run: " << runs << " runs, " << tokens << " events in " << seconds * 1e3 << " ms = "
            << seconds / static_cast<double>(runs) * 1e6 << " us per run" << std::endl;
  EXPECT_EQ(tokens, generated);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotBatchCountsOnePhysicalForwardAndTracksDiscardedCanceledRows) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  Qwen4GraphSession::Options options;
  options.prefill_chunk_tokens = 16;
  options.stop_tokens = {99};
  auto session = std::make_shared<Qwen4GraphSession>(device_, options);
  auto cache = std::make_shared<Qwen4GraphCacheManager>(model_, session);
  auto scheduler = std::make_unique<FixedSlotScheduler>(model_, cache);
  auto executor = std::make_unique<Qwen4GraphExecutor>(session, cache);
  auto engine = std::make_shared<Engine>(
      model_, EngineDependencies{cache, std::move(scheduler), std::move(executor)});

  auto r0 = Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/5);
  auto r1 = engine->CreateRequest();
  TurnOptions turn_options;
  turn_options.request = r1;
  turn_options.max_generated_tokens = 5;
  const uint64_t r1_turn = r1->BeginTurn(Prompt(4, 20), turn_options);

  std::array<EngineEvent, 16> buffer;
  // Step 1: prefill both slots and enqueue the first 2-slot batch decode cycle.
  ASSERT_EQ(engine->Run(buffer), 2u);
  EXPECT_EQ(session->WorkMetrics().prefill_tokens, 8u);
  EXPECT_EQ(session->WorkMetrics().target_forward_passes, 0u);

  // Cancel r1 while the 2-slot batch decode cycle is in flight.
  ASSERT_TRUE(engine->CancelRequest(r1, r1_turn));
  ASSERT_EQ(engine->Run(buffer), 1u);
  EXPECT_EQ(buffer[0].request, r1);
  EXPECT_EQ(buffer[0].finish_reason, GenerationFinishReason::Canceled);

  // Next step collects the 2-slot batch: counts 1 physical target forward, discards r1's completion, and advances r0.
  ASSERT_GE(engine->Run(buffer), 1u);
  EXPECT_EQ(session->WorkMetrics().target_forward_passes, 1u);
  EXPECT_EQ(session->WorkMetrics().discarded_completions, 1u);
  EXPECT_EQ(engine->GetSpeculativeStats().target_forward_passes, 1u);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotTeardownCountsEachSeparatedTargetRunOnce) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/3);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  Qwen4GraphSession session{device_, {}};
  const std::array<std::vector<int32_t>, 3> prompts{Prompt(3), Prompt(40), Prompt(3)};
  std::array<Qwen4StepRequest, 3> requests;
  for (size_t s = 0; s < requests.size(); ++s) {
    requests[s].owner = &prompts[s];
    requests[s].turn_id = 1;
    requests[s].tokens = prompts[s];
    requests[s].token_budget = 4;
    requests[s].session_budget = 50;
    requests[s].slot = s;
  }
  std::array<Qwen4StepResult, 3> results;
  session.StepBatch(requests, results);
  EXPECT_EQ(results[0].count, 1u);
  EXPECT_EQ(results[1].count, 0u);
  EXPECT_EQ(results[2].count, 1u);
  session.Release();
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
  session.Release();
  EXPECT_EQ(session.WorkMetrics().target_forward_passes, 2u);
}

TEST_F(Qwen4GraphEngineTest, MultiSlotAdmittingALongPromptDoesNotPauseTheResidentDecoder) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 8;
  auto engine = MakeEngine();
  auto resident = Begin(*engine, Prompt(3), /*max_generated_tokens=*/20);
  std::array<EngineEvent, 32> buffer;
  ASSERT_EQ(engine->Run(buffer), 1u);
  auto newcomer = Begin(*engine, Prompt(40), /*max_generated_tokens=*/4);
  std::vector<int32_t> resident_tokens{device_->TokenAt(3)};
  for (size_t chunk = 0; chunk < 4; ++chunk) {
    const size_t before = resident_tokens.size();
    const size_t count = engine->Run(buffer);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
      EXPECT_NE(buffer[i].request, newcomer);
      if (buffer[i].flags & EngineEventFlagToken) resident_tokens.push_back(buffer[i].token);
    }
    EXPECT_GT(resident_tokens.size(), before) << "resident stalled at newcomer chunk " << chunk;
  }
  EXPECT_EQ(resident_tokens, Expected(3, resident_tokens.size()));
  EXPECT_EQ(device_->CallCount("prefill_slot:1:8"), 4u);
  EXPECT_EQ(RunToCompletion(*engine, newcomer).failure_flags, 0u);
}

// An executor built without a cache manager takes the row of a request as its slot. Decode() and the commit of the step
// must agree on it: crediting every row to slot 0 drops the statistics of the requests in the other slots, because
// their owner is not the one that holds slot 0.
TEST_F(Qwen4GraphEngineTest, MultiSlotWithoutACacheManagerCreditsEveryRowToItsOwnSlot) {
  struct Run {
    std::vector<std::vector<int32_t>> tokens;
    SpeculativeStats stats;
  };
  const auto run = [&](bool executor_has_cache_manager) {
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
    device_->dense_prefill = true;
    device_->preferred_chunk = 16;
    Qwen4GraphSession::Options options;
    options.prefill_chunk_tokens = 16;
    options.stop_tokens = {kEos};
    auto session = std::make_shared<Qwen4GraphSession>(device_, options);
    auto cache = std::make_shared<Qwen4GraphCacheManager>(model_, session);
    auto scheduler = std::make_unique<FixedSlotScheduler>(model_, cache);
    auto executor = executor_has_cache_manager ? std::make_unique<Qwen4GraphExecutor>(session, cache)
                                               : std::make_unique<Qwen4GraphExecutor>(session);
    auto engine = std::make_shared<Engine>(
        model_, EngineDependencies{cache, std::move(scheduler), std::move(executor)});

    const std::array<std::shared_ptr<Request>, 2> requests{Begin(*engine, Prompt(4, 10), /*max_generated_tokens=*/5),
                                                           Begin(*engine, Prompt(6, 20), /*max_generated_tokens=*/7)};
    Run result;
    result.tokens.resize(requests.size());
    std::array<EngineEvent, 16> buffer;
    for (size_t runs = 0; engine->HasPendingRequests(); ++runs) {
      EXPECT_LT(runs, 1000u) << "the Engine did not finish";
      if (runs >= 1000u) break;
      const size_t count = engine->Run(buffer);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(buffer[i].flags & EngineEventFlagFailed, 0u);
        if ((buffer[i].flags & EngineEventFlagToken) == 0) continue;
        for (size_t r = 0; r < requests.size(); ++r) {
          if (buffer[i].request == requests[r]) result.tokens[r].push_back(buffer[i].token);
        }
      }
    }
    result.stats = engine->GetSpeculativeStats();
    return result;
  };

  const Run with_manager = run(true);
  const Run without_manager = run(false);

  EXPECT_EQ(with_manager.tokens[0], Expected(4, 5));
  EXPECT_EQ(with_manager.tokens[1], Expected(6, 7));
  EXPECT_EQ(without_manager.tokens, with_manager.tokens);
  EXPECT_EQ(with_manager.stats.tokens_emitted, 12u);
  EXPECT_EQ(without_manager.stats.tokens_emitted, 12u) << "the tokens of the request in slot 1 were not counted";
  EXPECT_EQ(without_manager.stats.rounds, with_manager.stats.rounds);
  EXPECT_EQ(without_manager.stats.draft_tokens_proposed, with_manager.stats.draft_tokens_proposed);
  EXPECT_EQ(without_manager.stats.draft_tokens_accepted, with_manager.stats.draft_tokens_accepted);
  EXPECT_EQ(without_manager.stats.tokens_discarded, with_manager.stats.tokens_discarded);
  EXPECT_GT(with_manager.stats.rounds, 0u);
}

// The batched cycles of a device with several slots verify as wide as the single-slot ones do. Every slot accepts a
// prefix of its own in the same cycle (3, 2, 3 and 0 of 3 drafts in the first one), and ends on its own cycle: the turn
// limit inside a full verify (slot 0), the limit exactly after a verify (slot 1), an end of sequence in the middle of a
// full verify (slot 2) and the limit after single-token verifies (slot 3). The counters are the sums of what each slot
// did:
//   slot 0 (3 of 3 accepted, 14 tokens): 3 full rounds with their bonus tokens, the 4th cut to 1 token (evaluated
//          3+3+3+1, its 3 other tokens are discarded);
//   slot 1 (2 of 3 accepted, 10 tokens): 3 partial rounds with a correction each, evaluated 3 per round;
//   slot 2 (3 of 3 accepted, the end of sequence is pred2): pred0 and pred1 are delivered, the end of sequence is
//          examined as the third draft, and it and pred3 are discarded;
//   slot 3 (0 of 3 accepted, 5 tokens): 4 zero-accept rounds, each examines its rejected draft and delivers a
//          correction.
TEST_F(Qwen4GraphEngineTest, MultiSlotVerifiesOfFourRowsLetEverySlotAcceptItsOwnPrefix) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/96, /*mtp=*/true, /*max_batch_size=*/4);
  device_->dense_prefill = true;
  device_->preferred_chunk = 40;  // every prompt in one chunk
  device_->SetDrafts(3, {0});
  device_->SetSlotAcceptedCounts(0, {3});
  device_->SetSlotAcceptedCounts(1, {2});
  device_->SetSlotAcceptedCounts(2, {3, 1});
  device_->SetSlotAcceptedCounts(3, {0});
  device_->overrides[27] = kEos;  // slot 2: the first token is at 24, pred0 at 25, pred2 at 27
  auto engine = MakeEngine();

  const std::array<std::vector<int32_t>, 4> prompts{Prompt(4, 12), Prompt(12, 20), Prompt(24, 30), Prompt(32, 40)};
  const std::vector<std::shared_ptr<Request>> requests{Begin(*engine, prompts[0], /*max_generated_tokens=*/14),
                                                       Begin(*engine, prompts[1], /*max_generated_tokens=*/10),
                                                       Begin(*engine, prompts[2], /*max_generated_tokens=*/20),
                                                       Begin(*engine, prompts[3], /*max_generated_tokens=*/5)};

  const auto outcomes = RunAllToCompletion(*engine, requests);

  ASSERT_EQ(outcomes.size(), 4u);
  for (size_t slot = 0; slot < outcomes.size(); ++slot) {
    EXPECT_EQ(device_->slot_ingested(slot), prompts[slot]) << "slot " << slot;
    EXPECT_EQ(outcomes[slot].failure_flags, 0u) << "slot " << slot;
    EXPECT_EQ(outcomes[slot].finished_events, 1u) << "slot " << slot;
  }
  EXPECT_EQ(outcomes[0].tokens, Expected(4, 14));
  EXPECT_EQ(outcomes[1].tokens, Expected(12, 10));
  EXPECT_EQ(outcomes[2].tokens, Expected(24, 3));
  EXPECT_EQ(outcomes[3].tokens, Expected(32, 5));
  EXPECT_EQ(outcomes[0].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcomes[1].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcomes[2].finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcomes[3].finish_reason, GenerationFinishReason::TurnLimit);

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 12u);  // 4 + 3 + 1 + 4
  EXPECT_EQ(stats.draft_tokens_proposed, 36u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 26u);  // 10 + 9 + 3 + 4
  EXPECT_EQ(stats.draft_tokens_accepted, 18u);   // 10 + 6 + 2 + 0
  EXPECT_EQ(stats.acceptance_length_histogram[0], 4u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[2], 4u);
  EXPECT_EQ(stats.acceptance_length_histogram[3], 3u);
  EXPECT_EQ(stats.full_accept_rounds, 3u);
  EXPECT_EQ(stats.partial_accept_rounds, 5u);
  EXPECT_EQ(stats.zero_accept_rounds, 4u);
  EXPECT_EQ(stats.bonus_tokens, 3u);
  EXPECT_EQ(stats.correction_tokens, 7u);
  EXPECT_EQ(stats.tokens_emitted, 32u);  // 14 + 10 + 3 + 5
  EXPECT_EQ(stats.tokens_discarded, 5u);
}

// The same with the widest verify, 8 rows (7 drafts, the compact ping-pong bank ring): pred4..pred7 are delivered, cut
// by the turn limit (slot 1: pred4 is the last token) or by an end of sequence that is the bonus token of a full accept
// (slot 2).
//   slot 0 (7 then 5 accepted, 15 tokens): one full round with its bonus token, one partial round with its correction;
//   slot 1 (7 accepted, 6 tokens): one round cut after 5 drafts, evaluated 5, pred5..pred7 discarded;
//   slot 2 (7 accepted, EOS is pred7): a full round whose bonus token is the end of sequence, so there is no bonus
//          token;
//   slot 3 (3, 0 and 7 accepted, 14 tokens): a partial, a zero-accept and a full round.
TEST_F(Qwen4GraphEngineTest, MultiSlotVerifiesOfEightRowsLetEverySlotAcceptItsOwnPrefix) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/96, /*mtp=*/true, /*max_batch_size=*/4);
  device_->dense_prefill = true;
  device_->preferred_chunk = 64;  // every prompt in one chunk
  device_->SetDrafts(7, {0});
  device_->SetSlotAcceptedCounts(0, {7, 5});
  device_->SetSlotAcceptedCounts(1, {7});
  device_->SetSlotAcceptedCounts(2, {7});
  device_->SetSlotAcceptedCounts(3, {3, 0, 7});
  device_->overrides[44] = kEos;  // slot 2: the first token is at 36, pred0 at 37, pred7 at 44
  auto engine = MakeEngine();

  const std::array<std::vector<int32_t>, 4> prompts{Prompt(4, 12), Prompt(20, 20), Prompt(36, 30), Prompt(50, 40)};
  const std::vector<std::shared_ptr<Request>> requests{Begin(*engine, prompts[0], /*max_generated_tokens=*/15),
                                                       Begin(*engine, prompts[1], /*max_generated_tokens=*/6),
                                                       Begin(*engine, prompts[2], /*max_generated_tokens=*/20),
                                                       Begin(*engine, prompts[3], /*max_generated_tokens=*/14)};

  const auto outcomes = RunAllToCompletion(*engine, requests);

  ASSERT_EQ(outcomes.size(), 4u);
  for (size_t slot = 0; slot < outcomes.size(); ++slot) {
    EXPECT_EQ(device_->slot_ingested(slot), prompts[slot]) << "slot " << slot;
    EXPECT_EQ(outcomes[slot].failure_flags, 0u) << "slot " << slot;
    EXPECT_EQ(outcomes[slot].finished_events, 1u) << "slot " << slot;
  }
  EXPECT_EQ(outcomes[0].tokens, Expected(4, 15));
  EXPECT_EQ(outcomes[1].tokens, Expected(20, 6));
  EXPECT_EQ(outcomes[2].tokens, Expected(36, 8));
  EXPECT_EQ(outcomes[3].tokens, Expected(50, 14));
  EXPECT_EQ(outcomes[0].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcomes[1].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(outcomes[2].finish_reason, GenerationFinishReason::EosToken);
  EXPECT_EQ(outcomes[3].finish_reason, GenerationFinishReason::TurnLimit);
  EXPECT_EQ(device_->ledger_bank(), 0);  // slot 0 ping-ponged twice

  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 7u);  // 2 + 1 + 1 + 3
  EXPECT_EQ(stats.draft_tokens_proposed, 49u);
  EXPECT_EQ(stats.draft_tokens_evaluated, 37u);  // 13 + 5 + 7 + 12
  EXPECT_EQ(stats.draft_tokens_accepted, 34u);   // 12 + 5 + 7 + 10
  EXPECT_EQ(stats.acceptance_length_histogram[0], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[3], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[5], 2u);
  EXPECT_EQ(stats.acceptance_length_histogram[7], 3u);
  EXPECT_EQ(stats.full_accept_rounds, 3u);
  EXPECT_EQ(stats.partial_accept_rounds, 3u);
  EXPECT_EQ(stats.zero_accept_rounds, 1u);
  EXPECT_EQ(stats.bonus_tokens, 2u);
  EXPECT_EQ(stats.correction_tokens, 3u);
  EXPECT_EQ(stats.tokens_emitted, 43u);  // 15 + 6 + 8 + 14
  EXPECT_EQ(stats.tokens_discarded, 4u);
}

// The batched record of a slot follows its own pattern, so a slot without one cycles through the shared pattern of
// SetDrafts().
TEST_F(Qwen4GraphEngineTest, MultiSlotSlotsWithoutAPatternOfTheirOwnShareTheDraftsOfTheDevice) {
  device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/96, /*mtp=*/true, /*max_batch_size=*/2);
  device_->dense_prefill = true;
  device_->preferred_chunk = 16;
  device_->SetDrafts(3, {1, 3});
  device_->SetSlotAcceptedCounts(1, {0});
  auto engine = MakeEngine();

  const std::vector<std::shared_ptr<Request>> requests{Begin(*engine, Prompt(4, 12), /*max_generated_tokens=*/7),
                                                       Begin(*engine, Prompt(6, 20), /*max_generated_tokens=*/3)};

  const auto outcomes = RunAllToCompletion(*engine, requests);

  EXPECT_EQ(outcomes[0].tokens, Expected(4, 7));  // the first token, then 2 (1 accepted) and 4 (3 accepted)
  EXPECT_EQ(outcomes[1].tokens, Expected(6, 3));  // the first token, then 1 and 1
  const auto stats = engine->GetSpeculativeStats();
  EXPECT_EQ(stats.rounds, 4u);
  EXPECT_EQ(stats.draft_tokens_proposed, 12u);
  EXPECT_EQ(stats.draft_tokens_accepted, 4u);  // 1 + 3 + 0 + 0
  EXPECT_EQ(stats.acceptance_length_histogram[0], 2u);
  EXPECT_EQ(stats.acceptance_length_histogram[1], 1u);
  EXPECT_EQ(stats.acceptance_length_histogram[3], 1u);
}

TEST_F(Qwen4GraphEngineTest, PrefillPleHintsCoverMultiChunkPromptsFinalChunksAndMultiRequestBatches) {
  // 1. Single-slot multi-chunk prompt (20 tokens in chunks of 8, 8, 4): hints before chunks 0 and 1, none before final chunk 2.
  {
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    auto engine = MakeEngine();
    const auto prompt = Prompt(20, 12);
    auto request = Begin(*engine, prompt, /*max_generated_tokens=*/2);
    ASSERT_EQ(RunToCompletion(*engine, request).failure_flags, 0u);

    ASSERT_EQ(device_->ple_hints.size(), 2u);
    EXPECT_EQ(device_->ple_hints[0].before_prefill_index, 0u);
    EXPECT_EQ(device_->ple_hints[0].tokens, (std::vector<int32_t>(prompt.begin() + 8, prompt.begin() + 16)));
    EXPECT_EQ(device_->ple_hints[0].ctx0, prompt[6]);
    EXPECT_EQ(device_->ple_hints[0].ctx1, prompt[7]);

    EXPECT_EQ(device_->ple_hints[1].before_prefill_index, 1u);
    EXPECT_EQ(device_->ple_hints[1].tokens, (std::vector<int32_t>(prompt.begin() + 16, prompt.begin() + 20)));
    EXPECT_EQ(device_->ple_hints[1].ctx0, prompt[14]);
    EXPECT_EQ(device_->ple_hints[1].ctx1, prompt[15]);
  }

  // 2. Single-chunk prompt: final chunk only, so no hint is emitted.
  {
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/1);
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    auto engine = MakeEngine();
    auto request = Begin(*engine, Prompt(5, 20), /*max_generated_tokens=*/2);
    ASSERT_EQ(RunToCompletion(*engine, request).failure_flags, 0u);
    EXPECT_TRUE(device_->ple_hints.empty());
  }

  // 3. Multi-slot StepBatch: no hint when multiple requests share a step; single-request non-final chunk emits exact hint,
  //    and its final chunk emits no hint.
  {
    device_ = std::make_shared<ScriptedQwen4Device>(/*capacity=*/68, /*mtp=*/true, /*max_batch_size=*/2);
    device_->dense_prefill = true;
    device_->preferred_chunk = 8;
    Qwen4GraphSession session{device_, {}};

    const auto p0 = Prompt(20, 10);  // chunks: [0..8), [8..16), [16..20)
    const auto p1 = Prompt(12, 25);  // chunks: [0..8), [8..12)
    std::array<Qwen4StepRequest, 2> two_reqs{};
    two_reqs[0].slot = 0;
    two_reqs[0].owner = &p0;
    two_reqs[0].turn_id = 1;
    two_reqs[0].tokens = p0;
    two_reqs[0].token_budget = 2;
    two_reqs[0].session_budget = 50;
    two_reqs[1].slot = 1;
    two_reqs[1].owner = &p1;
    two_reqs[1].turn_id = 1;
    two_reqs[1].tokens = p1;
    two_reqs[1].token_budget = 2;
    two_reqs[1].session_budget = 50;
    std::array<Qwen4StepResult, 2> two_res{};
    session.StepBatch(two_reqs, two_res);
    EXPECT_TRUE(device_->ple_hints.empty()) << "multi-request batch step must not emit PLE hints";

    // Now drive only slot 0 through its remaining two chunks (requests.size() == 1):
    // chunk 1 ([8..16)) hints chunk 2 ([16..20)) with ctx = (p0[14], p0[15]); final chunk 2 emits no hint.
    std::array<Qwen4StepRequest, 1> one_req{two_reqs[0]};
    std::array<Qwen4StepResult, 1> one_res{};
    session.StepBatch(one_req, one_res);
    ASSERT_EQ(device_->ple_hints.size(), 1u);
    EXPECT_EQ(device_->ple_hints[0].tokens, (std::vector<int32_t>(p0.begin() + 16, p0.begin() + 20)));
    EXPECT_EQ(device_->ple_hints[0].ctx0, p0[14]);
    EXPECT_EQ(device_->ple_hints[0].ctx1, p0[15]);

    session.StepBatch(one_req, one_res);
    EXPECT_EQ(device_->ple_hints.size(), 1u) << "final chunk must not emit a PLE hint";
  }
}

}  // namespace

// Shared host conformance runs independently of graph names and device bank conventions.
TEST(TokenProducingSessionTest, ProgressSettlesWithoutATokenAndDuplicateAcknowledgementFails) {
  TokenProducingSession host{1};
  int owner;
  const auto plan = host.Plan(0, 0, &owner, 1, 4, false);
  BackendRowResult progress;
  progress.key = plan.key;
  progress.prefill = PrefillProgress{4, false};
  EXPECT_TRUE(host.Collected(progress));
  TokenCommitAck ack;
  ack.key = plan.key;
  EXPECT_NO_THROW(host.Acknowledge(ack));
  EXPECT_THROW(host.Acknowledge(ack), std::logic_error);
}

TEST(TokenProducingSessionTest, RetiringCompletionDiscardsBeforeTheSlotCanBeReused) {
  TokenProducingSession host{1};
  int old_owner, new_owner;
  const auto old = host.Plan(0, 0, &old_owner, 1, 0, false);
  host.Retire(0);
  EXPECT_THROW(host.Plan(0, 0, &new_owner, 1, 0, false), std::logic_error);
  BackendRowResult late;
  late.key = old.key;
  late.selected_tokens.emplace();
  late.selected_tokens->candidate_count = 1;
  late.selected_tokens->candidates[0] = 12;
  EXPECT_FALSE(host.Collected(late));
  const auto current = host.Plan(0, 0, &new_owner, 1, 0, false);
  EXPECT_FALSE(old.key == current.key);
  EXPECT_THROW(host.Collected(late), std::logic_error);
  TokenCommitAck stale;
  stale.key = old.key;
  EXPECT_THROW(host.Acknowledge(stale), std::logic_error);
}

TEST(TokenProducingSessionTest, NewLeasesCannotAliasLocalSlotAndSubmissionCounters) {
  int owner;
  TokenProducingSession first{1};
  TokenProducingSession second{1};
  const auto old = first.Plan(0, 0, &owner, 1, 0, false);
  const auto current = second.Plan(0, 0, &owner, 1, 0, false);
  EXPECT_NE(old.key.context_id, current.key.context_id);
  EXPECT_EQ(old.key.submission_id, current.key.submission_id);
  BackendRowResult stale;
  stale.key = old.key;
  EXPECT_THROW(second.Collected(stale), std::logic_error);
}

TEST(TokenProducingSessionTest, ExactCandidateCountsAndDuplicateCompletionsAreValidated) {
  int owner;
  TokenProducingSession host{1};
  const auto plan = host.Plan(0, 0, &owner, 1, 0, false);
  BackendRowResult result;
  result.key = plan.key;
  result.selected_tokens.emplace();
  result.selected_tokens->candidate_count = 2;
  result.selected_tokens->candidates[0] = 12;
  result.selected_tokens->candidates[1] = 1;
  EXPECT_TRUE(host.Collected(result));
  EXPECT_THROW(host.Collected(result), std::logic_error);
  TokenCommitAck ack;
  ack.key = plan.key;
  ack.candidates_consumed = 3;
  EXPECT_THROW(host.Acknowledge(ack), std::logic_error);
  ack.candidates_consumed = 2;
  ack.tokens_appended = 1;
  ack.tokens_staged_for_events = 1;
  ack.turn_finished = true;
  ack.finish_reason = GenerationFinishReason::EosToken;
  ack.disposition = ContinuationDisposition::Invalidate;
  EXPECT_NO_THROW(host.Acknowledge(ack));
}

TEST(Qwen4PromptRunTest, SplitsLongPromptsIntoBalancedRuns) {
  EXPECT_EQ(NextQwen4PromptRun(0, 8192), 0u);
  EXPECT_EQ(NextQwen4PromptRun(500, 8192), 500u);
  EXPECT_EQ(NextQwen4PromptRun(8192, 8192), 8192u);
  // Two runs of nearly equal length instead of 8192 + 808 (even for decode-graph chunks).
  const size_t first = NextQwen4PromptRun(9000, 8192);
  EXPECT_EQ(first, 4500u);
  EXPECT_EQ(NextQwen4PromptRun(9000 - first, 8192), 4500u);
  // Odd remainder stays even on the first split so decode-graph parity is preserved.
  const size_t odd_first = NextQwen4PromptRun(8193, 8192);
  EXPECT_EQ(odd_first % 2, 0u);
  EXPECT_LE(odd_first, 8192u);
  EXPECT_LE(8193u - odd_first, 8192u);
}

}  // namespace Generators::test
