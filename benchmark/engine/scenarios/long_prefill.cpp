// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "scenarios/long_prefill.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "ort_genai.h"
#include "scenarios/utils.h"

namespace engine_benchmark {
namespace {

constexpr int kRandomSeed = 42;
constexpr size_t kDflash2LongContext = 16 * 1024;
constexpr std::array kSpeculativeCounters{"rounds", "draft_tokens_proposed", "draft_tokens_accepted",
                                          "draft_forward_passes", "target_forward_passes",
                                          "dflash2_failures", "dflash2_disables"};
constexpr std::array kWidthCounters{"dflash2_adaptive_width_2", "dflash2_adaptive_width_4", "dflash2_adaptive_width_7"};
constexpr std::array kContextLabels{"short", "long"};

struct Prompt {
  std::unique_ptr<OgaSequences> tokens;
  size_t count{};
};

struct ContextTotals {
  std::array<uint64_t, kWidthCounters.size()> choices{};
  size_t decode_tokens{};
  double decode_ms{};
};

bool IsLongPrefillLength(int prompt_length_k) {
  return prompt_length_k == 4 || prompt_length_k == 32 || prompt_length_k == 64 || prompt_length_k == 128;
}

}  // namespace

static const ScenarioBase::Registrar<LongPrefillScenario> kRegistrar("long_prefill");

void LongPrefillScenario::ValidateConfig(const ScenarioConfig& config) const {
  ScenarioBase::ValidateConfig(config);

  if (!config.prompt_length_k) {
    throw std::invalid_argument("long_prefill requires prompt_length_k");
  }
  if (config.concurrency != 1) {
    throw std::invalid_argument("long_prefill requires concurrency=1");
  }
  if (!IsLongPrefillLength(*config.prompt_length_k)) {
    throw std::invalid_argument("long_prefill requires prompt_length_k in [4,32,64,128]");
  }
  if (config.alternate_prompt_length_k) {
    const int alternate = *config.alternate_prompt_length_k;
    if (*config.prompt_length_k != 4 || alternate == 4 || !IsLongPrefillLength(alternate)) {
      throw std::invalid_argument("alternating long_prefill requires a 4K prompt and a 32K, 64K, or 128K alternate");
    }
    if (config.measured_runs % 2 != 0 || config.warmup_runs < 0 || config.generation_tokens < 9) {
      throw std::invalid_argument(
          "alternating long_prefill requires an even measured_runs, nonnegative warmup_runs, "
          "and generation_tokens >= 9");
    }
  }
}

ScenarioExecutionOutput LongPrefillScenario::Execute(const ScenarioConfig& config, const BenchmarkContext&) const {
  const std::string tag = "[" + Name() + "] ";
  const int prompt_length_k = config.prompt_length_k.value();
  const bool alternating = config.alternate_prompt_length_k.has_value();
  const size_t generation_tokens = static_cast<size_t>(config.generation_tokens);

  std::cout << tag << "Execute start: model_path='" << config.model_path
            << "', provider='" << config.execution_provider
            << "', concurrency=" << config.concurrency
            << ", measured_runs=" << config.measured_runs
            << ", prompt_length_k=" << prompt_length_k
            << ", generation_tokens=" << config.generation_tokens
            << std::endl;

  MemorySampler memory;
  memory.Start();
  auto engineResources = CreateEngineResources(config);

  std::mt19937 prompt_random(kRandomSeed);
  const auto load_prompt = [&](int length_k) {
    auto tokens = BuildRulerPromptTokens(length_k, *engineResources.tokenizer, prompt_random);
    if (tokens->Count() == 0 || tokens->SequenceCount(0) == 0) {
      throw std::runtime_error("long_prefill tokenized an empty prompt");
    }
    const size_t requested = tokens->SequenceCount(0);
    const size_t count = FitPromptToSessionLimit(
        requested, generation_tokens, engineResources.model_max_session_tokens);
    if (count != requested) {
      std::cout << tag << "Prompt truncated from " << requested << " to " << count
                << " tokens to fit the model session limit" << std::endl;
    }
    return Prompt{std::move(tokens), count};
  };
  std::array<Prompt, 2> prompts;
  prompts[0] = load_prompt(prompt_length_k);
  if (alternating) {
    prompts[1] = load_prompt(*config.alternate_prompt_length_k);
    if (!engineResources.uses_dynamic_batching ||
        prompts[0].count + generation_tokens >= kDflash2LongContext ||
        prompts[1].count + 1 < kDflash2LongContext) {
      throw std::invalid_argument(
          "alternating long_prefill requires dynamic batching and actual decode contexts on opposite sides of 16K");
    }
  }

  ScenarioExecutionOutput output;
  std::vector<double> ttft_values;
  nlohmann::json prefill_ms_values = nlohmann::json::array();
  nlohmann::json prompt_processing_tps_values = nlohmann::json::array();
  nlohmann::json decode_tps_values = nlohmann::json::array();
  nlohmann::json generated_token_ids = nlohmann::json::array();
  nlohmann::json speculative_stats = nlohmann::json::array();
  nlohmann::json contexts_per_run = nlohmann::json::array();
  std::array<ContextTotals, 2> context_totals;
  const int total_runs = config.warmup_runs + config.measured_runs;
  int measured_run_index = 0;

  for (int run = 0; run < total_runs; ++run) {
    const bool is_warmup = run < config.warmup_runs;
    const size_t context_index = alternating ? static_cast<size_t>(run % 2) : 0;
    const auto& prompt = prompts[context_index];
    auto stats_before = engineResources.engine->GetSpeculativeStats();
    auto request_options = OgaRequestOptions::Create();
    request_options->SetMaxSessionTokens(prompt.count + generation_tokens);

    auto request = engineResources.engine->CreateRequest(request_options.get());
    auto turn_options = request->CreateTurnOptions();
    if (engineResources.uses_dynamic_batching) {
      turn_options->SetSeed(kRandomSeed);
    }
    if (alternating) {
      turn_options->SetTemperature(0.0f);
    }
    turn_options->SetMaxGeneratedTokens(static_cast<uint64_t>(config.generation_tokens));
    if (config.generation_tokens > 1) {
      turn_options->SetMinGeneratedTokens(static_cast<uint64_t>(config.generation_tokens));
    }
    request->BeginTurn(
        prompt.tokens->SequenceData(0), prompt.count,
        turn_options.get());

    const auto start = std::chrono::steady_clock::now();
    auto event_buffer = engineResources.engine->CreateEventBuffer(1);
    const auto require_not_failed = [&](const OgaEngineEvent& event, size_t generated) {
      if ((event.Flags() & OgaEngineEventFlag_Failed) == 0) {
        return;
      }
      const auto error_code = event.ErrorCode();
      if (error_code == OgaErrorCode_EngineContractFailure ||
          error_code == OgaErrorCode_EngineExecutionFailure) {
        // The unhealthy Engine exposes its durable cause after the terminal event.
        engineResources.engine->Run(*event_buffer);
      }
      throw std::runtime_error(
          "long_prefill request failed after " + std::to_string(generated) +
          " tokens; error code=" + std::to_string(error_code));
    };
    size_t event_count = 0;
    size_t consecutive_retries = 0;
    bool has_request_event = false;
    while (!has_request_event &&
           engineResources.engine->HasPendingRequests()) {
      event_count = engineResources.engine->Run(
          *event_buffer);
      if (event_count != 0) {
        has_request_event = RequireRequestEvent(
            *event_buffer->Get(0), Name(), consecutive_retries);
      }
    }
    const auto first_token = std::chrono::steady_clock::now();
    if (!has_request_event) {
      throw std::runtime_error("long_prefill did not produce a first token");
    }
    require_not_failed(*event_buffer->Get(0), 0);
    if ((event_buffer->Get(0)->Flags() & OgaEngineEventFlag_Token) == 0) {
      throw std::runtime_error("long_prefill did not produce a first token");
    }
    std::vector<int32_t> tokens{event_buffer->Get(0)->Token()};
    auto last_token = first_token;
    while (engineResources.engine->HasPendingRequests()) {
      event_count = engineResources.engine->Run(*event_buffer);
      if (event_count == 0 ||
          !RequireRequestEvent(*event_buffer->Get(0), Name(), consecutive_retries)) {
        continue;
      }
      const auto& event = *event_buffer->Get(0);
      require_not_failed(event, tokens.size());
      if ((event.Flags() & OgaEngineEventFlag_Token) != 0) {
        tokens.push_back(event.Token());
        last_token = std::chrono::steady_clock::now();
      }
    }
    request->Close();
    if (tokens.size() != generation_tokens) {
      throw std::runtime_error("long_prefill did not generate the requested number of tokens");
    }
    auto stats_after = engineResources.engine->GetSpeculativeStats();
    nlohmann::json counts = nlohmann::json::object();
    for (const char* name : kSpeculativeCounters) {
      counts[name] = stats_after->GetCount(name) - stats_before->GetCount(name);
    }
    if ((config.require_speculation || alternating) &&
        (counts["rounds"] == 0 || counts["draft_tokens_proposed"] == 0 ||
         stats_after->GetCount("dflash2_failures") != 0 || stats_after->GetCount("dflash2_disables") != 0)) {
      throw std::runtime_error("long_prefill speculation qualification failed on run " +
                               std::to_string(run + 1) + ": " + counts.dump());
    }
    std::array<uint64_t, kWidthCounters.size()> choices{};
    if (alternating) {
      for (size_t i = 0; i < choices.size(); ++i) {
        choices[i] = stats_after->GetCount(kWidthCounters[i]) - stats_before->GetCount(kWidthCounters[i]);
        counts[kWidthCounters[i]] = choices[i];
      }
      if (std::all_of(choices.begin(), choices.end(), [](uint64_t n) { return n == 0; })) {
        throw std::runtime_error("alternating long_prefill observed no adaptive DFlash2 width choices");
      }
    }

    const double prefill_ms = std::chrono::duration<double, std::milli>(first_token - start).count();
    const double prompt_processing_tps = static_cast<double>(prompt.count) / std::max(0.001, prefill_ms / 1000.0);
    const double decode_ms = std::chrono::duration<double, std::milli>(last_token - first_token).count();
    const double decode_tps = tokens.size() > 1 ? (tokens.size() - 1) * 1000.0 / std::max(0.001, decode_ms) : 0.0;
    std::cout << tag << (is_warmup ? "Warmup run " : "Run ")
              << (is_warmup ? run + 1 : measured_run_index + 1) << "/"
              << (is_warmup ? config.warmup_runs : config.measured_runs)
              << " complete: prompt_tokens=" << prompt.count << ", prefill_ms=" << prefill_ms
              << ", prompt_processing_tps=" << prompt_processing_tps
              << ", decode_tps=" << decode_tps << std::endl;

    if (is_warmup) {
      continue;
    }

    ttft_values.push_back(prefill_ms);
    prefill_ms_values.push_back(prefill_ms);
    prompt_processing_tps_values.push_back(prompt_processing_tps);
    decode_tps_values.push_back(decode_tps);
    generated_token_ids.push_back(tokens);
    speculative_stats.push_back(std::move(counts));
    output.requests.push_back({measured_run_index, prefill_ms, 0.0});
    if (alternating) {
      const char* label = kContextLabels[context_index];
      output.requests.back().role = label;
      contexts_per_run.push_back(label);
      auto& total = context_totals[context_index];
      total.decode_ms += decode_ms;
      total.decode_tokens += tokens.size() - 1;
      for (size_t i = 0; i < choices.size(); ++i) {
        total.choices[i] += choices[i];
      }
    }
    ++measured_run_index;
  }

  memory.Stop();
  output.ttft_p5_ms = Percentile(ttft_values, 5.0);
  output.ttft_p50_ms = Percentile(ttft_values, 50.0);
  output.ttft_p95_ms = Percentile(ttft_values, 95.0);
  output.peak_device_memory_mb = BytesToMb(memory.PeakDeviceBytes());
  output.steady_state_device_memory_mb = BytesToMb(memory.SteadyStateDeviceBytes());
  output.scenario_metrics = {
      {"prefill_ms", std::move(prefill_ms_values)},
      {"prompt_processing_tps", std::move(prompt_processing_tps_values)},
      {"decode_tps", std::move(decode_tps_values)},
      {"generated_token_ids", std::move(generated_token_ids)},
      {"speculative_stats_per_run", std::move(speculative_stats)},
      {"peak_host_memory_mb", BytesToMb(memory.PeakHostBytes())},
  };
  const auto prompt_metrics = [](const Prompt& prompt) {
    const size_t requested = prompt.tokens->SequenceCount(0);
    const auto* begin = prompt.tokens->SequenceData(0);
    return nlohmann::json{
        {"prompt_token_ids", std::vector<int32_t>(begin, begin + prompt.count)},
        {"requested_prompt_tokens", requested},
        {"prompt_tokens", prompt.count},
        {"prompt_truncated", prompt.count != requested}};
  };
  if (alternating) {
    output.scenario_metrics["contexts_per_run"] = std::move(contexts_per_run);
    for (size_t i = 0; i < prompts.size(); ++i) {
      auto summary = prompt_metrics(prompts[i]);
      const auto& total = context_totals[i];
      summary["decode_tps"] = total.decode_tokens * 1000.0 / std::max(0.001, total.decode_ms);
      summary["adaptive_width_choices"] = {{"2", total.choices[0]}, {"4", total.choices[1]}, {"7", total.choices[2]}};
      output.scenario_metrics["by_context"][kContextLabels[i]] = std::move(summary);
    }
  } else {
    output.scenario_metrics.update(prompt_metrics(prompts[0]));
  }

  return output;
}

}  // namespace engine_benchmark