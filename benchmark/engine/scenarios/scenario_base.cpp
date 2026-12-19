// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "scenarios/scenario_base.h"

#include <exception>

namespace engine_benchmark {

std::map<std::string, ScenarioBase::Factory>& ScenarioBase::Factories() {
  static std::map<std::string, Factory> factories;
  return factories;
}

std::unique_ptr<ScenarioBase> ScenarioBase::Create(const std::string& name) {
  auto& factories = Factories();
  const auto it = factories.find(name);
  return it != factories.end() ? it->second() : nullptr;
}

void ScenarioBase::ValidateConfig(const ScenarioConfig& config) const {
  if (config.alternate_prompt_length_k && config.scenario != "long_prefill") {
    throw std::invalid_argument("alternate_prompt_length_k is only supported by long_prefill.");
  }
  if (config.model_path.empty()) {
    throw std::invalid_argument("model_path must be provided.");
  }
  if (config.concurrency < 1) {
    throw std::invalid_argument("concurrency must be >= 1.");
  }
  if (config.prompt_length_k && *config.prompt_length_k < 1) {
    throw std::invalid_argument("prompt_length_k must be >= 1.");
  }
  if (config.generation_tokens < 1) {
    throw std::invalid_argument("generation_tokens must be >= 1.");
  }
  if (config.measured_runs < 1) {
    throw std::invalid_argument("measured_runs must be >= 1.");
  }
}

nlohmann::json ScenarioBase::Run(const ScenarioConfig& config, const BenchmarkContext& context) const {
  nlohmann::json result;
  result["scenario"] = Name();
  result["config_metadata"] = {
      {"model_path", config.model_path},
      {"ort_version", context.ort_version},
      {"genai_version", context.genai_version},
      {"cuda_plugin_ep_version", context.cuda_plugin_ep_version},
      {"execution_provider", config.execution_provider},
      {"concurrency", config.concurrency},
      {"generation_tokens", config.generation_tokens},
      {"force_generation_tokens", config.force_generation_tokens},
      {"measured_runs", config.measured_runs}};
  if (config.prompt_length_k) {
    result["config_metadata"]["prompt_length_k"] = *config.prompt_length_k;
  }
  if (config.alternate_prompt_length_k) {
    result["config_metadata"]["alternate_prompt_length_k"] = *config.alternate_prompt_length_k;
  }
  try {
    ValidateConfig(config);
    const ScenarioExecutionOutput output = Execute(config, context);

    nlohmann::json raw_requests = nlohmann::json::array();
    int incomplete_count = 0;
    for (const auto& request : output.requests) {
      nlohmann::json raw_request = {{"request_id", request.request_id},
                                    {"ttft_ms", request.ttft_ms},
                                    {"inter_token_latency_ms", request.inter_token_latency_ms},
                                    {"completed", request.completed},
                                    {"role", request.role}};
      if (request.tpot_ms) {
        raw_request["tpot_ms"] = *request.tpot_ms;
      }
      raw_requests.push_back(std::move(raw_request));
      incomplete_count += request.completed ? 0 : 1;
    }

    // A request that returns fewer tokens than requested must not be reported as a success.
    if (incomplete_count > 0) {
      result["status"] = "failed";
      const std::string incomplete_str = std::to_string(incomplete_count);
      const std::string total_str = std::to_string(output.requests.size());
      result["error"] = incomplete_str + " of " + total_str + " request(s) completed with fewer tokens than requested";
    } else {
      result["status"] = "success";
      result["error"] = nullptr;
    }
    nlohmann::json itl_summary = {{"p50", output.inter_token_latency_p50_ms}, {"p95", output.inter_token_latency_p95_ms}};
    if (output.inter_token_latency_mean_ms) {
      itl_summary["mean"] = *output.inter_token_latency_mean_ms;
    }
    result["core_metrics"] = {
        {"summary",
         {{"ttft_ms", {{"p5", output.ttft_p5_ms}, {"p50", output.ttft_p50_ms}, {"p95", output.ttft_p95_ms}}},
          {"inter_token_latency_ms", std::move(itl_summary)},
          {"peak_device_memory_mb", output.peak_device_memory_mb},
          {"steady_state_device_memory_mb", output.steady_state_device_memory_mb}}},
        {"raw_requests", std::move(raw_requests)}};
    result["scenario_metrics"] = output.scenario_metrics;
  } catch (const std::exception& ex) {
    result["status"] = "failed";
    result["error"] = ex.what();
    result["core_metrics"] = {{"summary", nlohmann::json::object()}, {"raw_requests", nlohmann::json::array()}};
    result["scenario_metrics"] = nlohmann::json::object();
  }

  return result;
}

}  // namespace engine_benchmark
