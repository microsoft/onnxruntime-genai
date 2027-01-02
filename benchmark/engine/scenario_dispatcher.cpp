// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ort_genai.h"

#include "scenarios/utils.h"
#include "scenarios/scenario_base.h"
#include "scenarios/decode_baseline.h"  // Included so its self-registration runs; not referenced directly.

namespace fs = std::filesystem;

namespace engine_benchmark {
namespace {

// versions.json is staged beside the executable only by the Linux CUDA dependency resolver. Without
// it the recorded versions stay "unknown".
nlohmann::json ReadStagedVersions(const fs::path& executable) {
  const fs::path versions_path = executable.parent_path() / "versions.json";
  std::ifstream file(versions_path, std::ios::binary);
  if (!file) {
    return nlohmann::json::object();
  }

  nlohmann::json versions;
  file >> versions;
  return versions;
}

std::vector<ScenarioConfig> ParseScenarioConfigs(const nlohmann::json& root) {
  std::vector<ScenarioConfig> configs;
  try {
    configs.reserve(root.size());
    for (const auto& e : root) {
      ScenarioConfig config;
      config.scenario = e.value("scenario", config.scenario);
      config.concurrency = e.value("concurrency", config.concurrency);
      if (e.contains("prompt_length_k")) {
        config.prompt_length_k = e.at("prompt_length_k").get<int>();
      }
      if (e.contains("alternate_prompt_length_k")) {
        config.alternate_prompt_length_k = e.at("alternate_prompt_length_k").get<int>();
      }
      config.model_path = e.value("model_path", std::string{});
      config.execution_provider = e.value("execution_provider", config.execution_provider);
      config.execution_provider_library = e.value("execution_provider_library", std::string{});
      config.generation_tokens = e.value("generation_tokens", config.generation_tokens);
      config.warmup_runs = e.value("warmup_runs", config.warmup_runs);
      config.measured_runs = e.value("measured_runs", config.measured_runs);
      config.force_fixed_generation_length =
          e.value("force_fixed_generation_length", config.force_fixed_generation_length);
      config.require_speculation = e.value("require_speculation", config.require_speculation);
      config.force_generation_tokens = e.value("force_generation_tokens", config.force_generation_tokens);
      configs.push_back(std::move(config));
    }
  } catch (const std::exception&) {
    throw std::runtime_error("Error parsing config.");
  }

  return configs;
}

// Provider libraries can only be registered once per process, so this runs before any scenario.
void RegisterExecutionProviderLibraries(const std::vector<ScenarioConfig>& configs) {
  std::set<std::string> registered;

  for (const auto& config : configs) {
    if (config.execution_provider != "cuda" && config.execution_provider != "webgpu") {
      continue;
    }

    const char* registration_name =
        config.execution_provider == "cuda" ? "CUDAExecutionProvider" : "WebGpuExecutionProvider";

    if (config.execution_provider_library.empty()) {
      throw std::invalid_argument(
          "execution_provider_library is required when execution_provider is '" + config.execution_provider + "'");
    }

    const fs::path provider_library = fs::absolute(config.execution_provider_library);
    if (!fs::exists(provider_library)) {
      throw std::invalid_argument("execution provider library does not exist: " + provider_library.string());
    }

    if (!registered.insert(registration_name).second) {
      continue;
    }

    std::cout << "[dispatcher] Registering " << registration_name << " execution provider library: "
              << provider_library.string() << std::endl;
    const auto provider_library_utf8 = provider_library.u8string();
    OgaCheckResult(OgaRegisterExecutionProviderLibrary(
        registration_name, reinterpret_cast<const char*>(provider_library_utf8.c_str())));
  }
}

void WriteJsonFile(const fs::path& path, const nlohmann::json& json) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open output file: " + path.string());
  }
  out << std::setw(2) << json << "\n";
}

}  // namespace

int DispatchScenarios(const fs::path& executable, const fs::path& config_path, const fs::path& out_dir) {
  OgaHandle handle;

  std::ifstream config_file(config_path, std::ios::binary);
  if (!config_file) {
    throw std::runtime_error("Failed to open config file: " + config_path.string());
  }

  nlohmann::json root;
  config_file >> root;
  const auto configs = ParseScenarioConfigs(root);

  if (configs.empty()) {
    throw std::runtime_error("No scenarios found in config.");
  }

  fs::create_directories(out_dir);

  RegisterExecutionProviderLibraries(configs);

  const nlohmann::json staged_versions = ReadStagedVersions(executable);

  BenchmarkContext context;
  context.ort_version = staged_versions.value("ort_version", std::string{"unknown"});
  context.cuda_plugin_ep_version = staged_versions.value("cuda_plugin_ep_version", std::string{"unknown"});
  context.genai_version = ORT_GENAI_BENCH_GENAI_VERSION;  // ORT_GENAI_BENCH_GENAI_VERSION is a compiler -D macro,
                                                          // set in CMakeLists.txt

  bool any_scenario_failed = false;
  for (size_t i = 0; i < configs.size(); ++i) {
    const auto& cfg = configs[i];

    const auto scenario = ScenarioBase::Create(cfg.scenario);
    if (!scenario) {
      throw std::runtime_error("Unknown scenario: " + cfg.scenario);
    }

    const nlohmann::json result = scenario->Run(cfg, context);
    any_scenario_failed |= result.value("status", "failed") != "success";

    std::ostringstream results_file_name;
    results_file_name << cfg.scenario << "_results_" << std::setw(3) << std::setfill('0') << i + 1 << ".json";
    WriteJsonFile(out_dir / results_file_name.str(), result);
  }

  return any_scenario_failed ? 1 : 0;
}

}  // namespace engine_benchmark

int main(int argc, char** argv) {
  try {
    Oga::SetLogBool("enabled", true);
    Oga::SetLogBool("warning", true);
    fs::path config_path = "configs/config.json";
    fs::path out_dir = "out";

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--config" && i + 1 < argc) {
        config_path = argv[++i];
      } else if (arg == "--out" && i + 1 < argc) {
        out_dir = argv[++i];
      } else {
        throw std::runtime_error("Unknown argument: " + arg + ". Expected --config <path> and --out <dir>.");
      }
    }

#if defined(_WIN32)
    std::wstring executable_path(MAX_PATH, L'\0');
    DWORD length = 0;
    while ((length = GetModuleFileNameW(nullptr, executable_path.data(), static_cast<DWORD>(executable_path.size()))) ==
           executable_path.size()) {
      executable_path.resize(executable_path.size() * 2);
    }
    if (length == 0) {
      throw std::runtime_error("Failed to resolve the benchmark executable path.");
    }
    executable_path.resize(length);
    const fs::path executable = fs::canonical(executable_path);
#else
    // /proc/self/exe is a Linux virtual path that points to the currently running executable
    const fs::path executable = fs::canonical("/proc/self/exe");
#endif
    return engine_benchmark::DispatchScenarios(executable, config_path, out_dir);
  } catch (const std::exception& ex) {
    std::cerr << "engine_benchmark failed: " << ex.what() << std::endl;
    return 1;
  }
}
