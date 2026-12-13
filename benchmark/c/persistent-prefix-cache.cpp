// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include <nlohmann/json.hpp>

#include "generator/generators.h"
#include "models/model.h"
#include "models/preprocessing/genai_tokenizer.h"
#include "models/state-checkpoint.h"
#include "telemetry_test_environment.h"

namespace {

using namespace Generators;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

double Seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<int32_t> ReadTokens(const std::string& path) {
  std::ifstream file{path};
  if (!file) throw std::runtime_error("Cannot open token file: " + path);
  return Json::parse(file).get<std::vector<int32_t>>();
}

int Run(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 == argc) throw std::runtime_error("Every argument requires a value.");
    args.emplace(argv[i], argv[i + 1]);
  }
  const auto& mode = args.at("--mode");
  const size_t prefix = std::stoull(args.at("--prefix"));
  const size_t count = std::stoull(args.at("--generate"));
  const size_t budget = std::stoull(args.at("--budget"));
  const size_t chunk = std::stoull(args.at("--chunk"));
  const int threads = std::stoi(args.at("--threads"));
  if (prefix == 0 || count == 0 || threads <= 0) throw std::runtime_error("Invalid benchmark dimensions.");
  const bool baseline = mode == "baseline";
  if (!baseline && mode != "prepare" && mode != "publish" && mode != "restore" && mode != "cold")
    throw std::runtime_error("Mode must be prepare, publish, restore, cold or baseline.");

  Json overlay{
      {"model", {{"decoder", {{"session_options", {{"intra_op_num_threads", threads}, {"provider_options", Json::array()}}}}}}},
      {"search", {{"do_sample", false}, {"repetition_penalty", 1.0}}},
      {"engine", {{"dynamic_batching", {{"prefix_caching", !baseline}, {"prefix_cache_granularity", prefix}, {"max_snapshots", 1}, {"snapshot_cache", {{"ram_bytes", budget}}}}}}}};
  if (chunk != 0) overlay["search"]["chunk_size"] = chunk;
  const auto model_start = Clock::now();
  auto config = CreateConfig(GetOrtEnv(), args.at("--model").c_str(), nullptr, overlay.dump());
  if (mode == "prepare") {
    std::ifstream file{args.at("--text"), std::ios::binary};
    if (!file) throw std::runtime_error("Cannot open input text.");
    const std::string text{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    Tokenizer tokenizer{*config};
    auto tokens = tokenizer.Encode(text.c_str());
    if (tokens.size() < prefix + 64) throw std::runtime_error("Input text must encode to at least prefix + 64 tokens.");
    tokens.resize(prefix + 64);
    std::ofstream output{args.at("--output")};
    output << Json(tokens).dump();
    if (!output) throw std::runtime_error("Cannot write prepared tokens.");
    return 0;
  }

  const auto tokens = ReadTokens(args.at("--tokens"));
  if (tokens.size() <= prefix || tokens.size() >= 2 * prefix ||
      tokens.size() + count + 32 > static_cast<size_t>(config->model.context_length))
    throw std::runtime_error("Prompt must fit the model and contain one prefix plus a shorter nonempty suffix.");
  config->search.max_length = static_cast<int>(tokens.size() + count + 32);
  auto model = CreateModel(GetOrtEnv(), std::move(config));
  const double model_seconds = Seconds(model_start);
  auto* device = model->p_device_kvcache_;
  if (device->GetType() != DeviceType::CPU) throw std::runtime_error("This experiment requires the CPU provider.");
  if (!baseline)
    model->generator_prefix_cache_ = std::make_shared<StateCheckpointCache>(
        CreateNativePrefixSnapshotCache(*model->config_), prefix, "generator");
  const auto& identity = args.at("--identity");
  const std::filesystem::path directory = args.at("--cache");

  const auto request = [&](std::string_view kind, const std::vector<int32_t>& prompt,
                           const std::string& logits_path) {
    const auto request_start = Clock::now();
    auto params = CreateGeneratorParams(*model);
    auto generator = CreateGenerator(*model, *params);
    double import_seconds = 0;
    if (kind == "restore") {
      const auto description = generator->state_->DescribeCheckpoint();
      const auto import_start = Clock::now();
      if (!description || !model->generator_prefix_cache_->Load(
                              directory, identity, std::span{prompt}.first(prefix), *description, device, budget))
        throw std::runtime_error("Persistent prefix import failed; refusing to report an uncached run as a hit.");
      import_seconds = Seconds(import_start);
    }
    generator->AppendTokens(prompt);
    const auto view = generator->GetLogits().CopyDeviceToCpu();
    const std::vector<float> logits{view.begin(), view.end()};
    generator->GenerateNextToken();
    const double ttft = Seconds(request_start);
    std::vector<int32_t> generated{generator->GetSequence(0).CopyDeviceToCpu().back()};
    std::cout << Json{{"event", "first_token"}, {"mode", kind}, {"ttft_s", ttft}, {"token", generated.front()}}
                     .dump()
              << std::endl;
    for (size_t i = 1; i < count && !generator->IsDone(); ++i) {
      generator->GenerateNextToken();
      generated.push_back(generator->GetSequence(0).CopyDeviceToCpu().back());
    }
    std::ofstream output{logits_path, std::ios::binary};
    output.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    if (!output) throw std::runtime_error("Cannot write reference logits.");
    Json result{{"event", "result"}, {"mode", kind}, {"prefix_tokens", prefix}, {"prompt_tokens", prompt.size()}, {"cached_tokens", generator->CachedPromptTokens()}, {"model_init_s", model_seconds}, {"ttft_s", ttft}, {"import_s", import_seconds}, {"tokens", generated}, {"logits_file", logits_path}, {"logits_count", logits.size()}, {"threads", threads}, {"chunk", chunk}};
    if (model->generator_prefix_cache_)
      result["registered_blocks"] = model->generator_prefix_cache_->Metrics().registered_blocks;
    return result;
  };

  auto result = request(mode, tokens, args.at("--logits"));
  if (mode == "publish") {
    const auto entry = model->generator_prefix_cache_->Find(std::span{tokens}.first(prefix));
    if (!entry || entry->length != prefix || entry->tokens.size() != prefix)
      throw std::runtime_error("The expected exact prefix boundary was not captured.");
    result["snapshot_bytes"] = entry->bytes;
    const auto save_start = Clock::now();
    if (!model->generator_prefix_cache_->Save(directory, identity, std::span{tokens}.first(prefix), device))
      throw std::runtime_error("Persistent prefix publication failed (unsupported state or existing destination).");
    result["save_s"] = Seconds(save_start);
    result["file_bytes"] = std::filesystem::file_size(directory / "checkpoint.bin");
  }
  std::cout << result.dump() << std::endl;
  if (mode == "publish" && args.contains("--warm-tokens")) {
    const auto warm = ReadTokens(args.at("--warm-tokens"));
    if (warm.size() != tokens.size()) throw std::runtime_error("Warm prompt must use the same live capacity.");
    const std::filesystem::path warm_logits = args.at("--warm-logits");
    for (size_t i = 0; i < 3; ++i) {
      const auto path = warm_logits.parent_path() /
                        (warm_logits.stem().string() + "-" + std::to_string(i) + warm_logits.extension().string());
      auto warmed = request("warm", warm, path.string());
      warmed["rep"] = i;
      std::cout << warmed.dump() << std::endl;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  int result = 1;
  try {
    result = Run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
  }
  Generators::Shutdown();
  return result;
}
