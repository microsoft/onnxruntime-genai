// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Prefill and decode on two generators sharing one AMDGPU model in one process.
//
// Prefill mirrors new KV rows into the decode generator's cache. Export supplies
// the prompt tokens, pending logits and any state the mirror did not copy.
// Compare with `model_pd <model_dir> --no-mirror --check` to copy everything at export.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include "ort_genai.h"

namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Args {
  std::string model_path;
  std::string prompt;
  size_t prompt_tokens{128};
  size_t new_tokens{32};
  bool mirror{true};
  bool check{};
};

std::vector<int32_t> PromptTokens(const OgaTokenizer& tokenizer, const Args& args) {
  std::string text = args.prompt;
  if (text.empty()) {
    while (text.size() < args.prompt_tokens * 8)
      text +=
          "The history of the river valley is told in layers of silt, each flood leaving a band of "
          "clay and sand that farmers read like the pages of a ledger. ";
  }
  auto sequences = OgaSequences::Create();
  tokenizer.Encode(text.c_str(), *sequences);
  if (sequences->SequenceCount(0) == 0) throw std::runtime_error("The prompt must contain at least one token");
  std::vector<int32_t> tokens(sequences->SequenceData(0), sequences->SequenceData(0) + sequences->SequenceCount(0));
  if (args.prompt.empty()) {
    if (tokens.size() < args.prompt_tokens) throw std::runtime_error("synthetic prompt is too short");
    tokens.resize(args.prompt_tokens);
  }
  return tokens;
}

std::unique_ptr<OgaGenerator> CreateGenerator(const OgaModel& model, size_t capacity, OgaKvBuffer* buffer) {
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("max_length", static_cast<double>(capacity));
  params->SetSearchOptionBool("do_sample", false);
  if (buffer) params->SetKvBuffer(*buffer);
  return OgaGenerator::Create(model, *params);
}

int32_t NextToken(OgaGenerator& generator) {
  generator.GenerateNextToken();
  return generator.GetNextTokens()[0];
}

int Run(const Args& args) {
  // The EP issues the mirror copies on a copy stream it creates only with this option.
  auto config = OgaConfig::Create(args.model_path.c_str());
  if (args.mirror) config->SetProviderOption("AMDGPU", "kv_mirror", "1");
  auto model = OgaModel::Create(*config);
  auto tokenizer = OgaTokenizer::Create(*model);
  const auto prompt = PromptTokens(*tokenizer, args);
  const size_t capacity = prompt.size() + args.new_tokens;

  auto buffer = OgaKvBuffer::Create(*model, capacity);
  std::printf("KV buffer: %.1f MB for %zu tokens\n", static_cast<double>(OgaKvBuffer::Size(*model, capacity)) / 1e6,
              capacity);

  // Warm up decode before timing the handoff. Prefill will overwrite the warm-up row.
  auto decode = CreateGenerator(*model, capacity, buffer.get());
  auto prefill = CreateGenerator(*model, capacity, nullptr);
  decode->AppendTokens(prompt.data(), 1);
  if (args.mirror) prefill->SetKvMirror(buffer.get());

  const auto start = Clock::now();
  prefill->AppendTokens(prompt.data(), prompt.size());
  const auto prefilled = Clock::now();
  prefill->ExportStateTo(*buffer);
  const auto exported = Clock::now();
  decode->ImportStateFrom(*buffer);
  const auto imported = Clock::now();

  // Token one uses the imported logits. Token two is the first to require a decoder forward pass.
  std::vector<int32_t> tokens{NextToken(*decode)};
  const auto first_token = Clock::now();
  Clock::time_point second_token;
  while (tokens.size() < args.new_tokens && !decode->IsDone()) {
    tokens.push_back(NextToken(*decode));
    if (tokens.size() == 2) second_token = Clock::now();
  }
  const auto finished = Clock::now();

  std::printf("prompt %zu tokens, %s\n", prompt.size(),
              args.mirror ? "KV mirrored during prefill" : "KV copied at export");
  std::printf("prefill %.1f ms\n", Ms(start, prefilled));
  std::printf("wait after prefill %.2f ms = export %.2f + import %.2f + first token %.2f\n",
              Ms(prefilled, first_token), Ms(prefilled, exported), Ms(exported, imported), Ms(imported, first_token));
  if (tokens.size() >= 2) std::printf("token 2 at %.2f ms after prefill\n", Ms(prefilled, second_token));
  std::printf("decode %zu token%s %.1f ms\n", tokens.size(), tokens.size() == 1 ? "" : "s", Ms(imported, finished));
  std::printf("output: %s\n", static_cast<const char*>(tokenizer->Decode(tokens.data(), tokens.size())));

  if (!args.check) return 0;
  decode.reset();
  prefill.reset();
  auto reference = CreateGenerator(*model, capacity, nullptr);
  reference->AppendTokens(prompt.data(), prompt.size());
  std::vector<int32_t> expected;
  while (expected.size() < args.new_tokens && !reference->IsDone()) expected.push_back(NextToken(*reference));
  const bool match = tokens == expected;
  std::printf("check: %s\n", match ? "tokens match the single generator" : "MISMATCH");
  return match ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  CLI::App app{"Hand off a prompt from prefill to decode. Requires a full-length shared past/present KV cache."};
  argv = app.ensure_utf8(argv);
  app.add_option("model_dir", args.model_path, "Model directory")->required();
  auto* prompt = app.add_option("--prompt", args.prompt, "Prompt text");
  app.add_option("--prompt-tokens", args.prompt_tokens, "Synthetic prompt length (default: 128)")
      ->check(CLI::Range(1, INT32_MAX))
      ->excludes(prompt);
  app.add_option("--new-tokens", args.new_tokens, "Maximum tokens to generate (default: 32)")
      ->check(CLI::Range(1, INT32_MAX));
  app.add_flag_callback("--no-mirror", [&] { args.mirror = false; }, "Copy the KV cache at export instead of prefill");
  app.add_flag("--check", args.check, "Compare output tokens with a single generator");
  CLI11_PARSE(app, argc, argv);

  OgaHandle handle;
  try {
    return Run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
