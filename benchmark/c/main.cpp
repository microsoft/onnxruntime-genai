// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <random>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ort_genai.h"

#include "options.h"
#include "resource_utils.h"

namespace {

using Clock = std::chrono::steady_clock;

using Duration = Clock::duration;
using DurationFp = std::chrono::duration<float, Duration::period>;

class Timing {
 public:
  Timing(const Timing&) = delete;
  Timing& operator=(const Timing&) = delete;

  Timing(std::vector<Duration>& measurements)
      : measurements_{measurements}, start_{Clock::now()} {
  }

  ~Timing() {
    const auto measurement = Clock::now() - start_;
    measurements_.push_back(measurement);
  }

 private:
  std::vector<Duration>& measurements_;
  const Clock::time_point start_;
};

// The subset of the generator interface used by the benchmark loop, backed by either generator type.
class BenchmarkGenerator {
 public:
  explicit BenchmarkGenerator(std::unique_ptr<OgaGenerator> generator) : generator_{std::move(generator)} {}
  explicit BenchmarkGenerator(std::unique_ptr<OgaMtpGenerator> generator) : mtp_{std::move(generator)} {}

  void AppendTokenSequences(const OgaSequences& sequences) {
    if (mtp_) {
      mtp_->AppendTokens(sequences.SequenceData(0), sequences.SequenceCount(0));
    } else {
      generator_->AppendTokenSequences(sequences);
    }
  }

  void GenerateNextToken() { mtp_ ? mtp_->GenerateNextToken() : generator_->GenerateNextToken(); }
  bool IsDone() const { return mtp_ ? mtp_->IsDone() : generator_->IsDone(); }
  size_t TokenCount() const { return mtp_ ? mtp_->GetSequenceCount() : generator_->TokenCount(); }
  const int32_t* GetSequenceData(size_t index) const {
    return mtp_ ? mtp_->GetSequenceData() : generator_->GetSequenceData(index);
  }

  std::unique_ptr<OgaSpeculativeStats> GetMtpStats() const {
    return mtp_ ? mtp_->GetSpeculativeStats() : nullptr;
  }

  void RewindTo(size_t new_length) {
    if (!mtp_) {
      generator_->RewindTo(new_length);
    } else if (new_length == 0) {
      mtp_->Reset();
    } else {
      throw std::runtime_error("MTP generator can only be rewound to 0.");
    }
  }

  void SetRuntimeOption(const char* key, const char* value) {
    if (mtp_) throw std::runtime_error("MTP generator does not support runtime options.");
    generator_->SetRuntimeOption(key, value);
  }

 private:
  std::unique_ptr<OgaGenerator> generator_;
  std::unique_ptr<OgaMtpGenerator> mtp_;
};

class ScopedProfilingRuntimeOption {
 public:
  ScopedProfilingRuntimeOption(BenchmarkGenerator* generator, bool enabled, const char* value)
      : generator_{generator}, enabled_{enabled} {
    if (enabled_) {
      generator_->SetRuntimeOption("enable_profiling", value);
    }
  }

  ScopedProfilingRuntimeOption(const ScopedProfilingRuntimeOption&) = delete;
  ScopedProfilingRuntimeOption& operator=(const ScopedProfilingRuntimeOption&) = delete;

  ~ScopedProfilingRuntimeOption() {
    if (!enabled_) {
      return;
    }

    // Best effort reset to avoid leaving profiling enabled after an exception.
    try {
      generator_->SetRuntimeOption("enable_profiling", "0");
    } catch (...) {
    }
  }

 private:
  BenchmarkGenerator* generator_;
  bool enabled_;
};

struct Statistics {
  DurationFp average{};
  DurationFp stddev{};
  DurationFp p50{};
  DurationFp p90{};
  DurationFp p99{};
  size_t n{};
};

Statistics ComputeStats(const std::vector<Duration>& measurements) {
  Statistics stats{};
  if (measurements.empty()) {
    return stats;
  }

  stats.n = measurements.size();

  const auto sum = std::accumulate(measurements.begin(), measurements.end(), Duration{0});
  stats.average = DurationFp{sum} / stats.n;

  std::vector<Duration> sorted = measurements;
  std::sort(sorted.begin(), sorted.end());

  stats.p50 = sorted[static_cast<size_t>(stats.n * 0.5)];
  stats.p90 = sorted[static_cast<size_t>(stats.n * 0.9)];
  stats.p99 = sorted[static_cast<size_t>(stats.n * 0.99)];

  if (stats.n > 1) {
    const float variance =
        std::accumulate(
            measurements.begin(), measurements.end(),
            0.0f,
            [mean = stats.average.count()](float accumulator, const Duration& m) -> float {
              const float distance_from_mean = m.count() - mean;
              return accumulator + distance_from_mean * distance_from_mean;
            }) /
        (stats.n - 1);

    const float stddev = std::sqrt(variance);
    stats.stddev = DurationFp{stddev};
  }

  return stats;
}

void WritePerTokenStats(std::string_view label,
                        const Statistics& stats,
                        const size_t tokens_per_measurement) {
  using MicrosecondsFp = std::chrono::duration<float, std::chrono::microseconds::period>;
  const auto avg_us = MicrosecondsFp{stats.average};
  std::cout << label << ":"
            << "\n\tavg (us):       " << avg_us.count()
            << "\n\tavg (tokens/s): " << 1.0e6f / avg_us.count() * tokens_per_measurement
            << "\n\tp50 (us):       " << MicrosecondsFp{stats.p50}.count()
            << "\n\tstddev (us):    " << MicrosecondsFp{stats.stddev}.count()
            << "\n\tn:              " << stats.n << " * " << tokens_per_measurement << " token(s)"
            << "\n";
}

void WriteE2EStats(std::string_view label,
                   const Statistics& stats) {
  using MillisecondsFp = std::chrono::duration<float, std::chrono::milliseconds::period>;
  std::cout << label << ":"
            << "\n\tavg (ms):       " << MillisecondsFp{stats.average}.count()
            << "\n\tp50 (ms):       " << MillisecondsFp{stats.p50}.count()
            << "\n\tstddev (ms):    " << MillisecondsFp{stats.stddev}.count()
            << "\n\tn:              " << stats.n
            << "\n";
}

static void WriteActualThroughput(std::string_view label, const std::vector<Duration>& times, size_t tokens) {
  const double elapsed_seconds =
      std::chrono::duration<double>{std::accumulate(times.begin(), times.end(), Duration{0})}.count();
  std::cout << label << ":\n\tgenerated tokens: " << tokens << "\n\tavg (tokens/s): ";
  if (elapsed_seconds > 0) {
    std::cout << static_cast<double>(tokens) / elapsed_seconds;
  } else {
    std::cout << "N/A";
  }
  std::cout << "\n";
}

static std::unique_ptr<OgaGeneratorParams> MakeGeneratorParams(
    const benchmark::Options& opts, const OgaModel& model, size_t num_tokens, bool allow_eos) {
  auto params = OgaGeneratorParams::Create(model);
  if (opts.max_length != -1) {
    auto max_length = num_tokens;
    if (opts.max_length > 0)
      max_length = static_cast<size_t>(opts.max_length);
    params->SetSearchOption("max_length", static_cast<double>(max_length));
  }
  if (!allow_eos) {
    params->SetSearchOption("min_length", static_cast<double>(num_tokens));
  }
  if (opts.max_draft_tokens)
    params->SetSpeculativeNumber("max_draft_tokens", *opts.max_draft_tokens);
  return params;
}

void RunBenchmark(const benchmark::Options& opts) {
  if (!opts.ep_library_path.empty()) {
    const auto library_path = std::filesystem::absolute(opts.ep_library_path).string();
    std::cout << "Registering plugin EP library: " << library_path << std::endl;
    // Register on GenAI's OrtEnv, which owns the library until OgaHandle shuts it down.
    OgaRegisterExecutionProviderLibrary("model_benchmark_plugin", library_path.c_str());
  }

  std::cout << "Execution provider: " << opts.execution_provider << std::endl;
  const auto model_creation_start = Clock::now();
  const bool use_mtp = opts.generator == "mtp";
  auto config = OgaConfig::Create(opts.model_path.c_str());
  if (opts.defer_target_replay) {
    config->Overlay(R"({"model":{"mtp":{"defer_target_replay":true}}})");
  }
  if (opts.execution_provider != "follow_config") {
    // Clear only the active provider list, retaining options such as graph capture.
    config->ClearProviders();
    if (opts.execution_provider != "cpu") {
      config->AppendProvider(opts.execution_provider.c_str());
    }
  }

  if (opts.batch_size > 1 && opts.execution_provider == "NvTensorRtRtx") {
    // Use OgaConfig::Overlay instead of RuntimeSettings for cleaner implementation
    // Create JSON overlay for batch_size
    std::string batch_size_overlay = R"({
  "search": {
    "batch_size": )" + std::to_string(opts.batch_size) +
                                     R"(
  }
})";

    config->Overlay(batch_size_overlay.c_str());
  }
  auto model = OgaModel::Create(*config);
  std::unique_ptr<OgaModel> mtp_model;
  if (use_mtp) {
    mtp_model = model->CreateMtpModel();
  }
  const auto model_creation_latency = Clock::now() - model_creation_start;

  const auto tokenizer_creation_start = Clock::now();
  auto tokenizer = OgaTokenizer::Create(*model);
  const auto tokenizer_creation_latency = Clock::now() - tokenizer_creation_start;

  if (opts.batch_size < 1) {
    throw std::runtime_error("Batch size must be at least 1.");
  }

  // Determine num_prompt_tokens early so the generator is created with the full
  // capacity (prompt + generation tokens) and its KV cache is large enough for
  // all subsequent iterations.
  size_t num_prompt_tokens;
  bool need_generate_prompt = false;
  std::string prompt;

  if (opts.use_random_tokens) {
    num_prompt_tokens = std::get<size_t>(opts.prompt_num_tokens_or_content);
    need_generate_prompt = false;
  } else if (const size_t* npt = std::get_if<size_t>(&opts.prompt_num_tokens_or_content)) {
    num_prompt_tokens = *npt;
    need_generate_prompt = true;
  } else {
    prompt = std::get<std::string>(opts.prompt_num_tokens_or_content);
    auto temp_sequences = OgaSequences::Create();
    tokenizer->Encode(prompt.c_str(), *temp_sequences);
    num_prompt_tokens = temp_sequences->SequenceCount(0);
  }

  const size_t num_tokens = num_prompt_tokens + opts.num_tokens_to_generate;
  const auto generator_params = MakeGeneratorParams(opts, *model, num_tokens, opts.allow_eos);

  std::optional<Duration> generator_creation_latency;
  auto make_generator = [&](OgaGeneratorParams& params) {
    return use_mtp ? std::make_unique<BenchmarkGenerator>(OgaMtpGenerator::Create(*model, *mtp_model, params))
                   : std::make_unique<BenchmarkGenerator>(OgaGenerator::Create(*model, params));
  };
  auto create_generator = [&]() {
    if (generator_creation_latency.has_value()) {
      return make_generator(*generator_params);
    }

    const auto generator_creation_start = Clock::now();
    auto result = make_generator(*generator_params);
    generator_creation_latency = Clock::now() - generator_creation_start;
    return result;
  };

  // When reuse_generator is enabled, create a single generator and reuse it for
  // prompt generation, warmup, and benchmark iterations via RewindTo(0).
  // This avoids recreating the generator (and reallocating KV cache) each iteration.
  // Otherwise, create a fresh generator for each iteration.
  std::unique_ptr<BenchmarkGenerator> generator;
  if (opts.reuse_generator && !(opts.allow_eos && need_generate_prompt)) {
    generator = create_generator();
  }

  if (need_generate_prompt) {
    // Use a generator to produce the prompt
    std::unique_ptr<OgaGeneratorParams> prompt_params;
    std::unique_ptr<BenchmarkGenerator> temp_gen;
    if (opts.allow_eos) {
      // Early EOS applies only to the measured workload, not to synthetic prompt construction.
      prompt_params = MakeGeneratorParams(opts, *model, num_tokens, false);
      temp_gen = make_generator(*prompt_params);
    } else if (!opts.reuse_generator) {
      temp_gen = create_generator();
    }
    auto* gen = temp_gen ? temp_gen.get() : generator.get();

    const char* const base_prompt = "A";
    auto base_prompt_sequences = OgaSequences::Create();
    for (size_t i = 0; i < opts.batch_size; ++i) {
      tokenizer->Encode(base_prompt, *base_prompt_sequences);
    }
    gen->AppendTokenSequences(*base_prompt_sequences);
    while (!gen->IsDone() && gen->TokenCount() < num_prompt_tokens) {
      gen->GenerateNextToken();
    }
    const auto output_sequence_length = gen->TokenCount();
    const auto* output_sequence_data = gen->GetSequenceData(0);
    prompt = std::string{tokenizer->Decode(output_sequence_data, output_sequence_length)};
  }
  if (opts.reuse_generator && !generator) {
    generator = create_generator();
  }

  auto prompt_sequences = OgaSequences::Create();
  if (opts.use_random_tokens) {
    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_int_distribution<int32_t> dist(0, 99);
    for (size_t i = 0; i < opts.batch_size; ++i) {
      std::vector<int32_t> random_tokens(num_prompt_tokens);
      std::generate(random_tokens.begin(), random_tokens.end(), [&]() {
        return dist(rng);
      });
      prompt_sequences->Append(random_tokens.data(), random_tokens.size());
    }
  } else {
    for (size_t i = 0; i < opts.batch_size; ++i) {
      tokenizer->Encode(prompt.c_str(), *prompt_sequences);
    }
  }

  // warmup
  if (opts.verbose) std::cout << "Running warmup iterations (" << opts.num_warmup_iterations << ")...\n";
  if (need_generate_prompt && opts.num_warmup_iterations > 0) {
    std::cout << "WARNING: The prompt was generated with the model before warmup, so the first warmup "
                 "AppendTokenSequences call is not a cold-start measurement. Use --use_random_tokens, "
                 "--prompt, or --prompt_file to prepare the prompt without an earlier model run.\n";
  }
  std::optional<Duration> first_warmup_append_tokens_latency;
  for (size_t i = 0; i < opts.num_warmup_iterations; ++i) {
    std::unique_ptr<BenchmarkGenerator> new_gen;
    if (opts.reuse_generator) {
      generator->RewindTo(0);
    } else {
      new_gen = create_generator();
    }
    auto* gen = opts.reuse_generator ? generator.get() : new_gen.get();

    if (i == 0) {
      // This is the C API-visible AppendTokenSequences call, not an isolated or
      // explicitly synchronized Ort::Run invocation.
      const auto append_tokens_start = Clock::now();
      gen->AppendTokenSequences(*prompt_sequences);
      first_warmup_append_tokens_latency = Clock::now() - append_tokens_start;
    } else {
      gen->AppendTokenSequences(*prompt_sequences);
    }
    const size_t target_token_count = gen->TokenCount() + opts.num_tokens_to_generate;
    while (!gen->IsDone() && gen->TokenCount() < target_token_count) {
      gen->GenerateNextToken();
    }

    if (opts.verbose && i == 0) {
      // show prompt and output on first iteration
      if (opts.use_random_tokens) {
        std::cout << "[PROMPT] random token IDs in [0, 99], batch_size=" << opts.batch_size
                  << ", tokens per sequence=" << num_prompt_tokens << "\n";
      } else {
        std::cout << "[PROMPT BEGIN]" << prompt << "[PROMPT END]\n";
      }
      const auto output_sequence_length = gen->TokenCount();
      const auto* output_sequence_data = gen->GetSequenceData(0);
      const auto output = tokenizer->Decode(output_sequence_data, output_sequence_length);
      std::cout << "[OUTPUT BEGIN]" << output << "[OUTPUT END]\n";
    }
  }

  std::vector<Duration> e2e_gen_times, prompt_processing_times, token_gen_times, sampling_times;
  // note: be sure to reserve enough to avoid vector reallocations in the measured code
  e2e_gen_times.reserve(opts.num_iterations);
  prompt_processing_times.reserve(opts.num_iterations);
  if (opts.num_tokens_to_generate > 0) {
    const size_t token_gen_calls_per_iteration =
        opts.num_tokens_to_generate - ((opts.allow_eos && use_mtp) ? 0 : 1);
    token_gen_times.reserve(opts.num_iterations * token_gen_calls_per_iteration);
  }
  sampling_times.reserve(opts.num_iterations * opts.num_tokens_to_generate);
  size_t generated_tokens = 0;
  size_t decode_tokens = 0;
  const bool report_mtp_stats = use_mtp && opts.verbose;
  uint64_t drafts_evaluated = 0;
  uint64_t drafts_accepted = 0;
  uint64_t draft_forwards = 0;
  uint64_t target_forwards = 0;
  uint64_t target_verifies = 0;
  uint64_t target_replays = 0;

  if (opts.verbose) std::cout << "Running iterations (" << opts.num_iterations << ")...\n";

#ifdef _WIN32
  // Peak GPU memory usage sampled while a generator (and its KV cache) is still alive.
  benchmark::utils::GpuMemoryInfo gpu_mem = {};
#endif

  // Select the "middle" iteration index (0-based) for optional ORT profiling.
  //   n=1 -> 0, n=2 -> 1, n=3 -> 1, n=4 -> 2, ...
  const size_t profile_iter_index = opts.num_iterations / 2;
  const bool any_profiling = opts.profile_prefill || opts.profile_generation;
  // ORT writes "<prefix>_<timestamp>.json", so these are the full prefixes.
  constexpr const char* prefill_profile_prefix = "prefill_profile";
  constexpr const char* generation_profile_prefix = "generation_profile";
  if (opts.verbose && any_profiling) {
    std::cout << "Profiling will run on iteration index " << profile_iter_index
              << " (1-based: " << profile_iter_index + 1 << " of " << opts.num_iterations << ")\n";
    if (opts.profile_prefill)
      std::cout << "  Prefill profile prefix:    " << prefill_profile_prefix << "\n";
    if (opts.profile_generation)
      std::cout << "  Generation profile prefix: " << generation_profile_prefix << "\n";
  }

  for (size_t i = 0; i < opts.num_iterations; ++i) {
    std::unique_ptr<BenchmarkGenerator> new_gen;
    if (opts.reuse_generator) {
      generator->RewindTo(0);
    } else {
      new_gen = create_generator();
    }
    auto* gen = opts.reuse_generator ? generator.get() : new_gen.get();

    const bool profile_this_iter = (i == profile_iter_index);
    const bool profile_prefill_now = profile_this_iter && opts.profile_prefill;
    const bool profile_generation_now = profile_this_iter && opts.profile_generation;

    size_t prompt_token_count;
    size_t decode_start_token_count;
    {
      Timing e2e_gen_timing{e2e_gen_times};

      {
        Timing prompt_processing_timing{prompt_processing_times};
        ScopedProfilingRuntimeOption prefill_profile_guard{gen, profile_prefill_now, prefill_profile_prefix};
        gen->AppendTokenSequences(*prompt_sequences);
      }

      prompt_token_count = gen->TokenCount();
      decode_start_token_count = prompt_token_count;
      const size_t target_token_count = prompt_token_count + opts.num_tokens_to_generate;
      bool generator_done = opts.allow_eos && (opts.num_tokens_to_generate == 0 || gen->IsDone());

      ScopedProfilingRuntimeOption generation_profile_guard{gen, profile_generation_now, generation_profile_prefix};

      if (!generator_done) {
        if (opts.allow_eos && use_mtp) {
          // The first MTP call performs a speculative round, so include its work
          // in decode timing rather than treating it as single-token sampling.
          Timing token_gen_timing{token_gen_times};
          gen->GenerateNextToken();
        } else {
          Timing sampling_timing{sampling_times};
          gen->GenerateNextToken();
        }
        generator_done = gen->IsDone();
      }
      if (opts.allow_eos && !use_mtp) {
        decode_start_token_count = gen->TokenCount();
      }

      while (!generator_done && gen->TokenCount() < target_token_count) {
        {
          Timing token_gen_timing{token_gen_times};
          gen->GenerateNextToken();
          // Enforce stream synchronize to compute accurate token generation times
          generator_done = gen->IsDone();
        }
      }
    }
    if (opts.allow_eos) {
      const size_t final_token_count = gen->TokenCount();
      generated_tokens += final_token_count - prompt_token_count;
      decode_tokens += final_token_count - decode_start_token_count;
    }
    if (report_mtp_stats) {
      const auto stats = gen->GetMtpStats();
      drafts_evaluated += stats->GetCount("draft_tokens_evaluated");
      drafts_accepted += stats->GetCount("draft_tokens_accepted");
      draft_forwards += stats->GetCount("draft_forward_passes");
      target_forwards += stats->GetCount("target_forward_passes");
      target_verifies += stats->GetCount("target_verify_forward_passes");
      target_replays += stats->GetCount("target_reconciliation_forward_passes");
    }

#ifdef _WIN32
    // Capture GPU memory while the generator (and its KV cache) is still alive. When
    // --reuse_generator is not set, new_gen is destroyed at the end of each iteration,
    // so sampling here (and keeping the peak) reflects actual KV cache usage.
    {
      const auto iter_mem = benchmark::utils::GetGpuMemoryUsage();
      gpu_mem.dedicated = std::max(gpu_mem.dedicated, iter_mem.dedicated);
      gpu_mem.shared = std::max(gpu_mem.shared, iter_mem.shared);
    }
#endif
  }

  // Release the generator before printing results
  generator.reset();

  {
    std::cout << "Batch size: " << opts.batch_size
              << ", prompt tokens: " << num_prompt_tokens
              << (opts.allow_eos ? ", max new tokens per iteration: " : ", tokens to generate: ")
              << opts.num_tokens_to_generate
              << "\n";

    using MillisecondsFp = std::chrono::duration<float, std::chrono::milliseconds::period>;
    std::cout << "Model Creation Latency: " << MillisecondsFp{model_creation_latency}.count() << " ms\n";
    std::cout << "Tokenizer Creation Latency: " << MillisecondsFp{tokenizer_creation_latency}.count() << " ms\n";
    if (generator_creation_latency.has_value()) {
      std::cout << "Generator Creation Latency: " << MillisecondsFp{*generator_creation_latency}.count() << " ms\n";
    } else {
      std::cout << "Generator Creation Latency: N/A (no generator was created)\n";
    }
    if (first_warmup_append_tokens_latency.has_value()) {
      std::cout << "First Warmup AppendTokenSequences Latency: "
                << MillisecondsFp{*first_warmup_append_tokens_latency}.count() << " ms\n";
    } else {
      std::cout << "First Warmup AppendTokenSequences Latency: N/A (--warmup=0)\n";
    }

    const auto e2e_gen_stats = ComputeStats(e2e_gen_times);
    const auto prompt_processing_stats = ComputeStats(prompt_processing_times);
    const auto token_gen_stats = ComputeStats(token_gen_times);
    const auto sampling_stats = ComputeStats(sampling_times);

    WritePerTokenStats("Prompt processing (time to first token)",
                       prompt_processing_stats, opts.batch_size * num_prompt_tokens);
    if (opts.allow_eos) {
      WriteActualThroughput(use_mtp ? "Token generation (including initial speculative round)"
                                    : "Token generation (excluding first token)",
                            token_gen_times, decode_tokens);
      if (sampling_stats.n != 0) {
        WritePerTokenStats("Token sampling", sampling_stats, opts.batch_size);
      }
      WriteActualThroughput("E2E throughput", e2e_gen_times, generated_tokens);
    } else {
      WritePerTokenStats("Token generation", token_gen_stats, opts.batch_size);
      WritePerTokenStats("Token sampling", sampling_stats, opts.batch_size);
    }
    WriteE2EStats("E2E generation (entire generation loop)", e2e_gen_stats);

    if (report_mtp_stats) {
      std::cout << "MTP statistics (timed iterations):"
                << "\n\taccepted drafts: " << drafts_accepted << " / " << drafts_evaluated;
      if (drafts_evaluated != 0) {
        std::cout << " (" << 100.0 * static_cast<double>(drafts_accepted) / static_cast<double>(drafts_evaluated) << "%)";
      }
      std::cout << "\n\tdraft forward passes: " << draft_forwards
                << "\n\ttarget forward passes: " << target_forwards
                << "\n\ttarget verification passes: " << target_verifies
                << "\n\ttarget replay passes: " << target_replays << "\n";
    }

    auto human_bytes = [](uint64_t bytes) -> std::string {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2);
      if (bytes >= (1ULL << 40))
        oss << (double)bytes / (1ULL << 40) << " TB";
      else if (bytes >= (1ULL << 30))
        oss << (double)bytes / (1ULL << 30) << " GB";
      else
        oss << (double)bytes / (1ULL << 20) << " MB";
      return oss.str();
    };

    auto peak_ws = benchmark::utils::GetPeakWorkingSetSizeInBytes();
    std::cout << "Peak working set size: " << peak_ws << " bytes (" << human_bytes(peak_ws) << ")\n";
#ifdef _WIN32
    std::cout << "Dedicated GPU memory usage: " << gpu_mem.dedicated << " bytes (" << human_bytes(gpu_mem.dedicated) << ")\n";
    std::cout << "Shared GPU memory usage: " << gpu_mem.shared << " bytes (" << human_bytes(gpu_mem.shared) << ")\n";
    std::cout << "Total GPU memory usage: " << gpu_mem.Total() << " bytes (" << human_bytes(gpu_mem.Total()) << ")\n";
#endif
  }
}

}  // namespace

int main(int argc, char** argv) {
  Oga::SetTelemetryEnabled(false);
  OgaHandle handle;
  try {
    const auto opts = benchmark::ParseOptionsFromCommandLine(argc, argv);
    RunBenchmark(opts);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Exception: " << e.what() << "\n";
    return 1;
  }
}
