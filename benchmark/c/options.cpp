// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "options.h"

#include <cstdlib>
#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace benchmark {

namespace {

[[noreturn]] void PrintHelpAndExit(const char* program_name, int exit_code) {
  const Options defaults{};
  const auto default_prompt_num_tokens = std::get<size_t>(defaults.prompt_num_tokens_or_content);

  std::ostringstream s;

  s << "Usage: " << program_name << " -i <model path> <other options>\n"
    << "  Options:\n"
    << "    -i,--input_folder <path>\n"
    << "      Path to the ONNX model directory to benchmark, compatible with onnxruntime-genai.\n"
    << "    -e,--execution_provider <provider>\n"
    << "      Execution provider to use: follow_config, cpu, cuda, dml, NvTensorRtRtx, AMDGPU, webgpu.\n"
    << "      With --ep_library_path, a custom provider name is also accepted. Default: " << defaults.execution_provider << "\n"
    << "    --ep_library_path <path>\n"
    << "      Register a plugin EP DLL/SO before loading the model. Provider options from\n"
    << "      genai_config.json are preserved. Without -e, use the providers in that file.\n"
    << "    -b,--batch_size <number>\n"
    << "      Number of sequences to generate in parallel. Default: " << defaults.batch_size << "\n"
    << "    Prompt options:\n"
    << "      -l,--prompt_length <number>\n"
    << "        Number of tokens in the generated prompt. Default: " << default_prompt_num_tokens << "\n"
    << "      --prompt <prompt text>\n"
    << "        Prompt text to use. Default: See --prompt_length.\n"
    << "      --prompt_file <file containing prompt text>\n"
    << "        Path to file containing prompt text to use. Default: See --prompt_length.\n"
    << "      --use_random_tokens\n"
    << "        Use random token IDs in [0, 99] per position instead of generating or encoding\n"
    << "        a text prompt. Requires -l/--prompt_length (cannot be used with --prompt or\n"
    << "        --prompt_file).\n"
    << "      Note: --prompt, --prompt_file, and --use_random_tokens are mutually exclusive;\n"
    << "        --use_random_tokens requires --prompt_length.\n"
    << "    -g,--generation_length <number>\n"
    << "      Number of tokens to generate. Default: " << defaults.num_tokens_to_generate << "\n"
    << "    --allow_eos\n"
    << "      Allow early EOS in benchmark runs and report actual generated tokens. Requires batch size 1.\n"
    << "    -r,--repetitions <number>\n"
    << "      Number of times to repeat the benchmark. Default: " << defaults.num_iterations << "\n"
    << "    -w,--warmup <number>\n"
    << "      Number of warmup runs before benchmarking. Default: " << defaults.num_warmup_iterations << "\n"
    << "    -ml,--max_length <number>\n"
    << "      Max sequence length (prompt + output). Overrides genai_config.json.\n"
    << "      Default: prompt_length + generation_length. Pass -1 to use config file value.\n"
    << "    --generator <default|mtp>\n"
    << "      Generator to benchmark. mtp uses the head configured by model.mtp. Default: "
    << defaults.generator << "\n"
    << "    --max_draft_tokens <number>\n"
    << "      Maximum MTP draft tokens per round. Default: genai_config.json value.\n"
    << "    --draft_confidence_threshold <number>\n"
    << "      MTP draft confidence threshold in [0, 1]. Default: genai_config.json value.\n"
    << "    --defer_target_replay\n"
    << "      Enable bounded deferred target replay for compatible greedy MTP models.\n"
    << "    --reuse_generator\n"
    << "      Reuse a single generator via RewindTo(0) instead of creating a new one per\n"
    << "      iteration. Disabled by default.\n"
    << "    --profile_prefill\n"
    << "      Enable ORT profiling for the prefill phase on the middle benchmark iteration.\n"
    << "      Writes 'prefill_profile_<timestamp>.json'. Disabled by default.\n"
    << "    --profile_generation\n"
    << "      Enable ORT profiling for the token generation phase on the middle benchmark\n"
    << "      iteration. Writes 'generation_profile_<timestamp>.json' (one file per generated\n"
    << "      token). Disabled by default.\n"
    << "      Middle iteration index (0-based) = num_iterations / 2.\n"
    << "    -v,--verbose\n"
    << "      Show more informational output.\n"
    << "    -h,--help\n"
    << "      Show this help message and exit.\n";

  std::cerr << s.str();
  std::exit(exit_code);
}

template <typename T>
T ParseNumber(std::string_view s) {
  T n;
  const auto *s_begin = s.data(), *s_end = s.data() + s.size();
  const auto [ptr, ec] = std::from_chars(s_begin, s_end, n);
  if (ec != std::errc{} || ptr != s_end) {
    throw std::runtime_error(std::string{"Failed to parse option value as number: "}.append(s));
  }
  return n;
}

std::string ReadFileContent(std::string_view file_path) {
  // `file_path` is assumed to be a null-terminated string.
  std::ifstream input_stream{file_path.data()};
  if (!input_stream) {
    throw std::runtime_error(std::string{"Failed to read file: "}.append(file_path));
  }

  std::istreambuf_iterator<char> input_begin{input_stream}, input_end{};
  return std::string{input_begin, input_end};
}

void ValidateExecutionProvider(const std::string& provider) {
  if (provider != "follow_config" && provider != "cpu" && provider != "cuda" && provider != "dml" &&
      provider != "NvTensorRtRtx" && provider != "AMDGPU" && provider != "webgpu" && provider != "WebGPU") {
    throw std::runtime_error("Invalid execution provider: " + provider +
                             ". Use follow_config, cpu, cuda, dml, NvTensorRtRtx, AMDGPU, webgpu,"
                             " or provide --ep_library_path for a custom provider.");
  }
}

void VerifyOptions(const Options& opts) {
  if (opts.model_path.empty()) {
    throw std::runtime_error("ONNX model directory path must be provided.");
  }

  if (opts.execution_provider.empty()) {
    throw std::runtime_error("Execution provider must not be empty.");
  }
  if (opts.ep_library_path.empty()) {
    ValidateExecutionProvider(opts.execution_provider);
  }

  if (opts.generator != "default" && opts.generator != "mtp") {
    throw std::runtime_error("Invalid generator: " + opts.generator + ". Use default or mtp.");
  }
  if (opts.generator != "mtp" && (opts.max_draft_tokens || opts.draft_confidence_threshold)) {
    throw std::runtime_error("--max_draft_tokens and --draft_confidence_threshold require --generator mtp.");
  }
  if (opts.generator != "mtp" && opts.defer_target_replay) {
    throw std::runtime_error("--defer_target_replay requires --generator mtp.");
  }
  if (opts.generator == "mtp" && (opts.profile_prefill || opts.profile_generation)) {
    throw std::runtime_error("Profiling is not supported with --generator mtp.");
  }
  if (opts.allow_eos && opts.batch_size != 1) {
    throw std::runtime_error("--allow_eos requires batch size 1.");
  }
}

}  // namespace

Options ParseOptionsFromCommandLine(int argc, const char* const* argv) {
  const char* const program_name = argc > 0 ? argv[0] : "model_benchmark";
  try {
    Options opts{};

    auto next_arg = [argc, argv](int& idx) {
      if (idx + 1 >= argc) {
        throw std::runtime_error("Option value not provided.");
      }
      return std::string_view{argv[++idx]};
    };

    std::optional<PromptNumberOfTokensOrContent> prompt_num_tokens_or_content{};

    for (int i = 1; i < argc; ++i) {
      std::string_view arg{argv[i]};

      if (arg == "-i" || arg == "--input_folder") {
        opts.model_path = next_arg(i);
      } else if (arg == "-e" || arg == "--execution_provider") {
        opts.execution_provider = next_arg(i);
      } else if (arg == "--ep_library_path") {
        opts.ep_library_path = next_arg(i);
        if (opts.ep_library_path.empty()) {
          throw std::runtime_error("Plugin EP library path must not be empty.");
        }
      } else if (arg == "-b" || arg == "--batch_size") {
        opts.batch_size = ParseNumber<size_t>(next_arg(i));
      } else if (arg == "-l" || arg == "--prompt_length") {
        if (prompt_num_tokens_or_content.has_value())
          throw std::runtime_error("--prompt_length, --prompt, and --prompt_file are mutually exclusive.");
        prompt_num_tokens_or_content = ParseNumber<size_t>(next_arg(i));
      } else if (arg == "--prompt") {
        if (prompt_num_tokens_or_content.has_value())
          throw std::runtime_error("--prompt_length, --prompt, and --prompt_file are mutually exclusive.");
        prompt_num_tokens_or_content = std::string{next_arg(i)};
      } else if (arg == "--prompt_file") {
        if (prompt_num_tokens_or_content.has_value())
          throw std::runtime_error("--prompt_length, --prompt, and --prompt_file are mutually exclusive.");
        prompt_num_tokens_or_content = ReadFileContent(next_arg(i));
      } else if (arg == "-g" || arg == "--generation_length") {
        opts.num_tokens_to_generate = ParseNumber<size_t>(next_arg(i));
      } else if (arg == "--allow_eos") {
        opts.allow_eos = true;
      } else if (arg == "-r" || arg == "--repetitions") {
        opts.num_iterations = ParseNumber<size_t>(next_arg(i));
      } else if (arg == "-w" || arg == "--warmup") {
        opts.num_warmup_iterations = ParseNumber<size_t>(next_arg(i));
      } else if (arg == "-ml" || arg == "--max_length") {
        opts.max_length = ParseNumber<int64_t>(next_arg(i));
      } else if (arg == "--generator") {
        opts.generator = next_arg(i);
      } else if (arg == "--max_draft_tokens") {
        opts.max_draft_tokens = ParseNumber<int>(next_arg(i));
      } else if (arg == "--draft_confidence_threshold") {
        opts.draft_confidence_threshold = ParseNumber<double>(next_arg(i));
      } else if (arg == "--defer_target_replay") {
        opts.defer_target_replay = true;
      } else if (arg == "--reuse_generator") {
        opts.reuse_generator = true;
      } else if (arg == "--use_random_tokens") {
        opts.use_random_tokens = true;
      } else if (arg == "--profile_prefill") {
        opts.profile_prefill = true;
      } else if (arg == "--profile_generation") {
        opts.profile_generation = true;
      } else if (arg == "-v" || arg == "--verbose") {
        opts.verbose = true;
      } else if (arg == "-h" || arg == "--help") {
        PrintHelpAndExit(program_name, 0);
      } else {
        throw std::runtime_error(std::string{"Unknown option: "}.append(arg));
      }
    }

    if (prompt_num_tokens_or_content.has_value()) {
      opts.prompt_num_tokens_or_content = std::move(*prompt_num_tokens_or_content);
    }

    if (opts.use_random_tokens) {
      if (!prompt_num_tokens_or_content.has_value() ||
          !std::holds_alternative<size_t>(*prompt_num_tokens_or_content)) {
        throw std::runtime_error(!prompt_num_tokens_or_content.has_value()
                                     ? "--use_random_tokens requires -l/--prompt_length."
                                     : "--use_random_tokens cannot be used with --prompt or --prompt_file.");
      }
    }

    VerifyOptions(opts);

    return opts;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    PrintHelpAndExit(program_name, 1);
  }
}

}  // namespace benchmark
