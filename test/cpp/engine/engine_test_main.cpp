// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Entry point for the dedicated Engine unit-test binary (`engine_unit_tests`).
//
// This binary links the genai OBJECT library (onnxruntime-genai-obj) rather than the public shared
// library so it can exercise internal continuous-batching Engine types (Block, BlockPool, the
// scheduler, cache manager, model executor, and Request invariants) directly as white-box unit
// tests. It deliberately stays separate from `unit_tests` (which validates only the public C API
// through the shared library) so that internal test-only fakes and helpers never leak into the
// public-boundary suite and so Engine failures point straight at Engine correctness.
//
// It hosts pure unit tests (no model, no ONNX session, no GPU) alongside component
// tests that mint requests from a tiny CPU fixture model. The fixture model only has to load: the
// component tests drive the scheduler and engine with recording doubles that stand in for the cache
// manager and model executor, so the ONNX graph is never executed and the suite still needs no GPU
// and no real inference. CUDA builds also host native Qwen4 graph regressions that execute a tiny
// checked-in model; those tests skip when no CUDA device is available.

#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "ep_registration.h"
#include "telemetry_test_environment.h"

namespace Generators::test {
std::filesystem::path g_custom_model_path;
std::string g_required_kokoro_ep;
}  // namespace Generators::test

int main(int argc, char** argv) {
  // Suppress telemetry before any genai symbol runs, matching the other native test binaries.
  Generators::test::SuppressTelemetryForTests();

  ::testing::InitGoogleTest(&argc, argv);

  // --ep_dir <dir>: register plugin EP libraries found under <dir> before creating any models.
  std::filesystem::path ep_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--ep_dir") {
      if (i + 1 < argc) ep_dir = argv[++i];
    } else if (arg == "--model_path" || arg == "--require_kokoro_ep") {
      if (i + 1 == argc || std::string_view{argv[i + 1]}.starts_with("--") || !*argv[i + 1]) {
        std::cerr << arg << " requires a value.\n";
        return 2;
      }
      if (arg == "--model_path") {
        Generators::test::g_custom_model_path = std::filesystem::u8path(argv[++i]);
      } else {
        Generators::test::g_required_kokoro_ep = argv[++i];
      }
    }
  }
  const auto& required_ep = Generators::test::g_required_kokoro_ep;
  if (!required_ep.empty() &&
      ((required_ep != "cuda" && required_ep != "WebGPU") || Generators::test::g_custom_model_path.empty())) {
    std::cerr << "--require_kokoro_ep accepts cuda or WebGPU and requires --model_path.\n";
    return 2;
  }

  test_ep::EpRegistrar ep_registrar;
  ep_registrar.DiscoverFromDirectory(ep_dir);
  ep_registrar.RegisterAll();

  const int result = RUN_ALL_TESTS();
  bool required_test_passed = required_ep.empty();
  if (!required_test_passed) {
    const auto* tests = testing::UnitTest::GetInstance();
    for (int i = 0; i < tests->total_test_suite_count(); ++i) {
      const auto* suite = tests->GetTestSuite(i);
      if (std::string_view{suite->name()} != "KokoroPreprocessing") continue;
      for (int j = 0; j < suite->total_test_count(); ++j) {
        const auto* test = suite->GetTestInfo(j);
        if (std::string_view{test->name()} != "ConfiguredProvidersReturnCpuReadableScores" ||
            !test->should_run() || !test->result()->Passed())
          continue;
        const auto* test_result = test->result();
        for (int k = 0; k < test_result->test_property_count(); ++k) {
          const auto& property = test_result->GetTestProperty(k);
          if (std::string_view{property.key()} == required_ep && std::string_view{property.value()} == "executed")
            required_test_passed = true;
        }
      }
    }
    if (!required_test_passed)
      std::cerr << "Kokoro provider test did not pass with " << required_ep << " configured.\n";
  }
  // Tear genai down while ORT and CUDA are still alive. Left to the process-exit static
  // destructor, releasing the CUDA trivial session faults inside the CUDA EP.
  Generators::Shutdown();
  return required_test_passed ? result : 1;
}
