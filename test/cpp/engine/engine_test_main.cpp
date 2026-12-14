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
// and no real inference. CUDA builds also host native Qwen38 graph regressions that execute a tiny
// checked-in model; those tests skip when no CUDA device is available.

#include <filesystem>
#include <string>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "ep_registration.h"
#include "telemetry_test_environment.h"

int main(int argc, char** argv) {
  Ort::InitApi();
  // Suppress telemetry before any genai symbol runs, matching the other native test binaries.
  Generators::test::SuppressTelemetryForTests();

  ::testing::InitGoogleTest(&argc, argv);

  // --ep_dir <dir>: register plugin EP libraries found under <dir> before creating any models.
  std::filesystem::path ep_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--ep_dir" && i + 1 < argc)
      ep_dir = argv[++i];
  }

  test_ep::EpRegistrar ep_registrar;
  ep_registrar.DiscoverFromDirectory(ep_dir);
  ep_registrar.RegisterAll();

  const int result = RUN_ALL_TESTS();
  // Tear genai down while ORT and CUDA are still alive. Left to the process-exit static
  // destructor, releasing the CUDA trivial session faults inside the CUDA EP.
  Generators::Shutdown();
  return result;
}
