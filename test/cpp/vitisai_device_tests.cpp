// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.

// The VitisAI device: the Vitis AI EP in RyzenAI mode (provider option enable_rmm=1). These tests need a Ryzen AI NPU
// and the Vitis AI EP library, so each is skipped unless the variables it uses are set:
//   ORT_GENAI_VITISAI_EP_LIBRARY       path of onnxruntime_vitisai_ep.dll (libonnxruntime_vitisai_ep.so), in a
//                                      directory genai does not search, so a test decides whether it is registered
//   ORT_GENAI_VITISAI_TEST_MODEL_PATH  absolute path of a model whose genai_config.json uses "VitisAI" with enable_rmm=1
//   ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH
//                                      absolute path of a model whose decoder runs on the CPU and whose pipeline stages
//                                      use "VitisAI" with enable_rmm=1
//   ORT_GENAI_VITISAI_SECOND_NPU_ID    hardware device id of a second NPU, for the test that needs two
// Each test depends on what its process did before it (registering the EP library, making the RMM allocator), so each
// runs in its own process: CTest runs them one by one (test/CMakeLists.txt). By hand, run e.g.
// unit_tests --gtest_filter=VitisAIDeviceTests.ConcurrentFirstLoads

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ort_genai.h"

namespace {

std::string EnvOrEmpty(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "";
}

// Registers the EP library named by ORT_GENAI_VITISAI_EP_LIBRARY; false if that is not set. The Vitis AI EP takes the
// registration name as its EP name, and genai looks for "VitisAIExecutionProvider".
bool RegisterEpLibrary() {
  const auto library = EnvOrEmpty("ORT_GENAI_VITISAI_EP_LIBRARY");
  if (library.empty())
    return false;
  OgaRegisterExecutionProviderLibrary("VitisAIExecutionProvider", library.c_str());
  return true;
}

// The greedy tokens of a short generation from a fixed prompt.
std::vector<int32_t> Generate(const OgaModel& model) {
  auto tokenizer = OgaTokenizer::Create(model);
  auto sequences = OgaSequences::Create();
  tokenizer->Encode("What is 2+2? Answer in one short sentence.", *sequences);
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("max_length", static_cast<double>(sequences->SequenceCount(0) + 8));
  params->SetSearchOptionBool("do_sample", false);
  auto generator = OgaGenerator::Create(model, *params);
  generator->AppendTokenSequences(*sequences);
  std::vector<int32_t> tokens;
  while (!generator->IsDone()) {
    generator->GenerateNextToken();
    tokens.push_back(generator->GetNextTokens()[0]);
  }
  return tokens;
}

}  // namespace

// Two models load at once as the first RyzenAI-mode loads in the process, so both race to make the RMM allocator. Both
// must load on the VitisAI device and generate the same tokens.
TEST(VitisAIDeviceTests, ConcurrentFirstLoads) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  std::unique_ptr<OgaModel> models[2];
  std::exception_ptr errors[2];
  // Each thread says it is ready, then waits for the other, so both loads start together.
  std::promise<void> ready[2];
  std::future<void> other_ready[2] = {ready[1].get_future(), ready[0].get_future()};
  std::vector<std::thread> threads;
  for (int i = 0; i < 2; ++i)
    threads.emplace_back([&, i] {
      ready[i].set_value();
      other_ready[i].wait();
      try {
        models[i] = OgaModel::Create(model_path.c_str());
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
  for (auto& thread : threads)
    thread.join();
  for (const auto& error : errors)
    if (error)
      std::rethrow_exception(error);

  for (const auto& model : models)
    EXPECT_STREQ(model->GetDeviceType(), "VitisAI");
  EXPECT_EQ(Generate(*models[0]), Generate(*models[1]));
}

// The RMM allocator stays on the NPUs of the session that made it, so a later model that selects another NPU fails.
TEST(VitisAIDeviceTests, LaterLoadOnAnotherNpuIsRejected) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  const auto second_npu = EnvOrEmpty("ORT_GENAI_VITISAI_SECOND_NPU_ID");
  if (model_path.empty() || second_npu.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Needs two NPUs: set ORT_GENAI_VITISAI_EP_LIBRARY, ORT_GENAI_VITISAI_TEST_MODEL_PATH and "
                    "ORT_GENAI_VITISAI_SECOND_NPU_ID";

  auto first = OgaModel::Create(model_path.c_str());
  auto config = OgaConfig::Create(model_path.c_str());
  config->SetDecoderProviderOptionsHardwareDeviceId("VitisAI", static_cast<uint32_t>(std::stoul(second_npu)));
  try {
    OgaModel::Create(*config);
    FAIL() << "A model on another NPU loaded while the RMM allocator is on the first";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string{e.what()}.find("already set up on other NPUs"), std::string::npos) << e.what();
  }
}

// A load that finds no Vitis AI NPU fails and says how to provide the EP library. A later load in the same process
// finds the library once it is where genai looks (here, the working directory), as a host would fix it.
TEST(VitisAIDeviceTests, LoadRetriesFindingTheEpLibrary) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  const std::filesystem::path library = EnvOrEmpty("ORT_GENAI_VITISAI_EP_LIBRARY");
  if (model_path.empty() || library.empty())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  try {
    OgaModel::Create(model_path.c_str());
    GTEST_SKIP() << "The model loaded without the EP library: genai found it, or ONNX Runtime has the Vitis AI EP built in";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string{e.what()}.find(library.filename().string()), std::string::npos) << e.what();
  }

  const auto previous = std::filesystem::current_path();
  std::filesystem::current_path(library.parent_path());
  std::unique_ptr<OgaModel> model;
  try {
    model = OgaModel::Create(model_path.c_str());
  } catch (...) {
    std::filesystem::current_path(previous);
    throw;
  }
  std::filesystem::current_path(previous);
  EXPECT_STREQ(model->GetDeviceType(), "VitisAI");
}

// A Marian model uses RyzenAI mode on both its encoder and its decoder or on neither: the Marian device check rejects a
// CPU encoder with a VitisAI decoder.
TEST(VitisAIDeviceTests, MarianRejectsCpuEncoderWithRyzenAIModeDecoder) {
  if (!RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY";

  auto config = OgaConfig::Create(MODEL_PATH "marian-cache/dynamic");
  config->ClearProviders();
  config->SetProviderOption("VitisAI", "enable_rmm", "1");
  config->Overlay(R"({"model": {"encoder": {"session_options": {"provider_options": []}}}})");
  try {
    OgaModel::Create(*config);
    GTEST_SKIP() << "No Vitis AI NPU device, so RyzenAI mode used the CPU device";
  } catch (const std::exception& e) {
    EXPECT_NE(std::string{e.what()}.find("got CPU encoder and VitisAI decoder"), std::string::npos) << e.what();
  }
}

// The lifecycle tests below unregister the EP library, then shut GenAI down. The VitisAI device's RMM allocator and its
// session must be released before the library unloads, or the shutdown crashes.

namespace {

// Unregisters the EP library: an empty string if that succeeded, else its error. OgaUnregisterExecutionProviderLibrary
// reports errors by throwing, as OgaRegisterExecutionProviderLibrary does. MSVC (/EHsc) assumes a direct call to an
// extern "C" function never throws and drops a handler around only that call, so the call goes through a pointer.
std::string TryUnregisterEpLibrary() {
  void(OGA_API_CALL* volatile unregister)(const char*) = &OgaUnregisterExecutionProviderLibrary;
  try {
    unregister("VitisAIExecutionProvider");
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

}  // namespace

// A RyzenAI-mode model loads, generates and is destroyed. Unregistering the EP library then succeeds, and GenAI shuts
// down cleanly.
TEST(VitisAIDeviceTests, UnregisterAfterModelDestroyed) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  {
    auto model = OgaModel::Create(model_path.c_str());
    ASSERT_STREQ(model->GetDeviceType(), "VitisAI");
    EXPECT_FALSE(Generate(*model).empty());
  }
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}

// A RyzenAI-mode load fails after it made the RMM allocator: its decoder file is missing. Unregistering the EP library
// then succeeds, and GenAI shuts down cleanly.
TEST(VitisAIDeviceTests, UnregisterAfterFailedLoad) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  auto config = OgaConfig::Create(model_path.c_str());
  config->Overlay(R"({"model": {"decoder": {"filename": "missing_model_file.onnx"}}})");
  try {
    OgaModel::Create(*config);
    FAIL() << "The model loaded although its decoder file is missing";
  } catch (const std::exception& e) {
    // The load must fail on the missing decoder file, after its session options made the RMM allocator, not earlier.
    ASSERT_NE(std::string{e.what()}.find("missing_model_file.onnx"), std::string::npos) << e.what();
  }
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}

// Unregistering the EP library while a RyzenAI-mode model is loaded throws the documented error and leaves the library
// registered: the model still generates the same tokens. Once the model is destroyed, unregistering succeeds, and
// GenAI shuts down cleanly.
TEST(VitisAIDeviceTests, UnregisterWhileModelLoadedIsRefused) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  auto model = OgaModel::Create(model_path.c_str());
  ASSERT_STREQ(model->GetDeviceType(), "VitisAI");
  const auto tokens = Generate(*model);
  const auto error = TryUnregisterEpLibrary();
  ASSERT_NE(error, "") << "Unregistering succeeded while a RyzenAI-mode model was loaded";
  EXPECT_NE(error.find("still in use"), std::string::npos) << error;
  EXPECT_EQ(Generate(*model), tokens);

  model.reset();
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}

// Unregistering while a model is still loading on another thread is refused once the load has started setting up a
// session in RyzenAI mode, here a pipeline stage of a model whose decoder runs on the CPU, and the load then finishes.
// Had the unregister come first, the load fails cleanly without the library. Either way nothing crashes, and once the
// model is destroyed, unregistering succeeds and GenAI shuts down cleanly.
TEST(VitisAIDeviceTests, UnregisterDuringLoadIsRefusedOrComesFirst) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH";

  std::unique_ptr<OgaModel> model;
  std::promise<void> started;
  auto load_started = started.get_future();
  std::thread loader([&] {
    started.set_value();
    try {
      model = OgaModel::Create(model_path.c_str());
    } catch (const std::exception&) {
    }
  });
  load_started.wait();
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));  // Into the load, which takes seconds.
  const auto error = TryUnregisterEpLibrary();
  loader.join();

  if (error.empty()) {
    EXPECT_FALSE(model) << "The load set up a RyzenAI-mode session on a library that was unregistered meanwhile";
  } else {
    EXPECT_NE(error.find("still in use"), std::string::npos) << error;
    ASSERT_TRUE(model) << "The unregister was refused, but the load failed";
    model.reset();
    EXPECT_EQ(TryUnregisterEpLibrary(), "");
  }
  OgaShutdown();
}

// A model whose decoder runs on the CPU uses the library too when its pipeline stages run in RyzenAI mode: unregistering
// while it is loaded is refused as well. Once the model is destroyed, unregistering succeeds, and GenAI shuts down
// cleanly.
TEST(VitisAIDeviceTests, UnregisterWhilePipelineModelLoadedIsRefused) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH";

  auto model = OgaModel::Create(model_path.c_str());
  ASSERT_STREQ(model->GetDeviceType(), "CPU");
  const auto error = TryUnregisterEpLibrary();
  ASSERT_NE(error, "") << "Unregistering succeeded while a model with RyzenAI-mode pipeline stages was loaded";
  EXPECT_NE(error.find("still in use"), std::string::npos) << error;

  model.reset();
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}
