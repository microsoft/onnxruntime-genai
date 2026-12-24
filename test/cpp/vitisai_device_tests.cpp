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
// unit_tests --gtest_filter=VitisAIDeviceTests.UnregisterDuringSetupIsRefused

#include <gtest/gtest.h>

#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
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

// The greedy tokens of a short generation from a fixed prompt, up to max_length = the prompt's length + extra_length. A
// model that pads its prompt, such as a pipeline that slides a window over input_ids, needs more than the default.
std::vector<int32_t> Generate(const OgaModel& model, int extra_length = 8) {
  auto tokenizer = OgaTokenizer::Create(model);
  auto sequences = OgaSequences::Create();
  tokenizer->Encode("What is 2+2? Answer in one short sentence.", *sequences);
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("max_length", static_cast<double>(sequences->SequenceCount(0) + extra_length));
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

namespace {

// A barrier in a model load on another thread: the load pauses where GenAI logs a line that contains pause_at, until
// the test lets it go on. GenAI calls the log callback on the thread that logs, and holds no lock of its own then.
struct LogLineBarrier {
  std::mutex mutex;
  std::condition_variable changed;
  std::string pause_at;
  bool paused{};  // The load logged pause_at and waits there.
  bool go_on{};   // The test lets it go on.
  bool done{};    // The load ended.
};

LogLineBarrier* g_log_line_barrier{};

void PauseAtLogLine(const char* line, size_t length) {
  auto& barrier = *g_log_line_barrier;
  std::unique_lock lock{barrier.mutex};
  if (barrier.paused || std::string_view{line, length}.find(barrier.pause_at) == std::string_view::npos)
    return;
  barrier.paused = true;
  barrier.changed.notify_all();
  barrier.changed.wait(lock, [&] { return barrier.go_on; });
}

// Loads the model on another thread, calls at_pause while that load is paused where it logs pause_at, then lets it
// finish. Returns the model, or null with its error in load_error. Fails the test if the load never logged pause_at.
std::unique_ptr<OgaModel> LoadPausedAt(const std::string& model_path, const char* pause_at,
                                       const std::function<void()>& at_pause, std::string& load_error) {
  LogLineBarrier barrier;
  barrier.pause_at = pause_at;
  g_log_line_barrier = &barrier;
  Oga::SetLogCallback(PauseAtLogLine);
  Oga::SetLogBool("enabled", true);

  std::unique_ptr<OgaModel> model;
  std::thread loader([&] {
    try {
      model = OgaModel::Create(model_path.c_str());
    } catch (const std::exception& e) {
      load_error = e.what();
    }
    std::scoped_lock lock{barrier.mutex};
    barrier.done = true;
    barrier.changed.notify_all();
  });

  bool paused{};
  {
    std::unique_lock lock{barrier.mutex};
    barrier.changed.wait(lock, [&] { return barrier.paused || barrier.done; });
    paused = barrier.paused;
  }
  if (paused)
    at_pause();
  {
    std::scoped_lock lock{barrier.mutex};
    barrier.go_on = true;
    barrier.changed.notify_all();
  }
  loader.join();

  Oga::SetLogBool("enabled", false);
  Oga::SetLogCallback(nullptr);
  g_log_line_barrier = nullptr;
  EXPECT_TRUE(paused) << "The load never logged \"" << pause_at << "\": " << load_error;
  return model;
}

}  // namespace

// Unregistering while another thread's load has set a session up in RyzenAI mode, but not yet created it, is refused:
// the load is paused where it logs that the setup is done. The load then finishes and the model generates. Once the
// model is destroyed, unregistering succeeds, and GenAI shuts down cleanly.
TEST(VitisAIDeviceTests, UnregisterDuringSetupIsRefused) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  std::string error, load_error;
  auto model = LoadPausedAt(
      model_path, "VitisAI: RyzenAI mode is set up", [&] { error = TryUnregisterEpLibrary(); }, load_error);
  EXPECT_NE(error.find("still in use"), std::string::npos) << "Unregistering during the setup gave: \"" << error << '"';
  ASSERT_TRUE(model) << load_error;
  EXPECT_STREQ(model->GetDeviceType(), "VitisAI");
  EXPECT_FALSE(Generate(*model).empty());

  model.reset();
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}

// Unregistering while another thread's load is about to set a session up in RyzenAI mode succeeds: the load is paused
// where it logs that the setup starts. The load then finds no Vitis AI NPU device and fails with the error that says how
// to provide the EP library, and GenAI shuts down cleanly.
TEST(VitisAIDeviceTests, UnregisterBeforeSetupFailsTheLoad) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_MODEL_PATH";

  std::string error, load_error;
  auto model = LoadPausedAt(
      model_path, "VitisAI: setting up RyzenAI mode", [&] { error = TryUnregisterEpLibrary(); }, load_error);
  EXPECT_EQ(error, "");
  if (model) {
    model.reset();
    OgaShutdown();
    GTEST_SKIP() << "The load found the EP library again: genai found it, or ONNX Runtime has the Vitis AI EP built in";
  }
  EXPECT_NE(load_error.find("found no Vitis AI NPU device"), std::string::npos) << load_error;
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

// A decoder pipeline whose primary session options also run the Vitis AI EP in RyzenAI mode keeps the CPU as its primary
// device, as before the VitisAI device: GenAI's pipeline code shares the managed inputs and outputs with the stages only
// from the CPU, QNN or CUDA device. It generates the same tokens as with RyzenAI mode on its stages only, and
// unregistering is refused while it is loaded.
TEST(VitisAIDeviceTests, PipelineWithRyzenAIModePrimaryOptionsGenerates) {
  const auto model_path = EnvOrEmpty("ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH");
  if (model_path.empty() || !RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY and ORT_GENAI_VITISAI_TEST_PIPELINE_MODEL_PATH";

  // The test pipeline pads its prompt to the 64-token window it slides over input_ids.
  constexpr int extra_length = 64;
  std::vector<int32_t> stages_only;
  {
    auto model = OgaModel::Create(model_path.c_str());
    ASSERT_STREQ(model->GetDeviceType(), "CPU");
    stages_only = Generate(*model, extra_length);
  }

  auto config = OgaConfig::Create(model_path.c_str());
  config->SetProviderOption("VitisAI", "enable_rmm", "1");
  auto model = OgaModel::Create(*config);
  EXPECT_STREQ(model->GetDeviceType(), "CPU");
  EXPECT_EQ(Generate(*model, extra_length), stages_only);
  const auto error = TryUnregisterEpLibrary();
  EXPECT_NE(error.find("still in use"), std::string::npos) << "Unregistering while loaded gave: \"" << error << '"';

  model.reset();
  EXPECT_EQ(TryUnregisterEpLibrary(), "");
  OgaShutdown();
}

// A model whose providers were cleared runs on the CPU, though its provider options still set RyzenAI mode (ClearProviders
// keeps them). It does not use the Vitis AI EP library, so unregistering the library succeeds while it is loaded.
TEST(VitisAIDeviceTests, UnregisterNotBlockedByClearedProvider) {
  if (!RegisterEpLibrary())
    GTEST_SKIP() << "Set ORT_GENAI_VITISAI_EP_LIBRARY";

  auto config = OgaConfig::Create(MODEL_PATH "hf-internal-testing/tiny-random-gpt2-fp32");
  config->SetProviderOption("VitisAI", "enable_rmm", "1");
  config->ClearProviders();
  auto model = OgaModel::Create(*config);
  ASSERT_STREQ(model->GetDeviceType(), "CPU");
  EXPECT_EQ(TryUnregisterEpLibrary(), "");

  model.reset();
  OgaShutdown();
}
