// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// shared_initializers: sessions naming the same file range read one device copy of it, each through a
// view with the shape its own graph declares (e.g. a multimodal embedding table tied to the LM head).

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "search.h"
#include "models/cpu_embedding.h"
#include "models/io/kv_cache.h"
#include "models/model.h"
#include "models/multi_modal.h"
#include "models/session_options.h"

namespace {

struct SharedInitializerTestModel : Generators::Model {
  explicit SharedInitializerTestModel(std::unique_ptr<Generators::Config> config) : Model{std::move(config)} {}

  std::unique_ptr<Generators::State> CreateState(
      Generators::DeviceSpan<int32_t>, const Generators::GeneratorParams&) const override {
    return nullptr;
  }

  using Model::AddSharedInitializers;
};

fs::path FsPathFromStd(const std::filesystem::path& path) {
  const auto utf8 = path.u8string();  // fs::path takes UTF-8
  return fs::path{std::string{utf8.begin(), utf8.end()}};
}

// `dir` is the model directory, which graph and data file names are relative to (as in genai_config.json).
std::unique_ptr<Generators::Config> ConfigFor(const char* provider, const std::filesystem::path& dir) {
  auto config = std::make_unique<Generators::Config>();
  config->config_path = FsPathFromStd(dir);
  if (provider) {
    config->model.decoder.session_options.provider_options.push_back({provider, {}, {}});
    config->model.decoder.session_options.providers.push_back(provider);
  }
  return config;
}

// Session options with the model's providers, as the model's own sessions get them.
std::unique_ptr<OrtSessionOptions> OptionsFor(Generators::Model& model) {
  auto options = OrtSessionOptions::Create();
  model.CreateSessionOptionsFromConfig(model.config_->model.decoder.session_options, *options, true);
  return options;
}

// Built in, or registered as a plugin (e.g. engine_unit_tests --ep_dir), which GetAvailableProviders doesn't list.
bool HasWebGpu() {
  Generators::GetOrtEnv();
  const auto providers = Ort::GetAvailableProviders();
  return std::find(providers.begin(), providers.end(), "WebGpuExecutionProvider") != providers.end() ||
         !Generators::FindRegisteredEpDevices("WebGpuExecutionProvider").empty();
}

// rows.onnx and flat.onnx output their only initializer times input x ("table" float [2, 3] and "head"
// float [6], both stored as zeros in the graph).
std::vector<float> RunSession(OrtSession& session, const std::vector<int64_t>& expected_shape) {
  float one = 1.0f;
  const int64_t one_shape = 1;
  auto memory_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto x = OrtValue::CreateTensor<float>(*memory_info, std::span<float>{&one, 1}, std::span<const int64_t>{&one_shape, 1});
  const char* input_name = "x";
  const OrtValue* inputs[] = {x.get()};
  const char* output_name = "out";
  auto outputs = session.Run(nullptr, &input_name, inputs, 1, &output_name, 1);
  auto info = outputs[0]->GetTensorTypeAndShapeInfo();
  EXPECT_EQ(info->GetShape(), expected_shape);
  const float* data = outputs[0]->GetTensorData<float>();
  return {data, data + info->GetElementCount()};
}

std::vector<float> RunGraph(Generators::Model& model, const char* file, OrtSessionOptions& options,
                            const std::vector<int64_t>& expected_shape) {
  return RunSession(*model.CreateSession(Generators::GetOrtEnv(), file, &options), expected_shape);
}

// A model directory with rows.onnx, flat.onnx and weights.bin, which the config's paths are relative to. Its name
// isn't ASCII, like that of a model under some users' profiles.
struct ScopedModelDir {
  ScopedModelDir()
      : dir{std::filesystem::temp_directory_path() /
            (std::filesystem::path{u"ortgenai_shared_initializers_\u00e9\u03bb_"} +=
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))} {
    std::filesystem::create_directories(dir);
    for (const char* graph : {"rows.onnx", "flat.onnx"}) {
      std::filesystem::copy_file(std::filesystem::path{MODEL_PATH "shared-initializers"} / graph, dir / graph);
    }
    std::vector<float> values(8);
    std::iota(values.begin(), values.end(), 0.0f);
    std::ofstream out(dir / "weights.bin", std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
  }
  ~ScopedModelDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  // values[2..7] of weights.bin (0, 1, ..., 7), viewed as [2, 3] by "table" and [6] by "head".
  Generators::Config::Model::SharedInitializer Range(const char* name, std::vector<int64_t> shape,
                                                     const char* offset = "8") const {
    return {name, "weights.bin", offset, "24", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, std::move(shape)};
  }
  std::filesystem::path dir;
};

// Two sessions read one range as [2, 3] and [6]: one copy on the model's device, a view per session, and both graphs
// see the file's bytes. A different range gets its own copy.
void ExpectOneCopyViewedWithEachShape(SharedInitializerTestModel& model, const ScopedModelDir& model_dir) {
  auto table_options = OptionsFor(model);
  auto head_options = OptionsFor(model);
  model.AddSharedInitializers({model_dir.Range("table", {2, 3})}, *table_options, *model.p_device_);
  model.AddSharedInitializers({model_dir.Range("head", {6})}, *head_options, *model.p_device_);

  // One buffer (the entry of each descriptor) and a view per session, with that session's shape.
  ASSERT_EQ(model.shared_initializer_entries_.size(), 2u);
  EXPECT_EQ(model.shared_initializer_entries_[0], model.shared_initializer_entries_[1]);
  ASSERT_EQ(model.shared_initializer_views_.size(), 2u);
  EXPECT_EQ(model.shared_initializer_views_[0]->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(model.shared_initializer_views_[1]->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{6}));

  const std::vector<float> expected{2, 3, 4, 5, 6, 7};
  EXPECT_EQ(RunGraph(model, "rows.onnx", *table_options, {2, 3}), expected);
  EXPECT_EQ(RunGraph(model, "flat.onnx", *head_options, {6}), expected);

  auto other_options = OptionsFor(model);
  model.AddSharedInitializers({model_dir.Range("head", {6}, "4")}, *other_options, *model.p_device_);
  ASSERT_EQ(model.shared_initializer_entries_.size(), 3u);
  EXPECT_NE(model.shared_initializer_entries_[2], model.shared_initializer_entries_[0]);
  EXPECT_EQ(RunGraph(model, "flat.onnx", *other_options, {6}), (std::vector<float>{1, 2, 3, 4, 5, 6}));
}

TEST(SharedInitializerTests, CpuSessionsViewOneCopyOfAFileRangeWithTheirOwnShapes) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  ASSERT_EQ(model.p_device_->GetType(), Generators::DeviceType::CPU);
  ExpectOneCopyViewedWithEachShape(model, model_dir);
}

TEST(SharedInitializerTests, WebGpuSessionsViewOneCopyOfAFileRangeWithTheirOwnShapes) {
  if (!HasWebGpu()) {
    GTEST_SKIP() << "WebGPU is not available.";
  }
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor("WebGPU", model_dir.dir)};
  ASSERT_EQ(model.p_device_->GetType(), Generators::DeviceType::WEBGPU);
  ExpectOneCopyViewedWithEachShape(model, model_dir);
}

// A multimodal model whose embedding graph ("table" [2, 3]) and decoder graph ("head" [6]) name one range.
std::unique_ptr<Generators::Config> MultiModalConfigFor(const char* provider, const ScopedModelDir& model_dir) {
  auto config = ConfigFor(provider, model_dir.dir);
  config->model.decoder.filename = "flat.onnx";
  config->model.decoder.shared_initializers = {model_dir.Range("head", {6})};
  config->model.embedding.filename = "rows.onnx";
  config->model.embedding.shared_initializers = {model_dir.Range("table", {2, 3})};
  return config;
}

TEST(SharedInitializerTests, MultiModalEmbeddingSessionViewsTheDecodersCopy) {
  ScopedModelDir model_dir;
  Generators::MultiModalLanguageModel model{MultiModalConfigFor(nullptr, model_dir), Generators::GetOrtEnv(),
                                            /*vision=*/false, /*speech=*/false};
  EXPECT_EQ(model.vision_session_, nullptr);
  EXPECT_FALSE(model.session_options_->HasConfigEntry("hip_ep.decoder_id"));
  ASSERT_EQ(model.shared_initializer_entries_.size(), 2u);
  EXPECT_EQ(model.shared_initializer_entries_[0], model.shared_initializer_entries_[1]);
  const std::vector<float> expected{2, 3, 4, 5, 6, 7};
  EXPECT_EQ(RunSession(*model.embedding_session_, {2, 3}), expected);
  EXPECT_EQ(RunSession(*model.decoder_session_, {6}), expected);
}

// An embedding session with its own (CPU) session options holds the range in host memory, not the decoder's copy.
TEST(SharedInitializerTests, MultiModalCpuEmbeddingSessionBesideAWebGpuDecoderGetsAHostCopy) {
  if (!HasWebGpu()) {
    GTEST_SKIP() << "WebGPU is not available.";
  }
  ScopedModelDir model_dir;
  auto config = MultiModalConfigFor("WebGPU", model_dir);
  config->model.embedding.session_options = Generators::Config::SessionOptions{};
  Generators::MultiModalLanguageModel model{std::move(config), Generators::GetOrtEnv(), /*vision=*/false,
                                            /*speech=*/false};
  ASSERT_EQ(model.p_device_->GetType(), Generators::DeviceType::WEBGPU);
  ASSERT_NE(model.embedding_device_, nullptr);
  ASSERT_EQ(model.embedding_device_->GetType(), Generators::DeviceType::CPU);
  ASSERT_EQ(model.shared_initializer_entries_.size(), 2u);
  EXPECT_NE(model.shared_initializer_entries_[0], model.shared_initializer_entries_[1]);
  const std::vector<float> expected{2, 3, 4, 5, 6, 7};
  EXPECT_EQ(RunSession(*model.embedding_session_, {2, 3}), expected);
  EXPECT_EQ(RunSession(*model.decoder_session_, {6}), expected);
}

struct ScopedTempDir {
  explicit ScopedTempDir(const char* prefix)
      : dir{std::filesystem::temp_directory_path() /
            (std::string{prefix} + "_" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))} {
    std::filesystem::create_directories(dir);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  std::filesystem::path dir;
};

struct CountingDeviceBuffer final : Generators::DeviceBuffer {
  CountingDeviceBuffer(std::shared_ptr<Generators::DeviceBuffer> inner, size_t& copy_from_cpu_calls)
      : inner_{std::move(inner)}, copy_from_cpu_calls_{copy_from_cpu_calls} {
    p_device_ = inner_->p_device_;
    p_cpu_ = inner_->p_cpu_;
    size_in_bytes_ = inner_->size_in_bytes_;
  }

  const char* GetType() const override { return inner_->GetType(); }
  void AllocateCpu() override {
    inner_->AllocateCpu();
    p_cpu_ = inner_->p_cpu_;
  }
  void CopyDeviceToCpu() override {
    inner_->CopyDeviceToCpu();
    p_cpu_ = inner_->p_cpu_;
  }
  void CopyCpuToDevice() override { inner_->CopyCpuToDevice(); }
  void CopyFrom(size_t begin_dest, DeviceBuffer& source, size_t begin_source, size_t size_in_bytes) override {
    inner_->CopyFrom(begin_dest, source, begin_source, size_in_bytes);
  }
  void Zero() override { inner_->Zero(); }
  void CopyFromCpu(const void* source, size_t size_in_bytes) override {
    ++copy_from_cpu_calls_;
    inner_->CopyFromCpu(source, size_in_bytes);
    p_cpu_ = inner_->p_cpu_;
  }

 private:
  std::shared_ptr<Generators::DeviceBuffer> inner_;
  size_t& copy_from_cpu_calls_;
};

struct FakeDevice final : Generators::DeviceInterface {
  explicit FakeDevice(Generators::DeviceType type)
      : type_{type}, cpu_{*Generators::GetDeviceInterface(Generators::DeviceType::CPU)} {}

  Generators::DeviceType GetType() const override { return type_; }
  void InitOrt(const OrtApi&, Ort::Allocator&) override {}
  Ort::Allocator& GetAllocator() override { return cpu_.GetAllocator(); }
  std::unique_ptr<OrtMemoryInfo> GetMemoryInfo() const override {
    throw std::runtime_error("GetMemoryInfo should not be used");
  }
  std::string GetExecutionProviderName() const override { return "Fake"; }
  std::shared_ptr<Generators::DeviceBuffer> AllocateBase(size_t size) override {
    ++allocations;
    return std::make_shared<CountingDeviceBuffer>(cpu_.AllocateBase(size), copy_from_cpu_calls);
  }
  std::shared_ptr<Generators::DeviceBuffer> WrapMemoryBase(void* memory, size_t size) override {
    return cpu_.WrapMemoryBase(memory, size);
  }
  std::unique_ptr<Generators::Search> CreateGreedy(const Generators::GeneratorParams&) override { return nullptr; }
  std::unique_ptr<Generators::Search> CreateBeam(const Generators::GeneratorParams&) override { return nullptr; }
  void Synchronize() override {}
  std::unique_ptr<Generators::KeyValueCache> CreateKeyValueCache(Generators::State&) override { return nullptr; }

  size_t allocations{0};
  size_t copy_from_cpu_calls{0};

 private:
  Generators::DeviceType type_;
  Generators::DeviceInterface& cpu_;
};

template <typename Fn>
std::string CaptureError(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

TEST(SharedInitializerTests, EmbeddingAcceptsSharedInitializers) {
  ScopedTempDir temp{"ortgenai_embedding_shared_initializers_config"};
  std::ofstream(temp.dir / "genai_config.json")
      << R"({"model": {"type": "phi3v", "vocab_size": 16, "context_length": 32,
             "decoder": {"filename": "decoder.onnx"},
             "embedding": {"filename": "embedding.onnx", "shared_initializers": [
               {"name": "table", "data_file": "decoder.onnx.data", "offset": "64", "length": "1024",
                "data_type": 2, "shape": [16, 64]}]}},
           "search": {}})";
  const Generators::Config config{FsPathFromStd(temp.dir), {}};
  ASSERT_EQ(config.model.embedding.shared_initializers.size(), 1u);
  const auto& table = config.model.embedding.shared_initializers[0];
  EXPECT_EQ(table.name, "table");
  EXPECT_EQ(table.offset, "64");
  EXPECT_EQ(table.length, "1024");
  EXPECT_EQ(table.data_type, 2);
  EXPECT_EQ(table.shape, (std::vector<int64_t>{16, 64}));
}

TEST(SharedInitializerTests, RejectsPathTraversalInDataFile) {
  {
    ScopedTempDir temp{"ortgenai_shinit_traversal_decoder"};
    std::ofstream(temp.dir / "genai_config.json")
        << R"({"model": {"type": "gpt2", "vocab_size": 16, "context_length": 32,
               "decoder": {"filename": "decoder.onnx", "shared_initializers": [
                 {"name": "head", "data_file": "../secret.bin", "offset": "0", "length": "16",
                  "data_type": 1, "shape": [4]}]}},
             "search": {}})";
    const std::string err = CaptureError([&] { Generators::Config{FsPathFromStd(temp.dir), {}}; });
    EXPECT_NE(err.find("path traversal"), std::string::npos) << err;
  }
  {
    ScopedTempDir temp{"ortgenai_shinit_traversal_embedding"};
    std::ofstream(temp.dir / "genai_config.json")
        << R"({"model": {"type": "phi3v", "vocab_size": 16, "context_length": 32,
               "decoder": {"filename": "decoder.onnx"},
               "embedding": {"filename": "embedding.onnx", "shared_initializers": [
                 {"name": "table", "data_file": "../secret.bin", "offset": "0", "length": "16",
                  "data_type": 1, "shape": [4]}]}},
             "search": {}})";
    const std::string err = CaptureError([&] { Generators::Config{FsPathFromStd(temp.dir), {}}; });
    EXPECT_NE(err.find("path traversal"), std::string::npos) << err;
  }
  {
    ScopedTempDir temp{"ortgenai_shinit_traversal_overlay"};
    std::ofstream(temp.dir / "genai_config.json")
        << R"({"model": {"type": "phi3v", "vocab_size": 16, "context_length": 32,
               "decoder": {"filename": "decoder.onnx"},
               "embedding": {"filename": "embedding.onnx"}},
             "search": {}})";
    Generators::Config config{FsPathFromStd(temp.dir), {}};
    const std::string decoder_err = CaptureError([&] {
      Generators::OverlayConfig(
          config,
          R"({"model":{"decoder":{"shared_initializers":[{"name":"head","data_file":"../secret.bin",)"
          R"("offset":"0","length":"16","data_type":1,"shape":[4]}]}}})");
    });
    EXPECT_NE(decoder_err.find("path traversal"), std::string::npos) << decoder_err;

    const std::string embedding_err = CaptureError([&] {
      Generators::OverlayConfig(
          config,
          R"({"model":{"embedding":{"shared_initializers":[{"name":"table","data_file":"../secret.bin",)"
          R"("offset":"0","length":"16","data_type":1,"shape":[4]}]}}})");
    });
    EXPECT_NE(embedding_err.find("path traversal"), std::string::npos) << embedding_err;
  }
  {
    ScopedModelDir model_dir;
    SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
    auto options = OptionsFor(model);
    auto bad = model_dir.Range("head", {6});
    bad.data_file = "../secret.bin";
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({bad}, *options, *model.p_device_); });
    EXPECT_NE(err.find("path traversal"), std::string::npos) << err;
  }
}

TEST(SharedInitializerTests, RejectsNonDecimalOffsetAndLength) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);

  for (const char* bad_offset : {"0x10", "-4", "+4", " 4", "4 ", "8abc"}) {
    auto desc = model_dir.Range("head", {6}, bad_offset);
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({desc}, *options, *model.p_device_); });
    EXPECT_NE(err.find("base-10"), std::string::npos) << "offset=" << bad_offset << " err=" << err;
  }
  for (const char* bad_length : {"0x18", "-24", "+24", " 24", "24 ", "24bytes"}) {
    auto desc = model_dir.Range("head", {6}, "8");
    desc.length = bad_length;
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({desc}, *options, *model.p_device_); });
    EXPECT_NE(err.find("base-10"), std::string::npos) << "length=" << bad_length << " err=" << err;
  }
}

TEST(SharedInitializerTests, RejectsOutOfRangeOffsetOrLengthBeforeAllocating) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);

  // weights.bin is 32 bytes (8 floats).
  {
    auto desc = model_dir.Range("head", {6}, "64");
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({desc}, *options, *model.p_device_); });
    EXPECT_NE(err.find("exceeds file size"), std::string::npos) << err;
  }
  {
    auto desc = model_dir.Range("head", {6}, "16");  // 16 + 24 = 40 > 32
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({desc}, *options, *model.p_device_); });
    EXPECT_NE(err.find("exceeds file size"), std::string::npos) << err;
  }
  {
    // 1 TiB length (2^38 floats) must fail file-size validation before attempting vector allocation.
    auto desc = model_dir.Range("head", {int64_t{1} << 38}, "0");
    desc.length = "1099511627776";
    const std::string err =
        CaptureError([&] { model.AddSharedInitializers({desc}, *options, *model.p_device_); });
    EXPECT_NE(err.find("exceeds file size"), std::string::npos) << err;
  }
}

TEST(SharedInitializerTests, RejectsDmlBeforeAllocating) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);
  FakeDevice fake_dml{Generators::DeviceType::DML};

  // Empty list is a no-op even on DML.
  EXPECT_NO_THROW(model.AddSharedInitializers({}, *options, fake_dml));
  EXPECT_EQ(fake_dml.allocations, 0u);

  const std::string err = CaptureError(
      [&] { model.AddSharedInitializers({model_dir.Range("head", {6})}, *options, fake_dml); });
  EXPECT_NE(err.find("DML"), std::string::npos) << err;
  EXPECT_EQ(fake_dml.allocations, 0u);
}

TEST(SharedInitializerTests, OpenVinoUsesCpuMemoryInfoWithoutCallingGetMemoryInfo) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);
  FakeDevice fake_openvino{Generators::DeviceType::OpenVINO};

  ASSERT_NO_THROW(model.AddSharedInitializers({model_dir.Range("head", {6})}, *options, fake_openvino));
  EXPECT_EQ(RunGraph(model, "flat.onnx", *options, {6}), (std::vector<float>{2, 3, 4, 5, 6, 7}));
}

TEST(SharedInitializerTests, CpuEmbeddingRejectsSharedInitializers) {
  ScopedModelDir model_dir;
  auto config = ConfigFor(nullptr, model_dir.dir);
  config->model.embedding.filename = "rows.onnx";
  config->model.embedding.shared_initializers = {model_dir.Range("table", {2, 3})};
  SharedInitializerTestModel model{std::move(config)};

  const std::string err = CaptureError([&] { Generators::CpuEmbedding{model, Generators::GetOrtEnv()}; });
  EXPECT_NE(err.find("shared_initializers"), std::string::npos) << err;
}

TEST(SharedInitializerTests, RejectsShapeAndDataTypeErrorsBeforeReadingOrAllocating) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);
  FakeDevice fake_cpu{Generators::DeviceType::CPU};

  // Point at a missing file as well as weights.bin to verify validation fails before file I/O or device allocation.
  const auto expect_rejected = [&](Generators::Config::Model::SharedInitializer desc, std::string_view substr) {
    for (const char* file : {"weights.bin", "missing.bin"}) {
      desc.data_file = file;
      const std::string err = CaptureError([&] { model.AddSharedInitializers({desc}, *options, fake_cpu); });
      EXPECT_NE(err.find(substr), std::string::npos) << "file=" << file << " err=" << err;
      EXPECT_EQ(fake_cpu.allocations, 0u);
      EXPECT_EQ(fake_cpu.copy_from_cpu_calls, 0u);
    }
  };

  // Silent truncation: required_bytes (16) < length (24).
  expect_rejected(model_dir.Range("head", {4}), "Byte size mismatch");
  // Undersized buffer: required_bytes (32) > length (24).
  expect_rejected(model_dir.Range("head", {8}), "Byte size mismatch");
  // Zero-element shape with non-zero length, and non-zero shape with zero length.
  {
    auto desc = model_dir.Range("head", {0});
    desc.length = "4";
    expect_rejected(desc, "Byte size mismatch");
  }
  {
    auto desc = model_dir.Range("head", {1});
    desc.length = "0";
    expect_rejected(desc, "Byte size mismatch");
  }
  // Negative dimensions (including after a zero dimension).
  expect_rejected(model_dir.Range("head", {-6}), "Negative dimension");
  expect_rejected(model_dir.Range("head", {2, -3}), "Negative dimension");
  expect_rejected(model_dir.Range("head", {0, -1}), "Negative dimension");
  // Overflowing shape product and overflowing byte size.
  expect_rejected(model_dir.Range("head", {std::numeric_limits<int64_t>::max(), 2}), "Byte size overflow");
  expect_rejected(model_dir.Range("head", {int64_t{1} << 62}), "Byte size overflow");
  // Unsupported or out-of-range data types.
  for (int bad_type : {static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING), 999, -1}) {
    auto desc = model_dir.Range("head", {6});
    desc.data_type = bad_type;
    expect_rejected(desc, "Unsupported ONNX tensor element data type");
  }
}

TEST(SharedInitializerTests, RejectsComplexDataTypesBeforeReadingOrAllocating) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);
  FakeDevice fake_cpu{Generators::DeviceType::CPU};

  // Shapes whose byte sizes would match length if complex types were accepted (3 * 8 = 24, 1 * 16 = 16),
  // verifying ORT-unsupported complex dtypes fail in validation before file I/O or device allocation.
  const Generators::Config::Model::SharedInitializer cases[] = {
      {"c64", "weights.bin", "8", "24", ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64, {3}},
      {"c128", "weights.bin", "8", "16", ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128, {1}},
  };
  for (auto desc : cases) {
    for (const char* file : {"weights.bin", "missing.bin"}) {
      desc.data_file = file;
      const std::string err = CaptureError([&] { model.AddSharedInitializers({desc}, *options, fake_cpu); });
      EXPECT_NE(err.find("Unsupported ONNX tensor element data type"), std::string::npos)
          << "name=" << desc.name << " file=" << file << " err=" << err;
      EXPECT_EQ(fake_cpu.allocations, 0u);
      EXPECT_EQ(fake_cpu.copy_from_cpu_calls, 0u);
    }
  }
}

TEST(SharedInitializerTests, PackedSubByteDataTypesValidateCeilByteSize) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options = OptionsFor(model);
  FakeDevice fake_cpu{Generators::DeviceType::CPU};

  // Even (6 uint4 -> 3 bytes) and odd (5 int4 -> ceil(5/2) = 3 bytes) element counts.
  struct Case {
    const char* name;
    ONNXTensorElementDataType dtype;
    std::vector<int64_t> shape;
    const char* exact_length;
    const char* short_length;
    const char* long_length;
  };
  const Case cases[] = {
      {"u4_even", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4, {6}, "3", "2", "4"},
      {"i4_odd", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4, {5}, "3", "2", "4"},
  };

  size_t expected_allocs = 0;
  for (const auto& c : cases) {
    for (const char* bad_len : {c.short_length, c.long_length}) {
      Generators::Config::Model::SharedInitializer bad{c.name, "weights.bin", "0", bad_len, c.dtype, c.shape};
      const std::string err = CaptureError([&] { model.AddSharedInitializers({bad}, *options, fake_cpu); });
      EXPECT_NE(err.find("Byte size mismatch"), std::string::npos) << c.name << " len=" << bad_len << " err=" << err;
      EXPECT_EQ(fake_cpu.allocations, expected_allocs);
    }

    Generators::Config::Model::SharedInitializer good{c.name, "weights.bin", "0", c.exact_length, c.dtype, c.shape};
    ASSERT_NO_THROW(model.AddSharedInitializers({good}, *options, fake_cpu));
    ++expected_allocs;
    EXPECT_EQ(fake_cpu.allocations, expected_allocs);
    auto info = model.shared_initializer_views_.back()->GetTensorTypeAndShapeInfo();
    EXPECT_EQ(info->GetElementType(), c.dtype);
    EXPECT_EQ(info->GetShape(), c.shape);
  }
}

TEST(SharedInitializerTests, ZeroLengthSharedInitializerSkipsCopyFromCpuWithoutUb) {
  ScopedModelDir model_dir;
  SharedInitializerTestModel model{ConfigFor(nullptr, model_dir.dir)};
  auto options_a = OptionsFor(model);
  auto options_b = OptionsFor(model);
  FakeDevice fake_cpu{Generators::DeviceType::CPU};

  Generators::Config::Model::SharedInitializer empty_1d{
      "empty_a", "weights.bin", "8", "0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {0}};
  Generators::Config::Model::SharedInitializer empty_2d{
      "empty_b", "weights.bin", "8", "0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {2, 0}};

  ASSERT_NO_THROW(model.AddSharedInitializers({empty_1d}, *options_a, fake_cpu));
  ASSERT_NO_THROW(model.AddSharedInitializers({empty_2d}, *options_b, fake_cpu));
  EXPECT_EQ(fake_cpu.allocations, 1u);
  EXPECT_EQ(fake_cpu.copy_from_cpu_calls, 0u);
  ASSERT_EQ(model.shared_initializer_entries_.size(), 2u);
  EXPECT_EQ(model.shared_initializer_entries_[0], model.shared_initializer_entries_[1]);
  ASSERT_EQ(model.shared_initializer_views_.size(), 2u);
  EXPECT_EQ(model.shared_initializer_views_[0]->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{0}));
  EXPECT_EQ(model.shared_initializer_views_[1]->GetTensorTypeAndShapeInfo()->GetShape(), (std::vector<int64_t>{2, 0}));

  // Out-of-bounds offset with length == 0 still fails file-size validation.
  Generators::Config::Model::SharedInitializer oob_empty{
      "empty_oob", "weights.bin", "64", "0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {0}};
  const std::string err = CaptureError([&] { model.AddSharedInitializers({oob_empty}, *options_a, fake_cpu); });
  EXPECT_NE(err.find("exceeds file size"), std::string::npos) << err;
}

}  // namespace
