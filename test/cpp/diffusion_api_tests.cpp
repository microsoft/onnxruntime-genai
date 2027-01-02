// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_genai.h"

#include <cmath>
#include <cstdlib>
#include <future>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

namespace {

OgaImageGenerationOptions Request(uint64_t seed) {
  OgaImageGenerationOptions options{};
  options.struct_size = sizeof(options);
  options.prompt = "A stone bridge at dawn";
  options.width = options.height = 256;
  options.steps = 2;
  options.has_seed = true;
  options.seed = seed;
  return options;
}

std::vector<uint8_t> Pixels(const OgaGeneratedImage& image) {
  const auto view = image.GetView();
  return {view.pixels, view.pixels + view.byte_count};
}

void ExpectEquivalent(const OgaGeneratedImage& actual, const OgaGeneratedImage& expected, bool mixed_fp16) {
  const auto a = actual.GetView();
  const auto b = expected.GetView();
  ASSERT_EQ(a.byte_count, b.byte_count);
  if (!mixed_fp16) {
    EXPECT_EQ(Pixels(actual), Pixels(expected));
    return;
  }
  double absolute_error = 0;
  double squared_error = 0;
  for (size_t i = 0; i < a.byte_count; ++i) {
    const auto error = std::abs(static_cast<int>(a.pixels[i]) - b.pixels[i]);
    absolute_error += error;
    squared_error += error * error;
  }
  EXPECT_LE(absolute_error / a.byte_count, 2.5);
  EXPECT_LE(squared_error / a.byte_count, 255.0 * 255.0 / std::pow(10.0, 3.6));
}

struct Progress {
  OgaDiffuser& diffuser;
  const OgaImageGenerationOptions& options;
  std::unique_ptr<OgaGeneratedImage> preview;
  int completed{};
  bool cancel{};

  static bool OGA_API_CALL Receive(void* context, int32_t completed, int32_t total, OgaGeneratedImage* preview) {
    auto& progress = *static_cast<Progress*>(context);
    std::unique_ptr<OgaGeneratedImage> owned{preview};
    EXPECT_EQ(completed, ++progress.completed);
    EXPECT_EQ(total, 3);  // PNDM evaluates its startup timestep twice.
    if (owned && !progress.preview)
      progress.preview = std::move(owned);
    OgaGeneratedImage* other{};
    OgaImageStatus status{};
    auto options = progress.options;
    options.preview_interval = 0;
    std::unique_ptr<OgaResult> error{
        OgaDiffuserGenerate(&progress.diffuser, &options, nullptr, nullptr, nullptr, &status, &other)};
    EXPECT_EQ(error, nullptr);
    EXPECT_EQ(status, OgaImageStatus_Busy);
    EXPECT_EQ(other, nullptr);
    return !progress.cancel;
  }
};

bool OGA_API_CALL CancelImmediately(void*) { return true; }

TEST(DiffusionApiTests, RequiresAValidModelHandle) {
  OgaDiffuser* diffuser{};
  EXPECT_THROW(OgaCheckResult(OgaCreateDiffuser(nullptr, &diffuser)), std::runtime_error);
  EXPECT_EQ(diffuser, nullptr);
}

TEST(DiffusionApiTests, TextOnlyKleinKeepsTheV1OptionsPrefix) {
  const auto* package = std::getenv("ORTGENAI_TEST_KLEIN_TEXT_ONLY_CUDA_PACKAGE");
  if (!package || !*package) {
    const auto* required = std::getenv("ORTGENAI_REQUIRE_KLEIN_CUDA");
    ASSERT_FALSE(required && std::string_view{required} == "1")
        << "Set ORTGENAI_TEST_KLEIN_TEXT_ONLY_CUDA_PACKAGE to a text-only Klein package.";
    GTEST_SKIP() << "Set ORTGENAI_TEST_KLEIN_TEXT_ONLY_CUDA_PACKAGE to a text-only Klein package.";
  }
  auto model = OgaModel::Create(*OgaConfig::Create(package));
  auto diffuser = OgaDiffuser::Create(*model);
  auto options = Request(0);
  options.steps = 0;
  std::vector<uint8_t> pixels(256 * 256 * 3);
  const OgaRgbImageInput input{pixels.data(), pixels.size(), 256, 256, 256 * 3};
  options.reference_image = &input;
  OgaGeneratedImage* image{};
  OgaImageStatus status{};
  std::unique_ptr<OgaResult> error{OgaDiffuserGenerate(
      diffuser.get(), &options, nullptr, nullptr, nullptr, &status, &image)};
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(image, nullptr);
  options.struct_size = offsetof(OgaImageGenerationOptions, reference_image);
  OgaCheckResult(OgaDiffuserGenerate(diffuser.get(), &options, nullptr, CancelImmediately, nullptr, &status, &image));
  EXPECT_EQ(status, OgaImageStatus_Cancelled);
  EXPECT_EQ(image, nullptr);
}

class Sd15ApiTest : public testing::TestWithParam<bool> {};

TEST_P(Sd15ApiTest, SharedModelRequestsAndPreviewAreIsolated) {
  const auto mixed_fp16 = GetParam();
  const char* package_var = mixed_fp16 ? "ORTGENAI_TEST_SD15_FP16_PACKAGE" : "ORTGENAI_TEST_SD15_CUDA_PACKAGE";
  const char* package = std::getenv(package_var);
  if (!package)
    GTEST_SKIP() << "Set " << package_var << " and register the standalone CUDA plugin.";
  auto config = OgaConfig::Create(package);
  auto model = OgaModel::Create(*config);
  auto first = OgaDiffuser::Create(*model);
  auto second = OgaDiffuser::Create(*model);
  model.reset();

  auto a = Request(0);
  auto b = Request(17);
  b.negative_prompt = "fog";
  const auto serial_a = first->Generate(a);
  const auto serial_b = second->Generate(b);
  ASSERT_NE(Pixels(*serial_a), Pixels(*serial_b));
  auto future = std::async(std::launch::async, [&] { return second->Generate(b); });
  a.preview_interval = 1;
  Progress progress{*first, a, {}, 0, true};
  EXPECT_THROW(first->Generate(a, &Progress::Receive, nullptr, &progress), OgaImageStatusError);
  EXPECT_EQ(progress.completed, 1);
  ExpectEquivalent(*future.get(), *serial_b, mixed_fp16);

  progress.cancel = false;
  progress.completed = 0;
  const auto with_previews = first->Generate(a, &Progress::Receive, nullptr, &progress);
  EXPECT_EQ(progress.completed, 3);
  EXPECT_EQ(with_previews->GetView().seed, 0u);
  ExpectEquivalent(*with_previews, *serial_a, mixed_fp16);
  auto checked = std::async(std::launch::async, [&] { return second->Check(*with_previews); });
  EXPECT_EQ(first->Check(*with_previews), checked.get());
  first.reset();
  second.reset();
  ASSERT_TRUE(progress.preview);
  EXPECT_EQ(progress.preview->GetView().byte_count, 256u * 256u * 3u);
}

INSTANTIATE_TEST_SUITE_P(Cuda, Sd15ApiTest, testing::Bool());

}  // namespace
