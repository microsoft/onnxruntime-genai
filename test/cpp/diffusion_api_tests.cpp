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

std::unique_ptr<OgaImageGenerationOptions> Request(uint64_t seed) {
  auto options = OgaImageGenerationOptions::Create("A stone bridge at dawn");
  options->SetSize(256, 256);
  options->SetSteps(2);
  options->SetSeed(seed);
  return options;
}

std::vector<uint8_t> Pixels(const OgaGeneratedImage& image) {
  size_t count{};
  const auto* pixels = image.GetPixels(&count);
  return {pixels, pixels + count};
}

void ExpectEquivalent(const OgaGeneratedImage& actual, const OgaGeneratedImage& expected, bool mixed_fp16) {
  size_t count{}, expected_count{};
  const auto* a = actual.GetPixels(&count);
  const auto* b = expected.GetPixels(&expected_count);
  ASSERT_EQ(count, expected_count);
  if (!mixed_fp16) {
    EXPECT_EQ(Pixels(actual), Pixels(expected));
    return;
  }
  double absolute_error = 0;
  double squared_error = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto error = std::abs(static_cast<int>(a[i]) - b[i]);
    absolute_error += error;
    squared_error += error * error;
  }
  EXPECT_LE(absolute_error / count, 2.5);
  EXPECT_LE(squared_error / count, 255.0 * 255.0 / std::pow(10.0, 3.6));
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
    std::unique_ptr<OgaResult> error{
        OgaDiffuserGenerate(&progress.diffuser, &progress.options, nullptr, nullptr, nullptr, &status, &other)};
    EXPECT_EQ(error, nullptr);
    EXPECT_EQ(status, OgaImageStatus_Busy);
    EXPECT_EQ(other, nullptr);
    return !progress.cancel;
  }
};

TEST(DiffusionApiTests, RequiresAValidModelHandle) {
  OgaDiffuser* diffuser{};
  EXPECT_THROW(OgaCheckResult(OgaCreateDiffuser(nullptr, &diffuser)), std::runtime_error);
  EXPECT_EQ(diffuser, nullptr);
}

TEST(DiffusionApiTests, ClearingKleinReferenceRestoresTextOnlyGeneration) {
  const auto* package = std::getenv("ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE");
  if (!package || !*package)
    GTEST_SKIP() << "Set ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE and register the standalone CUDA plugin.";

  const auto model = OgaModel::Create(*OgaConfig::Create(package));
  const auto diffuser = OgaDiffuser::Create(*model);
  constexpr auto prompt = "Turn the image blue";
  constexpr int32_t width = 320, height = 256;
  constexpr size_t row_stride = width * 3;
  const std::vector<uint8_t> reference(row_stride * height, 128);
  auto options = OgaImageGenerationOptions::Create(prompt);
  options->SetSize(0, height);
  options->SetSeed(0);
  options->SetReferenceImage(reference.data(), reference.size(), width, height, row_stride);
  const auto edited = diffuser->Generate(*options);
  ASSERT_EQ(edited->GetWidth(), width);
  ASSERT_EQ(edited->GetHeight(), height);

  options->SetReferenceImage(nullptr, 0, 0, 0, 0);
  const auto cleared = diffuser->Generate(*options);
  const auto fresh = OgaImageGenerationOptions::Create(prompt);
  fresh->SetSize(0, height);
  fresh->SetSeed(0);
  const auto text_only = diffuser->Generate(*fresh);
  ASSERT_NE(text_only->GetWidth(), edited->GetWidth());
  ASSERT_EQ(cleared->GetWidth(), text_only->GetWidth());
  ASSERT_EQ(cleared->GetHeight(), text_only->GetHeight());
  EXPECT_EQ(cleared->GetSeed(), text_only->GetSeed());
  EXPECT_TRUE(Pixels(*cleared) == Pixels(*text_only)) << "Clearing the reference changed the same-seed text output.";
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
  b->SetNegativePrompt("fog");
  const auto serial_a = first->Generate(*a);
  const auto serial_b = second->Generate(*b);
  ASSERT_NE(Pixels(*serial_a), Pixels(*serial_b));
  auto future = std::async(std::launch::async, [&] { return second->Generate(*b); });
  a->SetPreviewInterval(1);
  Progress progress{*first, *b, {}, 0, true};
  EXPECT_THROW(first->Generate(*a, &Progress::Receive, nullptr, &progress), OgaImageStatusError);
  EXPECT_EQ(progress.completed, 1);
  ExpectEquivalent(*future.get(), *serial_b, mixed_fp16);

  progress.cancel = false;
  progress.completed = 0;
  const auto with_previews = first->Generate(*a, &Progress::Receive, nullptr, &progress);
  EXPECT_EQ(progress.completed, 3);
  EXPECT_EQ(with_previews->GetSeed(), 0u);
  ExpectEquivalent(*with_previews, *serial_a, mixed_fp16);
  auto checked = std::async(std::launch::async, [&] { return second->Check(*with_previews); });
  EXPECT_EQ(first->Check(*with_previews), checked.get());
  first.reset();
  second.reset();
  ASSERT_TRUE(progress.preview);
  size_t preview_bytes{};
  EXPECT_NE(progress.preview->GetPixels(&preview_bytes), nullptr);
  EXPECT_EQ(preview_bytes, 256u * 256u * 3u);
}

INSTANTIATE_TEST_SUITE_P(Cuda, Sd15ApiTest, testing::Bool());

}  // namespace
