// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <fstream>
#include <iterator>

#include <gtest/gtest.h>

#include "diffusion/diffusion_model.h"
#include "generator/generators.h"
#include "models/env_utils.h"

namespace {

using namespace Generators::Diffusion;

struct TestCase {
  int width;
  const char* prompt;
};

constexpr TestCase kCases[]{
    {256, "Sunlight on a stone bridge, soft morning fog."},
    {320,
     "A small red rowboat moored beside a weathered wooden pier at dawn. The lake is still, with fog resting "
     "close to the water. Three pine trees frame the left edge, and low mountains on the far shore catch the "
     "first amber sunlight. Use a horizontal composition with the boat in the lower right and restrained colors."},
};

template <typename T>
std::vector<T> ReadFixture(const fs::path& path, size_t count) {
  auto file = path.open(std::ios::binary);
  std::vector<T> output(count);
  if (!file.read(reinterpret_cast<char*>(output.data()), static_cast<std::streamsize>(count * sizeof(T))) ||
      file.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("Invalid Klein reference fixture: " + path.string());
  return output;
}

TEST(DiffusionImageTests, KleinCudaMatchesPinnedReference) {
  const auto package = Generators::GetEnv("ORTGENAI_TEST_KLEIN_CUDA_PACKAGE");
  const auto references = Generators::GetEnv("ORTGENAI_TEST_KLEIN_REFERENCES");
  if (package.empty() || references.empty()) {
    bool required = false;
    Generators::GetEnv("ORTGENAI_REQUIRE_KLEIN_CUDA", required);
    ASSERT_FALSE(required) << "Set ORTGENAI_TEST_KLEIN_CUDA_PACKAGE and ORTGENAI_TEST_KLEIN_REFERENCES.";
    GTEST_SKIP() << "Set ORTGENAI_TEST_KLEIN_CUDA_PACKAGE and ORTGENAI_TEST_KLEIN_REFERENCES.";
  }

  auto model = Generators::CreateModel(Generators::GetOrtEnv(), package.c_str());
  const auto& klein = dynamic_cast<const DiffusionModel&>(*model);
  for (auto [width, prompt] : kCases) {
    SCOPED_TRACE(width);
    constexpr int height = 256;
    const auto name = "klein-" + std::to_string(width) + "x256";
    const auto dir = fs::path{references};
    const auto latent = ReadFixture<float>(dir / (name + ".latents"), (width / 16) * (height / 16) * 128);
    const auto expected = ReadFixture<uint8_t>(dir / (name + ".rgb"), width * height * 3);
    const ImageRequest request{prompt, "", width, height, 0, std::nullopt, 42};
    int evaluations = 0;
    ImageCallbacks callbacks;
    callbacks.preview_interval = 2;
    callbacks.progress = [&](int completed, int total, ImageResult* preview) {
      EXPECT_EQ(completed, ++evaluations);
      EXPECT_EQ(total, 4);
      EXPECT_EQ(preview != nullptr, completed == 2);
      if (preview)
        EXPECT_EQ(preview->rgb.size(), expected.size());
      return true;
    };
    const auto image = klein.CreateDiffusionState(request, callbacks, latent)->Run();
    ASSERT_EQ(image.rgb.size(), expected.size());
    EXPECT_EQ(image.width, width);
    EXPECT_EQ(image.height, height);
    EXPECT_EQ(image.seed, 42U);
    EXPECT_EQ(evaluations, 4);
    EXPECT_EQ(klein.Check(image), std::nullopt);
    size_t sum = 0;
    size_t within_tolerance = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto error = std::abs(static_cast<int>(image.rgb[i]) - expected[i]);
      sum += error;
      within_tolerance += error <= 35;
    }
    EXPECT_LE(static_cast<double>(sum) / expected.size(), 3.5);
    EXPECT_GE(static_cast<double>(within_tolerance) / expected.size(), 0.99);
  }
  ImageRequest invalid{"test", "", 256, 256, 5, std::nullopt, 42};
  EXPECT_THROW(klein.CreateDiffusionState(invalid, {}), std::invalid_argument);
  invalid.steps = 0;
  ImageCallbacks cancelled;
  cancelled.is_cancelled = [] { return true; };
  EXPECT_THROW(klein.CreateDiffusionState(invalid, cancelled)->Run(), Cancelled);
}

}  // namespace
