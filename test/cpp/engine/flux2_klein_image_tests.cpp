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
  int height;
  const char* prompt;
};

constexpr TestCase kCases[]{
    {256, 256, "Sunlight on a stone bridge, soft morning fog."},
    {320, 256,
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
    throw std::runtime_error("Invalid FLUX.2 reference fixture: " + path.string());
  return output;
}

void MatchFlux2Reference(bool dev) {
  const auto package_var = dev ? "ORTGENAI_TEST_DEV_CUDA_PACKAGE" : "ORTGENAI_TEST_KLEIN_CUDA_PACKAGE";
  const auto references_var = dev ? "ORTGENAI_TEST_DEV_REFERENCES" : "ORTGENAI_TEST_KLEIN_REFERENCES";
  const auto package = Generators::GetEnv(package_var);
  const auto references = Generators::GetEnv(references_var);
  if (package.empty() || references.empty()) {
    bool required = false;
    Generators::GetEnv(dev ? "ORTGENAI_REQUIRE_DEV_CUDA" : "ORTGENAI_REQUIRE_KLEIN_CUDA", required);
    ASSERT_FALSE(required) << "Set " << package_var << " and " << references_var;
    GTEST_SKIP() << "Set " << package_var << " and " << references_var;
  }

  auto model = Generators::CreateModel(Generators::GetOrtEnv(), package.c_str());
  const auto& flux2 = dynamic_cast<const DiffusionModel&>(*model);
  std::vector<TestCase> cases{std::begin(kCases), std::end(kCases)};
  if (dev)
    cases.push_back({1024, 1024, "A stone bridge at dawn"});
  for (auto [width, height, prompt] : cases) {
    const auto name = (dev ? "dev-" : "klein-") + std::to_string(width) + "x" + std::to_string(height);
    SCOPED_TRACE(name);
    const auto dir = fs::path{references};
    const auto latent = ReadFixture<float>(dir / (name + ".latents"), (width / 16) * (height / 16) * 128);
    const auto expected = ReadFixture<uint8_t>(dir / (name + ".rgb"), width * height * 3);
    const bool explicit_dev = dev && width == 320;
    const int steps = dev ? (explicit_dev ? 28 : 50) : 4;
    const ImageRequest request{prompt, "", width, height, explicit_dev ? steps : 0,
                               explicit_dev ? std::optional{3.0f} : std::nullopt, 42};
    int evaluations = 0;
    ImageCallbacks callbacks;
    callbacks.preview_interval = steps / 2;
    callbacks.progress = [&](int completed, int total, ImageResult* preview) {
      EXPECT_EQ(completed, ++evaluations);
      EXPECT_EQ(total, steps);
      EXPECT_EQ(preview != nullptr, completed == steps / 2);
      if (preview)
        EXPECT_EQ(preview->rgb.size(), expected.size());
      return true;
    };
    const auto image = flux2.CreateDiffusionState(request, callbacks, latent)->Run();
    ASSERT_EQ(image.rgb.size(), expected.size());
    EXPECT_EQ(image.width, width);
    EXPECT_EQ(image.height, height);
    EXPECT_EQ(image.seed, 42U);
    EXPECT_EQ(evaluations, steps);
    EXPECT_EQ(flux2.Check(image), std::nullopt);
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
  ImageRequest invalid{"test", "", 256, 256, dev ? -1 : 5, std::nullopt, 42};
  EXPECT_THROW(flux2.CreateDiffusionState(invalid, {}), std::invalid_argument);
  invalid.steps = 0;
  if (dev) {
    // Adjacent FP32 values that scale to a finite BF16 value and infinity, respectively.
    auto guidance_boundary = invalid;
    guidance_boundary.guidance = 0x1.05p+118f;
    EXPECT_NO_THROW(flux2.CreateDiffusionState(guidance_boundary, {}));
    guidance_boundary.guidance = 0x1.050002p+118f;
    EXPECT_THROW(flux2.CreateDiffusionState(guidance_boundary, {}), std::invalid_argument);
  }
  ImageCallbacks cancelled;
  cancelled.is_cancelled = [] { return true; };
  EXPECT_THROW(flux2.CreateDiffusionState(invalid, cancelled)->Run(), Cancelled);
}

TEST(DiffusionImageTests, KleinCudaMatchesPinnedReference) { MatchFlux2Reference(false); }

TEST(DiffusionImageTests, DevCudaMatchesPinnedReference) { MatchFlux2Reference(true); }

}  // namespace
