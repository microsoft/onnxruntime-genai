// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>

#include <gtest/gtest.h>

#include "diffusion/diffusion_model.h"
#include "generator/generators.h"
#include "models/env_utils.h"
#include "models/session_options.h"
#include "models/utils.h"

namespace {

using namespace Generators::Diffusion;

struct TestCase {
  int width;
  int height;
  const char* prompt;
  int steps = 0;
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
    throw std::runtime_error("Invalid FLUX reference fixture: " + path.string());
  return output;
}

void ExpectRgbMatch(std::span<const uint8_t> actual, std::span<const uint8_t> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  size_t sum = 0;
  size_t within_tolerance = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto error = std::abs(static_cast<int>(actual[i]) - expected[i]);
    sum += error;
    within_tolerance += error <= 35;
  }
  EXPECT_LE(static_cast<double>(sum) / expected.size(), 3.5);
  EXPECT_GE(static_cast<double>(within_tolerance) / expected.size(), 0.99);
}

enum class Variant { Klein,
                     Dev,
                     Flux3 };

void MatchFluxReference(Variant variant) {
  const bool dev = variant == Variant::Dev;
  const bool flux3 = variant == Variant::Flux3;
  const auto package_var = flux3 ? "ORTGENAI_TEST_FLUX3_CUDA_PACKAGE"
                           : dev ? "ORTGENAI_TEST_DEV_CUDA_PACKAGE"
                                 : "ORTGENAI_TEST_KLEIN_CUDA_PACKAGE";
  const auto references_var = flux3 ? "ORTGENAI_TEST_FLUX3_REFERENCES"
                              : dev ? "ORTGENAI_TEST_DEV_REFERENCES"
                                    : "ORTGENAI_TEST_KLEIN_REFERENCES";
  const auto package = Generators::GetEnv(package_var);
  const auto references = Generators::GetEnv(references_var);
  if (package.empty() || references.empty()) {
    bool required = false;
    Generators::GetEnv(flux3 ? "ORTGENAI_REQUIRE_FLUX3_CUDA"
                       : dev ? "ORTGENAI_REQUIRE_DEV_CUDA"
                             : "ORTGENAI_REQUIRE_KLEIN_CUDA",
                       required);
    ASSERT_FALSE(required) << "Set " << package_var << " and " << references_var;
    GTEST_SKIP() << "Set " << package_var << " and " << references_var;
  }

  auto model = Generators::CreateModel(Generators::GetOrtEnv(), package.c_str());
  const auto& flux = dynamic_cast<const DiffusionModel&>(*model);
  std::vector<TestCase> cases{std::begin(kCases), std::end(kCases)};
  if (dev)
    cases.push_back({1024, 1024, "A stone bridge at dawn"});
  if (flux3) {
    const char* caption =
        "Sunlight on a stone bridge, with soft morning fog above the river and willows on both banks.";
    cases = {{256, 256, caption},
             {320, 256,
              "A small red rowboat moored beside a weathered wooden pier at dawn. The lake is still, with fog resting "
              "close to the water. Three pine trees frame the left edge, and low mountains on the far shore catch the "
              "first amber sunlight. Use a horizontal composition with the boat in the lower right and restrained "
              "colors. Include ripples under the pier, a pale blue sky, and a loose coil of wet rope on the dock in "
              "the foreground.",
              8},
             {1024, 1024, caption}};
  }
  for (auto [width, height, prompt, requested_steps] : cases) {
    const auto name = (flux3 ? "flux3-" : dev ? "dev-"
                                              : "klein-") +
                      std::to_string(width) + "x" + std::to_string(height);
    SCOPED_TRACE(name);
    const auto dir = fs::path{references};
    const auto image_width = static_cast<size_t>(width);
    const auto image_height = static_cast<size_t>(height);
    const auto latent = ReadFixture<float>(dir / (name + ".latents"), (image_width / 16) * (image_height / 16) * 128);
    const auto expected = ReadFixture<uint8_t>(dir / (name + ".rgb"), image_width * image_height * 3);
    const bool explicit_dev = dev && width == 320;
    const int steps = flux3 ? (requested_steps ? requested_steps : 16) : dev ? (explicit_dev ? 28 : 50)
                                                                             : 4;
    const ImageRequest request{prompt, "", width, height, explicit_dev ? steps : requested_steps,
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
    const auto image = flux.CreateDiffusionState(request, callbacks, latent)->Run();
    ASSERT_EQ(image.rgb.size(), expected.size());
    EXPECT_EQ(image.width, width);
    EXPECT_EQ(image.height, height);
    EXPECT_EQ(image.seed, 42U);
    EXPECT_EQ(evaluations, steps);
    EXPECT_EQ(flux.Check(image), std::nullopt);
    ExpectRgbMatch(image.rgb, expected);
  }
  ImageRequest invalid{"test", "", 256, 256, dev || flux3 ? -1 : 5, std::nullopt, 42};
  EXPECT_THROW(flux.CreateDiffusionState(invalid, {}), std::invalid_argument);
  invalid.steps = 0;
  if (dev) {
    // Adjacent FP32 values that scale to a finite BF16 value and infinity, respectively.
    auto guidance_boundary = invalid;
    guidance_boundary.guidance = 0x1.05p+118f;
    EXPECT_NO_THROW(flux.CreateDiffusionState(guidance_boundary, {}));
    guidance_boundary.guidance = 0x1.050002p+118f;
    EXPECT_THROW(flux.CreateDiffusionState(guidance_boundary, {}), std::invalid_argument);
  }
  ImageCallbacks cancelled;
  cancelled.is_cancelled = [] { return true; };
  EXPECT_THROW(flux.CreateDiffusionState(invalid, cancelled)->Run(), Cancelled);
}

TEST(DiffusionImageTests, KleinCudaMatchesPinnedReference) { MatchFluxReference(Variant::Klein); }

TEST(DiffusionImageTests, KleinCudaPluginExecutesEuler) {
  const auto path = Generators::GetEnv("ORTGENAI_TEST_KLEIN_CUDA_SMOKE_MODEL");
  if (path.empty())
    GTEST_SKIP() << "Set ORTGENAI_TEST_KLEIN_CUDA_SMOKE_MODEL to a Klein Euler graph.";
  auto devices = Generators::FindRegisteredEpDevices("CUDAExecutionProvider");
  ASSERT_FALSE(devices.empty());
  auto& env = Generators::GetOrtEnv();
  auto options = OrtSessionOptions::Create();
  options->AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  options->SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  options->AppendExecutionProvider_V2(env, {devices.front()}, {});
  auto session = OrtSession::Create(env, fs::path{path}.c_str(), options.get());
  auto& cpu = Ort::Allocator::GetWithDefaultOptions();
  const std::array<int64_t, 3> latent{1, 1, 128};
  const std::array<int64_t, 1> scalar{1};
  auto sample = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, latent);
  auto sigma = OrtValue::CreateTensor<Ort::BFloat16_t>(cpu, scalar);
  const auto bf16 = [](float x) { return Ort::BFloat16_t{Generators::Float32ToBFloat16RoundNearestEven(x)}; };
  std::fill_n(sample->GetTensorMutableData<Ort::BFloat16_t>(), 128, bf16(2.0f));
  *sigma->GetTensorMutableData<Ort::BFloat16_t>() = bf16(-0.5f);
  const char* inputs[]{"sample", "prediction", "sigma_delta"};
  const OrtValue* values[]{sample.get(), sample.get(), sigma.get()};
  const char* outputs[]{"next_sample"};
  auto result = session->Run(nullptr, inputs, values, std::size(inputs), outputs, std::size(outputs));
  const auto* next = result.front()->GetTensorData<Ort::BFloat16_t>();
  for (size_t i = 0; i < 128; ++i)
    EXPECT_EQ(Generators::ToFloat32(next[i]), 1.0f);
}

TEST(DiffusionImageTests, KleinEditCudaMatchesPinnedReference) {
  const auto package = Generators::GetEnv("ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE");
  const auto references = Generators::GetEnv("ORTGENAI_TEST_KLEIN_EDIT_REFERENCES");
  if (package.empty() || references.empty()) {
    bool required = false;
    Generators::GetEnv("ORTGENAI_REQUIRE_KLEIN_EDIT_CUDA", required);
    ASSERT_FALSE(required) << "Set ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE and ORTGENAI_TEST_KLEIN_EDIT_REFERENCES";
    GTEST_SKIP() << "Set ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE and ORTGENAI_TEST_KLEIN_EDIT_REFERENCES";
  }
  auto model = Generators::CreateModel(Generators::GetOrtEnv(), package.c_str());
  const auto& flux = dynamic_cast<const DiffusionModel&>(*model);
  const fs::path dir{references};
  const auto latent = ReadFixture<float>(dir / "klein-edit-256x320.latents", 16 * 20 * 128);
  const auto expected = ReadFixture<uint8_t>(dir / "klein-edit-256x320.rgb", 256 * 320 * 3);
  constexpr size_t row_bytes = 320 * 3;
  constexpr size_t stride = row_bytes + 17;
  const auto packed = ReadFixture<uint8_t>(dir / "klein-edit-256x320.reference", row_bytes * 256);
  std::vector<uint8_t> padded(stride * 255 + row_bytes);
  for (size_t row = 0; row < 256; ++row)
    std::copy_n(packed.data() + row * row_bytes, row_bytes, padded.data() + row * stride);
  ImageRequest request{"Make the red ball blue. Keep the background and composition unchanged.",
                       "", 256, 320, 0, std::nullopt, 42, ImageInput{padded, 320, 256, stride}};
  int previews = 0;
  ImageCallbacks callbacks;
  callbacks.preview_interval = 2;
  callbacks.progress = [&](int completed, int total, ImageResult* preview) {
    EXPECT_EQ(total, 4);
    EXPECT_EQ(preview != nullptr, completed == 2);
    if (preview) {
      ++previews;
      EXPECT_EQ(preview->width, 256);
      EXPECT_EQ(preview->height, 320);
    }
    return true;
  };
  const auto image = flux.CreateDiffusionState(request, callbacks, latent)->Run();
  EXPECT_EQ(previews, 1);
  EXPECT_EQ(image.width, 256);
  EXPECT_EQ(image.height, 320);
  ExpectRgbMatch(image.rgb, expected);

  request.reference_image->pixels = std::span<const uint8_t>{padded}.first(padded.size() - 1);
  EXPECT_THROW(flux.CreateDiffusionState(request, {}), std::invalid_argument);
}

TEST(DiffusionImageTests, DevCudaMatchesPinnedReference) { MatchFluxReference(Variant::Dev); }

TEST(DiffusionImageTests, Flux3ImageKleinCudaMatchesPinnedReference) { MatchFluxReference(Variant::Flux3); }

}  // namespace
