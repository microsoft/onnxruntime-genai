// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "models/qwen_vl_state.h"

#define OGA_USE_SPAN 1
#include "ort_genai.h"

namespace {

template <typename Fn>
std::string CaptureRuntimeErrorMessage(Fn&& fn) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

struct QwenVisionHarness {
  std::unique_ptr<OgaModel> model;
  std::unique_ptr<OgaMultiModalProcessor> processor;
  std::unique_ptr<OgaGeneratorParams> params;
  std::unique_ptr<OgaGenerator> generator;
  std::unique_ptr<OgaNamedTensors> inputs;

  static QwenVisionHarness Create() {
    const std::string model_path = std::string(MODEL_PATH) + "qwen3-vl";
    const std::array<std::string, 2> image_path_storage{
        std::string(MODEL_PATH) + "../images/australia.jpg",
        std::string(MODEL_PATH) + "../images/landscape.jpg",
    };
    const std::array<const char*, 2> image_paths{
        image_path_storage[0].c_str(),
        image_path_storage[1].c_str(),
    };

    QwenVisionHarness harness;
    harness.model = OgaModel::Create(model_path.c_str());
    harness.processor = OgaMultiModalProcessor::Create(*harness.model);
    auto images = OgaImages::Load(image_paths);
    harness.inputs = harness.processor->ProcessImages(
        "<|vision_start|><|image_pad|><|vision_end|>"
        "<|vision_start|><|image_pad|><|vision_end|>"
        "Describe these images",
        images.get());
    harness.params = OgaGeneratorParams::Create(*harness.model);
    harness.generator = OgaGenerator::Create(*harness.model, *harness.params);
    return harness;
  }
};

}  // namespace

TEST(QwenVisionMultiImageTest, RejectsMalformedGridInBatchSizeDetection) {
  auto harness = QwenVisionHarness::Create();
  std::array<int64_t, 4> malformed_grid{1, 32, 32, 1};
  auto malformed_tensor = OgaTensor::Create(
      malformed_grid.data(), std::array<int64_t, 2>{2, 2});
  harness.inputs->Set("image_grid_thw", *malformed_tensor);

  const std::string message = CaptureRuntimeErrorMessage([&] {
    harness.generator->SetInputs(*harness.inputs);
  });
  EXPECT_NE(message.find("image_grid_thw second dimension must be 3"), std::string::npos) << message;
}

TEST(QwenVisionMultiImageTest, RejectsMalformedGridInMultiImageVisionRun) {
  auto harness = QwenVisionHarness::Create();

  std::array<float, 2> pixel_values{};
  auto rank_three_pixel_values = OgaTensor::Create(
      pixel_values.data(), std::array<int64_t, 3>{2, 1, 1});
  harness.inputs->Set("pixel_values", *rank_three_pixel_values);

  // The values form two valid flat triplets for position-id processing,
  // while the [3, 2] layout is rejected specifically by QwenVisionState::Run.
  std::array<int64_t, 6> malformed_grid{1, 1, 1, 1, 1, 1};
  auto malformed_tensor = OgaTensor::Create(
      malformed_grid.data(), std::array<int64_t, 2>{3, 2});
  harness.inputs->Set("image_grid_thw", *malformed_tensor);

  const std::string message = CaptureRuntimeErrorMessage([&] {
    harness.generator->SetInputs(*harness.inputs);
  });
  EXPECT_NE(message.find("image_grid_thw second dimension must be 3"), std::string::npos) << message;
}

TEST(QwenVisionMultiImageTest, AcceptsValidGridThroughPublicInputValidation) {
  auto harness = QwenVisionHarness::Create();
  harness.inputs->Delete("input_ids");
  EXPECT_NO_THROW(harness.generator->SetInputs(*harness.inputs));
}

TEST(QwenVisionMultiImageTest, UsesPaddedStrideForDifferentImageGridSizes) {
  const auto layout = Generators::ResolveQwenPatchLayout(
      /*total_patches=*/27520,
      /*total_grid_tokens=*/20004,
      /*total_hw=*/20004,
      /*max_grid_tokens=*/6880,
      /*num_images=*/4);

  EXPECT_EQ(layout.padded_image_stride, 6880);
  EXPECT_EQ(layout.temporal_multiplier, 0);
  EXPECT_EQ(layout.ImagePatchOffset(2, 12504), 13760);
  EXPECT_EQ(layout.ImagePatchCount(1900, 38, 50), 1900);
}

TEST(QwenVisionMultiImageTest, KeepsPackedLayoutWhenPatchCountsMatchGrid) {
  const auto layout = Generators::ResolveQwenPatchLayout(20004, 20004, 20004, 6880, 4);
  EXPECT_EQ(layout.padded_image_stride, 0);
  EXPECT_EQ(layout.temporal_multiplier, 0);
  EXPECT_EQ(layout.ImagePatchOffset(2, 12504), 12504);
}

TEST(QwenVisionMultiImageTest, RejectsUnsupportedPatchLayout) {
  const std::string message = CaptureRuntimeErrorMessage([] {
    Generators::ResolveQwenPatchLayout(
        /*total_patches=*/20005,
        /*total_grid_tokens=*/20004,
        /*total_hw=*/20004,
        /*max_grid_tokens=*/6880,
        /*num_images=*/4);
  });

  EXPECT_EQ(message, "pixel_values patch count (20005) does not match image_grid_thw patch count (20004)");
}

TEST(QwenVisionMultiImageTest, PreservesUnambiguousTemporalPadding) {
  const auto layout = Generators::ResolveQwenPatchLayout(
      /*total_patches=*/27,
      /*total_grid_tokens=*/18,
      /*total_hw=*/9,
      /*max_grid_tokens=*/10,
      /*num_images=*/2);

  EXPECT_EQ(layout.padded_image_stride, 0);
  EXPECT_EQ(layout.temporal_multiplier, 3);
  EXPECT_EQ(layout.ImagePatchOffset(1, 12), 12);
  EXPECT_EQ(layout.ImagePatchCount(10, 1, 5), 15);
}

TEST(QwenVisionMultiImageTest, UsesPaddedStrideWhenTotalIsAlsoDivisibleByTotalHw) {
  const auto layout = Generators::ResolveQwenPatchLayout(
      /*total_patches=*/768,
      /*total_grid_tokens=*/384,
      /*total_hw=*/384,
      /*max_grid_tokens=*/256,
      /*num_images=*/3);

  EXPECT_EQ(layout.padded_image_stride, 256);
  EXPECT_EQ(layout.temporal_multiplier, 0);
  EXPECT_EQ(layout.ImagePatchOffset(2, 320), 512);
  EXPECT_EQ(layout.ImagePatchCount(64, 8, 8), 64);
}

TEST(QwenVisionMultiImageTest, PreservesTemporalPaddingWhenStrideMatchesMaximumGrid) {
  const auto layout = Generators::ResolveQwenPatchLayout(
      /*total_patches=*/16,
      /*total_grid_tokens=*/12,
      /*total_hw=*/8,
      /*max_grid_tokens=*/8,
      /*num_images=*/2,
      /*all_temporal_dims_one=*/false);

  EXPECT_EQ(layout.padded_image_stride, 0);
  EXPECT_EQ(layout.temporal_multiplier, 2);
  EXPECT_EQ(layout.ImagePatchOffset(0, 0), 0);
  EXPECT_EQ(layout.ImagePatchCount(4, 2, 2), 8);
  EXPECT_EQ(layout.ImagePatchOffset(1, 8), 8);
  EXPECT_EQ(layout.ImagePatchCount(8, 2, 2), 8);
}

TEST(QwenVisionMultiImageTest, RejectsInvalidAndOverflowingGridCounts) {
  constexpr auto max = std::numeric_limits<int64_t>::max();
  EXPECT_THROW(Generators::GetQwenGridTokenCount(-1, 2, 4), std::runtime_error);
  EXPECT_THROW(Generators::GetQwenGridTokenCount(1, 0, 4), std::runtime_error);
  EXPECT_THROW(Generators::GetQwenGridTokenCount(max / 2 + 1, 2, 4), std::runtime_error);
  EXPECT_THROW(Generators::GetQwenGridTokenCount(1, max / 2 + 1, 2), std::runtime_error);
  EXPECT_THROW(Generators::GetQwenGridTokenCount(1, 2, 4, 0), std::runtime_error);
  EXPECT_THROW(Generators::GetQwenGridTokenCount(1, 2, 4, max), std::runtime_error);
  EXPECT_EQ(Generators::GetQwenGridTokenCount(2, 32, 48), 3072);
  EXPECT_EQ(Generators::GetQwenGridTokenCount(2, 32, 48, 2), 768);
}

TEST(QwenVisionMultiImageTest, RejectsOverflowingPaddedPatchViews) {
  constexpr auto max = std::numeric_limits<int64_t>::max();
  const Generators::QwenPatchLayout temporal_layout{.temporal_multiplier = max / 2 + 1};
  EXPECT_THROW(temporal_layout.ImagePatchCount(8, 2, 2), std::runtime_error);
  const Generators::QwenPatchLayout stride_layout{.padded_image_stride = max / 2 + 1};
  EXPECT_THROW(stride_layout.ImagePatchOffset(2, 0), std::runtime_error);
}

// Two images of different sizes cannot be batched by the vision encoder, so QwenVisionState::Run
// slices pixel_values, image_grid_thw and image_features per image. On the CUDA plugin EP that path
// used to abort the process ("Invalid memory type: -1"), and it handed the session GPU feature
// pointers described as host memory. This needs a CUDA-targeted Qwen-VL package, so it only runs when
// ORT_GENAI_QWEN_VL_CUDA_MODEL_PATH points at one.
//
// Limitation: through the public API this proves the per-image path runs without aborting and is
// deterministic; it cannot compare image_features against single-image runs. Doing that, which would
// also catch a wrong output offset, needs a test hook that exposes QwenVisionState's features.
TEST(QwenVisionMultiImageTest, CudaMixedSizeImagesRunPerImagePath) {
  const char* cuda_model_path = std::getenv("ORT_GENAI_QWEN_VL_CUDA_MODEL_PATH");
  if (!cuda_model_path || !*cuda_model_path) {
    GTEST_SKIP() << "Set ORT_GENAI_QWEN_VL_CUDA_MODEL_PATH to a Qwen-VL package that targets the CUDA plugin EP.";
  }

  const std::array<std::string, 2> image_path_storage{
      std::string(MODEL_PATH) + "../images/australia.jpg",
      std::string(MODEL_PATH) + "../images/landscape.jpg",
  };
  const std::array<const char*, 2> image_paths{image_path_storage[0].c_str(), image_path_storage[1].c_str()};

  auto model = OgaModel::Create(cuda_model_path);
  auto processor = OgaMultiModalProcessor::Create(*model);
  auto images = OgaImages::Load(image_paths);

  const char* prompt =
      "<|vision_start|><|image_pad|><|vision_end|>"
      "<|vision_start|><|image_pad|><|vision_end|>"
      "Describe these images";

  // Generate greedily so that two runs of the same prompt must agree.
  auto generate = [&](std::vector<int32_t>& tokens) {
    auto inputs = processor->ProcessImages(prompt, images.get());

    // The per-image path only runs when the images have different grids; make sure these do.
    auto grid = inputs->Get("image_grid_thw");
    const auto shape = grid->Shape();
    ASSERT_EQ(shape.size(), 2U);
    ASSERT_EQ(shape[0], 2);
    ASSERT_EQ(shape[1], 3);
    const auto* grid_data = static_cast<const int64_t*>(grid->Data());
    ASSERT_FALSE(grid_data[0] == grid_data[3] && grid_data[1] == grid_data[4] && grid_data[2] == grid_data[5])
        << "Test images must have different grid sizes to exercise per-image slicing";

    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("max_length", 1024);
    auto generator = OgaGenerator::Create(*model, *params);
    generator->SetInputs(*inputs);
    for (int step = 0; step < 8 && !generator->IsDone(); ++step) {
      generator->GenerateNextToken();
      const auto next = generator->GetNextTokens();
      tokens.insert(tokens.end(), next.begin(), next.end());
    }
  };

  std::vector<int32_t> first, second;
  ASSERT_NO_THROW(generate(first));
  ASSERT_NO_THROW(generate(second));
  EXPECT_FALSE(first.empty());
  EXPECT_EQ(first, second);
}

TEST(QwenVisionMultiImageTest, RejectsOverflowingAggregateGridCount) {
  constexpr auto max = std::numeric_limits<int64_t>::max();
  const auto grid_tokens = Generators::GetQwenGridTokenCount(max / 2 + 1, 1, 1);
  EXPECT_THROW(Generators::CheckedQwenVisionSum(grid_tokens, grid_tokens), std::runtime_error);
}
