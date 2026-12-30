// Copyright (C) [2026] Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License. See License.txt in the project root for
// license information.

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <utility>

#include "models/preprocessing/nemotron_omni_processor.h"

// nemotron_h_omni resizes an image to a grid of 16x16 patches and the projector pixel-shuffles that
// grid by 2. The grid decides how many image tokens the prompt gets, so it must not drift from the
// rule of the checkpoint's image processor and has to stay well defined for every size a caller
// can pass.

namespace Generators::test {
namespace {

constexpr int64_t kDownsampleFactor = 2;
constexpr int64_t kMaxPatches = 13312;

template <typename Fn>
std::string CaptureThrowMessage(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

}  // namespace

TEST(NemotronOmniImageGridTest, KeepsTheGridOfKnownSizes) {
  // {width, height} in pixels -> {width, height} in patches. The expected grids come from a Python
  // port of the dynamic-resolution rule in the checkpoint's image processor.
  EXPECT_EQ(NemotronOmniImagePatchGrid(512, 512), (std::pair<int64_t, int64_t>{32, 32}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(640, 480), (std::pair<int64_t, int64_t>{40, 30}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(1280, 720), (std::pair<int64_t, int64_t>{80, 46}));
  // Over the patch budget: scaled down with the aspect ratio kept.
  EXPECT_EQ(NemotronOmniImagePatchGrid(4032, 3024), (std::pair<int64_t, int64_t>{132, 100}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(16384, 16384), (std::pair<int64_t, int64_t>{116, 114}));
  // Under the minimum patch count: scaled up to it.
  EXPECT_EQ(NemotronOmniImagePatchGrid(32, 32), (std::pair<int64_t, int64_t>{32, 32}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(8, 8), (std::pair<int64_t, int64_t>{32, 32}));
}

TEST(NemotronOmniImageGridTest, KeepsANarrowImageOnTheGrid) {
  // One pixel across is still one patch, rounded up to the pixel-shuffle factor.
  EXPECT_EQ(NemotronOmniImagePatchGrid(16384, 1), (std::pair<int64_t, int64_t>{1024, 2}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(1, 16384), (std::pair<int64_t, int64_t>{2, 1024}));
  EXPECT_EQ(NemotronOmniImagePatchGrid(3, 1000), (std::pair<int64_t, int64_t>{6, 254}));
}

TEST(NemotronOmniImageGridTest, EverySideDividesByThePixelShuffleFactorWithinTheBudget) {
  for (const int64_t width : {1, 7, 8, 16, 17, 100, 333, 1000, 4096, 9999, 16384}) {
    for (const int64_t height : {1, 7, 8, 16, 17, 100, 333, 1000, 4096, 9999, 16384}) {
      const auto [width_patches, height_patches] = NemotronOmniImagePatchGrid(width, height);
      EXPECT_GT(width_patches, 0) << width << "x" << height;
      EXPECT_GT(height_patches, 0) << width << "x" << height;
      EXPECT_EQ(width_patches % kDownsampleFactor, 0) << width << "x" << height;
      EXPECT_EQ(height_patches % kDownsampleFactor, 0) << width << "x" << height;
      EXPECT_LE(width_patches * height_patches, kMaxPatches) << width << "x" << height;
    }
  }
}

TEST(NemotronOmniImageGridTest, RejectsAnImageWithNoPixels) {
  for (const auto [width, height] : {std::pair{0, 512}, std::pair{512, 0}, std::pair{-16, 512}}) {
    const std::string message = CaptureThrowMessage([=] { NemotronOmniImagePatchGrid(width, height); });
    EXPECT_NE(message.find("has no pixels"), std::string::npos) << message;
  }
}

TEST(NemotronOmniImageGridTest, RejectsAnImageWhoseShortSideScalesToNoPatch) {
  // Fitting a long side of more than the whole patch budget scales a one-patch short side down to
  // zero patches. That used to divide by zero and convert the resulting NaN to an integer.
  for (const auto [width, height] : {std::pair{250000, 8}, std::pair{8, 250000}}) {
    const std::string message = CaptureThrowMessage([=] { NemotronOmniImagePatchGrid(width, height); });
    EXPECT_NE(message.find("too elongated"), std::string::npos) << message;
    EXPECT_NE(message.find(std::to_string(width) + "x" + std::to_string(height)), std::string::npos) << message;
  }
}

TEST(NemotronOmniImageGridTest, RejectsAnImageWhoseGridOverrunsTheBudget) {
  // The long side fits the budget on its own (7500 patches), but the one-patch short side is
  // raised to the pixel-shuffle factor, and two rows of it do not.
  for (const auto [width, height] : {std::pair{120000, 8}, std::pair{8, 120000}}) {
    const std::string message = CaptureThrowMessage([=] { NemotronOmniImagePatchGrid(width, height); });
    EXPECT_NE(message.find("too elongated"), std::string::npos) << message;
    EXPECT_NE(message.find(std::to_string(width) + "x" + std::to_string(height)), std::string::npos) << message;
  }
  // The longest two-row grid the budget holds is still accepted.
  EXPECT_EQ(NemotronOmniImagePatchGrid(kMaxPatches / kDownsampleFactor * 16, 8),
            (std::pair<int64_t, int64_t>{kMaxPatches / kDownsampleFactor, kDownsampleFactor}));
}

}  // namespace Generators::test
