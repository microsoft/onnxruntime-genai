// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <gtest/gtest.h>

#include "diffusion/diffusion_model.h"
#include "diffusion/sd15_text_input.h"
#include "generator/generators.h"
#include "models/env_utils.h"

namespace {

using Generators::Diffusion::DiffusionModel;
using Generators::Diffusion::ImageRequest;
using Generators::Diffusion::Sd15TextInput;

template <typename Char, size_t N>
std::string_view Utf8Bytes(const Char (&text)[N]) {
  return {reinterpret_cast<const char*>(text), N - 1};
}

std::string TokenizerTestPackage() {
  auto package = Generators::GetEnv("ORTGENAI_TEST_SD15_PACKAGE");
  if (package.empty())
    package = Generators::GetEnv("ORTGENAI_TEST_SD15_CUDA_PACKAGE");
  return package;
}

TEST(DiffusionImageTests, Sd15PromptNormalizationMatchesPinnedTokenizer) {
  const auto package = TokenizerTestPackage();
  if (package.empty())
    GTEST_SKIP() << "Set ORTGENAI_TEST_SD15_PACKAGE to run real tokenizer parity.";

  Sd15TextInput text_input{fs::path{package} / "tokenizer"};
  const auto ids = text_input.Encode(Utf8Bytes(u8"cafe\u0301\tbird\u202f\n"),
                                     Utf8Bytes(u8"caf\u00e9\t\nbeside\u00a0the bridge"));
  const std::array<int64_t, 4> negative{49406, 15304, 3329, 49407};
  const std::array<int64_t, 6> positive{49406, 15304, 13519, 518, 2465, 49407};
  const auto second = ids.begin() + Sd15TextInput::kSequenceLength;
  EXPECT_TRUE(std::equal(negative.begin(), negative.end(), ids.begin()));
  EXPECT_TRUE(std::equal(positive.begin(), positive.end(), second));
  EXPECT_TRUE(std::all_of(ids.begin() + negative.size(), second, [](int64_t id) { return id == 49407; }));
  EXPECT_TRUE(std::all_of(second + positive.size(), ids.end(), [](int64_t id) { return id == 49407; }));
  const auto width = text_input.Encode(Utf8Bytes(u8"\uff33\uff55\uff4e\uff53\uff45\uff54 over Kyoto"),
                                       Utf8Bytes(u8"\uff76\uff9e\uff97\uff7d\u3000\u306e\u3000\u6a4b"));
  constexpr std::array<int64_t, 5> latin{49406, 3424, 962, 23223, 49407};
  constexpr std::array<int64_t, 11> kana{49406, 3909, 105, 23007, 39220, 4813, 362, 162, 102, 489, 49407};
  EXPECT_TRUE(std::equal(latin.begin(), latin.end(), width.begin()));
  EXPECT_TRUE(std::equal(kana.begin(), kana.end(), width.begin() + Sd15TextInput::kSequenceLength));
  EXPECT_THROW(text_input.Encode("", "\xff"), std::runtime_error);
  EXPECT_THROW(text_input.Encode(std::string_view{"a\0b", 3}, ""), std::invalid_argument);
}

TEST(DiffusionImageTests, Sd15HtmlEntitiesMatchPinnedTokenizer) {
  const auto package = TokenizerTestPackage();
  if (package.empty())
    GTEST_SKIP() << "Set ORTGENAI_TEST_SD15_PACKAGE to run HTML entity parity.";
  const auto directory = fs::path{package} / "tokenizer";
  if (!fs::exists(directory / "html_entities.json"))
    GTEST_SKIP() << "This version-1 package has no HTML entity table. Repackage to enable HTML entity decoding.";

  Sd15TextInput text_input{directory};
  const auto rich_text = text_input.Encode("rock &amp;amp; roll", Utf8Bytes(u8"here\u2019s \u201ca test\u201d &#33;"));
  constexpr std::array<int64_t, 5> ampersand{49406, 2172, 261, 3341, 49407};
  constexpr std::array<int64_t, 9> quotes{49406, 763, 568, 257, 320, 1628, 257, 256, 49407};
  EXPECT_TRUE(std::equal(ampersand.begin(), ampersand.end(), rich_text.begin()));
  EXPECT_TRUE(std::equal(quotes.begin(), quotes.end(), rich_text.begin() + Sd15TextInput::kSequenceLength));
  const auto mixed = text_input.Encode(Utf8Bytes(u8"rock \uff06amp; roll"), "rock &#xff06;amp; roll");
  EXPECT_TRUE(std::equal(ampersand.begin(), ampersand.end(), mixed.begin()));
  EXPECT_TRUE(std::equal(ampersand.begin(), ampersand.end(), mixed.begin() + Sd15TextInput::kSequenceLength));
  const auto markup = text_input.Encode(Utf8Bytes(u8"<b>rock \uff06amp; roll</b>"), "");
  constexpr std::array<int64_t, 13> literal{49406, 283, 321, 285, 2172, 261, 6259, 282, 3341, 34308, 321, 285, 49407};
  EXPECT_TRUE(std::equal(literal.begin(), literal.end(), markup.begin()));
  const auto entities = text_input.Encode("blue&NBSP;sky", "price &#x80;12");
  constexpr std::array<int64_t, 4> nbsp{49406, 1746, 2390, 49407};
  constexpr std::array<int64_t, 6> euro{49406, 2827, 6309, 272, 273, 49407};
  EXPECT_TRUE(std::equal(nbsp.begin(), nbsp.end(), entities.begin()));
  EXPECT_TRUE(std::equal(euro.begin(), euro.end(), entities.begin() + Sd15TextInput::kSequenceLength));
  EXPECT_EQ(text_input.Encode("", "it&#146;s a bridge"), text_input.Encode("", Utf8Bytes(u8"it\u2019s a bridge")));
  EXPECT_EQ(text_input.Encode("", "area &CounterClockwiseContourIntegral;"),
            text_input.Encode("", Utf8Bytes(u8"area \u2233")));
}

void ExpectMatchesReference(const DiffusionModel& model, const fs::path& reference_directory, bool mixed_fp16) {
  ImageRequest request{"sunlight\ton\na stone bridge, soft morning fog", "watermark", 320, 256, 5, 7.5f, 42};
  for (const int width : {320, 512}) {
    request.width = width;
    request.height = width == 320 ? 256 : 512;
    request.negative_prompt = width == 320 ? "watermark" : "";
    const auto size = std::to_string(request.width) + "x" + std::to_string(request.height);
    const auto name = "sd15-" + size + ".rgb";
    SCOPED_TRACE(name);
    auto file = (reference_directory / name).open(std::ios::binary);
    ASSERT_TRUE(file);
    const std::vector<uint8_t> expected{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    const auto image_width = static_cast<size_t>(request.width);
    const auto image_height = static_cast<size_t>(request.height);
    std::vector<float> latent(4 * (image_height / 8) * (image_width / 8));
    for (size_t i = 0; i < latent.size(); ++i)
      latent[i] = static_cast<float>(static_cast<int>((i * 17 + 31) % 251) - 125) / 32.0f;
    auto image = model.CreateDiffusionState(request, {}, latent)->Run();
    EXPECT_EQ(image.width, request.width);
    EXPECT_EQ(image.height, request.height);
    EXPECT_EQ(image.seed, request.seed);
    ASSERT_EQ(expected.size(), image_width * image_height * 3);
    ASSERT_EQ(image.rgb.size(), expected.size());
    int max_error = 0;
    double absolute_error = 0;
    double squared_error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto error = std::abs(static_cast<int>(image.rgb[i]) - expected[i]);
      max_error = std::max(max_error, error);
      absolute_error += error;
      squared_error += error * error;
    }
    const double mae = absolute_error / expected.size();
    const double psnr = 10 * std::log10(255.0 * 255.0 / (squared_error / expected.size()));
    testing::Test::RecordProperty("rgb_mae_" + size, std::to_string(mae));
    testing::Test::RecordProperty("rgb_psnr_db_" + size, std::to_string(psnr));
    testing::Test::RecordProperty("rgb_max_error_" + size, max_error);
    if (mixed_fp16) {
      EXPECT_LE(mae, 2.5);
      EXPECT_GE(psnr, 36.0);
    } else {
      EXPECT_LE(max_error, 2);
      EXPECT_LE(mae, 0.1);
    }
    const bool flagged = width == 512;
    EXPECT_EQ(model.Check({request.width, request.height, request.seed, expected}), flagged);
    EXPECT_EQ(model.Check(image), flagged);
  }
}

class Sd15ReferenceTest : public testing::TestWithParam<bool> {};

TEST_P(Sd15ReferenceTest, MatchesPinnedReference) {
  const bool mixed_fp16 = GetParam();
  const char* package_variable = mixed_fp16 ? "ORTGENAI_TEST_SD15_FP16_PACKAGE" : "ORTGENAI_TEST_SD15_CUDA_PACKAGE";
  const auto package = Generators::GetEnv(package_variable);
  const auto references = Generators::GetEnv("ORTGENAI_TEST_SD15_REFERENCES");
  if (package.empty() || references.empty())
    GTEST_SKIP() << "Set " << package_variable << " and ORTGENAI_TEST_SD15_REFERENCES, and register the CUDA plugin.";
  auto model = Generators::CreateModel(Generators::GetOrtEnv(), package.c_str());
  ExpectMatchesReference(dynamic_cast<const DiffusionModel&>(*model), fs::path{references}, mixed_fp16);
}

INSTANTIATE_TEST_SUITE_P(Cuda, Sd15ReferenceTest, testing::Bool());

}  // namespace
