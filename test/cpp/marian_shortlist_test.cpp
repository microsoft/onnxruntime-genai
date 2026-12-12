// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include <cstdint>
#include <string>
#include <vector>
#include "models/marian_shortlist.h"

namespace Generators {
namespace {

TEST(MarianShortlistTests, ParsesDefaultAndPrefixEntriesWithBitsets) {
  // vocab_size = 10 -> ceil(10 / 8) = 2 bytes per bitset.
  // Byte 0 = 0x05 (bits 0, 2), Byte 1 = 0x02 (bit 9) -> base64 of {0x05, 0x02} is "BQI=".
  // Byte 0 = 0x09 (bits 0, 3), Byte 1 = 0x01 (bit 8) -> base64 of {0x09, 0x01} is "CQE=".
  const std::string json = R"({
    "version": 1,
    "vocab_size": 10,
    "encoding": "bitset_base64_le",
    "include_source_input_ids": true,
    "default": {
      "active_count": 3,
      "bitset_b64": "BQI="
    },
    "by_prefix_token": {
      "<target_language=KOR>": {
        "prefix_token_id": 7,
        "active_count": 3,
        "bitset_b64": "CQE="
      }
    }
  })";

  const MarianVocabShortlist sl = ParseMarianVocabShortlist(json, /*expected_vocab_size=*/10);

  EXPECT_EQ(sl.vocab_size, 10);
  EXPECT_TRUE(sl.include_source_input_ids);
  ASSERT_TRUE(sl.default_entry.has_value());
  EXPECT_EQ(sl.default_entry->sorted_token_ids, (std::vector<int32_t>{0, 2, 9}));

  auto it = sl.by_prefix_token.find(7);
  ASSERT_NE(it, sl.by_prefix_token.end());
  EXPECT_EQ(it->second.sorted_token_ids, (std::vector<int32_t>{0, 3, 8}));
  EXPECT_NE(it->second.bitset[3 >> 3] & (1u << (3 & 7)), 0u);
  EXPECT_EQ(it->second.bitset[2 >> 3] & (1u << (2 & 7)), 0u);
}

TEST(MarianShortlistTests, RejectsInvalidVersionVocabSizeAndTrailingBits) {
  // Wrong version
  const std::string bad_ver = R"({"version": 2, "vocab_size": 8, "encoding": "bitset_base64_le", "default": null, "by_prefix_token": {}})";
  EXPECT_THROW(ParseMarianVocabShortlist(bad_ver, 8), std::runtime_error);

  // Vocab size mismatch
  const std::string bad_vocab = R"({"version": 1, "vocab_size": 16, "encoding": "bitset_base64_le", "default": null, "by_prefix_token": {}})";
  EXPECT_THROW(ParseMarianVocabShortlist(bad_vocab, 8), std::runtime_error);

  // Non-zero trailing bit beyond vocab_size = 5 (byte = 0x21 -> bits 0 and 5; bit 5 >= vocab_size 5 -> "IQ==")
  const std::string trailing_bit = R"({
    "version": 1,
    "vocab_size": 5,
    "encoding": "bitset_base64_le",
    "default": {"active_count": 2, "bitset_b64": "IQ=="},
    "by_prefix_token": {}
  })";
  EXPECT_THROW(ParseMarianVocabShortlist(trailing_bit, 5), std::runtime_error);

  // Active count mismatch
  const std::string bad_count = R"({
    "version": 1,
    "vocab_size": 8,
    "encoding": "bitset_base64_le",
    "default": {"active_count": 2, "bitset_b64": "AQ=="},
    "by_prefix_token": {}
  })";
  EXPECT_THROW(ParseMarianVocabShortlist(bad_count, 8), std::runtime_error);

  // Active count larger than vocab_size must be rejected before reserving memory
  const std::string huge_count = R"({
    "version": 1,
    "vocab_size": 8,
    "encoding": "bitset_base64_le",
    "default": {"active_count": 1000000000, "bitset_b64": "AQ=="},
    "by_prefix_token": {}
  })";
  EXPECT_THROW(ParseMarianVocabShortlist(huge_count, 8), std::runtime_error);

  // Fractional integer fields must be rejected
  const std::string frac_ver = R"({"version": 1.5, "vocab_size": 8, "encoding": "bitset_base64_le", "default": null, "by_prefix_token": {}})";
  EXPECT_THROW(ParseMarianVocabShortlist(frac_ver, 8), std::runtime_error);

  const std::string frac_vocab = R"({"version": 1, "vocab_size": 8.5, "encoding": "bitset_base64_le", "default": null, "by_prefix_token": {}})";
  EXPECT_THROW(ParseMarianVocabShortlist(frac_vocab, 8), std::runtime_error);

  const std::string frac_active = R"({
    "version": 1,
    "vocab_size": 8,
    "encoding": "bitset_base64_le",
    "default": {"active_count": 1.5, "bitset_b64": "AQ=="},
    "by_prefix_token": {}
  })";
  EXPECT_THROW(ParseMarianVocabShortlist(frac_active, 8), std::runtime_error);

  const std::string frac_prefix = R"({
    "version": 1,
    "vocab_size": 8,
    "encoding": "bitset_base64_le",
    "default": null,
    "by_prefix_token": {"<t>": {"prefix_token_id": 2.5, "active_count": 1, "bitset_b64": "AQ=="}}
  })";
  EXPECT_THROW(ParseMarianVocabShortlist(frac_prefix, 8), std::runtime_error);
}

TEST(MarianShortlistTests, EvaluatesBlock32Q4SourceCopyRowsAccurately) {
  MarianExtractedLmHead head;
  head.hidden_size = 32;
  head.vocab_size = 4;
  head.accuracy_level = 4;
  // 4 rows x 16 bytes (all 0x88 -> zero-centered nibble (8 - 8) = 0 except row 2 where nibble 0 = 10 -> +2)
  head.weight_q4.assign(4 * 16, 0x88);
  head.weight_q4[2 * 16 + 0] = 0x8A;  // w0 = (0xA) - 8 = +2, w1 = 0
  head.scales = {1.0f, 1.0f, 0.5f, 1.0f};
  head.bias = {0.0f, 0.0f, 0.25f, 0.0f};

  std::vector<float> hidden(32, 0.0f);
  hidden[0] = 3.0f;  // dot with row 2 = 3.0 * (+2 * 0.5) + 0.25 = 3.25

  std::vector<float> logits(4, -100.0f);
  const std::vector<int32_t> extra_ids = {2};
  EvaluateMarianExtraShortlistRowsCpu(hidden.data(), /*batch_size=*/1, head, extra_ids, logits.data());

  EXPECT_FLOAT_EQ(logits[0], -100.0f);
  EXPECT_NEAR(logits[2], 3.25f, 1e-4f);

  // Verify explicit FP32 fallback mode preserves small activations that INT8 quantizes to 0.
  std::vector<float> mixed_hidden(32, 0.0f);
  mixed_hidden[0] = 127.0f;
  mixed_hidden[1] = 0.4f;
  head.weight_q4[2 * 16 + 0] = 0x98;  // w0 = 0, w1 = +1
  head.scales[2] = 1.0f;
  head.bias[2] = 0.0f;

  std::vector<float> logits_int8(4, -100.0f);
  EvaluateMarianExtraShortlistRowsCpu(
      mixed_hidden.data(), /*batch_size=*/1, head, extra_ids, logits_int8.data(), /*use_int8_activations=*/true);
  EXPECT_NEAR(logits_int8[2], 0.0f, 1e-4f);

  std::vector<float> logits_fp32(4, -100.0f);
  EvaluateMarianExtraShortlistRowsCpu(
      mixed_hidden.data(), /*batch_size=*/1, head, extra_ids, logits_fp32.data(), /*use_int8_activations=*/false);
  EXPECT_NEAR(logits_fp32[2], 0.4f, 1e-4f);
}

TEST(MarianShortlistTests, ResolvesPrewarmEntryFromConfigOverlayAndSingleTargetFallbacks) {
  const std::string multi_json = R"({
    "version": 1,
    "vocab_size": 10,
    "encoding": "bitset_base64_le",
    "include_source_input_ids": true,
    "default": null,
    "by_prefix_token": {
      "<target_language=CHS>": {"prefix_token_id": 4, "active_count": 3, "bitset_b64": "BQI="},
      "<target_language=JPN>": {"prefix_token_id": 7, "active_count": 3, "bitset_b64": "CQE="}
    }
  })";
  const MarianVocabShortlist multi = ParseMarianVocabShortlist(multi_json, 10);
  EXPECT_EQ(ResolveMarianShortlistPrewarmEntry(multi, {}), nullptr);

  const std::vector<Config::NamedString> chs_entries = {
      {std::string(kMarianShortlistPrewarmPrefixConfigKey), "<target_language=CHS>"},
  };
  const MarianShortlistEntry* resolved_chs = ResolveMarianShortlistPrewarmEntry(multi, chs_entries);
  ASSERT_NE(resolved_chs, nullptr);
  EXPECT_EQ(resolved_chs->prefix_token_id, 4);

  // Latest overlay wins when multiple config_entries are appended.
  const std::vector<Config::NamedString> override_entries = {
      {std::string(kMarianShortlistPrewarmPrefixConfigKey), "<target_language=CHS>"},
      {std::string(kMarianShortlistPrewarmPrefixConfigKey), "<target_language=JPN>"},
  };
  const MarianShortlistEntry* resolved_jpn = ResolveMarianShortlistPrewarmEntry(multi, override_entries);
  ASSERT_NE(resolved_jpn, nullptr);
  EXPECT_EQ(resolved_jpn->prefix_token_id, 7);

  // Single default_entry auto-prewarms without any config entry.
  const std::string default_only_json = R"({
    "version": 1,
    "vocab_size": 10,
    "encoding": "bitset_base64_le",
    "default": {"active_count": 3, "bitset_b64": "BQI="},
    "by_prefix_token": {}
  })";
  const MarianVocabShortlist default_only = ParseMarianVocabShortlist(default_only_json, 10);
  ASSERT_NE(ResolveMarianShortlistPrewarmEntry(default_only, {}), nullptr);
  EXPECT_EQ(ResolveMarianShortlistPrewarmEntry(default_only, {})->prefix_token_id, -1);

  // Single by_prefix_token entry auto-prewarms without any config entry.
  const std::string single_prefix_json = R"({
    "version": 1,
    "vocab_size": 10,
    "encoding": "bitset_base64_le",
    "default": null,
    "by_prefix_token": {
      "<target_language=HEB>": {"prefix_token_id": 6, "active_count": 3, "bitset_b64": "CQE="}
    }
  })";
  const MarianVocabShortlist single_prefix = ParseMarianVocabShortlist(single_prefix_json, 10);
  ASSERT_NE(ResolveMarianShortlistPrewarmEntry(single_prefix, {}), nullptr);
  EXPECT_EQ(ResolveMarianShortlistPrewarmEntry(single_prefix, {})->prefix_token_id, 6);
}

}  // namespace
}  // namespace Generators
