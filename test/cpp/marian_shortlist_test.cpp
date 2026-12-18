// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>
#include "filesystem.h"
#include "generator/generators.h"
#include "models/marian_shortlist.h"
#include "search.h"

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

TEST(MarianShortlistTests, PerBatchRowExtraEvaluationIsolatesRowsAndReusesScratch) {
  MarianExtractedLmHead head;
  head.hidden_size = 64;  // 2 blocks of 32
  head.vocab_size = 5;
  head.accuracy_level = 4;
  head.weight_q4.assign(5 * 2 * 16, 0x88);
  // Token 1: block 0 w0 = +3 (0x8B), scale = 0.5, bias = 0.25
  head.weight_q4[1 * 32 + 0] = 0x8B;
  // Token 3: block 1 w1 = -2 (0x68), scale = 1.5, bias = -0.5
  head.weight_q4[3 * 32 + 16 + 0] = 0x68;
  // Token 4: block 0 w31 = +7 (0xF8), scale = 2.0, bias = 1.0
  head.weight_q4[4 * 32 + 15] = 0xF8;
  head.scales = {
      1.0f,
      1.0f,
      0.5f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.5f,
      2.0f,
      1.0f,
  };
  head.bias = {0.0f, 0.25f, 0.0f, -0.5f, 1.0f};

  // Batch of 3 rows:
  // Row 0 has extra token {1}
  // Row 1 has NO extra tokens {}
  // Row 2 has extra tokens {3, 4}
  std::vector<float> hidden(3 * 64, 0.0f);
  hidden[0 * 64 + 0] = 4.0f;    // Row 0 blk 0 idx 0 = 4.0 -> tok 1 = 4.0 * 3 * 0.5 + 0.25 = 6.25
  hidden[0 * 64 + 33] = 10.0f;  // Would score tok 3 if leaked! Must stay -100.0 on Row 0.
  hidden[1 * 64 + 0] = 8.0f;    // Row 1 has empty extra list -> all tokens must stay -100.0.
  hidden[2 * 64 + 0] = 8.0f;    // Would score tok 1 if leaked! Must stay -100.0 on Row 2.
  hidden[2 * 64 + 33] = 2.0f;   // Row 2 blk 1 idx 1 = 2.0 -> tok 3 = 2.0 * (-2) * 1.5 - 0.5 = -6.5
  hidden[2 * 64 + 31] = -3.0f;  // Row 2 blk 0 idx 31 = -3.0 -> tok 4 = (-3.0) * 7 * 2.0 + 1.0 = -41.0

  const std::vector<int32_t> flat_ids = {1, 3, 4};
  const std::vector<size_t> row_offsets = {0, 1, 1, 3};

  MarianShortlistEvalScratch scratch;
  for (bool use_int8 : {true, false}) {
    std::vector<float> logits(3 * 5, -100.0f);
    EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
        hidden.data(), /*batch_size=*/3, head, flat_ids, row_offsets, logits.data(), scratch, use_int8);

    // Row 0: only token 1 evaluated; token 3 & 4 must NOT leak from Row 2.
    EXPECT_NEAR(logits[0 * 5 + 1], 6.25f, 1e-3f);
    EXPECT_FLOAT_EQ(logits[0 * 5 + 3], -100.0f);
    EXPECT_FLOAT_EQ(logits[0 * 5 + 4], -100.0f);

    // Row 1: empty extra set -> untouched.
    for (size_t t = 0; t < 5; ++t) {
      EXPECT_FLOAT_EQ(logits[1 * 5 + t], -100.0f);
    }

    // Row 2: tokens 3 and 4 evaluated; token 1 must NOT leak from Row 0.
    // For token 4 in INT8 mode, block 0 has amax=8.0 so -3.0 quantizes to nearbyint(-3 * 127 / 8) = -48.
    const float expected_tok4 = use_int8 ? (1.0f + (-48.0f * (8.0f / 127.0f) * 14.0f)) : -41.0f;
    EXPECT_FLOAT_EQ(logits[2 * 5 + 1], -100.0f);
    EXPECT_NEAR(logits[2 * 5 + 3], -6.5f, 1e-3f);
    EXPECT_NEAR(logits[2 * 5 + 4], expected_tok4, 1e-4f);
  }

  // Scratch buffers should have been reused and sized to a single row (hidden=64, num_blocks=2).
  EXPECT_EQ(scratch.q_a.size(), 64u);
  EXPECT_EQ(scratch.scale_a.size(), 2u);

  // Malformed CSR row_offsets fail closed with std::invalid_argument.
  std::vector<float> logits(3 * 5, -100.0f);
  const std::vector<size_t> wrong_len_offsets = {0, 1, 3};
  EXPECT_THROW(
      EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
          hidden.data(), 3, head, flat_ids, wrong_len_offsets, logits.data(), scratch),
      std::invalid_argument);
  const std::vector<size_t> oob_offsets = {0, 1, 1, 4};
  EXPECT_THROW(
      EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
          hidden.data(), 3, head, flat_ids, oob_offsets, logits.data(), scratch),
      std::invalid_argument);
  const std::vector<size_t> non_monotonic_offsets = {0, 2, 1, 3};
  EXPECT_THROW(
      EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
          hidden.data(), 3, head, flat_ids, non_monotonic_offsets, logits.data(), scratch),
      std::invalid_argument);
  const std::vector<size_t> mid_oob_offsets = {0, 4, 1, 3};
  EXPECT_THROW(
      EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
          hidden.data(), 3, head, flat_ids, mid_oob_offsets, logits.data(), scratch),
      std::invalid_argument);
  const std::vector<size_t> nonzero_origin_offsets = {1, 1, 1, 3};
  EXPECT_THROW(
      EvaluateMarianExtraShortlistRowsPerBatchRowCpu(
          hidden.data(), 3, head, flat_ids, nonzero_origin_offsets, logits.data(), scratch),
      std::invalid_argument);
}

int RoundHalfToEven(float x) {
  const double d = static_cast<double>(x);
  const double fl = std::floor(d);
  const double frac = d - fl;
  const int lo = static_cast<int>(fl);
  if (frac > 0.5) return lo + 1;
  if (frac < 0.5) return lo;
  return (lo % 2 == 0) ? lo : (lo + 1);
}

TEST(MarianShortlistTests, SimdExtraRowEvaluationMatchesScalarReferenceAcrossEdgeCases) {
  MarianExtractedLmHead head;
  head.hidden_size = 512;  // 16 blocks of 32 (production Marian width)
  head.vocab_size = 8;
  head.accuracy_level = 4;
  head.weight_q4.resize(8 * 16 * 16);
  for (size_t i = 0; i < head.weight_q4.size(); ++i) {
    head.weight_q4[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
  }
  head.scales.resize(8 * 16);
  for (size_t i = 0; i < head.scales.size(); ++i) {
    head.scales[i] = (static_cast<float>(static_cast<int>(i % 11) - 5)) * 0.13f;
  }
  head.bias = {-0.75f, 0.0f, 0.125f, 1.5f, -2.25f, 0.33f, -0.01f, 4.0f};

  // Row 0: all-zero blocks (`amax == 0`).
  // Row 1: bit-exact `.5` halfway ties (`amax = 127` -> `inv = 1.0f` on even blocks; `amax = 254` -> `inv = 0.5f` on odd blocks).
  // Rows 2..3: general non-halfway fractional dynamic range.
  std::vector<float> hidden(4 * 512, 0.0f);
  size_t exact_halfway_count = 0;
  for (size_t blk = 0; blk < 16; ++blk) {
    float* ba = hidden.data() + 1 * 512 + blk * 32;
    if ((blk % 2) == 0) {
      ba[0] = 127.0f;  // Exact amax = 127.0f -> inv = 1.0f.
      for (size_t j = 1; j < 32; ++j) {
        const int k = static_cast<int>((blk * 31u + j * 13u) % 253u) - 126;
        ba[j] = static_cast<float>(k) + 0.5f;
      }
    } else {
      ba[0] = -254.0f;  // Exact amax = 254.0f -> inv = 0.5f.
      for (size_t j = 1; j < 32; ++j) {
        const int k = static_cast<int>((blk * 31u + j * 13u) % 253u) - 126;
        ba[j] = static_cast<float>(2 * k + 1);
      }
    }
    const float amax = (blk % 2) == 0 ? 127.0f : 254.0f;
    const float inv = 127.0f / amax;
    for (size_t j = 1; j < 32; ++j) {
      const float prod = ba[j] * inv;
      if (prod - std::floor(prod) == 0.5f) {
        ++exact_halfway_count;
      }
    }
  }
  ASSERT_EQ(exact_halfway_count, 16u * 31u);

  for (size_t b = 2; b < 4; ++b) {
    for (size_t i = 0; i < 512; ++i) {
      const int centered = static_cast<int>((b * 131u + i * 17u) % 255u) - 127;
      hidden[b * 512 + i] = static_cast<float>(centered) * 0.37f;
    }
  }

  const std::vector<int32_t> extra_ids = {0, 2, 5, 7};
  for (bool use_int8 : {true, false}) {
    std::vector<float> actual(4 * 8, -FLT_MAX);
    EvaluateMarianExtraShortlistRowsCpu(hidden.data(), 4, head, extra_ids, actual.data(), use_int8);

    // Compute independent scalar reference using explicit IEEE-754 ties-to-even rounding.
    for (size_t b = 0; b < 4; ++b) {
      std::vector<int8_t> ref_q(512, 0);
      std::vector<float> ref_sc(16, 0.0f);
      if (use_int8) {
        for (size_t blk = 0; blk < 16; ++blk) {
          const float* ba = hidden.data() + b * 512 + blk * 32;
          float amax = 0.0f;
          for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(ba[i]));
          ref_sc[blk] = amax > 0.0f ? (amax / 127.0f) : 0.0f;
          const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
          for (size_t i = 0; i < 32; ++i) {
            const int q = RoundHalfToEven(ba[i] * inv);
            ref_q[blk * 32 + i] = static_cast<int8_t>(std::clamp(q, -127, 127));
          }
        }
      }
      for (int32_t tid : extra_ids) {
        float acc = 0.0f;
        for (size_t blk = 0; blk < 16; ++blk) {
          const uint8_t* wb = head.weight_q4.data() + static_cast<size_t>(tid) * 256 + blk * 16;
          if (use_int8) {
            int32_t isum = 0;
            for (size_t bi = 0; bi < 16; ++bi) {
              const int32_t w0 = static_cast<int32_t>(wb[bi] & 0x0Fu) - 8;
              const int32_t w1 = static_cast<int32_t>(wb[bi] >> 4) - 8;
              isum += static_cast<int32_t>(ref_q[blk * 32 + 2 * bi]) * w0 +
                      static_cast<int32_t>(ref_q[blk * 32 + 2 * bi + 1]) * w1;
            }
            acc += static_cast<float>(isum) * (ref_sc[blk] * head.scales[static_cast<size_t>(tid) * 16 + blk]);
          } else {
            const float* af = hidden.data() + b * 512 + blk * 32;
            float bsum = 0.0f;
            for (size_t bi = 0; bi < 16; ++bi) {
              const float w0 = static_cast<float>(static_cast<int>(wb[bi] & 0x0Fu) - 8);
              const float w1 = static_cast<float>(static_cast<int>(wb[bi] >> 4) - 8);
              bsum += af[2 * bi] * w0 + af[2 * bi + 1] * w1;
            }
            acc += bsum * head.scales[static_cast<size_t>(tid) * 16 + blk];
          }
        }
        acc += head.bias[static_cast<size_t>(tid)];
        if (use_int8) {
          EXPECT_FLOAT_EQ(actual[b * 8 + static_cast<size_t>(tid)], acc) << "b=" << b << " tid=" << tid;
        } else {
          const float tol = std::max(1e-4f, std::fabs(acc) * 1e-5f);
          EXPECT_NEAR(actual[b * 8 + static_cast<size_t>(tid)], acc, tol) << "b=" << b << " tid=" << tid;
        }
      }
    }
  }

  // Direct single-block non-canceling check distinguishing ties-to-even (+151 / -151) from
  // ties-away-from-zero (+155 / -155) and truncation (+148 / -148) across positive and negative .5 values.
  MarianExtractedLmHead tie_head;
  tie_head.hidden_size = 32;
  tie_head.vocab_size = 1;
  tie_head.accuracy_level = 4;
  tie_head.weight_q4.assign(16, 0x99);  // Every weight w = +1 (nibble 9 -> 9 - 8 = +1).
  tie_head.scales = {1.0f};

  std::vector<float> tie_hidden(2 * 32, 0.0f);
  tie_hidden[0] = 127.0f;    // Row 0: amax = 127 -> inv = 1.0f; sum = 127 + (0 + 2 + 2 + 4 + 4 + 6 + 6) = 151.
  tie_hidden[32] = -127.0f;  // Row 1: amax = 127 -> inv = 1.0f; sum = -127 + (0 - 2 - 2 - 4 - 4 - 6 - 6) = -151.
  for (int j = 1; j <= 7; ++j) {
    const float half_val = static_cast<float>(j - 1) + 0.5f;
    tie_hidden[static_cast<size_t>(j)] = half_val;
    tie_hidden[32u + static_cast<size_t>(j)] = -half_val;
  }
  const std::vector<int32_t> tie_ids = {0};
  std::vector<float> tie_logits(2, 0.0f);
  EvaluateMarianExtraShortlistRowsCpu(tie_hidden.data(), 2, tie_head, tie_ids, tie_logits.data(), /*use_int8=*/true);
  EXPECT_FLOAT_EQ(tie_logits[0], 151.0f);
  EXPECT_FLOAT_EQ(tie_logits[1], -151.0f);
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

void PbVarint(std::vector<uint8_t>& out, uint64_t v) {
  while (v >= 0x80u) {
    out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
    v >>= 7u;
  }
  out.push_back(static_cast<uint8_t>(v));
}

void PbVarintField(std::vector<uint8_t>& out, uint32_t field, uint64_t v) {
  PbVarint(out, (static_cast<uint64_t>(field) << 3u) | 0u);
  PbVarint(out, v);
}

void PbBytesField(std::vector<uint8_t>& out, uint32_t field, const void* data, size_t len) {
  PbVarint(out, (static_cast<uint64_t>(field) << 3u) | 2u);
  PbVarint(out, len);
  const auto* p = static_cast<const uint8_t*>(data);
  out.insert(out.end(), p, p + len);
}

void PbStrField(std::vector<uint8_t>& out, uint32_t field, std::string_view s) {
  PbBytesField(out, field, s.data(), s.size());
}

std::vector<uint8_t> PbIntAttr(std::string_view name, int64_t val) {
  std::vector<uint8_t> a;
  PbStrField(a, 1, name);
  PbVarintField(a, 3, static_cast<uint64_t>(val));
  PbVarintField(a, 20, 2);
  return a;
}

std::vector<uint8_t> PbNode(
    std::string_view op_type,
    std::initializer_list<std::string_view> inputs,
    std::initializer_list<std::string_view> outputs,
    std::initializer_list<std::vector<uint8_t>> attrs = {},
    std::string_view domain = {}) {
  std::vector<uint8_t> n;
  for (auto s : inputs) PbStrField(n, 1, s);
  for (auto s : outputs) PbStrField(n, 2, s);
  PbStrField(n, 4, op_type);
  for (const auto& a : attrs) PbBytesField(n, 5, a.data(), a.size());
  if (!domain.empty()) PbStrField(n, 7, domain);
  return n;
}

std::vector<uint8_t> PbValueInfo(
    std::string_view name,
    int32_t elem_type,
    std::initializer_list<std::pair<std::string_view, int64_t>> dims) {
  std::vector<uint8_t> shape;
  for (const auto& [sym, val] : dims) {
    std::vector<uint8_t> d;
    if (!sym.empty()) {
      PbStrField(d, 2, sym);
    } else {
      PbVarintField(d, 1, static_cast<uint64_t>(val));
    }
    PbBytesField(shape, 1, d.data(), d.size());
  }
  std::vector<uint8_t> ttype;
  PbVarintField(ttype, 1, static_cast<uint64_t>(elem_type));
  PbBytesField(ttype, 2, shape.data(), shape.size());
  std::vector<uint8_t> tp;
  PbBytesField(tp, 1, ttype.data(), ttype.size());
  std::vector<uint8_t> vi;
  PbStrField(vi, 1, name);
  PbBytesField(vi, 2, tp.data(), tp.size());
  return vi;
}

std::vector<uint8_t> PbInit(
    std::string_view name,
    int32_t elem_type,
    std::initializer_list<int64_t> dims,
    const void* raw,
    size_t byte_len) {
  std::vector<uint8_t> t;
  for (int64_t d : dims) PbVarintField(t, 1, static_cast<uint64_t>(d));
  PbVarintField(t, 2, static_cast<uint64_t>(elem_type));
  PbStrField(t, 8, name);
  PbBytesField(t, 9, raw, byte_len);
  return t;
}

std::vector<uint8_t> PbModel(const std::vector<uint8_t>& graph, bool include_ms_domain) {
  std::vector<uint8_t> m;
  PbVarintField(m, 1, 9);  // ir_version = 9
  PbBytesField(m, 7, graph.data(), graph.size());
  std::vector<uint8_t> op_def;
  PbStrField(op_def, 1, "");
  PbVarintField(op_def, 2, 17);
  PbBytesField(m, 8, op_def.data(), op_def.size());
  if (include_ms_domain) {
    std::vector<uint8_t> op_ms;
    PbStrField(op_ms, 1, "com.microsoft");
    PbVarintField(op_ms, 2, 1);
    PbBytesField(m, 8, op_ms.data(), op_ms.size());
  }
  return m;
}

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(std::string_view prefix_utf8) {
    static std::atomic<uint64_t> counter{0};
    const auto base = std::filesystem::temp_directory_path();
    const auto tick = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    for (uint32_t attempt = 0; attempt < 1024; ++attempt) {
      const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
      const std::string leaf_utf8 =
          std::string(prefix_utf8) + "_" + std::to_string(tick) + "_" + std::to_string(seq);
      const fs::path leaf_fs(leaf_utf8);
      const auto candidate = base / std::filesystem::path(leaf_fs.c_str());
      std::error_code ec;
      if (std::filesystem::create_directories(candidate, ec) && !ec) {
        path = candidate;
        return;
      }
    }
    throw std::runtime_error("ScopedTempDir failed to create a unique directory");
  }
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

void WriteBinary(const std::filesystem::path& p, const void* data, size_t len) {
  std::ofstream out(p, std::ios::binary);
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
}

TEST(MarianShortlistTests, BatchedMarianGeneratorIsolatesPerRowSourceCopyTokens) {
  // Include a non-ASCII UTF-8 character (é = 0xC3 0xA9) to verify Windows UTF-16 <-> UTF-8 model path loading.
  ScopedTempDir dir("oga_marian_shortlist_batch_test_\xC3\xA9");

  // 1. Build minimal encoder.onnx: Cast(input_ids -> float) -> Unsqueeze(axis=2) -> Add(zero_32) -> encoder_outputs
  {
    std::vector<uint8_t> g;
    PbStrField(g, 2, "enc");
    const int64_t axis2 = 2;
    const std::array<float, 32> zero32{};
    auto n_cast = PbNode("Cast", {"input_ids"}, {"f_ids"}, {PbIntAttr("to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)});
    auto n_unsq = PbNode("Unsqueeze", {"f_ids", "unsq_axis"}, {"exp_ids"});
    auto n_add = PbNode("Add", {"exp_ids", "zero32"}, {"encoder_outputs"});
    for (const auto& n : {n_cast, n_unsq, n_add}) PbBytesField(g, 1, n.data(), n.size());
    auto i_axis = PbInit("unsq_axis", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}, &axis2, sizeof(axis2));
    auto i_zero = PbInit("zero32", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, 32}, zero32.data(), sizeof(zero32));
    for (const auto& init : {i_axis, i_zero}) PbBytesField(g, 5, init.data(), init.size());
    auto in0 = PbValueInfo("input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}, {"seq", 0}});
    auto in1 = PbValueInfo("attention_mask", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}, {"seq", 0}});
    for (const auto& in_vi : {in0, in1}) PbBytesField(g, 11, in_vi.data(), in_vi.size());
    auto out0 = PbValueInfo("encoder_outputs", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"batch", 0}, {"seq", 0}, {"", 32}});
    PbBytesField(g, 12, out0.data(), out0.size());
    auto m = PbModel(g, /*include_ms_domain=*/false);
    WriteBinary(dir.path / "encoder.onnx", m.data(), m.size());
  }

  // 2. Build minimal decoder.onnx (hidden=32, vocab=8, bos/pad=7, eos=0):
  //    Step 0 (past_key_values_length == 0): hidden_out = 0 -> logits = lm_bias (tok 5 = +50, tok 3 = +10, eos 0 = +1).
  //    Step 1 (past_key_values_length == 1): hidden_out[0] = 10 -> tok 0 (EOS) gets +701 and terminates both rows.
  {
    std::vector<uint8_t> g;
    PbStrField(g, 2, "dec");
    const int64_t zero_idx = 0;
    std::array<float, 32> zero32{};
    std::array<float, 32> step_scale{};
    step_scale[0] = 10.0f;
    std::vector<uint8_t> w_q4(8 * 16, 0x88);
    w_q4[0] = 0x8F;  // Row 0 (EOS): w0 = +7
    const std::array<float, 8> w_scales{10.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::array<float, 8> lm_bias{1.0f, -10.0f, -10.0f, 10.0f, -10.0f, 50.0f, -10.0f, -10.0f};

    auto n_rnn = PbNode("Add", {"rnn_states_prev", "zero_rnn"}, {"rnn_states"});
    auto n_gath = PbNode("Gather", {"rnn_states_prev", "zero_idx"}, {"slice0"}, {PbIntAttr("axis", 0)});
    auto n_cast = PbNode(
        "Cast", {"past_key_values_length"}, {"step_f"}, {PbIntAttr("to", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)});
    auto n_mul = PbNode("Mul", {"step_f", "step_scale"}, {"step_vec"});
    auto n_hid = PbNode("Add", {"slice0", "step_vec"}, {"hidden_out"});
    auto n_mm = PbNode(
        "MatMulNBits",
        {"hidden_out", "w_q4", "w_scales"},
        {"mm_out"},
        {PbIntAttr("K", 32), PbIntAttr("N", 8), PbIntAttr("bits", 4),
         PbIntAttr("block_size", 32), PbIntAttr("accuracy_level", 4)},
        "com.microsoft");
    auto n_bias = PbNode("Add", {"mm_out", "lm_bias"}, {"logits"});
    for (const auto& n : {n_rnn, n_gath, n_cast, n_mul, n_hid, n_mm, n_bias}) PbBytesField(g, 1, n.data(), n.size());

    auto i_zr = PbInit("zero_rnn", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, 32}, zero32.data(), sizeof(zero32));
    auto i_idx = PbInit("zero_idx", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {}, &zero_idx, sizeof(zero_idx));
    auto i_sc = PbInit("step_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 32}, step_scale.data(), sizeof(step_scale));
    auto i_wq4 = PbInit("w_q4", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {8, 1, 16}, w_q4.data(), w_q4.size());
    auto i_ws = PbInit("w_scales", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8, 1}, w_scales.data(), sizeof(w_scales));
    auto i_b = PbInit("lm_bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 8}, lm_bias.data(), sizeof(lm_bias));
    for (const auto& init : {i_zr, i_idx, i_sc, i_wq4, i_ws, i_b}) PbBytesField(g, 5, init.data(), init.size());

    auto in0 = PbValueInfo("input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}});
    auto in1 = PbValueInfo("encoder_hidden_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"batch", 0}, {"seq", 0}, {"", 32}});
    auto in2 = PbValueInfo("encoder_attention_mask", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}, {"seq", 0}});
    auto in3 = PbValueInfo("rnn_states_prev", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"", 3}, {"batch", 0}, {"", 32}});
    auto in4 = PbValueInfo("past_key_values_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {{"", 1}});
    for (const auto& in_vi : {in0, in1, in2, in3, in4}) PbBytesField(g, 11, in_vi.data(), in_vi.size());

    auto out0 = PbValueInfo("logits", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"batch", 0}, {"", 8}});
    auto out1 = PbValueInfo("rnn_states", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"", 3}, {"batch", 0}, {"", 32}});
    for (const auto& out_vi : {out0, out1}) PbBytesField(g, 12, out_vi.data(), out_vi.size());

    auto m = PbModel(g, /*include_ms_domain=*/true);
    WriteBinary(dir.path / "decoder.onnx", m.data(), m.size());
  }

  const std::string genai_cfg = R"({
    "model": {
      "type": "marian-ssru",
      "vocab_size": 8,
      "bos_token_id": 7,
      "eos_token_id": 0,
      "pad_token_id": 7,
      "context_length": 32,
      "encoder": {
        "filename": "encoder.onnx",
        "hidden_size": 32,
        "head_size": 4,
        "inputs": {"input_ids": "input_ids", "attention_mask": "attention_mask"},
        "outputs": {"encoder_outputs": "encoder_outputs"}
      },
      "decoder": {
        "filename": "decoder.onnx",
        "hidden_size": 32,
        "head_size": 4,
        "session_options": {"provider_options": []},
        "inputs": {
          "input_ids": "input_ids",
          "encoder_hidden_states": "encoder_hidden_states",
          "encoder_attention_mask": "encoder_attention_mask",
          "rnn_states_prev": "rnn_states_prev",
          "past_key_values_length": "past_key_values_length"
        },
        "outputs": {"logits": "logits", "rnn_states": "rnn_states"}
      }
    },
    "search": {
      "do_sample": false,
      "max_length": 16,
      "num_beams": 1,
      "top_k": 1
    }
  })";
  WriteBinary(dir.path / "genai_config.json", genai_cfg.data(), genai_cfg.size());

  // Shortlist retains {0 (EOS), 3, 7 (BOS/PAD)} -> byte 0b10001001 = 0x89 -> base64 "iQ==".
  // Token 5 (bias +50.0 > token 3's +10.0) is outside the shortlist and only allowed when present in that row's source.
  const std::string shortlist_cfg = R"({
    "version": 1,
    "vocab_size": 8,
    "encoding": "bitset_base64_le",
    "include_source_input_ids": true,
    "default": {"active_count": 3, "bitset_b64": "iQ=="},
    "by_prefix_token": {}
  })";
  WriteBinary(dir.path / "vocab_shortlist.json", shortlist_cfg.data(), shortlist_cfg.size());

  const std::string model_dir_utf8 = fs::path{dir.path.native()}.string();
  auto model = CreateModel(GetOrtEnv(), model_dir_utf8.c_str());

  // Mixed batch: Row 0 contains out-of-shortlist token 5; Row 1 contains only shortlisted token 3.
  // Row 0 must copy token 5 (+50), while Row 1 must stay isolated and emit token 3 (+10).
  {
    auto params = CreateGeneratorParams(*model);
    params->search.batch_size = 2;
    auto gen = CreateGenerator(*model, *params);
    const std::array<int32_t, 4> batch_tokens{5, 0, 3, 0};
    gen->AppendTokens(batch_tokens);

    gen->GenerateNextToken();
    const auto step0 = gen->search_->GetNextTokens().CopyDeviceToCpu();
    ASSERT_EQ(step0.size(), 2u);
    EXPECT_EQ(step0[0], 5);
    EXPECT_EQ(step0[1], 3);

    gen->GenerateNextToken();
    EXPECT_TRUE(gen->IsDone());
  }

  // Zero-extra batch: neither row contains out-of-shortlist tokens (need_hidden_out == false).
  {
    auto params = CreateGeneratorParams(*model);
    params->search.batch_size = 2;
    auto gen = CreateGenerator(*model, *params);
    const std::array<int32_t, 4> batch_tokens{3, 0, 3, 7};
    gen->AppendTokens(batch_tokens);

    gen->GenerateNextToken();
    const auto step0 = gen->search_->GetNextTokens().CopyDeviceToCpu();
    ASSERT_EQ(step0.size(), 2u);
    EXPECT_EQ(step0[0], 3);
    EXPECT_EQ(step0[1], 3);

    gen->GenerateNextToken();
    EXPECT_TRUE(gen->IsDone());
  }
}

}  // namespace
}  // namespace Generators
