// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
#include "filesystem.h"
#include "onnxruntime_c_api.h"
#include "ort_genai.h"

namespace {

auto LoadMarianCacheModel(const char* fixture) {
  return OgaModel::Create((std::string(MODEL_PATH "marian-cache/") + fixture).c_str());
}

auto CreateGenerator(OgaModel& model, const std::array<int32_t, 4>& tokens) {
  auto params = OgaGeneratorParams::Create(model);
  params->SetSearchOption("batch_size", 2);
  auto generator = OgaGenerator::Create(model, *params);
  generator->AppendTokens(tokens.data(), tokens.size());
  return generator;
}

void CheckCacheTokens(OgaGenerator& generator, const std::array<int32_t, 4>& tokens,
                      int step, int count = 6, int width = 4) {
  generator.GenerateNextToken();
  for (size_t row = 0; row < 2; ++row) {
    int sum = 0;
    for (int i = 0; i < count; ++i)
      sum += width * (tokens[2 * row] + tokens[2 * row + 1] + 3 * i) * (i + 1);
    const int expected = (sum + step) % 100 + 1;
    ASSERT_EQ(generator.GetSequenceCount(row), 3U + step);
    EXPECT_EQ(generator.GetSequenceData(row)[2 + step], expected);
  }
}

TEST(MarianCacheTests, ValuesPersistAcrossStepsAndGenerators) {
  for (const char* fixture : {"dynamic", "static", "fp16", "uncached"}) {
    SCOPED_TRACE(fixture);
    auto model = LoadMarianCacheModel(fixture);
    const std::array<int32_t, 4> first{2, 3, 4, 5};
    const std::array<int32_t, 4> second{6, 7, 8, 9};
    auto generator1 = CreateGenerator(*model, first);
    auto generator2 = CreateGenerator(*model, second);
    const bool fp16 = std::string(fixture) == "fp16";
    const int count = fp16 ? 3 : 6;
    const int width = fp16 ? 2 : 4;
    for (int step = 0; step < 3; ++step) {
      CheckCacheTokens(*generator1, first, step, count, width);
      CheckCacheTokens(*generator2, second, step, count, width);
    }
    generator1.reset();
    CheckCacheTokens(*generator2, second, 3, count, width);
    auto replacement = CreateGenerator(*model, first);
    CheckCacheTokens(*replacement, first, 0, count, width);
  }
}

TEST(MarianCacheTests, PaddedRowsPreserveParityAfterEarlyEos) {
  auto cached_model = LoadMarianCacheModel("ragged");
  auto uncached_model = LoadMarianCacheModel("ragged-uncached");
  const std::array<std::array<int32_t, 4>, 2> expected{{{65, 0, 127, 127}, {21, 22, 23, 0}}};
  for (bool reversed : {false, true}) {
    SCOPED_TRACE(reversed);
    const std::array<int32_t, 6> tokens = reversed
                                              ? std::array<int32_t, 6>{4, 5, 6, 2, 127, 127}
                                              : std::array<int32_t, 6>{2, 127, 127, 4, 5, 6};
    auto cached_params = OgaGeneratorParams::Create(*cached_model);
    auto uncached_params = OgaGeneratorParams::Create(*uncached_model);
    cached_params->SetSearchOption("batch_size", 2);
    uncached_params->SetSearchOption("batch_size", 2);
    auto cached = OgaGenerator::Create(*cached_model, *cached_params);
    auto uncached = OgaGenerator::Create(*uncached_model, *uncached_params);
    cached->AppendTokens(tokens.data(), tokens.size());
    uncached->AppendTokens(tokens.data(), tokens.size());
    for (size_t step = 0; step < 4; ++step) {
      SCOPED_TRACE(step);
      ASSERT_FALSE(cached->IsDone());
      ASSERT_FALSE(uncached->IsDone());
      cached->GenerateNextToken();
      uncached->GenerateNextToken();
      const auto cached_tokens = cached->GetNextTokens();
      const auto uncached_tokens = uncached->GetNextTokens();
      ASSERT_EQ(cached_tokens.size(), 2U);
      ASSERT_EQ(uncached_tokens.size(), 2U);
      for (size_t row = 0; row < 2; ++row) {
        SCOPED_TRACE(row);
        // The final all-EOS step is not appended to the sequences.
        ASSERT_EQ(cached->GetSequenceCount(row), step == 3 ? 6U : 4U + step);
        ASSERT_EQ(uncached->GetSequenceCount(row), cached->GetSequenceCount(row));
        for (size_t i = 0; i < cached->GetSequenceCount(row); ++i)
          EXPECT_EQ(cached->GetSequenceData(row)[i], uncached->GetSequenceData(row)[i]);
        EXPECT_EQ(cached_tokens[row], expected[reversed ? 1 - row : row][step]);
        EXPECT_EQ(cached_tokens[row], uncached_tokens[row]);
      }
      EXPECT_EQ(cached->IsDone(), step == 3);
      EXPECT_EQ(uncached->IsDone(), step == 3);
    }
  }
}

TEST(MarianCacheTests, GreedyEquivalentSampling) {
  auto model = LoadMarianCacheModel("dynamic");
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("batch_size", 2);
    params->SetSearchOptionBool("do_sample", mode != 0);
    params->SetSearchOption("top_k", mode == 1 ? 1 : 5);
    params->SetSearchOption("temperature", mode == 2 ? 0 : 1);
    auto generator = OgaGenerator::Create(*model, *params);
    const std::array<int32_t, 4> tokens{2, 3, 4, 5};
    generator->AppendTokens(tokens.data(), tokens.size());
    CheckCacheTokens(*generator, tokens, 0);
    CheckCacheTokens(*generator, tokens, 1);
  }
}

TEST(MarianCacheTests, RejectsSamplingAndBeams) {
  auto model = LoadMarianCacheModel("dynamic");
  for (bool sampling : {false, true}) {
    auto params = OgaGeneratorParams::Create(*model);
    params->SetSearchOption("num_beams", sampling ? 1 : 2);
    params->SetSearchOptionBool("do_sample", sampling);
    params->SetSearchOption("top_k", 5);
    EXPECT_THROW(OgaGenerator::Create(*model, *params), std::runtime_error);
  }
}

TEST(MarianCacheTests, GeneratorsHaveIndependentDynamicShapes) {
  auto model = LoadMarianCacheModel("dynamic");
  const std::array<int32_t, 4> batched_tokens{2, 3, 4, 5};
  auto batch = CreateGenerator(*model, batched_tokens);
  auto params = OgaGeneratorParams::Create(*model);
  auto scalar = OgaGenerator::Create(*model, *params);
  const int32_t token = 8;
  scalar->AppendTokens(&token, 1);
  for (int step = 0; step < 3; ++step) {
    CheckCacheTokens(*batch, batched_tokens, step);
    scalar->GenerateNextToken();
    int sum = 0;
    for (int i = 0; i < 6; ++i)
      sum += 4 * (token + 2 * i) * (i + 1);
    ASSERT_EQ(scalar->GetSequenceCount(0), 2U + step);
    EXPECT_EQ(scalar->GetSequenceData(0)[1 + step], (sum + step) % 100 + 1);
  }
}

class MarianCacheContractTests : public testing::TestWithParam<const char*> {};

TEST_P(MarianCacheContractTests, RejectsInvalidInterfaceAtLoad) {
  try {
    auto model = LoadMarianCacheModel(GetParam());
    FAIL() << "Accepted malformed cache interface: " << GetParam();
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("cached_source_projection_0"), std::string::npos) << message;
    if (std::string(GetParam()) == "batch" || std::string(GetParam()) == "source" ||
        std::string(GetParam()) == "width" || std::string(GetParam()) == "rank" ||
        std::string(GetParam()) == "symbols" || std::string(GetParam()) == "static-dynamic") {
      EXPECT_NE(message.find("encoder"), std::string::npos) << message;
      EXPECT_NE(message.find("decoder"), std::string::npos) << message;
      EXPECT_NE(message.find("["), std::string::npos) << message;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    MalformedModels, MarianCacheContractTests,
    testing::Values("missing-output", "missing-input", "wrong-sessions", "encoder-input", "decoder-output",
                    "type", "unsupported-type", "batch", "source", "width", "rank", "symbols", "static-dynamic"));

TEST(MarianCacheTests, ChecksStaticDimensionsBeforeAllocation) {
  auto model = LoadMarianCacheModel("static");
  auto params = OgaGeneratorParams::Create(*model);
  auto generator = OgaGenerator::Create(*model, *params);
  const std::array<int32_t, 2> tokens{2, 3};
  try {
    generator->AppendTokens(tokens.data(), tokens.size());
    generator->GenerateNextToken();
    FAIL() << "Accepted a one-row request for a two-row cache";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("cached_source_projection_0"), std::string::npos) << error.what();
  }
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

TEST(MarianCacheTests, BatchedShortlistIsolatesPerRowSourceCopyTokens) {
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
    const std::array<float, 8> lm_bias{1.0f, -10.0f, -10.0f, 10.0f, -10.0f, 50.0f, 30.0f, -10.0f};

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
  auto model = OgaModel::Create(model_dir_utf8.c_str());

  // Mixed batch: Row 0 contains out-of-shortlist token 5; Row 1 contains only shortlisted token 3.
  // Row 0 must copy token 5 (+50), while Row 1 must stay isolated and emit token 3 (+10).
  {
    auto gen = CreateGenerator(*model, {5, 0, 3, 0});

    gen->GenerateNextToken();
    const auto step0 = gen->GetNextTokens();
    ASSERT_EQ(step0.size(), 2u);
    EXPECT_EQ(step0[0], 5);
    EXPECT_EQ(step0[1], 3);

    gen->GenerateNextToken();
    EXPECT_TRUE(gen->IsDone());
  }

  // Distinct extras in both rows with duplicates: Row 0 has {6, 6} (+30) and must not see Row 1's {5, 5} (+50).
  {
    auto gen = CreateGenerator(*model, {6, 6, 5, 5});

    gen->GenerateNextToken();
    const auto step0 = gen->GetNextTokens();
    ASSERT_EQ(step0.size(), 2u);
    EXPECT_EQ(step0[0], 6);
    EXPECT_EQ(step0[1], 5);

    gen->GenerateNextToken();
    EXPECT_TRUE(gen->IsDone());
  }

  // Zero-extra batch: neither row contains out-of-shortlist tokens (need_hidden_out == false).
  {
    auto gen = CreateGenerator(*model, {3, 0, 3, 7});

    gen->GenerateNextToken();
    const auto step0 = gen->GetNextTokens();
    ASSERT_EQ(step0.size(), 2u);
    EXPECT_EQ(step0[0], 3);
    EXPECT_EQ(step0[1], 3);

    gen->GenerateNextToken();
    EXPECT_TRUE(gen->IsDone());
  }
}

void WriteShortlistLogitsParityModel(
    const std::filesystem::path& dir_path,
    int64_t accuracy_level,
    const std::array<float, 8 * 32>& embed_table,
    const std::vector<uint8_t>& w_q4,
    const std::array<float, 8>& w_scales,
    const std::array<float, 8>& lm_bias,
    bool write_shortlist) {
  {
    std::vector<uint8_t> g;
    PbStrField(g, 2, "enc");
    auto n_gath = PbNode("Gather", {"embed_table", "input_ids"}, {"encoder_outputs"}, {PbIntAttr("axis", 0)});
    PbBytesField(g, 1, n_gath.data(), n_gath.size());
    auto i_emb = PbInit("embed_table", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8, 32}, embed_table.data(), sizeof(embed_table));
    PbBytesField(g, 5, i_emb.data(), i_emb.size());
    auto in0 = PbValueInfo("input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}, {"seq", 0}});
    auto in1 = PbValueInfo("attention_mask", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {{"batch", 0}, {"seq", 0}});
    for (const auto& in_vi : {in0, in1}) PbBytesField(g, 11, in_vi.data(), in_vi.size());
    auto out0 = PbValueInfo("encoder_outputs", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {{"batch", 0}, {"seq", 0}, {"", 32}});
    PbBytesField(g, 12, out0.data(), out0.size());
    auto m = PbModel(g, /*include_ms_domain=*/false);
    WriteBinary(dir_path / "encoder.onnx", m.data(), m.size());
  }
  {
    std::vector<uint8_t> g;
    PbStrField(g, 2, "dec");
    const int64_t zero_idx = 0;
    const std::array<float, 32> zero32{};
    auto n_rnn = PbNode("Add", {"rnn_states_prev", "zero_rnn"}, {"rnn_states"});
    auto n_hid = PbNode("Gather", {"encoder_hidden_states", "zero_idx"}, {"hidden_out"}, {PbIntAttr("axis", 1)});
    auto n_mm = PbNode(
        "MatMulNBits",
        {"hidden_out", "w_q4", "w_scales"},
        {"mm_out"},
        {PbIntAttr("K", 32), PbIntAttr("N", 8), PbIntAttr("bits", 4),
         PbIntAttr("block_size", 32), PbIntAttr("accuracy_level", accuracy_level)},
        "com.microsoft");
    auto n_bias = PbNode("Add", {"mm_out", "lm_bias"}, {"logits"});
    for (const auto& n : {n_rnn, n_hid, n_mm, n_bias}) PbBytesField(g, 1, n.data(), n.size());

    auto i_zr = PbInit("zero_rnn", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, 32}, zero32.data(), sizeof(zero32));
    auto i_idx = PbInit("zero_idx", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {}, &zero_idx, sizeof(zero_idx));
    auto i_wq4 = PbInit("w_q4", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {8, 1, 16}, w_q4.data(), w_q4.size());
    auto i_ws = PbInit("w_scales", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {8, 1}, w_scales.data(), sizeof(w_scales));
    auto i_b = PbInit("lm_bias", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 8}, lm_bias.data(), sizeof(lm_bias));
    for (const auto& init : {i_zr, i_idx, i_wq4, i_ws, i_b}) PbBytesField(g, 5, init.data(), init.size());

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
    WriteBinary(dir_path / "decoder.onnx", m.data(), m.size());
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
  WriteBinary(dir_path / "genai_config.json", genai_cfg.data(), genai_cfg.size());

  if (write_shortlist) {
    const std::string shortlist_cfg = R"({
      "version": 1,
      "vocab_size": 8,
      "encoding": "bitset_base64_le",
      "include_source_input_ids": true,
      "default": {"active_count": 3, "bitset_b64": "iQ=="},
      "by_prefix_token": {}
    })";
    WriteBinary(dir_path / "vocab_shortlist.json", shortlist_cfg.data(), shortlist_cfg.size());
  }
}

float ComputeFp32Block32Logit(const float* row_a, const uint8_t* w_row, float w_scale, float bias) {
  float bsum = 0.0f;
  for (size_t bi = 0; bi < 16; ++bi) {
    const float w0 = static_cast<float>(static_cast<int>(w_row[bi] & 0x0Fu) - 8);
    const float w1 = static_cast<float>(static_cast<int>(w_row[bi] >> 4) - 8);
    bsum += row_a[2 * bi] * w0 + row_a[2 * bi + 1] * w1;
  }
  return bsum * w_scale + bias;
}

float ComputeSymmetricInt8Block32Logit(const float* row_a, const uint8_t* w_row, float w_scale, float bias) {
  float amax = 0.0f;
  for (size_t i = 0; i < 32; ++i) {
    amax = std::max(amax, std::fabs(row_a[i]));
  }
  const float sa = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
  std::array<int32_t, 32> q{};
  for (size_t i = 0; i < 32; ++i) {
    q[i] = std::clamp(static_cast<int32_t>(std::nearbyint(row_a[i] * inv)), -127, 127);
  }
  int32_t isum = 0;
  for (size_t bi = 0; bi < 16; ++bi) {
    const int32_t w0 = static_cast<int32_t>(w_row[bi] & 0x0Fu) - 8;
    const int32_t w1 = static_cast<int32_t>(w_row[bi] >> 4) - 8;
    isum += q[2 * bi] * w0 + q[2 * bi + 1] * w1;
  }
  return static_cast<float>(isum) * (sa * w_scale) + bias;
}

TEST(MarianCacheTests, ShortlistSourceCopyLogitsMatchUnshortlistedAndRoundingModes) {
  // 1. Verify exact .5 ties-to-even and non-default IEEE-754 rounding modes via public GetLogits() when ORT runs INT8
  //    quantization (or 135.25 / -135.25 on CPUs where ORT MatMulNBits falls back to FP32):
  //    Row 0 (tok 5): {+127, +0.5, +1.5, +2.5, +3.5, +0.25} -> INT8 nearest-even 135, downward 133, upward 138.
  //    Row 1 (tok 6): {-127, -0.5, -1.5, -2.5, -3.5, -0.25} -> INT8 nearest-even -135, downward -138, upward -133.
  std::array<float, 8 * 32> tie_embed{};
  tie_embed[5 * 32 + 0] = 127.0f;
  tie_embed[5 * 32 + 1] = 0.5f;
  tie_embed[5 * 32 + 2] = 1.5f;
  tie_embed[5 * 32 + 3] = 2.5f;
  tie_embed[5 * 32 + 4] = 3.5f;
  tie_embed[5 * 32 + 5] = 0.25f;
  tie_embed[6 * 32 + 0] = -127.0f;
  tie_embed[6 * 32 + 1] = -0.5f;
  tie_embed[6 * 32 + 2] = -1.5f;
  tie_embed[6 * 32 + 3] = -2.5f;
  tie_embed[6 * 32 + 4] = -3.5f;
  tie_embed[6 * 32 + 5] = -0.25f;

  std::vector<uint8_t> unit_w_q4(8 * 16, 0x88);
  std::fill_n(unit_w_q4.data() + 5 * 16, 16, uint8_t{0x99});
  std::fill_n(unit_w_q4.data() + 6 * 16, 16, uint8_t{0x99});
  const std::array<float, 8> unit_scales{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  const std::array<float, 8> zero_bias{};

  ScopedTempDir tie_dir("oga_marian_sl_ties");
  WriteShortlistLogitsParityModel(tie_dir.path, /*accuracy_level=*/4, tie_embed, unit_w_q4, unit_scales, zero_bias, /*write_shortlist=*/true);
  auto tie_model = OgaModel::Create(fs::path{tie_dir.path.native()}.string().c_str());

  const auto eval_tie_pair = [&]() {
    auto gen = CreateGenerator(*tie_model, {5, 0, 6, 0});
    auto tensor = gen->GetLogits();
    const auto* logits = static_cast<const float*>(tensor->Data());
    return std::make_pair(logits[0 * 8 + 5], logits[1 * 8 + 6]);
  };

  const auto nearest = eval_tie_pair();
  const bool runtime_uses_int8 = (nearest.first != 135.25f);
  if (!runtime_uses_int8) {
    EXPECT_FLOAT_EQ(nearest.second, -135.25f);
  } else {
    EXPECT_FLOAT_EQ(nearest.first, 135.0f);
    EXPECT_FLOAT_EQ(nearest.second, -135.0f);

#if defined(FE_DOWNWARD) && defined(FE_UPWARD)
    struct ScopedRoundingMode {
      int saved{std::fegetround()};
      ~ScopedRoundingMode() { std::fesetround(saved); }
    } restore_round;

    ASSERT_EQ(std::fesetround(FE_DOWNWARD), 0);
    const auto downward = eval_tie_pair();
    EXPECT_FLOAT_EQ(downward.first, 133.0f);
    EXPECT_FLOAT_EQ(downward.second, -138.0f);

    ASSERT_EQ(std::fesetround(FE_UPWARD), 0);
    const auto upward = eval_tie_pair();
    EXPECT_FLOAT_EQ(upward.first, 138.0f);
    EXPECT_FLOAT_EQ(upward.second, -133.0f);
#endif
  }

  // 2. Compare shortlisted extra-token SIMD logits against exact scalar references and unshortlisted OgaModel
  //    for both FP32 (accuracy_level = 0) and INT8 (accuracy_level = 4; note ORT MatMulNBits uses MLAS symmetric
  //    block-32 INT8 on x64 and KleidiAI asymmetric per-row INT8 with BF16 scales on ARM64).
  std::array<float, 8 * 32> embed{};
  for (size_t i = 0; i < 32; ++i) {
    embed[5 * 32 + i] = (static_cast<float>(static_cast<int>((i * 17u + 3u) % 251u) - 125)) * 0.37f;
    embed[6 * 32 + i] = (static_cast<float>(static_cast<int>((i * 29u + 11u) % 251u) - 125)) * 0.23f;
  }
  std::vector<uint8_t> w_q4(8 * 16);
  for (size_t i = 0; i < w_q4.size(); ++i) {
    w_q4[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
  }
  const std::array<float, 8> w_scales{0.5f, 0.25f, -0.3f, 0.75f, 0.1f, 0.45f, -0.65f, 0.2f};
  const std::array<float, 8> lm_bias{-0.5f, 0.0f, 0.25f, 1.0f, -1.5f, 0.75f, -0.25f, 0.5f};

  const float expected_fp32_5 = ComputeFp32Block32Logit(embed.data() + 5 * 32, w_q4.data() + 5 * 16, w_scales[5], lm_bias[5]);
  const float expected_fp32_6 = ComputeFp32Block32Logit(embed.data() + 6 * 32, w_q4.data() + 6 * 16, w_scales[6], lm_bias[6]);
  const float expected_int8_5 = ComputeSymmetricInt8Block32Logit(embed.data() + 5 * 32, w_q4.data() + 5 * 16, w_scales[5], lm_bias[5]);
  const float expected_int8_6 = ComputeSymmetricInt8Block32Logit(embed.data() + 6 * 32, w_q4.data() + 6 * 16, w_scales[6], lm_bias[6]);

  for (int64_t accuracy_level : {int64_t{0}, int64_t{4}}) {
    SCOPED_TRACE(accuracy_level);
    ScopedTempDir sl_dir("oga_marian_sl_logits");
    ScopedTempDir ref_dir("oga_marian_ref_logits");
    WriteShortlistLogitsParityModel(sl_dir.path, accuracy_level, embed, w_q4, w_scales, lm_bias, /*write_shortlist=*/true);
    WriteShortlistLogitsParityModel(ref_dir.path, accuracy_level, embed, w_q4, w_scales, lm_bias, /*write_shortlist=*/false);

    auto sl_model = OgaModel::Create(fs::path{sl_dir.path.native()}.string().c_str());
    auto ref_model = OgaModel::Create(fs::path{ref_dir.path.native()}.string().c_str());
    auto sl_gen = CreateGenerator(*sl_model, {5, 0, 6, 0});
    auto ref_gen = CreateGenerator(*ref_model, {5, 0, 6, 0});

    auto sl_tensor = sl_gen->GetLogits();
    auto ref_tensor = ref_gen->GetLogits();
    const auto* sl_logits = static_cast<const float*>(sl_tensor->Data());
    const auto* ref_logits = static_cast<const float*>(ref_tensor->Data());

    if (accuracy_level == 0) {
      EXPECT_NEAR(sl_logits[0 * 8 + 5], expected_fp32_5, 1e-4f);
      EXPECT_NEAR(sl_logits[1 * 8 + 6], expected_fp32_6, 1e-4f);
      EXPECT_NEAR(sl_logits[0 * 8 + 5], ref_logits[0 * 8 + 5], 1e-4f);
      EXPECT_NEAR(sl_logits[1 * 8 + 6], ref_logits[1 * 8 + 6], 1e-4f);
    } else {
      const float expected_5 = runtime_uses_int8 ? expected_int8_5 : expected_fp32_5;
      const float expected_6 = runtime_uses_int8 ? expected_int8_6 : expected_fp32_6;
      EXPECT_NEAR(sl_logits[0 * 8 + 5], expected_5, 1e-4f);
      EXPECT_NEAR(sl_logits[1 * 8 + 6], expected_6, 1e-4f);
      EXPECT_NEAR(sl_logits[0 * 8 + 5], ref_logits[0 * 8 + 5], 4.0f);
      EXPECT_NEAR(sl_logits[1 * 8 + 6], ref_logits[1 * 8 + 6], 4.0f);
    }
    EXPECT_FLOAT_EQ(sl_logits[0 * 8 + 6], -FLT_MAX);
    EXPECT_FLOAT_EQ(sl_logits[1 * 8 + 5], -FLT_MAX);
  }
}

}  // namespace
