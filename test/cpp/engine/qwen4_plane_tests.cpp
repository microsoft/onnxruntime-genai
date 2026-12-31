// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#if defined(ORTGENAI_TEST_CUDA_GRAPHS)
#include <cuda_runtime_api.h>
#endif

#include "block_drafter.h"
#include "config.h"
#include "logging.h"
#include "models/qwen4_graph.h"
#include "models/qwen4_graph_plane.h"
#include "models/qwen4_replay_geometry.h"
#include "process_thread_count.h"
#include "qwen4_plane/qwen4_parallel_pool.h"
#include "qwen4_plane/qwen4_sample_noise.h"
#include "scoped-environment-variable.h"

#if !defined(QWEN4_GRAPH_NO_POSIX)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace Generators::test {

namespace {

std::filesystem::path MakeScratchDir(const std::string& suffix) {
  const auto dir = std::filesystem::temp_directory_path() / ("genai_qwen4_graph_" + suffix);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir);
  return dir;
}

std::filesystem::path WriteFile(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out{path, std::ios::binary};
  out << text;
  return path;
}

std::string WithCrlfLines(const std::string& text) {
  std::string crlf;
  for (const char c : text) {
    if (c == '\n') crlf += '\r';
    crlf += c;
  }
  return crlf;
}

// Runs `check` on `text`, whose lines end in LF, and on the same text with CRLF lines: a package that was built on Windows has
// them, and a text stream leaves the '\r' on every line unless the platform is Windows itself.
void ForLfAndCrlfLines(const std::string& text, const std::function<void(const std::string&)>& check) {
  {
    SCOPED_TRACE("LF lines");
    check(text);
  }
  {
    SCOPED_TRACE("CRLF lines");
    check(WithCrlfLines(text));
  }
}

constexpr const char* kValidPleTable =
    "qwen4_ple_table 1\n"
    "n_heads 2\n"
    "head_dim 4\n"
    "heads_per_ngram 1\n"
    "eos 7\n"
    "scale 0.5\n"
    "mult 1 2 3 0\n"
    "vocab 11 13\n"
    "offset 0 11\n"
    "shard ple/a.safetensors 128 11\n"
    "shard ple/b.safetensors 0 13\n";

// The stubs serve the mapping tests, which run wherever the loader maps files (POSIX and Windows); they are guarded like
// those tests so that no build is left with an unused helper.
#if !defined(QWEN4_GRAPH_NO_POSIX)
struct StubPlaneState {
  static inline std::vector<void*> registered_ptrs;
  static inline std::vector<unsigned> registered_flags;
  static inline std::vector<void*> unregistered_ptrs;
  static inline bool fail_get_device_pointer = false;
  static inline bool fail_second_shard_registration = false;
  static inline bool fail_readonly_registration = false;
  static inline int readonly_registration_error = 801;
  static inline bool fail_unregister = false;
  static constexpr uintptr_t kDeviceOffset = 0x100000u;

  // The embedding exports record their calls; the gather returns gather_error.
  struct GatherCall {
    const void* table;
    long long table_rows;
    int format;
    int n;
    int width;
  };
  static inline std::vector<GatherCall> gather_calls;
  static inline std::vector<std::pair<int, int>> legacy_gather_calls;  // (rows, width)
  static inline int gather_error = 0;

  static void Reset() {
    registered_ptrs.clear();
    registered_flags.clear();
    unregistered_ptrs.clear();
    fail_get_device_pointer = false;
    fail_second_shard_registration = false;
    fail_readonly_registration = false;
    readonly_registration_error = 801;
    fail_unregister = false;
    gather_calls.clear();
    legacy_gather_calls.clear();
    gather_error = 0;
  }

  static const char* ErrorString(int) { return "stub error"; }
  static int HostRegister(void* ptr, size_t, unsigned flags) {
    if (fail_readonly_registration && (flags & 8u) != 0) return readonly_registration_error;
    if (fail_second_shard_registration && !registered_ptrs.empty()) return 1;
    registered_ptrs.push_back(ptr);
    registered_flags.push_back(flags);
    return 0;
  }
  static int HostUnregister(void* ptr) {
    unregistered_ptrs.push_back(ptr);
    return fail_unregister ? 1 : 0;
  }
  static int HostGetDevicePointer(void** dev_ptr, void* host_ptr, unsigned) {
    if (fail_get_device_pointer) {
      return 1;
    }
    *dev_ptr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(host_ptr) + kDeviceOffset);
    return 0;
  }
  static int EmbedGather(void*, const void* table, long long table_rows, int format, const void*, void*, int n, int width) {
    gather_calls.push_back({table, table_rows, format, n, width});
    return gather_error;
  }
  static void LegacyEmbedRows(void*, const void*, const void*, void*, int rows, int width) {
    legacy_gather_calls.emplace_back(rows, width);
  }
};

void InitStubPlane(Qwen4Plane& plane) {
  StubPlaneState::Reset();
  plane.error_string = &StubPlaneState::ErrorString;
  plane.host_register = &StubPlaneState::HostRegister;
  plane.host_unregister = &StubPlaneState::HostUnregister;
  plane.host_get_device_pointer = &StubPlaneState::HostGetDevicePointer;
}
#endif

// The stubs of a plane library from before the INT8 formats (only the BF16 embed_rows, no capabilities) and of one built from
// this source (embed_gather and every capability).
void InitLegacyStubPlane(Qwen4Plane& plane) {
  InitStubPlane(plane);
  plane.embed_rows = &StubPlaneState::LegacyEmbedRows;
  plane.library_path = "legacy/libqwen4_plane.so";
}

void InitCurrentStubPlane(Qwen4Plane& plane) {
  InitStubPlane(plane);
  plane.embed_rows = &StubPlaneState::LegacyEmbedRows;
  plane.embed_gather = &StubPlaneState::EmbedGather;
  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  plane.library_path = "current/libqwen4_plane.so";
}

// Runs `action`, which has to fail with the diagnostic of a missing plane capability that names the capability, what required
// it and the library.
template <typename Action>
void ExpectMissingCapability(Action&& action, const std::string& capability, const std::string& required_by,
                             const std::string& library) {
  try {
    action();
    ADD_FAILURE() << "expected the missing plane capability " << capability << " to be refused";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("requires the plane capability " + capability), std::string::npos) << message;
    EXPECT_NE(message.find(required_by), std::string::npos) << message;
    EXPECT_NE(message.find(library), std::string::npos) << message;
  }
}

// The PLE table description with INT8 shards (a negative scale) instead of FP8 shards.
std::string Int8PleTable() {
  std::string text = kValidPleTable;
  const std::string fp8_scale = "scale 0.5";
  text.replace(text.find(fp8_scale), fp8_scale.size(), "scale -0.5");
  return text;
}

// kValidPleTable with `scale_line` in place of its scale line (which an empty string removes).
std::string PleTableWithScaleLine(const std::string& scale_line) {
  std::string text = kValidPleTable;
  const std::string fp8_scale = "scale 0.5\n";
  text.replace(text.find(fp8_scale), fp8_scale.size(), scale_line);
  return text;
}

// The PLE table description with GGUF shards of `format` (iq4_nl or q8_0) instead of FP8 shards: the format line selects them
// and takes the place of the scale line, which their blocks do not need, and a head holds five blocks of 32 values.
std::string GgufPleTable(const std::string& format) {
  std::string text = PleTableWithScaleLine("format " + format + "\n");
  const std::string head_dim = "head_dim 4";
  text.replace(text.find(head_dim), head_dim.size(), "head_dim 160");
  return text;
}

std::string Iq4NlPleTable() { return GgufPleTable("iq4_nl"); }

std::string Q8_0PleTable() { return GgufPleTable("q8_0"); }

}  // namespace

// ---- weight pool manifest and QSA constants index --------------------------------------------

TEST(Qwen4WeightPoolManifestTest, ParsesEntriesAndSessions) {
  const auto dir = MakeScratchDir("pool");
  const std::string text =
      "qwen4_weights_pool 1\n"
      "pool 0 16 1000 64 2 4 8 target/w0.safetensors\n"
      "pool 1 2 0 128 3 2 4 8 target/experts.data\n"
      "host_pool 2 16 4096 512 2 16 16 target/embed.safetensors\n"
      "session target model.embed.weight 2\n"
      "session target experts.w 1\n"
      "session dense model.embed.weight 2\n"
      "session mtp head.w 0\n"
      "session drafter head.w 0\n";
  ForLfAndCrlfLines(text, [&](const std::string& lines) {
    const auto manifest = ParseQwen4WeightPoolManifest(WriteFile(dir / "pool.txt", lines));
    ASSERT_EQ(manifest.entries.size(), 3u);
    EXPECT_EQ(manifest.entries[0].dtype, 16);
    EXPECT_EQ(manifest.entries[0].offset, 1000u);
    EXPECT_EQ(manifest.entries[0].length, 64u);
    EXPECT_EQ(manifest.entries[0].shape, (std::vector<int64_t>{4, 8}));
    EXPECT_EQ(manifest.entries[0].file, "target/w0.safetensors");
    EXPECT_EQ(manifest.entries[0].placement, "device");
    EXPECT_FALSE(manifest.entries[0].host_mapped);
    EXPECT_EQ(manifest.entries[1].shape, (std::vector<int64_t>{2, 4, 8}));
    EXPECT_FALSE(manifest.entries[1].host_mapped);
    EXPECT_EQ(manifest.entries[2].file, "target/embed.safetensors");
    EXPECT_EQ(manifest.entries[2].placement, "host_mapped");
    EXPECT_TRUE(manifest.entries[2].host_mapped);
    ASSERT_EQ(manifest.sessions.at("target").size(), 2u);
    EXPECT_EQ(manifest.sessions.at("target")[1], (std::pair<std::string, int>{"experts.w", 1}));
    EXPECT_EQ(manifest.sessions.at("dense").size(), 1u);
    EXPECT_EQ(manifest.sessions.at("mtp").size(), 1u);
    EXPECT_EQ(manifest.sessions.at("drafter").size(), 1u);
    EXPECT_EQ(manifest.sessions.count("head_kv"), 0u);
  });
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4WeightPoolManifestTest, RejectsMalformedManifests) {
  const auto dir = MakeScratchDir("pool_bad");
  const auto parse = [&](const std::string& text) { return ParseQwen4WeightPoolManifest(WriteFile(dir / "p.txt", text)); };
  EXPECT_THROW(ParseQwen4WeightPoolManifest(dir / "missing.txt"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 2\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 1 16 0 8 1 4 a.bin\n"), std::runtime_error);     // ids must start at 0
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 0 16 0 8 1 4 ../a.bin\n"), std::runtime_error);  // escapes the folder
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 0 16 0 8 1 4 /abs/a.bin\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 0 16 0 8 1 4\n"), std::runtime_error);                       // no file
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 0 16 0 8 1 4 a.bin invalid_place\n"), std::runtime_error);   // bad placement
  EXPECT_THROW(parse("qwen4_weights_pool 1\npool 0 16 0 8 1 4 a.bin\nsession t n 1\n"), std::runtime_error);  // unknown id
  EXPECT_NO_THROW(parse("qwen4_weights_pool 1\n"));

  // CRLF lines make none of this acceptable.
  EXPECT_THROW(parse("qwen4_weights_pool 2\r\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 1\r\npool 1 16 0 8 1 4 a.bin\r\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 1\r\npool 0 16 0 8 1 4 ../a.bin\r\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_weights_pool 1\r\npool 0 16 0 8 1 4 a.bin invalid_place\r\n"), std::runtime_error);
  EXPECT_NO_THROW(parse("qwen4_weights_pool 1\r\n"));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4QsaConstantsIndexTest, ParsesTheIndex) {
  const auto dir = MakeScratchDir("qsa");
  const std::string text =
      "qwen4_qsa_consts 1\n"
      "file qsa_consts.bin\n"
      "epsilon 1e-06\n"
      "width 64\n"
      "tensor target cos 0 1024\n"
      "tensor head knorm.0 1024 256\n";
  ForLfAndCrlfLines(text, [&](const std::string& lines) {
    const auto description = ParseQwen4QsaConstantsIndex(WriteFile(dir / "qsa.txt", lines));
    EXPECT_EQ(description.file, "qsa_consts.bin");
    EXPECT_FLOAT_EQ(description.epsilon, 1e-6f);
    EXPECT_EQ(description.width, 64);
    ASSERT_EQ(description.items.size(), 2u);
    EXPECT_EQ(description.items[1].set, "head");
    EXPECT_EQ(description.items[1].name, "knorm.0");
    EXPECT_EQ(description.items[1].offset, 1024u);
    EXPECT_EQ(description.items[1].bytes, 256u);
  });
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "bad.txt", "qwen4_qsa_consts 2\n")), std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "bad2.txt", "qwen4_qsa_consts 1\nfile ../x.bin\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "bad3.txt", "qwen4_qsa_consts 1\nfile x.bin\ntensor target cos 0\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(
                   WriteFile(dir / "bad_eps1.txt", "qwen4_qsa_consts 1\nfile x.bin\nepsilon bad\nwidth 64\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(
                   WriteFile(dir / "bad_eps2.txt", "qwen4_qsa_consts 1\nfile x.bin\nepsilon 0\nwidth 64\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(
                   WriteFile(dir / "bad_width1.txt", "qwen4_qsa_consts 1\nfile x.bin\nepsilon 1e-6\nwidth bad\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(
                   WriteFile(dir / "bad_width2.txt", "qwen4_qsa_consts 1\nfile x.bin\nepsilon 1e-6\nwidth 0\n")),
               std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "missing_meta.txt", "qwen4_qsa_consts 1\nfile x.bin\n")),
               std::runtime_error);

  // CRLF lines make neither a wrong header nor a file outside the model folder acceptable.
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "bad_crlf.txt", "qwen4_qsa_consts 2\r\n")), std::runtime_error);
  EXPECT_THROW(ParseQwen4QsaConstantsIndex(WriteFile(dir / "bad_crlf2.txt", "qwen4_qsa_consts 1\r\nfile ../x.bin\r\n")),
               std::runtime_error);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4TreeQsaConstantsIndexTest, ParsesTheIndexAndChecksTheRotaryRows) {
  const auto dir = MakeScratchDir("tree_qsa");
  const auto index = [](int rows) {
    return "qwen4_tree_qsa_consts 1\nfile tree.bin\nepsilon 1e-06\nwidth 64\nrows " + std::to_string(rows) +
           "\nknorm 3 0\nknorm 7 512\ncos 1024\nsin 2048\n";
  };
  ForLfAndCrlfLines(index(16), [&](const std::string& lines) {
    const auto description = ParseQwen4TreeQsaConstantsIndex(WriteFile(dir / "tree.txt", lines), 16);
    EXPECT_EQ(description.file, "tree.bin");
    EXPECT_FLOAT_EQ(description.epsilon, 1e-6f);
    EXPECT_EQ(description.width, 64);
    EXPECT_EQ(description.rows, 16u);
    EXPECT_EQ(description.cos_offset, 1024u);
    EXPECT_EQ(description.sin_offset, 2048u);
    EXPECT_EQ(description.knorm_offsets, (std::map<int, size_t>{{3, 0}, {7, 512}}));
  });
  // The fourth and last block of 16 to 19 positions starts at row 12.
  const auto thirteen_rows = WriteFile(dir / "thirteen.txt", index(13));
  EXPECT_NO_THROW(ParseQwen4TreeQsaConstantsIndex(thirteen_rows, 19));
  EXPECT_THROW(ParseQwen4TreeQsaConstantsIndex(thirteen_rows, 20), std::runtime_error);
  EXPECT_THROW(ParseQwen4TreeQsaConstantsIndex(WriteFile(dir / "twelve.txt", index(12)), 16), std::runtime_error);

  std::string escaping = index(16);
  escaping.replace(escaping.find("tree.bin"), 8, "../t.bin");
  EXPECT_THROW(ParseQwen4TreeQsaConstantsIndex(WriteFile(dir / "escaping.txt", escaping), 16), std::runtime_error);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4TreeKvRowsTest, RejectsRowsTheGatherCannotCopy) {
  uint8_t base = 0;
  const auto rows = Qwen4TreeKvRows("past_key_values.3.key", &base, {1, 2, 512, 256}, 1);
  EXPECT_EQ(rows.base, &base);
  EXPECT_EQ(rows.row_stride, 256u);
  EXPECT_EQ(rows.row_bytes, 256u);
  EXPECT_EQ(rows.set_count, 2u);
  EXPECT_EQ(rows.set_stride, 512u * 256u);
  EXPECT_EQ(rows.positional, 1u);
  EXPECT_NO_THROW(Qwen4TreeKvRows("float32 side plane", &base, {1, 2, 512, 1}, 4));
  EXPECT_THROW(Qwen4TreeKvRows("float16 side plane", &base, {1, 2, 512, 1}, 2), std::runtime_error);
  EXPECT_THROW(Qwen4TreeKvRows("five heads", &base, {1, 5, 512, 256}, 1), std::runtime_error);
  EXPECT_THROW(Qwen4TreeKvRows("rank 3", &base, {1, 512, 256}, 1), std::runtime_error);
}

// ---- PLE table description -------------------------------------------------------------------

TEST(Qwen4PleDescriptionTest, ParsesAValidTable) {
  const auto dir = MakeScratchDir("ple_valid");
  ForLfAndCrlfLines(kValidPleTable, [&](const std::string& lines) {
    const auto description = ParseQwen4PleDescription(WriteFile(dir / "ple_table.txt", lines));

    EXPECT_EQ(description.format, Qwen4PleFormat::kFp8);
    EXPECT_EQ(description.params.n_heads, 2);
    EXPECT_EQ(description.params.head_dim, 4);
    EXPECT_EQ(description.params.heads_per_ngram, 1);
    EXPECT_EQ(description.params.eos, 7);
    EXPECT_FLOAT_EQ(description.params.scale, 0.5f);
    EXPECT_EQ(description.params.pad_, 0);
    EXPECT_EQ(description.params.mult[2], 3);
    EXPECT_EQ(description.params.vocab[1], 13);
    EXPECT_EQ(description.params.offset[1], 11);
    EXPECT_EQ(description.params.n_shards, 2);
    EXPECT_EQ(Qwen4PleShardRowBytes(description), 4u);
    ASSERT_EQ(description.shards.size(), 2u);
    EXPECT_EQ(description.shards[0].path, "ple/a.safetensors");
    EXPECT_EQ(description.shards[0].offset, 128u);
    EXPECT_EQ(description.shards[1].path, "ple/b.safetensors");
    EXPECT_EQ(description.shards[1].rows, 13);
  });
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, Iq4NlShardsRequireWholeBlocks) {
  const auto dir = MakeScratchDir("ple_iq4_nl_blocks");
  const auto table_path = dir / "ple_table.txt";
  const auto with_head_dim = [](int head_dim) {
    std::string text = Iq4NlPleTable();
    const std::string original = "head_dim 160";
    text.replace(text.find(original), original.size(), "head_dim " + std::to_string(head_dim));
    return text;
  };
  for (const int head_dim : {32, 64, 160}) {
    ForLfAndCrlfLines(with_head_dim(head_dim), [&](const std::string& lines) {
      const auto description = ParseQwen4PleDescription(WriteFile(table_path, lines));
      EXPECT_EQ(description.params.head_dim, head_dim);
      EXPECT_EQ(description.format, Qwen4PleFormat::kIq4Nl);
      EXPECT_EQ(Qwen4PleShardRowBytes(description), static_cast<uint64_t>(head_dim / 32 * 18));
    });
  }
  for (const int head_dim : {1, 31, 33, 63, 159, 161}) {
    ForLfAndCrlfLines(with_head_dim(head_dim), [&](const std::string& lines) {
      EXPECT_THROW(ParseQwen4PleDescription(WriteFile(table_path, lines)), std::runtime_error) << head_dim;
    });
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, Q8_0ShardsRequireWholeBlocks) {
  const auto dir = MakeScratchDir("ple_q8_0_blocks");
  const auto table_path = dir / "ple_table.txt";
  const auto with_head_dim = [](int head_dim) {
    std::string text = Q8_0PleTable();
    const std::string original = "head_dim 160";
    text.replace(text.find(original), original.size(), "head_dim " + std::to_string(head_dim));
    return text;
  };
  for (const int head_dim : {32, 64, 160}) {
    ForLfAndCrlfLines(with_head_dim(head_dim), [&](const std::string& lines) {
      const auto description = ParseQwen4PleDescription(WriteFile(table_path, lines));
      EXPECT_EQ(description.params.head_dim, head_dim);
      EXPECT_EQ(description.format, Qwen4PleFormat::kQ8_0);
      EXPECT_EQ(Qwen4PleShardRowBytes(description), static_cast<uint64_t>(head_dim / 32 * 34));
    });
  }
  for (const int head_dim : {1, 31, 33, 63, 159, 161}) {
    ForLfAndCrlfLines(with_head_dim(head_dim), [&](const std::string& lines) {
      EXPECT_THROW(ParseQwen4PleDescription(WriteFile(table_path, lines)), std::runtime_error) << head_dim;
    });
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

// Parses `text` as the PLE table description at `path`, which has to be refused with a message that contains `expected`.
void ExpectPleTableRefused(const std::filesystem::path& path, const std::string& text, const std::string& expected) {
  try {
    ParseQwen4PleDescription(WriteFile(path, text));
    ADD_FAILURE() << "the PLE table was accepted: " << text;
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find(expected), std::string::npos) << message << ", for the table: " << text;
  }
}

// A scale line of a PLE table description and the scale it holds.
struct PleScaleLine {
  std::string line;
  float scale;
};

}  // namespace

// A table without a format line keeps the meaning it always had: the sign of its scale selects the decoder, so a negative scale
// is the negative of the dequantization scale of INT8 shards, whatever its value. The scales -8 and -20 are no exception, however
// they are written, and nor is a head of 160 values, which five GGUF blocks would fill: only a format line selects a GGUF format.
TEST(Qwen4PleDescriptionTest, WithoutAFormatLineANegativeScaleIsAnInt8Scale) {
  const auto dir = MakeScratchDir("ple_legacy_int8");
  const auto table_path = dir / "ple_table.txt";
  const auto with_head_dim = [](std::string text, int head_dim) {
    const std::string original = "head_dim 4";
    text.replace(text.find(original), original.size(), "head_dim " + std::to_string(head_dim));
    return text;
  };
  // The scale of the INT8 tables of the shipped packages, the scales -8 and -20 and the ones next to them.
  const std::vector<PleScaleLine> scales = {{"scale -0.000703105776\n", -0.000703105776f},
                                            {"scale -0.5\n", -0.5f},
                                            {"scale -7.99\n", -7.99f},
                                            {"scale -8.0\n", -8.0f},
                                            {"scale -8\n", -8.0f},
                                            {"scale -0.8e1\n", -8.0f},
                                            {"scale -8.5\n", -8.5f},
                                            {"scale -20.0\n", -20.0f},
                                            {"scale -2e1\n", -20.0f},
                                            {"scale -20.25\n", -20.25f}};
  for (const PleScaleLine& scale : scales) {
    // Heads of four values, which no GGUF block would allow, and of 160. A format line that says int8 changes nothing.
    for (const int head_dim : {4, 160}) {
      for (const char* format_line : {"", "format int8\n"}) {
        const std::string what = std::string{format_line} + scale.line + "head_dim " + std::to_string(head_dim);
        ForLfAndCrlfLines(with_head_dim(PleTableWithScaleLine(format_line + scale.line), head_dim), [&](const std::string& lines) {
          const auto description = ParseQwen4PleDescription(WriteFile(table_path, lines));
          EXPECT_EQ(description.format, Qwen4PleFormat::kInt8) << what;
          EXPECT_FLOAT_EQ(description.params.scale, scale.scale) << what;
          EXPECT_EQ(description.params.pad_, 0) << what << ": an INT8 table keeps the legacy encoding";
          EXPECT_EQ(Qwen4PleShardRowBytes(description), static_cast<uint64_t>(head_dim))
              << what << ": a row of an INT8 shard is head_dim bytes";
        });
      }
    }
  }

  // Such a table needs the INT8 capability of the plane, and the GGUF ones do not stand in for it.
  const auto description = ParseQwen4PleDescription(WriteFile(table_path, PleTableWithScaleLine("scale -0.000703105776\n")));
  Qwen4Plane int8_only;
  int8_only.capabilities = QWEN4_PLANE_CAP_INT8_PLE;
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(int8_only, description, table_path));
  Qwen4Plane gguf_only;
  gguf_only.capabilities = QWEN4_PLANE_CAP_IQ4_NL_PLE | QWEN4_PLANE_CAP_Q8_0_PLE;
  gguf_only.library_path = "gguf/libqwen4_plane.so";
  ExpectMissingCapability([&] { RequireQwen4PleTableSupported(gguf_only, description, table_path); }, "int8_ple",
                          table_path.string(), gguf_only.library_path);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// A format line names the encoding of the shards, before or after the scale line. FP8 and INT8 keep the scale they are
// dequantized with; the GGUF formats carry a scale in every block, so their scale line is optional and its value, whatever it
// is, is ignored, and the plane learns the format from pad_ rather than from the scale.
TEST(Qwen4PleDescriptionTest, AFormatLineSelectsTheEncodingOfTheShards) {
  const auto dir = MakeScratchDir("ple_format_line");
  const auto table_path = dir / "ple_table.txt";
  const auto parse = [&](const std::string& text) { return ParseQwen4PleDescription(WriteFile(table_path, text)); };

  for (const char* lines : {"format fp8\nscale 0.5\n", "scale 0.5\nformat fp8\n"}) {
    ForLfAndCrlfLines(PleTableWithScaleLine(lines), [&](const std::string& text) {
      const auto description = parse(text);
      EXPECT_EQ(description.format, Qwen4PleFormat::kFp8) << lines;
      EXPECT_FLOAT_EQ(description.params.scale, 0.5f) << lines;
      EXPECT_EQ(description.params.pad_, 0) << lines;
    });
  }
  const std::vector<PleScaleLine> int8_lines = {{"format int8\nscale -0.5\n", -0.5f}, {"scale -0.5\nformat int8\n", -0.5f}};
  for (const PleScaleLine& lines : int8_lines) {
    ForLfAndCrlfLines(PleTableWithScaleLine(lines.line), [&](const std::string& text) {
      const auto description = parse(text);
      EXPECT_EQ(description.format, Qwen4PleFormat::kInt8) << lines.line;
      EXPECT_FLOAT_EQ(description.params.scale, lines.scale) << lines.line;
      EXPECT_EQ(description.params.pad_, 0) << lines.line;
    });
  }

  struct GgufFormat {
    const char* name;
    Qwen4PleFormat format;
    int plane_format;
    uint64_t row_bytes;  // of a head of 160 values
  };
  const std::vector<GgufFormat> gguf_formats = {{"iq4_nl", Qwen4PleFormat::kIq4Nl, QWEN4_PLANE_PLE_FORMAT_IQ4_NL, 5 * 18},
                                                {"q8_0", Qwen4PleFormat::kQ8_0, QWEN4_PLANE_PLE_FORMAT_Q8_0, 5 * 34}};
  for (const GgufFormat& gguf : gguf_formats) {
    // The scale line of a GGUF table is ignored whatever it holds: -20 and -8 are no marks of a format, and 0.5 and 0 are no errors.
    for (const char* scale_line : {"", "scale -20.0\n", "scale -8.0\n", "scale 0.5\n", "scale 0\n"}) {
      ForLfAndCrlfLines(GgufPleTable(gguf.name) + scale_line, [&](const std::string& text) {
        const auto description = parse(text);
        EXPECT_EQ(description.format, gguf.format) << gguf.name << " [" << scale_line << "]";
        EXPECT_FLOAT_EQ(description.params.scale, 1.0f) << gguf.name << " [" << scale_line << "]";
        EXPECT_EQ(description.params.pad_, QWEN4_PLANE_PLE_PAD_OF_FORMAT(gguf.plane_format)) << gguf.name;
        EXPECT_EQ(QWEN4_PLANE_PLE_FORMAT_OF(description.params.pad_), gguf.plane_format) << gguf.name;
        EXPECT_EQ(description.params.pad_ & QWEN4_PLANE_PLE_STAGED, 0) << "staging is decided when the shards are mapped";
        EXPECT_EQ(Qwen4PleShardRowBytes(description), gguf.row_bytes) << gguf.name;
      });
    }
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, RejectsAFormatLineThatIsUnknownRepeatedOrContradictsTheScale) {
  const auto dir = MakeScratchDir("ple_format_errors");
  const auto table_path = dir / "ple_table.txt";

  // The names are fp8, int8, iq4_nl and q8_0, exactly.
  for (const char* name : {"FP8", "Int8", "IQ4_NL", "Q8_0", "q4_0", "iq4_xs", "bf16", "-8.0"}) {
    ExpectPleTableRefused(table_path, PleTableWithScaleLine(std::string{"format "} + name + "\nscale 0.5\n"),
                          "unknown PLE format");
  }
  ExpectPleTableRefused(table_path, PleTableWithScaleLine("format\nscale 0.5\n"), "malformed PLE format line");
  ExpectPleTableRefused(table_path, PleTableWithScaleLine("format fp8 int8\nscale 0.5\n"), "malformed PLE format line");

  // One format line at most, even when a second one agrees with the first.
  ExpectPleTableRefused(table_path, PleTableWithScaleLine("format fp8\nformat fp8\nscale 0.5\n"), "more than one format line");
  ExpectPleTableRefused(table_path, GgufPleTable("q8_0") + "format iq4_nl\n", "more than one format line");

  // FP8 needs a positive scale and INT8 a negative one: a scale of the other sign is the encoding of the other format.
  ExpectPleTableRefused(table_path, PleTableWithScaleLine("format fp8\nscale -0.5\n"),
                        "declares format fp8 but its scale is negative");
  ExpectPleTableRefused(table_path, PleTableWithScaleLine("format int8\nscale 0.5\n"),
                        "declares format int8 but its scale is positive");

  // FP8 and INT8 shards are dequantized with the scale, which has to be there, finite and non-zero.
  for (const char* format : {"fp8", "int8"}) {
    const std::string format_line = std::string{"format "} + format + "\n";
    ExpectPleTableRefused(table_path, PleTableWithScaleLine(format_line), "needs a finite, non-zero scale line");
    for (const char* scale_line : {"scale 0\n", "scale -0.0\n", "scale 1e999\n", "scale abc\n"}) {
      ExpectPleTableRefused(table_path, PleTableWithScaleLine(format_line + scale_line), "malformed PLE scale line");
    }
  }

  // A GGUF table ignores the value of its scale line, but not a scale line that holds no number.
  ExpectPleTableRefused(table_path, GgufPleTable("iq4_nl") + "scale abc\n", "malformed PLE scale line");
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, RejectsMalformedTables) {
  const auto dir = MakeScratchDir("ple_invalid");
  const auto table = dir / "ple_table.txt";
  const auto parse = [&](std::string text) {
    const std::string header = "qwen4_ple_table 1\n";
    if (text.rfind(header, 0) == 0) {
      if (text.find("\nscale ") == std::string::npos) text.insert(header.size(), "scale 0.5\n");
      if (text.find("\nmult ") == std::string::npos) text.insert(header.size(), "mult 1 2 3 0\n");
    }
    return ParseQwen4PleDescription(WriteFile(table, text));
  };
  const auto parse_raw = [&](const std::string& text) { return ParseQwen4PleDescription(WriteFile(table, text)); };

  EXPECT_THROW(ParseQwen4PleDescription(dir / "missing.txt"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 2\n"), std::runtime_error);                         // header
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\n"), std::runtime_error);  // no shards
  EXPECT_THROW(parse("qwen4_ple_table 1\nvocab 1 2\nn_heads 2\n"), std::runtime_error);   // vocab before n_heads
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 33\n"), std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nshard ple/a.bin 0\n"), std::runtime_error);  // rows
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nshard ple/a.bin 0 0\n"), std::runtime_error);

  // Missing scale or mult, or zero/non-finite scale.
  EXPECT_THROW(parse_raw("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nmult 1 2 3 0\n"
                         "vocab 4 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse_raw("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nscale 0.5\n"
                         "vocab 4 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse_raw("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nscale 0\nmult 1 2 3 0\n"
                         "vocab 4 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);

  // Missing vocab/offset, zero/negative vocab, negative/out-of-bounds offset, out-of-range heads_per_ngram, or width > 3072.
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nvocab 0 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nvocab 4 -2\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nvocab 4 4\noffset -1 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 1\nvocab 4 5\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram -1\nvocab 4 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nheads_per_ngram 3\nvocab 4 4\noffset 0 4\nshard ple/a.bin 0 8\n"),
               std::runtime_error);
  EXPECT_THROW(parse("qwen4_ple_table 1\nn_heads 32\nhead_dim 128\nheads_per_ngram 8\n"
                     "vocab 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n"
                     "offset 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n"
                     "shard ple/a.bin 0 4\n"),
               std::runtime_error);

  // Shards must stay inside the model folder.
  for (const char* path : {"../a.bin", "ple/../../a.bin", "/etc/a.bin"}) {
    EXPECT_THROW(parse(std::string("qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nvocab 2 2\noffset 0 2\nshard ") + path +
                       " 0 4\n"),
                 std::runtime_error)
        << path;
  }

  std::string too_many = "qwen4_ple_table 1\nn_heads 2\nhead_dim 4\nvocab 1 1\noffset 0 1\n";
  for (int i = 0; i < 257; ++i) too_many += "shard ple/a.bin 0 1\n";
  EXPECT_THROW(parse(too_many), std::runtime_error);

  // CRLF lines make neither a wrong header nor a shard outside the model folder acceptable.
  EXPECT_NO_THROW(parse_raw(WithCrlfLines(kValidPleTable)));
  EXPECT_THROW(parse_raw("qwen4_ple_table 2\r\n"), std::runtime_error);
  std::string escaping_shard = kValidPleTable;
  escaping_shard.replace(escaping_shard.find("ple/a.safetensors"), std::string{"ple/a.safetensors"}.size(),
                         "../a.safetensors");
  EXPECT_THROW(parse_raw(WithCrlfLines(escaping_shard)), std::runtime_error);

  // Without a format line the scale picks the decoder of the shards (negative: INT8), so a table without a usable one is
  // refused instead of decoding every PLE row to zero or NaN.
  const auto with_scale_line = [&](const std::string& scale_line) {
    std::string text = kValidPleTable;
    const std::string valid = "scale 0.5\n";
    text.replace(text.find(valid), valid.size(), scale_line);
    return ParseQwen4PleDescription(WriteFile(table, text));
  };
  EXPECT_FLOAT_EQ(with_scale_line("scale 0.5\n").params.scale, 0.5f);
  EXPECT_FLOAT_EQ(with_scale_line("scale -0.000703105776\n").params.scale, -0.000703105776f);
  for (const char* scale_line :
       {"", "scale 0\n", "scale -0.0\n", "scale nan\n", "scale inf\n", "scale -inf\n", "scale 1e999\n", "scale abc\n"}) {
    EXPECT_THROW(with_scale_line(scale_line), std::runtime_error) << "[" << scale_line << "]";
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

#if !defined(QWEN4_GRAPH_NO_POSIX)
TEST(Qwen4PleTableTest, Iq4NlShardsUsePackedRowSizesAndRequireCapabilityBeforeMapping) {
#if defined(_WIN32)
  ScopedEnvironmentVariable pin_ple{"ORT_QMOE_WIN_PIN_PLE", "1"};
#endif
  const auto dir = MakeScratchDir("ple_iq4_nl_map");
  std::filesystem::create_directories(dir / "ple");
  const auto table_path = WriteFile(dir / "ple_table.txt", Iq4NlPleTable());

  Qwen4Plane int8;
  InitCurrentStubPlane(int8);
  int8.capabilities &= ~QWEN4_PLANE_CAP_IQ4_NL_PLE;
  ExpectMissingCapability([&] { Qwen4PleTable table{int8, table_path, dir, 64}; }, "iq4_nl_ple", table_path.string(),
                          int8.library_path);
  EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());

  constexpr size_t row_bytes = 160 / 32 * 18;
  WriteFile(dir / "ple" / "a.safetensors", std::string(128 + 11 * row_bytes, 'a'));
  WriteFile(dir / "ple" / "b.safetensors", std::string(13 * row_bytes - 1, 'b'));
  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_THROW((Qwen4PleTable{current, table_path, dir, 64}), std::runtime_error);
  EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  WriteFile(dir / "ple" / "b.safetensors", std::string(13 * row_bytes, 'b'));
  InitCurrentStubPlane(current);
  {
    Qwen4PleTable table{current, table_path, dir, 64};
    // The format reaches the plane in pad_; the pin keeps a Windows table resident, so the staged bit is clear everywhere.
    EXPECT_EQ(table.params.pad_, QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_IQ4_NL));
    EXPECT_FLOAT_EQ(table.params.scale, 1.0f);
    EXPECT_EQ(table.params.head_dim, 160);
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
  }
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleTableTest, Q8_0ShardsUsePackedRowSizesAndRequireCapabilityBeforeMapping) {
#if defined(_WIN32)
  ScopedEnvironmentVariable pin_ple{"ORT_QMOE_WIN_PIN_PLE", "1"};
#endif
  const auto dir = MakeScratchDir("ple_q8_0_map");
  std::filesystem::create_directories(dir / "ple");
  const auto table_path = WriteFile(dir / "ple_table.txt", Q8_0PleTable());

  Qwen4Plane iq4;
  InitCurrentStubPlane(iq4);
  iq4.capabilities &= ~QWEN4_PLANE_CAP_Q8_0_PLE;
  ExpectMissingCapability([&] { Qwen4PleTable table{iq4, table_path, dir, 64}; }, "q8_0_ple", table_path.string(),
                          iq4.library_path);
  EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());

  constexpr size_t row_bytes = 160 / 32 * 34;
  WriteFile(dir / "ple" / "a.safetensors", std::string(128 + 11 * row_bytes, 'a'));
  WriteFile(dir / "ple" / "b.safetensors", std::string(13 * row_bytes - 1, 'b'));
  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_THROW((Qwen4PleTable{current, table_path, dir, 64}), std::runtime_error);
  EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  WriteFile(dir / "ple" / "b.safetensors", std::string(13 * row_bytes, 'b'));
  InitCurrentStubPlane(current);
  {
    Qwen4PleTable table{current, table_path, dir, 64};
    EXPECT_EQ(table.params.pad_, QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0));
    EXPECT_FLOAT_EQ(table.params.scale, 1.0f);
    EXPECT_EQ(table.params.head_dim, 160);
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
  }
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  {
    ScopedEnvironmentVariable unpin_ple{"ORT_QWEN4_PIN_PLE", "0"};
    InitCurrentStubPlane(current);
    {
      Qwen4PleTable table{current, table_path, dir, 64};
      EXPECT_EQ(table.params.pad_,
                QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0) | QWEN4_PLANE_PLE_STAGED);
      EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());
      EXPECT_NE(table.params.shard_ptr[0], nullptr);
      EXPECT_NE(table.params.shard_ptr[1], nullptr);
    }
    EXPECT_TRUE(StubPlaneState::unregistered_ptrs.empty());

    // An explicit staging policy passed by the caller overrides the ambient environment so a single engine decision
    // governs both binding setup and table allocation.
    InitCurrentStubPlane(current);
    {
      Qwen4PleTable table{current, table_path, dir, 64, /*staged=*/false};
      EXPECT_EQ(table.params.pad_, QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0));
      EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
    }
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }
  {
    ScopedEnvironmentVariable force_pin{"ORT_QWEN4_PIN_PLE", "1"};
    InitCurrentStubPlane(current);
    {
      Qwen4PleTable table{current, table_path, dir, 64, /*staged=*/true};
      EXPECT_EQ(table.params.pad_,
                QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0) | QWEN4_PLANE_PLE_STAGED);
      EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());
    }
    EXPECT_TRUE(StubPlaneState::unregistered_ptrs.empty());
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// Drivers that cannot register a read-only mapping (cudaErrorNotSupported for cudaHostRegisterReadOnly, as the Linux
// open kernel modules 580) get private copies of the shards pinned instead of falling back to staged reads.
TEST(Qwen4PleTableTest, PinsPrivateCopiesWhenTheReadOnlyMappingCannotBeRegistered) {
#if defined(_WIN32)
  GTEST_SKIP() << "the private-copy fallback is the POSIX loader's";
#else
  const auto dir = MakeScratchDir("ple_private_copy");
  std::filesystem::create_directories(dir / "ple");
  const auto table_path = WriteFile(dir / "ple_table.txt", kValidPleTable);
  // Shard a: 11 rows of 4 bytes after a 128-byte header; shard b: 13 rows from the start of its file.
  std::string a_bytes = std::string(128, 'h');
  for (int i = 0; i < 44; ++i) a_bytes += static_cast<char>('A' + i % 26);
  const std::string b_bytes(52, 'b');
  WriteFile(dir / "ple" / "a.safetensors", a_bytes);
  WriteFile(dir / "ple" / "b.safetensors", b_bytes);
  Qwen4Plane plane;
  InitStubPlane(plane);
  StubPlaneState::fail_readonly_registration = true;  // 801, then pins without cudaHostRegisterReadOnly succeed
  {
    Qwen4PleTable ple{plane, table_path, dir, 64};
    EXPECT_TRUE(ple.pinned_copy);
    ASSERT_EQ(StubPlaneState::registered_flags, (std::vector<unsigned>{2u, 2u}));
    const std::string expected[2] = {a_bytes.substr(128), b_bytes};
    for (size_t i = 0; i < 2; ++i) {
      const auto* host = static_cast<const unsigned char*>(StubPlaneState::registered_ptrs[i]);
      EXPECT_EQ(ple.params.shard_ptr[i], host + StubPlaneState::kDeviceOffset);
      EXPECT_EQ(std::string(reinterpret_cast<const char*>(host), expected[i].size()), expected[i]) << "shard " << i;
    }
  }
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  std::ifstream a_file(dir / "ple" / "a.safetensors", std::ios::binary);
  EXPECT_EQ(std::string(std::istreambuf_iterator<char>(a_file), {}), a_bytes);  // the copies never write the file

  // Other registration failures (here cudaErrorMemoryAllocation) keep the staged fallback: nothing is copied or pinned.
  StubPlaneState::Reset();
  StubPlaneState::fail_readonly_registration = true;
  StubPlaneState::readonly_registration_error = 2;
  EXPECT_THROW((Qwen4PleTable{plane, table_path, dir, 64}), std::runtime_error);
  EXPECT_TRUE(StubPlaneState::registered_flags.empty());
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
#endif
}

TEST(Qwen4PleTableTest, ValidatesShardFileBoundsAndUsesDevicePointer) {
#if defined(_WIN32)
  // Without the pin the Windows table maps its shards without registering them; the assertions below are about registration.
  ScopedEnvironmentVariable pin_ple{"ORT_QMOE_WIN_PIN_PLE", "1"};
#endif
  const auto dir = MakeScratchDir("ple_map");
  std::filesystem::create_directories(dir / "ple");
  const auto table_path = WriteFile(dir / "ple_table.txt", kValidPleTable);

  // Write shard a with 128 + 11*4 = 172 bytes, but shard b truncated to only 20 bytes (needs 13*4 = 52 bytes).
  WriteFile(dir / "ple" / "a.safetensors", std::string(172, 'a'));
  WriteFile(dir / "ple" / "b.safetensors", std::string(20, 'b'));
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    EXPECT_THROW((Qwen4PleTable{plane, table_path, dir, 64}), std::runtime_error);
    // Shard 0 was registered before shard 1 failed; verify cleanup unregistered shard 0.
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  // Write full shard b (52 bytes) and verify device pointers come from host_get_device_pointer while unregister uses host ptrs.
  WriteFile(dir / "ple" / "b.safetensors", std::string(52, 'b'));
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    {
      Qwen4PleTable ple{plane, table_path, dir, 64};
      ASSERT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
      for (size_t i = 0; i < 2; ++i) {
        const auto expected_dev =
            reinterpret_cast<const unsigned char*>(reinterpret_cast<uintptr_t>(StubPlaneState::registered_ptrs[i]) +
                                                   StubPlaneState::kDeviceOffset);
        EXPECT_EQ(ple.params.shard_ptr[i], expected_dev);
        EXPECT_NE(ple.params.shard_ptr[i], static_cast<const unsigned char*>(StubPlaneState::registered_ptrs[i]));
      }
    }
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  // Also verify Qwen4FileMapping queries host_get_device_pointer and unregisters the host base pointer.
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    {
      Qwen4FileMapping mapping{plane, dir / "ple" / "a.safetensors", true};
      ASSERT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
      EXPECT_EQ(mapping.data(), static_cast<uint8_t*>(StubPlaneState::registered_ptrs[0]));
      EXPECT_EQ(reinterpret_cast<uintptr_t>(mapping.device_data()),
                reinterpret_cast<uintptr_t>(mapping.data()) + StubPlaneState::kDeviceOffset);
    }
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  // Verify Qwen4FileMapping rolls back registration when host_get_device_pointer fails.
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    StubPlaneState::fail_get_device_pointer = true;
    EXPECT_THROW((Qwen4FileMapping{plane, dir / "ple" / "a.safetensors", true}), std::runtime_error);
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  // A relative shard path that resolves through a symlink outside the model root must be rejected before opening/registering.
  {
    const auto outside_dir = MakeScratchDir("ple_outside");
    const auto outside_file = WriteFile(outside_dir / "external.safetensors", std::string(256, 'x'));
    std::error_code sym_ec;
    std::filesystem::remove(dir / "ple" / "b.safetensors", sym_ec);
    std::filesystem::create_symlink(outside_file, dir / "ple" / "b.safetensors", sym_ec);
    if (!sym_ec) {
      Qwen4Plane plane;
      InitStubPlane(plane);
      EXPECT_THROW((Qwen4PleTable{plane, table_path, dir, 64}), std::runtime_error);
      EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
      EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
    }
    std::filesystem::remove_all(outside_dir, sym_ec);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleTableTest, AutomaticPinFailureRollsBackBeforeStagedReads) {
  const auto dir = MakeScratchDir("ple_pin_fallback");
  std::filesystem::create_directories(dir / "ple");
  const auto table = WriteFile(dir / "ple_table.txt", kValidPleTable);
  WriteFile(dir / "ple" / "a.safetensors", std::string(172, 'a'));
  WriteFile(dir / "ple" / "b.safetensors", std::string(52, 'b'));

  Qwen4Plane plane;
  InitStubPlane(plane);
  static auto set_ple_host_params = [](const void*) {};
  static auto unset_ple_host_params = [](const void*) {};
  plane.set_ple_host_params = set_ple_host_params;
  plane.unset_ple_host_params = unset_ple_host_params;
  StubPlaneState::fail_second_shard_registration = true;
  {
    const auto ple = Qwen4PleTable::Load(plane, table, dir, 64, false, true);
    EXPECT_NE(ple->params.pad_ & QWEN4_PLANE_PLE_STAGED, 0);
    EXPECT_EQ(ple->params.shard_ptr[0][0], 'a');
    EXPECT_EQ(ple->params.shard_ptr[1][0], 'b');
    ASSERT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  // Planes without staged-parameter exports must not fall back to unregistered host pointers.
  {
    Qwen4Plane legacy_plane;
    InitStubPlane(legacy_plane);
    legacy_plane.set_ple_host_params = nullptr;
    legacy_plane.unset_ple_host_params = unset_ple_host_params;
    StubPlaneState::fail_second_shard_registration = true;
    EXPECT_THROW(Qwen4PleTable::Load(legacy_plane, table, dir, 64, false, true), std::runtime_error);
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }
  {
    Qwen4Plane partial_plane;
    InitStubPlane(partial_plane);
    partial_plane.set_ple_host_params = set_ple_host_params;
    partial_plane.unset_ple_host_params = nullptr;
    StubPlaneState::fail_second_shard_registration = true;
    EXPECT_THROW(Qwen4PleTable::Load(partial_plane, table, dir, 64, false, true), std::runtime_error);
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  StubPlaneState::Reset();
  StubPlaneState::fail_second_shard_registration = true;
  EXPECT_THROW(Qwen4PleTable::Load(plane, table, dir, 64, false, false), std::runtime_error);
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  StubPlaneState::Reset();
  StubPlaneState::fail_get_device_pointer = true;
  {
    const auto ple = Qwen4PleTable::Load(plane, table, dir, 64, false, true);
    EXPECT_NE(ple->params.pad_ & QWEN4_PLANE_PLE_STAGED, 0);
    EXPECT_EQ(ple->params.shard_ptr[0][0], 'a');
    EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
  }

  StubPlaneState::Reset();
  StubPlaneState::fail_second_shard_registration = true;
  StubPlaneState::fail_unregister = true;
  try {
    Qwen4PleTable::Load(plane, table, dir, 64, false, true);
    ADD_FAILURE() << "Staged fallback must not run after failed unregister";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string_view(error.what()).find("cudaHostUnregister"), std::string_view::npos);
  }
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);
#if defined(_WIN32)
  ASSERT_EQ(StubPlaneState::registered_ptrs.size(), 1u);
  MEMORY_BASIC_INFORMATION memory{};
  ASSERT_NE(VirtualQuery(StubPlaneState::registered_ptrs.front(), &memory, sizeof(memory)), 0u);
  EXPECT_EQ(memory.State, static_cast<DWORD>(MEM_COMMIT));
  if (memory.State == MEM_COMMIT) {
    // The test stub never actually registers the view with CUDA.
    if (memory.Type == MEM_MAPPED) {
      EXPECT_TRUE(UnmapViewOfFile(memory.AllocationBase));
    } else {
      EXPECT_TRUE(VirtualFree(memory.AllocationBase, 0, MEM_RELEASE));
    }
  }
#endif

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

#if !defined(_WIN32)
TEST(Qwen4PleTableTest, LinuxIsStagedReportsAutomaticPinUnlessExplicitlySet) {
  {
    ScopedEnvironmentVariable unset_qwen4{"ORT_QWEN4_PIN_PLE", std::nullopt};
    ScopedEnvironmentVariable unset_qwen38{"ORT_QWEN38_PIN_PLE", std::nullopt};
    bool automatic_pin = false;
    EXPECT_FALSE(Qwen4PleTableIsStaged(&automatic_pin));
    EXPECT_TRUE(automatic_pin);
  }
  {
    ScopedEnvironmentVariable force_pin{"ORT_QWEN4_PIN_PLE", "1"};
    bool automatic_pin = true;
    EXPECT_FALSE(Qwen4PleTableIsStaged(&automatic_pin));
    EXPECT_FALSE(automatic_pin);
  }
  {
    ScopedEnvironmentVariable force_staged{"ORT_QWEN4_PIN_PLE", "0"};
    bool automatic_pin = true;
    EXPECT_TRUE(Qwen4PleTableIsStaged(&automatic_pin));
    EXPECT_FALSE(automatic_pin);
  }
}

TEST(Qwen4FileMappingTest, FallsBackToPrivateWritableMappingWhenReadOnlyRegisterFails) {
  const auto dir = MakeScratchDir("file_map_rw_fallback");
  const auto path = WriteFile(dir / "embed.data", std::string(8192, 'e'));
  Qwen4Plane plane;
  InitStubPlane(plane);
  StubPlaneState::fail_readonly_registration = true;
  {
    Qwen4FileMapping mapping{plane, path, true};
    EXPECT_NE(mapping.data(), nullptr);
    EXPECT_NE(mapping.device_data(), nullptr);
    EXPECT_EQ(mapping.size(), 8192u);
    EXPECT_EQ(mapping.data()[0], static_cast<unsigned char>('e'));
    ASSERT_EQ(StubPlaneState::registered_flags.size(), 1u);
    EXPECT_EQ(StubPlaneState::registered_flags[0], 2u);
  }
  EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs);

  // Unrelated registration failures (e.g., cudaErrorMemoryAllocation = 2) must not trigger MAP_PRIVATE fallback.
  StubPlaneState::Reset();
  StubPlaneState::fail_readonly_registration = true;
  StubPlaneState::readonly_registration_error = 2;
  EXPECT_THROW((Qwen4FileMapping{plane, path, true}), std::runtime_error);
  EXPECT_TRUE(StubPlaneState::registered_flags.empty());

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#endif

// The weight pool registers the page-aligned ranges it uses. A registration of the whole file would make each of them fail with
// cudaErrorHostMemoryAlreadyRegistered, so a mapping that is not asked to register itself registers nothing, whatever the
// environment says.
TEST(Qwen4FileMappingTest, AMappingThatIsNotRegisteredLeavesTheRegistrationToItsOwner) {
  const auto dir = MakeScratchDir("file_map_unregistered");
  const auto path = WriteFile(dir / "pool.data", std::string(8192, 'p'));
  ScopedEnvironmentVariable pin_cpu_pool{"ORTGENAI_PIN_CPU_POOL", "1"};
  Qwen4Plane plane;
  InitStubPlane(plane);
  {
    Qwen4FileMapping mapping{plane, path, false};
    EXPECT_NE(mapping.data(), nullptr);
    EXPECT_EQ(mapping.size(), 8192u);
    EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());
  }
  EXPECT_TRUE(StubPlaneState::unregistered_ptrs.empty());

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#if !defined(_WIN32)
namespace {

std::string numa_log;

// Routes the GenAI logger into `numa_log` and puts the host's logging setup back afterwards.
struct ScopedNumaLogCapture {
  ScopedNumaLogCapture() : previous{g_log} {
    numa_log.clear();
    SetLogCallback([](const char* text, size_t length) { numa_log.append(text, length); });
  }
  ~ScopedNumaLogCapture() {
    SetLogCallback(nullptr);
    g_log = previous;
  }
  LogItems previous;
};

// Runs `prepare` and returns what it wrote to stderr.
std::string StderrDuring(const std::function<void()>& prepare) {
  testing::internal::CaptureStderr();
  try {
    prepare();
  } catch (...) {
    testing::internal::GetCapturedStderr();
    throw;
  }
  return testing::internal::GetCapturedStderr();
}

}  // namespace

// ORT_QMOE_NUMA_DIAGNOSTICS=1 asks for the placement report of a mapping. It reaches the host through the GenAI logger: not at
// all while logging is off, and at the destination the host chose (here a callback) while it is on. Nothing goes to stderr.
TEST(Qwen4FileMappingTest, TheNumaReportOfAMappingGoesThroughTheGenAiLogger) {
  const auto dir = MakeScratchDir("file_map_numa_report");
  const auto path = WriteFile(dir / "pool.data", std::string(8192, 'p'));
  // Audit only: the pages are looked at, neither the thread's memory policy nor any page is changed.
  ScopedEnvironmentVariable interleave{"ORT_QMOE_NUMA_INTERLEAVE", "0"};
  ScopedEnvironmentVariable migrate{"ORT_QMOE_NUMA_MIGRATE", "0"};
  ScopedEnvironmentVariable diagnostics{"ORT_QMOE_NUMA_DIAGNOSTICS", "1"};
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    Qwen4FileMapping mapping{plane, path, false};
    ScopedNumaLogCapture capture;
    const auto prepare = [&] { mapping.PrepareNumaRange(0, mapping.size()); };

    g_log.enabled = false;
    EXPECT_EQ(StderrDuring(prepare), "");
    EXPECT_TRUE(numa_log.empty()) << numa_log;

    g_log.enabled = true;
    EXPECT_EQ(StderrDuring(prepare), "");
    EXPECT_NE(numa_log.find("[QMoE NUMA] file=pool.data offset=0 bytes=8192 "), std::string::npos) << numa_log;
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// An unaligned range makes the NUMA probe fail without touching the thread's memory policy or any page. The failure is a
// warning that the host can silence or redirect, not a line on stderr that it has no say in.
TEST(Qwen4FileMappingTest, ANumaProbeThatFailsIsAWarningTheGenAiLoggerControls) {
  const auto dir = MakeScratchDir("file_map_numa_failure");
  const auto path = WriteFile(dir / "pool.data", std::string(8192, 'p'));
  ScopedEnvironmentVariable interleave{"ORT_QMOE_NUMA_INTERLEAVE", "1"};
  ScopedEnvironmentVariable diagnostics{"ORT_QMOE_NUMA_DIAGNOSTICS", std::nullopt};
  {
    Qwen4Plane plane;
    InitStubPlane(plane);
    Qwen4FileMapping mapping{plane, path, false};
    ScopedNumaLogCapture capture;
    const auto prepare = [&] { mapping.PrepareNumaRange(1, 1); };

    for (const auto& [enabled, warning] : {std::pair{false, true}, std::pair{true, false}}) {
      g_log.enabled = enabled;
      g_log.warning = warning;
      numa_log.clear();
      EXPECT_EQ(StderrDuring(prepare), "") << "enabled=" << enabled << " warning=" << warning;
      EXPECT_TRUE(numa_log.empty()) << "enabled=" << enabled << " warning=" << warning << ": " << numa_log;
    }

    g_log.enabled = true;
    g_log.warning = true;
    EXPECT_EQ(StderrDuring(prepare), "");
    EXPECT_NE(numa_log.find("  warning  "), std::string::npos) << numa_log;
    EXPECT_NE(numa_log.find("[QMoE NUMA] file=pool.data offset=1 bytes=1 "), std::string::npos) << numa_log;

    // A report the host asked for is still delivered when it silenced the warnings; it is an info line then.
    ScopedEnvironmentVariable requested{"ORT_QMOE_NUMA_DIAGNOSTICS", "1"};
    g_log.warning = false;
    numa_log.clear();
    EXPECT_EQ(StderrDuring(prepare), "");
    EXPECT_NE(numa_log.find("  info  "), std::string::npos) << numa_log;
    EXPECT_EQ(numa_log.find("  warning  "), std::string::npos) << numa_log;
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

namespace {

// The shard files that kValidPleTable describes: shard a holds 11 rows of 4 bytes from byte 128, shard b 13 rows from byte 0.
void WritePleShards(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir / "ple");
  WriteFile(dir / "ple" / "a.safetensors", std::string(172, 'a'));
  WriteFile(dir / "ple" / "b.safetensors", std::string(52, 'b'));
}

}  // namespace

// An INT8 PLE package needs a plane that decodes negative-scale shards: a library without that capability would read them as
// FP8, so the table is refused before any shard is mapped, while FP8 packages keep working with it.
TEST(Qwen4PleTableTest, Int8ShardsAreRefusedBeforeAnyShardIsMappedWhenThePlaneLacksTheCapability) {
  const auto dir = MakeScratchDir("ple_int8_map");
  WritePleShards(dir);
  const auto fp8_path = WriteFile(dir / "fp8_table.txt", kValidPleTable);
  const auto int8_path = WriteFile(dir / "int8_table.txt", Int8PleTable());

  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  {
    Qwen4PleTable table{legacy, fp8_path, dir, 64};
    EXPECT_FLOAT_EQ(table.params.scale, 0.5f);
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
  }
  StubPlaneState::Reset();
  ExpectMissingCapability([&] { Qwen4PleTable table{legacy, int8_path, dir, 64}; }, "int8_ple", int8_path.string(),
                          "legacy/libqwen4_plane.so");
  EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());

  Qwen4Plane current;
  InitCurrentStubPlane(current);
  {
    Qwen4PleTable table{current, int8_path, dir, 64};
    EXPECT_FLOAT_EQ(table.params.scale, -0.5f);
    EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// The scales -8 and -20 are INT8 scales like any other negative one: a table with such a scale gets its shards mapped as rows of
// head_dim bytes and the plane gets the scale in the legacy encoding, whether or not the table has a format line that says int8.
TEST(Qwen4PleTableTest, Int8ShardsAtTheScalesMinus8AndMinus20AreMappedAsInt8RowsWithOrWithoutAFormatLine) {
  const auto dir = MakeScratchDir("ple_int8_minus_8_and_20");
  WritePleShards(dir);
  Qwen4Plane current;
  for (const char* scale : {"-8.0", "-20.0"}) {
    for (const char* format_line : {"", "format int8\n"}) {
      InitCurrentStubPlane(current);
      const std::string lines = std::string{format_line} + "scale " + scale + "\n";
      const auto int8_path = WriteFile(dir / "int8_table.txt", PleTableWithScaleLine(lines));
      {
        Qwen4PleTable table{current, int8_path, dir, 64};
        EXPECT_FLOAT_EQ(table.params.scale, std::stof(scale)) << lines;
        EXPECT_EQ(table.params.pad_, 0) << lines;
        EXPECT_EQ(table.params.head_dim, 4) << lines;
        EXPECT_EQ(StubPlaneState::registered_ptrs.size(), 2u) << lines;
      }
      EXPECT_EQ(StubPlaneState::unregistered_ptrs, StubPlaneState::registered_ptrs) << lines;
    }
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#endif
#endif

// ---- plane capabilities and the embedding table ----------------------------------------------

TEST(Qwen4PlaneCapabilityTest, EveryCapabilityIsADistinctBitWithAName) {
  const std::vector<std::pair<unsigned long long, std::string>> capabilities = {
#define QWEN4_TEST_CAPABILITY(bit, name) {bit, name},
      QWEN4_PLANE_CAPABILITIES(QWEN4_TEST_CAPABILITY)
#undef QWEN4_TEST_CAPABILITY
  };
  unsigned long long seen = 0;
  for (const auto& [bit, name] : capabilities) {
    EXPECT_NE(bit, 0ull) << name;
    EXPECT_EQ(bit & (bit - 1ull), 0ull) << name << " is not a single bit";
    EXPECT_EQ(seen & bit, 0ull) << name << " reuses the bit of another capability";
    seen |= bit;
  }
  EXPECT_EQ(seen, QWEN4_PLANE_ALL_CAPABILITIES);
}

TEST(Qwen4PlaneCapabilityTest, DescribesCapabilitiesByName) {
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(0), "none");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_INT8_EMBEDDING), "int8_embedding");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_INT8_PLE), "int8_ple");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH), "negative_pos_add_batch");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_BATCHED_PREP), "batched_prep");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY), "conv_history_first_replay");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_CTX_SLOT_STRIDE), "ctx_slot_stride");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_IQ4_NL_PLE), "iq4_nl_ple");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_Q8_0_PLE), "q8_0_ple");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS), "active_verify_rows");
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_ALL_CAPABILITIES),
            "int8_embedding, int8_ple, negative_pos_add_batch, batched_prep, conv_history_first_replay, "
            "ctx_slot_stride, iq4_nl_ple, q8_0_ple, active_verify_rows, dflash_rule_mode");
  // A bit that this build has no name for is reported, not dropped.
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_INT8_PLE | (1ull << 40)), "int8_ple, unknown bits 0x10000000000");
}

TEST(Qwen4PlaneCapabilityTest, RequireCapabilitiesNamesTheMissingCapabilityWhatRequiredItAndTheLibrary) {
  Qwen4Plane plane;
  plane.library_path = "model/libqwen4_plane.so";
  plane.capabilities = QWEN4_PLANE_CAP_INT8_PLE;

  EXPECT_NO_THROW(plane.RequireCapabilities(0, "a package that needs nothing"));
  EXPECT_NO_THROW(plane.RequireCapabilities(QWEN4_PLANE_CAP_INT8_PLE, "the INT8 PLE table"));

  // Only the capability that is missing is named as missing, and what the library does report is listed.
  try {
    plane.RequireCapabilities(QWEN4_PLANE_CAP_INT8_EMBEDDING | QWEN4_PLANE_CAP_INT8_PLE, "the INT8 package");
    ADD_FAILURE() << "a missing capability must be refused";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("the INT8 package requires the plane capability int8_embedding, which the plane library "
                           "model/libqwen4_plane.so does not provide"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("it reports: int8_ple"), std::string::npos) << message;
  }

  // Every missing capability is named.
  try {
    plane.RequireCapabilities(QWEN4_PLANE_ALL_CAPABILITIES, "the fold package");
    ADD_FAILURE() << "a missing capability must be refused";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("the fold package requires the plane capability int8_embedding, negative_pos_add_batch, "
                           "batched_prep, conv_history_first_replay, ctx_slot_stride, iq4_nl_ple, q8_0_ple, "
                           "active_verify_rows, dflash_rule_mode, which"),
              std::string::npos)
        << message;
  }

  plane.capabilities = 0;  // a library that predates the capabilities export reports none
  ExpectMissingCapability([&] { plane.RequireCapabilities(QWEN4_PLANE_CAP_INT8_PLE, "the INT8 PLE table"); }, "int8_ple",
                          "the INT8 PLE table", "model/libqwen4_plane.so");
}

TEST(Qwen4PlaneCapabilityTest, TheActiveVerifyRowsCapabilityHasTheBitAndGatesSetup) {
  EXPECT_EQ(QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0x100ull);
  EXPECT_NE(QWEN4_PLANE_ALL_CAPABILITIES & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0ull);
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS), "active_verify_rows");
  EXPECT_EQ(QWEN4_PLANE_STATE_MIN_WORDS, QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD + 1);

  auto dummy_select = +[](void*, const void*, const void*, void*, int, int) -> int { return 0; };
  Qwen4Plane legacy_with_select;
  legacy_with_select.dflash_select = dummy_select;
  legacy_with_select.capabilities = QWEN4_PLANE_ALL_CAPABILITIES & ~QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS;
  EXPECT_FALSE(Qwen4PlaneSupportsActiveVerifyRows(legacy_with_select));

  Qwen4Plane missing_select;
  missing_select.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  EXPECT_FALSE(Qwen4PlaneSupportsActiveVerifyRows(missing_select));

  Qwen4Plane capable;
  capable.dflash_select = dummy_select;
  capable.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  EXPECT_TRUE(Qwen4PlaneSupportsActiveVerifyRows(capable));
}

TEST(Qwen4PlaneCapabilityTest, TheSlotStrideCapabilityHasTheBitAndTheNameOfItsContract) {
  EXPECT_EQ(QWEN4_PLANE_CAP_CTX_SLOT_STRIDE, 0x20ull);
  EXPECT_NE(QWEN4_PLANE_ALL_CAPABILITIES & QWEN4_PLANE_CAP_CTX_SLOT_STRIDE, 0ull);
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_CTX_SLOT_STRIDE), "ctx_slot_stride");
  // A library that reports every capability of the generation before it (what the plane of the preceding PR reports) lacks it.
  const unsigned long long before_the_stride =
      QWEN4_PLANE_ALL_CAPABILITIES & (QWEN4_PLANE_CAP_CTX_SLOT_STRIDE - 1ull);
  EXPECT_EQ(before_the_stride, 0x1full);
}

// The host validates what it hands to qwen4_plane_prep_batched, whatever the library does with it: the batch size is an
// explicit argument, never packed into another one, and nothing reaches a library that lacks the entry point or the capability.
namespace {

struct BatchedPrepStub {
  struct Call {
    const void* params;
    int rows;
    int batch;
    const void* state;
  };
  static inline std::vector<Call> calls;
  static inline int result = 0;

  static int Run(void*, const void* params, int rows, int batch, const void*, void*, void*, void*, void*, void*, void*,
                 void* state) {
    calls.push_back({params, rows, batch, state});
    return result;
  }
};

}  // namespace

TEST(Qwen4PlaneBatchedPrepTest, TheHostPassesTheRowsAndTheBatchAsExplicitArguments) {
  Qwen4Plane plane;
  InitCurrentStubPlane(plane);
  plane.prep_batched = &BatchedPrepStub::Run;
  BatchedPrepStub::calls.clear();
  BatchedPrepStub::result = 0;
  int params = 0;
  int state = 0;
  for (int rows = 1; rows <= QWEN4_PLANE_MAX_PREP_ROWS; ++rows) {
    for (int batch = 1; batch <= QWEN4_PLANE_MAX_PREP_BATCH; ++batch) {
      plane.PrepBatched(nullptr, &params, rows, batch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &state);
      ASSERT_FALSE(BatchedPrepStub::calls.empty());
      EXPECT_EQ(BatchedPrepStub::calls.back().rows, rows);
      EXPECT_EQ(BatchedPrepStub::calls.back().batch, batch);
      EXPECT_EQ(BatchedPrepStub::calls.back().params, &params);
      EXPECT_EQ(BatchedPrepStub::calls.back().state, &state);
    }
  }
  EXPECT_EQ(BatchedPrepStub::calls.size(), static_cast<size_t>(QWEN4_PLANE_MAX_PREP_ROWS) * QWEN4_PLANE_MAX_PREP_BATCH);
}

TEST(Qwen4PlaneBatchedPrepTest, TheHostRejectsARowCountOrBatchOutOfRangeBeforeCallingTheLibrary) {
  Qwen4Plane plane;
  InitCurrentStubPlane(plane);
  plane.prep_batched = &BatchedPrepStub::Run;
  BatchedPrepStub::calls.clear();
  BatchedPrepStub::result = 0;
  const auto prep = [&](int rows, int batch) {
    plane.PrepBatched(nullptr, nullptr, rows, batch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  };
  for (const int rows : {-8, -1, 0, QWEN4_PLANE_MAX_PREP_ROWS + 1, 0x108}) {
    EXPECT_THROW(prep(rows, 2), std::invalid_argument) << rows;
  }
  for (const int batch : {-1, 0, QWEN4_PLANE_MAX_PREP_BATCH + 1, 0x200}) {
    EXPECT_THROW(prep(4, batch), std::invalid_argument) << batch;
  }
  EXPECT_TRUE(BatchedPrepStub::calls.empty());
}

TEST(Qwen4PlaneBatchedPrepTest, ALibraryWithoutTheCapabilityOrTheExportIsNeverCalled) {
  Qwen4Plane plane;
  InitCurrentStubPlane(plane);
  plane.prep_batched = &BatchedPrepStub::Run;
  BatchedPrepStub::calls.clear();
  const auto prep = [&] {
    plane.PrepBatched(nullptr, nullptr, 2, 2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  };

  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES & ~QWEN4_PLANE_CAP_BATCHED_PREP;
  ExpectMissingCapability(prep, "batched_prep", "preparing the inputs of several request slots", "current/libqwen4_plane.so");

  // A library of the generation that has prep_batched but writes slot s of ctx_out at word 2 * rows * s: it would put the
  // n-gram context of every slot but the first where SpeculativePrefixCommit does not read it, so it is never called.
  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES & ~QWEN4_PLANE_CAP_CTX_SLOT_STRIDE;
  ExpectMissingCapability(prep, "ctx_slot_stride", "preparing the inputs of several request slots", "current/libqwen4_plane.so");
  EXPECT_TRUE(BatchedPrepStub::calls.empty());

  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  plane.prep_batched = nullptr;  // the bit without the export: a broken library
  EXPECT_THROW(prep(), std::runtime_error);
  EXPECT_TRUE(BatchedPrepStub::calls.empty());
}

TEST(Qwen4PlaneBatchedPrepTest, ACudaErrorOfTheLibraryBecomesAnException) {
  Qwen4Plane plane;
  InitCurrentStubPlane(plane);
  plane.prep_batched = &BatchedPrepStub::Run;
  BatchedPrepStub::calls.clear();
  BatchedPrepStub::result = 1;  // cudaErrorInvalidValue
  try {
    plane.PrepBatched(nullptr, nullptr, 2, 2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    ADD_FAILURE() << "the error of the library was swallowed";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("prep_batched"), std::string::npos) << error.what();
  }
  BatchedPrepStub::result = 0;
}

// ---- the replay descriptor of a convolution state, and the plane capability its layout needs -----------------------------

namespace {

// The replay of the convolution state of one layer as ValidateQwen4ReplayDescriptor sees it: the batch-1 shapes of the slot,
// the state channel-first [channels, history] or history-first [history, channels].
Qwen4ReplayRequest ConvolutionReplayRequest(bool history_first, int64_t channels = 8192, int64_t history = 3,
                                            int capacity = 7) {
  Qwen4ReplayRequest request;
  request.kind = Qwen4ReplayKind::kConvolution;
  request.capacity = capacity;
  request.state = {"past_key_values.5.conv_state",
                   history_first ? std::vector<int64_t>{1, history, channels} : std::vector<int64_t>{1, channels, history},
                   2};
  request.update = {"state_update.5.conv_value", {1, capacity, channels}, 2};
  return request;
}

uint32_t ConvLayoutWord(Qwen4PlaneConvStateLayout layout) { return static_cast<uint32_t>(layout); }

}  // namespace

TEST(Qwen4ConvReplayDescriptorTest, TheLayoutTookTheTailPaddingOfTheDescriptor) {
  // A plane built before the field reads the descriptors at the same stride, and a descriptor that never sets the field is
  // channel-first, which is what such a plane assumes.
  if constexpr (sizeof(void*) == 8) {
    EXPECT_EQ(sizeof(Qwen4StateReplayDesc), 152u);
    EXPECT_EQ(offsetof(Qwen4StateReplayDesc, kind), 144u);
    EXPECT_EQ(offsetof(Qwen4StateReplayDesc, layout), 148u);
  }
  const Qwen4StateReplayDesc zeroed{};
  EXPECT_EQ(zeroed.layout, ConvLayoutWord(QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST));
  EXPECT_EQ(ConvLayoutWord(QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST), 0u);
  EXPECT_EQ(ConvLayoutWord(QWEN4_PLANE_CONV_STATE_HISTORY_FIRST), 1u);
}

TEST(Qwen4ConvReplayDescriptorTest, TheCapabilityHasTheBitAndTheNameOfItsContract) {
  EXPECT_EQ(QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY, 0x10ull);
  EXPECT_NE(QWEN4_PLANE_ALL_CAPABILITIES & QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY, 0ull);
  EXPECT_EQ(DescribeQwen4PlaneCapabilities(QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY), "conv_history_first_replay");
}

TEST(Qwen4ConvReplayDescriptorTest, AChannelFirstStateNeedsNoCapabilityOfAnyLibrary) {
  Qwen4Plane legacy;  // predates the capabilities export
  InitLegacyStubPlane(legacy);
  Qwen4Plane without_the_layout;  // everything but the history-first replay
  InitCurrentStubPlane(without_the_layout);
  without_the_layout.capabilities = QWEN4_PLANE_ALL_CAPABILITIES & ~QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY;
  Qwen4Plane current;
  InitCurrentStubPlane(current);

  int source = 0;
  int destination = 0;
  int value = 0;
  for (const Qwen4Plane* plane : {&legacy, &without_the_layout, &current}) {
    SCOPED_TRACE(plane->library_path);
    Qwen4StateReplayDesc descriptor{};
    ASSERT_NO_THROW(descriptor = MakeQwen4ConvReplayDescriptor(*plane, ConvolutionReplayRequest(false), &source,
                                                               &destination, &value));
    EXPECT_EQ(descriptor.layout, ConvLayoutWord(QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST));
    EXPECT_EQ(descriptor.kind, 1u);
    EXPECT_EQ(descriptor.channel_count, 8192u);
    EXPECT_EQ(descriptor.state_width, 3u);
    EXPECT_EQ(descriptor.capacity, 7u);
    EXPECT_EQ(descriptor.kept_count, 1u);
    EXPECT_EQ(descriptor.element_size, 2u);
    EXPECT_EQ(descriptor.source_state, &source);
    EXPECT_EQ(descriptor.destination_state, &destination);
    EXPECT_EQ(descriptor.value, &value);
  }
}

TEST(Qwen4ConvReplayDescriptorTest, AHistoryFirstStateNeedsTheCapabilityAndTheErrorNamesIt) {
  int source = 0;
  int destination = 0;
  int value = 0;
  const auto make = [&](const Qwen4Plane& plane) {
    return MakeQwen4ConvReplayDescriptor(plane, ConvolutionReplayRequest(true), &source, &destination, &value);
  };

  Qwen4Plane without_the_layout;
  InitCurrentStubPlane(without_the_layout);
  without_the_layout.capabilities = QWEN4_PLANE_ALL_CAPABILITIES & ~QWEN4_PLANE_CAP_CONV_HISTORY_FIRST_REPLAY;
  ExpectMissingCapability([&] { make(without_the_layout); }, "conv_history_first_replay",
                          "the history-first conv state past_key_values.5.conv_state", "current/libqwen4_plane.so");

  // Another capability does not stand in for it, and a library that predates the capabilities export reports none.
  Qwen4Plane batched_prep_only;
  InitCurrentStubPlane(batched_prep_only);
  batched_prep_only.capabilities = QWEN4_PLANE_CAP_BATCHED_PREP | QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH;
  ExpectMissingCapability([&] { make(batched_prep_only); }, "conv_history_first_replay", "past_key_values.5.conv_state",
                          "current/libqwen4_plane.so");
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  ExpectMissingCapability([&] { make(legacy); }, "conv_history_first_replay", "past_key_values.5.conv_state",
                          "legacy/libqwen4_plane.so");

  // A library that has it receives the layout, and every other field is the one of a channel-first descriptor.
  Qwen4Plane current;
  InitCurrentStubPlane(current);
  Qwen4StateReplayDesc descriptor{};
  ASSERT_NO_THROW(descriptor = make(current));
  EXPECT_EQ(descriptor.layout, ConvLayoutWord(QWEN4_PLANE_CONV_STATE_HISTORY_FIRST));
  EXPECT_EQ(descriptor.kind, 1u);
  EXPECT_EQ(descriptor.channel_count, 8192u) << "the channels, not the history";
  EXPECT_EQ(descriptor.state_width, 3u) << "the history, not the channels";
  EXPECT_EQ(descriptor.capacity, 7u);
  EXPECT_EQ(descriptor.kept_count, 1u);
  EXPECT_EQ(descriptor.element_size, 2u);
  EXPECT_EQ(descriptor.source_state, &source);
  EXPECT_EQ(descriptor.destination_state, &destination);
  EXPECT_EQ(descriptor.value, &value);
}

// A state that has as many history steps as channels cannot be told from a channel-first one, so it is replayed as one and
// needs no capability; a history-first state that is not square is told from the channel count of the update.
TEST(Qwen4ConvReplayDescriptorTest, ASquareStateIsChannelFirstAndNeedsNoCapability) {
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  int source = 0;
  int destination = 0;
  int value = 0;
  Qwen4StateReplayDesc descriptor{};
  ASSERT_NO_THROW(descriptor = MakeQwen4ConvReplayDescriptor(legacy, ConvolutionReplayRequest(true, 16, 16, 7), &source,
                                                             &destination, &value));
  EXPECT_EQ(descriptor.layout, ConvLayoutWord(QWEN4_PLANE_CONV_STATE_CHANNEL_FIRST));
  EXPECT_EQ(descriptor.channel_count, 16u);
  EXPECT_EQ(descriptor.state_width, 16u);
}

TEST(Qwen4ConvReplayDescriptorTest, AStateThatDoesNotMatchTheChannelsOfTheUpdateIsRefusedBeforeTheCapability) {
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  Qwen4ReplayRequest request = ConvolutionReplayRequest(true);
  request.state.shape = {1, 100, 3};  // neither dimension is the 8192 channels of the update
  try {
    MakeQwen4ConvReplayDescriptor(legacy, request, nullptr, nullptr, nullptr);
    ADD_FAILURE() << "a state of another channel count was accepted";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("neither the second nor the third dimension"), std::string::npos) << message;
    EXPECT_EQ(message.find("conv_history_first_replay"), std::string::npos) << message;
  }
}

TEST(Qwen4ConvReplayDescriptorTest, OnlyAConvolutionReplayHasAConvolutionDescriptor) {
  Qwen4Plane current;
  InitCurrentStubPlane(current);
  Qwen4ReplayRequest request = ConvolutionReplayRequest(false);
  request.kind = Qwen4ReplayKind::kIndexer;
  EXPECT_THROW(MakeQwen4ConvReplayDescriptor(current, request, nullptr, nullptr, nullptr), std::invalid_argument);
  request.kind = Qwen4ReplayKind::kGatedDeltaNet;
  EXPECT_THROW(MakeQwen4ConvReplayDescriptor(current, request, nullptr, nullptr, nullptr), std::invalid_argument);
}

TEST(Qwen4PleDescriptionTest, Int8ShardsNeedTheInt8PleCapability) {
  const auto dir = MakeScratchDir("ple_int8_capability");
  const auto fp8_path = WriteFile(dir / "fp8_table.txt", kValidPleTable);
  const auto int8_path = WriteFile(dir / "int8_table.txt", Int8PleTable());
  const auto fp8_table = ParseQwen4PleDescription(fp8_path);
  const auto int8_table = ParseQwen4PleDescription(int8_path);
  EXPECT_FLOAT_EQ(fp8_table.params.scale, 0.5f);
  EXPECT_FLOAT_EQ(int8_table.params.scale, -0.5f);

  Qwen4Plane legacy;  // reports no capability
  legacy.library_path = "legacy/libqwen4_plane.so";
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(legacy, fp8_table, fp8_path));
  ExpectMissingCapability([&] { RequireQwen4PleTableSupported(legacy, int8_table, int8_path); }, "int8_ple",
                          int8_path.string(), "legacy/libqwen4_plane.so");

  // INT8 embedding rows do not make INT8 PLE shards decodable.
  Qwen4Plane embedding_only;
  embedding_only.capabilities = QWEN4_PLANE_CAP_INT8_EMBEDDING;
  EXPECT_THROW(RequireQwen4PleTableSupported(embedding_only, int8_table, int8_path), std::runtime_error);

  Qwen4Plane capable;
  capable.capabilities = QWEN4_PLANE_CAP_INT8_PLE;
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(capable, int8_table, int8_path));
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(capable, fp8_table, fp8_path));

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, Iq4NlShardsNeedTheirOwnCapability) {
  const auto dir = MakeScratchDir("ple_iq4_nl_capability");
  const auto table_path = WriteFile(dir / "ple_table.txt", Iq4NlPleTable());
  const auto description = ParseQwen4PleDescription(table_path);

  Qwen4Plane legacy;
  legacy.library_path = "legacy/libqwen4_plane.so";
  for (const unsigned long long capabilities : {0ull, QWEN4_PLANE_CAP_INT8_PLE}) {
    legacy.capabilities = capabilities;
    ExpectMissingCapability([&] { RequireQwen4PleTableSupported(legacy, description, table_path); }, "iq4_nl_ple",
                            table_path.string(), legacy.library_path);
  }

  Qwen4Plane capable;
  capable.capabilities = QWEN4_PLANE_CAP_IQ4_NL_PLE;
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(capable, description, table_path));

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PleDescriptionTest, Q8_0ShardsNeedTheirOwnCapability) {
  const auto dir = MakeScratchDir("ple_q8_0_capability");
  const auto table_path = WriteFile(dir / "ple_table.txt", Q8_0PleTable());
  const auto description = ParseQwen4PleDescription(table_path);

  Qwen4Plane legacy;
  legacy.library_path = "legacy/libqwen4_plane.so";
  for (const unsigned long long capabilities : {0ull, QWEN4_PLANE_CAP_INT8_PLE, QWEN4_PLANE_CAP_IQ4_NL_PLE}) {
    legacy.capabilities = capabilities;
    ExpectMissingCapability([&] { RequireQwen4PleTableSupported(legacy, description, table_path); }, "q8_0_ple",
                            table_path.string(), legacy.library_path);
  }

  Qwen4Plane capable;
  capable.capabilities = QWEN4_PLANE_CAP_Q8_0_PLE;
  EXPECT_NO_THROW(RequireQwen4PleTableSupported(capable, description, table_path));

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4EmbeddingTableTest, SizesBothLayoutsFromTheRowCount) {
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kBf16, 1000, 16), 32000u);
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kInt8, 1000, 16), 20000u);  // 1000 * 16 + 1000 * sizeof(float)
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kInt8, 248320, 36), 248320u * 40u);
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kNone, 1000, 16), 0u);
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kBf16, 0, 16), 0u);
  EXPECT_EQ(Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kInt8, 1000, 0), 0u);
}

TEST(Qwen4EmbeddingTableTest, SelectsTheLayoutOfTheFileForAnyVocabularySize) {
  Qwen4Plane plane;
  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  const std::filesystem::path file = "embedding.onnx.data";
  const auto select = [&](size_t file_bytes, long long rows, long long width) {
    return SelectQwen4EmbeddingFormat(plane, file, file_bytes, rows, width);
  };

  // A vocabulary of 1000 with a width of 16 is 32000 bytes as bfloat16 and 20000 bytes as INT8 rows followed by float scales.
  EXPECT_EQ(select(32000, 1000, 16), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(select(40000, 1000, 16), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(select(20000, 1000, 16), Qwen4EmbeddingFormat::kInt8);
  EXPECT_EQ(select(19999, 1000, 16), Qwen4EmbeddingFormat::kNone);
  EXPECT_EQ(select(0, 1000, 16), Qwen4EmbeddingFormat::kNone);

  // A file between the two sizes is neither layout, in particular not an INT8 table: a bfloat16 table that was cut short
  // would otherwise gather bfloat16 bytes as int8 codes and float scales. Only the alignment of external data is tolerated.
  EXPECT_EQ(select(20000 + kQwen4Int8EmbeddingSlackBytes, 1000, 16), Qwen4EmbeddingFormat::kInt8);
  EXPECT_EQ(select(20000 + kQwen4Int8EmbeddingSlackBytes + 1, 1000, 16), Qwen4EmbeddingFormat::kNone);
  EXPECT_EQ(select(25000, 1000, 16), Qwen4EmbeddingFormat::kNone);
  EXPECT_EQ(select(31999, 1000, 16), Qwen4EmbeddingFormat::kNone);

  // The dimensions of a shipped package: 248320 x 2560 is 636692480 bytes as INT8 rows and 1271398400 bytes as bfloat16, and
  // a bfloat16 table cut to 59 % is not one of them.
  EXPECT_EQ(select(636692480, 248320, 2560), Qwen4EmbeddingFormat::kInt8);
  EXPECT_EQ(select(1271398400, 248320, 2560), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(select(750000000, 248320, 2560), Qwen4EmbeddingFormat::kNone);

  // A vocabulary above the 248320 rows that the plane once assumed.
  const long long large = 248320 + 77;
  const size_t large_bf16 = Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kBf16, large, 8);
  const size_t large_int8 = Qwen4EmbeddingTableBytes(Qwen4EmbeddingFormat::kInt8, large, 8);
  EXPECT_EQ(large_int8, static_cast<size_t>(large) * 12u);
  EXPECT_EQ(select(large_bf16, large, 8), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(select(large_int8, large, 8), Qwen4EmbeddingFormat::kInt8);
  EXPECT_EQ(select(large_int8 - 1, large, 8), Qwen4EmbeddingFormat::kNone);

  // Without a vocabulary size or a hidden size there is no table.
  EXPECT_EQ(select(32000, 0, 16), Qwen4EmbeddingFormat::kNone);
  EXPECT_EQ(select(32000, 1000, 0), Qwen4EmbeddingFormat::kNone);
}

TEST(Qwen4EmbeddingTableTest, AnInt8TableNeedsTheInt8EmbeddingCapability) {
  const std::filesystem::path file = std::filesystem::path{"package"} / "embedding.onnx.data";
  Qwen4Plane legacy;  // reports no capability
  legacy.library_path = "legacy/libqwen4_plane.so";

  // A BF16 table stays usable, and a file that is neither layout is no table at all rather than a capability error.
  EXPECT_EQ(SelectQwen4EmbeddingFormat(legacy, file, 32000, 1000, 16), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(SelectQwen4EmbeddingFormat(legacy, file, 100, 1000, 16), Qwen4EmbeddingFormat::kNone);
  ExpectMissingCapability([&] { SelectQwen4EmbeddingFormat(legacy, file, 20000, 1000, 16); }, "int8_embedding",
                          file.string(), "legacy/libqwen4_plane.so");

  // INT8 PLE shards do not make INT8 embedding rows gatherable.
  Qwen4Plane ple_only;
  ple_only.capabilities = QWEN4_PLANE_CAP_INT8_PLE;
  EXPECT_THROW(SelectQwen4EmbeddingFormat(ple_only, file, 20000, 1000, 16), std::runtime_error);

  Qwen4Plane capable;
  capable.capabilities = QWEN4_PLANE_CAP_INT8_EMBEDDING;
  EXPECT_EQ(SelectQwen4EmbeddingFormat(capable, file, 20000, 1000, 16), Qwen4EmbeddingFormat::kInt8);
}

TEST(Qwen4EmbeddingTableTest, ATableTheGatherCannotAddressIsRefusedAtLoad) {
  Qwen4Plane plane;
  plane.capabilities = QWEN4_PLANE_ALL_CAPABILITIES;
  const std::filesystem::path file = std::filesystem::path{"package"} / "embedding.onnx.data";
  const auto expect_refused = [&](size_t file_bytes, long long rows, long long width, const std::string& reason) {
    try {
      SelectQwen4EmbeddingFormat(plane, file, file_bytes, rows, width);
      ADD_FAILURE() << "expected the table of " << rows << " x " << width << " to be refused";
    } catch (const std::runtime_error& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find(file.string()), std::string::npos) << message;
      EXPECT_NE(message.find("vocab_size " + std::to_string(rows)), std::string::npos) << message;
      EXPECT_NE(message.find("hidden_size " + std::to_string(width)), std::string::npos) << message;
      EXPECT_NE(message.find(reason), std::string::npos) << message;
    }
  };

  // A bfloat16 row is copied in 16-byte vectors: the last 4 values of a row of 12 would be left unwritten.
  expect_refused(2 * 1000 * 12, 1000, 12, "multiple of 8");
  // 1001 x 15 int8 values are 15015 bytes, so the float scales that follow them would not be 4-byte aligned.
  expect_refused(1001 * (15 + 4), 1001, 15, "multiple of 4");
  // A 512 x 8 INT8 table padded from 6144 to 8192 bytes overlaps the 512 x 8 BF16 table size (8192 bytes).
  expect_refused(8192, 512, 8, "ambiguous byte size");
  // A width-4 table has identical BF16 and INT8 byte sizes without padding.
  expect_refused(1000 * 4 * 2, 1000, 4, "ambiguous byte size");

  // What the plane can gather is not refused, and INT8 rows have no vector width.
  EXPECT_EQ(SelectQwen4EmbeddingFormat(plane, file, 2 * 1000 * 16, 1000, 16), Qwen4EmbeddingFormat::kBf16);
  EXPECT_EQ(SelectQwen4EmbeddingFormat(plane, file, 1000 * (12 + 4), 1000, 12), Qwen4EmbeddingFormat::kInt8);
  EXPECT_EQ(SelectQwen4EmbeddingFormat(plane, file, 512 * (8 + 4), 512, 8), Qwen4EmbeddingFormat::kInt8);
  // A table that is cut short is no table, whatever its width.
  EXPECT_EQ(SelectQwen4EmbeddingFormat(plane, file, 2 * 1000 * 12 - 1, 1000, 12), Qwen4EmbeddingFormat::kNone);
}

TEST(Qwen4EmbeddingTableTest, EmbedRowsGathersThroughEmbedGatherWithTheRowCountAndLayoutOfTheTable) {
  Qwen4Plane plane;
  InitCurrentStubPlane(plane);
  int device_table = 0;
  const int64_t ids[2] = {3, 4};
  uint16_t out[2] = {};
  const Qwen4EmbeddingTable bf16{&device_table, 1000, 16, false};
  const Qwen4EmbeddingTable int8{&device_table, 248320 + 77, 8, true};

  plane.EmbedRows(nullptr, bf16, ids, out, 2);
  plane.EmbedRows(nullptr, int8, ids, out, 1);
  ASSERT_EQ(StubPlaneState::gather_calls.size(), 2u);
  EXPECT_EQ(StubPlaneState::gather_calls[0].table, &device_table);
  EXPECT_EQ(StubPlaneState::gather_calls[0].table_rows, 1000);
  EXPECT_EQ(StubPlaneState::gather_calls[0].format, QWEN4_PLANE_EMBEDDING_BF16);
  EXPECT_EQ(StubPlaneState::gather_calls[0].n, 2);
  EXPECT_EQ(StubPlaneState::gather_calls[0].width, 16);
  EXPECT_EQ(StubPlaneState::gather_calls[1].table_rows, 248320 + 77);
  EXPECT_EQ(StubPlaneState::gather_calls[1].format, QWEN4_PLANE_EMBEDDING_INT8_ROW);
  EXPECT_EQ(StubPlaneState::gather_calls[1].n, 1);
  EXPECT_EQ(StubPlaneState::gather_calls[1].width, 8);  // the layout is a format, not a negative width
  EXPECT_TRUE(StubPlaneState::legacy_gather_calls.empty());

  // A CUDA error of the gather is reported.
  StubPlaneState::gather_error = 700;
  EXPECT_THROW(plane.EmbedRows(nullptr, bf16, ids, out, 2), std::runtime_error);
}

TEST(Qwen4EmbeddingTableTest, WithoutEmbedGatherOnlyBf16TablesUseTheLegacyExport) {
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  int device_table = 0;
  const int64_t ids[1] = {0};
  uint16_t out[1] = {};
  const Qwen4EmbeddingTable bf16{&device_table, 1000, 16, false};
  const Qwen4EmbeddingTable int8{&device_table, 1000, 16, true};

  legacy.EmbedRows(nullptr, bf16, ids, out, 1);
  ASSERT_EQ(StubPlaneState::legacy_gather_calls.size(), 1u);
  EXPECT_EQ(StubPlaneState::legacy_gather_calls[0], std::make_pair(1, 16));

  // The legacy export has no INT8 mode: it must never be handed an INT8 table.
  ExpectMissingCapability([&] { legacy.EmbedRows(nullptr, int8, ids, out, 1); }, "int8_embedding", "an INT8 embedding table",
                          "legacy/libqwen4_plane.so");
  EXPECT_EQ(StubPlaneState::legacy_gather_calls.size(), 1u);

  Qwen4Plane bare;  // neither embedding export
  InitStubPlane(bare);
  EXPECT_THROW(bare.EmbedRows(nullptr, bf16, ids, out, 1), std::runtime_error);
}

namespace {

// A model folder to check against a plane library: genai_config.json, the PLE table description and an embedding table file
// for a vocabulary of 1000 and a hidden size of 16. RequireQwen4PackageSupportedByPlane reads nothing else, so there is no
// ONNX graph and no PLE shard.
class Qwen4TestPackage {
 public:
  static constexpr size_t kBf16TableBytes = 1000 * 16 * 2;
  static constexpr size_t kInt8TableBytes = 1000 * 16 + 1000 * 4;  // INT8 rows, then one float scale per row

  static int NextPackageId() {
    static int next_id = 0;
    return next_id++;
  }

  // `fold` makes it a package of the folded MTP stack (model.qwen4_graph.fold.enabled); `max_batch_size` is the number of
  // request slots it configures (model.qwen4_graph.max_batch_size).
  // Each package has its own directory: on Windows the plane library a test loaded from one stays locked, and the next test
  // could not clear the directory of the same name.
  explicit Qwen4TestPackage(bool fold = false, int max_batch_size = 1)
      : dir_{MakeScratchDir(std::string{fold ? "package_support_fold_" : "package_support_"} +
                            (max_batch_size > 1 ? "slots" + std::to_string(max_batch_size) + "_" : "") +
                            std::to_string(NextPackageId()))} {
    std::string fold_stack =
        fold ? R"(,"mtp":{"enabled":true},"fold":{"enabled":true,"head_r2":{"filename":"head_r2.onnx"}})" : "";
    if (max_batch_size > 1) fold_stack += R"(,"max_batch_size":)" + std::to_string(max_batch_size);
    WriteFile(dir_ / "genai_config.json",
              R"({"model":{"type":"qwen4_graph","vocab_size":1000,"context_length":64,
                  "decoder":{"filename":"model.onnx","hidden_size":16,"num_attention_heads":1,"num_hidden_layers":1,
                             "num_key_value_heads":1,"head_size":16},
                  "embedding":{"filename":"embedding.onnx"},
                  "qwen4_graph":{"plane_library":"plane.so","ple_table":"ple_table.txt",
                                  "head":{"filename_s1":"head.onnx","filename_s2":"head2.onnx"})" +
                  fold_stack + R"(}},
                  "search":{"max_length":64}})");
    config_ = std::make_unique<Config>(fs::path{dir_.string()}, std::string_view{});
  }

  ~Qwen4TestPackage() {
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  Qwen4TestPackage(const Qwen4TestPackage&) = delete;
  Qwen4TestPackage& operator=(const Qwen4TestPackage&) = delete;

  // Sets the PLE table description and the size of the embedding table file.
  void Write(const std::string& ple_description, size_t embedding_table_bytes) {
    WriteFile(ple_path(), ple_description);
    WriteFile(embedding_path(), std::string(embedding_table_bytes, '\0'));
  }

  std::filesystem::path ple_path() const { return dir_ / "ple_table.txt"; }
  std::filesystem::path embedding_path() const { return dir_ / "embedding.onnx.data"; }
  std::filesystem::path plane_path() const { return dir_ / "plane.so"; }
  // The library file the model loads from the package: Windows resolves `plane.so` to its `.dll` sibling.
  std::filesystem::path loaded_plane_path() const {
    auto path = plane_path();
#if defined(_WIN32)
    path.replace_extension(".dll");
#endif
    return path;
  }

  // Copies `source_library` into the package folder as `plane.so` (and its Windows `.dll` sibling when needed) unless the
  // copy is there already, and returns a Config whose `decoder.shared_initializers` would fail in
  // `Model::AddSharedInitializers` if the constructor did not run the package capability preflight before
  // `Model::Model`.
  std::unique_ptr<Config> MakeConfigWithLibrary(const std::filesystem::path& source_library) const {
    // The plane library is never unloaded, so a copy that an earlier model of this package mapped stays mapped, and
    // rewriting it in place would corrupt that mapping: an existing copy is kept.
    std::error_code ec;
    std::filesystem::copy_file(source_library, plane_path(), std::filesystem::copy_options::skip_existing, ec);
#if defined(_WIN32)
    auto dll_alias = plane_path();
    dll_alias.replace_extension(".dll");
    std::filesystem::copy_file(source_library, dll_alias, std::filesystem::copy_options::skip_existing, ec);
#endif
    auto cfg = std::make_unique<Config>(fs::path{dir_.string()}, std::string_view{});
    cfg->model.decoder.shared_initializers.push_back({"missing_shared_weight", "missing_shared.bin", "0", "64"});
    return cfg;
  }

  Qwen4EmbeddingFormat Require(const Qwen4Plane& plane) const {
    return RequireQwen4PackageSupportedByPlane(plane, *config_, dir_);
  }

 private:
  std::filesystem::path dir_;
  std::unique_ptr<Config> config_;
};

}  // namespace

// The model constructor runs RequireQwen4PackageSupportedByPlane when it has loaded the plane library: an INT8 package has to
// fail there, before any weight is uploaded or any session is created, and a package of another format has to keep working
// with a library from before the INT8 formats.
TEST(Qwen4PackageSupportTest, AnInt8PleTableNeedsThePleCapabilityAtModelLoad) {
  Qwen4TestPackage package;
  package.Write(Int8PleTable(), Qwen4TestPackage::kBf16TableBytes);
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  ExpectMissingCapability([&] { package.Require(legacy); }, "int8_ple", package.ple_path().string(),
                          "legacy/libqwen4_plane.so");
  EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());

  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_EQ(package.Require(current), Qwen4EmbeddingFormat::kBf16);
}

TEST(Qwen4PackageSupportTest, AnInt8EmbeddingTableNeedsTheEmbeddingCapabilityAtModelLoad) {
  Qwen4TestPackage package;
  package.Write(kValidPleTable, Qwen4TestPackage::kInt8TableBytes);
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  ExpectMissingCapability([&] { package.Require(legacy); }, "int8_embedding", package.embedding_path().string(),
                          "legacy/libqwen4_plane.so");

  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_EQ(package.Require(current), Qwen4EmbeddingFormat::kInt8);
}

TEST(Qwen4PackageSupportTest, EachInt8FormatNeedsItsOwnCapability) {
  Qwen4TestPackage package;
  package.Write(Int8PleTable(), Qwen4TestPackage::kInt8TableBytes);

  Qwen4Plane embedding_only;
  InitCurrentStubPlane(embedding_only);
  embedding_only.capabilities = QWEN4_PLANE_CAP_INT8_EMBEDDING;
  ExpectMissingCapability([&] { package.Require(embedding_only); }, "int8_ple", package.ple_path().string(),
                          "current/libqwen4_plane.so");

  Qwen4Plane ple_only;
  InitCurrentStubPlane(ple_only);
  ple_only.capabilities = QWEN4_PLANE_CAP_INT8_PLE;
  ExpectMissingCapability([&] { package.Require(ple_only); }, "int8_embedding", package.embedding_path().string(),
                          "current/libqwen4_plane.so");

  Qwen4Plane both;
  InitCurrentStubPlane(both);
  EXPECT_EQ(package.Require(both), Qwen4EmbeddingFormat::kInt8);
}

// The folded MTP stack prepares the rows of a verify step with one negative-pos_add call (negative_pos_add_batch). A library
// without it would prepare the first row and leave the others stale, so the model must not load with it.
TEST(Qwen4PackageSupportTest, AFoldedPackageNeedsTheBatchedPrepCapabilityAtModelLoad) {
  Qwen4TestPackage folded{/*fold=*/true};
  folded.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);

  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  ExpectMissingCapability([&] { folded.Require(legacy); }, "negative_pos_add_batch", "model.qwen4_graph.fold",
                          "legacy/libqwen4_plane.so");

  // The INT8 capabilities do not stand in for it.
  Qwen4Plane int8_only;
  InitCurrentStubPlane(int8_only);
  int8_only.capabilities = QWEN4_PLANE_CAP_INT8_EMBEDDING | QWEN4_PLANE_CAP_INT8_PLE;
  ExpectMissingCapability([&] { folded.Require(int8_only); }, "negative_pos_add_batch", "model.qwen4_graph.fold",
                          "current/libqwen4_plane.so");

  Qwen4Plane batch_only;
  InitLegacyStubPlane(batch_only);
  batch_only.capabilities = QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH;
  EXPECT_EQ(folded.Require(batch_only), Qwen4EmbeddingFormat::kBf16);

  // The other capabilities of the package are still required.
  folded.Write(Int8PleTable(), Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { folded.Require(batch_only); }, "int8_ple", folded.ple_path().string(),
                          "legacy/libqwen4_plane.so");

  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_EQ(folded.Require(current), Qwen4EmbeddingFormat::kBf16);
}

// A configuration with several request slots prepares the rows of every slot with qwen4_plane_prep_batched (batched_prep), which
// puts slot s of its ctx_out at word s * QWEN4_PLANE_CTX_WORDS_PER_SLOT (ctx_slot_stride). A library without either must not
// load the model: the rows would otherwise go through the single-slot entry point, which knows nothing of the slot count, or
// the contexts of the slots would be read from the wrong words. A single-slot package of the same library loads.
TEST(Qwen4PackageSupportTest, SeveralRequestSlotsNeedTheBatchedPrepAndSlotStrideCapabilitiesAtModelLoad) {
  Qwen4TestPackage slots{/*fold=*/true, /*max_batch_size=*/2};
  slots.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);

  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  ExpectMissingCapability([&] { slots.Require(legacy); }, "negative_pos_add_batch", "model.qwen4_graph.fold",
                          "legacy/libqwen4_plane.so");

  // A library of the negative_pos_add_batch generation prepares the rows of one slot only.
  Qwen4Plane one_slot_only;
  InitLegacyStubPlane(one_slot_only);
  one_slot_only.capabilities = QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH | QWEN4_PLANE_CAP_INT8_EMBEDDING | QWEN4_PLANE_CAP_INT8_PLE;
  ExpectMissingCapability([&] { slots.Require(one_slot_only); }, "batched_prep, ctx_slot_stride",
                          "model.qwen4_graph.max_batch_size", "legacy/libqwen4_plane.so");

  Qwen4TestPackage single{/*fold=*/true, /*max_batch_size=*/1};
  single.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  EXPECT_EQ(single.Require(one_slot_only), Qwen4EmbeddingFormat::kBf16);

  // A library that has prep_batched but writes slot s of ctx_out at word 2 * rows * s (it predates ctx_slot_stride) is refused
  // too, and only the capability it lacks is named: SpeculativePrefixCommit would read the n-gram contexts of the slots but
  // the first from the wrong words, with no error. One slot never reads another slot's words, so it still loads.
  Qwen4Plane before_the_stride;
  InitLegacyStubPlane(before_the_stride);
  before_the_stride.capabilities = QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH | QWEN4_PLANE_CAP_BATCHED_PREP;
  ExpectMissingCapability([&] { slots.Require(before_the_stride); }, "ctx_slot_stride, which",
                          "model.qwen4_graph.max_batch_size", "legacy/libqwen4_plane.so");
  EXPECT_EQ(single.Require(before_the_stride), Qwen4EmbeddingFormat::kBf16);

  Qwen4Plane with_batched_prep;
  InitLegacyStubPlane(with_batched_prep);
  with_batched_prep.capabilities =
      QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH | QWEN4_PLANE_CAP_BATCHED_PREP | QWEN4_PLANE_CAP_CTX_SLOT_STRIDE;
  EXPECT_EQ(slots.Require(with_batched_prep), Qwen4EmbeddingFormat::kBf16);

  // Every slot count above one needs both, the other capabilities of the package are still required.
  for (int count = 3; count <= QWEN4_PLANE_MAX_PREP_BATCH; ++count) {
    Qwen4TestPackage package{/*fold=*/true, count};
    package.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
    ExpectMissingCapability([&] { package.Require(one_slot_only); }, "batched_prep, ctx_slot_stride", "max_batch_size",
                            "legacy/libqwen4_plane.so");
    ExpectMissingCapability([&] { package.Require(before_the_stride); }, "ctx_slot_stride, which", "max_batch_size",
                            "legacy/libqwen4_plane.so");
    EXPECT_EQ(package.Require(with_batched_prep), Qwen4EmbeddingFormat::kBf16) << count;
  }
  slots.Write(Int8PleTable(), Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { slots.Require(with_batched_prep); }, "int8_ple", slots.ple_path().string(),
                          "legacy/libqwen4_plane.so");

  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_EQ(slots.Require(current), Qwen4EmbeddingFormat::kBf16);
}

// A package without the fold stack never prepares more than one row per call, so it keeps loading with a library from before
// the batch, whatever its formats (the INT8 ones with the capabilities of their own).
TEST(Qwen4PackageSupportTest, PackagesWithoutTheFoldStackNeedNoBatchedPrepCapability) {
  Qwen4TestPackage package;
  package.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  EXPECT_EQ(package.Require(legacy), Qwen4EmbeddingFormat::kBf16);

  Qwen4Plane before_the_batch;
  InitCurrentStubPlane(before_the_batch);
  before_the_batch.capabilities = QWEN4_PLANE_CAP_INT8_EMBEDDING | QWEN4_PLANE_CAP_INT8_PLE;
  package.Write(Int8PleTable(), Qwen4TestPackage::kInt8TableBytes);
  EXPECT_EQ(package.Require(before_the_batch), Qwen4EmbeddingFormat::kInt8);
}

TEST(Qwen4PackageSupportTest, Bf16EmbeddingAndFp8PleTablesStayUsableWithALegacyLibrary) {
  Qwen4TestPackage package;
  package.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  EXPECT_EQ(package.Require(legacy), Qwen4EmbeddingFormat::kBf16);
  EXPECT_TRUE(StubPlaneState::registered_ptrs.empty());
}

TEST(Qwen4PackageSupportTest, AMissingOrTooSmallEmbeddingTableMapsNothingAndNeedsNoCapability) {
  Qwen4TestPackage package;
  package.Write(kValidPleTable, Qwen4TestPackage::kInt8TableBytes - 1);
  Qwen4Plane legacy;
  InitLegacyStubPlane(legacy);
  EXPECT_EQ(package.Require(legacy), Qwen4EmbeddingFormat::kNone);

  std::filesystem::remove(package.embedding_path());
  EXPECT_EQ(package.Require(legacy), Qwen4EmbeddingFormat::kNone);

  // The PLE table is still checked when there is no embedding table.
  WriteFile(package.ple_path(), Int8PleTable());
  ExpectMissingCapability([&] { package.Require(legacy); }, "int8_ple", package.ple_path().string(),
                          "legacy/libqwen4_plane.so");
}

TEST(Qwen4PackageSupportTest, AnUnreadablePleDescriptionFailsAtModelLoad) {
  Qwen4TestPackage package;
  package.Write("not a qwen4 PLE table\n", Qwen4TestPackage::kBf16TableBytes);
  Qwen4Plane current;
  InitCurrentStubPlane(current);
  EXPECT_THROW(package.Require(current), std::runtime_error);
}

#if !defined(QWEN4_GRAPH_NO_POSIX)
namespace {

// Whether the library file is mapped in the process, without loading it.
bool IsLibraryMapped(const std::filesystem::path& path) {
#if defined(_WIN32)
  return GetModuleHandleW(ResolveWindowsSharedLibraryPath(path).wstring().c_str()) != nullptr;
#else
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (handle == nullptr) return false;
  dlclose(handle);
  return true;
#endif
}

}  // namespace
#endif

#if defined(ORTGENAI_TEST_QWEN4_LEGACY_PLANE_LIB_PATH) && !defined(QWEN4_GRAPH_NO_POSIX)
// The fixture library stands for a plane library built before the INT8 embedding table and INT8 PLE shards (see
// qwen4_legacy_plane_lib.cpp): the loader has to accept it, since BF16 and FP8 packages work with it, and a package that
// needs a capability it lacks has to fail with a diagnostic when the model is loaded.
class Qwen4LegacyPlaneLibraryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    library_path_ = std::filesystem::path{ORTGENAI_TEST_QWEN4_LEGACY_PLANE_LIB_PATH};
    plane_ = std::make_unique<Qwen4Plane>(library_path_);
  }

  std::filesystem::path library_path_;
  std::unique_ptr<Qwen4Plane> plane_;
};

// An attached plane library is never unloaded: unloading a library that has launched CUDA kernels and loading it again crashed
// the CUDA runtime, so the loader that follows shares the copy that is still mapped.
TEST_F(Qwen4LegacyPlaneLibraryTest, TheLibraryStaysMappedWhenItsLoaderIsDestroyed) {
  ASSERT_TRUE(IsLibraryMapped(library_path_));
  plane_.reset();
  EXPECT_TRUE(IsLibraryMapped(library_path_)) << "the destructor unloaded the plane library";

  const Qwen4Plane again{library_path_};
  EXPECT_EQ(again.abi_version(), QWEN4_PLANE_ABI_VERSION);
}

TEST_F(Qwen4LegacyPlaneLibraryTest, LoadsWithoutTheOptionalExportsAndReportsNoCapabilities) {
  EXPECT_EQ(plane_->abi_version(), QWEN4_PLANE_ABI_VERSION);
  EXPECT_EQ(plane_->capabilities, 0ull);
  EXPECT_TRUE(plane_->embed_gather == nullptr);
  EXPECT_TRUE(plane_->dflash_select_req == nullptr);
  EXPECT_TRUE(plane_->embed_rows != nullptr);
  EXPECT_FALSE(plane_->SupportsMultiGpu());
  EXPECT_EQ(std::filesystem::path{plane_->library_path}, library_path_);
}

TEST_F(Qwen4LegacyPlaneLibraryTest, Bf16EmbeddingPackagesStayUsable) {
  constexpr long long kVocab = 1025;
  std::vector<uint16_t> table(static_cast<size_t>(kVocab) * 8);  // a vocabulary of 1025 with a width of 8
  for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint16_t>(0x3F00 + (i & 0xFF));
  const std::vector<int64_t> ids = {2, 0};
  std::vector<uint16_t> out(2 * 8, 0xDEAD);

  ASSERT_EQ(SelectQwen4EmbeddingFormat(*plane_, "embedding.onnx.data", table.size() * sizeof(uint16_t), kVocab, 8),
            Qwen4EmbeddingFormat::kBf16);
  const Qwen4EmbeddingTable bf16{table.data(), kVocab, 8, false};
  plane_->EmbedRows(nullptr, bf16, ids.data(), out.data(), 2);
  EXPECT_TRUE(std::equal(out.begin(), out.begin() + 8, table.begin() + 16));
  EXPECT_TRUE(std::equal(out.begin() + 8, out.end(), table.begin()));
}

TEST_F(Qwen4LegacyPlaneLibraryTest, Int8EmbeddingPackagesAreRefusedAtLoadAndNeverGathered) {
  const std::filesystem::path file = std::filesystem::path{"package"} / "embedding.onnx.data";
  // A vocabulary of 1000 with a width of 16 as INT8 rows and float scales is 20000 bytes; as bfloat16 it would be 32000.
  ExpectMissingCapability([&] { SelectQwen4EmbeddingFormat(*plane_, file, 20000, 1000, 16); }, "int8_embedding",
                          file.string(), library_path_.string());

  // Gathering it anyway would make the legacy export return without writing the rows: it is refused instead.
  std::vector<uint16_t> out(16, 0xDEAD);
  const int64_t id = 5;
  const Qwen4EmbeddingTable int8{out.data(), 1000, 16, true};
  ExpectMissingCapability([&] { plane_->EmbedRows(nullptr, int8, &id, out.data(), 1); }, "int8_embedding",
                          "an INT8 embedding table", library_path_.string());
  EXPECT_EQ(out, std::vector<uint16_t>(16, 0xDEAD));
}

TEST_F(Qwen4LegacyPlaneLibraryTest, ModelPackagesAreCheckedAgainstTheLibraryAtModelLoad) {
  Qwen4TestPackage package;
  package.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  EXPECT_EQ(package.Require(*plane_), Qwen4EmbeddingFormat::kBf16);

  package.Write(Int8PleTable(), Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { package.Require(*plane_); }, "int8_ple", package.ple_path().string(),
                          library_path_.string());
  // Also cover the real Qwen4GraphModel constructor: preflight must fail with the missing-capability diagnostic before
  // Model::Model runs EnsureDeviceOrtInit or AddSharedInitializers. The model prefers the built-in plane when that one supports
  // the package, so the packaged library is forced here.
  Generators::test::ScopedEnvironmentVariable packaged_plane{"ORT_QWEN4_USE_PACKAGED_PLANE", std::string{"1"}};
  ExpectMissingCapability(
      [&] { Qwen4GraphModel model{package.MakeConfigWithLibrary(library_path_), GetOrtEnv()}; }, "int8_ple",
      package.ple_path().filename().string(), package.loaded_plane_path().filename().string());

  package.Write(kValidPleTable, Qwen4TestPackage::kInt8TableBytes);
  ExpectMissingCapability([&] { package.Require(*plane_); }, "int8_embedding", package.embedding_path().string(),
                          library_path_.string());
  ExpectMissingCapability(
      [&] { Qwen4GraphModel model{package.MakeConfigWithLibrary(library_path_), GetOrtEnv()}; }, "int8_embedding",
      package.embedding_path().filename().string(), package.loaded_plane_path().filename().string());
}

// The folded MTP stack needs the batched prep, which a library from before it prepares one row of: the model fails at load
// instead of verifying stale rows, while the same package without the fold stack keeps working.
TEST_F(Qwen4LegacyPlaneLibraryTest, FoldedPackagesAreRefusedAtModelLoad) {
  Qwen4TestPackage folded{/*fold=*/true};
  folded.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { folded.Require(*plane_); }, "negative_pos_add_batch", "model.qwen4_graph.fold",
                          library_path_.string());

  Qwen4TestPackage plain;
  plain.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  EXPECT_EQ(plain.Require(*plane_), Qwen4EmbeddingFormat::kBf16);
}

// A library from before the batched prep exports no qwen4_plane_prep_batched: a package of several request slots is refused
// at model load with a capability diagnostic (never a prep of the first slot only), whatever its other settings, while a
// single-slot package of the same format keeps loading.
TEST_F(Qwen4LegacyPlaneLibraryTest, PackagesOfSeveralRequestSlotsAreRefusedAtModelLoad) {
  EXPECT_TRUE(plane_->prep_batched == nullptr);
  EXPECT_EQ(plane_->capabilities & QWEN4_PLANE_CAP_BATCHED_PREP, 0ull);

  Qwen4TestPackage slots{/*fold=*/false, /*max_batch_size=*/2};
  slots.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { slots.Require(*plane_); }, "batched_prep", "model.qwen4_graph.max_batch_size",
                          library_path_.string());

  Qwen4TestPackage folded_slots{/*fold=*/true, /*max_batch_size=*/4};
  folded_slots.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  ExpectMissingCapability([&] { folded_slots.Require(*plane_); }, "negative_pos_add_batch", "model.qwen4_graph.fold",
                          library_path_.string());

  Qwen4TestPackage single;
  single.Write(kValidPleTable, Qwen4TestPackage::kBf16TableBytes);
  EXPECT_EQ(single.Require(*plane_), Qwen4EmbeddingFormat::kBf16);

  // The entry point itself refuses too: nothing is prepared through the single-slot export in its place.
  EXPECT_THROW(plane_->PrepBatched(nullptr, nullptr, 2, 2, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
               std::runtime_error);
}

#if !defined(_WIN32)
TEST_F(Qwen4LegacyPlaneLibraryTest, Fp8PlePackagesStayUsableAndInt8PlePackagesAreRefused) {
  const auto dir = MakeScratchDir("ple_legacy_library");
  WritePleShards(dir);
  const auto fp8_path = WriteFile(dir / "fp8_table.txt", kValidPleTable);
  const auto int8_path = WriteFile(dir / "int8_table.txt", Int8PleTable());

  {
    Qwen4PleTable table{*plane_, fp8_path, dir, 64};
    EXPECT_FLOAT_EQ(table.params.scale, 0.5f);
    EXPECT_EQ(table.params.n_shards, 2);
  }
  ExpectMissingCapability([&] { Qwen4PleTable table{*plane_, int8_path, dir, 64}; }, "int8_ple", int8_path.string(),
                          library_path_.string());

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#endif
#endif

// ---- plane library loader --------------------------------------------------------------------

TEST(Qwen4PlaneTest, ResolvesWindowsSharedLibraryPathFromSoToDll) {
  const auto dir = MakeScratchDir("resolve_dll");
  const auto so_path = dir / "libqwen4_plane.so";
  EXPECT_EQ(ResolveWindowsSharedLibraryPath(so_path), so_path);
  EXPECT_EQ(ResolveWindowsSharedLibraryPath(dir / "qwen4_plane.dll"), dir / "qwen4_plane.dll");

  // Stripped `lib` prefix (`qwen4_plane.dll`) is found when `libqwen4_plane.dll` is absent.
  WriteFile(dir / "qwen4_plane.dll", "dll");
  EXPECT_EQ(ResolveWindowsSharedLibraryPath(so_path), dir / "qwen4_plane.dll");

  // Direct `.dll` replacement (`libqwen4_plane.dll`) takes precedence when present.
  WriteFile(dir / "libqwen4_plane.dll", "dll");
  EXPECT_EQ(ResolveWindowsSharedLibraryPath(so_path), dir / "libqwen4_plane.dll");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// ---- plane library of a package --------------------------------------------------------------

// A portable package configures the POSIX name of its plane library (`libqwen4_plane.so`) and ships `libqwen4_plane.dll`
// or `qwen4_plane.dll` for Windows; the loader translates the name. The model judges the library missing, and falls back
// to the plane built into onnxruntime-genai-cuda, only after the same translation, so a Windows host has to find the
// standalone DLL.
TEST(Qwen4PlaneLibraryPathTest, AWindowsHostResolvesTheDllAliasesBeforeFallingBack) {
  const auto dir = MakeScratchDir("plane_path_windows");
  const auto root = std::filesystem::weakly_canonical(dir);
  const auto resolve = [&](const std::string& configured) {
    return ResolveQwen4PlaneLibraryPath(root, configured, true);
  };

  // Nothing shipped: the built-in plane, whatever is configured.
  EXPECT_TRUE(resolve("libqwen4_plane.so").empty());
  EXPECT_TRUE(resolve("").empty());

  // Only the DLL without the `lib` prefix.
  WriteFile(root / "qwen4_plane.dll", "dll");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "qwen4_plane.dll");
  EXPECT_EQ(resolve("qwen4_plane.so"), root / "qwen4_plane.dll");
  EXPECT_EQ(resolve("qwen4_plane.dll"), root / "qwen4_plane.dll");

  // Both DLLs: the direct replacement wins, as it does in the loader.
  WriteFile(root / "libqwen4_plane.dll", "dll");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "libqwen4_plane.dll");

  // Only the DLL with the `lib` prefix.
  std::filesystem::remove(root / "qwen4_plane.dll");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "libqwen4_plane.dll");
  EXPECT_EQ(resolve("libqwen4_plane.dll"), root / "libqwen4_plane.dll");

  // What the model hands to the loader is a fixed point of the loader's own translation.
  const auto resolved = resolve("libqwen4_plane.so");
  EXPECT_EQ(ResolveWindowsSharedLibraryPath(resolved), resolved);

  // A real .so with no DLL is still what the package asked for: the loader reports it, the model does not fall back.
  std::filesystem::remove(root / "libqwen4_plane.dll");
  WriteFile(root / "libqwen4_plane.so", "so");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "libqwen4_plane.so");

  // The library may sit in a subfolder of the package.
  std::filesystem::create_directories(root / "libs");
  EXPECT_TRUE(resolve("libs/libqwen4_plane.so").empty());
  WriteFile(root / "libs" / "qwen4_plane.dll", "dll");
  EXPECT_EQ(resolve("libs/libqwen4_plane.so"), root / "libs" / "qwen4_plane.dll");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PlaneLibraryPathTest, ANonWindowsHostKeepsThePosixNameAndIgnoresDlls) {
  const auto dir = MakeScratchDir("plane_path_posix");
  const auto root = std::filesystem::weakly_canonical(dir);
  const auto resolve = [&](const std::string& configured) {
    return ResolveQwen4PlaneLibraryPath(root, configured, false);
  };

  EXPECT_TRUE(resolve("").empty());
  EXPECT_TRUE(resolve("libqwen4_plane.so").empty());

  // This host cannot load a DLL: the aliases are not looked up and the built-in plane is used.
  WriteFile(root / "qwen4_plane.dll", "dll");
  WriteFile(root / "libqwen4_plane.dll", "dll");
  EXPECT_TRUE(resolve("libqwen4_plane.so").empty());

  // A real .so is used as configured, with or without DLLs beside it.
  WriteFile(root / "libqwen4_plane.so", "so");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "libqwen4_plane.so");
  std::filesystem::remove(root / "qwen4_plane.dll");
  std::filesystem::remove(root / "libqwen4_plane.dll");
  EXPECT_EQ(resolve("libqwen4_plane.so"), root / "libqwen4_plane.so");

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PlaneLibraryPathTest, ALibraryOutsideTheModelFolderIsRejectedOnEveryHost) {
  const auto dir = MakeScratchDir("plane_path_escape");
  const auto base = std::filesystem::weakly_canonical(dir);
  const auto root = base / "model";
  std::filesystem::create_directories(root);
  // Its name starts like the model folder's: a prefix test without the separator would let it through.
  std::filesystem::create_directories(base / "model_sibling");
  WriteFile(base / "model_sibling" / "libqwen4_plane.so", "so");
  WriteFile(base / "model_sibling" / "qwen4_plane.dll", "dll");
  WriteFile(base / "libqwen4_plane.so", "so");

  const std::pair<std::string, std::filesystem::path> escapes[] = {
      {"../model_sibling/libqwen4_plane.so", base / "model_sibling" / "libqwen4_plane.so"},
      {"../libqwen4_plane.so", base / "libqwen4_plane.so"},
      {"../missing/libqwen4_plane.so", base / "missing" / "libqwen4_plane.so"},  // a missing file is no way out
  };
  for (const bool windows_host : {false, true}) {
    for (const auto& [configured, resolved] : escapes) {
      try {
        ResolveQwen4PlaneLibraryPath(root, configured, windows_host);
        ADD_FAILURE() << configured << " must be rejected (windows_host=" << windows_host << ")";
      } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string{error.what()},
                  "model.qwen4_graph.plane_library must resolve inside the model folder: " + resolved.string());
      }
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PlaneLibraryPathTest, ASymlinkOutOfTheModelFolderIsRejectedForTheLibraryAndItsAlias) {
  const auto dir = MakeScratchDir("plane_path_symlink");
  const auto base = std::filesystem::weakly_canonical(dir);
  const auto root = base / "model";
  const auto outside = base / "outside";
  std::filesystem::create_directories(root);
  std::filesystem::create_directories(outside);
  WriteFile(outside / "libqwen4_plane.so", "so");
  WriteFile(outside / "evil.dll", "dll");

  std::error_code link_error;
  std::filesystem::create_directory_symlink(outside, root / "libs", link_error);
  if (!link_error) std::filesystem::create_symlink(outside / "evil.dll", root / "qwen4_plane.dll", link_error);
  if (link_error) {
    const std::string reason = link_error.message();
    std::filesystem::remove_all(dir, link_error);
    GTEST_SKIP() << "symbolic links are not available: " << reason;
  }
  const auto expect_rejected = [&](const std::string& configured, bool windows_host,
                                   const std::filesystem::path& resolved) {
    try {
      ResolveQwen4PlaneLibraryPath(root, configured, windows_host);
      ADD_FAILURE() << configured << " must be rejected (windows_host=" << windows_host << ")";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string{error.what()},
                "model.qwen4_graph.plane_library must resolve inside the model folder: " + resolved.string());
    }
  };
  // The folder of the library is a link out of the model folder.
  for (const bool windows_host : {false, true}) {
    expect_rejected("libs/libqwen4_plane.so", windows_host, outside / "libqwen4_plane.so");
  }
  // The library is inside the folder, but the DLL a Windows host picks for it is a link to a file outside.
  expect_rejected("libqwen4_plane.so", true, outside / "evil.dll");
  // A host that does not look up aliases never follows that link.
  EXPECT_TRUE(ResolveQwen4PlaneLibraryPath(root, "libqwen4_plane.so", false).empty());

  // When a Windows .dll alias is a symlink to a file inside the model folder (even with a .so extension), the canonical
  // target is validated to stay inside root while the returned path preserves the .dll alias.
  std::filesystem::remove(root / "qwen4_plane.dll", link_error);
  WriteFile(root / "libqwen4_plane.so", "so");
  std::filesystem::create_symlink(root / "libqwen4_plane.so", root / "qwen4_plane.dll", link_error);
  if (!link_error) {
    const auto resolved_alias = ResolveQwen4PlaneLibraryPath(root, "libqwen4_plane.so", true);
    EXPECT_EQ(resolved_alias, root / "qwen4_plane.dll");
    EXPECT_EQ(ResolveWindowsSharedLibraryPath(resolved_alias), resolved_alias);
  }

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

TEST(Qwen4PlaneTest, LoadingAMissingLibraryFailsWithItsPath) {
  const auto missing = std::filesystem::path{"definitely"} / "missing" / "libqwen4_plane.so";
  try {
    Qwen4Plane plane{missing};
    FAIL() << "loading a missing library must throw";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("qwen4"), std::string::npos) << message;
#if !defined(QWEN4_GRAPH_NO_POSIX)
    EXPECT_NE(message.find(missing.string()), std::string::npos) << message;
#endif
  }
}

#if !defined(QWEN4_GRAPH_NO_POSIX)
// A library that loads but is not a plane library is rejected with a message that names it. The diagnostics of the built-in
// plane are about a file the user did not choose, so each of them says which file it is about; the library here is the
// custom ops fixture, which has no plane symbol.
TEST(Qwen4PlaneTest, ALibraryWithoutThePlaneSymbolsIsRejectedByName) {
  const std::filesystem::path other_library =
      std::filesystem::path{ORTGENAI_TEST_CUSTOM_OPS_LIB_DIR} / ORTGENAI_TEST_CUSTOM_OPS_FIRST_FILENAME;
  ASSERT_TRUE(std::filesystem::exists(other_library)) << other_library.string() << " is missing";
  try {
    Qwen4Plane plane{other_library};
    FAIL() << other_library.string() << " has no plane symbol, and loading it must throw";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find(other_library.string()), std::string::npos) << message;
    EXPECT_NE(message.find("lacks the symbol qwen4_plane_abi_version"), std::string::npos) << message;
  }
}
#endif

#if !defined(QWEN4_GRAPH_NO_POSIX) && defined(ORTGENAI_TEST_QWEN38_PLANE_LIB_PATH) && \
    defined(ORTGENAI_TEST_QWEN4_PLANE_LIB_PATH)
// Compatibility contract of the deprecated ENABLE_QWEN38_PLANE flag: its qwen38_plane target emits the qwen4 plane under the
// old file name beside the qwen4_plane library, and the loader accepts that file, so packages that name it keep working.
TEST(Qwen4PlaneTest, TheDeprecatedQwen38PlaneArtifactIsTheQwen4PlaneUnderItsOldName) {
  const std::filesystem::path legacy{ORTGENAI_TEST_QWEN38_PLANE_LIB_PATH};
  const std::filesystem::path current{ORTGENAI_TEST_QWEN4_PLANE_LIB_PATH};
  ASSERT_TRUE(std::filesystem::exists(legacy)) << legacy.string() << " is missing";
  EXPECT_EQ(legacy.parent_path(), current.parent_path());
  EXPECT_NE(legacy.filename().string().find("qwen38_plane"), std::string::npos) << legacy.string();
  EXPECT_EQ(std::filesystem::file_size(legacy), std::filesystem::file_size(current));
  const Qwen4Plane plane{legacy};
  EXPECT_EQ(plane.abi_version(), QWEN4_PLANE_ABI_VERSION);
}
#endif

#if !defined(QWEN4_GRAPH_NO_POSIX) && !defined(_WIN32)
// The built-in lookup tries the file beside the module and then the bare name. When both fail, each is reported with the
// reason of its own attempt: dlerror() describes the latest failed dlopen, so reading it once at the end named the file beside
// the module with the reason that the bare name was not found.
TEST(Qwen4PlaneTest, TheBuiltInLookupReportsWhyEachFileItTriedDidNotLoad) {
  const auto dir = MakeScratchDir("built_in_lookup");
  const std::string library = "libgenai_qwen4_not_a_plane_library.so";
  const std::filesystem::path beside = WriteFile(dir / library, "this is not a shared library");

  // The reason the loader gives for each of the two files when it is asked about that file alone.
  const auto reason_of = [](const std::string& file) {
    void* module = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (module != nullptr) {
      dlclose(module);
      return std::string{};
    }
    const char* reason = dlerror();
    return std::string{reason ? reason : "unknown error"};
  };
  const std::string beside_reason = reason_of(beside.string());
  const std::string name_reason = reason_of(library);
  ASSERT_FALSE(beside_reason.empty()) << beside.string() << " loaded";
  ASSERT_FALSE(name_reason.empty()) << library << " loaded";
  ASSERT_NE(beside_reason, name_reason);

  std::string failures = "left over from an earlier call";
  EXPECT_EQ(OpenQwen4BuiltInPlaneModule(library.c_str(), dir, failures), nullptr);
  EXPECT_EQ(failures, beside.string() + ": " + beside_reason + "; " + library + ": " + name_reason);

  // Without a directory beside the module (the loader could not tell where it is), only the bare name is tried.
  EXPECT_EQ(OpenQwen4BuiltInPlaneModule(library.c_str(), {}, failures), nullptr);
  EXPECT_EQ(failures, library + ": " + name_reason);

  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}
#endif

#if defined(__linux__) && !defined(QWEN4_GRAPH_NO_POSIX) && defined(ORTGENAI_TEST_QWEN4_LEGACY_PLANE_LIB_PATH)
// A library that is already loaded (the CUDA execution provider normally loads onnxruntime-genai-cuda before the first model)
// is the one the lookup returns, found by its name before anything beside the module is opened: a copy of the plane
// library beside the module would be mapped as a second module, with its own state, next to the one that is running.
TEST(Qwen4PlaneTest, TheBuiltInLookupUsesTheLibraryThatIsAlreadyLoadedAndNotACopyBesideTheModule) {
  const std::filesystem::path loaded{ORTGENAI_TEST_QWEN4_LEGACY_PLANE_LIB_PATH};
  const Qwen4Plane holder{loaded};  // keeps the library mapped
  void* const mapped = dlopen(loaded.c_str(), RTLD_NOW | RTLD_NOLOAD);
  ASSERT_NE(mapped, nullptr);

  const auto dir = MakeScratchDir("built_in_loaded");
  std::error_code ec;
  std::filesystem::copy_file(loaded, dir / loaded.filename(), ec);
  ASSERT_FALSE(ec) << ec.message();

  std::string failures;
  void* module = OpenQwen4BuiltInPlaneModule(loaded.filename().c_str(), dir, failures);
  EXPECT_EQ(module, mapped) << "the lookup did not return the module that is already loaded: " << failures;
  if (module != nullptr) dlclose(module);
  dlclose(mapped);

  std::filesystem::remove_all(dir, ec);
}
#endif

#if !defined(QWEN4_GRAPH_NO_POSIX)
namespace {

// The plane library the GPU tests load: the standalone library when the build has one (ENABLE_QWEN4_PLANE; it alone carries
// the fault-injection hooks, and the tests that need them skip without), otherwise the plane compiled into
// onnxruntime-genai-cuda, which is the copy that ships. No CI job builds the standalone library.
std::filesystem::path GetBuiltPlaneLibraryPath() {
#if defined(ORTGENAI_TEST_QWEN4_PLANE_LIB_PATH)
  const std::filesystem::path path{ORTGENAI_TEST_QWEN4_PLANE_LIB_PATH};
#elif defined(ORTGENAI_TEST_GENAI_CUDA_LIB_PATH)
  const std::filesystem::path path{ORTGENAI_TEST_GENAI_CUDA_LIB_PATH};
#elif defined(_WIN32)
  const std::filesystem::path path = std::filesystem::current_path() / "qwen4_plane.dll";
#else
  const std::filesystem::path path = std::filesystem::current_path() / "libqwen4_plane.so";
#endif
  return path;
}

// The bfloat16 bits of `value` rounded to nearest even, as the plane rounds.
uint16_t Bf16Bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

}  // namespace

// The plane library holds process-wide state and starts threads of its own, and unloading a library that has launched CUDA
// kernels and loading it again crashed the CUDA runtime: the destructor of a loader detaches from the library but never unloads
// it, so the loader that follows shares the copy that is still mapped.
TEST(Qwen4PlaneTest, TheLibraryStaysMappedWhenItsLoaderIsDestroyed) {
  const std::filesystem::path built = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(built)) {
    GTEST_SKIP() << built.string() << " not present";
  }
  // A copy of its own, which no other test has mapped.
  const std::filesystem::path scratch = MakeScratchDir("plane_library_stays_mapped");
  const std::filesystem::path copy = scratch / built.filename();
  std::filesystem::copy_file(built, copy);
  ASSERT_FALSE(IsLibraryMapped(copy));

  {
    const Qwen4Plane plane{copy};
    EXPECT_TRUE(IsLibraryMapped(copy));
  }
  EXPECT_TRUE(IsLibraryMapped(copy)) << "the destructor unloaded the plane library";

  const Qwen4Plane again{copy};
  EXPECT_EQ(again.abi_version(), QWEN4_PLANE_ABI_VERSION);

  // The copy stays mapped until the process exits, which on Windows keeps its file from being removed.
  std::error_code ignored;
  std::filesystem::remove_all(scratch, ignored);
}

namespace {

float FloatFromBits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

}  // namespace

// The INT8 mode of quantize_kv saturates at +-127 whatever the quotient is: a quotient that overflows the INT8 range, an
// infinity from a scale close to zero or from an infinite input included, must not wrap to the other sign.
TEST(Qwen4PlaneTest, QuantizeKvSaturatesToInt8WhateverTheQuotient) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0 || !plane.quantize_kv) {
    GTEST_SKIP() << "No CUDA device or quantize_kv available";
  }
  void* stream = nullptr;
  plane.Check(plane.stream_create(&stream), "stream_create");

  constexpr int kChannels = 256;
  const float kInfinity = std::numeric_limits<float>::infinity();
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kBf16Max = FloatFromBits(0x7F7F0000u);
  const struct {
    const char* what;
    float x;
    float scale;
    uint8_t expected;
  } cases[] = {
      {"a quotient far above the range", 1.0f, 1e-30f, 0x7F},
      {"a quotient far below the range", -1.0f, 1e-30f, 0x81},
      {"a quotient that overflows to +infinity", kBf16Max, 1e-30f, 0x7F},
      {"a quotient that overflows to -infinity", -kBf16Max, 1e-30f, 0x81},
      {"+infinity", kInfinity, 1.0f, 0x7F},
      {"-infinity", -kInfinity, 1.0f, 0x81},
      {"a NaN", kNaN, 1.0f, 0x00},
      {"a scale of zero", 1.0f, 0.0f, 0x00},
      {"a quotient of 1", 1.0f, 1.0f, 0x01},
      {"a half that rounds to even", -2.5f, 1.0f, 0xFE},
      {"a quotient of 2", 1.0f, 0.5f, 0x02},
      {"a quotient just above the range", 200.0f, 1.0f, 0x7F},
  };
  constexpr size_t kCases = sizeof(cases) / sizeof(cases[0]);

  std::vector<uint16_t> h_src(kChannels, Bf16Bits(0.0f));
  std::vector<float> h_scale(kChannels, 1.0f);
  std::vector<uint8_t> expected(kChannels, 0x00);
  for (size_t c = 0; c < kCases; ++c) {
    h_src[c] = Bf16Bits(cases[c].x);
    h_scale[c] = cases[c].scale;
    expected[c] = cases[c].expected;
  }
  PlaneBuffer d_src{plane, h_src.size() * sizeof(uint16_t), stream};
  PlaneBuffer d_scale{plane, h_scale.size() * sizeof(float), stream};
  PlaneBuffer d_dst{plane, kChannels, stream};
  plane.Check(plane.memcpy_h2d(d_src.data(), h_src.data(), h_src.size() * sizeof(uint16_t), stream), "memcpy_h2d(src)");
  plane.Check(plane.memcpy_h2d(d_scale.data(), h_scale.data(), h_scale.size() * sizeof(float), stream), "memcpy_h2d(scale)");
  plane.Check(plane.device_memset(d_dst.data(), 0xAB, kChannels, stream), "device_memset");

  plane.quantize_kv(stream, d_src.data(), d_dst.data(), d_scale.data(), /*rows=*/1, kChannels, kChannels, /*mode=*/1);
  std::vector<uint8_t> got(kChannels, 0);
  plane.Check(plane.memcpy_d2h(got.data(), d_dst.data(), got.size(), stream), "memcpy_d2h");
  plane.Check(plane.stream_sync(stream), "stream_sync");
  plane.stream_destroy(stream);

  for (size_t c = 0; c < kCases; ++c) {
    EXPECT_EQ(got[c], expected[c]) << cases[c].what;
  }
  for (size_t c = kCases; c < kChannels; ++c) {
    ASSERT_EQ(got[c], expected[c]) << "channel " << c;
  }
}

// embed_rows copies a row of `width` bf16 values wherever it starts: the vector copy is only for a row that starts on a 16-byte
// boundary, and the values after the last whole group of 8 are copied one by one, so no width loses elements or reads or writes
// across a boundary it is not aligned to.
TEST(Qwen4PlaneTest, EmbedRowsCopiesWholeRowsOfAnyWidthAndAlignment) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0 || !plane.embed_rows) {
    GTEST_SKIP() << "No CUDA device or embed_rows available";
  }
  void* stream = nullptr;
  plane.Check(plane.stream_create(&stream), "stream_create");

  constexpr size_t kTableRows = 4;
  const std::vector<int64_t> ids = {3, 0, 2, 2};
  for (const int width : {1, 7, 8, 12, 16, 20, 33}) {
    // The output starts on a 16-byte boundary, or 2 bytes past it (a view into a larger buffer): then no row is aligned.
    for (const size_t skew : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE("width " + std::to_string(width) + ", output skewed by " + std::to_string(skew) + " elements");
      const size_t w = static_cast<size_t>(width);
      std::vector<uint16_t> table(kTableRows * w);
      for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint16_t>(0x3000 + i);
      std::vector<uint16_t> expected(skew + ids.size() * w, 0xABAB);
      for (size_t r = 0; r < ids.size(); ++r) {
        std::copy_n(table.begin() + static_cast<size_t>(ids[r]) * w, w, expected.begin() + skew + r * w);
      }

      PlaneBuffer d_table{plane, table.size() * sizeof(uint16_t), stream};
      PlaneBuffer d_ids{plane, ids.size() * sizeof(int64_t), stream};
      PlaneBuffer d_out{plane, expected.size() * sizeof(uint16_t), stream};
      plane.Check(plane.memcpy_h2d(d_table.data(), table.data(), table.size() * sizeof(uint16_t), stream), "memcpy_h2d(table)");
      plane.Check(plane.memcpy_h2d(d_ids.data(), ids.data(), ids.size() * sizeof(int64_t), stream), "memcpy_h2d(ids)");
      plane.Check(plane.device_memset(d_out.data(), 0xAB, d_out.size(), stream), "device_memset");

      plane.embed_rows(stream, d_table.data(), d_ids.data(), d_out.data() + skew * sizeof(uint16_t),
                       static_cast<int>(ids.size()), width);
      std::vector<uint16_t> got(expected.size(), 0);
      plane.Check(plane.memcpy_d2h(got.data(), d_out.data(), d_out.size(), stream), "memcpy_d2h");
      plane.Check(plane.stream_sync(stream), "stream_sync");
      ASSERT_EQ(got, expected);
    }
  }
  plane.stream_destroy(stream);
}

// An empty library path loads the plane built into onnxruntime-genai-cuda from beside the module that holds the loader (this
// binary). test/CMakeLists.txt defines ORTGENAI_TEST_GENAI_CUDA_LIB_PATH exactly when that target is part of the build, and
// stages it beside the test, so whether the test runs is decided from that, before anything is loaded: with the target in
// the build, a library that is missing or does not load (a broken sibling lookup, a missing runtime dependency) fails the
// test with the loader's own message instead of skipping it.
TEST(Qwen4PlaneTest, LoadsBuiltInGenaiCudaLibraryWhenPathIsEmpty) {
#if !defined(ORTGENAI_TEST_GENAI_CUDA_LIB_PATH)
  GTEST_SKIP() << "this build has no onnxruntime-genai-cuda target (no USE_CUDA/USE_TRT_RTX), so there is no built-in plane";
#else
  const std::filesystem::path cuda_library{ORTGENAI_TEST_GENAI_CUDA_LIB_PATH};
  std::error_code exists_error;
  ASSERT_TRUE(std::filesystem::exists(cuda_library, exists_error))
      << "the onnxruntime-genai-cuda target is part of this build, but " << cuda_library.string() << " is missing";

  std::unique_ptr<Qwen4Plane> plane;
  try {
    plane = std::make_unique<Qwen4Plane>(std::filesystem::path{});
  } catch (const std::exception& error) {
    FAIL() << "the built " << cuda_library.string() << " did not load as the built-in plane: " << error.what();
  }
  EXPECT_EQ(plane->abi_version(), QWEN4_PLANE_ABI_VERSION);
  EXPECT_EQ(plane->sizeof_ple_params(), static_cast<int>(sizeof(Qwen4PleParams)));
  // The diagnostics that name the plane library (the capability and loader messages) name the file it was loaded from, not an
  // empty string.
  EXPECT_EQ(std::filesystem::path{plane->library_path}.filename(), cuda_library.filename()) << plane->library_path;
  // The loader tolerates a standalone library without the optional exports, but the library built from this tree has every
  // one of them: each has to be in the export lists of onnxruntime-genai-cuda (src/ep/cuda).
  EXPECT_NE(plane->quantize_kv, nullptr);
  EXPECT_NE(plane->embed_rows, nullptr);
  EXPECT_NE(plane->embed_gather, nullptr);
  EXPECT_NE(plane->prep_batched, nullptr);
  EXPECT_NE(plane->set_ple_host_params, nullptr);
  EXPECT_NE(plane->unset_ple_host_params, nullptr);
  EXPECT_NE(plane->release_ple_workspace, nullptr);
  EXPECT_NE(plane->dflash_select, nullptr);
  EXPECT_NE(plane->dflash_select_req, nullptr);
  EXPECT_NE(plane->replay_state_updates, nullptr);
  EXPECT_TRUE(plane->SupportsMultiGpu());
  EXPECT_NE(plane->enable_peer_access, nullptr);
  EXPECT_EQ(plane->capabilities, QWEN4_PLANE_ALL_CAPABILITIES);
#endif
}

TEST(Qwen4PlaneTest, MultiGpuDeviceQueryScopedDeviceAndPeerEventRoundTrip) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  ASSERT_TRUE(plane.SupportsMultiGpu());

  int dev_count = 0;
  if (plane.get_device_count(&dev_count) != 0 || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  ASSERT_EQ(plane.set_device(0), 0);
  int cur_dev = -1;
  ASSERT_EQ(plane.get_device(&cur_dev), 0);
  EXPECT_EQ(cur_dev, 0);

  size_t free_b = 0, total_b = 0;
  int sms = 0, khz = 0, maj = 0, minr = 0;
  char name_buf[128]{};
  ASSERT_EQ(plane.get_device_info(0, &free_b, &total_b, &sms, &khz, &maj, &minr, name_buf, sizeof(name_buf)), 0);
  EXPECT_GT(total_b, 0u);
  EXPECT_GT(sms, 0);
  EXPECT_GE(maj, 1);
  EXPECT_NE(std::strlen(name_buf), 0u);

  // Without free_bytes only the device properties are read (no context is created on the device).
  size_t props_total_b = 0;
  int props_sms = 0;
  ASSERT_EQ(plane.get_device_info(0, nullptr, &props_total_b, &props_sms, nullptr, nullptr, nullptr, nullptr, 0), 0);
  EXPECT_GT(props_total_b, 0u);
  EXPECT_EQ(props_sms, sms);

  if (dev_count >= 2) {
    {
      ScopedPlaneDevice guard{plane, 1};
      int inside_dev = -1;
      ASSERT_EQ(plane.get_device(&inside_dev), 0);
      EXPECT_EQ(inside_dev, 1);
    }
    int restored_dev = -1;
    ASSERT_EQ(plane.get_device(&restored_dev), 0);
    EXPECT_EQ(restored_dev, 0);

    void *s0 = nullptr, *s1 = nullptr, *ev = nullptr;
    ASSERT_EQ(plane.stream_create(&s0), 0);
    ASSERT_EQ(plane.event_create(&ev), 0);
    {
      ScopedPlaneDevice guard{plane, 1};
      ASSERT_EQ(plane.stream_create(&s1), 0);
    }
    const std::vector<int64_t> src_host = {11, 22, 33, 44, 55, 66, 77, 88};
    const size_t bytes = src_host.size() * sizeof(int64_t);
    PlaneBuffer buf0{plane, bytes, s0, 0};
    PlaneBuffer buf1{plane, bytes, s1, 1};
    plane.Check(plane.memcpy_h2d(buf0.data(), src_host.data(), bytes, s0), "h2d gpu0");
    plane.Check(plane.memcpy_peer(buf1.data(), 1, buf0.data(), 0, bytes, s0), "peer 0->1");
    plane.Check(plane.event_record(ev, s0), "record ev on gpu0");

    std::vector<int64_t> dst_host(src_host.size(), 0);
    {
      ScopedPlaneDevice guard{plane, 1};
      plane.Check(plane.stream_wait_event(s1, ev), "wait ev on gpu1");
      plane.Check(plane.memcpy_d2h(dst_host.data(), buf1.data(), bytes, s1), "d2h gpu1");
      plane.Check(plane.stream_sync(s1), "sync gpu1");
      plane.stream_destroy(s1);
    }
    plane.Check(plane.stream_sync(s0), "sync gpu0");
    plane.event_destroy(ev);
    plane.stream_destroy(s0);
    EXPECT_EQ(dst_host, src_host);
  }

  ASSERT_TRUE(plane.SupportsVmm());
  size_t gran = 0;
  if (plane.vmm_granularity(0, &gran) != 0 || gran == 0) {
    GTEST_SKIP() << "CUDA VMM is not supported on device 0";
  }

  // [2 heads, 65800 capacity, 512 bytes/pos] -> ~64.26 MiB VA, but 8K initial watermark maps <= 12 MiB physical VRAM!
  void* s_vmm = nullptr;
  ASSERT_EQ(plane.stream_create(&s_vmm), 0);
  PlaneVmmTensor vmm_kv{plane, /*device=*/0, /*outer_slices=*/2, /*seq_capacity=*/65800,
                        /*inner_stride_bytes=*/512, /*seq_ratio=*/1, /*initial_token_watermark=*/8456};
  ASSERT_TRUE(vmm_kv.valid());
  uint8_t* const base_va = vmm_kv.data();
  const size_t init_mapped = vmm_kv.mapped_bytes();
  EXPECT_GT(init_mapped, 0u);
  EXPECT_LT(init_mapped, vmm_kv.max_va_bytes() / 3);

  // Write sentinel values into Head 0 pos 100 and Head 1 pos 100 (both inside the initial 8K watermark).
  const size_t head_stride = size_t{65800} * 512;
  const uint64_t h0_val = 0x1122334455667788ULL;
  const uint64_t h1_val = 0xAABBCCDDEEFF0011ULL;
  plane.Check(plane.memcpy_h2d(base_va + 100 * 512, &h0_val, sizeof(h0_val), s_vmm), "write h0");
  plane.Check(plane.memcpy_h2d(base_va + head_stride + 100 * 512, &h1_val, sizeof(h1_val), s_vmm), "write h1");
  plane.Check(plane.stream_sync(s_vmm), "sync init writes");

  // Demand-expand watermark to 48K tokens without changing base virtual address; verify Head 0 & Head 1 data survive!
  vmm_kv.EnsureTokenWatermark(49152);
  EXPECT_EQ(vmm_kv.data(), base_va);
  EXPECT_GT(vmm_kv.mapped_bytes(), init_mapped);
  const uint64_t h1_far = 0xCAFEBABEDEADBEEFULL;
  plane.Check(plane.memcpy_h2d(base_va + head_stride + 40000 * 512, &h1_far, sizeof(h1_far), s_vmm), "write far h1");
  uint64_t r0 = 0, r1 = 0, r_far = 0;
  plane.Check(plane.memcpy_d2h(&r0, base_va + 100 * 512, sizeof(r0), s_vmm), "read h0");
  plane.Check(plane.memcpy_d2h(&r1, base_va + head_stride + 100 * 512, sizeof(r1), s_vmm), "read h1");
  plane.Check(plane.memcpy_d2h(&r_far, base_va + head_stride + 40000 * 512, sizeof(r_far), s_vmm), "read far");
  plane.Check(plane.stream_sync(s_vmm), "sync expand reads");
  EXPECT_EQ(r0, h0_val);
  EXPECT_EQ(r1, h1_val);
  EXPECT_EQ(r_far, h1_far);

  // Shrink back to 8K floor and clear mapped pages.
  vmm_kv.ShrinkToTokenWatermark(8456);
  EXPECT_EQ(vmm_kv.mapped_bytes(), init_mapped);
  EXPECT_EQ(vmm_kv.data(), base_va);
  vmm_kv.ClearSlotPositions(/*slot=*/0, /*positions=*/8456, s_vmm);
  plane.Check(plane.memcpy_d2h(&r0, base_va + 100 * 512, sizeof(r0), s_vmm), "read cleared h0");
  plane.Check(plane.stream_sync(s_vmm), "sync clear");
  EXPECT_EQ(r0, 0ULL);
  plane.stream_destroy(s_vmm);
}

// A KV growth maps the pages of all tensors in one call. If one of them cannot be mapped, none stays mapped.
TEST(Qwen4PlaneTest, PlaneVmmMapPagesSpansTensorsAndRollsBack) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  size_t gran = 0;
  if (!plane.SupportsVmm() || plane.vmm_granularity(0, &gran) != 0 || gran == 0) {
    GTEST_SKIP() << "CUDA VMM is not supported on device 0";
  }
  ASSERT_NE(plane.vmm_map_pages, nullptr);

  void* stream = nullptr;
  ASSERT_EQ(plane.stream_create(&stream), 0);
  constexpr size_t kCap = 65800;
  constexpr size_t kInner = 512;
  std::array<PlaneVmmTensor, 2> tensors{
      PlaneVmmTensor{plane, /*device=*/0, /*outer_slices=*/1, kCap, kInner, /*seq_ratio=*/1, 8456},
      PlaneVmmTensor{plane, /*device=*/0, /*outer_slices=*/2, kCap, kInner, /*seq_ratio=*/1, 8456}};
  const std::array<size_t, 1> grown{32768};
  std::vector<PlaneVmmPageRequest> requests;
  for (auto& tensor : tensors) {
    const size_t before = requests.size();
    tensor.CollectMissingPages(grown, requests);
    ASSERT_GT(requests.size(), before + 1);
  }
  PlaneVmmTensor::MapPages(plane, requests);
  for (auto& tensor : tensors) {
    EXPECT_EQ(tensor.mapped_bytes(), tensor.BytesForSlotTokenWatermarks(grown));
    requests.clear();
    tensor.CollectMissingPages(grown, requests);
    EXPECT_TRUE(requests.empty());
    std::vector<uint8_t> row(kInner, 0xFF);
    plane.Check(plane.memcpy_d2h(row.data(), tensor.data() + 32000 * kInner, kInner, stream), "read a new page");
    plane.Check(plane.stream_sync(stream), "sync read");
    EXPECT_EQ(row, std::vector<uint8_t>(kInner, 0));
  }

  // The first page is free, the second one is mapped already.
  const size_t page_bytes = tensors[0].granularity();
  std::array<void*, 2> pages{tensors[0].data() + tensors[0].mapped_bytes(), tensors[0].data()};
  std::array<uint64_t, 2> handles{1, 1};
  EXPECT_NE(plane.vmm_map_pages(pages.data(), 2, page_bytes, 0, handles.data()), 0);
  EXPECT_EQ(handles, (std::array<uint64_t, 2>{0, 0}));
  uint64_t handle = 0;
  EXPECT_EQ(plane.vmm_map_page(pages[0], page_bytes, 0, &handle), 0);
  EXPECT_EQ(plane.vmm_unmap_page(pages[0], page_bytes, handle), 0);
  plane.stream_destroy(stream);
}

TEST(Qwen4PlaneTest, PlaneVmmTensorPerSlotWatermarksAndClear) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  if (!plane.SupportsVmm()) {
    GTEST_SKIP() << "CUDA VMM is not supported on device 0";
  }
  size_t gran = 0;
  if (plane.vmm_granularity(0, &gran) != 0 || gran == 0) {
    GTEST_SKIP() << "CUDA VMM granularity unavailable";
  }

  // [4 slots * 2 heads = 8 outer slices, 65800 capacity, 512 bytes/pos].
  void* stream = nullptr;
  ASSERT_EQ(plane.stream_create(&stream), 0);
  constexpr size_t kSlots = 4;
  constexpr size_t kHeads = 2;
  constexpr size_t kCap = 65800;
  constexpr size_t kInner = 512;
  constexpr size_t kFloor = 8456;
  PlaneVmmTensor vmm{plane, /*device=*/0, /*outer_slices=*/kSlots * kHeads, /*seq_capacity=*/kCap,
                     /*inner_stride_bytes=*/kInner, /*seq_ratio=*/1, /*initial_token_watermark=*/kFloor,
                     /*batch_slots=*/kSlots};
  ASSERT_TRUE(vmm.valid());
  uint8_t* const base_va = vmm.data();
  const size_t init_mapped = vmm.mapped_bytes();
  const size_t slot_stride = kHeads * kCap * kInner;
  const size_t head_stride = kCap * kInner;

  // Grow only slot 1 to 48K tokens; verify only slot 1's pages are mapped (much less than growing all 4 slots).
  const std::array<size_t, kSlots> grow_slot1 = {kFloor, 49152, kFloor, kFloor};
  const std::array<size_t, kSlots> grow_all = {49152, 49152, 49152, 49152};
  vmm.EnsureSlotTokenWatermarks(grow_slot1);
  EXPECT_EQ(vmm.data(), base_va);
  const size_t mapped_one = vmm.mapped_bytes();
  EXPECT_GT(mapped_one, init_mapped);
  EXPECT_LT(mapped_one, vmm.BytesForSlotTokenWatermarks(grow_all));

  // Write sentinels to slot 0 (pos 100) and slot 1 (pos 100 and far pos 40000).
  const uint64_t s0_val = 0x1010101010101010ULL;
  const uint64_t s1_near = 0x2020202020202020ULL;
  const uint64_t s1_far = 0xCAFEBABE12345678ULL;
  plane.Check(plane.memcpy_h2d(base_va + 100 * kInner, &s0_val, sizeof(s0_val), stream), "write s0");
  plane.Check(plane.memcpy_h2d(base_va + slot_stride + 100 * kInner, &s1_near, sizeof(s1_near), stream), "write s1 near");
  plane.Check(plane.memcpy_h2d(base_va + slot_stride + head_stride + 40000 * kInner, &s1_far, sizeof(s1_far), stream),
              "write s1 far");
  plane.Check(plane.stream_sync(stream), "sync writes");

  // Clear only slot 0 and verify slot 1 is completely untouched.
  vmm.ClearSlotPositions(/*slot=*/0, kFloor, stream);
  uint64_t r0 = 0, r1_near = 0, r1_far = 0;
  plane.Check(plane.memcpy_d2h(&r0, base_va + 100 * kInner, sizeof(r0), stream), "read s0");
  plane.Check(plane.memcpy_d2h(&r1_near, base_va + slot_stride + 100 * kInner, sizeof(r1_near), stream), "read s1 near");
  plane.Check(plane.memcpy_d2h(&r1_far, base_va + slot_stride + head_stride + 40000 * kInner, sizeof(r1_far), stream),
              "read s1 far");
  plane.Check(plane.stream_sync(stream), "sync slot clear reads");
  EXPECT_EQ(r0, 0ULL);
  EXPECT_EQ(r1_near, s1_near);
  EXPECT_EQ(r1_far, s1_far);

  // The first positions of slot 1 span many pages. The rows after them stay.
  vmm.ClearSlotPositions(/*slot=*/1, 30000, stream);
  plane.Check(plane.memcpy_d2h(&r1_near, base_va + slot_stride + 100 * kInner, sizeof(r1_near), stream), "read s1 near");
  plane.Check(plane.memcpy_d2h(&r1_far, base_va + slot_stride + head_stride + 40000 * kInner, sizeof(r1_far), stream),
              "read s1 far");
  plane.Check(plane.stream_sync(stream), "sync position clear reads");
  EXPECT_EQ(r1_near, 0ULL);
  EXPECT_EQ(r1_far, s1_far);

  // Shrink slot 1 back to floor and confirm mapped bytes return to the initial floor.
  const std::array<size_t, kSlots> floor_all = {kFloor, kFloor, kFloor, kFloor};
  vmm.ShrinkToSlotTokenWatermarks(floor_all);
  EXPECT_EQ(vmm.mapped_bytes(), init_mapped);
  EXPECT_EQ(vmm.data(), base_va);
  plane.stream_destroy(stream);
}

TEST(Qwen4PlaneTest, PlaneKernelsHandleEmptyAndNonMultipleOf32Dimensions) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  void* stream = nullptr;
  plane.Check(plane.stream_create(&stream), "stream_create");

  // Empty batch calls (n <= 0 / batch <= 0) must be no-ops without launching a 0-block grid.
  EXPECT_EQ(plane.ple_rows(stream, nullptr, nullptr, 0, nullptr, nullptr, nullptr), 0);
  EXPECT_EQ(plane.ple_rows(stream, nullptr, nullptr, -1, nullptr, nullptr, nullptr), 0);
  plane.transpose_f32(stream, nullptr, nullptr, 0, 1);
  plane.transpose_f32(stream, nullptr, nullptr, 16, 0);
  if (plane.embed_rows) {
    plane.embed_rows(stream, nullptr, nullptr, nullptr, 0, 128);
    plane.embed_rows(stream, nullptr, nullptr, nullptr, 2, 0);
  }
  plane.Check(plane.stream_sync(stream), "stream_sync(empty launches)");

  // Non-multiple-of-32 transpose_f32 (n = 35, batch = 2).
  constexpr int kN = 35;
  constexpr int kBatch = 2;
  std::vector<float> h_src(kBatch * kN * kN);
  std::vector<float> h_dst(kBatch * kN * kN, -1.0f);
  for (int b = 0; b < kBatch; ++b) {
    for (int r = 0; r < kN; ++r) {
      for (int c = 0; c < kN; ++c) {
        h_src[(b * kN + r) * kN + c] = static_cast<float>(b * 10000 + r * 100 + c);
      }
    }
  }
  PlaneBuffer d_src{plane, h_src.size() * sizeof(float), stream};
  PlaneBuffer d_dst{plane, h_dst.size() * sizeof(float), stream};
  plane.Check(plane.memcpy_h2d(d_src.data(), h_src.data(), h_src.size() * sizeof(float), stream), "memcpy_h2d");
  plane.transpose_f32(stream, d_src.data(), d_dst.data(), kN, kBatch);
  plane.Check(plane.memcpy_d2h(h_dst.data(), d_dst.data(), h_dst.size() * sizeof(float), stream), "memcpy_d2h");
  plane.Check(plane.stream_sync(stream), "stream_sync(transpose)");
  plane.stream_destroy(stream);

  for (int b = 0; b < kBatch; ++b) {
    for (int r = 0; r < kN; ++r) {
      for (int c = 0; c < kN; ++c) {
        EXPECT_FLOAT_EQ(h_dst[(b * kN + c) * kN + r], h_src[(b * kN + r) * kN + c])
            << "b=" << b << " r=" << r << " c=" << c;
      }
    }
  }
}

TEST(Qwen4PlaneTest, StagedPleIsolatesMultipleTablesIgnoresUnrelatedMemcpyAndTearsDown) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0 || !plane.set_ple_host_params) {
    GTEST_SKIP() << "No CUDA device or staged PLE support available";
  }
  void* stream = nullptr;
  plane.Check(plane.stream_create(&stream), "stream_create");

  // Two distinct staged PLE tables (`pad_ = 1`) with 1 head, head_dim = 4, 4 rows.
  // FP8 E4M3 0x38 = 1.0f, 0x40 = 2.0f.
  std::vector<unsigned char> shard1(16, 0x38u);  // 1.0f * scale(1.0f) -> bf16 1.0f (0x3F80)
  std::vector<unsigned char> shard2(16, 0x40u);  // 2.0f * scale(2.0f) -> bf16 4.0f (0x4080)

  auto make_staged_params = [](const unsigned char* shard_ptr, float scale) {
    Qwen4PleParams p{};
    p.n_heads = 1;
    p.head_dim = 4;
    p.heads_per_ngram = 1;
    p.n_shards = 1;
    p.mult[0] = 1;
    p.vocab[0] = 4;
    p.offset[0] = 0;
    p.shard_end[0] = 4;
    p.shard_ptr[0] = shard_ptr;
    p.scale = scale;
    p.pad_ = 1;
    p.eos = 99;
    p.capacity = 16;
    return p;
  };

  Qwen4PleParams p1 = make_staged_params(shard1.data(), 1.0f);
  Qwen4PleParams p2 = make_staged_params(shard2.data(), 2.0f);
  plane.set_ple_host_params(&p1);
  plane.set_ple_host_params(&p2);

  PlaneBuffer d_p1{plane, sizeof(Qwen4PleParams), stream};
  PlaneBuffer d_p2{plane, sizeof(Qwen4PleParams), stream};
  plane.Check(plane.memcpy_h2d(d_p1.data(), &p1, sizeof(Qwen4PleParams), stream), "upload p1");
  plane.Check(plane.memcpy_h2d(d_p2.data(), &p2, sizeof(Qwen4PleParams), stream), "upload p2");

  // Unrelated memcpy_h2d of sizeof(Qwen4PleParams) whose leading ints look like valid n_heads/head_dim/n_shards.
  Qwen4PleParams fake_payload{};
  fake_payload.n_heads = 1;
  fake_payload.head_dim = 4;
  fake_payload.n_shards = 1;
  fake_payload.pad_ = 1;
  fake_payload.shard_ptr[0] = reinterpret_cast<const unsigned char*>(uintptr_t{0xDEADBEEFu});
  PlaneBuffer d_unrelated{plane, sizeof(Qwen4PleParams), stream};
  plane.Check(plane.memcpy_h2d(d_unrelated.data(), &fake_payload, sizeof(Qwen4PleParams), stream),
              "unrelated memcpy_h2d");

  const int64_t h_tokens[2] = {1, 2};
  const int64_t h_ctx_in[2] = {0, 0};
  PlaneBuffer d_tokens{plane, sizeof(h_tokens), stream};
  PlaneBuffer d_ctx_in{plane, sizeof(h_ctx_in), stream};
  PlaneBuffer d_ctx_out{plane, sizeof(h_ctx_in), stream};
  PlaneBuffer d_out1{plane, 2 * 4 * sizeof(uint16_t), stream};
  PlaneBuffer d_out2{plane, 2 * 4 * sizeof(uint16_t), stream};
  plane.Check(plane.memcpy_h2d(d_tokens.data(), h_tokens, sizeof(h_tokens), stream), "tokens");
  plane.Check(plane.memcpy_h2d(d_ctx_in.data(), h_ctx_in, sizeof(h_ctx_in), stream), "ctx_in");

  // Both tables must gather from their own shard and cache independently despite p2 being registered second.
  EXPECT_EQ(plane.ple_rows(stream, d_p1.data(), d_tokens.data(), 2, d_ctx_in.data(), d_ctx_out.data(), d_out1.data()), 0);
  EXPECT_EQ(plane.ple_rows(stream, d_p2.data(), d_tokens.data(), 2, d_ctx_in.data(), d_ctx_out.data(), d_out2.data()), 0);

  std::vector<uint16_t> out1(8, 0), out2(8, 0);
  plane.Check(plane.memcpy_d2h(out1.data(), d_out1.data(), out1.size() * sizeof(uint16_t), stream), "d2h out1");
  plane.Check(plane.memcpy_d2h(out2.data(), d_out2.data(), out2.size() * sizeof(uint16_t), stream), "d2h out2");
  plane.Check(plane.stream_sync(stream), "sync");

  for (uint16_t v : out1) EXPECT_EQ(v, 0x3F80u);  // bf16(1.0f)
  for (uint16_t v : out2) EXPECT_EQ(v, 0x4080u);  // bf16(4.0f)

  // Updating p1 in-place and re-registering must invalidate p1's N-gram row cache.
  std::fill(shard1.begin(), shard1.end(), 0x40u);  // 2.0f * scale(1.0f) -> bf16 2.0f (0x4000)
  plane.set_ple_host_params(&p1);
  EXPECT_EQ(plane.ple_rows(stream, d_p1.data(), d_tokens.data(), 2, d_ctx_in.data(), d_ctx_out.data(), d_out1.data()), 0);
  plane.Check(plane.memcpy_d2h(out1.data(), d_out1.data(), out1.size() * sizeof(uint16_t), stream), "d2h out1 updated");
  plane.Check(plane.stream_sync(stream), "sync updated");
  for (uint16_t v : out1) EXPECT_EQ(v, 0x4000u);  // bf16(2.0f)

  // Unregistering p2 leaves p1 operational and tears down p2's staged state.
  if (plane.unset_ple_host_params) {
    plane.unset_ple_host_params(&p2);
  }
  std::fill(out1.begin(), out1.end(), 0);
  EXPECT_EQ(plane.ple_rows(stream, d_p1.data(), d_tokens.data(), 2, d_ctx_in.data(), d_ctx_out.data(), d_out1.data()), 0);
  plane.Check(plane.memcpy_d2h(out1.data(), d_out1.data(), out1.size() * sizeof(uint16_t), stream), "d2h out1 after unset");
  plane.Check(plane.stream_sync(stream), "sync after unset");
  for (uint16_t v : out1) EXPECT_EQ(v, 0x4000u);

  if (plane.release_ple_workspace) {
    plane.release_ple_workspace();
  }
  plane.stream_destroy(stream);
}

namespace {

constexpr int kCudaErrorInvalidValue = 1;
constexpr int kCudaErrorInvalidDevice = 101;
constexpr int kCudaErrorStreamCaptureUnsupported = 900;
constexpr int kCudaErrorMemoryAllocation = 2;

// Keeps the plane library loaded independently of the Qwen4Plane objects that load it, and gives access to the test hooks the
// library exports when it is built with QWEN4_PLANE_TEST_HOOKS (see qwen4_plane_abi.h). The library holds process-wide state,
// the staged PLE tables; holding it open is what lets a test look at that state after the loaders that used it are gone.
class PlaneModuleReference {
 public:
  explicit PlaneModuleReference(const std::filesystem::path& path) {
#if defined(_WIN32)
    handle_ = LoadLibraryW(ResolveWindowsSharedLibraryPath(path).wstring().c_str());
#else
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (handle_ != nullptr) {
      inject_fault_ = Symbol<Qwen4PlaneTestInjectFaultFn>("qwen4_plane_test_inject_staged_fault");
      stats_ = Symbol<Qwen4PlaneTestStatsFn>("qwen4_plane_test_stats");
      peek_last_error_ = Symbol<Qwen4PlaneTestPeekLastErrorFn>("qwen4_plane_test_peek_last_error");
      stream_capture_ = Symbol<Qwen4PlaneTestStreamCaptureFn>("qwen4_plane_test_stream_capture");
      device_count_ = Symbol<Qwen4PlaneTestDeviceCountFn>("qwen4_plane_test_device_count");
    }
  }

  ~PlaneModuleReference() {
    if (handle_ == nullptr) return;
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(handle_));
#else
    dlclose(handle_);
#endif
  }

  PlaneModuleReference(const PlaneModuleReference&) = delete;
  PlaneModuleReference& operator=(const PlaneModuleReference&) = delete;

  bool HasHooks() const {
    return inject_fault_ != nullptr && stats_ != nullptr && peek_last_error_ != nullptr && stream_capture_ != nullptr &&
           device_count_ != nullptr;
  }

  // The (skip + 1)-th execution of `site` from now on fails once with `error`.
  void Arm(Qwen4PlaneFaultSite site, int skip, int error) const { EXPECT_EQ(inject_fault_(site, skip, error), 0); }

  void Disarm() const { inject_fault_(QWEN4_PLANE_FAULT_NONE, 0, 0); }

  Qwen4PlaneTestStats Stats() const {
    Qwen4PlaneTestStats stats{};
    EXPECT_EQ(stats_(&stats), 0);
    return stats;
  }

  // The last CUDA error of the calling thread, as the module's CUDA runtime sees it.
  int PeekLastError() const { return peek_last_error_(); }

  // Starts and ends the capture of `stream` into a CUDA graph that is thrown away; both return the CUDA error of the call.
  int BeginCapture(void* stream) const { return stream_capture_(stream, 1); }
  int EndCapture(void* stream) const { return stream_capture_(stream, 0); }

  // The number of GPUs, looked at without leaving an error behind as the last error of the thread.
  int DeviceCount() const { return device_count_(); }

 private:
  template <typename Function>
  Function Symbol(const char* name) const {
#if defined(_WIN32)
    return reinterpret_cast<Function>(GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
    return reinterpret_cast<Function>(dlsym(handle_, name));
#endif
  }

  void* handle_{};
  Qwen4PlaneTestInjectFaultFn inject_fault_{};
  Qwen4PlaneTestStatsFn stats_{};
  Qwen4PlaneTestPeekLastErrorFn peek_last_error_{};
  Qwen4PlaneTestStreamCaptureFn stream_capture_{};
  Qwen4PlaneTestDeviceCountFn device_count_{};
};

// Captures a stream into a CUDA graph for as long as it lives, so that a failing assertion cannot leave the stream capturing.
class StreamCapture {
 public:
  StreamCapture(const PlaneModuleReference& module, void* stream) : module_{module}, stream_{stream} {
    active_ = module_.BeginCapture(stream_) == 0;
  }
  ~StreamCapture() { End(); }
  StreamCapture(const StreamCapture&) = delete;
  StreamCapture& operator=(const StreamCapture&) = delete;

  bool active() const { return active_; }

  // Ends the capture. Returns the CUDA error of ending it, which is not 0 when something invalidated the capture.
  int End() {
    if (!active_) return 0;
    active_ = false;
    return module_.EndCapture(stream_);
  }

 private:
  const PlaneModuleReference& module_;
  void* stream_;
  bool active_{};
};

class PlaneStream {
 public:
  explicit PlaneStream(Qwen4Plane& plane) : plane_{plane} {
    plane_.Check(plane_.stream_create(&stream_), "stream_create");
  }
  ~PlaneStream() { plane_.stream_destroy(stream_); }
  PlaneStream(const PlaneStream&) = delete;
  PlaneStream& operator=(const PlaneStream&) = delete;

  void* get() const { return stream_; }

 private:
  Qwen4Plane& plane_;
  void* stream_{};
};

// FP8 E4M3 codes of 1, 2, 3 and 4 and the bf16 bit patterns they dequantize to at a scale of 1.
constexpr std::array<unsigned char, 4> kAscendingRows = {0x38, 0x40, 0x44, 0x48};
constexpr std::array<unsigned char, 4> kDescendingRows = {0x48, 0x44, 0x40, 0x38};

uint16_t Bf16OfFp8(unsigned char code) {
  switch (code) {
    case 0x38:
      return 0x3F80;
    case 0x40:
      return 0x4000;
    case 0x44:
      return 0x4040;
    default:
      return 0x4080;
  }
}

// A PLE table registered with a plane, and the device buffers to call ple_rows and prep on it. The table has one head and four
// rows of four values, and only the token takes part in the n-gram hash, so token t gathers row t % 4. Row r holds the FP8 code
// row_codes[r]. By default the table is staged (Qwen4PleParams::pad_ == 1): its FP8 rows stay in host memory and the module
// gathers them there. A table that is not staged is addressed by the GPU, as the shards are when the CUDA driver maps them: its
// rows are in device memory, nothing is registered with set_ple_host_params and prep gathers them in the kernel.
class StagedPleRig {
 public:
  static constexpr size_t kRows = 4;
  static constexpr size_t kRowWidth = 4;
  static constexpr size_t kMaxTokens = 4200;
  static constexpr size_t kPositions = 16;  // the table's capacity: how many positions past_pos has room for
  static constexpr size_t kStateWords = QWEN4_PLANE_STATE_MIN_WORDS;
  static_assert(kStateWords >= 14, "the state has to reach word 13, the draft token of row 7 of a fold");
  static constexpr size_t kMaxFoldRows = 8;
  // The words of the state that hold the token of row r of a fold step: row 0 reads word 0, row 1 word 2 and rows 2..7 words
  // 8..13.
  static constexpr std::array<size_t, kMaxFoldRows> kFoldTokenWords = {0, 2, 8, 9, 10, 11, 12, 13};

  // `scale` is that of Qwen4PleParams: positive for FP8 shards (row_codes are FP8 E4M3 codes), the negative of the dequantization
  // scale for INT8 shards (row_codes are the int8 values).
  StagedPleRig(Qwen4Plane& plane, const std::array<unsigned char, kRows>& row_codes, float scale = 1.0f,
               bool staged = true)
      : StagedPleRig{plane, row_codes, nullptr, scale, staged} {}

  // The table of `table` as the GPU that is current now sees it: the same host table, a descriptor of it in the memory of this
  // GPU and the buffers and the stream of a call made on this GPU. It registers nothing, so `table` has to outlive it.
  StagedPleRig(Qwen4Plane& plane, const StagedPleRig& table)
      : StagedPleRig{plane, table.codes_, &table, 1.0f, table.staged_} {}

  ~StagedPleRig() {
    if (staged_ && unregister_on_destruction_) plane_.unset_ple_host_params(&params_);
  }

  StagedPleRig(const StagedPleRig&) = delete;
  StagedPleRig& operator=(const StagedPleRig&) = delete;

  const Qwen4PleParams& params() const { return params_; }
  const void* device_params() const { return d_params_.data(); }
  void* stream() const { return stream_.get(); }

  // Leaves the table registered with the module when the rig goes away, as a loader that never unregistered it would.
  void KeepTableRegisteredOnDestruction() { unregister_on_destruction_ = false; }

  // Registers the table afresh, which gives it an empty staged workspace.
  void ResetTable() {
    plane_.unset_ple_host_params(&params_);
    plane_.set_ple_host_params(&params_);
  }

  PlaneBuffer DeviceCopy(const Qwen4PleParams& params) {
    PlaneBuffer copy{plane_, sizeof(params), stream_.get()};
    Upload(copy, &params, sizeof(params));
    return copy;
  }

  // A resident table (pad_ == 0) with the rows of this one: its shard is in device memory, so ple_rows and prep launch the
  // device kernels on it and no staging takes part.
  struct ResidentTable {
    PlaneBuffer shard;
    PlaneBuffer descriptor;
  };

  ResidentTable MakeResidentTable() {
    ResidentTable table;
    table.shard = PlaneBuffer{plane_, shard_.size(), stream_.get()};
    Upload(table.shard, shard_.data(), shard_.size());
    Qwen4PleParams resident = params_;
    resident.pad_ = 0;
    resident.shard_ptr[0] = table.shard.data();
    table.descriptor = DeviceCopy(resident);
    return table;
  }

  int PleRows(const std::vector<int64_t>& tokens) {
    UploadTokens(tokens);
    return PleRowsOn(device_params(), device_tokens(), tokens.size());
  }

  void UploadTokens(const std::vector<int64_t>& tokens) { Upload(d_tokens_, tokens.data(), tokens.size() * sizeof(int64_t)); }
  const void* device_tokens() const { return d_tokens_.data(); }

  int PleRowsOn(const void* params, const void* tokens, size_t count) {
    return plane_.ple_rows(stream_.get(), params, tokens, static_cast<int>(count), d_ctx_in_.data(), d_ctx_out_.data(),
                           d_out_.data());
  }

  // prep with the token and the position in words of their own.
  int PrepGeneric(int64_t token, int64_t position, int pos_add, const void* params = nullptr) {
    UploadPrepWords(token, position);
    return PrepUploaded(pos_add, params);
  }

  // The two halves of PrepGeneric, for a caller that cannot copy while it calls (a stream being captured).
  void UploadPrepWords(int64_t token, int64_t position) {
    Upload(d_tok_, &token, sizeof(token));
    Upload(d_pos_, &position, sizeof(position));
  }

  int PrepUploaded(int pos_add, const void* params = nullptr) {
    return Prep(params, d_tok_.data(), d_pos_.data(), pos_add, d_ctx_in_.data());
  }

  // prep for row 0 of a fold: the token and the position are words 0 and 1 of the state (kStateWords words), which also holds
  // the tokens of the other rows (word 2 for row 1, words 8..13 for rows 2..7).
  int PrepRowZero(const std::array<int64_t, kStateWords>& state) {
    Upload(d_state_, state.data(), sizeof(state));
    return Prep(nullptr, d_state_.data(), d_state_.data() + sizeof(int64_t), 0, d_ctx_in_.data());
  }

  // prep for row 1..7 of the fold whose row 0 ran last: its context in is the previous row's context out.
  int PrepFoldRow(int pos_add) {
    const size_t token_word = pos_add == 1 ? 2 : static_cast<size_t>(6 + pos_add);
    return Prep(nullptr, d_state_.data() + token_word * sizeof(int64_t), d_state_.data() + sizeof(int64_t), pos_add,
                d_ctx_out_.data());
  }

  // prep for the `rows` rows of a fold step in one call, which a negative pos_add asks for: row r takes its token from
  // the state word of row r (kFoldTokenWords) and runs at position state[1] + r. A fold reads the whole control block of
  // its slot; word 14, the active verify row count, is zero here: every row is prepared.
  int PrepFoldStep(const std::array<int64_t, kStateWords>& state, int rows, const void* params = nullptr) {
    std::array<int64_t, QWEN4_PLANE_CTL_WORDS_PER_SLOT> slot{};
    std::copy(state.begin(), state.end(), slot.begin());
    Upload(d_state_, slot.data(), sizeof(slot));
    return Prep(params, d_state_.data(), d_state_.data() + sizeof(int64_t), -rows, d_ctx_in_.data());
  }

  // What PrepFoldStep has to leave in the outputs that FillOutputs(0xAB) set: for every row its graph inputs, its slot of
  // past_pos, its PLE row and its context (the token before it, then its own); only row 0 gives the committed length. Whatever
  // lies past the last row, and the state, are untouched.
  void ExpectFoldStepResult(const std::array<int64_t, kStateWords>& state, int rows) {
    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    const size_t count = static_cast<size_t>(rows);
    const int64_t position = state[1];
    std::vector<int64_t> tokens;
    std::vector<int64_t> input_ids(kMaxFoldRows, filled);
    std::vector<int64_t> position_ids(kMaxFoldRows, filled);
    std::vector<int64_t> contexts(2 * kMaxFoldRows, filled);
    std::vector<int64_t> past_pos(kPositions, filled);
    for (size_t r = 0; r < count; ++r) {
      const int64_t token = state[kFoldTokenWords[r]];
      const int64_t row_position = position + static_cast<int64_t>(r);
      tokens.push_back(token);
      input_ids[r] = token;
      position_ids[r] = row_position;
      contexts[2 * r] = r == 0 ? 0 : tokens[r - 1];  // the context in of the rig is zero
      contexts[2 * r + 1] = token;
      past_pos[static_cast<size_t>(row_position)] = row_position;
    }
    EXPECT_EQ(Read<int64_t>(d_input_ids_, kMaxFoldRows), input_ids);
    EXPECT_EQ(Read<int64_t>(d_position_ids_, kMaxFoldRows), position_ids);
    EXPECT_EQ(Read<int64_t>(d_ctx_out_, 2 * kMaxFoldRows), contexts);
    EXPECT_EQ(Read<int64_t>(d_past_pos_, kPositions), past_pos);
    EXPECT_EQ(Read<int>(d_committed_, 1)[0], position) << "the committed length is that of row 0";
    std::vector<uint16_t> ple = ExpectedPle(tokens);
    ple.resize((count + 1) * kRowWidth, 0xABAB);
    EXPECT_EQ(ReadPle(count + 1), ple);
    EXPECT_EQ(Read<int64_t>(d_state_, kStateWords), std::vector<int64_t>(state.begin(), state.end()));
  }

  // prep_tree_staged of the tree rows `tokens` (parents[0] = -1, parents[r] < r) whose root runs at `position` after
  // the context `ctx_in`; the rows' outputs follow one another in the rig's buffers.
  int PrepTree(int64_t position, const std::array<int64_t, 2>& ctx_in, const std::vector<int64_t>& tokens,
               const std::vector<int32_t>& parents, const std::vector<int32_t>& depths) {
    std::array<int64_t, QWEN4_PLANE_CTL_WORDS_PER_SLOT> state{};
    state[1] = position;
    Upload(d_state_, state.data(), sizeof(state));
    Upload(d_ctx_in_, ctx_in.data(), sizeof(ctx_in));
    return plane_.prep_tree_staged(
        stream_.get(), device_params(), static_cast<int>(tokens.size()), tokens.data(), parents.data(), depths.data(),
        d_ctx_in_.data(), d_ctx_out_.data(), 2 * sizeof(int64_t), d_input_ids_.data(), d_position_ids_.data(),
        d_committed_.data(), d_past_pos_.data(), d_out_.data(), kRowWidth * sizeof(uint16_t), d_state_.data());
  }

  // What PrepTree has to leave in the outputs that FillOutputs(0xAB) set for its first `prepared` rows: each row is a
  // per-row prep of its token at position + depth whose context is the one its parent produced (row 0: ctx_in), and
  // only row 0 gives the committed length. The rows past `prepared` are untouched.
  void ExpectTreeResult(int64_t position, const std::array<int64_t, 2>& ctx_in, const std::vector<int64_t>& tokens,
                        const std::vector<int32_t>& parents, const std::vector<int32_t>& depths, size_t prepared) {
    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    std::vector<int64_t> input_ids(kMaxFoldRows, filled);
    std::vector<int64_t> position_ids(kMaxFoldRows, filled);
    std::vector<int64_t> contexts(2 * kMaxFoldRows, filled);
    std::vector<int64_t> past_pos(kPositions, filled);
    for (size_t r = 0; r < prepared; ++r) {
      const int64_t row_position = position + depths[r];
      input_ids[r] = tokens[r];
      position_ids[r] = row_position;
      contexts[2 * r] = r == 0 ? ctx_in[1] : tokens[static_cast<size_t>(parents[r])];
      contexts[2 * r + 1] = tokens[r];
      past_pos[static_cast<size_t>(row_position)] = row_position;
    }
    EXPECT_EQ(Read<int64_t>(d_input_ids_, kMaxFoldRows), input_ids);
    EXPECT_EQ(Read<int64_t>(d_position_ids_, kMaxFoldRows), position_ids);
    EXPECT_EQ(Read<int64_t>(d_ctx_out_, 2 * kMaxFoldRows), contexts);
    EXPECT_EQ(Read<int64_t>(d_past_pos_, kPositions), past_pos);
    if (prepared > 0) EXPECT_EQ(Read<int>(d_committed_, 1)[0], position) << "the committed length is that of row 0";
    std::vector<uint16_t> ple = ExpectedPle({tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(prepared)});
    ple.resize(tokens.size() * kRowWidth, 0xABAB);
    EXPECT_EQ(ReadPle(tokens.size()), ple);
  }

  void FillOutputs(int byte) {
    for (const PlaneBuffer* buffer : Outputs()) {
      plane_.Check(plane_.device_memset(buffer->data(), byte, buffer->size(), stream_.get()), "device_memset");
    }
    Sync();
  }

  bool OutputsAre(uint8_t byte) {
    for (const PlaneBuffer* buffer : Outputs()) {
      for (uint8_t value : Read<uint8_t>(*buffer, buffer->size())) {
        if (value != byte) return false;
      }
    }
    return true;
  }

  std::vector<uint16_t> ReadPle(size_t tokens) { return Read<uint16_t>(d_out_, tokens * kRowWidth); }

  std::vector<uint16_t> ExpectedPle(const std::vector<int64_t>& tokens) const {
    std::vector<uint16_t> expected;
    for (int64_t token : tokens) {
      const unsigned char code = codes_[static_cast<size_t>(token) % kRows];
      const uint16_t value = params_.scale < 0.0f
                                 ? Bf16Bits(static_cast<float>(static_cast<int8_t>(code)) * -params_.scale)
                                 : Bf16OfFp8(code);
      expected.insert(expected.end(), kRowWidth, value);
    }
    return expected;
  }

  // What prep has to produce for `token` at `position`: the graph row inputs, its PLE row and the next context, whose first
  // word is `c1`, the token before it.
  void ExpectPrepResult(int64_t token, int64_t position, int64_t c1) {
    EXPECT_EQ(Read<int64_t>(d_input_ids_, 1)[0], token);
    EXPECT_EQ(Read<int64_t>(d_position_ids_, 1)[0], position);
    EXPECT_EQ(Read<int>(d_committed_, 1)[0], position);
    EXPECT_EQ(Read<int64_t>(d_past_pos_, kPositions)[static_cast<size_t>(position)], position);
    EXPECT_EQ(Read<int64_t>(d_ctx_out_, 2), (std::vector<int64_t>{c1, token}));
    EXPECT_EQ(ReadPle(1), ExpectedPle({token}));
  }

 private:
  StagedPleRig(Qwen4Plane& plane, const std::array<unsigned char, kRows>& row_codes, const StagedPleRig* table,
               float scale = 1.0f, bool staged = true)
      : plane_{plane},
        codes_{row_codes},
        staged_{staged},
        stream_{plane},
        d_params_{plane, sizeof(Qwen4PleParams), stream_.get()},
        d_shard_{plane, kRows * kRowWidth, stream_.get()},
        d_tokens_{plane, kMaxTokens * sizeof(int64_t), stream_.get()},
        d_ctx_in_{plane, 2 * sizeof(int64_t), stream_.get()},
        d_ctx_out_{plane, 2 * kMaxFoldRows * sizeof(int64_t), stream_.get()},
        d_out_{plane, kMaxTokens * kRowWidth * sizeof(uint16_t), stream_.get()},
        d_tok_{plane, sizeof(int64_t), stream_.get()},
        d_pos_{plane, sizeof(int64_t), stream_.get()},
        d_state_{plane, QWEN4_PLANE_CTL_WORDS_PER_SLOT * sizeof(int64_t), stream_.get()},
        d_input_ids_{plane, kMaxFoldRows * sizeof(int64_t), stream_.get()},
        d_position_ids_{plane, kMaxFoldRows * sizeof(int64_t), stream_.get()},
        d_committed_{plane, sizeof(int), stream_.get()},
        d_past_pos_{plane, kPositions * sizeof(int64_t), stream_.get()} {
    if (table != nullptr) {
      params_ = table->params_;
      unregister_on_destruction_ = false;
      Upload(d_params_, &params_, sizeof(params_));
      return;
    }
    for (size_t row = 0; row < kRows; ++row) {
      std::fill_n(shard_.begin() + row * kRowWidth, kRowWidth, codes_[row]);
    }
    params_.n_heads = 1;
    params_.head_dim = static_cast<int>(kRowWidth);
    params_.heads_per_ngram = 1;
    params_.n_shards = 1;
    params_.mult[0] = 1;
    params_.vocab[0] = static_cast<long long>(kRows);
    params_.shard_end[0] = static_cast<long long>(kRows);
    if (staged_) {
      params_.shard_ptr[0] = shard_.data();
    } else {
      Upload(d_shard_, shard_.data(), shard_.size());
      params_.shard_ptr[0] = d_shard_.data();
    }
    params_.scale = scale;
    params_.pad_ = staged_ ? 1 : 0;
    params_.eos = 99;
    params_.capacity = static_cast<long long>(kPositions);
    Upload(d_params_, &params_, sizeof(params_));
    if (staged_) plane_.set_ple_host_params(&params_);
  }

  int Prep(const void* params, const void* tok_ptr, const void* pos_ptr, int pos_add, const void* ctx_in) {
    return plane_.prep(stream_.get(), params != nullptr ? params : device_params(), tok_ptr, pos_ptr, pos_add, ctx_in,
                       d_ctx_out_.data(), d_input_ids_.data(), d_position_ids_.data(), d_committed_.data(),
                       d_past_pos_.data(), d_out_.data(), d_state_.data());
  }

  std::array<const PlaneBuffer*, 6> Outputs() const {
    return {&d_out_, &d_ctx_out_, &d_input_ids_, &d_position_ids_, &d_committed_, &d_past_pos_};
  }

  void Upload(const PlaneBuffer& buffer, const void* host, size_t bytes) {
    plane_.Check(plane_.memcpy_h2d(buffer.data(), host, bytes, stream_.get()), "memcpy_h2d");
  }

  void Sync() { plane_.Check(plane_.stream_sync(stream_.get()), "stream_sync"); }

  template <typename T>
  std::vector<T> Read(const PlaneBuffer& buffer, size_t count) {
    std::vector<T> values(count);
    plane_.Check(plane_.memcpy_d2h(values.data(), buffer.data(), count * sizeof(T), stream_.get()), "memcpy_d2h");
    Sync();
    return values;
  }

  Qwen4Plane& plane_;
  std::array<unsigned char, kRows> codes_;
  const bool staged_;
  PlaneStream stream_;
  std::array<unsigned char, kRows * kRowWidth> shard_{};
  Qwen4PleParams params_{};
  bool unregister_on_destruction_{true};
  PlaneBuffer d_params_, d_shard_, d_tokens_, d_ctx_in_, d_ctx_out_, d_out_;
  PlaneBuffer d_tok_, d_pos_, d_state_, d_input_ids_, d_position_ids_, d_committed_, d_past_pos_;
};

// The fold step of every width a verify step has (S=2 .. S=8), prepared in one call and checked row by row.
void ExpectEveryFoldStepWidthIsPreparedInOneCall(Qwen4Plane& plane, const std::array<unsigned char, 4>& codes, float scale,
                                                 bool staged) {
  ASSERT_NE(plane.capabilities & QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, 0ull);
  StagedPleRig rig{plane, codes, scale, staged};
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 5, 2, 0, 0, 0, 0, 0, 1, 6, 9, 4, 3, 10};
  for (int rows = 2; rows <= static_cast<int>(StagedPleRig::kMaxFoldRows); ++rows) {
    SCOPED_TRACE(std::string{staged ? "staged table, " : "device table, "} + std::to_string(rows) + " rows");
    rig.FillOutputs(0xAB);
    ASSERT_EQ(rig.PrepFoldStep(state, rows), 0);
    rig.ExpectFoldStepResult(state, rows);
  }
}

// One CUDA step of the staged path that a test makes fail: the (skip + 1)-th execution of `site` in the call.
struct StagingStep {
  const char* name;
  Qwen4PlaneFaultSite site;
  int skip;
  bool buffers_published;  // the staging buffers already belong to the workspace when this step runs
};

// The CUDA steps of the first call made on a table, in the order the module runs them.
std::vector<StagingStep> PleRowsSteps() {
  return {
      {"read the table back from the device", QWEN4_PLANE_FAULT_COPY, 0, false},
      {"wait for the table read back", QWEN4_PLANE_FAULT_SYNC, 0, false},
      {"allocate the scalar words", QWEN4_PLANE_FAULT_HOST_ALLOC, 0, false},
      {"allocate the prep ring", QWEN4_PLANE_FAULT_HOST_ALLOC, 1, false},
      {"map the prep ring", QWEN4_PLANE_FAULT_DEVICE_ALIAS, 0, false},
      {"allocate the n-gram row cache", QWEN4_PLANE_FAULT_HOST_MALLOC, 0, false},
      {"allocate the token buffer", QWEN4_PLANE_FAULT_HOST_ALLOC, 2, false},
      {"allocate the FP8 row buffer", QWEN4_PLANE_FAULT_HOST_ALLOC, 3, false},
      {"map the FP8 row buffer", QWEN4_PLANE_FAULT_DEVICE_ALIAS, 1, false},
      {"create the completion event", QWEN4_PLANE_FAULT_EVENT_CREATE, 0, true},
      {"copy the tokens", QWEN4_PLANE_FAULT_COPY, 1, true},
      {"copy the context", QWEN4_PLANE_FAULT_COPY, 2, true},
      {"wait for the copies", QWEN4_PLANE_FAULT_SYNC, 1, true},
  };
}

std::vector<StagingStep> PrepGenericSteps() {
  return {
      {"read the table back from the device", QWEN4_PLANE_FAULT_COPY, 0, false},
      {"wait for the table read back", QWEN4_PLANE_FAULT_SYNC, 0, false},
      {"allocate the scalar words", QWEN4_PLANE_FAULT_HOST_ALLOC, 0, false},
      {"allocate the prep ring", QWEN4_PLANE_FAULT_HOST_ALLOC, 1, false},
      {"map the prep ring", QWEN4_PLANE_FAULT_DEVICE_ALIAS, 0, false},
      {"allocate the n-gram row cache", QWEN4_PLANE_FAULT_HOST_MALLOC, 0, false},
      {"create the completion event", QWEN4_PLANE_FAULT_EVENT_CREATE, 0, true},
      {"copy the token", QWEN4_PLANE_FAULT_COPY, 1, true},
      {"copy the position", QWEN4_PLANE_FAULT_COPY, 2, true},
      {"copy the context", QWEN4_PLANE_FAULT_COPY, 3, true},
      {"wait for the copies", QWEN4_PLANE_FAULT_SYNC, 1, true},
  };
}

std::vector<StagingStep> PrepRowZeroSteps() {
  return {
      {"read the table back from the device", QWEN4_PLANE_FAULT_COPY, 0, false},
      {"wait for the table read back", QWEN4_PLANE_FAULT_SYNC, 0, false},
      {"allocate the scalar words", QWEN4_PLANE_FAULT_HOST_ALLOC, 0, false},
      {"allocate the prep ring", QWEN4_PLANE_FAULT_HOST_ALLOC, 1, false},
      {"map the prep ring", QWEN4_PLANE_FAULT_DEVICE_ALIAS, 0, false},
      {"allocate the n-gram row cache", QWEN4_PLANE_FAULT_HOST_MALLOC, 0, false},
      {"create the completion event", QWEN4_PLANE_FAULT_EVENT_CREATE, 0, true},
      {"copy the ctl words", QWEN4_PLANE_FAULT_COPY, 1, true},
      {"copy the context", QWEN4_PLANE_FAULT_COPY, 2, true},
      {"wait for the copies", QWEN4_PLANE_FAULT_SYNC, 1, true},
  };
}

// A call that is made on a table with an empty staged workspace, which has to stage everything from scratch.
struct ColdCall {
  std::function<int()> run;
  std::function<void()> expect_result;  // checks the outputs of a successful run
  long long pinned_buffers;             // pinned staging buffers a successful run leaves in the workspace
  long long capacity_rows;              // prefill capacity it leaves
  long long gathered_rows;
};

class Qwen4PlaneStagedPleTest : public ::testing::Test {
 protected:
  void SetUp() override {
    library_path_ = GetBuiltPlaneLibraryPath();
    if (!std::filesystem::exists(library_path_)) {
      GTEST_SKIP() << library_path_.string() << " not present";
    }
    module_ = std::make_unique<PlaneModuleReference>(library_path_);
    if (!module_->HasHooks()) {
      GTEST_SKIP() << "the plane library was built without QWEN4_PLANE_TEST_HOOKS";
    }
    plane_ = std::make_unique<Qwen4Plane>(library_path_);
    if (plane_->set_device(0) != 0 || !plane_->set_ple_host_params || !plane_->unset_ple_host_params) {
      GTEST_SKIP() << "No CUDA device or staged PLE support available";
    }
  }

  void TearDown() override {
    if (module_ && module_->HasHooks()) module_->Disarm();
    plane_.reset();
  }

  Qwen4PlaneTestStats Stats() const { return module_->Stats(); }
  void Arm(Qwen4PlaneFaultSite site, int skip, int error) const { module_->Arm(site, skip, error); }

  // Makes each of `steps` fail in turn on a first call and checks that the call returns exactly the injected error, runs no
  // gather or kernel and writes no output, that the staged workspace keeps nothing of the steps that had succeeded (the
  // buffers are all allocated or none is, and the capacity is only recorded with them), and that the same call then works.
  void ExpectEveryStagingStepFailsCleanly(StagedPleRig& rig, const std::vector<StagingStep>& steps, const ColdCall& call) {
    int index = 0;
    for (const StagingStep& step : steps) {
      SCOPED_TRACE(step.name);
      // Not a CUDA error code: only the failed step can have produced it.
      const int error = 1000 + index++;
      rig.ResetTable();
      rig.FillOutputs(0xAB);
      const Qwen4PlaneTestStats before = Stats();

      Arm(step.site, step.skip, error);
      EXPECT_EQ(call.run(), error);
      const Qwen4PlaneTestStats failed = Stats();
      EXPECT_EQ(failed.fault_armed, 0) << "the injected fault never fired";
      EXPECT_EQ(failed.gather_rows, before.gather_rows);
      EXPECT_EQ(failed.staged_launches, before.staged_launches);
      EXPECT_TRUE(rig.OutputsAre(0xAB));
      EXPECT_EQ(failed.live_pinned_allocations,
                before.live_pinned_allocations + (step.buffers_published ? call.pinned_buffers : 0));
      EXPECT_EQ(failed.prefill_capacity_rows, step.buffers_published ? call.capacity_rows : 0);

      EXPECT_EQ(call.run(), 0);
      const Qwen4PlaneTestStats retried = Stats();
      EXPECT_EQ(retried.gather_rows, before.gather_rows + call.gathered_rows);
      EXPECT_EQ(retried.staged_launches, before.staged_launches + 1);
      EXPECT_EQ(retried.live_pinned_allocations, before.live_pinned_allocations + call.pinned_buffers);
      EXPECT_EQ(retried.prefill_capacity_rows, call.capacity_rows);
      call.expect_result();
    }
  }

  // Both entry points fail on a capturing stream with cudaErrorStreamCaptureUnsupported, gather and launch nothing, write no
  // output and leave the capture whole, which ending it shows: a call that failed halfway through its own staging steps would
  // have invalidated it.
  void ExpectRefusedUnderCapture(StagedPleRig& rig, const void* descriptor, size_t token_count) {
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    {
      StreamCapture capture{*module_, rig.stream()};
      ASSERT_TRUE(capture.active());
      EXPECT_EQ(rig.PleRowsOn(descriptor, rig.device_tokens(), token_count), kCudaErrorStreamCaptureUnsupported);
      EXPECT_EQ(rig.PrepUploaded(0, descriptor), kCudaErrorStreamCaptureUnsupported);
      EXPECT_EQ(capture.End(), 0) << "the refused calls invalidated the capture";
    }
    const Qwen4PlaneTestStats after = Stats();
    EXPECT_EQ(after.gather_rows, before.gather_rows);
    EXPECT_EQ(after.staged_launches, before.staged_launches);
    EXPECT_TRUE(rig.OutputsAre(0xAB));
  }

  // A call whose completion event cannot be recorded cannot tell a later call on another stream when its kernel is done, so it
  // drains its stream instead (the outputs are complete) and still reports the failure. The call that follows has an event to
  // record again, succeeds and drains nothing.
  void ExpectAFailedEventRecordIsDrainedAndReported(StagedPleRig& rig, const std::function<int()>& run,
                                                    const std::function<void()>& expect_result) {
    constexpr int kInjectedError = 5000;
    rig.ResetTable();
    ASSERT_EQ(run(), 0);
    expect_result();
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();

    Arm(QWEN4_PLANE_FAULT_EVENT_RECORD, 0, kInjectedError);
    EXPECT_EQ(run(), kInjectedError);
    const Qwen4PlaneTestStats failed = Stats();
    EXPECT_EQ(failed.fault_armed, 0) << "the injected fault never fired";
    EXPECT_EQ(failed.staged_launches, before.staged_launches + 1);
    EXPECT_EQ(failed.unfenced_drains, before.unfenced_drains + 1) << "the stream was not drained";
    expect_result();

    rig.FillOutputs(0xAB);
    EXPECT_EQ(run(), 0);
    EXPECT_EQ(Stats().unfenced_drains, failed.unfenced_drains);
    expect_result();
  }

  std::filesystem::path library_path_;
  std::unique_ptr<PlaneModuleReference> module_;
  std::unique_ptr<Qwen4Plane> plane_;
};

TEST_F(Qwen4PlaneStagedPleTest, PleRowsReportsEveryFailedStagingStepAndPublishesNothingPartial) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const std::vector<int64_t> tokens = {1, 2};
  ColdCall call;
  call.run = [&] { return rig.PleRows(tokens); };
  call.expect_result = [&] { EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens)); };
  call.pinned_buffers = 4;
  call.capacity_rows = 4096;
  call.gathered_rows = 2;
  ExpectEveryStagingStepFailsCleanly(rig, PleRowsSteps(), call);
}

TEST_F(Qwen4PlaneStagedPleTest, PrepReportsEveryFailedStagingStepOnTheGenericPath) {
  StagedPleRig rig{*plane_, kAscendingRows};
  ColdCall call;
  call.run = [&] { return rig.PrepGeneric(6, 5, 0); };
  call.expect_result = [&] { rig.ExpectPrepResult(6, 5, 0); };
  call.pinned_buffers = 2;
  call.capacity_rows = 0;
  call.gathered_rows = 1;
  ExpectEveryStagingStepFailsCleanly(rig, PrepGenericSteps(), call);
}

TEST_F(Qwen4PlaneStagedPleTest, PrepReportsEveryFailedStagingStepOnRowZeroOfAFold) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 9, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0};
  ColdCall call;
  call.run = [&] { return rig.PrepRowZero(state); };
  call.expect_result = [&] { rig.ExpectPrepResult(7, 9, 0); };
  call.pinned_buffers = 2;
  call.capacity_rows = 0;
  call.gathered_rows = 1;
  ExpectEveryStagingStepFailsCleanly(rig, PrepRowZeroSteps(), call);
}

TEST_F(Qwen4PlaneStagedPleTest, PleRowsDrainsItsStreamWhenTheCompletionEventCannotBeRecorded) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const std::vector<int64_t> tokens = {1, 2};
  ExpectAFailedEventRecordIsDrainedAndReported(
      rig, [&] { return rig.PleRows(tokens); },
      [&] { EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens)); });
}

TEST_F(Qwen4PlaneStagedPleTest, PrepDrainsItsStreamWhenTheCompletionEventCannotBeRecorded) {
  StagedPleRig rig{*plane_, kAscendingRows};
  ExpectAFailedEventRecordIsDrainedAndReported(
      rig, [&] { return rig.PrepGeneric(6, 5, 0); }, [&] { rig.ExpectPrepResult(6, 5, 0); });
}

// A failed refresh of the token and context words must not leave the previous call's words to be gathered from.
TEST_F(Qwen4PlaneStagedPleTest, PleRowsNeverGathersStaleTokensWhenARefreshFails) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  ASSERT_EQ(rig.PleRows({1, 2}), 0);

  const std::vector<int64_t> tokens = {0, 3};
  const struct {
    const char* name;
    Qwen4PlaneFaultSite site;
    int skip;
  } failures[] = {
      {"copy the tokens", QWEN4_PLANE_FAULT_COPY, 0},
      {"copy the context", QWEN4_PLANE_FAULT_COPY, 1},
      {"wait for the copies", QWEN4_PLANE_FAULT_SYNC, 0},
  };
  int index = 0;
  for (const auto& failure : failures) {
    SCOPED_TRACE(failure.name);
    const int error = 2000 + index++;
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    Arm(failure.site, failure.skip, error);
    EXPECT_EQ(rig.PleRows(tokens), error);
    const Qwen4PlaneTestStats after = Stats();
    EXPECT_EQ(after.fault_armed, 0);
    EXPECT_EQ(after.gather_rows, before.gather_rows);
    EXPECT_EQ(after.staged_launches, before.staged_launches);
    EXPECT_TRUE(rig.OutputsAre(0xAB));

    EXPECT_EQ(rig.PleRows(tokens), 0);
    EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));
  }
}

// Growing the prefill buffers replaces working buffers: when it fails the old ones, and their capacity, must stay.
TEST_F(Qwen4PlaneStagedPleTest, PleRowsGrowthIsAllOrNothing) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::vector<int64_t> short_tokens = {1, 2};
  ASSERT_EQ(rig.PleRows(short_tokens), 0);
  const Qwen4PlaneTestStats after_short = Stats();
  EXPECT_EQ(after_short.prefill_capacity_rows, 4096);

  std::vector<int64_t> long_tokens(4097);
  for (size_t i = 0; i < long_tokens.size(); ++i) long_tokens[i] = static_cast<int64_t>(i);

  const struct {
    const char* name;
    Qwen4PlaneFaultSite site;
  } failures[] = {
      {"allocate the larger token buffer", QWEN4_PLANE_FAULT_HOST_ALLOC},
      {"wait for earlier work before the old buffer is freed", QWEN4_PLANE_FAULT_SYNC},
  };
  int index = 0;
  for (const auto& failure : failures) {
    SCOPED_TRACE(failure.name);
    const int error = 3000 + index++;
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    Arm(failure.site, 0, error);
    EXPECT_EQ(rig.PleRows(long_tokens), error);
    const Qwen4PlaneTestStats failed = Stats();
    EXPECT_EQ(failed.fault_armed, 0);
    EXPECT_EQ(failed.prefill_capacity_rows, after_short.prefill_capacity_rows);
    EXPECT_EQ(failed.live_pinned_allocations, after_short.live_pinned_allocations);
    EXPECT_EQ(failed.gather_rows, before.gather_rows);
    EXPECT_EQ(failed.staged_launches, before.staged_launches);
    EXPECT_TRUE(rig.OutputsAre(0xAB));

    EXPECT_EQ(rig.PleRows(short_tokens), 0);
    EXPECT_EQ(rig.ReadPle(short_tokens.size()), rig.ExpectedPle(short_tokens));
  }

  EXPECT_EQ(rig.PleRows(long_tokens), 0);
  const Qwen4PlaneTestStats grown = Stats();
  EXPECT_EQ(grown.prefill_capacity_rows, 4097);
  EXPECT_EQ(grown.live_pinned_allocations, after_short.live_pinned_allocations);
  EXPECT_EQ(rig.ReadPle(long_tokens.size()), rig.ExpectedPle(long_tokens));
}

// Rows 1..7 of a fold reuse what row 0 read back and so run no staging step at all (a CUDA graph capture could not take one);
// a row 0 that failed leaves nothing for them to reuse.
TEST_F(Qwen4PlaneStagedPleTest, FoldRowsReuseTheRowZeroSnapshotOnlyWhenRowZeroSucceeded) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 9, 2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0};

  const Qwen4PlaneFaultSite staging_sites[] = {QWEN4_PLANE_FAULT_HOST_ALLOC, QWEN4_PLANE_FAULT_HOST_MALLOC,
                                               QWEN4_PLANE_FAULT_DEVICE_ALIAS, QWEN4_PLANE_FAULT_COPY,
                                               QWEN4_PLANE_FAULT_SYNC};
  for (Qwen4PlaneFaultSite site : staging_sites) {
    SCOPED_TRACE(site);
    module_->Disarm();
    ASSERT_EQ(rig.PrepRowZero(state), 0);
    Arm(site, 0, 4000);
    EXPECT_EQ(rig.PrepFoldRow(1), 0);
    EXPECT_EQ(Stats().fault_armed, 1) << "a fold row ran a staging step";
    rig.ExpectPrepResult(2, 10, 7);
  }

  const struct {
    const char* name;
    Qwen4PlaneFaultSite site;
    int skip;
  } failures[] = {
      {"copy the ctl words", QWEN4_PLANE_FAULT_COPY, 0},
      {"copy the context", QWEN4_PLANE_FAULT_COPY, 1},
      {"wait for the copies", QWEN4_PLANE_FAULT_SYNC, 0},
  };
  int index = 0;
  for (const auto& failure : failures) {
    SCOPED_TRACE(failure.name);
    const int row_zero_error = 4100 + index;
    const int fold_row_error = 4200 + index++;
    module_->Disarm();
    ASSERT_EQ(rig.PrepRowZero(state), 0);

    Arm(failure.site, failure.skip, row_zero_error);
    EXPECT_EQ(rig.PrepRowZero(state), row_zero_error);
    // Row 1 must read its own words (the first copy it makes fails) instead of trusting the snapshot of the earlier row 0.
    Arm(QWEN4_PLANE_FAULT_COPY, 0, fold_row_error);
    EXPECT_EQ(rig.PrepFoldRow(1), fold_row_error);
  }
}

// ple_rows lands its context words in the same pinned words the rows of a fold keep their draft tokens in, so it has to drop the
// snapshot: the row that follows reads its own token and context from the device, not what ple_rows left in the words.
TEST_F(Qwen4PlaneStagedPleTest, PleRowsBetweenTheRowsOfAFoldLeavesNothingForARowToReuse) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 9, 2, 0, 0, 0, 0, 0, 1, 0};
  ASSERT_EQ(rig.PrepRowZero(state), 0);
  ASSERT_EQ(rig.PleRows({3}), 0);

  // Row 1 is the draft token 2 one position after row 0, behind the context ple_rows left: (0, 3).
  ASSERT_EQ(rig.PrepFoldRow(1), 0);
  rig.ExpectPrepResult(2, 10, 3);
}

TEST_F(Qwen4PlaneStagedPleTest, PleCacheSlotsHonorsClampedOverridesAndFallsBackOnInvalidValues) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const auto slots_for = [&](std::optional<std::string> env_value) -> long long {
    Generators::test::ScopedEnvironmentVariable env{"ORT_QWEN4_PLE_CACHE_SLOTS", std::move(env_value)};
    rig.ResetTable();
    EXPECT_EQ(rig.PleRows({1}), 0);
    return Stats().ple_cache_slots;
  };

  // Positive values below 1024 clamp to the 1024-slot floor instead of the 131072-slot ceiling.
  EXPECT_EQ(slots_for("1"), 1024);
  EXPECT_EQ(slots_for("512"), 1024);
  EXPECT_EQ(slots_for("1024"), 1024);
  // Larger positive values round down to a power of two in [1024, 131072].
  EXPECT_EQ(slots_for("2048"), 2048);
  EXPECT_EQ(slots_for("3000"), 2048);
  EXPECT_EQ(slots_for("16384"), 16384);
  EXPECT_EQ(slots_for("65536"), 65536);
  EXPECT_EQ(slots_for("131072"), 131072);
  EXPECT_EQ(slots_for("262144"), 131072);

  // Empty, non-numeric, or non-positive values fall back to the normal memory heuristic.
  const long long heuristic_slots = slots_for(std::nullopt);
  EXPECT_TRUE(heuristic_slots == 16384 || heuristic_slots == 65536 || heuristic_slots == 131072) << heuristic_slots;
  for (const char* invalid : {"", "abc", "1024x", "0", "-512"}) {
    EXPECT_EQ(slots_for(invalid), heuristic_slots) << invalid;
  }
}

// A table that is staged but was never registered has no host rows to gather from: it has to be an error, not a silent no-op.
TEST_F(Qwen4PlaneStagedPleTest, AStagedTableThatWasNeverRegisteredIsAnErrorNotASilentSkip) {
  StagedPleRig rig{*plane_, kAscendingRows};
  std::array<unsigned char, StagedPleRig::kRows * StagedPleRig::kRowWidth> other_shard{};
  Qwen4PleParams unregistered = rig.params();
  unregistered.shard_ptr[0] = other_shard.data();
  const PlaneBuffer d_unregistered = rig.DeviceCopy(unregistered);

  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  EXPECT_EQ(rig.PleRows({1, 2}), 0);
  const Qwen4PlaneTestStats registered = Stats();
  EXPECT_EQ(registered.gather_rows, before.gather_rows + 2);

  rig.FillOutputs(0xAB);
  EXPECT_EQ(rig.PleRowsOn(d_unregistered.data(), rig.device_params(), 2), kCudaErrorInvalidValue);
  EXPECT_EQ(rig.PrepGeneric(1, 1, 0, d_unregistered.data()), kCudaErrorInvalidValue);
  // Fold rows (pos_add 1..3) with one staged table registered must also validate unknown descriptors instead of
  // assigning them to the single registered staged table.
  EXPECT_EQ(rig.PrepGeneric(1, 1, 1, d_unregistered.data()), kCudaErrorInvalidValue);
  const std::array<int64_t, StagedPleRig::kStateWords> fold_state = {7, 5, 2, 0, 0, 0, 0, 0, 1, 6, 9, 4, 3, 10};
  EXPECT_EQ(rig.PrepFoldStep(fold_state, 4, d_unregistered.data()), kCudaErrorInvalidValue);
  const Qwen4PlaneTestStats after = Stats();
  EXPECT_EQ(after.gather_rows, registered.gather_rows);
  EXPECT_EQ(after.staged_launches, registered.staged_launches);
  EXPECT_TRUE(rig.OutputsAre(0xAB));

  // Even when the staged registry is completely empty, an unregistered staged descriptor (pad_ == 1) must be rejected
  // with cudaErrorInvalidValue rather than launching the resident kernel on CPU-only shard pointers.
  plane_->release_ple_workspace();
  ASSERT_EQ(Stats().staged_tables, 0);
  rig.FillOutputs(0xAB);
  EXPECT_EQ(rig.PleRowsOn(d_unregistered.data(), rig.device_params(), 2), kCudaErrorInvalidValue);
  EXPECT_EQ(rig.PrepGeneric(1, 1, 0, d_unregistered.data()), kCudaErrorInvalidValue);
  EXPECT_EQ(rig.PrepFoldStep(fold_state, 4, d_unregistered.data()), kCudaErrorInvalidValue);
  EXPECT_TRUE(rig.OutputsAre(0xAB));
}

// Telling a staged table from a resident one takes a read back of its descriptor, which a capturing stream cannot make, so a
// descriptor that was not told apart by a call before the capture is an error there, with staged tables registered or not:
// taken for a resident table, a staged one would reach kernels that dereference host-only shard pointers on every replay.
TEST_F(Qwen4PlaneStagedPleTest, ADescriptorNotToldApartBeforeTheCaptureFailsTheCallAndNotTheCapture) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const std::vector<int64_t> tokens = {1, 2};
  rig.UploadTokens(tokens);
  rig.UploadPrepWords(6, 5);
  const PlaneBuffer descriptor = rig.DeviceCopy(rig.params());

  {
    SCOPED_TRACE("a staged table is registered");
    rig.ResetTable();
    ExpectRefusedUnderCapture(rig, descriptor.data(), tokens.size());
  }
  {
    SCOPED_TRACE("no staged table is registered");
    plane_->release_ple_workspace();
    ASSERT_EQ(Stats().staged_tables, 0);
    ExpectRefusedUnderCapture(rig, descriptor.data(), tokens.size());
  }
}

// What a staged table's kernels read is a row that the host gathered for one call, which a replay would use again: a staged
// table is refused on a capturing stream even once its descriptor is known, the rows of a fold that run no staging step
// included, and the refusal leaves the fold as it was.
TEST_F(Qwen4PlaneStagedPleTest, AStagedTableIsRefusedOnACapturingStreamEvenOnceItsDescriptorIsKnown) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::vector<int64_t> tokens = {1, 2};
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 9, 2, 0, 0, 0, 0, 0, 1, 0};
  ASSERT_EQ(rig.PleRows(tokens), 0);
  ASSERT_EQ(rig.PrepGeneric(6, 5, 0), 0);
  ASSERT_EQ(rig.PrepRowZero(state), 0);

  ExpectRefusedUnderCapture(rig, rig.device_params(), tokens.size());
  {
    StreamCapture capture{*module_, rig.stream()};
    ASSERT_TRUE(capture.active());
    EXPECT_EQ(rig.PrepFoldRow(1), kCudaErrorStreamCaptureUnsupported);
    EXPECT_EQ(capture.End(), 0) << "the refused call invalidated the capture";
  }

  ASSERT_EQ(rig.PrepFoldRow(1), 0);
  rig.ExpectPrepResult(2, 10, 7);
}

// A resident table needs none of that: its kernels read everything from device memory, so once a call made outside the capture
// has told its descriptor from a staged table's they are captured like any other kernel.
TEST_F(Qwen4PlaneStagedPleTest, AResidentTableStaysCapturableOnceItsDescriptorIsKnown) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::vector<int64_t> tokens = {1, 2};
  rig.UploadTokens(tokens);
  rig.UploadPrepWords(6, 5);
  const StagedPleRig::ResidentTable resident = rig.MakeResidentTable();

  ASSERT_EQ(rig.PleRowsOn(resident.descriptor.data(), rig.device_tokens(), tokens.size()), 0);
  EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));
  ASSERT_EQ(rig.PrepUploaded(0, resident.descriptor.data()), 0);
  rig.ExpectPrepResult(6, 5, 0);

  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  {
    StreamCapture capture{*module_, rig.stream()};
    ASSERT_TRUE(capture.active());
    EXPECT_EQ(rig.PleRowsOn(resident.descriptor.data(), rig.device_tokens(), tokens.size()), 0);
    EXPECT_EQ(rig.PrepUploaded(0, resident.descriptor.data()), 0);
    EXPECT_EQ(capture.End(), 0);
  }
  // The kernels were captured, not run, and no staged table took part.
  EXPECT_TRUE(rig.OutputsAre(0xAB));
  EXPECT_EQ(Stats().staged_launches, before.staged_launches);
}

// The completion events of a staged table's workspace belong to the GPU that was current when the table first staged something,
// and an event can only be recorded on a stream of its own GPU. With another GPU current the table is refused before anything
// is staged, gathered or launched, instead of failing at the end of the call; it keeps working on its own GPU, and unregistering
// it and registering it again lets it be staged on another one.
TEST_F(Qwen4PlaneStagedPleTest, AStagedTableIsRefusedOnAGpuOtherThanTheOneItWasStagedOn) {
  if (module_->DeviceCount() < 2) GTEST_SKIP() << "needs two GPUs";
  struct BackToGpu0 {
    Qwen4Plane& plane;
    ~BackToGpu0() { plane.set_device(0); }
  } back_to_gpu0{*plane_};
  const Qwen4PlaneTestStats start = Stats();
  {
    StagedPleRig rig{*plane_, kAscendingRows};
    ASSERT_EQ(rig.PleRows({1, 2}), 0);
    EXPECT_EQ(rig.ReadPle(2), rig.ExpectedPle({1, 2}));

    // The same table, called with GPU 1 current.
    ASSERT_EQ(plane_->set_device(1), 0);
    auto on_gpu1 = std::make_unique<StagedPleRig>(*plane_, rig);
    const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 9, 2, 0, 0, 0, 0, 0, 1, 0};
    on_gpu1->FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    EXPECT_EQ(on_gpu1->PleRows({1, 2}), kCudaErrorInvalidDevice);
    EXPECT_EQ(on_gpu1->PrepGeneric(6, 5, 0), kCudaErrorInvalidDevice);
    EXPECT_EQ(on_gpu1->PrepRowZero(state), kCudaErrorInvalidDevice);
    const Qwen4PlaneTestStats refused = Stats();
    EXPECT_EQ(refused.gather_rows, before.gather_rows);
    EXPECT_EQ(refused.staged_launches, before.staged_launches);
    EXPECT_EQ(refused.live_pinned_allocations, before.live_pinned_allocations);
    EXPECT_TRUE(on_gpu1->OutputsAre(0xAB));
    EXPECT_EQ(module_->PeekLastError(), 0);

    ASSERT_EQ(plane_->set_device(0), 0);
    rig.FillOutputs(0xAB);
    ASSERT_EQ(rig.PleRows({3, 0}), 0);
    EXPECT_EQ(rig.ReadPle(2), rig.ExpectedPle({3, 0}));

    // Unregistering the table drops its staged state, here from GPU 1 though the state belongs to GPU 0; after it is
    // registered again, the next call that stages it binds it anew.
    ASSERT_EQ(plane_->set_device(1), 0);
    rig.ResetTable();
    EXPECT_EQ(Stats().live_pinned_allocations, start.live_pinned_allocations);
    EXPECT_EQ(module_->PeekLastError(), 0);
    ASSERT_EQ(on_gpu1->PleRows({2, 3}), 0);
    EXPECT_EQ(on_gpu1->ReadPle(2), on_gpu1->ExpectedPle({2, 3}));
    on_gpu1.reset();

    ASSERT_EQ(plane_->set_device(0), 0);
    rig.FillOutputs(0xAB);
    EXPECT_EQ(rig.PleRows({1, 2}), kCudaErrorInvalidDevice);
    EXPECT_TRUE(rig.OutputsAre(0xAB));
  }
  // The table went away with GPU 0 current and its state bound to GPU 1.
  const Qwen4PlaneTestStats end = Stats();
  EXPECT_EQ(end.live_pinned_allocations, start.live_pinned_allocations);
  EXPECT_EQ(end.staged_tables, start.staged_tables);
  EXPECT_EQ(module_->PeekLastError(), 0);
}

// Concurrent or back-to-back staged ple_rows calls for the same table across two streams must fence the previous stream's
// kernel before reusing the shared mapped staging buffer.
TEST_F(Qwen4PlaneStagedPleTest, StagedPleRowsAcrossMultipleStreamsDoesNotCorruptInFlightReads) {
  StagedPleRig rig{*plane_, kAscendingRows};
  PlaneStream stream_a{*plane_};
  PlaneStream stream_b{*plane_};

  constexpr size_t kCount = 512;
  std::vector<int64_t> tokens_a(kCount, 0);  // row 0 -> 0x38 -> bf16 1.0f (0x3F80)
  std::vector<int64_t> tokens_b(kCount, 3);  // row 3 -> 0x48 -> bf16 4.0f (0x4080)
  const int64_t h_ctx[2] = {0, 0};

  PlaneBuffer d_tokens_a{*plane_, kCount * sizeof(int64_t), stream_a.get()};
  PlaneBuffer d_tokens_b{*plane_, kCount * sizeof(int64_t), stream_b.get()};
  PlaneBuffer d_ctx_in_a{*plane_, sizeof(h_ctx), stream_a.get()};
  PlaneBuffer d_ctx_in_b{*plane_, sizeof(h_ctx), stream_b.get()};
  PlaneBuffer d_ctx_out_a{*plane_, sizeof(h_ctx), stream_a.get()};
  PlaneBuffer d_ctx_out_b{*plane_, sizeof(h_ctx), stream_b.get()};
  PlaneBuffer d_out_a{*plane_, kCount * StagedPleRig::kRowWidth * sizeof(uint16_t), stream_a.get()};
  PlaneBuffer d_out_b{*plane_, kCount * StagedPleRig::kRowWidth * sizeof(uint16_t), stream_b.get()};

  plane_->Check(plane_->memcpy_h2d(d_tokens_a.data(), tokens_a.data(), kCount * sizeof(int64_t), stream_a.get()), "tok_a");
  plane_->Check(plane_->memcpy_h2d(d_tokens_b.data(), tokens_b.data(), kCount * sizeof(int64_t), stream_b.get()), "tok_b");
  plane_->Check(plane_->memcpy_h2d(d_ctx_in_a.data(), h_ctx, sizeof(h_ctx), stream_a.get()), "ctx_a");
  plane_->Check(plane_->memcpy_h2d(d_ctx_in_b.data(), h_ctx, sizeof(h_ctx), stream_b.get()), "ctx_b");

  ASSERT_EQ(plane_->ple_rows(stream_a.get(), rig.device_params(), d_tokens_a.data(), static_cast<int>(kCount),
                             d_ctx_in_a.data(), d_ctx_out_a.data(), d_out_a.data()),
            0);
  ASSERT_EQ(plane_->ple_rows(stream_b.get(), rig.device_params(), d_tokens_b.data(), static_cast<int>(kCount),
                             d_ctx_in_b.data(), d_ctx_out_b.data(), d_out_b.data()),
            0);

  std::vector<uint16_t> out_a(kCount * StagedPleRig::kRowWidth, 0);
  std::vector<uint16_t> out_b(kCount * StagedPleRig::kRowWidth, 0);
  plane_->Check(plane_->memcpy_d2h(out_a.data(), d_out_a.data(), out_a.size() * sizeof(uint16_t), stream_a.get()), "d2h_a");
  plane_->Check(plane_->memcpy_d2h(out_b.data(), d_out_b.data(), out_b.size() * sizeof(uint16_t), stream_b.get()), "d2h_b");
  plane_->Check(plane_->stream_sync(stream_a.get()), "sync_a");
  plane_->Check(plane_->stream_sync(stream_b.get()), "sync_b");

  for (uint16_t v : out_a) EXPECT_EQ(v, 0x3F80u);
  for (uint16_t v : out_b) EXPECT_EQ(v, 0x4080u);
}

// A fold step prepared in one call (a negative pos_add) of a staged table: every row is gathered, from the one copy of the
// control words and the context that the step makes and the one wait for the stream, and the rows are prepared by a single
// kernel launch; only row 0 gets the committed length, and no row is handed anything but device memory.
TEST_F(Qwen4PlaneStagedPleTest, ABatchedFoldStepPreparesEveryRowOfAStagedTable) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 5, 2, 0, 0, 0, 0, 0, 1, 6, 9, 4, 3, 10};
  for (int rows = 2; rows <= static_cast<int>(StagedPleRig::kMaxFoldRows); ++rows) {
    SCOPED_TRACE(rows);
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    ASSERT_EQ(rig.PrepFoldStep(state, rows), 0);
    const Qwen4PlaneTestStats after = Stats();
    EXPECT_EQ(after.gather_rows, before.gather_rows + rows);
    EXPECT_EQ(after.staged_launches, before.staged_launches + 1) << "one launch prepares every row of the step";
    rig.ExpectFoldStepResult(state, rows);
  }

  // The table is warm now: the step makes the two copies of the control words and the context and one wait, no row does.
  const int rows = static_cast<int>(StagedPleRig::kMaxFoldRows);
  rig.FillOutputs(0xAB);
  Arm(QWEN4_PLANE_FAULT_COPY, 2, 5000);
  ASSERT_EQ(rig.PrepFoldStep(state, rows), 0);
  EXPECT_EQ(Stats().fault_armed, 1) << "the step copied more than its control words and its context from the device";
  Arm(QWEN4_PLANE_FAULT_SYNC, 1, 5001);
  ASSERT_EQ(rig.PrepFoldStep(state, rows), 0);
  EXPECT_EQ(Stats().fault_armed, 1) << "the step waited for the stream more than once";
  module_->Disarm();
  rig.ExpectFoldStepResult(state, rows);
}

// A row 0 that fails stops the step: the error is the one of the failed step and no row is prepared.
TEST_F(Qwen4PlaneStagedPleTest, ABatchedFoldStepThatFailsOnRowZeroPreparesNoRow) {
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.ResetTable();
  const std::array<int64_t, StagedPleRig::kStateWords> state = {7, 5, 2, 0, 0, 0, 0, 0, 1, 6, 9, 4, 3, 10};
  ASSERT_EQ(rig.PrepFoldStep(state, 4), 0);

  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  Arm(QWEN4_PLANE_FAULT_COPY, 0, 5002);
  EXPECT_EQ(rig.PrepFoldStep(state, 4), 5002);
  const Qwen4PlaneTestStats failed = Stats();
  EXPECT_EQ(failed.fault_armed, 0) << "the injected fault never fired";
  EXPECT_EQ(failed.gather_rows, before.gather_rows);
  EXPECT_EQ(failed.staged_launches, before.staged_launches);
  EXPECT_TRUE(rig.OutputsAre(0xAB));

  ASSERT_EQ(rig.PrepFoldStep(state, 4), 0);
  rig.ExpectFoldStepResult(state, 4);
}

TEST_F(Qwen4PlaneStagedPleTest, ABatchedFoldStepPreparesEveryRowOfAnInt8StagedTable) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE, 0ull);
  const std::array<unsigned char, StagedPleRig::kRows> codes = {0x38, 0xC0, 0x7F, 0x81};  // 56, -64, 127 and -127
  ExpectEveryFoldStepWidthIsPreparedInOneCall(*plane_, codes, -0.25f, /*staged=*/true);
}

// A table in device memory, which the kernel gathers from itself, next to a staged one that is registered with the module.
TEST_F(Qwen4PlaneStagedPleTest, ABatchedFoldStepOfADeviceTableIsNotMistakenForAStagedOne) {
  StagedPleRig staged{*plane_, kDescendingRows};
  ASSERT_EQ(staged.PleRows({1, 2}), 0);
  ExpectEveryFoldStepWidthIsPreparedInOneCall(*plane_, kAscendingRows, 1.0f, /*staged=*/false);
}

// Errors that CUDA itself reports, not injected ones, are propagated just as exactly.
TEST_F(Qwen4PlaneStagedPleTest, PleRowsReturnsTheCudaErrorOfAFailedCopy) {
  StagedPleRig rig{*plane_, kAscendingRows};
  ASSERT_EQ(rig.PleRows({1, 2}), 0);
  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();

  // CUDA rejects a null device source for the copy of the tokens.
  const int error = rig.PleRowsOn(rig.device_params(), nullptr, 2);
  int64_t word = 0;
  EXPECT_NE(error, 0);
  EXPECT_EQ(error, plane_->memcpy_d2h(&word, nullptr, sizeof(word), rig.stream()));
  const Qwen4PlaneTestStats after = Stats();
  EXPECT_EQ(after.gather_rows, before.gather_rows);
  EXPECT_EQ(after.staged_launches, before.staged_launches);
  EXPECT_TRUE(rig.OutputsAre(0xAB));

  EXPECT_EQ(rig.PleRows({3, 0}), 0);
  EXPECT_EQ(rig.ReadPle(2), rig.ExpectedPle({3, 0}));
}

// The staged tables live in the module, which every loader of the library file shares: destroying one loader must leave the
// tables of the others working, and the state is released once, by the last loader.
TEST_F(Qwen4PlaneStagedPleTest, DestroyingOneLoaderKeepsTheStagedTablesOfTheOthers) {
  const Qwen4PlaneTestStats start = Stats();  // loader A, plane_, is attached
  auto plane_b = std::make_unique<Qwen4Plane>(library_path_);
  auto rig_a = std::make_unique<StagedPleRig>(*plane_, kAscendingRows);
  auto rig_b = std::make_unique<StagedPleRig>(*plane_b, kDescendingRows);
  const Qwen4PlaneTestStats both = Stats();
  EXPECT_EQ(both.attached_loaders, start.attached_loaders + 1);
  EXPECT_EQ(both.staged_tables, start.staged_tables + 2);

  const std::vector<int64_t> tokens = {0, 1, 2, 3};
  ASSERT_EQ(rig_b->PleRows(tokens), 0);
  EXPECT_EQ(rig_b->ReadPle(tokens.size()), rig_b->ExpectedPle(tokens));

  rig_a.reset();
  plane_.reset();
  // Checked before loader B does any more work: if its table was dropped, running on it would not be safe.
  const Qwen4PlaneTestStats after_a = Stats();
  ASSERT_EQ(after_a.attached_loaders, start.attached_loaders);
  ASSERT_EQ(after_a.global_cleanups, start.global_cleanups);
  ASSERT_EQ(after_a.staged_tables, start.staged_tables + 1);

  const std::vector<int64_t> more_tokens = {3, 3, 2, 0, 1};
  rig_b->FillOutputs(0xAB);
  ASSERT_EQ(rig_b->PleRows(more_tokens), 0);
  EXPECT_EQ(rig_b->ReadPle(more_tokens.size()), rig_b->ExpectedPle(more_tokens));
  EXPECT_EQ(Stats().staged_launches, after_a.staged_launches + 1);

  rig_b.reset();
  plane_b.reset();
  const Qwen4PlaneTestStats end = Stats();
  EXPECT_EQ(end.attached_loaders, start.attached_loaders - 1);
  EXPECT_EQ(end.global_cleanups, start.global_cleanups + 1);
  EXPECT_EQ(end.staged_tables, start.staged_tables);
  EXPECT_EQ(end.live_pinned_allocations, start.live_pinned_allocations);
}

// Tables that a loader never unregistered are released with the module, when the last loader goes.
TEST_F(Qwen4PlaneStagedPleTest, TheLastLoaderToDetachReleasesTheStagedTablesLeftRegistered) {
  const Qwen4PlaneTestStats start = Stats();
  auto rig = std::make_unique<StagedPleRig>(*plane_, kAscendingRows);
  ASSERT_EQ(rig->PleRows({1, 2}), 0);
  const Qwen4PlaneTestStats used = Stats();
  EXPECT_EQ(used.staged_tables, start.staged_tables + 1);
  EXPECT_GT(used.live_pinned_allocations, start.live_pinned_allocations);

  rig->KeepTableRegisteredOnDestruction();
  rig.reset();
  EXPECT_EQ(Stats().staged_tables, used.staged_tables);

  plane_.reset();
  const Qwen4PlaneTestStats end = Stats();
  EXPECT_EQ(end.attached_loaders, start.attached_loaders - 1);
  EXPECT_EQ(end.global_cleanups, start.global_cleanups + 1);
  EXPECT_EQ(end.staged_tables, 0);
  EXPECT_EQ(end.live_pinned_allocations, 0);
}

// The CUDA runtime records a rejected kernel launch only as the last error of the thread; the stream stays healthy, so a
// plane that returns void from the launch would otherwise leave the outputs stale without any diagnostic.
TEST_F(Qwen4PlaneStagedPleTest, ARejectedKernelLaunchIsReportedByTheNextStreamSyncOnce) {
  PlaneStream stream_a{*plane_};
  PlaneStream stream_b{*plane_};
  ASSERT_EQ(plane_->stream_sync(stream_a.get()), 0);
  ASSERT_EQ(plane_->stream_sync(stream_b.get()), 0);

  // A grid of no blocks is not a valid launch configuration, and nothing runs.
  plane_->argmax_part(stream_a.get(), nullptr, 0, nullptr, nullptr, 0);
  // Synchronizing a healthy stream B must not consume stream A's parked launch error.
  EXPECT_EQ(plane_->stream_sync(stream_b.get()), 0);
  EXPECT_NE(plane_->stream_sync(stream_a.get()), 0);
  EXPECT_EQ(plane_->stream_sync(stream_a.get()), 0);
  EXPECT_EQ(module_->PeekLastError(), 0) << "the failed launch stayed behind as the last error of the thread";
}

// Failures the host tolerates (it falls back to another registration or to the staged path) must not stay behind as the last
// error of the thread, where the next cudaGetLastError() of another CUDA user of the process would report them.
TEST_F(Qwen4PlaneStagedPleTest, FailuresTheHostToleratesAreNotLeftAsTheLastCudaError) {
  std::vector<unsigned char> memory(4096);
  void* device_pointer = nullptr;

  // A registration of no bytes is invalid whatever the flags, so the retry without the read-only flag fails as well.
  EXPECT_NE(plane_->host_register(memory.data(), 0, 8), 0);
  EXPECT_EQ(module_->PeekLastError(), 0);
  EXPECT_NE(plane_->host_register(memory.data(), 0, 1), 0);
  EXPECT_EQ(module_->PeekLastError(), 0);

  // The memory was never registered.
  EXPECT_NE(plane_->host_unregister(memory.data()), 0);
  EXPECT_EQ(module_->PeekLastError(), 0);

  // Only a null host pointer fails on every system: where the GPU can access pageable memory (HMM), any other host address
  // has a device pointer without a registration.
  EXPECT_NE(plane_->host_get_device_pointer(&device_pointer, nullptr, 0), 0);
  EXPECT_EQ(module_->PeekLastError(), 0);
}

// A negative scale marks INT8 shards: the same bytes are FP8 E4M3 codes at a positive scale (here 1, -2, NaN and a tiny negative
// subnormal) and int8 values at a negative one. A plane library without QWEN4_PLANE_CAP_INT8_PLE decodes them as FP8.
TEST_F(Qwen4PlaneStagedPleTest, Int8ShardsAreDecodedAsInt8ValuesWithTheMagnitudeOfTheScale) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE, 0ull);
  const std::array<unsigned char, StagedPleRig::kRows> codes = {0x38, 0xC0, 0x7F, 0x81};  // 56, -64, 127 and -127
  StagedPleRig rig{*plane_, codes, -0.25f};

  const std::vector<int64_t> tokens = {0, 1, 2, 3, 6};  // token t gathers row t % 4
  ASSERT_EQ(rig.PleRows(tokens), 0);
  const std::vector<uint16_t> gathered = rig.ReadPle(tokens.size());
  EXPECT_EQ(gathered, rig.ExpectedPle(tokens));
  const std::array<uint16_t, 4> bf16_of_row = {0x4160, 0xC180, 0x41FE, 0xC1FE};  // 14, -16, 31.75, -31.75
  for (size_t i = 0; i < tokens.size(); ++i) {
    for (size_t c = 0; c < StagedPleRig::kRowWidth; ++c) {
      EXPECT_EQ(gathered[i * StagedPleRig::kRowWidth + c], bf16_of_row[static_cast<size_t>(tokens[i]) % 4])
          << "token=" << tokens[i] << " c=" << c;
    }
  }

  ASSERT_EQ(rig.PrepGeneric(6, 5, 0), 0);
  rig.ExpectPrepResult(6, 5, 0);
}

// The scale of the INT8 PLE tables of the packages (-0.000703105776) does not give bf16 values: every product is rounded, and
// -128 is the most negative code.
TEST_F(Qwen4PlaneStagedPleTest, Int8ShardsAreRoundedToBf16AtTheScaleOfAShippedPackage) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE, 0ull);
  const std::array<unsigned char, StagedPleRig::kRows> codes = {0x80, 0x01, 0x7F, 0xFF};  // -128, 1, 127 and -1
  StagedPleRig rig{*plane_, codes, -0.000703105776f};

  const std::vector<int64_t> tokens = {0, 1, 2, 3};
  ASSERT_EQ(rig.PleRows(tokens), 0);
  const std::vector<uint16_t> gathered = rig.ReadPle(tokens.size());
  EXPECT_EQ(gathered, rig.ExpectedPle(tokens));
  // The first value of each row: float(code) * 0.000703105776f rounded to bfloat16 (-0.0899975, 0.000703106, 0.0892944, -0.000703106).
  const std::array<uint16_t, 4> bf16_of_row = {0xBDB8, 0x3A38, 0x3DB7, 0xBA38};
  for (size_t i = 0; i < tokens.size(); ++i) {
    EXPECT_EQ(gathered[i * StagedPleRig::kRowWidth], bf16_of_row[static_cast<size_t>(tokens[i])]) << "token=" << tokens[i];
  }
}

// Resident PLE tables (pad_ == 0, the Linux default where shard_ptr[0] is device-addressable) run k_ple_rows and k_prep
// directly on the GPU. Verify both entry points against FP8 (scale > 0) and INT8 (scale < 0) reference values.
TEST_F(Qwen4PlaneStagedPleTest, ResidentPleRowsAndPrepDecodeBothFp8AndInt8ShardsOnDevice) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE, 0ull);
  PlaneStream stream{*plane_};
  constexpr size_t kRows = 4;
  constexpr size_t kRowWidth = 4;
  constexpr size_t kPositions = 16;

  const auto run_resident_check = [&](const std::array<unsigned char, kRows>& row_codes, float scale,
                                      const std::array<uint16_t, kRows>& expected_bf16) {
    std::array<unsigned char, kRows * kRowWidth> h_shard{};
    for (size_t r = 0; r < kRows; ++r) {
      std::fill_n(h_shard.begin() + r * kRowWidth, kRowWidth, row_codes[r]);
    }
    PlaneBuffer d_shard{*plane_, h_shard.size(), stream.get()};
    plane_->Check(plane_->memcpy_h2d(d_shard.data(), h_shard.data(), h_shard.size(), stream.get()), "upload shard");

    Qwen4PleParams params{};
    params.n_heads = 1;
    params.head_dim = static_cast<int>(kRowWidth);
    params.heads_per_ngram = 1;
    params.n_shards = 1;
    params.mult[0] = 1;
    params.vocab[0] = static_cast<long long>(kRows);
    params.shard_end[0] = static_cast<long long>(kRows);
    params.shard_ptr[0] = d_shard.data();
    params.scale = scale;
    params.pad_ = 0;  // resident path
    params.eos = 99;
    params.capacity = static_cast<long long>(kPositions);

    PlaneBuffer d_params{*plane_, sizeof(params), stream.get()};
    plane_->Check(plane_->memcpy_h2d(d_params.data(), &params, sizeof(params), stream.get()), "upload params");

    const std::vector<int64_t> tokens = {0, 1, 2, 3, 6};
    const int64_t h_ctx_in[2] = {0, 0};
    PlaneBuffer d_tokens{*plane_, tokens.size() * sizeof(int64_t), stream.get()};
    PlaneBuffer d_ctx_in{*plane_, sizeof(h_ctx_in), stream.get()};
    PlaneBuffer d_ctx_out{*plane_, sizeof(h_ctx_in), stream.get()};
    PlaneBuffer d_ple_out{*plane_, tokens.size() * kRowWidth * sizeof(uint16_t), stream.get()};
    plane_->Check(plane_->memcpy_h2d(d_tokens.data(), tokens.data(), tokens.size() * sizeof(int64_t), stream.get()), "tokens");
    plane_->Check(plane_->memcpy_h2d(d_ctx_in.data(), h_ctx_in, sizeof(h_ctx_in), stream.get()), "ctx_in");

    const Qwen4PlaneTestStats before = Stats();
    ASSERT_EQ(plane_->ple_rows(stream.get(), d_params.data(), d_tokens.data(), static_cast<int>(tokens.size()),
                               d_ctx_in.data(), d_ctx_out.data(), d_ple_out.data()),
              0);
    std::vector<uint16_t> ple_out(tokens.size() * kRowWidth, 0);
    plane_->Check(plane_->memcpy_d2h(ple_out.data(), d_ple_out.data(), ple_out.size() * sizeof(uint16_t), stream.get()),
                  "d2h ple_rows");
    plane_->Check(plane_->stream_sync(stream.get()), "sync ple_rows");
    EXPECT_EQ(Stats().staged_launches, before.staged_launches);
    for (size_t i = 0; i < tokens.size(); ++i) {
      const uint16_t want = expected_bf16[static_cast<size_t>(tokens[i]) % kRows];
      for (size_t c = 0; c < kRowWidth; ++c) {
        EXPECT_EQ(ple_out[i * kRowWidth + c], want) << "scale=" << scale << " token=" << tokens[i] << " c=" << c;
      }
    }

    // Now test resident k_prep for token 6 (row 2) at position 5.
    const int64_t h_tok = 6, h_pos = 5;
    PlaneBuffer d_tok{*plane_, sizeof(int64_t), stream.get()};
    PlaneBuffer d_pos{*plane_, sizeof(int64_t), stream.get()};
    PlaneBuffer d_input_ids{*plane_, sizeof(int64_t), stream.get()};
    PlaneBuffer d_position_ids{*plane_, sizeof(int64_t), stream.get()};
    PlaneBuffer d_committed{*plane_, sizeof(int), stream.get()};
    PlaneBuffer d_past_pos{*plane_, kPositions * sizeof(int64_t), stream.get()};
    PlaneBuffer d_state{*plane_, QWEN4_PLANE_STATE_MIN_WORDS * sizeof(int64_t), stream.get()};
    plane_->Check(plane_->memcpy_h2d(d_tok.data(), &h_tok, sizeof(h_tok), stream.get()), "tok");
    plane_->Check(plane_->memcpy_h2d(d_pos.data(), &h_pos, sizeof(h_pos), stream.get()), "pos");
    ASSERT_EQ(plane_->prep(stream.get(), d_params.data(), d_tok.data(), d_pos.data(), 0, d_ctx_in.data(), d_ctx_out.data(),
                           d_input_ids.data(), d_position_ids.data(), d_committed.data(), d_past_pos.data(),
                           d_ple_out.data(), d_state.data()),
              0);
    std::vector<uint16_t> prep_ple(kRowWidth, 0);
    int64_t out_id = -1, out_pos = -1;
    int out_committed = -1;
    plane_->Check(plane_->memcpy_d2h(prep_ple.data(), d_ple_out.data(), kRowWidth * sizeof(uint16_t), stream.get()), "d2h prep ple");
    plane_->Check(plane_->memcpy_d2h(&out_id, d_input_ids.data(), sizeof(out_id), stream.get()), "d2h id");
    plane_->Check(plane_->memcpy_d2h(&out_pos, d_position_ids.data(), sizeof(out_pos), stream.get()), "d2h pos");
    plane_->Check(plane_->memcpy_d2h(&out_committed, d_committed.data(), sizeof(out_committed), stream.get()), "d2h committed");
    plane_->Check(plane_->stream_sync(stream.get()), "sync prep");
    EXPECT_EQ(Stats().staged_launches, before.staged_launches);
    EXPECT_EQ(out_id, h_tok);
    EXPECT_EQ(out_pos, h_pos);
    EXPECT_EQ(out_committed, static_cast<int>(h_pos));
    for (size_t c = 0; c < kRowWidth; ++c) {
      EXPECT_EQ(prep_ple[c], expected_bf16[2]) << "scale=" << scale << " c=" << c;
    }
  };

  // FP8 E4M3 codes {1, 2, 3, 4} at scale +1.0f -> bf16 {1.0, 2.0, 3.0, 4.0}.
  run_resident_check(kAscendingRows, 1.0f, {0x3F80, 0x4000, 0x4040, 0x4080});
  // INT8 codes {56, -64, 127, -127} at scale -0.25f -> bf16 {14.0, -16.0, 31.75, -31.75}.
  run_resident_check({0x38, 0xC0, 0x7F, 0x81}, -0.25f, {0x4160, 0xC180, 0x41FE, 0xC1FE});
}

// The CPU embedding table file of a test: `vocab` rows of `width` values that differ from row to row, as bfloat16 rows or as
// int8 rows followed by one float scale per row (the layouts that SelectQwen4EmbeddingFormat recognizes).
uint32_t EmbeddingValueSeed(size_t row, size_t column) {
  uint32_t h = static_cast<uint32_t>(row) * 2654435761u ^ (static_cast<uint32_t>(column) + 1u) * 40503u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return h;
}

std::vector<uint8_t> MakeEmbeddingTable(int64_t vocab, int width, bool int8) {
  const size_t rows = static_cast<size_t>(vocab);
  const size_t columns = static_cast<size_t>(width);
  std::vector<uint8_t> table(int8 ? rows * (columns + sizeof(float)) : rows * columns * sizeof(uint16_t));
  if (int8) {
    for (size_t row = 0; row < rows; ++row) {
      for (size_t c = 0; c < columns; ++c) {
        table[row * columns + c] = static_cast<uint8_t>(EmbeddingValueSeed(row, c) % 256u);  // every int8 code, -128 included
      }
      const float scale = 0.001f * static_cast<float>(1u + EmbeddingValueSeed(row, columns) % 97u);
      std::memcpy(table.data() + rows * columns + row * sizeof(float), &scale, sizeof(scale));
    }
  } else {
    for (size_t row = 0; row < rows; ++row) {
      for (size_t c = 0; c < columns; ++c) {
        const uint16_t value = static_cast<uint16_t>(EmbeddingValueSeed(row, c) >> 8);
        std::memcpy(table.data() + (row * columns + c) * sizeof(uint16_t), &value, sizeof(value));
      }
    }
  }
  return table;
}

// What gathering the row of `id` has to produce: the (dequantized) row, or row 0 for an id outside the table.
std::vector<uint16_t> ExpectedEmbeddingRow(const std::vector<uint8_t>& table, int64_t vocab, int width, bool int8,
                                           int64_t id) {
  const size_t row = (id >= 0 && id < vocab) ? static_cast<size_t>(id) : 0;
  const size_t columns = static_cast<size_t>(width);
  std::vector<uint16_t> expected(columns);
  if (int8) {
    float scale = 0.0f;
    std::memcpy(&scale, table.data() + static_cast<size_t>(vocab) * columns + row * sizeof(float), sizeof(scale));
    for (size_t c = 0; c < columns; ++c) {
      expected[c] = Bf16Bits(static_cast<float>(static_cast<int8_t>(table[row * columns + c])) * scale);
    }
  } else {
    std::memcpy(expected.data(), table.data() + row * columns * sizeof(uint16_t), columns * sizeof(uint16_t));
  }
  return expected;
}

// Uploads `table` and `ids`, calls `gather(stream, device_table, device_ids, device_out)` and returns the gathered rows, which
// start out as 0xABAB.
std::vector<uint16_t> RunEmbeddingGather(
    Qwen4Plane& plane, const std::vector<uint8_t>& table, const std::vector<int64_t>& ids, int width,
    const std::function<void(void* stream, const void* table, const void* ids, void* out)>& gather) {
  PlaneStream stream{plane};
  std::vector<uint16_t> out(ids.size() * static_cast<size_t>(width), 0);
  PlaneBuffer d_table{plane, table.size(), stream.get()};
  PlaneBuffer d_ids{plane, ids.size() * sizeof(int64_t), stream.get()};
  PlaneBuffer d_out{plane, out.size() * sizeof(uint16_t), stream.get()};
  plane.Check(plane.memcpy_h2d(d_table.data(), table.data(), table.size(), stream.get()), "memcpy_h2d(table)");
  plane.Check(plane.memcpy_h2d(d_ids.data(), ids.data(), ids.size() * sizeof(int64_t), stream.get()), "memcpy_h2d(ids)");
  plane.Check(plane.device_memset(d_out.data(), 0xAB, d_out.size(), stream.get()), "device_memset(out)");
  gather(stream.get(), d_table.data(), d_ids.data(), d_out.data());
  plane.Check(plane.memcpy_d2h(out.data(), d_out.data(), out.size() * sizeof(uint16_t), stream.get()), "memcpy_d2h");
  plane.Check(plane.stream_sync(stream.get()), "stream_sync(embedding gather)");
  return out;
}

// Gathers `ids` from a `vocab` x `width` table through qwen4_plane_embed_gather, which is given nothing but the row count and
// the layout, and expects every row to be that of the table; an id outside [0, vocab) reads row 0.
void ExpectEmbedGatherAddressesTheTableByItsRowCount(Qwen4Plane& plane, int64_t vocab, int width, bool int8,
                                                     const std::vector<int64_t>& ids) {
  SCOPED_TRACE(std::string{int8 ? "int8" : "bfloat16"} + " table of " + std::to_string(vocab) + " rows of " +
               std::to_string(width));
  const std::vector<uint8_t> table = MakeEmbeddingTable(vocab, width, int8);
  const std::vector<uint16_t> out = RunEmbeddingGather(
      plane, table, ids, width, [&](void* stream, const void* d_table, const void* d_ids, void* d_out) {
        plane.Check(plane.embed_gather(stream, d_table, vocab, int8 ? QWEN4_PLANE_EMBEDDING_INT8_ROW : QWEN4_PLANE_EMBEDDING_BF16,
                                       d_ids, d_out, static_cast<int>(ids.size()), width),
                    "embed_gather");
      });
  const std::vector<uint16_t> row_zero = ExpectedEmbeddingRow(table, vocab, width, int8, 0);
  for (size_t r = 0; r < ids.size(); ++r) {
    const std::vector<uint16_t> expected = ExpectedEmbeddingRow(table, vocab, width, int8, ids[r]);
    const std::vector<uint16_t> row(out.begin() + static_cast<std::ptrdiff_t>(r * static_cast<size_t>(width)),
                                    out.begin() + static_cast<std::ptrdiff_t>((r + 1) * static_cast<size_t>(width)));
    EXPECT_EQ(row, expected) << "id=" << ids[r];
    const bool in_table = ids[r] > 0 && ids[r] < vocab;
    if (in_table) EXPECT_NE(expected, row_zero) << "the table cannot tell row " << ids[r] << " from row 0";
  }
}

// Loads the built plane library on device 0 for a test of its embedding exports, or skips.
class Qwen4PlaneEmbeddingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
    if (!std::filesystem::exists(plane_lib)) {
      GTEST_SKIP() << plane_lib.string() << " not present";
    }
    plane_ = std::make_unique<Qwen4Plane>(plane_lib);
    if (plane_->set_device(0) != 0) {
      GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_TRUE(plane_->embed_gather != nullptr) << "the plane library has no embed_gather";
  }

  std::unique_ptr<Qwen4Plane> plane_;
};

}  // namespace

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherDequantizesAnInt8TableAndClampsOutOfRangeTokenIds) {
  // The row count of the table the plane once assumed, with an odd-sized hidden dimension.
  constexpr int64_t kVocab = 248320;
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, kVocab, 36, true, {0, 1, 123456, kVocab - 1, kVocab, -1});
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherAddressesAnInt8TableSmallerThanTheOldFixedVocabularyByItsOwnRowCount) {
  // 1000 rows of 16 are 16000 bytes of int8 values followed by 1000 float scales: a 20000-byte file whose scales start at
  // byte 16000, not at the 248320 * 16 that a plane with a vocabulary of its own would read them from.
  constexpr int64_t kVocab = 1000;
  constexpr int kWidth = 16;
  ASSERT_EQ(MakeEmbeddingTable(kVocab, kWidth, true).size(), 20000u);
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, kVocab, kWidth, true,
                                                  {0, 5, 999, 1000, 4000, -1, 248319, 248320, 3, 998});
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherAddressesAnInt8TableLargerThanTheOldFixedVocabularyByItsOwnRowCount) {
  // Rows from 248320 on are in this table; the ids just past it read row 0.
  constexpr int64_t kVocab = 248320 + 77;
  ExpectEmbedGatherAddressesTheTableByItsRowCount(
      *plane_, kVocab, 8, true, {248319, 248320, 248321, 248396, kVocab, kVocab + 1000, 123456, -1, -248320});
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherAddressesABf16TableByItsOwnRowCount) {
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, 1000, 16, false, {0, 5, 999, 1000, 4000, -1, 248319, 248320});
  constexpr int64_t kVocab = 248320 + 77;
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, kVocab, 8, false,
                                                  {248319, 248320, 248396, kVocab, kVocab + 1000, 0, -7});
}

// The gather kernels copy a row with the 256 threads of a block, in 16-byte chunks for bfloat16 (so a row takes more than one
// pass from 2056 values) and one value at a time for int8 (from 257). The hidden size of the model, 2560, takes two passes as
// bfloat16 and ten as int8; the other widths leave the second pass to a single thread.
TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherCopiesRowsThatNeedSeveralPassesOfTheBlock) {
  const std::vector<int64_t> ids = {0, 1, 599, 300, 600, -1, 17};
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, 600, 2560, true, ids);
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, 600, 2560, false, ids);
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, 300, 257, true, {0, 299, 150, 300});
  ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, 300, 2056, false, {0, 299, 150, 300});
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherRejectsArgumentsThatDoNotDescribeATable) {
  PlaneStream stream{*plane_};
  PlaneBuffer table{*plane_, 4096, stream.get()};
  PlaneBuffer ids{*plane_, 4 * sizeof(int64_t), stream.get()};
  PlaneBuffer out{*plane_, 4 * 64 * sizeof(uint16_t), stream.get()};
  const auto gather = [&](long long table_rows, int format, int n, int width) {
    return plane_->embed_gather(stream.get(), table.data(), table_rows, format, ids.data(), out.data(), n, width);
  };

  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_BF16, 2, 16), 0);
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_INT8_ROW, 2, 16), 0);
  // Nothing to gather is not an error, whatever the table.
  EXPECT_EQ(plane_->embed_gather(stream.get(), nullptr, 0, 7, nullptr, nullptr, 0, 0), 0);
  EXPECT_EQ(plane_->embed_gather(stream.get(), nullptr, 0, 7, nullptr, nullptr, -1, 0), 0);

  EXPECT_EQ(gather(0, QWEN4_PLANE_EMBEDDING_BF16, 2, 16), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(-5, QWEN4_PLANE_EMBEDDING_BF16, 2, 16), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_BF16, 2, 0), kCudaErrorInvalidValue);
  // The width of an INT8 table is a layout, no longer a negative width.
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_BF16, 2, -16), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_INT8_ROW, 2, -16), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, 7, 2, 16), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, -1, 2, 16), kCudaErrorInvalidValue);
  // 3 rows of 6 int8 values are 18 bytes, so the float scales that follow them would not be aligned.
  EXPECT_EQ(gather(3, QWEN4_PLANE_EMBEDDING_INT8_ROW, 2, 6), kCudaErrorInvalidValue);
  // A BF16 row is copied in 16-byte vectors, which an INT8 row is not.
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_BF16, 2, 12), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_BF16, 2, 4), kCudaErrorInvalidValue);
  EXPECT_EQ(gather(64, QWEN4_PLANE_EMBEDDING_INT8_ROW, 2, 12), 0);
  plane_->Check(plane_->stream_sync(stream.get()), "stream_sync(embed_gather arguments)");
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedGatherRejectsNullBuffersWithoutDamagingTheStream) {
  constexpr int64_t kVocab = 64;
  constexpr int kWidth = 16;
  const std::vector<int64_t> ids = {3, 63, 0};
  for (const bool int8 : {false, true}) {
    SCOPED_TRACE(int8 ? "int8" : "bfloat16");
    const int format = int8 ? QWEN4_PLANE_EMBEDDING_INT8_ROW : QWEN4_PLANE_EMBEDDING_BF16;
    const std::vector<uint8_t> table = MakeEmbeddingTable(kVocab, kWidth, int8);
    const std::vector<uint16_t> untouched = RunEmbeddingGather(
        *plane_, table, ids, kWidth, [&](void* stream, const void* d_table, const void* d_ids, void* d_out) {
          EXPECT_EQ(plane_->embed_gather(stream, nullptr, kVocab, format, d_ids, d_out, static_cast<int>(ids.size()), kWidth),
                    kCudaErrorInvalidValue);
          plane_->Check(plane_->stream_sync(stream), "stream_sync(null embedding table)");
          EXPECT_EQ(plane_->embed_gather(stream, d_table, kVocab, format, nullptr, d_out, static_cast<int>(ids.size()), kWidth),
                    kCudaErrorInvalidValue);
          plane_->Check(plane_->stream_sync(stream), "stream_sync(null embedding ids)");
          EXPECT_EQ(plane_->embed_gather(stream, d_table, kVocab, format, d_ids, nullptr, static_cast<int>(ids.size()), kWidth),
                    kCudaErrorInvalidValue);
          plane_->Check(plane_->stream_sync(stream), "stream_sync(null embedding output)");
        });
    EXPECT_EQ(untouched, std::vector<uint16_t>(untouched.size(), static_cast<uint16_t>(0xABAB)));
    ExpectEmbedGatherAddressesTheTableByItsRowCount(*plane_, kVocab, kWidth, int8, ids);
  }
}

TEST_F(Qwen4PlaneEmbeddingTest, EmbedRowsOfALibraryBeforeEmbedGatherStillGathersBf16RowsAndHasNoInt8Mode) {
  if (!plane_->embed_rows) {
    GTEST_SKIP() << "the plane library has no embed_rows";
  }
  constexpr int64_t kVocab = 64;
  constexpr int kWidth = 16;
  constexpr size_t kColumns = static_cast<size_t>(kWidth);
  const std::vector<uint8_t> table = MakeEmbeddingTable(kVocab, kWidth, false);
  const std::vector<int64_t> ids = {3, 63, 0};

  const std::vector<uint16_t> gathered = RunEmbeddingGather(
      *plane_, table, ids, kWidth, [&](void* stream, const void* d_table, const void* d_ids, void* d_out) {
        plane_->embed_rows(stream, d_table, d_ids, d_out, static_cast<int>(ids.size()), kWidth);
      });
  for (size_t r = 0; r < ids.size(); ++r) {
    const std::vector<uint16_t> row(gathered.begin() + static_cast<std::ptrdiff_t>(r * kColumns),
                                    gathered.begin() + static_cast<std::ptrdiff_t>((r + 1) * kColumns));
    EXPECT_EQ(row, ExpectedEmbeddingRow(table, kVocab, kWidth, false, ids[r])) << "id=" << ids[r];
  }

  // A negative width, once how an INT8 table was requested, now writes nothing instead of reading the table as bfloat16.
  const std::vector<uint16_t> untouched = RunEmbeddingGather(
      *plane_, table, ids, kWidth, [&](void* stream, const void* d_table, const void* d_ids, void* d_out) {
        plane_->embed_rows(stream, d_table, d_ids, d_out, static_cast<int>(ids.size()), -kWidth);
      });
  EXPECT_EQ(untouched, std::vector<uint16_t>(untouched.size(), static_cast<uint16_t>(0xABAB)));
}

TEST(Qwen4PlaneTest, ImplementsEveryCapabilityAndExportsTheCapabilityQuery) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  EXPECT_EQ(plane.capabilities, static_cast<unsigned long long>(QWEN4_PLANE_ALL_CAPABILITIES));
  EXPECT_NE(plane.capabilities & QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, 0ull);
  EXPECT_TRUE(plane.embed_gather != nullptr);
  EXPECT_EQ(std::filesystem::path{plane.library_path}.filename(), plane_lib.filename());
  EXPECT_NO_THROW(plane.RequireCapabilities(QWEN4_PLANE_ALL_CAPABILITIES, "an INT8 package"));
}

// A negative pos_add prepares the rows of a fold step in one call; here for a table in device memory, which the kernel gathers
// from by itself (the staged tables are covered by Qwen4PlaneStagedPleTest).
TEST(Qwen4PlaneTest, PreparesEveryRowOfAFoldStepInOneCallForADeviceTable) {
  const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
  if (!std::filesystem::exists(plane_lib)) {
    GTEST_SKIP() << plane_lib.string() << " not present";
  }
  Qwen4Plane plane{plane_lib};
  if (plane.set_device(0) != 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  ExpectEveryFoldStepWidthIsPreparedInOneCall(plane, kAscendingRows, 1.0f, /*staged=*/false);
  const std::array<unsigned char, 4> int8_codes = {0x38, 0xC0, 0x7F, 0x81};
  if (plane.capabilities & QWEN4_PLANE_CAP_INT8_PLE) {
    ExpectEveryFoldStepWidthIsPreparedInOneCall(plane, int8_codes, -0.25f, /*staged=*/false);
  }
}

// The kernels that decide the committed state of every cycle, against references on the host: the compact replay of the recurrent
// state (k_replay_gdn and k_replay_generic), the fused prep of a fold step (k_prep_fold) and the draft selector (DflashSelect).
// They need a CUDA device and skip without one, like the tests above.

namespace {

// A reproducible stream of pseudo-random words (xorshift32): the same on every platform, unlike the standard distributions.
class WordStream {
 public:
  explicit WordStream(uint32_t seed) : state_{seed != 0 ? seed : 1u} {}

  uint32_t Next() {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 17;
    state_ ^= state_ << 5;
    return state_;
  }

  // A float in [low, high).
  float NextFloat(float low, float high) {
    const float unit = static_cast<float>(Next() >> 8) * (1.0f / 16777216.0f);
    return low + (high - low) * unit;
  }

 private:
  uint32_t state_;
};

std::vector<float> RandomFloats(WordStream& words, size_t count, float low, float high) {
  std::vector<float> values(count);
  for (float& value : values) value = words.NextFloat(low, high);
  return values;
}

// `count` elements of `element_size` (2 or 4) bytes as random bit patterns: the replay of a convolution or of an index buffer
// copies elements without looking at their values.
std::vector<uint32_t> RandomElements(WordStream& words, size_t count, size_t element_size) {
  std::vector<uint32_t> elements(count);
  for (uint32_t& element : elements) {
    element = element_size == 2 ? (words.Next() & 0xFFFFu) : words.Next();
  }
  return elements;
}

std::vector<uint8_t> PackElements(const std::vector<uint32_t>& elements, size_t element_size) {
  std::vector<uint8_t> bytes(elements.size() * element_size);
  for (size_t i = 0; i < elements.size(); ++i) {
    if (element_size == 2) {
      const uint16_t element = static_cast<uint16_t>(elements[i]);
      std::memcpy(bytes.data() + i * element_size, &element, element_size);
    } else {
      std::memcpy(bytes.data() + i * element_size, &elements[i], element_size);
    }
  }
  return bytes;
}

std::vector<uint32_t> UnpackElements(const std::vector<uint8_t>& bytes, size_t element_size) {
  std::vector<uint32_t> elements(bytes.size() / element_size);
  for (size_t i = 0; i < elements.size(); ++i) {
    if (element_size == 2) {
      uint16_t element = 0;
      std::memcpy(&element, bytes.data() + i * element_size, element_size);
      elements[i] = element;
    } else {
      std::memcpy(&elements[i], bytes.data() + i * element_size, element_size);
    }
  }
  return elements;
}

// The IEEE bit patterns of `values`: what a bit-exact comparison looks at, a NaN or a negative zero included.
std::vector<uint32_t> BitsOf(const std::vector<float>& values) {
  std::vector<uint32_t> bits(values.size());
  if (!values.empty()) std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
  return bits;
}

// Compares two tensors element by element and reports where the first difference is instead of printing both.
template <typename T>
void ExpectSameElements(const std::vector<T>& expected, const std::vector<T>& actual, const std::string& what) {
  ASSERT_EQ(expected.size(), actual.size()) << what;
  size_t different = 0;
  size_t first = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] == actual[i]) continue;
    if (different++ == 0) first = i;
  }
  EXPECT_EQ(different, 0u) << what << ": " << different << " of " << expected.size()
                           << " elements differ, the first is element " << first << " (expected 0x" << std::hex
                           << static_cast<unsigned long long>(expected[first]) << ", got 0x"
                           << static_cast<unsigned long long>(actual[first]) << ")";
}

// Loads the built plane library on device 0 for a test of its kernels, or skips.
template <typename Base>
class PlaneKernelFixture : public Base {
 protected:
  void SetUp() override {
    const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
    if (!std::filesystem::exists(plane_lib)) {
      GTEST_SKIP() << plane_lib.string() << " not present";
    }
    plane_ = std::make_unique<Qwen4Plane>(plane_lib);
    if (plane_->set_device(0) != 0) {
      GTEST_SKIP() << "No CUDA device available";
    }
  }

  std::unique_ptr<Qwen4Plane> plane_;
};

// A stream of the plane and the transfers the kernel tests make on it.
class KernelTestDevice {
 public:
  explicit KernelTestDevice(Qwen4Plane& plane) : plane_{plane}, stream_{plane} {}

  void* stream() const { return stream_.get(); }

  const Qwen4Plane& plane() const { return plane_; }

  PlaneBuffer UploadBytes(const void* host, size_t bytes) {
    PlaneBuffer buffer{plane_, bytes, stream_.get()};
    plane_.Check(plane_.memcpy_h2d(buffer.data(), host, bytes, stream_.get()), "memcpy_h2d");
    return buffer;
  }

  template <typename T>
  PlaneBuffer Upload(const std::vector<T>& values) {
    return UploadBytes(values.data(), values.size() * sizeof(T));
  }

  // A buffer whose bytes all are `byte`: an output that a kernel has to overwrite, or leave alone.
  PlaneBuffer Filled(size_t bytes, int byte) {
    PlaneBuffer buffer{plane_, bytes, stream_.get()};
    plane_.Check(plane_.device_memset(buffer.data(), byte, bytes, stream_.get()), "device_memset");
    return buffer;
  }

  void Fill(const PlaneBuffer& buffer, int byte) {
    plane_.Check(plane_.device_memset(buffer.data(), byte, buffer.size(), stream_.get()), "device_memset");
  }

  template <typename T>
  std::vector<T> Download(const PlaneBuffer& buffer, size_t count) {
    std::vector<T> values(count);
    plane_.Check(plane_.memcpy_d2h(values.data(), buffer.data(), count * sizeof(T), stream_.get()), "memcpy_d2h");
    plane_.Check(plane_.stream_sync(stream_.get()), "stream_sync");
    return values;
  }

  // Leaves an error in the last-error slot of the calling thread, as a failed call does whose caller never asks for the error:
  // a memset of a null pointer fails, and nothing reads the error afterwards.
  void LeaveAnUnreadError() { EXPECT_NE(plane_.device_memset(nullptr, 0, 16, stream_.get()), 0); }

 private:
  Qwen4Plane& plane_;
  PlaneStream stream_;
};

// How a convolution state of `channels` channels over `history` steps is laid out. The compact replay supports the
// channel-first [channels, history] layout the exporter writes and the history-first [history, channels] one (the plane
// capability conv_history_first_replay, which the descriptor selects with its `layout`). A layout the replay learns adds its
// enumerator here, its case in ConvStateIndex and ConvStateShape, and its value in the instantiation of
// Qwen4PlaneConvReplayTest.
enum class ConvStateLayout { kChannelFirst,
                             kHistoryFirst };

const char* ConvStateLayoutName(ConvStateLayout layout) {
  if (layout == ConvStateLayout::kChannelFirst) return "ChannelFirst";
  if (layout == ConvStateLayout::kHistoryFirst) return "HistoryFirst";
  return "Unknown";
}

void PrintTo(ConvStateLayout layout, std::ostream* os) { *os << ConvStateLayoutName(layout); }

// The index of the element of `channel` at `step` of the history in a state of `layout`.
size_t ConvStateIndex(ConvStateLayout layout, size_t channels, size_t history, size_t channel, size_t step) {
  if (layout == ConvStateLayout::kChannelFirst) return channel * history + step;
  if (layout == ConvStateLayout::kHistoryFirst) return step * channels + channel;
  throw std::logic_error("unsupported convolution state layout");
}

// The batch-1 shape of the state of `layout` that the package declares.
std::vector<int64_t> ConvStateShape(ConvStateLayout layout, size_t channels, size_t history) {
  const int64_t channel_dimension = static_cast<int64_t>(channels);
  const int64_t history_dimension = static_cast<int64_t>(history);
  if (layout == ConvStateLayout::kChannelFirst) return {1, channel_dimension, history_dimension};
  if (layout == ConvStateLayout::kHistoryFirst) return {1, history_dimension, channel_dimension};
  throw std::logic_error("unsupported convolution state layout");
}

// A state the compact replay rewrites: its buffers on the device, the descriptor the engine builds for it, and the state the
// replay has to leave after `kept` accepted transitions, computed on the host.
class ReplayedState {
 public:
  virtual ~ReplayedState() = default;
  // Whether k_replay_gdn replays it (the descriptors of those come first in a launch); the others go to k_replay_generic.
  virtual bool IsFast() const = 0;
  virtual Qwen4StateReplayDesc Descriptor() const = 0;
  // The thread blocks per descriptor that k_replay_gdn needs for it (0 for the others).
  virtual int Blocks() const { return 0; }
  // Fills the destination with 0xAB, so that an element the replay does not write is noticed.
  virtual void ResetDestination() = 0;
  virtual void ExpectReplayedAfter(int kept) = 0;
};

// A gated delta net state of `heads_v` value heads, each a [width_v, width_k] matrix. The capsule holds the `capacity`
// transitions as the state_update output of the model packs them: the decays [capacity, heads_v], then the keys [capacity,
// heads_k, width_k], then the deltas [capacity, heads_v, width_v].
struct GatedDeltaNetShape {
  int heads_v;
  int heads_k;
  int width_v;
  int width_k;
  int capacity;
};

// The state after the first `kept` transitions of every element: the state is decayed with one rounded multiplication and the
// key times the delta is then added with one fused multiply-add, s = fma(key, delta, s * decay). That is how ORT's recurrent
// kernel, the CUDA EP kernel and the CPU replay (state_update_replay.h) round, so the replayed state is bit-identical to the
// one the unfused decode step would have produced. A separately rounded key * delta would differ in the last bit of about one
// element in five. Value head h reads key head h * heads_k / heads_v, so the value heads that share a key head are consecutive.
std::vector<float> ReplayGatedDeltaNetOnTheHost(const GatedDeltaNetShape& shape, const std::vector<float>& state,
                                                const std::vector<float>& capsule, int kept) {
  const size_t capacity = static_cast<size_t>(shape.capacity);
  const size_t heads_v = static_cast<size_t>(shape.heads_v);
  const size_t heads_k = static_cast<size_t>(shape.heads_k);
  const size_t width_v = static_cast<size_t>(shape.width_v);
  const size_t width_k = static_cast<size_t>(shape.width_k);
  const float* decay = capsule.data();
  const float* key = decay + capacity * heads_v;
  const float* delta = key + capacity * heads_k * width_k;
  std::vector<float> next(state.size());
  for (size_t head = 0; head < heads_v; ++head) {
    const size_t key_head = head * heads_k / heads_v;
    for (size_t v = 0; v < width_v; ++v) {
      for (size_t k = 0; k < width_k; ++k) {
        const size_t index = (head * width_v + v) * width_k + k;
        float s = state[index];
        for (size_t t = 0; t < static_cast<size_t>(kept); ++t) {
          const float decayed = s * decay[t * heads_v + head];
          s = std::fma(key[(t * heads_k + key_head) * width_k + k], delta[(t * heads_v + head) * width_v + v], decayed);
        }
        next[index] = s;
      }
    }
  }
  return next;
}

class GatedDeltaNetState final : public ReplayedState {
 public:
  GatedDeltaNetState(KernelTestDevice& device, const GatedDeltaNetShape& shape, uint32_t seed)
      : device_{device}, shape_{shape} {
    WordStream words{seed};
    const size_t capacity = static_cast<size_t>(shape.capacity);
    const size_t heads_v = static_cast<size_t>(shape.heads_v);
    const size_t heads_k = static_cast<size_t>(shape.heads_k);
    const size_t width_v = static_cast<size_t>(shape.width_v);
    const size_t width_k = static_cast<size_t>(shape.width_k);
    state_ = RandomFloats(words, heads_v * width_v * width_k, -2.0f, 2.0f);
    capsule_ = RandomFloats(words, capacity * heads_v, 0.5f, 1.0f);
    const std::vector<float> keys = RandomFloats(words, capacity * heads_k * width_k, -1.0f, 1.0f);
    const std::vector<float> deltas = RandomFloats(words, capacity * heads_v * width_v, -1.0f, 1.0f);
    capsule_.insert(capsule_.end(), keys.begin(), keys.end());
    capsule_.insert(capsule_.end(), deltas.begin(), deltas.end());
    source_ = device.Upload(state_);
    capsule_device_ = device.Upload(capsule_);
    destination_ = device.Filled(state_.size() * sizeof(float), 0xAB);
  }

  bool IsFast() const override { return true; }

  Qwen4StateReplayDesc Descriptor() const override {
    const uint64_t capacity = static_cast<uint64_t>(shape_.capacity);
    const uint64_t heads_v = static_cast<uint64_t>(shape_.heads_v);
    const uint64_t heads_k = static_cast<uint64_t>(shape_.heads_k);
    const uint64_t width_k = static_cast<uint64_t>(shape_.width_k);
    const float* decay = reinterpret_cast<const float*>(capsule_device_.data());
    const float* key = decay + capacity * heads_v;
    const float* delta = key + capacity * heads_k * width_k;
    Qwen4StateReplayDesc d{};
    d.source_state = source_.data();
    d.destination_state = destination_.data();
    d.decay = decay;
    d.key = key;
    d.delta = delta;
    d.channel_count = heads_v;
    d.state_width = static_cast<uint64_t>(shape_.width_v);
    d.key_width = width_k;
    d.key_head_count = heads_k;
    d.capacity = static_cast<uint32_t>(shape_.capacity);
    d.kept_count = 1;
    d.element_size = 4;
    d.kind = 2;
    return d;
  }

  // The thread blocks the engine budgets for the geometry it derives from the shapes of the package.
  int Blocks() const override {
    const int64_t capacity = shape_.capacity;
    const int64_t per_transition = int64_t{shape_.heads_v} + int64_t{shape_.heads_k} * shape_.width_k +
                                   int64_t{shape_.heads_v} * shape_.width_v;
    Qwen4ReplayRequest request;
    request.kind = Qwen4ReplayKind::kGatedDeltaNet;
    request.capacity = shape_.capacity;
    request.state = {"recurrent_state", {1, shape_.heads_v, shape_.width_v, shape_.width_k}, sizeof(float)};
    request.update = {"recurrent_capsule", {1, capacity * per_transition}, sizeof(float)};
    return ValidateQwen4ReplayDescriptor(request).blocks;
  }

  void ResetDestination() override { device_.Fill(destination_, 0xAB); }

  // After ResetDestination: the destination still holds the fill, i.e. no replay wrote into it.
  void ExpectDestinationUntouched() {
    ExpectSameElements(std::vector<uint32_t>(state_.size(), 0xABABABABu),
                       BitsOf(device_.Download<float>(destination_, state_.size())), "the destination of a refused replay");
  }

  void ExpectReplayedAfter(int kept) override {
    ExpectSameElements(BitsOf(ReplayGatedDeltaNetOnTheHost(shape_, state_, capsule_, kept)),
                       BitsOf(device_.Download<float>(destination_, state_.size())),
                       "gated delta net state [" + std::to_string(shape_.heads_v) + " value heads of " +
                           std::to_string(shape_.width_v) + " x " + std::to_string(shape_.width_k) + ", " +
                           std::to_string(shape_.heads_k) + " key heads] after " + std::to_string(kept) + " of " +
                           std::to_string(shape_.capacity) + " transitions");
  }

 private:
  KernelTestDevice& device_;
  GatedDeltaNetShape shape_;
  std::vector<float> state_;
  std::vector<float> capsule_;
  PlaneBuffer source_, capsule_device_, destination_;
};

struct ConvolutionShape {
  size_t channels;
  size_t history;
  int capacity;
  size_t element_size;
};

// The state after `kept` steps of `update` ([capacity, channels]: one row per step) were appended to the history: the last
// `history` steps of the old history followed by the kept steps. Written in terms of that concatenation, whatever the layout.
std::vector<uint32_t> ReplayConvolutionOnTheHost(ConvStateLayout layout, const ConvolutionShape& shape,
                                                 const std::vector<uint32_t>& state, const std::vector<uint32_t>& update,
                                                 int kept) {
  std::vector<uint32_t> next(state.size());
  for (size_t channel = 0; channel < shape.channels; ++channel) {
    for (size_t step = 0; step < shape.history; ++step) {
      const size_t source_step = step + static_cast<size_t>(kept);
      next[ConvStateIndex(layout, shape.channels, shape.history, channel, step)] =
          source_step < shape.history
              ? state[ConvStateIndex(layout, shape.channels, shape.history, channel, source_step)]
              : update[(source_step - shape.history) * shape.channels + channel];
    }
  }
  return next;
}

class ConvolutionState final : public ReplayedState {
 public:
  ConvolutionState(KernelTestDevice& device, ConvStateLayout layout, const ConvolutionShape& shape, uint32_t seed)
      : device_{device}, layout_{layout}, shape_{shape} {
    WordStream words{seed};
    state_ = RandomElements(words, shape.channels * shape.history, shape.element_size);
    update_ = RandomElements(words, static_cast<size_t>(shape.capacity) * shape.channels, shape.element_size);
    Upload();
  }

  // The state in the order of `layout` and the update as [capacity, channels], element by element.
  ConvolutionState(KernelTestDevice& device, ConvStateLayout layout, const ConvolutionShape& shape,
                   std::vector<uint32_t> state, std::vector<uint32_t> update)
      : device_{device}, layout_{layout}, shape_{shape}, state_{std::move(state)}, update_{std::move(update)} {
    Upload();
  }

  bool IsFast() const override { return false; }

  // The descriptor of the state, built as the engine builds it (MakeQwen4ConvReplayDescriptor from the batch-1 shapes of the
  // package, so the layout is found from the shapes and the plane has to report the capability a history-first state needs).
  Qwen4StateReplayDesc Descriptor() const override {
    Qwen4ReplayRequest request;
    request.kind = Qwen4ReplayKind::kConvolution;
    request.capacity = shape_.capacity;
    request.state = {"past_key_values.0.conv_state", ConvStateShape(layout_, shape_.channels, shape_.history),
                     shape_.element_size};
    request.update = {"state_update.0.conv_value",
                      {1, static_cast<int64_t>(shape_.capacity), static_cast<int64_t>(shape_.channels)},
                      shape_.element_size};
    return MakeQwen4ConvReplayDescriptor(device_.plane(), request, source_.data(), destination_.data(),
                                         update_device_.data());
  }

  void ResetDestination() override { device_.Fill(destination_, 0xAB); }

  // What the replay wrote to the destination, element by element in the order of the layout.
  std::vector<uint32_t> Replayed() const {
    return UnpackElements(device_.Download<uint8_t>(destination_, destination_.size()), shape_.element_size);
  }

  void ExpectReplayedAfter(int kept) override {
    ExpectSameElements(ReplayConvolutionOnTheHost(layout_, shape_, state_, update_, kept), Replayed(),
                       std::string{ConvStateLayoutName(layout_)} + " convolution state of " + std::to_string(shape_.channels) +
                           " channels over " + std::to_string(shape_.history) + " steps of " +
                           std::to_string(shape_.element_size) + " bytes after " + std::to_string(kept) + " of " +
                           std::to_string(shape_.capacity) + " steps");
  }

 private:
  void Upload() {
    source_ = device_.Upload(PackElements(state_, shape_.element_size));
    update_device_ = device_.Upload(PackElements(update_, shape_.element_size));
    destination_ = device_.Filled(state_.size() * shape_.element_size, 0xAB);
  }

  KernelTestDevice& device_;
  ConvStateLayout layout_;
  ConvolutionShape shape_;
  std::vector<uint32_t> state_;
  std::vector<uint32_t> update_;
  PlaneBuffer source_, update_device_, destination_;
};

// The buffer of the partly filled block of the compressed index keys: `entries` rows of `width` elements, of which the first
// `buffer_length` are in use, and the two lengths words of the layer (the compressed keys so far, the entries in the buffer).
struct IndexerShape {
  size_t entries;
  size_t width;
  int capacity;
  size_t element_size;
  int ratio;
  int key_length;
  int buffer_length;
};

class IndexerState final : public ReplayedState {
 public:
  IndexerState(KernelTestDevice& device, const IndexerShape& shape, uint32_t seed) : device_{device}, shape_{shape} {
    WordStream words{seed};
    buffer_ = RandomElements(words, shape.entries * shape.width, shape.element_size);
    update_ = RandomElements(words, static_cast<size_t>(shape.capacity) * shape.width, shape.element_size);
    source_ = device.Upload(PackElements(buffer_, shape.element_size));
    update_device_ = device.Upload(PackElements(update_, shape.element_size));
    source_lengths_ = device.Upload(std::vector<int32_t>{shape.key_length, shape.buffer_length});
    destination_ = device.Filled(buffer_.size() * shape.element_size, 0xAB);
    destination_lengths_ = device.Filled(2 * sizeof(int32_t), 0xAB);
  }

  bool IsFast() const override { return false; }

  Qwen4StateReplayDesc Descriptor() const override {
    Qwen4StateReplayDesc d{};
    d.value = update_device_.data();
    d.source_aux_state = source_.data();
    d.destination_aux_state = destination_.data();
    d.source_lengths = reinterpret_cast<const int32_t*>(source_lengths_.data());
    d.destination_lengths = reinterpret_cast<int32_t*>(destination_lengths_.data());
    d.state_width = shape_.width;
    d.state_capacity = 0;
    d.aux_capacity = shape_.entries;
    d.capacity = static_cast<uint32_t>(shape_.capacity);
    d.kept_count = 1;
    d.element_size = static_cast<uint32_t>(shape_.element_size);
    d.compress_ratio = static_cast<uint32_t>(shape_.ratio);
    d.kind = 4;
    return d;
  }

  void ResetDestination() override {
    device_.Fill(destination_, 0xAB);
    device_.Fill(destination_lengths_, 0xAB);
  }

  // The buffer and the update make one run of entries [buffer_length old ones, then the kept new ones]. Every `ratio` of them
  // from the start are pooled into one more compressed key; the rest are the entries of the new buffer, whose other rows hold
  // nothing that is read.
  void ExpectReplayedAfter(int kept) override {
    const size_t old_length = static_cast<size_t>(shape_.buffer_length);
    const size_t total = old_length + static_cast<size_t>(kept);
    const size_t ratio = static_cast<size_t>(shape_.ratio);
    const size_t blocks = total / ratio;
    const size_t remainder = total % ratio;
    std::vector<uint32_t> expected;
    for (size_t entry = 0; entry < remainder; ++entry) {
      const size_t position = blocks * ratio + entry;
      for (size_t component = 0; component < shape_.width; ++component) {
        expected.push_back(position < old_length ? buffer_[position * shape_.width + component]
                                                 : update_[(position - old_length) * shape_.width + component]);
      }
    }
    const std::string what = "index buffer of " + std::to_string(shape_.entries) + " entries of " +
                             std::to_string(shape_.width) + " x " + std::to_string(shape_.element_size) +
                             " bytes holding " + std::to_string(shape_.buffer_length) + ", ratio " +
                             std::to_string(shape_.ratio) + ", after " + std::to_string(kept) + " of " +
                             std::to_string(shape_.capacity) + " rows";
    std::vector<uint32_t> actual = UnpackElements(device_.Download<uint8_t>(destination_, destination_.size()), shape_.element_size);
    actual.resize(expected.size());
    ExpectSameElements(expected, actual, what);
    EXPECT_EQ(device_.Download<int32_t>(destination_lengths_, 2),
              (std::vector<int32_t>{shape_.key_length + static_cast<int32_t>(blocks), static_cast<int32_t>(remainder)}))
        << what << ": the lengths";
  }

 private:
  KernelTestDevice& device_;
  IndexerShape shape_;
  std::vector<uint32_t> buffer_;
  std::vector<uint32_t> update_;
  PlaneBuffer source_, update_device_, source_lengths_, destination_, destination_lengths_;
};

// One launch of the replay over `states` with `kept` accepted transitions, laid out as the engine lays the descriptors out (the
// k_replay_gdn ones first), followed by the comparison of every destination with the host reference.
void ReplayAndExpect(Qwen4Plane& plane, KernelTestDevice& device, const std::vector<ReplayedState*>& states, int kept) {
  std::vector<Qwen4StateReplayDesc> descriptors;
  int fast_count = 0;
  int generic_count = 0;
  int fast_blocks = 0;
  for (ReplayedState* state : states) {
    if (!state->IsFast()) continue;
    descriptors.push_back(state->Descriptor());
    ++fast_count;
    fast_blocks = state->Blocks() > fast_blocks ? state->Blocks() : fast_blocks;
  }
  for (ReplayedState* state : states) {
    if (state->IsFast()) continue;
    descriptors.push_back(state->Descriptor());
    ++generic_count;
  }
  for (ReplayedState* state : states) state->ResetDestination();
  const PlaneBuffer device_descriptors = device.Upload(descriptors);
  ASSERT_EQ(plane.replay_state_updates(device.stream(), device_descriptors.data(), fast_count, generic_count, fast_blocks, kept), 0);
  for (ReplayedState* state : states) state->ExpectReplayedAfter(kept);
}

class Qwen4PlaneReplayTest : public PlaneKernelFixture<::testing::Test> {};

class Qwen4PlaneConvReplayTest : public PlaneKernelFixture<::testing::TestWithParam<ConvStateLayout>> {};

}  // namespace

TEST_F(Qwen4PlaneReplayTest, GatedDeltaNetReplaysEveryAcceptanceLengthBitExactly) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  // Value and key widths that fill neither the 32 rows of a block nor the 128 key elements a warp covers, key heads shared by
  // several value heads, a value width one past a block, the widest key with the most transitions the kernel holds, and the
  // smallest state.
  const GatedDeltaNetShape shapes[] = {
      {4, 2, 100, 132, 7},
      {6, 2, 33, 128, 4},
      {3, 3, 64, QWEN4_PLANE_MAX_REPLAY_KEY_WIDTH, QWEN4_PLANE_MAX_REPLAY_TRANSITIONS},
      {2, 1, 32, 4, 1},
  };
  uint32_t seed = 1;
  for (const GatedDeltaNetShape& shape : shapes) {
    GatedDeltaNetState state{device, shape, seed++};
    // Partial acceptance from one transition up to the full capsule.
    for (int kept = 1; kept <= shape.capacity; ++kept) {
      ReplayAndExpect(*plane_, device, {&state}, kept);
    }
  }
}

TEST_F(Qwen4PlaneReplayTest, IndexerReplaysEveryBufferFillAndAcceptanceLength) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  constexpr int kCapacity = 7;
  uint32_t seed = 50;
  for (size_t element_size : {size_t{2}, size_t{4}}) {
    for (size_t width : {size_t{6}, size_t{128}}) {
      // Every number of entries the buffer can hold before the update: the block is completed by some accepted rows and
      // overflows into the next one for others.
      for (int buffer_length = 0; buffer_length < kQwen4IndexKeyRatio; ++buffer_length) {
        IndexerState state{device, {7, width, kCapacity, element_size, kQwen4IndexKeyRatio, 10 + buffer_length, buffer_length}, seed++};
        for (int kept = 1; kept <= kCapacity; ++kept) {
          ReplayAndExpect(*plane_, device, {&state}, kept);
        }
      }
    }
  }
}

TEST_F(Qwen4PlaneReplayTest, OneLaunchReplaysEveryKindOfStateOfAModel) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  constexpr int kCapacity = 7;
  GatedDeltaNetState wide{device, {4, 2, 100, 132, kCapacity}, 11};
  GatedDeltaNetState narrow{device, {6, 3, 33, 64, kCapacity}, 12};
  ConvolutionState conv_bf16{device, ConvStateLayout::kChannelFirst, {5, 3, kCapacity, 2}, 13};
  ConvolutionState conv_fp32{device, ConvStateLayout::kChannelFirst, {300, 4, kCapacity, 4}, 14};
  IndexerState index_bf16{device, {7, 128, kCapacity, 2, kQwen4IndexKeyRatio, 21, 2}, 15};
  IndexerState index_fp32{device, {7, 6, kCapacity, 4, kQwen4IndexKeyRatio, 33, 3}, 16};
  const std::vector<ReplayedState*> states = {&conv_bf16, &wide, &index_fp32, &conv_fp32, &narrow, &index_bf16};
  for (int kept : {1, 3, kCapacity}) {
    SCOPED_TRACE("kept " + std::to_string(kept));
    ReplayAndExpect(*plane_, device, states, kept);
  }
}

TEST_F(Qwen4PlaneReplayTest, RejectsAnAcceptanceLengthTheKernelsCannotReplay) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  GatedDeltaNetState state{device, {2, 1, 32, 4, 2}, 7};
  const PlaneBuffer descriptors = device.Upload(std::vector<Qwen4StateReplayDesc>{state.Descriptor()});
  void* stream = device.stream();
  for (int kept : {0, -1, QWEN4_PLANE_MAX_REPLAY_TRANSITIONS + 1}) {
    EXPECT_EQ(plane_->replay_state_updates(stream, descriptors.data(), 1, 0, state.Blocks(), kept), kCudaErrorInvalidValue)
        << "kept " << kept;
  }
  EXPECT_EQ(plane_->replay_state_updates(stream, nullptr, 1, 0, state.Blocks(), 1), kCudaErrorInvalidValue);
}

// A call that would skip its launches and still report success leaves the destination state stale for the next cycle, so counts
// and a block budget that cannot describe the descriptors are refused, and they leave the destination untouched.
TEST_F(Qwen4PlaneReplayTest, RejectsCountsThatWouldSilentlySkipTheReplay) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  GatedDeltaNetState state{device, {2, 1, 32, 4, 2}, 7};
  const PlaneBuffer descriptors = device.Upload(std::vector<Qwen4StateReplayDesc>{state.Descriptor()});
  void* stream = device.stream();
  const int blocks = state.Blocks();
  struct Call {
    int fast_count;
    int generic_count;
    int blocks_per_descriptor;
  };
  // Counts that cannot describe the descriptors: GatedDeltaNet descriptors without a block budget, and negative counts.
  const Call refused[] = {
      {1, 0, 0},
      {1, 0, -1},
      {-1, 0, blocks},
      {0, -1, blocks},
      {-1, -1, blocks},
  };
  for (const Call& call : refused) {
    state.ResetDestination();
    EXPECT_EQ(plane_->replay_state_updates(stream, descriptors.data(), call.fast_count, call.generic_count,
                                           call.blocks_per_descriptor, 1),
              kCudaErrorInvalidValue)
        << call.fast_count << " fast, " << call.generic_count << " generic, " << call.blocks_per_descriptor << " blocks";
    state.ExpectDestinationUntouched();
  }
  // Without GatedDeltaNet descriptors the block budget is not used, and a call with nothing to replay is a no-op.
  EXPECT_EQ(plane_->replay_state_updates(stream, descriptors.data(), 0, 0, 0, 1), 0);
  ReplayAndExpect(*plane_, device, {&state}, 1);
}

// The error of an earlier call that nobody read (here a memset of a null pointer) is not the error of the launch that follows:
// a replay that reported it would fail a cycle whose state is sound.
TEST_F(Qwen4PlaneReplayTest, AnErrorAnEarlierCallLeftUnreadDoesNotFailTheLaunch) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  GatedDeltaNetState gdn{device, {2, 1, 32, 4, 3}, 7};
  ConvolutionState conv{device, ConvStateLayout::kChannelFirst, {5, 3, 3, 2}, 8};
  device.LeaveAnUnreadError();
  ReplayAndExpect(*plane_, device, {&gdn}, 2);
  device.LeaveAnUnreadError();
  ReplayAndExpect(*plane_, device, {&conv}, 2);
  device.LeaveAnUnreadError();
  ReplayAndExpect(*plane_, device, {&conv, &gdn}, 3);
}

// The replay of a convolution state in every layout it supports against the host reference; a layout the replay learns is added
// to the instantiation below. The state and the update are random bit patterns, so a channel read at another position, a
// position of another channel or a transposed state shows as a difference.
TEST_P(Qwen4PlaneConvReplayTest, ReplaysEveryAcceptanceLengthBitExactly) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  // The usual kernel of 4 taps (a history of 3), a history of 1 that the first kept step already pushes out, a history shorter
  // than the acceptance, a history longer than the channels (a state that is not channel-first has its history in the second
  // dimension, so it is the shape that tells the layouts apart), more channels than the 128 blocks of 256 threads cover with
  // one element each, and a history that does not divide the channels. No shape is square: the layouts of a square state
  // cannot be told apart and it is replayed as channel-first (Qwen4ConvReplayDescriptorTest).
  const ConvolutionShape shapes[] = {
      {5, 3, 7, 0},
      {9, 1, 3, 0},
      {64, 2, 7, 0},
      {3, 5, 7, 0},
      {2, 9, 6, 0},
      {9000, 4, 7, 0},
      {1025, 3, 5, 0},
  };
  uint32_t seed = 200;
  for (size_t element_size : {size_t{2}, size_t{4}}) {
    for (ConvolutionShape shape : shapes) {
      shape.element_size = element_size;
      ConvolutionState state{device, GetParam(), shape, seed++};
      for (int kept = 1; kept <= shape.capacity; ++kept) {
        ReplayAndExpect(*plane_, device, {&state}, kept);
      }
    }
  }
}

// The state of three channels over a history of two steps, worked out by hand for both layouts (the example the review of the
// layout gave: a [batch, history = 2, channels = 3] state, where channel 0 at position 1 is element 3 and not element 1).
// The value of the old state at step s of channel c is 10 * (s + 1) + c, that of the update at step s is 100 + 10 * s + c, and
// the new state is the last two steps of [old step 0, old step 1, update step 0, update step 1, update step 2] after the
// first `kept` steps of that sequence are dropped.
TEST_P(Qwen4PlaneConvReplayTest, ReplaysAStateWorkedOutByHandToTheValuesOfItsLayout) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  const ConvStateLayout layout = GetParam();
  const bool history_first = layout == ConvStateLayout::kHistoryFirst;

  const std::vector<uint32_t> state =
      history_first ? std::vector<uint32_t>{10, 11, 12, 20, 21, 22} : std::vector<uint32_t>{10, 20, 11, 21, 12, 22};
  const std::vector<uint32_t> update = {100, 101, 102, 110, 111, 112, 120, 121, 122};
  const std::vector<std::vector<uint32_t>> expected_after_1_2_3_kept =
      history_first ? std::vector<std::vector<uint32_t>>{{20, 21, 22, 100, 101, 102},
                                                         {100, 101, 102, 110, 111, 112},
                                                         {110, 111, 112, 120, 121, 122}}
                    : std::vector<std::vector<uint32_t>>{{20, 100, 21, 101, 22, 102},
                                                         {100, 110, 101, 111, 102, 112},
                                                         {110, 120, 111, 121, 112, 122}};

  for (size_t element_size : {size_t{2}, size_t{4}}) {
    ConvolutionState replayed{device, layout, {3, 2, 3, element_size}, state, update};
    for (int kept = 1; kept <= 3; ++kept) {
      SCOPED_TRACE(std::string{ConvStateLayoutName(layout)} + " state of " + std::to_string(element_size) +
                   " byte elements after " + std::to_string(kept) + " of 3 steps");
      ReplayAndExpect(*plane_, device, {&replayed}, kept);
      EXPECT_EQ(replayed.Replayed(), expected_after_1_2_3_kept[static_cast<size_t>(kept - 1)]);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SupportedLayouts, Qwen4PlaneConvReplayTest,
                         ::testing::Values(ConvStateLayout::kChannelFirst, ConvStateLayout::kHistoryFirst),
                         [](const ::testing::TestParamInfo<ConvStateLayout>& layout_info) {
                           return std::string{ConvStateLayoutName(layout_info.param)};
                         });

// The states of several layers of one request slot in one launch, as the engine replays them: convolution states of both layouts
// (the package declares one layout per state, and a model can mix them), different widths and element sizes, among the other
// kinds of state, and every acceptance length. The two history-first states are replayed beside the channel-first ones, so a
// descriptor that carries the layout of its neighbour is found.
TEST_F(Qwen4PlaneReplayTest, OneLaunchReplaysConvolutionStatesOfBothLayoutsAmongTheOtherKinds) {
  ASSERT_TRUE(plane_->replay_state_updates != nullptr) << "the plane library has no replay_state_updates";
  KernelTestDevice device{*plane_};
  constexpr int kCapacity = 7;
  GatedDeltaNetState gdn{device, {4, 2, 100, 132, kCapacity}, 31};
  IndexerState index{device, {7, 128, kCapacity, 2, kQwen4IndexKeyRatio, 21, 2}, 32};
  ConvolutionState channel_first_bf16{device, ConvStateLayout::kChannelFirst, {5, 3, kCapacity, 2}, 33};
  ConvolutionState history_first_bf16{device, ConvStateLayout::kHistoryFirst, {5, 3, kCapacity, 2}, 34};
  ConvolutionState history_first_fp32{device, ConvStateLayout::kHistoryFirst, {300, 4, kCapacity, 4}, 35};
  ConvolutionState channel_first_fp32{device, ConvStateLayout::kChannelFirst, {300, 4, kCapacity, 4}, 36};
  ConvolutionState history_longer_than_channels{device, ConvStateLayout::kHistoryFirst, {3, 5, kCapacity, 4}, 37};
  const std::vector<ReplayedState*> states = {&history_first_bf16, &gdn, &channel_first_fp32,
                                              &history_first_fp32, &index, &channel_first_bf16,
                                              &history_longer_than_channels};
  for (int kept = 1; kept <= kCapacity; ++kept) {
    SCOPED_TRACE("kept " + std::to_string(kept));
    ReplayAndExpect(*plane_, device, states, kept);
  }
}

TEST_F(Qwen4PlaneReplayTest, BatchedReplayUpdatesMultipleSlotsWithDistinctKeptCountsInOneLaunch) {
  ASSERT_TRUE(plane_->replay_state_updates_batched != nullptr)
      << "the plane library has no replay_state_updates_batched";
  KernelTestDevice device{*plane_};
  constexpr int kCapacity = 7;
  constexpr int kSlots = 4;
  const std::array<int, kSlots> kept_per_slot{1, 3, 5, 7};

  std::vector<std::unique_ptr<GatedDeltaNetState>> gdn_slots;
  std::vector<std::unique_ptr<IndexerState>> idx_slots;
  std::vector<std::unique_ptr<ConvolutionState>> conv_cf_slots;
  std::vector<std::unique_ptr<ConvolutionState>> conv_hf_slots;
  std::vector<PlaneBuffer> slot_desc_buffers;
  std::array<const void*, kSlots> desc_ptrs{};
  int fast_blocks = 0;

  for (int s = 0; s < kSlots; ++s) {
    gdn_slots.push_back(std::make_unique<GatedDeltaNetState>(
        device, GatedDeltaNetShape{4, 2, 100, 132, kCapacity}, 100 + 10 * s));
    idx_slots.push_back(std::make_unique<IndexerState>(
        device, IndexerShape{7, 128, kCapacity, 2, kQwen4IndexKeyRatio, 21, 2}, 101 + 10 * s));
    conv_cf_slots.push_back(std::make_unique<ConvolutionState>(
        device, ConvStateLayout::kChannelFirst, ConvolutionShape{64, 4, kCapacity, 2}, 102 + 10 * s));
    conv_hf_slots.push_back(std::make_unique<ConvolutionState>(
        device, ConvStateLayout::kHistoryFirst, ConvolutionShape{64, 4, kCapacity, 4}, 103 + 10 * s));

    fast_blocks = std::max(fast_blocks, gdn_slots.back()->Blocks());
    gdn_slots.back()->ResetDestination();
    idx_slots.back()->ResetDestination();
    conv_cf_slots.back()->ResetDestination();
    conv_hf_slots.back()->ResetDestination();

    std::vector<Qwen4StateReplayDesc> descs = {
        gdn_slots.back()->Descriptor(),
        idx_slots.back()->Descriptor(),
        conv_cf_slots.back()->Descriptor(),
        conv_hf_slots.back()->Descriptor(),
    };
    slot_desc_buffers.push_back(device.Upload(descs));
    desc_ptrs[static_cast<size_t>(s)] = slot_desc_buffers.back().data();
  }

  EXPECT_EQ(plane_->replay_state_updates_batched(device.stream(), nullptr, kept_per_slot.data(), kSlots, 1, 3,
                                                 fast_blocks),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->replay_state_updates_batched(device.stream(), desc_ptrs.data(), kept_per_slot.data(), 0, 1, 3,
                                                 fast_blocks),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->replay_state_updates_batched(device.stream(), desc_ptrs.data(), kept_per_slot.data(),
                                                 QWEN4_PLANE_MAX_PREP_BATCH + 1, 1, 3, fast_blocks),
            kCudaErrorInvalidValue);

  ASSERT_EQ(plane_->replay_state_updates_batched(device.stream(), desc_ptrs.data(), kept_per_slot.data(), kSlots, 1, 3,
                                                 fast_blocks),
            0);
  for (int s = 0; s < kSlots; ++s) {
    SCOPED_TRACE("slot " + std::to_string(s) + " kept " + std::to_string(kept_per_slot[static_cast<size_t>(s)]));
    const int kept = kept_per_slot[static_cast<size_t>(s)];
    gdn_slots[static_cast<size_t>(s)]->ExpectReplayedAfter(kept);
    idx_slots[static_cast<size_t>(s)]->ExpectReplayedAfter(kept);
    conv_cf_slots[static_cast<size_t>(s)]->ExpectReplayedAfter(kept);
    conv_hf_slots[static_cast<size_t>(s)]->ExpectReplayedAfter(kept);
  }
}

namespace {

// The value of an FP8 E4M3 code that is not NaN: a sign, four exponent bits (bias 7) and three mantissa bits, where exponent 0
// denotes a subnormal number. Every such value is exact in a float.
float Fp8E4M3Value(uint8_t code) {
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                        : std::ldexp(static_cast<float>(8 + mantissa), exponent - 10);
  return (code & 0x80) != 0 ? -magnitude : magnitude;
}

using FoldState = std::array<int64_t, StagedPleRig::kStateWords>;
using FoldContext = std::array<int64_t, 2>;

// The value of an fp16 number (the scale of a GGUF block) that is neither infinite nor NaN: a sign, five exponent bits (bias 15)
// and ten mantissa bits, where exponent 0 denotes a subnormal number. Every such value is exact in a float.
float HalfValue(uint16_t bits) {
  const int exponent = (bits >> 10) & 0x1F;
  const int mantissa = bits & 0x3FF;
  const float magnitude = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
                                        : std::ldexp(static_cast<float>(0x400 + mantissa), exponent - 25);
  return (bits & 0x8000) != 0 ? -magnitude : magnitude;
}

// The values that the 4-bit indices of a GGUF IQ4_NL block select, times the scale of the block (kvalues_iq4nl of ggml).
constexpr std::array<int, 16> kIq4NlValues = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// The plane capability that decodes PLE shards of the GGUF `format`.
unsigned long long GgufPleCapability(Qwen4PlanePleFormat format) {
  return format == QWEN4_PLANE_PLE_FORMAT_IQ4_NL ? QWEN4_PLANE_CAP_IQ4_NL_PLE : QWEN4_PLANE_CAP_Q8_0_PLE;
}

// What the preparation of the rows of a fold step leaves in device memory, read back. Every buffer is filled with 0xAB first, so
// that a word the preparation does not write shows.
struct FoldPrepOutputs {
  std::vector<int64_t> input_ids;
  std::vector<int64_t> position_ids;
  std::vector<int64_t> contexts;  // for every row: the token before it, then its own
  std::vector<int64_t> past_pos;
  std::vector<int64_t> state;
  std::vector<uint16_t> ple;  // bfloat16 bits
  int32_t committed{};
};

// What ple_rows leaves in device memory, read back.
struct PleRowsOutputs {
  std::vector<uint16_t> ple;     // bfloat16 bits, a row per token
  std::vector<int64_t> context;  // the token before the last one, then the last one
};

// A PLE table in which a row depends on the token and on the two tokens before it, as in the models, so that the preparation of
// a fold step shows whether every row sees the right n-gram context. It has four heads: heads 0 and 1 hash the token and the one
// before it, heads 2 and 3 also hash the one before that. The heads index 61, 53, 47 and 59 rows of a table that is split into
// two shards at row 100, so that head 1 reads from both. A head selects its row as the plane does: the token and the contexts
// times the multipliers, xor-ed, modulo the vocabulary of the head. A head of a row is eight FP8 codes, or INT8 values for a
// negative scale, or two GGUF blocks of 32 values (IQ4_NL or Q8_0; see FillGgufBlocks). The table is addressed by the GPU or,
// when `staged`, kept in host memory for the module to gather from.
class HashedPleTable {
 public:
  static constexpr size_t kHeads = 4;
  static constexpr size_t kLegacyHeadDim = 8;     // the values of a head of FP8 or INT8 codes
  static constexpr size_t kGgufHeadDim = 64;      // the values of a head of GGUF blocks: two blocks
  static constexpr size_t kTableRows = 220;       // the vocabularies of the heads, one after the other
  static constexpr size_t kFirstShardRows = 100;  // the rows after these are in the second shard
  static constexpr size_t kMaxRows = StagedPleRig::kMaxFoldRows;
  static constexpr int64_t kEos = 99;

  // A table of FP8 codes (a positive scale) or INT8 values (a negative scale).
  HashedPleTable(Qwen4Plane& plane, KernelTestDevice& device, float scale, bool staged)
      : HashedPleTable{plane, device, QWEN4_PLANE_PLE_FORMAT_LEGACY, scale, staged} {}

  // A table of GGUF blocks of `format` (QWEN4_PLANE_PLE_FORMAT_IQ4_NL or QWEN4_PLANE_PLE_FORMAT_Q8_0), which the plane is told
  // in pad_; the scale of the table is unused.
  HashedPleTable(Qwen4Plane& plane, KernelTestDevice& device, Qwen4PlanePleFormat format, bool staged)
      : HashedPleTable{plane, device, format, 1.0f, staged} {}

  // A table of `format`, with the scale of the legacy format (unused by the GGUF formats).
  HashedPleTable(Qwen4Plane& plane, KernelTestDevice& device, Qwen4PlanePleFormat format, float scale, bool staged)
      : plane_{plane},
        device_{device},
        staged_{staged},
        format_{format},
        head_dim_{format == QWEN4_PLANE_PLE_FORMAT_LEGACY ? kLegacyHeadDim : kGgufHeadDim},
        block_bytes_{format == QWEN4_PLANE_PLE_FORMAT_IQ4_NL ? size_t{18} : size_t{34}},
        head_bytes_{format == QWEN4_PLANE_PLE_FORMAT_LEGACY ? head_dim_ : head_dim_ / 32 * block_bytes_},
        row_values_{kHeads * head_dim_},
        table_(kTableRows * head_bytes_) {
    if (format_ == QWEN4_PLANE_PLE_FORMAT_LEGACY) {
      WordStream words{12345};
      // Clearing the lowest bit of a code keeps it away from the NaNs of E4M3 (0x7F and 0xFF).
      for (uint8_t& code : table_) code = static_cast<uint8_t>((words.Next() >> 24) & 0xFEu);
    } else {
      FillGgufBlocks();
    }

    params_.n_heads = static_cast<int>(kHeads);
    params_.head_dim = static_cast<int>(head_dim_);
    params_.heads_per_ngram = 2;
    params_.n_shards = 2;
    // Large multipliers, so that the hash is often negative as a signed word.
    params_.mult[0] = static_cast<long long>(0x9E3779B97F4A7C15ull);
    params_.mult[1] = static_cast<long long>(0xC2B2AE3D27D4EB4Full);
    params_.mult[2] = static_cast<long long>(0x165667B19E3779F9ull);
    const std::array<long long, kHeads> vocabularies = {61, 53, 47, 59};
    long long offset = 0;
    for (size_t head = 0; head < kHeads; ++head) {
      params_.vocab[head] = vocabularies[head];
      params_.offset[head] = offset;
      offset += vocabularies[head];
    }
    params_.shard_end[0] = static_cast<long long>(kFirstShardRows);
    params_.shard_end[1] = static_cast<long long>(kTableRows);
    const size_t first_shard_bytes = kFirstShardRows * head_bytes_;
    if (staged_) {
      params_.shard_ptr[0] = table_.data();
      params_.shard_ptr[1] = table_.data() + first_shard_bytes;
    } else {
      first_shard_ = device.UploadBytes(table_.data(), first_shard_bytes);
      second_shard_ = device.UploadBytes(table_.data() + first_shard_bytes, table_.size() - first_shard_bytes);
      params_.shard_ptr[0] = first_shard_.data();
      params_.shard_ptr[1] = second_shard_.data();
    }
    params_.scale = scale;
    params_.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(format_) | (staged_ ? QWEN4_PLANE_PLE_STAGED : 0);
    params_.eos = kEos;
    params_.capacity = static_cast<long long>(StagedPleRig::kPositions);
    device_params_ = device.UploadBytes(&params_, sizeof(params_));
    if (staged_) plane_.set_ple_host_params(&params_);

    // A fold reads the whole control block of its slot; word 14, the active verify row count, stays zero: every row.
    state_ = device.Filled(QWEN4_PLANE_CTL_WORDS_PER_SLOT * sizeof(int64_t), 0);
    context_in_ = device.Filled(sizeof(FoldContext), 0);
    input_ids_ = device.Filled(kMaxRows * sizeof(int64_t), 0);
    position_ids_ = device.Filled(kMaxRows * sizeof(int64_t), 0);
    contexts_ = device.Filled(2 * kMaxRows * sizeof(int64_t), 0);
    ple_ = device.Filled(kMaxRows * row_values_ * sizeof(uint16_t), 0);
    past_pos_ = device.Filled(StagedPleRig::kPositions * sizeof(int64_t), 0);
    committed_ = device.Filled(sizeof(int32_t), 0);
    spare_committed_ = device.Filled(sizeof(int32_t), 0);
  }

  ~HashedPleTable() {
    if (staged_) plane_.unset_ple_host_params(&params_);
  }

  HashedPleTable(const HashedPleTable&) = delete;
  HashedPleTable& operator=(const HashedPleTable&) = delete;

  // "staged table, IQ4_NL" and the like, for the messages of a test.
  std::string Describe() const {
    const char* format = format_ == QWEN4_PLANE_PLE_FORMAT_IQ4_NL ? "IQ4_NL"
                         : format_ == QWEN4_PLANE_PLE_FORMAT_Q8_0 ? "Q8_0"
                         : params_.scale < 0.0f                   ? "INT8"
                                                                  : "FP8";
    return std::string{staged_ ? "staged table, " : "device table, "} + format;
  }

  // The PLE row of `token` after `previous` and `before_previous`, as bfloat16 bits: what the host computes from the table.
  std::vector<uint16_t> ExpectedRow(int64_t token, int64_t previous, int64_t before_previous) const {
    // The positions behind an end of sequence token are masked to it.
    const int64_t before = previous == kEos ? kEos : before_previous;
    std::vector<uint16_t> values;
    for (int head = 0; head < static_cast<int>(kHeads); ++head) {
      uint64_t mixed = static_cast<uint64_t>(token) * static_cast<uint64_t>(params_.mult[0]);
      mixed ^= static_cast<uint64_t>(previous) * static_cast<uint64_t>(params_.mult[1]);
      if (head >= params_.heads_per_ngram) mixed ^= static_cast<uint64_t>(before) * static_cast<uint64_t>(params_.mult[2]);
      const long long vocabulary = params_.vocab[head];
      long long remainder = static_cast<long long>(mixed) % vocabulary;
      if (remainder < 0) remainder += vocabulary;
      const size_t row = static_cast<size_t>(remainder + params_.offset[head]);
      for (size_t component = 0; component < head_dim_; ++component) values.push_back(ExpectedValue(row, component));
    }
    return values;
  }

  // ple_rows of `tokens` after `context` (the older token first): the rows it writes and the context it leaves.
  PleRowsOutputs PleRows(const std::vector<int64_t>& tokens, const FoldContext& context) {
    const PlaneBuffer tokens_in = device_.Upload(tokens);
    const PlaneBuffer context_in = device_.UploadBytes(context.data(), sizeof(context));
    const PlaneBuffer context_out = device_.Filled(sizeof(context), 0xAB);
    const PlaneBuffer ple = device_.Filled(tokens.size() * row_values_ * sizeof(uint16_t), 0xAB);
    EXPECT_EQ(plane_.ple_rows(device_.stream(), device_params_.data(), tokens_in.data(), static_cast<int>(tokens.size()),
                              context_in.data(), context_out.data(), ple.data()),
              0);
    return {device_.Download<uint16_t>(ple, tokens.size() * row_values_), device_.Download<int64_t>(context_out, 2)};
  }

  // What ple_rows has to leave for `tokens` after `context`: row i is the PLE row of token i after the two tokens in front of
  // it, which the context supplies for the first two rows, and the context out is the last two tokens.
  PleRowsOutputs ExpectedPleRows(const std::vector<int64_t>& tokens, const FoldContext& context) const {
    PleRowsOutputs expected;
    for (size_t i = 0; i < tokens.size(); ++i) {
      const int64_t previous = i >= 1 ? tokens[i - 1] : context[1];
      const int64_t before_previous = i >= 2 ? tokens[i - 2] : (i == 1 ? context[1] : context[0]);
      const std::vector<uint16_t> row = ExpectedRow(tokens[i], previous, before_previous);
      expected.ple.insert(expected.ple.end(), row.begin(), row.end());
    }
    expected.context = {tokens.size() >= 2 ? tokens[tokens.size() - 2] : context[1], tokens.back()};
    return expected;
  }

  // What the preparation of the first `rows` rows of a fold step has to leave in the buffers that Reset filled with 0xAB: for
  // every row its graph inputs, its slot of past_pos, its PLE row and its context; the committed length (of row 0) only when
  // the call was given a place for it; bit 0 of state word 5 when a row lies past the table.
  FoldPrepOutputs Expected(const FoldState& state, const FoldContext& context, int rows, bool with_committed = true) const {
    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    FoldPrepOutputs expected;
    expected.input_ids.assign(kMaxRows, filled);
    expected.position_ids.assign(kMaxRows, filled);
    expected.contexts.assign(2 * kMaxRows, filled);
    expected.past_pos.assign(StagedPleRig::kPositions, filled);
    expected.state.assign(state.begin(), state.end());
    expected.ple.assign(kMaxRows * row_values_, 0xABAB);
    expected.committed = static_cast<int32_t>(0xABABABABu);
    std::vector<int64_t> tokens;
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
      const int64_t token = state[StagedPleRig::kFoldTokenWords[r]];
      const int64_t position = state[1] + static_cast<int64_t>(r);
      const int64_t previous = r == 0 ? context[1] : tokens[r - 1];
      const int64_t before_previous = r == 0 ? context[0] : (r == 1 ? context[1] : tokens[r - 2]);
      tokens.push_back(token);
      expected.input_ids[r] = token;
      expected.position_ids[r] = position;
      expected.contexts[2 * r] = previous;
      expected.contexts[2 * r + 1] = token;
      const std::vector<uint16_t> row = ExpectedRow(token, previous, before_previous);
      std::copy(row.begin(), row.end(), expected.ple.begin() + static_cast<std::ptrdiff_t>(r * row_values_));
      if (position >= 0 && position < static_cast<int64_t>(StagedPleRig::kPositions)) {
        expected.past_pos[static_cast<size_t>(position)] = position;
      } else {
        expected.state[5] |= 1;
      }
      if (r == 0 && with_committed) expected.committed = static_cast<int32_t>(position);
    }
    return expected;
  }

  // The rows prepared one call at a time, as the engine prepared them before the fold step had a call of its own: row r
  // takes its token from its state word, runs at the position word plus r, and starts from the context row r - 1 left.
  FoldPrepOutputs PrepEveryRowSeparately(const FoldState& state, const FoldContext& context, int rows) {
    Reset(state, context);
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
      const uint8_t* token = state_.data() + StagedPleRig::kFoldTokenWords[r] * sizeof(int64_t);
      const uint8_t* context_in = r == 0 ? context_in_.data() : contexts_.data() + 2 * (r - 1) * sizeof(int64_t);
      EXPECT_EQ(Prepare(token, static_cast<int>(r), context_in, contexts_.data() + 2 * r * sizeof(int64_t),
                        input_ids_.data() + r * sizeof(int64_t), position_ids_.data() + r * sizeof(int64_t),
                        r == 0 ? committed_.data() : spare_committed_.data(),
                        ple_.data() + r * row_values_ * sizeof(uint16_t)),
                0)
          << "row " << r;
    }
    return Read();
  }

  // All the rows prepared by the one call that a negative pos_add asks for.
  FoldPrepOutputs PrepInOneCall(const FoldState& state, const FoldContext& context, int rows, bool with_committed = true) {
    Reset(state, context);
    EXPECT_EQ(Prepare(state_.data(), -rows, context_in_.data(), contexts_.data(), input_ids_.data(), position_ids_.data(),
                      with_committed ? committed_.data() : nullptr, ple_.data()),
              0);
    return Read();
  }

  // The rows of a tree step prepared one call at a time, as the engine prepares them for a plane without prep_tree_staged: row
  // r takes its token from its state word, runs at the position word plus its depth, and starts from the context its parent
  // left.
  FoldPrepOutputs PrepEveryTreeRowSeparately(const FoldState& state, const FoldContext& context,
                                             const std::vector<int32_t>& parents, const std::vector<int32_t>& depths) {
    Reset(state, context);
    for (size_t r = 0; r < parents.size(); ++r) {
      const uint8_t* token = state_.data() + StagedPleRig::kFoldTokenWords[r] * sizeof(int64_t);
      const uint8_t* context_in =
          r == 0 ? context_in_.data() : contexts_.data() + 2 * static_cast<size_t>(parents[r]) * sizeof(int64_t);
      EXPECT_EQ(Prepare(token, depths[r], context_in, contexts_.data() + 2 * r * sizeof(int64_t),
                        input_ids_.data() + r * sizeof(int64_t), position_ids_.data() + r * sizeof(int64_t),
                        r == 0 ? committed_.data() : spare_committed_.data(),
                        ple_.data() + r * row_values_ * sizeof(uint16_t)),
                0)
          << "row " << r;
    }
    return Read();
  }

  // The same rows prepared by one call of prep_tree_staged.
  FoldPrepOutputs PrepTreeInOneCall(const FoldState& state, const FoldContext& context,
                                    const std::vector<int32_t>& parents, const std::vector<int32_t>& depths) {
    Reset(state, context);
    std::vector<int64_t> tokens;
    for (size_t r = 0; r < parents.size(); ++r) tokens.push_back(state[StagedPleRig::kFoldTokenWords[r]]);
    EXPECT_EQ(plane_.prep_tree_staged(device_.stream(), device_params_.data(), static_cast<int>(parents.size()),
                                      tokens.data(), parents.data(), depths.data(), context_in_.data(), contexts_.data(),
                                      2 * sizeof(int64_t), input_ids_.data(), position_ids_.data(), committed_.data(),
                                      past_pos_.data(), ple_.data(), row_values_ * sizeof(uint16_t), state_.data()),
              0);
    return Read();
  }

  // The same rows prepared by prep_tree, which takes them as arguments. Its other outputs go to `step_outputs`: the 16
  // control words (the last one starts as -15), then the committed context, the pending count and the parents of the
  // rows. A chain passes no buffers for the latter two. With `from_device`, prep_tree_rows prepares the same rows from
  // device memory.
  FoldPrepOutputs PrepTreeByValue(const FoldState& state, const FoldContext& context, const std::vector<int32_t>& parents,
                                  const std::vector<int32_t>& depths, bool chain, std::vector<int64_t>& step_outputs,
                                  int expected_error = 0, bool from_device = false) {
    return PrepTreeStep(state, context, parents, depths, chain, step_outputs, expected_error, nullptr, from_device);
  }

  // A tree that a drafter left in device memory (nodes = tokens of rows 1 ..), prepared by prep_drafted_tree with at most
  // `verify_rows` rows. `result` receives Qwen4DraftedTree::result.
  struct DraftedTree {
    std::vector<int32_t> tokens, parents;
    std::vector<float> log_probs;
    int min_nodes{0};
    float row_cost{0.0f};
    int verify_rows{0};
    std::vector<int32_t> result;
    Qwen4TreeRows rows{};
  };
  FoldPrepOutputs PrepDraftedTree(const FoldState& state, const FoldContext& context, DraftedTree& tree,
                                  std::vector<int64_t>& step_outputs, int expected_error = 0) {
    const std::vector<int32_t> none(static_cast<size_t>(tree.verify_rows), 0);
    return PrepTreeStep(state, context, none, none, false, step_outputs, expected_error, &tree);
  }

 private:
  FoldPrepOutputs PrepTreeStep(const FoldState& state, const FoldContext& context, const std::vector<int32_t>& parents,
                               const std::vector<int32_t>& depths, bool chain, std::vector<int64_t>& step_outputs,
                               int expected_error, DraftedTree* drafted, bool from_device = false) {
    Reset(state, context);
    std::vector<int64_t> control(state.begin(), state.end());
    control.resize(16, -15);
    const PlaneBuffer control_dev = device_.Upload(control);
    const PlaneBuffer context_dev = device_.Upload(std::vector<int64_t>{-1, -1});
    const PlaneBuffer counts_dev = device_.Upload(std::vector<int32_t>(1 + kMaxRows, -9));
    Qwen4TreeStep step{};
    step.length = state[1];
    std::copy(context.begin(), context.end(), step.context);
    step.rows = static_cast<int32_t>(parents.size());
    step.active_rows = 3;
    step.pending_updates = 5;
    for (size_t r = 0; r < parents.size(); ++r) {
      step.tokens[r] = static_cast<int32_t>(state[StagedPleRig::kFoldTokenWords[r]]);
      step.parents[r] = parents[r];
      step.depths[r] = depths[r];
    }
    const auto words = [](const PlaneBuffer& buffer) { return reinterpret_cast<int64_t*>(buffer.data()); };
    auto* counts = reinterpret_cast<int32_t*>(counts_dev.data());
    const Qwen4TreeStepBuffers buffers{
        words(control_dev), words(context_dev), words(contexts_), words(input_ids_), words(position_ids_),
        chain ? nullptr : counts + 1, reinterpret_cast<int32_t*>(committed_.data()), words(past_pos_), ple_.data(),
        chain ? nullptr : counts};
    if (drafted == nullptr && from_device) {
      Qwen4TreeRows rows{};
      rows.active_rows = std::exchange(step.active_rows, -1);
      std::copy(std::begin(step.tokens), std::end(step.tokens), rows.tokens);
      std::copy(std::begin(step.parents), std::end(step.parents), rows.parents);
      std::copy(std::begin(step.depths), std::end(step.depths), rows.depths);
      for (auto* unused : {step.tokens, step.parents, step.depths}) std::fill_n(unused, QWEN4_PLANE_MAX_TREE_ROWS, -1);
      const PlaneBuffer rows_dev = device_.Upload(std::vector<Qwen4TreeRows>{rows});
      EXPECT_EQ(plane_.prep_tree_rows(device_.stream(), device_params_.data(), &step,
                                      reinterpret_cast<const Qwen4TreeRows*>(rows_dev.data()), &buffers),
                expected_error);
    } else if (drafted == nullptr) {
      EXPECT_EQ(plane_.prep_tree(device_.stream(), device_params_.data(), &step, &buffers), expected_error);
    } else {
      const PlaneBuffer tokens_dev = device_.Upload(drafted->tokens);
      const PlaneBuffer parents_dev = device_.Upload(drafted->parents);
      const PlaneBuffer log_probs_dev = device_.Upload(drafted->log_probs);
      const PlaneHostBuffer result{plane_, (1 + 2 * parents.size()) * sizeof(int32_t)};
      Qwen4DraftedTree tree{};
      tree.tokens = reinterpret_cast<const int32_t*>(tokens_dev.data());
      tree.parents = reinterpret_cast<const int32_t*>(parents_dev.data());
      tree.log_probs = reinterpret_cast<const float*>(log_probs_dev.data());
      tree.nodes = static_cast<int32_t>(drafted->tokens.size());
      tree.min_nodes = drafted->min_nodes;
      tree.row_cost = drafted->row_cost;
      tree.result = reinterpret_cast<int32_t*>(result.data());
      const PlaneBuffer rows_dev = device_.Upload(std::vector<Qwen4TreeRows>(1));
      tree.device_rows = reinterpret_cast<Qwen4TreeRows*>(rows_dev.data());
      EXPECT_EQ(plane_.prep_drafted_tree(device_.stream(), device_params_.data(), &step, &tree, &buffers), expected_error);
      plane_.Check(plane_.stream_sync(device_.stream()), "stream_sync");
      drafted->result.assign(tree.result, tree.result + 1 + 2 * parents.size());
      drafted->rows = device_.template Download<Qwen4TreeRows>(rows_dev, 1)[0];
    }
    step_outputs = device_.template Download<int64_t>(control_dev, 16);
    for (const int64_t token : device_.template Download<int64_t>(context_dev, 2)) step_outputs.push_back(token);
    for (const int32_t count : device_.template Download<int32_t>(counts_dev, 1 + kMaxRows)) step_outputs.push_back(count);
    return Read();
  }

 public:
  // Starts qwen4_plane_prep_fold_async on the same device buffers used by PrepInOneCall, writing BF16 PLE rows into
  // `mapped_ple` and releasing `*ready` to 1. Returns the submission status and populates `*job`.
  int StartFoldAsync(const FoldState& state, const FoldContext& context, int rows, std::vector<uint16_t>& mapped_ple,
                     uint32_t* ready, void** job, bool with_committed = true) {
    Reset(state, context);
    mapped_ple.assign(kMaxRows * row_values_, 0xABAB);
    return plane_.prep_fold_async(device_.stream(), device_params_.data(), rows, context_in_.data(), contexts_.data(),
                                  input_ids_.data(), position_ids_.data(), with_committed ? committed_.data() : nullptr,
                                  past_pos_.data(), state_.data(), mapped_ple.data(), ready, job);
  }

  // Reads the device-side outputs and copies the host-written mapped PLE rows into a FoldPrepOutputs for comparison.
  FoldPrepOutputs ReadAsyncOutputs(const std::vector<uint16_t>& mapped_ple) {
    FoldPrepOutputs outputs = Read();
    outputs.ple = mapped_ple;
    return outputs;
  }

  const void* device_params() const { return device_params_.data(); }
  const void* context_in() const { return context_in_.data(); }
  void* contexts() const { return contexts_.data(); }
  void* input_ids() const { return input_ids_.data(); }
  void* position_ids() const { return position_ids_.data(); }
  void* committed() const { return committed_.data(); }
  void* past_pos() const { return past_pos_.data(); }
  void* state() const { return state_.data(); }
  size_t row_values() const { return row_values_; }

  // prep called with `pos_add`, whatever it asks for: the error it returns and what it left in the buffers that Reset filled
  // with 0xAB (which is Expected() of no rows when it wrote nothing).
  std::pair<int, FoldPrepOutputs> PrepWithPosAdd(const FoldState& state, const FoldContext& context, int pos_add) {
    Reset(state, context);
    const int error = Prepare(state_.data(), pos_add, context_in_.data(), contexts_.data(), input_ids_.data(),
                              position_ids_.data(), committed_.data(), ple_.data());
    return {error, Read()};
  }

  static constexpr size_t kCtlWords = QWEN4_PLANE_CTL_WORDS_PER_SLOT;
  static constexpr size_t kCtxWords = QWEN4_PLANE_CTX_WORDS_PER_SLOT;  // of the contexts of one slot, whatever the rows
  static_assert(kCtxWords == 2 * kMaxRows, "a slot has room for the contexts of the most rows a step prepares");
  static constexpr int64_t kSpareWord = 0x5A5A;  // in the control words past the 14 that a fold step uses

  // The first `rows` rows of the fold step of every slot, prepared by one call of prep_batched (`states[b]` are the control
  // words of slot b, `contexts[b]` its n-gram context), read back slot by slot in the layout of Expected(): the rows past `rows`
  // hold the fill value. A word of the control words that the call has no reason to write is checked to be left alone. The
  // contexts of slot b are read at word b * kCtxWords of the buffer, where the rest of the slot holds the fill value too;
  // `prefixes`, when given, receives the whole buffer of batch * kCtxWords words as the call left it.
  std::vector<FoldPrepOutputs> PrepBatched(const std::vector<FoldState>& states, const std::vector<FoldContext>& contexts,
                                           int rows, bool with_committed = true, std::vector<int64_t>* prefixes = nullptr,
                                           size_t first_slot = 0, size_t slot_count = 0) {
    const size_t batch = states.size();
    const size_t selected = slot_count == 0 ? batch - first_slot : slot_count;
    const size_t n = static_cast<size_t>(rows);
    std::vector<int64_t> control(batch * kCtlWords, kSpareWord);
    std::vector<int64_t> context_in(batch * 2);
    for (size_t b = 0; b < batch; ++b) {
      std::copy(states[b].begin(), states[b].end(), control.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords));
      std::copy(contexts[b].begin(), contexts[b].end(), context_in.begin() + static_cast<std::ptrdiff_t>(b * 2));
    }
    const PlaneBuffer state = device_.Upload(control);
    const PlaneBuffer ctx_in = device_.Upload(context_in);
    const PlaneBuffer ctx_out = device_.Filled(batch * kCtxWords * sizeof(int64_t), 0xAB);
    const PlaneBuffer input_ids = device_.Filled(batch * n * sizeof(int64_t), 0xAB);
    const PlaneBuffer position_ids = device_.Filled(batch * n * sizeof(int64_t), 0xAB);
    const PlaneBuffer committed = device_.Filled(batch * sizeof(int32_t), 0xAB);
    const PlaneBuffer past_pos = device_.Filled(batch * StagedPleRig::kPositions * sizeof(int64_t), 0xAB);
    const PlaneBuffer ple = device_.Filled(batch * n * row_values_ * sizeof(uint16_t), 0xAB);
    EXPECT_EQ(plane_.prep_batched(device_.stream(), device_params_.data(), rows, static_cast<int>(selected),
                                  ctx_in.data() + first_slot * 2 * sizeof(int64_t),
                                  ctx_out.data() + first_slot * kCtxWords * sizeof(int64_t),
                                  input_ids.data() + first_slot * n * sizeof(int64_t),
                                  position_ids.data() + first_slot * n * sizeof(int64_t),
                                  with_committed ? committed.data() + first_slot * sizeof(int32_t) : nullptr,
                                  past_pos.data() + first_slot * StagedPleRig::kPositions * sizeof(int64_t),
                                  ple.data() + first_slot * n * row_values_ * sizeof(uint16_t),
                                  state.data() + first_slot * kCtlWords * sizeof(int64_t)),
              0);

    const auto contexts_out = device_.Download<int64_t>(ctx_out, batch * kCtxWords);
    const auto ids = device_.Download<int64_t>(input_ids, batch * n);
    const auto positions = device_.Download<int64_t>(position_ids, batch * n);
    const auto committed_out = device_.Download<int32_t>(committed, batch);
    const auto past = device_.Download<int64_t>(past_pos, batch * StagedPleRig::kPositions);
    const auto ple_out = device_.Download<uint16_t>(ple, batch * n * row_values_);
    const auto control_out = device_.Download<int64_t>(state, batch * kCtlWords);
    if (prefixes != nullptr) *prefixes = contexts_out;

    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    std::vector<FoldPrepOutputs> slots(batch);
    for (size_t b = 0; b < batch; ++b) {
      FoldPrepOutputs& slot = slots[b];
      slot.input_ids.assign(kMaxRows, filled);
      slot.position_ids.assign(kMaxRows, filled);
      slot.contexts.assign(2 * kMaxRows, filled);
      slot.ple.assign(kMaxRows * row_values_, 0xABAB);
      std::copy_n(ids.begin() + static_cast<std::ptrdiff_t>(b * n), n, slot.input_ids.begin());
      std::copy_n(positions.begin() + static_cast<std::ptrdiff_t>(b * n), n, slot.position_ids.begin());
      std::copy_n(contexts_out.begin() + static_cast<std::ptrdiff_t>(b * kCtxWords), kCtxWords, slot.contexts.begin());
      std::copy_n(ple_out.begin() + static_cast<std::ptrdiff_t>(b * n * row_values_), n * row_values_, slot.ple.begin());
      slot.past_pos.assign(past.begin() + static_cast<std::ptrdiff_t>(b * StagedPleRig::kPositions),
                           past.begin() + static_cast<std::ptrdiff_t>((b + 1) * StagedPleRig::kPositions));
      slot.state.assign(control_out.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords),
                        control_out.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords + StagedPleRig::kStateWords));
      for (size_t word = StagedPleRig::kStateWords; word < kCtlWords; ++word) {
        EXPECT_EQ(control_out[b * kCtlWords + word], kSpareWord) << "control word " << word << " of slot " << b;
      }
      slot.committed = with_committed ? committed_out[b] : static_cast<int32_t>(0xABABABABu);
    }
    return slots;
  }

  struct PendingBatchedPrep {
    size_t batch{};
    int rows{};
    int status{};
    PlaneBuffer state;
    PlaneBuffer ctx_in;
    PlaneBuffer ctx_out;
    PlaneBuffer input_ids;
    PlaneBuffer position_ids;
    PlaneBuffer committed;
    PlaneBuffer past_pos;
    PlaneBuffer ple;
  };

  PendingBatchedPrep LaunchBatchedOnStream(void* stream, const std::vector<FoldState>& states,
                                           const std::vector<FoldContext>& contexts, int rows) {
    const size_t batch = states.size();
    const size_t n = static_cast<size_t>(rows);
    std::vector<int64_t> control(batch * kCtlWords, kSpareWord);
    std::vector<int64_t> context_in(batch * 2);
    for (size_t b = 0; b < batch; ++b) {
      std::copy(states[b].begin(), states[b].end(), control.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords));
      std::copy(contexts[b].begin(), contexts[b].end(), context_in.begin() + static_cast<std::ptrdiff_t>(b * 2));
    }
    PendingBatchedPrep out{
        batch,
        rows,
        0,
        device_.Upload(control),
        device_.Upload(context_in),
        device_.Filled(batch * kCtxWords * sizeof(int64_t), 0xAB),
        device_.Filled(batch * n * sizeof(int64_t), 0xAB),
        device_.Filled(batch * n * sizeof(int64_t), 0xAB),
        device_.Filled(batch * sizeof(int32_t), 0xAB),
        device_.Filled(batch * StagedPleRig::kPositions * sizeof(int64_t), 0xAB),
        device_.Filled(batch * n * row_values_ * sizeof(uint16_t), 0xAB),
    };
    plane_.Check(plane_.stream_sync(device_.stream()), "sync uploads before cross-stream prep_batched");
    out.status = plane_.prep_batched(stream, device_params_.data(), rows, static_cast<int>(batch), out.ctx_in.data(),
                                     out.ctx_out.data(), out.input_ids.data(), out.position_ids.data(),
                                     out.committed.data(), out.past_pos.data(), out.ple.data(), out.state.data());
    return out;
  }

  std::vector<FoldPrepOutputs> CollectBatchedOnStream(void* stream, const PendingBatchedPrep& run) {
    plane_.Check(plane_.stream_sync(stream), "sync cross-stream prep_batched");
    const size_t batch = run.batch;
    const size_t n = static_cast<size_t>(run.rows);
    const auto contexts_out = device_.Download<int64_t>(run.ctx_out, batch * kCtxWords);
    const auto ids = device_.Download<int64_t>(run.input_ids, batch * n);
    const auto positions = device_.Download<int64_t>(run.position_ids, batch * n);
    const auto committed_out = device_.Download<int32_t>(run.committed, batch);
    const auto past = device_.Download<int64_t>(run.past_pos, batch * StagedPleRig::kPositions);
    const auto ple_out = device_.Download<uint16_t>(run.ple, batch * n * row_values_);
    const auto control_out = device_.Download<int64_t>(run.state, batch * kCtlWords);
    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    std::vector<FoldPrepOutputs> slots(batch);
    for (size_t b = 0; b < batch; ++b) {
      FoldPrepOutputs& slot = slots[b];
      slot.input_ids.assign(kMaxRows, filled);
      slot.position_ids.assign(kMaxRows, filled);
      slot.contexts.assign(2 * kMaxRows, filled);
      slot.ple.assign(kMaxRows * row_values_, 0xABAB);
      std::copy_n(ids.begin() + static_cast<std::ptrdiff_t>(b * n), n, slot.input_ids.begin());
      std::copy_n(positions.begin() + static_cast<std::ptrdiff_t>(b * n), n, slot.position_ids.begin());
      std::copy_n(contexts_out.begin() + static_cast<std::ptrdiff_t>(b * kCtxWords), kCtxWords, slot.contexts.begin());
      std::copy_n(ple_out.begin() + static_cast<std::ptrdiff_t>(b * n * row_values_), n * row_values_, slot.ple.begin());
      slot.past_pos.assign(past.begin() + static_cast<std::ptrdiff_t>(b * StagedPleRig::kPositions),
                           past.begin() + static_cast<std::ptrdiff_t>((b + 1) * StagedPleRig::kPositions));
      slot.state.assign(control_out.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords),
                        control_out.begin() + static_cast<std::ptrdiff_t>(b * kCtlWords + StagedPleRig::kStateWords));
      slot.committed = committed_out[b];
    }
    return slots;
  }

  // What prep_batched has to leave for a muted slot of a table the GPU addresses: idle inputs (token 0 at position r, eos
  // contexts, a zero PLE row), the committed length 0, and the control words as they were.
  FoldPrepOutputs ExpectedIdle(const FoldState& state, int rows, bool with_committed = true) const {
    FoldPrepOutputs expected = Expected(state, FoldContext{{0, 0}}, 0, with_committed);
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
      expected.input_ids[r] = 0;
      expected.position_ids[r] = static_cast<int64_t>(r);
      expected.contexts[2 * r] = kEos;
      expected.contexts[2 * r + 1] = 0;
      std::fill_n(expected.ple.begin() + static_cast<std::ptrdiff_t>(r * row_values_), row_values_, uint16_t{0});
      expected.past_pos[r] = static_cast<int64_t>(r);
    }
    if (with_committed) expected.committed = 0;
    return expected;
  }

  // The outcome of prep_batched for arguments that are not valid: the error it returns and whether it wrote anything. Every
  // pointer is valid but the one named by `null_argument`.
  struct RawBatchedPrep {
    int error;
    bool wrote;
  };
  RawBatchedPrep PrepBatchedRaw(int rows, int batch, const std::string& null_argument = std::string{}) {
    constexpr size_t kSlots = QWEN4_PLANE_MAX_PREP_BATCH;
    const PlaneBuffer state = device_.Upload(std::vector<int64_t>(kSlots * kCtlWords, 3));
    const PlaneBuffer ctx_in = device_.Filled(kSlots * 2 * sizeof(int64_t), 0);
    const PlaneBuffer ctx_out = device_.Filled(kSlots * kCtxWords * sizeof(int64_t), 0xAB);
    const PlaneBuffer input_ids = device_.Filled(kSlots * kMaxRows * sizeof(int64_t), 0xAB);
    const PlaneBuffer position_ids = device_.Filled(kSlots * kMaxRows * sizeof(int64_t), 0xAB);
    const PlaneBuffer committed = device_.Filled(kSlots * sizeof(int32_t), 0xAB);
    const PlaneBuffer past_pos = device_.Filled(kSlots * StagedPleRig::kPositions * sizeof(int64_t), 0xAB);
    const PlaneBuffer ple = device_.Filled(kSlots * kMaxRows * row_values_ * sizeof(uint16_t), 0xAB);
    const auto pointer = [&](const char* name, const PlaneBuffer& buffer) -> void* {
      return null_argument == name ? nullptr : buffer.data();
    };
    const int error = plane_.prep_batched(
        device_.stream(), null_argument == "params" ? nullptr : device_params_.data(), rows, batch,
        pointer("ctx_in", ctx_in), pointer("ctx_out", ctx_out), pointer("input_ids", input_ids),
        pointer("position_ids", position_ids), pointer("committed", committed), pointer("past_pos", past_pos),
        pointer("ple", ple), pointer("state", state));
    const auto untouched = [&](const PlaneBuffer& buffer, size_t bytes) {
      const auto values = device_.Download<uint8_t>(buffer, bytes);
      return std::all_of(values.begin(), values.end(), [](uint8_t value) { return value == 0xAB; });
    };
    const bool wrote = !untouched(ctx_out, ctx_out.size()) || !untouched(input_ids, input_ids.size()) ||
                       !untouched(position_ids, position_ids.size()) || !untouched(committed, committed.size()) ||
                       !untouched(past_pos, past_pos.size()) || !untouched(ple, ple.size());
    return {error, wrote};
  }

 private:
  // The GGUF blocks of the table, block k (of all, row by row) with an fp16 scale of its own: its mantissa 37k mod 1024 sets it
  // apart from every other block of every head and row, the exponents span 2^-11 to 2^-3 with one block in ten subnormal, and
  // every third scale is negative. The 16 low nibbles of an IQ4_NL block (values 0..15) and its 16 high nibbles (values 16..31)
  // each select all 16 values of the IQ4_NL table, in orders that differ from each other and from block to block. The int8
  // values of a Q8_0 block are 32 different numbers of both signs.
  void FillGgufBlocks() {
    const size_t blocks = head_dim_ / 32;
    for (size_t row = 0; row < kTableRows; ++row) {
      for (size_t block = 0; block < blocks; ++block) {
        const size_t k = row * blocks + block;
        uint8_t* bytes = table_.data() + row * head_bytes_ + block * block_bytes_;
        const unsigned exponent = k % 10 == 9 ? 0u : static_cast<unsigned>(4 + k % 10);
        const unsigned scale = (k % 3 == 1 ? 0x8000u : 0u) | (exponent << 10) | static_cast<unsigned>((37 * k) & 0x3FF);
        bytes[0] = static_cast<uint8_t>(scale & 0xFF);  // little-endian
        bytes[1] = static_cast<uint8_t>(scale >> 8);
        if (format_ == QWEN4_PLANE_PLE_FORMAT_IQ4_NL) {
          for (size_t j = 0; j < 16; ++j) {
            const size_t low = (7 * j + k) & 15;
            const size_t high = (5 * j + 3 * k + 1) & 15;
            bytes[2 + j] = static_cast<uint8_t>(low | (high << 4));
          }
        } else {
          for (size_t j = 0; j < 32; ++j) bytes[2 + j] = static_cast<uint8_t>(8 * j + 13 * k);
        }
      }
    }
  }

  // Value `component` of the head stored at `row` of the table, as bfloat16 bits: the host decoder of every format.
  uint16_t ExpectedValue(size_t row, size_t component) const {
    const uint8_t* head = table_.data() + row * head_bytes_;
    if (format_ == QWEN4_PLANE_PLE_FORMAT_LEGACY) {
      const uint8_t code = head[component];
      if (params_.scale < 0.0f) return Bf16Bits(static_cast<float>(static_cast<int8_t>(code)) * -params_.scale);
      return Bf16Bits(Fp8E4M3Value(code) * params_.scale);
    }
    const uint8_t* block = head + component / 32 * block_bytes_;
    const size_t index = component % 32;
    const float scale = HalfValue(static_cast<uint16_t>(block[0] | (block[1] << 8)));
    int value = 0;
    if (format_ == QWEN4_PLANE_PLE_FORMAT_IQ4_NL) {
      const uint8_t nibbles = block[2 + index % 16];
      value = kIq4NlValues[index < 16 ? (nibbles & 15) : (nibbles >> 4)];
    } else {
      value = static_cast<int8_t>(block[2 + index]);
    }
    return Bf16Bits(scale * static_cast<float>(value));
  }

  void Reset(const FoldState& state, const FoldContext& context) {
    for (const PlaneBuffer* output : {&input_ids_, &position_ids_, &contexts_, &ple_, &past_pos_, &committed_, &spare_committed_}) {
      device_.Fill(*output, 0xAB);
    }
    plane_.Check(plane_.memcpy_h2d(state_.data(), state.data(), sizeof(state), device_.stream()), "memcpy_h2d");
    plane_.Check(plane_.memcpy_h2d(context_in_.data(), context.data(), sizeof(context), device_.stream()), "memcpy_h2d");
  }

  int Prepare(const void* token, int pos_add, const void* context_in, void* context_out, void* input_ids, void* position_ids,
              void* committed, void* ple) {
    return plane_.prep(device_.stream(), device_params_.data(), token, state_.data() + sizeof(int64_t), pos_add, context_in,
                       context_out, input_ids, position_ids, committed, past_pos_.data(), ple, state_.data());
  }

  FoldPrepOutputs Read() {
    FoldPrepOutputs outputs;
    outputs.input_ids = device_.Download<int64_t>(input_ids_, kMaxRows);
    outputs.position_ids = device_.Download<int64_t>(position_ids_, kMaxRows);
    outputs.contexts = device_.Download<int64_t>(contexts_, 2 * kMaxRows);
    outputs.past_pos = device_.Download<int64_t>(past_pos_, StagedPleRig::kPositions);
    outputs.state = device_.Download<int64_t>(state_, StagedPleRig::kStateWords);
    outputs.ple = device_.Download<uint16_t>(ple_, kMaxRows * row_values_);
    outputs.committed = device_.Download<int32_t>(committed_, 1)[0];
    return outputs;
  }

  Qwen4Plane& plane_;
  KernelTestDevice& device_;
  const bool staged_;
  const Qwen4PlanePleFormat format_;
  const size_t head_dim_;
  const size_t block_bytes_;  // of a GGUF block
  const size_t head_bytes_;   // of a head of a row of the table
  const size_t row_values_;   // of a PLE row: kHeads * head_dim_
  std::vector<uint8_t> table_;
  Qwen4PleParams params_{};
  PlaneBuffer first_shard_, second_shard_, device_params_;
  PlaneBuffer state_, context_in_, input_ids_, position_ids_, contexts_, ple_, past_pos_, committed_, spare_committed_;
};

void ExpectSameFoldPrepOutputs(const FoldPrepOutputs& expected, const FoldPrepOutputs& actual, const std::string& what) {
  ExpectSameElements(expected.input_ids, actual.input_ids, what + ": input_ids");
  ExpectSameElements(expected.position_ids, actual.position_ids, what + ": position_ids");
  ExpectSameElements(expected.contexts, actual.contexts, what + ": the contexts");
  ExpectSameElements(expected.past_pos, actual.past_pos, what + ": past_pos");
  ExpectSameElements(expected.state, actual.state, what + ": the state");
  ExpectSameElements(expected.ple, actual.ple, what + ": the PLE rows");
  EXPECT_EQ(expected.committed, actual.committed) << what << ": the committed length";
}

// A fold step to prepare: the control words (word 0, 2 and 8..13 hold the tokens of the rows, word 1 the position of row 0, word
// 5 status bits; the other words are no tokens) and the two tokens before row 0, the older one first.
struct FoldScenario {
  const char* name;
  FoldState state;
  FoldContext context;
};

const std::vector<FoldScenario>& FoldScenarios() {
  constexpr int64_t kEos = HashedPleTable::kEos;
  static const std::vector<FoldScenario> scenarios = {
      {"ordinary", {{7, 5, 2, 701, 702, 0x10, 703, 704, 1, 6, 9, 4, 3, 10}}, {{11, 13}}},
      {"the context ends at the end of sequence", {{7, 5, 2, 701, 702, 0x10, 703, 704, 1, 6, 9, 4, 3, 10}}, {{5, kEos}}},
      {"drafts that are the end of sequence", {{7, 5, kEos, 701, 702, 0x10, 703, 704, 1, 6, kEos, 4, 3, kEos}}, {{11, 13}}},
      {"one token over and over", {{4, 3, 4, 701, 702, 0x10, 703, 704, 4, 4, 4, 4, 4, 4}}, {{4, 4}}},
      {"positions past the table", {{7, 14, 2, 701, 702, 0x10, 703, 704, 1, 6, 9, 4, 3, 10}}, {{11, 13}}},
      {"token ids of a large vocabulary",
       {{151643, 7, 248320, 701, 702, 0x10, 703, 704, 262143, 151935, 100000, 9, 3, 10}},
       {{150000, 152000}}},
      {"zeros", {{0, 0, 0, 701, 702, 0x10, 703, 704, 0, 0, 0, 0, 0, 0}}, {{0, 0}}},
  };
  return scenarios;
}

class Qwen4PlaneFoldPrepTest : public PlaneKernelFixture<::testing::Test> {
 protected:
  // The fused prep (k_prep_fold, or the per-row staging for a staged table) of 2 to 8 rows against the prep of the same rows one
  // call at a time and against the PLE rows, graph inputs and contexts that the host computes from the table: of FP8 codes for
  // a positive scale, of INT8 values for a negative one.
  void ExpectTheFusedPrepToMatchEveryRowSeparately(bool staged, float scale) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, scale, staged};
    ExpectTheFusedPrepToMatchEveryRowSeparately(table);
  }

  // The same for a table of GGUF blocks of `format`.
  void ExpectTheFusedPrepToMatchEveryRowSeparately(bool staged, Qwen4PlanePleFormat format) {
    if ((plane_->capabilities & GgufPleCapability(format)) == 0) GTEST_SKIP() << "the plane library has no such PLE format";
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, format, staged};
    ExpectTheFusedPrepToMatchEveryRowSeparately(table);
  }

  void ExpectTheFusedPrepToMatchEveryRowSeparately(HashedPleTable& table) {
    ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, 0ull);
    // The rows of the table have to depend on each of the three tokens, or a wrong context could go unnoticed.
    ASSERT_NE(table.ExpectedRow(7, 11, 13), table.ExpectedRow(8, 11, 13)) << "the token";
    ASSERT_NE(table.ExpectedRow(7, 11, 13), table.ExpectedRow(7, 12, 13)) << "the previous token";
    ASSERT_NE(table.ExpectedRow(7, 11, 13), table.ExpectedRow(7, 11, 14)) << "the token before the previous one";
    ASSERT_EQ(table.ExpectedRow(7, HashedPleTable::kEos, 13), table.ExpectedRow(7, HashedPleTable::kEos, 14))
        << "the positions behind an end of sequence are masked";
    for (const FoldScenario& scenario : FoldScenarios()) {
      for (int rows = 2; rows <= static_cast<int>(HashedPleTable::kMaxRows); ++rows) {
        const std::string what = table.Describe() + ", " + scenario.name + ", " + std::to_string(rows) + " rows";
        const FoldPrepOutputs expected = table.Expected(scenario.state, scenario.context, rows);
        const FoldPrepOutputs separate = table.PrepEveryRowSeparately(scenario.state, scenario.context, rows);
        const FoldPrepOutputs fused = table.PrepInOneCall(scenario.state, scenario.context, rows);
        ExpectSameFoldPrepOutputs(expected, separate, what + ", one row at a time against the host");
        ExpectSameFoldPrepOutputs(separate, fused, what + ", in one call against one row at a time");
        ExpectSameFoldPrepOutputs(expected, fused, what + ", in one call against the host");
      }
    }
  }
};

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnFp8DeviceTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/false, 0.3f);
}

// The rows of a tree, and of a chain, that prep_tree takes as arguments, against the prep of the same rows one call at a
// time, and what the call stores besides them.
TEST_F(Qwen4PlaneFoldPrepTest, ATreeStepOfArgumentsMatchesAPrepPerRow) {
  ASSERT_TRUE(plane_->prep_tree != nullptr && plane_->prep_tree_rows != nullptr)
      << "the plane library has no qwen4_plane_prep_tree or qwen4_plane_prep_tree_rows";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/false};
  struct Shape {
    std::vector<int32_t> parents, depths;
    bool chain;
  };
  const std::vector<Shape> shapes = {{{-1, 0, 0, 1, 2, 0, 5}, {0, 1, 1, 2, 2, 1, 2}, false},
                                     {{-1, 0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5, 6, 7}, true}};
  for (const FoldScenario& scenario : FoldScenarios()) {
    for (const auto& [parents, depths, chain] : shapes) {
      const std::string what = std::string{scenario.name} + (chain ? ", chain" : ", tree");
      SCOPED_TRACE(what);
      const FoldPrepOutputs separate =
          table.PrepEveryTreeRowSeparately(scenario.state, scenario.context, parents, depths);
      for (const bool from_device : {false, true}) {
        SCOPED_TRACE(from_device ? "rows on the device" : "rows by value");
        std::vector<int64_t> stored;
        FoldPrepOutputs fused = table.PrepTreeByValue(scenario.state, scenario.context, parents, depths, chain, stored,
                                                      /*expected_error=*/0, from_device);
        std::vector<int64_t> expected(separate.state.begin(), separate.state.end());  // with its error bit
        expected[3] = 1;
        expected[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 3;
        expected.insert(expected.end(), {-15, scenario.context[0], scenario.context[1], chain ? -9 : 5});
        for (size_t r = 0; r < HashedPleTable::kMaxRows; ++r)
          expected.push_back(chain || r >= parents.size() ? -9 : parents[r]);
        EXPECT_EQ(stored, expected);
        fused.state = separate.state;  // the control words of this call are the ones above
        ExpectSameFoldPrepOutputs(separate, fused, what);
      }
    }
  }
}

TEST_F(Qwen4PlaneFoldPrepTest, ATreeStepOfArgumentsRefusesMalformedTreesAndStagedTables) {
  ASSERT_TRUE(plane_->prep_tree != nullptr) << "the plane library has no qwen4_plane_prep_tree";
  KernelTestDevice device{*plane_};
  const FoldScenario& scenario = FoldScenarios().front();
  for (const bool staged : {false, true}) {
    HashedPleTable table{*plane_, device, 0.3f, staged};
    const std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> trees = {
        {{0, 0}, {0, 1}}, {{-1, 2, 0}, {0, 2, 1}}, {{-1, -1}, {0, 1}}, {{-1, 0, 1}, {0, 1, 3}}, {{-1}, {1}}, {{}, {}}};
    std::vector<int64_t> stored;
    for (const auto& [parents, depths] : trees) {
      table.PrepTreeByValue(scenario.state, scenario.context, parents, depths, false, stored,
                            /*expected_error=*/1 /*cudaErrorInvalidValue*/);
      EXPECT_EQ(stored[3], scenario.state[3]);
    }
    if (staged)
      table.PrepTreeByValue(scenario.state, scenario.context, {-1, 0}, {0, 1}, false, stored,
                            /*expected_error=*/801 /*cudaErrorNotSupported*/);
  }
}

// A tree that the drafter left in device memory has to be prepared like the same rows passed as arguments: whole, cut to its
// best nodes by a row cost (the rows after it are padding outside of the active rows), and with a parent behind its node,
// which leaves the root alone.
TEST_F(Qwen4PlaneFoldPrepTest, ADraftedTreeIsPreparedLikeTheSameRowsOfArguments) {
  ASSERT_TRUE(plane_->prep_drafted_tree != nullptr) << "the plane library has no qwen4_plane_prep_drafted_tree";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/false};
  constexpr int kRows = 8;
  struct Case {
    const char* name;
    float row_cost;
    int min_nodes, kept;
    bool malformed;
  };
  // Path probabilities .8 .6 .3 .2 .1 .02 .01: with a cost of 0.2 per row the best rate (1 + sum) / (1 + 0.2 n) has 2 nodes.
  const std::vector<float> log_probs = {-0.2231f, -0.5108f, -1.204f, -1.609f, -2.303f, -3.912f, -4.605f};
  for (const FoldScenario& scenario : FoldScenarios()) {
    for (const Case& c : {Case{"whole", 0.0f, 0, 7, false}, Case{"trimmed", 0.2f, 0, 2, false}, Case{"floor", 0.2f, 4, 4, false},
                          Case{"malformed", 0.0f, 0, 0, true}}) {
      SCOPED_TRACE(std::string{scenario.name} + ", " + c.name);
      HashedPleTable::DraftedTree tree;
      tree.parents = {0, 0, 1, 2, 0, 5, 3};
      if (c.malformed) tree.parents[4] = 6;
      for (size_t r = 1; r < kRows; ++r)
        tree.tokens.push_back(static_cast<int32_t>(scenario.state[StagedPleRig::kFoldTokenWords[r]]));
      tree.log_probs = log_probs;
      tree.min_nodes = c.min_nodes;
      tree.row_cost = c.row_cost;
      tree.verify_rows = kRows;

      FoldState rows = scenario.state;
      std::vector<int32_t> parents{-1}, depths{0};
      for (int r = 1; r < kRows; ++r) {
        const bool kept = r <= c.kept;
        parents.push_back(kept ? tree.parents[static_cast<size_t>(r) - 1] : 0);
        depths.push_back(kept ? depths[static_cast<size_t>(parents.back())] + 1 : 1);
        if (!kept) rows[StagedPleRig::kFoldTokenWords[r]] = scenario.state[StagedPleRig::kFoldTokenWords[0]];
      }
      std::vector<int64_t> stored, expected;
      const FoldPrepOutputs by_value = table.PrepTreeByValue(rows, scenario.context, parents, depths, false, expected);
      FoldPrepOutputs drafted = table.PrepDraftedTree(scenario.state, scenario.context, tree, stored);
      expected[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = c.row_cost > 0.0f ? c.kept + 1 : 0;
      for (size_t r = 1; r < kRows; ++r)  // the token words of the scenario, which no call writes
        expected[StagedPleRig::kFoldTokenWords[r]] = scenario.state[StagedPleRig::kFoldTokenWords[r]];
      EXPECT_EQ(stored, expected);
      drafted.state = by_value.state;
      ExpectSameFoldPrepOutputs(by_value, drafted, c.name);

      std::vector<int32_t> result{c.malformed ? -1 : c.kept};
      for (size_t r = 0; r < kRows; ++r) result.push_back(static_cast<int32_t>(rows[StagedPleRig::kFoldTokenWords[r]]));
      result.insert(result.end(), parents.begin(), parents.end());
      EXPECT_EQ(tree.result, result);
      EXPECT_EQ(tree.rows.nodes, c.malformed ? 0 : c.kept);
      EXPECT_EQ(tree.rows.active_rows, expected[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD]);
      EXPECT_EQ(std::vector<int32_t>(tree.rows.parents, tree.rows.parents + kRows), parents);
      EXPECT_EQ(std::vector<int32_t>(tree.rows.depths, tree.rows.depths + kRows), depths);
    }
  }
  HashedPleTable staged{*plane_, device, 0.3f, /*staged=*/true};
  HashedPleTable::DraftedTree tree{{1}, {0}, {0.0f}, 0, 0.0f, 2, {}};
  std::vector<int64_t> stored;
  staged.PrepDraftedTree(FoldScenarios().front().state, FoldScenarios().front().context, tree, stored,
                         /*expected_error=*/801 /*cudaErrorNotSupported*/);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnFp8StagedTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/true, 0.3f);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnInt8DeviceTable) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/false, -0.0123f);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnInt8StagedTable) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/true, -0.0123f);
}

// The scales -8 and -20 are INT8 scales to the plane like any other negative one: it decodes the tables of the legacy format that
// have them as INT8 rows of head_dim bytes.
TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForInt8TablesAtTheScalesMinus8AndMinus20) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  for (const float scale : {-8.0f, -20.0f}) {
    SCOPED_TRACE("scale " + std::to_string(scale));
    ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/false, scale);
    ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/true, scale);
  }
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnIq4NlDeviceTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAnIq4NlStagedTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAQ8_0DeviceTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepMatchesEveryRowSeparatelyForAQ8_0StagedTable) {
  ExpectTheFusedPrepToMatchEveryRowSeparately(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlaneFoldPrepTest, AsyncFoldPrepMatchesSyncPrepForStagedQ8_0IncludingZeroedInactiveRows) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) == 0) GTEST_SKIP() << "the plane library has no Q8_0 PLE";
  ASSERT_NE(plane_->prep_fold_async, nullptr);
  ASSERT_NE(plane_->finish_fold_async, nullptr);

  struct AsyncJobGuard {
    Qwen4PlaneFinishFoldAsyncFn finish{};
    void* job{};
    int Finish() {
      if (!job) return 0;
      void* handle = job;
      job = nullptr;
      return finish(handle);
    }
    ~AsyncJobGuard() { static_cast<void>(Finish()); }
  };

  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true};
  std::vector<uint16_t> mapped_ple;

  for (const FoldScenario& scenario : FoldScenarios()) {
    for (int rows : {2, 4, 8}) {
      const std::string what = std::string(scenario.name) + ", " + std::to_string(rows) + " rows";
      const FoldPrepOutputs sync = table.PrepInOneCall(scenario.state, scenario.context, rows);
      uint32_t ready = 99;
      AsyncJobGuard guard{plane_->finish_fold_async, nullptr};
      ASSERT_EQ(table.StartFoldAsync(scenario.state, scenario.context, rows, mapped_ple, &ready, &guard.job), 0)
          << what;
      ASSERT_NE(guard.job, nullptr) << what;
      ASSERT_EQ(guard.Finish(), 0) << what;
      EXPECT_EQ(ready, 1u) << what;
      ExpectSameFoldPrepOutputs(sync, table.ReadAsyncOutputs(mapped_ple), what + " (async vs sync)");
    }
  }

  // Active row cap smaller than the fold row count: active rows match sync prep, and inactive rows are zeroed in both.
  FoldState capped = FoldScenarios().front().state;
  const FoldContext context = FoldScenarios().front().context;
  capped[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 3;
  const FoldPrepOutputs sync_capped = table.PrepInOneCall(capped, context, 8);
  uint32_t ready = 99;
  AsyncJobGuard guard{plane_->finish_fold_async, nullptr};
  ASSERT_EQ(table.StartFoldAsync(capped, context, 8, mapped_ple, &ready, &guard.job), 0);
  ASSERT_NE(guard.job, nullptr);
  ASSERT_EQ(guard.Finish(), 0);
  EXPECT_EQ(ready, 1u);
  const FoldPrepOutputs async_capped = table.ReadAsyncOutputs(mapped_ple);
  ExpectSameFoldPrepOutputs(sync_capped, async_capped, "capped active rows (async vs sync)");
  const size_t row_values = table.row_values();
  bool any_active_nonzero = false;
  for (size_t i = 0; i < 3 * row_values; ++i) {
    if (async_capped.ple[i] != 0) any_active_nonzero = true;
  }
  EXPECT_TRUE(any_active_nonzero);
  for (size_t r = 3; r < 8; ++r) {
    for (size_t c = 0; c < row_values; ++c) {
      EXPECT_EQ(async_capped.ple[r * row_values + c], 0u) << "row " << r << " col " << c;
      EXPECT_EQ(sync_capped.ple[r * row_values + c], 0u) << "row " << r << " col " << c;
    }
  }
}

TEST_F(Qwen4PlaneFoldPrepTest, AsyncFoldPrepRejectsUnsupportedFormatsAndInvalidArguments) {
  ASSERT_NE(plane_->prep_fold_async, nullptr);
  ASSERT_NE(plane_->finish_fold_async, nullptr);
  EXPECT_EQ(plane_->finish_fold_async(nullptr), 0);

  constexpr int kCudaErrorNotSupported = 801;
  KernelTestDevice device{*plane_};
  const FoldScenario& scenario = FoldScenarios().front();
  std::vector<uint16_t> mapped_ple;

  // Staged FP8, INT8, and IQ4_NL tables are rejected as unsupported; job stays null.
  {
    HashedPleTable fp8{*plane_, device, 0.3f, /*staged=*/true};
    uint32_t ready = 7;
    void* job = reinterpret_cast<void*>(0x1);
    EXPECT_EQ(fp8.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &job),
              kCudaErrorNotSupported);
    EXPECT_EQ(job, nullptr);
    EXPECT_EQ(ready, 7u);
  }
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) != 0) {
    HashedPleTable int8{*plane_, device, -0.0123f, /*staged=*/true};
    uint32_t ready = 7;
    void* job = reinterpret_cast<void*>(0x1);
    EXPECT_EQ(int8.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &job),
              kCudaErrorNotSupported);
    EXPECT_EQ(job, nullptr);
  }
  if ((plane_->capabilities & QWEN4_PLANE_CAP_IQ4_NL_PLE) != 0) {
    HashedPleTable iq4{*plane_, device, QWEN4_PLANE_PLE_FORMAT_IQ4_NL, /*staged=*/true};
    uint32_t ready = 7;
    void* job = reinterpret_cast<void*>(0x1);
    EXPECT_EQ(iq4.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &job),
              kCudaErrorNotSupported);
    EXPECT_EQ(job, nullptr);
  }
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) != 0) {
    // Resident (non-staged) Q8_0 table is invalid for the staged async fold entry.
    HashedPleTable resident{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/false};
    uint32_t ready = 7;
    void* job = reinterpret_cast<void*>(0x1);
    EXPECT_EQ(resident.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &job),
              kCudaErrorInvalidValue);
    EXPECT_EQ(job, nullptr);

    // Invalid row counts and null pointers are refused with cudaErrorInvalidValue.
    HashedPleTable staged{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true};
    for (int bad_rows : {0, 1, 9}) {
      job = reinterpret_cast<void*>(0x1);
      EXPECT_EQ(staged.StartFoldAsync(scenario.state, scenario.context, bad_rows, mapped_ple, &ready, &job),
                kCudaErrorInvalidValue)
          << "rows=" << bad_rows;
      EXPECT_EQ(job, nullptr);
    }
    EXPECT_EQ(plane_->prep_fold_async(nullptr, staged.device_params(), 4, staged.context_in(), staged.contexts(),
                                      staged.input_ids(), staged.position_ids(), staged.committed(), staged.past_pos(),
                                      staged.state(), mapped_ple.data(), &ready, &job),
              kCudaErrorInvalidValue);
    EXPECT_EQ(plane_->prep_fold_async(device.stream(), staged.device_params(), 4, staged.context_in(), staged.contexts(),
                                      staged.input_ids(), staged.position_ids(), staged.committed(), staged.past_pos(),
                                      staged.state(), mapped_ple.data(), nullptr, &job),
              kCudaErrorInvalidValue);
    EXPECT_EQ(plane_->prep_fold_async(device.stream(), staged.device_params(), 4, staged.context_in(), staged.contexts(),
                                      staged.input_ids(), staged.position_ids(), staged.committed(), staged.past_pos(),
                                      staged.state(), mapped_ple.data(), &ready, nullptr),
              kCudaErrorInvalidValue);
  }
}

TEST_F(Qwen4PlaneFoldPrepTest, AsyncFoldPrepFailurePathsReleaseReadyAndReportError) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) == 0) GTEST_SKIP() << "the plane library has no Q8_0 PLE";
  ASSERT_NE(plane_->prep_fold_async, nullptr);
  ASSERT_NE(plane_->finish_fold_async, nullptr);
  PlaneModuleReference module{GetBuiltPlaneLibraryPath()};
  if (!module.HasHooks()) GTEST_SKIP() << "the plane library has no test hooks";
  struct DisarmOnExit {
    const PlaneModuleReference& mod;
    ~DisarmOnExit() { mod.Disarm(); }
  } disarm{module};

  struct AsyncJobGuard {
    Qwen4PlaneFinishFoldAsyncFn finish{};
    void* job{};
    int Finish() {
      if (!job) return 0;
      void* handle = job;
      job = nullptr;
      return finish(handle);
    }
    ~AsyncJobGuard() { static_cast<void>(Finish()); }
  };

  constexpr int kCudaErrorOperatingSystem = 304;
  KernelTestDevice device{*plane_};
  const FoldScenario& scenario = FoldScenarios().front();
  std::vector<uint16_t> mapped_ple;

  // Worker spawn failure (with no persistent async worker running yet) restores ready to 1 (so any target gate is
  // released) and returns cudaErrorOperatingSystem.
  {
    plane_->release_ple_workspace();
    HashedPleTable fresh{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true};
    module.Arm(QWEN4_PLANE_FAULT_THREAD_START, 0, kCudaErrorMemoryAllocation);
    uint32_t ready = 99;
    AsyncJobGuard guard{plane_->finish_fold_async, reinterpret_cast<void*>(0x1)};
    EXPECT_EQ(fresh.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &guard.job),
              kCudaErrorOperatingSystem);
    EXPECT_EQ(guard.job, nullptr);
    EXPECT_EQ(ready, 1u);
  }

  HashedPleTable table{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true};

  // Prime the workspace once so descriptors and buffers are bound.
  {
    uint32_t ready = 0;
    AsyncJobGuard guard{plane_->finish_fold_async, nullptr};
    ASSERT_EQ(table.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &guard.job), 0);
    ASSERT_NE(guard.job, nullptr);
    ASSERT_EQ(guard.Finish(), 0);
    EXPECT_EQ(ready, 1u);
  }

  // Pre-launch copy failure returns the injected error and leaves job null.
  {
    module.Arm(QWEN4_PLANE_FAULT_COPY, 0, kCudaErrorMemoryAllocation);
    uint32_t ready = 5;
    AsyncJobGuard guard{plane_->finish_fold_async, reinterpret_cast<void*>(0x1)};
    EXPECT_EQ(table.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &guard.job),
              kCudaErrorMemoryAllocation);
    EXPECT_EQ(guard.job, nullptr);
    EXPECT_EQ(ready, 5u);
  }

  // Worker-body failure still releases ready to 1 before finish_fold_async returns the error.
  {
    module.Arm(QWEN4_PLANE_FAULT_GATHER_SCRATCH, 0, kCudaErrorMemoryAllocation);
    uint32_t ready = 99;
    AsyncJobGuard guard{plane_->finish_fold_async, nullptr};
    ASSERT_EQ(table.StartFoldAsync(scenario.state, scenario.context, 4, mapped_ple, &ready, &guard.job), 0);
    ASSERT_NE(guard.job, nullptr);
    EXPECT_EQ(guard.Finish(), kCudaErrorMemoryAllocation);
    EXPECT_EQ(ready, 1u);
  }

  // Tearing down another workspace concurrently while an async fold job runs must complete without deadlock.
  {
    auto other = std::make_unique<HashedPleTable>(*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true);
    static_cast<void>(other->PrepInOneCall(scenario.state, scenario.context, 4));
    uint32_t ready = 99;
    AsyncJobGuard guard{plane_->finish_fold_async, nullptr};
    ASSERT_EQ(table.StartFoldAsync(scenario.state, scenario.context, 8, mapped_ple, &ready, &guard.job), 0);
    ASSERT_NE(guard.job, nullptr);
    other.reset();  // invokes unset_ple_host_params + cudaDeviceSynchronize() on the other workspace
    EXPECT_EQ(guard.Finish(), 0);
    EXPECT_EQ(ready, 1u);
  }
}

// ple_rows against the host decoder: the kernel of a device table and, for a staged table, the gather of fewer than 32 tokens
// on the calling thread and of 32 or more by the worker threads, and the same tokens again, whose rows the n-gram cache holds.
class Qwen4PlanePleRowsTest : public PlaneKernelFixture<::testing::Test> {
 protected:
  void ExpectEveryRowToMatchTheHost(HashedPleTable& table) {
    WordStream words{2913};
    std::vector<int64_t> tokens(40);
    for (int64_t& token : tokens) token = static_cast<int64_t>(words.Next() % 262144);
    tokens[5] = HashedPleTable::kEos;  // the row after an end of sequence masks the token in front of it
    tokens[33] = HashedPleTable::kEos;
    const FoldContext context{{11, 13}};
    for (const size_t count : {size_t{1}, size_t{2}, size_t{7}, size_t{31}, size_t{32}, tokens.size()}) {
      const std::vector<int64_t> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(count));
      const PleRowsOutputs expected = table.ExpectedPleRows(prefix, context);
      for (const char* pass : {"first call", "second call"}) {
        const std::string what = table.Describe() + ", " + std::to_string(count) + " tokens, " + pass;
        const PleRowsOutputs gathered = table.PleRows(prefix, context);
        ExpectSameElements(expected.ple, gathered.ple, what + ": the PLE rows");
        ExpectSameElements(expected.context, gathered.context, what + ": the context out");
      }
    }
  }

  void ExpectEveryRowToMatchTheHost(bool staged, Qwen4PlanePleFormat format) {
    if ((plane_->capabilities & GgufPleCapability(format)) == 0) GTEST_SKIP() << "the plane library has no such PLE format";
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, format, staged};
    ExpectEveryRowToMatchTheHost(table);
  }
};

TEST_F(Qwen4PlanePleRowsTest, EveryRowOfAnIq4NlDeviceTableMatchesTheHostDecoder) {
  ExpectEveryRowToMatchTheHost(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlanePleRowsTest, EveryRowOfAnIq4NlStagedTableMatchesTheHostDecoder) {
  ExpectEveryRowToMatchTheHost(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlanePleRowsTest, EveryRowOfAQ8_0DeviceTableMatchesTheHostDecoder) {
  ExpectEveryRowToMatchTheHost(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlanePleRowsTest, EveryRowOfAQ8_0StagedTableMatchesTheHostDecoder) {
  ExpectEveryRowToMatchTheHost(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlanePleRowsTest, EveryRowOfAnInt8TableAtTheScalesMinus8AndMinus20MatchesTheHostDecoder) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  for (const float scale : {-8.0f, -20.0f}) {
    for (const bool staged : {false, true}) {
      SCOPED_TRACE("scale " + std::to_string(scale));
      KernelTestDevice device{*plane_};
      HashedPleTable table{*plane_, device, scale, staged};
      ExpectEveryRowToMatchTheHost(table);
    }
  }
}

// The n-gram cache of the host gather holds the rows of the widest table there can be: 16 heads of 192 values in GGUF Q8_0 are
// 3,072 values in 3,264 bytes, more than the 3,072 bytes that a row of as many FP8 codes takes. The table is changed after its
// rows were gathered. A row that the next gather returns as it was comes from the cache; one that it returns changed was read
// from the table again, as every such row was while a slot of the cache could not hold it. Fewer than 32 tokens are gathered on
// the calling thread and 32 or more by the worker threads, which check the size of a row on their own.
TEST_F(Qwen4PlanePleRowsTest, TheNgramCacheHoldsRowsOfTheWidestQ8_0Table) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) == 0) GTEST_SKIP() << "the plane library has no Q8_0 PLE";
  constexpr int kHeads = 16;
  constexpr int kHeadDim = 192;
  constexpr size_t kBlockBytes = 34;
  constexpr size_t kHeadBytes = kHeadDim / 32 * kBlockBytes;
  constexpr size_t kRowValues = kHeads * kHeadDim;
  constexpr size_t kRowsPerHead = 8;
  static_assert(kRowValues == 3072 && kHeads * kHeadBytes == 3264, "the widest row of a table, in the widest encoding");

  // Two rows that hash to one slot would evict each other, which a cache of fewer slots makes likelier.
  Generators::test::ScopedEnvironmentVariable slots{"ORT_QWEN4_PLE_CACHE_SLOTS", "65536"};

  for (const size_t count : {size_t{3}, size_t{33}}) {
    SCOPED_TRACE(std::to_string(count) + " tokens");
    // Every block has a scale of its own, and the sign of a scale is what the table is changed by below.
    std::vector<uint8_t> table(kHeads * kRowsPerHead * kHeadBytes);
    for (size_t block = 0; block < table.size() / kBlockBytes; ++block) {
      uint8_t* bytes = table.data() + block * kBlockBytes;
      const unsigned scale = (4u + block % 8u) << 10 | static_cast<unsigned>((37 * block) & 0x3FF);
      bytes[0] = static_cast<uint8_t>(scale & 0xFF);
      bytes[1] = static_cast<uint8_t>(scale >> 8);
      for (size_t j = 0; j < 32; ++j) bytes[2 + j] = static_cast<uint8_t>(8 * j + 13 * block);
    }

    Qwen4PleParams params{};
    params.n_heads = kHeads;
    params.head_dim = kHeadDim;
    params.heads_per_ngram = kHeads / 2;
    params.n_shards = 1;
    params.mult[0] = static_cast<long long>(0x9E3779B97F4A7C15ull);
    params.mult[1] = static_cast<long long>(0xC2B2AE3D27D4EB4Full);
    params.mult[2] = static_cast<long long>(0x165667B19E3779F9ull);
    for (int head = 0; head < kHeads; ++head) {
      params.vocab[head] = static_cast<long long>(kRowsPerHead);
      params.offset[head] = static_cast<long long>(head * kRowsPerHead);
    }
    params.shard_end[0] = static_cast<long long>(kHeads * kRowsPerHead);
    params.shard_ptr[0] = table.data();
    params.scale = 1.0f;
    params.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0) | QWEN4_PLANE_PLE_STAGED;
    params.eos = 1 << 30;
    params.capacity = 16;

    KernelTestDevice device{*plane_};
    const PlaneBuffer device_params = device.UploadBytes(&params, sizeof(params));
    plane_->set_ple_host_params(&params);
    struct Registration {
      Qwen4Plane& plane;
      Qwen4PleParams& params;
      ~Registration() { plane.unset_ple_host_params(&params); }
    } registration{*plane_, params};

    WordStream words{2913};
    std::vector<int64_t> tokens(count);
    for (int64_t& token : tokens) token = static_cast<int64_t>(words.Next() % 262144);
    const FoldContext context{{11, 13}};
    const FoldContext changed_context{{17, 13}};
    const auto gather = [&](const FoldContext& context_in_tokens) {
      const PlaneBuffer tokens_in = device.Upload(tokens);
      const PlaneBuffer context_in = device.UploadBytes(context_in_tokens.data(), sizeof(context_in_tokens));
      const PlaneBuffer context_out = device.Filled(sizeof(context), 0xAB);
      const PlaneBuffer ple = device.Filled(count * kRowValues * sizeof(uint16_t), 0xAB);
      EXPECT_EQ(plane_->ple_rows(device.stream(), device_params.data(), tokens_in.data(), static_cast<int>(count),
                                 context_in.data(), context_out.data(), ple.data()),
                0);
      return device.Download<uint16_t>(ple, count * kRowValues);
    };

    const std::vector<uint16_t> first = gather(context);
    for (size_t block = 0; block < table.size() / kBlockBytes; ++block) table[block * kBlockBytes + 1] ^= 0x80;
    ExpectSameElements(first, gather(context), "the rows of the second gather, after the table was changed");

    // Changing only the older context token must miss on the first row's trigram heads but reuse its bigram heads.
    const std::vector<uint16_t> partially_cached = gather(changed_context);

    // Registering the table again empties the cache: the rows are read from the changed table, and each of them differs.
    plane_->unset_ple_host_params(&params);
    plane_->set_ple_host_params(&params);
    const std::vector<uint16_t> changed = gather(context);
    const std::vector<uint16_t> uncached = gather(changed_context);
    constexpr size_t kBigramValues = kHeads / 2 * kHeadDim;
    std::vector<uint16_t> expected = first;
    std::copy(uncached.begin() + kBigramValues, uncached.begin() + kRowValues, expected.begin() + kBigramValues);
    ExpectSameElements(expected, partially_cached, "only the first row's trigram heads should be read again");
    size_t same = 0;
    for (size_t i = 0; i < first.size(); ++i) same += first[i] == changed[i] ? 1 : 0;
    EXPECT_EQ(same, 0u) << same << " of " << first.size() << " values did not change with the table";
  }
}

TEST_F(Qwen4PlanePleRowsTest, PrepFoldAsyncMatchesSyncPrepAcrossRepeatedAndConcurrentSteps) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) == 0 || !plane_->prep_fold_async || !plane_->finish_fold_async) {
    GTEST_SKIP() << "the plane library lacks Q8_0 async fold prep";
  }
  constexpr int kHeads = 8;
  constexpr int kHeadDim = 64;
  constexpr size_t kBlockBytes = 34;
  constexpr size_t kHeadBytes = kHeadDim / 32 * kBlockBytes;
  constexpr size_t kRowValues = kHeads * kHeadDim;
  constexpr size_t kRowsPerHead = 16;
  constexpr int kFoldRows = 8;

  std::vector<uint8_t> table(kHeads * kRowsPerHead * kHeadBytes);
  for (size_t block = 0; block < table.size() / kBlockBytes; ++block) {
    uint8_t* bytes = table.data() + block * kBlockBytes;
    const unsigned scale = (5u + block % 6u) << 10 | static_cast<unsigned>((29 * block) & 0x3FF);
    bytes[0] = static_cast<uint8_t>(scale & 0xFF);
    bytes[1] = static_cast<uint8_t>(scale >> 8);
    for (size_t j = 0; j < 32; ++j) bytes[2 + j] = static_cast<uint8_t>(static_cast<int8_t>((7 * j + 11 * block) - 128));
  }

  Qwen4PleParams params{};
  params.n_heads = kHeads;
  params.head_dim = kHeadDim;
  params.heads_per_ngram = kHeads / 2;
  params.n_shards = 1;
  params.mult[0] = static_cast<long long>(0x9E3779B97F4A7C15ull);
  params.mult[1] = static_cast<long long>(0xC2B2AE3D27D4EB4Full);
  params.mult[2] = static_cast<long long>(0x165667B19E3779F9ull);
  for (int head = 0; head < kHeads; ++head) {
    params.vocab[head] = static_cast<long long>(kRowsPerHead);
    params.offset[head] = static_cast<long long>(head * kRowsPerHead);
  }
  params.shard_end[0] = static_cast<long long>(kHeads * kRowsPerHead);
  params.shard_ptr[0] = table.data();
  params.scale = 1.0f;
  params.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0) | QWEN4_PLANE_PLE_STAGED;
  params.eos = 1 << 30;
  params.capacity = 64;

  KernelTestDevice device{*plane_};
  const PlaneBuffer device_params = device.UploadBytes(&params, sizeof(params));
  plane_->set_ple_host_params(&params);
  struct Registration {
    Qwen4Plane& plane;
    Qwen4PleParams& params;
    ~Registration() { plane.unset_ple_host_params(&params); }
  } registration{*plane_, params};

  // Also verify that an ORT_QWEN4_PLE_GATHER_SPAN override produces identical prefill rows.
  {
    std::vector<int64_t> toks(65);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>((i * 19 + 3) % 1024);
    const FoldContext ctx{{5, 9}};
    auto run_span = [&](const char* span_val) {
      // Registering the table reads the span and clears the n-gram cache, so both spans exercise the table misses.
      Generators::test::ScopedEnvironmentVariable span_env{"ORT_QWEN4_PLE_GATHER_SPAN", span_val};
      plane_->set_ple_host_params(&params);
      const PlaneBuffer d_toks = device.Upload(toks);
      const PlaneBuffer d_ctx_in = device.UploadBytes(ctx.data(), sizeof(ctx));
      const PlaneBuffer d_ctx_out = device.Filled(sizeof(ctx), 0xAB);
      const PlaneBuffer d_ple = device.Filled(toks.size() * kRowValues * sizeof(uint16_t), 0xAB);
      EXPECT_EQ(plane_->ple_rows(device.stream(), device_params.data(), d_toks.data(), static_cast<int>(toks.size()),
                                 d_ctx_in.data(), d_ctx_out.data(), d_ple.data()),
                0);
      return device.Download<uint16_t>(d_ple, toks.size() * kRowValues);
    };
    ExpectSameElements(run_span("16"), run_span("128"), "gather span override");
  }

  std::array<int64_t, QWEN4_PLANE_CTL_WORDS_PER_SLOT> ctl1{};
  ctl1[0] = 3;
  ctl1[1] = 10;
  ctl1[2] = 7;
  for (int i = 0; i < 6; ++i) ctl1[8 + i] = 11 + i;
  std::array<int64_t, QWEN4_PLANE_CTL_WORDS_PER_SLOT> ctl2 = ctl1;
  ctl2[0] = 5;
  ctl2[1] = 20;
  const FoldContext ctx_in{{2, 4}};

  auto run_sync = [&](const auto& ctl) {
    const PlaneBuffer d_ctl = device.UploadBytes(ctl.data(), sizeof(ctl));
    const PlaneBuffer d_ctx_in = device.UploadBytes(ctx_in.data(), sizeof(ctx_in));
    const PlaneBuffer d_ctx_out = device.Filled(2 * kFoldRows * sizeof(int64_t), 0xAB);
    const PlaneBuffer d_ids = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
    const PlaneBuffer d_pos = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
    const PlaneBuffer d_com = device.Filled(sizeof(int), 0xAB);
    const PlaneBuffer d_past = device.Filled(64 * sizeof(int64_t), 0xAB);
    const PlaneBuffer d_ple = device.Filled(kFoldRows * kRowValues * sizeof(uint16_t), 0xAB);
    EXPECT_EQ(plane_->prep(device.stream(), device_params.data(), d_ctl.data(), d_ctl.data() + sizeof(int64_t),
                           -kFoldRows, d_ctx_in.data(), d_ctx_out.data(), d_ids.data(), d_pos.data(),
                           d_com.data(), d_past.data(), d_ple.data(), d_ctl.data()),
              0);
    return device.Download<uint16_t>(d_ple, kFoldRows * kRowValues);
  };

  const PlaneBuffer d_ctx_in = device.UploadBytes(ctx_in.data(), sizeof(ctx_in));
  const PlaneBuffer d_ctl1 = device.UploadBytes(ctl1.data(), sizeof(ctl1));
  const PlaneBuffer d_ctl2 = device.UploadBytes(ctl2.data(), sizeof(ctl2));
  const PlaneBuffer d_ctx_out1 = device.Filled(2 * kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_ctx_out2 = device.Filled(2 * kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_ids1 = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_ids2 = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_pos1 = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_pos2 = device.Filled(kFoldRows * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_com1 = device.Filled(sizeof(int), 0xAB);
  const PlaneBuffer d_com2 = device.Filled(sizeof(int), 0xAB);
  const PlaneBuffer d_past1 = device.Filled(64 * sizeof(int64_t), 0xAB);
  const PlaneBuffer d_past2 = device.Filled(64 * sizeof(int64_t), 0xAB);

  std::vector<uint16_t> mapped_ple1(kFoldRows * kRowValues, 0xFFFFu);
  std::vector<uint16_t> mapped_ple2(kFoldRows * kRowValues, 0xEEEEu);
  uint32_t ready1 = 0;
  uint32_t ready2 = 0;
  struct AsyncJobGuard {
    Qwen4Plane& plane;
    void* handle{nullptr};
    int Finish() {
      void* h = std::exchange(handle, nullptr);
      return h ? plane.finish_fold_async(h) : 0;
    }
    ~AsyncJobGuard() {
      if (handle) static_cast<void>(plane.finish_fold_async(handle));
    }
  };
  AsyncJobGuard job1{*plane_};
  AsyncJobGuard job2{*plane_};

  // Submit two async fold jobs back-to-back before finishing either, exercising per-job completion state.
  ASSERT_EQ(plane_->prep_fold_async(device.stream(), device_params.data(), kFoldRows, d_ctx_in.data(),
                                    d_ctx_out1.data(), d_ids1.data(), d_pos1.data(), d_com1.data(),
                                    d_past1.data(), d_ctl1.data(), mapped_ple1.data(), &ready1, &job1.handle),
            0);
  ASSERT_NE(job1.handle, nullptr);
  ASSERT_EQ(plane_->prep_fold_async(device.stream(), device_params.data(), kFoldRows, d_ctx_in.data(),
                                    d_ctx_out2.data(), d_ids2.data(), d_pos2.data(), d_com2.data(),
                                    d_past2.data(), d_ctl2.data(), mapped_ple2.data(), &ready2, &job2.handle),
            0);
  ASSERT_NE(job2.handle, nullptr);

  EXPECT_EQ(job1.Finish(), 0);
  EXPECT_EQ(job2.Finish(), 0);
  EXPECT_EQ(ready1, 1u);
  EXPECT_EQ(ready2, 1u);
  ExpectSameElements(run_sync(ctl1), mapped_ple1, "async fold job 1 vs sync prep");
  ExpectSameElements(run_sync(ctl2), mapped_ple2, "async fold job 2 vs sync prep");
}

// The prep of one row skips the committed length when it is given no place for it, and so does the prep of a whole step.
TEST_F(Qwen4PlaneFoldPrepTest, FusedPrepWithoutACommittedLengthWritesEverythingElse) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, 0ull);
  const FoldScenario& scenario = FoldScenarios().front();
  for (bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    for (int rows : {2, 5, 8}) {
      ExpectSameFoldPrepOutputs(table.Expected(scenario.state, scenario.context, rows, /*with_committed=*/false),
                                table.PrepInOneCall(scenario.state, scenario.context, rows, /*with_committed=*/false),
                                std::string{staged ? "staged table, " : "device table, "} + std::to_string(rows) + " rows");
    }
  }
}

// The slots of a batch to prepare: slot b takes the scenario b + `shift`, and its tokens, position and context are told apart
// from those of the other slots by an offset of b (an end of sequence token stays one), so that a slot that reads the words,
// the context or the output rows of another one is noticed. No slot is muted.
struct BatchedFoldSlots {
  std::vector<FoldState> states;
  std::vector<FoldContext> contexts;
};

BatchedFoldSlots MakeBatchedFoldSlots(size_t batch, size_t shift) {
  constexpr int64_t kEos = HashedPleTable::kEos;
  const std::vector<FoldScenario>& scenarios = FoldScenarios();
  BatchedFoldSlots slots;
  for (size_t b = 0; b < batch; ++b) {
    const FoldScenario& scenario = scenarios[(b + shift) % scenarios.size()];
    FoldState state = scenario.state;
    FoldContext context = scenario.context;
    const int64_t offset = static_cast<int64_t>(b);
    for (const size_t word : StagedPleRig::kFoldTokenWords) {
      if (state[word] != kEos) state[word] += 17 * offset;
    }
    state[1] += offset;
    state[3] = 0;  // not muted
    for (int64_t& token : context) {
      if (token != kEos) token += offset;
    }
    slots.states.push_back(state);
    slots.contexts.push_back(context);
  }
  return slots;
}

// The batched prep (qwen4_plane_prep_batched, QWEN4_PLANE_CAP_BATCHED_PREP) of every slot of a batch against the prep of the
// same slot on its own, row by row as the engine prepared a step before the entry point existed, and against the PLE rows,
// graph inputs and contexts that the host computes from the table.
class Qwen4PlaneBatchedPrepKernelTest : public PlaneKernelFixture<::testing::Test> {
 protected:
  void SetUp() override {
    PlaneKernelFixture<::testing::Test>::SetUp();
    if (IsSkipped()) return;
    ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
    ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_BATCHED_PREP, 0ull);
  }

  static std::string Describe(bool staged, float scale) {
    return std::string{staged ? "staged table, " : "device table, "} + (scale < 0.0f ? "INT8" : "FP8");
  }

  void ExpectEverySlotToMatchItsOwnPrep(bool staged, float scale) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, scale, staged};
    ExpectEverySlotToMatchItsOwnPrep(table);
  }

  void ExpectEverySlotToMatchItsOwnPrep(bool staged, Qwen4PlanePleFormat format) {
    if ((plane_->capabilities & GgufPleCapability(format)) == 0) GTEST_SKIP() << "the plane library has no such PLE format";
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, format, staged};
    ExpectEverySlotToMatchItsOwnPrep(table);
  }

  void ExpectEverySlotToMatchItsOwnPrep(HashedPleTable& table) {
    for (int rows = 1; rows <= static_cast<int>(HashedPleTable::kMaxRows); ++rows) {
      for (size_t batch = 1; batch <= QWEN4_PLANE_MAX_PREP_BATCH; ++batch) {
        const BatchedFoldSlots slots = MakeBatchedFoldSlots(batch, static_cast<size_t>(rows));
        const std::vector<FoldPrepOutputs> prepared = table.PrepBatched(slots.states, slots.contexts, rows);
        ASSERT_EQ(prepared.size(), batch);
        for (size_t b = 0; b < batch; ++b) {
          const std::string what = table.Describe() + ", " + std::to_string(rows) + " rows of slot " + std::to_string(b) +
                                   " of " + std::to_string(batch);
          ExpectSameFoldPrepOutputs(table.Expected(slots.states[b], slots.contexts[b], rows), prepared[b],
                                    what + ", against the host");
          ExpectSameFoldPrepOutputs(table.PrepEveryRowSeparately(slots.states[b], slots.contexts[b], rows), prepared[b],
                                    what + ", against one row at a time");
        }
      }
    }
  }
};

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnFp8DeviceTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/false, 0.3f);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnFp8StagedTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/true, 0.3f);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnInt8DeviceTable) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/false, -0.0123f);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnInt8StagedTable) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/true, -0.0123f);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnIq4NlDeviceTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAnIq4NlStagedTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_IQ4_NL);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAQ8_0DeviceTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/false, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, EverySlotMatchesItsOwnPrepForAQ8_0StagedTable) {
  ExpectEverySlotToMatchItsOwnPrep(/*staged=*/true, QWEN4_PLANE_PLE_FORMAT_Q8_0);
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, OffsetIntervalsLeaveExcludedSlotsCompletelyUntouched) {
  constexpr size_t kSlots = QWEN4_PLANE_MAX_PREP_BATCH;
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    const BatchedFoldSlots slots = MakeBatchedFoldSlots(kSlots, 1);
    for (const int rows : {3, 8}) {
      for (size_t first = 0; first < kSlots; ++first) {
        for (size_t count = 1; first + count <= kSlots; ++count) {
          SCOPED_TRACE("first=" + std::to_string(first) + " count=" + std::to_string(count) +
                       " rows=" + std::to_string(rows) + " staged=" + std::to_string(staged));
          const auto prepared = table.PrepBatched(slots.states, slots.contexts, rows, true, nullptr, first, count);
          for (size_t s = 0; s < kSlots; ++s) {
            const bool included = first <= s && s < first + count;
            ExpectSameFoldPrepOutputs(table.Expected(slots.states[s], slots.contexts[s], included ? rows : 0),
                                      prepared[s], "slot " + std::to_string(s));
          }
        }
      }
    }
  }
}

// A slot whose control word 3 is nonzero takes no part in the step: a table the GPU addresses prepares idle inputs for it and
// leaves its control words alone, and the slots around it are prepared as if it were live. A staged table prepares every slot
// from its control words, muted or not (the caller ignores the rows of a muted slot either way).
TEST_F(Qwen4PlaneBatchedPrepKernelTest, AMutedSlotIsPreparedAsAnIdleSlotWithoutDisturbingItsNeighbours) {
  const std::vector<std::vector<size_t>> muted_slots = {{1}, {0, 3}, {2, 3, 4}, {0, 1, 2, 3, 4, 5, 6, 7}};
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    for (const int rows : {1, 2, 5, 8}) {
      for (const std::vector<size_t>& muted : muted_slots) {
        const size_t batch = muted.back() == 7 ? 8 : muted.back() + 2;  // at least one live slot after the last muted one
        BatchedFoldSlots slots = MakeBatchedFoldSlots(batch, 1);
        std::vector<bool> is_muted(batch, false);
        for (const size_t b : muted) {
          slots.states[b][3] = 1;
          is_muted[b] = true;
        }
        const std::vector<FoldPrepOutputs> prepared = table.PrepBatched(slots.states, slots.contexts, rows);
        for (size_t b = 0; b < batch; ++b) {
          const std::string what = std::string{staged ? "staged table, " : "device table, "} + std::to_string(rows) +
                                   " rows, slot " + std::to_string(b) + (is_muted[b] ? " (muted)" : "") + " of " +
                                   std::to_string(batch);
          const FoldPrepOutputs expected = is_muted[b] && !staged
                                               ? table.ExpectedIdle(slots.states[b], rows)
                                               : table.Expected(slots.states[b], slots.contexts[b], rows);
          ExpectSameFoldPrepOutputs(expected, prepared[b], what);
        }
      }
    }
  }
}

// The one-slot prep never reads the mute word: a control word 3 that is not zero is no state of the slot there.
TEST_F(Qwen4PlaneBatchedPrepKernelTest, TheSingleSlotPrepIgnoresTheMuteWord) {
  const FoldScenario& scenario = FoldScenarios().front();
  FoldState state = scenario.state;
  state[3] = 1;
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    for (const int rows : {2, 8}) {
      ExpectSameFoldPrepOutputs(table.Expected(state, scenario.context, rows),
                                table.PrepInOneCall(state, scenario.context, rows),
                                std::string{staged ? "staged table, " : "device table, "} + std::to_string(rows) + " rows");
    }
  }
}

TEST_F(Qwen4PlaneBatchedPrepKernelTest, WithoutACommittedLengthEverythingElseIsWritten) {
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    for (const int rows : {1, 3, 8}) {
      for (const size_t batch : {size_t{1}, size_t{4}, size_t{8}}) {
        const BatchedFoldSlots slots = MakeBatchedFoldSlots(batch, 2);
        const std::vector<FoldPrepOutputs> prepared =
            table.PrepBatched(slots.states, slots.contexts, rows, /*with_committed=*/false);
        for (size_t b = 0; b < batch; ++b) {
          ExpectSameFoldPrepOutputs(table.Expected(slots.states[b], slots.contexts[b], rows, /*with_committed=*/false),
                                    prepared[b],
                                    std::string{staged ? "staged table, " : "device table, "} + std::to_string(rows) +
                                        " rows, slot " + std::to_string(b) + " of " + std::to_string(batch));
        }
      }
    }
  }
}

// A row count or a batch outside the supported ranges, or a missing buffer, is an error that is returned before anything is
// launched, not a launch that runs with whatever the numbers make of it.
TEST_F(Qwen4PlaneBatchedPrepKernelTest, RefusesAnInvalidRowCountBatchOrPointerWithoutWritingAnything) {
  constexpr int kInvalidValue = 1;  // cudaErrorInvalidValue
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    const std::string table_kind = staged ? "staged table" : "device table";

    const auto valid = table.PrepBatchedRaw(QWEN4_PLANE_MAX_PREP_ROWS, QWEN4_PLANE_MAX_PREP_BATCH);
    EXPECT_EQ(valid.error, 0) << table_kind;
    EXPECT_TRUE(valid.wrote) << table_kind;

    for (const int rows : {-8, -1, 0, QWEN4_PLANE_MAX_PREP_ROWS + 1, 16, 0x108}) {
      const auto refused = table.PrepBatchedRaw(rows, 2);
      EXPECT_EQ(refused.error, kInvalidValue) << table_kind << ", rows " << rows;
      EXPECT_FALSE(refused.wrote) << table_kind << ", rows " << rows;
    }
    for (const int batch : {-1, 0, QWEN4_PLANE_MAX_PREP_BATCH + 1, 16, 0x200}) {
      const auto refused = table.PrepBatchedRaw(2, batch);
      EXPECT_EQ(refused.error, kInvalidValue) << table_kind << ", batch " << batch;
      EXPECT_FALSE(refused.wrote) << table_kind << ", batch " << batch;
    }
    for (const char* missing : {"params", "ctx_in", "ctx_out", "input_ids", "position_ids", "past_pos", "ple", "state"}) {
      const auto refused = table.PrepBatchedRaw(2, 2, missing);
      EXPECT_EQ(refused.error, kInvalidValue) << table_kind << ", without " << missing;
      EXPECT_FALSE(refused.wrote) << table_kind << ", without " << missing;
    }
    // The committed lengths are optional.
    const auto without_committed = table.PrepBatchedRaw(2, 2, "committed");
    EXPECT_EQ(without_committed.error, 0) << table_kind;
    EXPECT_TRUE(without_committed.wrote) << table_kind;
  }
}

// The single-slot prep used to receive the batch size packed into pos_add (-(rows | batch << 8)). It no longer reads such a
// value as anything: a pos_add below -8 is refused, so a caller that still packs a batch never gets inputs for the wrong rows.
TEST_F(Qwen4PlaneBatchedPrepKernelTest, TheSingleSlotPrepRefusesABatchPackedIntoPosAdd) {
  constexpr int kInvalidValue = 1;  // cudaErrorInvalidValue
  const FoldScenario& scenario = FoldScenarios().front();
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    for (const int pos_add : {-(8 | (2 << 8)), -(2 | (4 << 8)), -(8 | (8 << 8)), -9, -16, -0x100}) {
      const auto [error, outputs] = table.PrepWithPosAdd(scenario.state, scenario.context, pos_add);
      EXPECT_EQ(error, kInvalidValue) << (staged ? "staged table" : "device table") << ", pos_add " << pos_add;
      ExpectSameFoldPrepOutputs(table.Expected(scenario.state, scenario.context, 0), outputs,
                                std::string{"nothing written for pos_add "} + std::to_string(pos_add));
    }
    // The documented range keeps working.
    const auto [error, outputs] = table.PrepWithPosAdd(scenario.state, scenario.context, -8);
    EXPECT_EQ(error, 0);
    ExpectSameFoldPrepOutputs(table.Expected(scenario.state, scenario.context, 8), outputs, "pos_add -8");
  }
}

// SpeculativePrefixCommit reads the n-gram contexts of the fold rows from one `prefixes` input that spans the slots of the batch:
// it divides the size of the input by the number of slots and reads slot s at s times that many words. The engine binds a view of
// batch * 16 words, 2 for each of the 8 rows of the largest verify step, whatever the number of rows of the step, and its
// per-slot views start at word 16 s as well. So every writer of the contexts has to put slot s at word 16 s: a writer that packs
// the slots for the rows of its own call (2 * rows words each) is read at the wrong place by every slot but the first as soon as
// a step has fewer than 8 rows (the verify widths 3 to 7 of the fold stack; 1 and 2 are the plane's own plain and two-row steps).
class Qwen4PlanePrefixCommitStrideTest : public Qwen4PlaneBatchedPrepKernelTest {
 protected:
  static constexpr size_t kViewWordsPerSlot = 2 * 8;  // what the engine binds for each slot of the batched fold.ctx_a view
  static_assert(kViewWordsPerSlot == QWEN4_PLANE_CTX_WORDS_PER_SLOT, "the stride of the view is the stride of the writers");

  // Every token of every row of every slot is a number of its own (none is the end of sequence), and so is the context of
  // each slot, so that the pair of words of a row can be found in one place of one slot only.
  static BatchedFoldSlots MakeSlotsWithUniquePrefixes(size_t batch) {
    BatchedFoldSlots slots = MakeBatchedFoldSlots(batch, 0);
    for (size_t b = 0; b < batch; ++b) {
      const int64_t base = 1000 * static_cast<int64_t>(b + 1);
      for (size_t r = 0; r < StagedPleRig::kMaxFoldRows; ++r) {
        slots.states[b][StagedPleRig::kFoldTokenWords[r]] = base + 10 * static_cast<int64_t>(r) + 1;
      }
      slots.contexts[b] = {{base + 901, base + 902}};
    }
    return slots;
  }

  // The prefixes of `rows` rows of every slot of `batch`, read the way the op reads them out of the buffer that the writer left:
  // the stride is the size over the slots, and the words that no row of the slot owns still hold the fill value.
  void ExpectEverySlotToLandWhereTheViewReadsIt(bool staged, float scale) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, scale, staged};
    const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
    for (const size_t batch : {size_t{2}, size_t{3}, size_t{5}, size_t{8}}) {
      const BatchedFoldSlots slots = MakeSlotsWithUniquePrefixes(batch);
      for (int rows = 1; rows <= static_cast<int>(HashedPleTable::kMaxRows); ++rows) {
        const std::string what =
            Describe(staged, scale) + ", " + std::to_string(rows) + " rows of " + std::to_string(batch) + " slots";
        std::vector<int64_t> prefixes;
        table.PrepBatched(slots.states, slots.contexts, rows, /*with_committed=*/true, &prefixes);
        ASSERT_EQ(prefixes.size(), batch * kViewWordsPerSlot) << what;
        const size_t stride = prefixes.size() / batch;
        EXPECT_EQ(stride, size_t{16}) << what;

        std::vector<std::pair<int64_t, int64_t>> pairs;
        for (size_t s = 0; s < batch; ++s) {
          for (size_t r = 0; r < HashedPleTable::kMaxRows; ++r) {
            const bool written = r < static_cast<size_t>(rows);
            const int64_t previous = r == 0 ? slots.contexts[s][1] : slots.states[s][StagedPleRig::kFoldTokenWords[r - 1]];
            const int64_t token = slots.states[s][StagedPleRig::kFoldTokenWords[r]];
            EXPECT_EQ(prefixes[s * stride + 2 * r], written ? previous : filled)
                << what << ", the previous token of row " << r << " of slot " << s;
            EXPECT_EQ(prefixes[s * stride + 2 * r + 1], written ? token : filled)
                << what << ", the token of row " << r << " of slot " << s;
            if (written) pairs.emplace_back(previous, token);
          }
        }
        std::sort(pairs.begin(), pairs.end());
        EXPECT_EQ(std::adjacent_find(pairs.begin(), pairs.end()), pairs.end()) << what << ": two rows have the same prefix";
        EXPECT_EQ(pairs.size(), batch * static_cast<size_t>(rows)) << what;
      }
    }
  }
};

TEST_F(Qwen4PlanePrefixCommitStrideTest, EverySlotOfAnFp8DeviceTableLandsWhereTheViewReadsIt) {
  ExpectEverySlotToLandWhereTheViewReadsIt(/*staged=*/false, 0.3f);
}

TEST_F(Qwen4PlanePrefixCommitStrideTest, EverySlotOfAnFp8StagedTableLandsWhereTheViewReadsIt) {
  ExpectEverySlotToLandWhereTheViewReadsIt(/*staged=*/true, 0.3f);
}

TEST_F(Qwen4PlanePrefixCommitStrideTest, EverySlotOfAnInt8DeviceTableLandsWhereTheViewReadsIt) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectEverySlotToLandWhereTheViewReadsIt(/*staged=*/false, -0.0123f);
}

TEST_F(Qwen4PlanePrefixCommitStrideTest, EverySlotOfAnInt8StagedTableLandsWhereTheViewReadsIt) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_INT8_PLE) == 0) GTEST_SKIP() << "the plane library has no INT8 PLE";
  ExpectEverySlotToLandWhereTheViewReadsIt(/*staged=*/true, -0.0123f);
}

// A muted slot of a table the GPU addresses is prepared as an idle slot (eos contexts) by the same kernel that prepares the live
// slots, at the same place; the slots on both sides of it are not disturbed.
TEST_F(Qwen4PlanePrefixCommitStrideTest, AMutedSlotKeepsItsPlaceAndItsNeighboursKeepTheirs) {
  const int64_t filled = static_cast<int64_t>(0xABABABABABABABABull);
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/false};
  constexpr size_t kBatch = 4;
  constexpr size_t kMuted = 1;
  for (const int rows : {3, 4, 5, 6, 7}) {
    BatchedFoldSlots slots = MakeSlotsWithUniquePrefixes(kBatch);
    slots.states[kMuted][3] = 1;
    std::vector<int64_t> prefixes;
    table.PrepBatched(slots.states, slots.contexts, rows, /*with_committed=*/true, &prefixes);
    ASSERT_EQ(prefixes.size(), kBatch * kViewWordsPerSlot);
    const size_t stride = prefixes.size() / kBatch;
    for (size_t s = 0; s < kBatch; ++s) {
      for (size_t r = 0; r < HashedPleTable::kMaxRows; ++r) {
        const bool written = r < static_cast<size_t>(rows);
        int64_t previous = r == 0 ? slots.contexts[s][1] : slots.states[s][StagedPleRig::kFoldTokenWords[r - 1]];
        int64_t token = slots.states[s][StagedPleRig::kFoldTokenWords[r]];
        if (s == kMuted) {
          previous = HashedPleTable::kEos;
          token = 0;
        }
        EXPECT_EQ(prefixes[s * stride + 2 * r], written ? previous : filled) << rows << " rows, row " << r << " of slot " << s;
        EXPECT_EQ(prefixes[s * stride + 2 * r + 1], written ? token : filled) << rows << " rows, row " << r << " of slot " << s;
      }
    }
  }
}

// A table that is staged on the host is prepared slot by slot: the rows of a slot are gathered on the host and prepared by one
// launch (the plain next-token row too), whatever the batch, and every slot gets exactly the rows its own control words ask for.
class Qwen4PlaneStagedBatchedPrepTest : public Qwen4PlaneStagedPleTest {};

TEST_F(Qwen4PlaneStagedBatchedPrepTest, ABatchOfAStagedTableIsGatheredOnTheHostAndLaunchedOncePerSlot) {
  ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/true};
  for (const int rows : {1, 2, 5, 8}) {
    for (const size_t batch : {size_t{1}, size_t{3}, size_t{8}}) {
      const std::string what = std::to_string(rows) + " rows of " + std::to_string(batch) + " slots";
      const BatchedFoldSlots slots = MakeBatchedFoldSlots(batch, static_cast<size_t>(rows));
      const Qwen4PlaneTestStats before = Stats();
      const std::vector<FoldPrepOutputs> prepared = table.PrepBatched(slots.states, slots.contexts, rows);
      const Qwen4PlaneTestStats after = Stats();
      EXPECT_EQ(after.gather_rows, before.gather_rows + static_cast<long long>(batch) * rows) << what;
      EXPECT_EQ(after.staged_launches, before.staged_launches + static_cast<long long>(batch)) << what;
      ASSERT_EQ(prepared.size(), batch);
      for (size_t b = 0; b < batch; ++b) {
        ExpectSameFoldPrepOutputs(table.Expected(slots.states[b], slots.contexts[b], rows), prepared[b],
                                  what + ", slot " + std::to_string(b));
      }
    }
  }
}

TEST_F(Qwen4PlaneStagedBatchedPrepTest, PartialActiveRowsSkipsTailGatherAndZeroesTail) {
  ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/true};
  constexpr int kRows = 8;
  constexpr size_t kBatch = 3;
  constexpr int kSlot1Active = 3;
  BatchedFoldSlots slots = MakeBatchedFoldSlots(kBatch, kRows);
  slots.states[1][QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = kSlot1Active;
  const Qwen4PlaneTestStats before = Stats();
  const std::vector<FoldPrepOutputs> prepared = table.PrepBatched(slots.states, slots.contexts, kRows);
  const Qwen4PlaneTestStats after = Stats();
  EXPECT_EQ(after.gather_rows, before.gather_rows + kRows + kSlot1Active + kRows);
  EXPECT_EQ(after.staged_launches, before.staged_launches + static_cast<long long>(kBatch));
  ASSERT_EQ(prepared.size(), kBatch);
  ExpectSameFoldPrepOutputs(table.Expected(slots.states[0], slots.contexts[0], kRows), prepared[0], "slot 0");
  ExpectSameFoldPrepOutputs(table.Expected(slots.states[2], slots.contexts[2], kRows), prepared[2], "slot 2");
  FoldPrepOutputs expected_slot1 = table.Expected(slots.states[1], slots.contexts[1], kRows);
  const size_t row_elems = expected_slot1.ple.size() / kRows;
  std::fill(expected_slot1.ple.begin() + kSlot1Active * row_elems, expected_slot1.ple.end(), uint16_t{0});
  ExpectSameFoldPrepOutputs(expected_slot1, prepared[1], "slot 1 partial active rows");
}

TEST_F(Qwen4PlaneStagedBatchedPrepTest, CrossStreamPrepRingReuseFencesReadersOnSuccessAndPartialFailure) {
  ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/true};
  PlaneStream stream_a{*plane_};
  PlaneStream stream_b{*plane_};

  // Full 8x8 = 64-row batch fills the entire shared prep ring on stream_a; an immediate 8x8 batch on stream_b
  // recycles the exact same ring rows and must fence stream_a's readers first.
  const BatchedFoldSlots slots_a = MakeBatchedFoldSlots(8, 8);
  BatchedFoldSlots slots_b = MakeBatchedFoldSlots(8, 8);
  for (size_t b = 0; b < 8; ++b) {
    for (size_t word : StagedPleRig::kFoldTokenWords) {
      slots_b.states[b][word] = slots_b.states[b][word] + 17 + static_cast<int64_t>(b);
    }
  }
  auto run_a = table.LaunchBatchedOnStream(stream_a.get(), slots_a.states, slots_a.contexts, 8);
  ASSERT_EQ(run_a.status, 0);
  auto run_b = table.LaunchBatchedOnStream(stream_b.get(), slots_b.states, slots_b.contexts, 8);
  ASSERT_EQ(run_b.status, 0);
  const auto out_a = table.CollectBatchedOnStream(stream_a.get(), run_a);
  const auto out_b = table.CollectBatchedOnStream(stream_b.get(), run_b);
  for (size_t b = 0; b < 8; ++b) {
    ExpectSameFoldPrepOutputs(table.Expected(slots_a.states[b], slots_a.contexts[b], 8), out_a[b],
                              "cross-stream success stream_a slot " + std::to_string(b));
    ExpectSameFoldPrepOutputs(table.Expected(slots_b.states[b], slots_b.contexts[b], 8), out_b[b],
                              "cross-stream success stream_b slot " + std::to_string(b));
  }

  // Partial launch failure: slots 0..1 launch on stream_a, slot 2 fails via QWEN4_PLANE_FAULT_LAUNCH.
  // The already-submitted slots 0..1 must still be fenced before stream_b overwrites the prep ring.
  const BatchedFoldSlots slots_partial = MakeBatchedFoldSlots(4, 4);
  Arm(QWEN4_PLANE_FAULT_LAUNCH, /*skip=*/2, /*error=*/1);
  auto run_partial = table.LaunchBatchedOnStream(stream_a.get(), slots_partial.states, slots_partial.contexts, 4);
  Arm(QWEN4_PLANE_FAULT_NONE, 0, 0);
  ASSERT_NE(run_partial.status, 0);
  auto run_after_fail = table.LaunchBatchedOnStream(stream_b.get(), slots_b.states, slots_b.contexts, 8);
  ASSERT_EQ(run_after_fail.status, 0);
  const auto out_partial = table.CollectBatchedOnStream(stream_a.get(), run_partial);
  const auto out_after_fail = table.CollectBatchedOnStream(stream_b.get(), run_after_fail);
  for (size_t b = 0; b < 2; ++b) {
    ExpectSameFoldPrepOutputs(table.Expected(slots_partial.states[b], slots_partial.contexts[b], 4), out_partial[b],
                              "partial-failure fenced slot " + std::to_string(b));
  }
  for (size_t b = 0; b < 8; ++b) {
    ExpectSameFoldPrepOutputs(table.Expected(slots_b.states[b], slots_b.contexts[b], 8), out_after_fail[b],
                              "post-failure stream_b slot " + std::to_string(b));
  }
}

// A launch that the CUDA runtime rejects (a bad launch configuration, no kernel image for the device) is recorded only as the last
// error of the calling thread and the stream stays healthy, so an export that returns the status of its launch has to read it,
// and one that gets it from a helper has to pass it on: a status that is lost leaves the outputs stale and reports success.
// QWEN4_PLANE_FAULT_LAUNCH makes the runtime reject the launch of the next call, whichever path the call takes.
class Qwen4PlaneLaunchStatusTest : public Qwen4PlaneStagedPleTest {
 protected:
  // The error that the runtime gives to the launch of no blocks that QWEN4_PLANE_FAULT_LAUNCH makes, found out with an export
  // whose launch is rejected (argmax_part of no rows) because the code depends on the CUDA version.
  int StatusOfALaunchOfNoBlocks() {
    PlaneStream stream{*plane_};
    plane_->argmax_part(stream.get(), nullptr, 0, nullptr, nullptr, 0);
    return plane_->stream_sync(stream.get());
  }

  // Runs `call`, which returns the status of an export, with a launch that the runtime rejects: the status has to be the error of
  // the runtime, the error must not stay behind as the last error of the thread, and the next call has to succeed again.
  void ExpectARejectedLaunchIsReported(const std::string& what, const std::function<int()>& call) {
    SCOPED_TRACE(what);
    const int rejected_status = StatusOfALaunchOfNoBlocks();
    ASSERT_NE(rejected_status, 0) << "the runtime accepts a launch of no blocks";
    ASSERT_EQ(call(), 0) << "the call fails without a rejected launch";
    Arm(QWEN4_PLANE_FAULT_LAUNCH, /*skip=*/0, rejected_status);
    const int status = call();
    const bool launched = Stats().fault_armed == 0;
    module_->Disarm();
    EXPECT_TRUE(launched) << "the call launched no kernel through a launch bracket";
    EXPECT_EQ(status, rejected_status);
    EXPECT_EQ(module_->PeekLastError(), 0) << "the rejected launch stayed behind as the last error of the thread";
    EXPECT_EQ(call(), 0) << "the call after the rejected launch fails";
  }
};

// The prep of one row, of a folded step and of a folded step of several slots, on a table the GPU addresses and on one that is
// staged on the host.
TEST_F(Qwen4PlaneLaunchStatusTest, PrepReportsARejectedLaunchOnEveryPathOfAStagedAndOfADeviceTable) {
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_NEGATIVE_POS_ADD_BATCH, 0ull);
  ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
  const FoldScenario& scenario = FoldScenarios().front();
  for (const bool staged : {false, true}) {
    KernelTestDevice device{*plane_};
    HashedPleTable table{*plane_, device, 0.3f, staged};
    const std::string kind = staged ? "staged table, " : "device table, ";
    for (const int pos_add : {0, -2, -8}) {
      ExpectARejectedLaunchIsReported(kind + "prep with pos_add " + std::to_string(pos_add), [&] {
        return table.PrepWithPosAdd(scenario.state, scenario.context, pos_add).first;
      });
    }
    for (const int rows : {1, 2, 8}) {
      ExpectARejectedLaunchIsReported(kind + "prep_batched of " + std::to_string(rows) + " rows",
                                      [&] { return table.PrepBatchedRaw(rows, 3).error; });
    }
  }
}

TEST_F(Qwen4PlaneLaunchStatusTest, PleRowsReportsARejectedLaunchOfAStagedTable) {
  StagedPleRig rig{*plane_, kAscendingRows};
  ExpectARejectedLaunchIsReported("staged table, ple_rows", [&] { return rig.PleRows({1, 2}); });
}

// A tree step over a staged table: two siblings at depth 1 and a grandchild of the first, every row prepared as a
// per-row prep of its token after its parent's context, at the committed length plus its depth.
const std::vector<int64_t> kTreeTokens = {1, 2, 3, 0};
const std::vector<int32_t> kTreeParents = {-1, 0, 0, 1};
const std::vector<int32_t> kTreeDepths = {0, 1, 1, 2};
constexpr std::array<int64_t, 2> kTreeContext = {7, 9};
constexpr int64_t kTreePosition = 5;

TEST_F(Qwen4PlaneStagedPleTest, ATreeStepPreparesEveryRowAfterItsParentsContextAtItsDepth) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  StagedPleRig rig{*plane_, kAscendingRows};
  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  ASSERT_EQ(rig.PrepTree(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths), 0);
  const Qwen4PlaneTestStats after = Stats();
  EXPECT_EQ(after.staged_launches, before.staged_launches + 4);
  EXPECT_EQ(after.gather_rows, before.gather_rows + 4);
  rig.ExpectTreeResult(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths, kTreeTokens.size());
}

// The one gather of a tree step against a prep per row, on tables of their own so that neither path reads what the other one
// cached. The two padding rows repeat the token and context of each other, as the engine pads a step, and the steps move the
// seven rows around the ring of 64 staging rows more than twice.
TEST_F(Qwen4PlaneStagedPleTest, TheBatchedGatherOfATreeStepMatchesAPrepPerRow) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  if ((plane_->capabilities & QWEN4_PLANE_CAP_IQ4_NL_PLE) == 0) GTEST_SKIP() << "the plane library has no IQ4_NL PLE";
  KernelTestDevice device{*plane_};
  HashedPleTable batched{*plane_, device, QWEN4_PLANE_PLE_FORMAT_IQ4_NL, /*staged=*/true};
  HashedPleTable separate{*plane_, device, QWEN4_PLANE_PLE_FORMAT_IQ4_NL, /*staged=*/true};
  constexpr int64_t kEos = HashedPleTable::kEos;
  // The root's children: a token with a child, an end of sequence with a child, and the padding.
  const std::vector<int32_t> parents = {-1, 0, 0, 1, 2, 0, 0};
  const std::vector<int32_t> depths = {0, 1, 1, 2, 2, 1, 1};
  for (int64_t step = 0; step < 20; ++step) {
    const int64_t root = 100 + step;
    const std::array<int64_t, 7> tokens = {root, 200 + step % 3, kEos, 300 + step, 300 + step, root, root};
    FoldState state{};
    state[1] = 5;
    for (size_t r = 0; r < tokens.size(); ++r) state[StagedPleRig::kFoldTokenWords[r]] = tokens[r];
    const FoldContext context = {step % 5 == 0 ? kEos : 7 + step, step % 4 == 0 ? kEos : 9};
    const std::string what = "step " + std::to_string(step);
    const FoldPrepOutputs expected = separate.PrepEveryTreeRowSeparately(state, context, parents, depths);
    ExpectSameFoldPrepOutputs(expected, batched.PrepTreeInOneCall(state, context, parents, depths), what);
    ExpectSameFoldPrepOutputs(expected, batched.PrepTreeInOneCall(state, context, parents, depths), what + ", cached");
  }
}

TEST_F(Qwen4PlaneStagedPleTest, ATreeStepWithAnInvalidShapeIsRefusedBeforeItPreparesAnyRow) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  StagedPleRig rig{*plane_, kAscendingRows};
  struct Case {
    const char* name;
    std::vector<int64_t> tokens;
    std::vector<int32_t> parents;
    std::vector<int32_t> depths;
  };
  const std::vector<Case> cases = {
      {"root with a parent", {1, 2}, {0, 0}, {0, 1}},
      {"a parent after its child", {1, 2, 3}, {-1, 2, 0}, {0, 2, 1}},
      {"a row that is its own parent", {1, 2}, {-1, 1}, {0, 1}},
      {"a negative parent", {1, 2}, {-1, -1}, {0, 1}},
      {"a depth that skips a level", {1, 2, 3}, {-1, 0, 1}, {0, 1, 3}},
      {"a sibling one level deeper", {1, 2, 3}, {-1, 0, 0}, {0, 1, 2}},
      {"no rows", {}, {-1}, {0}},
      {"more rows than a tree has", std::vector<int64_t>(QWEN4_PLANE_MAX_TREE_ROWS + 1, 1),
       std::vector<int32_t>(QWEN4_PLANE_MAX_TREE_ROWS + 1, -1), std::vector<int32_t>(QWEN4_PLANE_MAX_TREE_ROWS + 1, 0)},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    EXPECT_EQ(rig.PrepTree(kTreePosition, kTreeContext, c.tokens, c.parents, c.depths), 1 /*cudaErrorInvalidValue*/);
    const Qwen4PlaneTestStats after = Stats();
    EXPECT_EQ(after.staged_launches, before.staged_launches);
    EXPECT_EQ(after.gather_rows, before.gather_rows);
    EXPECT_TRUE(rig.OutputsAre(0xAB));
  }
}

// A table the GPU addresses is not staged: the call says so and leaves the rows to the per-row prep.
TEST_F(Qwen4PlaneStagedPleTest, ATreeStepOfADeviceTableIsLeftToThePerRowPrep) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  StagedPleRig rig{*plane_, kAscendingRows, 1.0f, /*staged=*/false};
  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  EXPECT_EQ(rig.PrepTree(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths),
            801 /*cudaErrorNotSupported*/);
  EXPECT_EQ(Stats().staged_launches, before.staged_launches);
  EXPECT_TRUE(rig.OutputsAre(0xAB));
}

TEST_F(Qwen4PlaneLaunchStatusTest, ATreeStepReportsARejectedLaunchOfItsFirstRow) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  StagedPleRig rig{*plane_, kAscendingRows};
  ExpectARejectedLaunchIsReported("staged table, prep_tree_staged", [&] {
    return rig.PrepTree(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths);
  });
}

// A launch rejected after the first rows stops the step there: the rows before it are prepared and tracked as in
// flight, so the next tree step, on another stream that reuses their staging slots, waits for them and runs cleanly.
TEST_F(Qwen4PlaneLaunchStatusTest, ATreeStepStopsAtTheRowWhoseLaunchWasRejected) {
  ASSERT_TRUE(plane_->prep_tree_staged != nullptr) << "the plane library has no qwen4_plane_prep_tree_staged";
  StagedPleRig rig{*plane_, kAscendingRows};
  const int rejected_status = StatusOfALaunchOfNoBlocks();
  ASSERT_NE(rejected_status, 0) << "the runtime accepts a launch of no blocks";
  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  Arm(QWEN4_PLANE_FAULT_LAUNCH, /*skip=*/2, rejected_status);
  const int status = rig.PrepTree(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths);
  module_->Disarm();
  EXPECT_EQ(status, rejected_status);
  EXPECT_EQ(Stats().staged_launches, before.staged_launches + 3) << "rows 0 and 1 launch, row 2 is rejected";
  EXPECT_EQ(module_->PeekLastError(), 0);
  // The injected rejection is a launch of no blocks ahead of row 2's kernel, which still runs; row 3 never launches.
  rig.ExpectTreeResult(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths, 3);

  StagedPleRig other{*plane_, rig};
  other.FillOutputs(0xAB);
  ASSERT_EQ(other.PrepTree(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths), 0);
  other.ExpectTreeResult(kTreePosition, kTreeContext, kTreeTokens, kTreeParents, kTreeDepths, kTreeTokens.size());
}

// The staged prep launches once per slot: a launch that is rejected after the first slot is reported, and the slots after it
// are not prepared.
TEST_F(Qwen4PlaneLaunchStatusTest, ABatchStopsAtTheSlotWhoseLaunchWasRejected) {
  ASSERT_TRUE(plane_->prep_batched != nullptr) << "the plane library has no qwen4_plane_prep_batched";
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, 0.3f, /*staged=*/true};
  ASSERT_EQ(table.PrepBatchedRaw(2, 3).error, 0);
  const int rejected_status = StatusOfALaunchOfNoBlocks();
  ASSERT_NE(rejected_status, 0) << "the runtime accepts a launch of no blocks";
  const Qwen4PlaneTestStats before = Stats();
  Arm(QWEN4_PLANE_FAULT_LAUNCH, /*skip=*/1, rejected_status);
  const HashedPleTable::RawBatchedPrep second_slot = table.PrepBatchedRaw(2, 3);
  module_->Disarm();
  EXPECT_EQ(second_slot.error, rejected_status);
  EXPECT_EQ(Stats().staged_launches, before.staged_launches + 2) << "the first two slots are launched, the third is not";
  EXPECT_EQ(module_->PeekLastError(), 0);
}

// The staged table is gathered on the host by threads of the plane library when a prefill has 32 tokens or more. They run code of
// the library, so they have to be stopped and joined when the last loader of the module goes (a thread that is still alive could
// return into code the host no longer has), and a loader that follows has to start threads of its own. The host never unloads
// an attached plane library, so these tests look at what the module does when its last loader detaches.
class Qwen4PlaneGatherPoolTest : public Qwen4PlaneStagedPleTest {
 protected:
  static constexpr size_t kPoolPrefillTokens = 32;

  void SetUp() override {
    Qwen4PlaneStagedPleTest::SetUp();
    if (IsSkipped()) return;
    if (!plane_->release_ple_workspace) GTEST_SKIP() << "the plane library has no qwen4_plane_release_ple_workspace";
  }

  // Tokens 0, 1, 2, ...: token t gathers row t % 4 of a rig's table.
  static std::vector<int64_t> Tokens(size_t count) {
    std::vector<int64_t> tokens(count);
    for (size_t i = 0; i < count; ++i) tokens[i] = static_cast<int64_t>(i);
    return tokens;
  }

  static int GatherWorkers() {
    return qwen4_plane::DefaultParallelWorkerCount(std::thread::hardware_concurrency());
  }

  // The threads of the process after the plane did its first staged call and its first teardown, so that the threads CUDA starts
  // for itself belong to the baseline. The table is registered again afterwards.
  int ThreadsAtRest(StagedPleRig& rig) {
    EXPECT_EQ(rig.PleRows(Tokens(2)), 0);
    plane_->release_ple_workspace();
    rig.ResetTable();
    return ProcessThreadCount();
  }
};

TEST_F(Qwen4PlaneGatherPoolTest, AShortPrefillIsGatheredOnTheCallerAndThirtyTwoTokensStartTheWorkers) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const std::vector<int64_t> few = Tokens(kPoolPrefillTokens - 1);
  ASSERT_EQ(rig.PleRows(few), 0);
  EXPECT_EQ(Stats().gather_pool_threads, 0) << "a short prefill started threads";
  EXPECT_EQ(rig.ReadPle(few.size()), rig.ExpectedPle(few));

  const int before = ProcessThreadCount();
  const std::vector<int64_t> many = Tokens(kPoolPrefillTokens);
  ASSERT_EQ(rig.PleRows(many), 0);
  EXPECT_EQ(Stats().gather_pool_threads, GatherWorkers());
  if (before >= 0) {
    EXPECT_GE(ProcessThreadCount(), before + GatherWorkers());
  }
  EXPECT_EQ(rig.ReadPle(many.size()), rig.ExpectedPle(many));
}

TEST_F(Qwen4PlaneGatherPoolTest, TheLastLoaderToDetachStopsAndJoinsTheWorkers) {
  ASSERT_EQ(Stats().attached_loaders, 1) << "a loader of an earlier test is still attached";
  int baseline = -1;
  {
    StagedPleRig rig{*plane_, kAscendingRows};
    baseline = ThreadsAtRest(rig);
    const std::vector<int64_t> tokens = Tokens(64);
    ASSERT_EQ(rig.PleRows(tokens), 0);
    ASSERT_GT(Stats().gather_pool_threads, 0);
    EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));
  }
  plane_.reset();
  EXPECT_EQ(Stats().attached_loaders, 0);
  EXPECT_EQ(Stats().gather_pool_threads, 0) << "the module was released with a gather thread alive";
  EXPECT_TRUE(ProcessThreadCountSettlesAtOrBelow(baseline)) << "a gather thread of the module is still running";

  // The library is not unloaded with its last loader; the one that follows shares it. The test's own reference goes too, so
  // nothing else holds the file.
  module_.reset();
  EXPECT_TRUE(IsLibraryMapped(library_path_)) << "the plane library was unloaded with its last loader";
}

// A staged prefill of 32 tokens or more, then the destruction of the loader, then a load of the plane again: every load starts
// workers of its own, gathers its own table and leaves no thread behind.
TEST_F(Qwen4PlaneGatherPoolTest, ALoaderThatFollowsTheLastOneStartsItsOwnWorkers) {
  ASSERT_EQ(Stats().attached_loaders, 1) << "a loader of an earlier test is still attached";
  int baseline = -1;
  for (int load = 0; load < 4; ++load) {
    SCOPED_TRACE(load);
    if (load > 0) {
      plane_ = std::make_unique<Qwen4Plane>(library_path_);
      ASSERT_EQ(plane_->set_device(0), 0);
    }
    {
      // The tables differ: a worker that kept the gather of an earlier load would show.
      StagedPleRig rig{*plane_, load % 2 == 0 ? kAscendingRows : kDescendingRows};
      if (load == 0) baseline = ThreadsAtRest(rig);
      EXPECT_EQ(Stats().gather_pool_threads, 0) << "the workers of the earlier load are still alive";

      const std::vector<int64_t> tokens = Tokens(load == 3 ? StagedPleRig::kMaxTokens : 300);
      ASSERT_EQ(rig.PleRows(tokens), 0);
      EXPECT_EQ(Stats().gather_pool_threads, GatherWorkers());
      EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));
    }
    plane_.reset();
    EXPECT_EQ(Stats().gather_pool_threads, 0);
    EXPECT_TRUE(ProcessThreadCountSettlesAtOrBelow(baseline));
  }
}

// The module is shared by every loader of the library file: the first of two to go leaves the workers to the one that stays.
TEST_F(Qwen4PlaneGatherPoolTest, TheWorkersOutliveAllButTheLastLoader) {
  ASSERT_EQ(Stats().attached_loaders, 1) << "a loader of an earlier test is still attached";
  auto second = std::make_unique<Qwen4Plane>(library_path_);
  ASSERT_EQ(second->set_device(0), 0);
  ASSERT_EQ(Stats().attached_loaders, 2);
  int baseline = -1;
  {
    StagedPleRig rig{*second, kAscendingRows};
    baseline = ThreadsAtRest(rig);
    ASSERT_EQ(rig.PleRows(Tokens(64)), 0);
    ASSERT_EQ(Stats().gather_pool_threads, GatherWorkers());

    plane_.reset();
    EXPECT_EQ(Stats().attached_loaders, 1);
    EXPECT_EQ(Stats().gather_pool_threads, GatherWorkers()) << "the workers went with a loader that was not the last";
    const std::vector<int64_t> tokens = Tokens(96);
    ASSERT_EQ(rig.PleRows(tokens), 0);
    EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));
  }
  second.reset();
  EXPECT_EQ(Stats().attached_loaders, 0);
  EXPECT_EQ(Stats().gather_pool_threads, 0);
  EXPECT_TRUE(ProcessThreadCountSettlesAtOrBelow(baseline));
}

TEST_F(Qwen4PlaneGatherPoolTest, ReleasingThePleWorkspaceStopsTheWorkersAndTheNextPrefillStartsThemAgain) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const int baseline = ThreadsAtRest(rig);
  const std::vector<int64_t> tokens = Tokens(200);
  for (int round = 0; round < 3; ++round) {
    SCOPED_TRACE(round);
    ASSERT_EQ(rig.PleRows(tokens), 0);
    EXPECT_EQ(Stats().gather_pool_threads, GatherWorkers());
    EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));

    plane_->release_ple_workspace();
    EXPECT_EQ(Stats().gather_pool_threads, 0);
    EXPECT_TRUE(ProcessThreadCountSettlesAtOrBelow(baseline));
    plane_->release_ple_workspace();  // nothing is left to stop
    EXPECT_EQ(Stats().gather_pool_threads, 0);

    rig.ResetTable();
  }
}

// A thread that cannot be created is an error of the prefill, which gathers nothing, and the workers that did start are joined,
// so that a failure never leaves a pool that waits for threads that do not exist. The next prefill tries again.
TEST_F(Qwen4PlaneGatherPoolTest, AWorkerThatCannotBeStartedIsAnErrorAndLeavesNoThreadBehind) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const int baseline = ThreadsAtRest(rig);
  const int workers = GatherWorkers();
  const std::vector<int64_t> tokens = Tokens(500);
  for (const int failing : {0, workers / 2, workers - 1}) {
    SCOPED_TRACE(failing);
    rig.FillOutputs(0xAB);
    const Qwen4PlaneTestStats before = Stats();
    Arm(QWEN4_PLANE_FAULT_THREAD_START, failing, 5000);
    EXPECT_EQ(rig.PleRows(tokens), kCudaErrorMemoryAllocation);
    const Qwen4PlaneTestStats failed = Stats();
    EXPECT_EQ(failed.fault_armed, 0) << "no thread creation failed";
    EXPECT_EQ(failed.gather_pool_threads, 0) << "the workers that had started were left running";
    EXPECT_EQ(failed.gather_rows, before.gather_rows);
    EXPECT_EQ(failed.staged_launches, before.staged_launches);
    EXPECT_TRUE(rig.OutputsAre(0xAB));
    EXPECT_TRUE(ProcessThreadCountSettlesAtOrBelow(baseline));

    ASSERT_EQ(rig.PleRows(tokens), 0);
    EXPECT_EQ(Stats().gather_pool_threads, workers);
    EXPECT_EQ(rig.ReadPle(tokens.size()), rig.ExpectedPle(tokens));

    plane_->release_ple_workspace();
    rig.ResetTable();
  }
}

// A thread that cannot allocate the scratch lists of its gather must not throw out of the pool (a worker that did would take the
// process down, and the exception of the calling thread would leave through the C interface): the prefill fails, launches
// nothing and does not fill the n-gram cache with rows that were not all gathered. The workers are alive afterwards and the next
// prefill is gathered completely.
TEST_F(Qwen4PlaneGatherPoolTest, AThreadThatCannotAllocateItsScratchFailsThePrefillWithoutThrowing) {
  StagedPleRig rig{*plane_, kAscendingRows};
  const int workers = GatherWorkers();
  const std::vector<int64_t> first = Tokens(500);
  ASSERT_EQ(rig.PleRows(first), 0);
  ASSERT_EQ(Stats().gather_pool_threads, workers);

  // Every token of the second prefill gathers another row than the token at its place in the first one, whose rows are what
  // the staging buffer still holds: a row that the failed gather left in the buffer or in the cache is a wrong one.
  std::vector<int64_t> second = first;
  for (int64_t& token : second) ++token;
  rig.FillOutputs(0xAB);
  const Qwen4PlaneTestStats before = Stats();
  Arm(QWEN4_PLANE_FAULT_GATHER_SCRATCH, /*skip=*/0, 5000);
  EXPECT_EQ(rig.PleRows(second), kCudaErrorMemoryAllocation);
  const Qwen4PlaneTestStats failed = Stats();
  EXPECT_EQ(failed.fault_armed, 0) << "no thread sized its scratch lists";
  EXPECT_EQ(failed.gather_pool_threads, workers) << "a worker was lost";
  EXPECT_EQ(failed.gather_rows, before.gather_rows);
  EXPECT_EQ(failed.staged_launches, before.staged_launches);
  EXPECT_TRUE(rig.OutputsAre(0xAB));

  ASSERT_EQ(rig.PleRows(second), 0);
  EXPECT_EQ(rig.ReadPle(second.size()), rig.ExpectedPle(second));
}

// The engine publishes hints to ORT in the process environment around every Run (Qwen4OrtEnvScope), while the worker of the
// plane prefetches the rows of the next chunk or gathers those of a fold. getenv must not run concurrently with setenv, so the
// gathers use the settings that were read when the table was registered.
TEST_F(Qwen4PlaneGatherPoolTest, GathersDoNotLookUpTheEnvironment) {
  if ((plane_->capabilities & QWEN4_PLANE_CAP_Q8_0_PLE) == 0) GTEST_SKIP() << "the plane library has no Q8_0 PLE";
  ASSERT_NE(plane_->prefetch_ple_rows, nullptr);
  ASSERT_NE(plane_->prep_fold_async, nullptr);
  KernelTestDevice device{*plane_};
  HashedPleTable table{*plane_, device, QWEN4_PLANE_PLE_FORMAT_Q8_0, /*staged=*/true};
  const FoldState state = FoldScenarios().front().state;
  const FoldContext context = FoldScenarios().front().context;
  // A row on its own allocates the staging buffers without the gather of a fold, whose first lookup must be counted below.
  EXPECT_EQ(table.PrepWithPosAdd(state, context, 0).first, 0);
  const Qwen4PlaneTestStats before = Stats();
  EXPECT_GT(before.environment_reads, 0) << "the registration reads the settings";
  ASSERT_EQ(before.gather_pool_threads, 0);

  const std::vector<int64_t> tokens = Tokens(64);
  for (int call = 0; call < 2; ++call) {  // the second call waits for the first prefetch
    ASSERT_EQ(plane_->prefetch_ple_rows(table.device_params(), tokens.data(), static_cast<int>(tokens.size()), 5, 9), 0);
  }
  EXPECT_EQ(Stats().gather_pool_threads, GatherWorkers()) << "the prefetch did not gather";

  // Eight rows miss more heads than the decode workers of Windows need to take part.
  std::vector<uint16_t> mapped_ple;
  uint32_t ready = 0;
  void* job = nullptr;
  ASSERT_EQ(table.StartFoldAsync(state, context, 8, mapped_ple, &ready, &job), 0);
  ASSERT_EQ(plane_->finish_fold_async(job), 0);

  const Qwen4PlaneTestStats after = Stats();
  EXPECT_EQ(after.gather_rows - before.gather_rows, 8) << "the fold did not gather";
  EXPECT_EQ(after.environment_reads, before.environment_reads);
}

TEST_F(Qwen4PlaneGatherPoolTest, PrefetchPleRowsReuseFallbackInvalidationAndTeardown) {
  ASSERT_NE(plane_->prefetch_ple_rows, nullptr);

  constexpr int kHeads = 8;
  constexpr int kHeadDim = 32;
  constexpr size_t kBlockBytes = 34;
  constexpr size_t kHeadBytes = kHeadDim / 32 * kBlockBytes;
  constexpr size_t kRowValues = kHeads * kHeadDim;
  constexpr size_t kRowsPerHead = 16;

  std::vector<uint8_t> table(kHeads * kRowsPerHead * kHeadBytes);
  auto fill_table = [&](uint8_t salt) {
    for (size_t block = 0; block < table.size() / kBlockBytes; ++block) {
      uint8_t* bytes = table.data() + block * kBlockBytes;
      const unsigned scale = (5u + (block + salt) % 6u) << 10 | static_cast<unsigned>((29 * block + salt) & 0x3FF);
      bytes[0] = static_cast<uint8_t>(scale & 0xFF);
      bytes[1] = static_cast<uint8_t>(scale >> 8);
      for (size_t j = 0; j < 32; ++j) {
        bytes[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((7 * j + 11 * block + salt) % 251) - 125));
      }
    }
  };
  fill_table(0);

  Qwen4PleParams params{};
  params.n_heads = kHeads;
  params.head_dim = kHeadDim;
  params.heads_per_ngram = kHeads / 2;
  params.n_shards = 1;
  params.mult[0] = static_cast<long long>(0x9E3779B97F4A7C15ull);
  params.mult[1] = static_cast<long long>(0xC2B2AE3D27D4EB4Full);
  params.mult[2] = static_cast<long long>(0x165667B19E3779F9ull);
  for (int head = 0; head < kHeads; ++head) {
    params.vocab[head] = static_cast<long long>(kRowsPerHead);
    params.offset[head] = static_cast<long long>(head * kRowsPerHead);
  }
  params.shard_end[0] = static_cast<long long>(kHeads * kRowsPerHead);
  params.shard_ptr[0] = table.data();
  params.scale = 1.0f;
  params.pad_ = QWEN4_PLANE_PLE_PAD_OF_FORMAT(QWEN4_PLANE_PLE_FORMAT_Q8_0) | QWEN4_PLANE_PLE_STAGED;
  params.eos = 1 << 30;
  params.capacity = 64;

  KernelTestDevice device{*plane_};
  const PlaneBuffer device_params = device.UploadBytes(&params, sizeof(params));
  plane_->set_ple_host_params(&params);
  struct Registration {
    Qwen4Plane& plane;
    Qwen4PleParams& params;
    bool registered{true};
    void Unset() {
      if (registered) {
        registered = false;
        plane.unset_ple_host_params(&params);
      }
    }
    ~Registration() { Unset(); }
  } registration{*plane_, params};

  auto run_ple = [&](const std::vector<int64_t>& toks, const FoldContext& ctx, FoldContext* ctx_out_host = nullptr) {
    const PlaneBuffer d_toks = device.Upload(toks);
    const PlaneBuffer d_ctx_in = device.UploadBytes(ctx.data(), sizeof(ctx));
    const PlaneBuffer d_ctx_out = device.Filled(sizeof(ctx), 0xAB);
    const PlaneBuffer d_ple = device.Filled(toks.size() * kRowValues * sizeof(uint16_t), 0xAB);
    EXPECT_EQ(plane_->ple_rows(device.stream(), device_params.data(), d_toks.data(), static_cast<int>(toks.size()),
                               d_ctx_in.data(), d_ctx_out.data(), d_ple.data()),
              0);
    if (ctx_out_host) {
      const auto out_words = device.Download<int64_t>(d_ctx_out, 2);
      (*ctx_out_host)[0] = out_words[0];
      (*ctx_out_host)[1] = out_words[1];
    }
    return device.Download<uint16_t>(d_ple, toks.size() * kRowValues);
  };

  std::vector<int64_t> toks_a(65), toks_b(65);
  for (size_t i = 0; i < toks_a.size(); ++i) {
    toks_a[i] = static_cast<int64_t>((i * 19 + 3) % 1024);
    toks_b[i] = static_cast<int64_t>((i * 23 + 7) % 1024);
  }
  const FoldContext ctx_a{{5, 9}};
  const FoldContext ctx_b{{13, 17}};

  // 1. Baseline sync gather (also establishes device_params -> host_key mapping).
  FoldContext ref_ctx_a{};
  const auto ref_a = run_ple(toks_a, ctx_a, &ref_ctx_a);
  const auto ref_b = run_ple(toks_b, ctx_b);

  // 2. Matching prefetch reuse: outputs and updated context must match sync gather exactly.
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  FoldContext hit_ctx_a{};
  const auto hit_a = run_ple(toks_a, ctx_a, &hit_ctx_a);
  ExpectSameElements(ref_a, hit_a, "matching prefetch reuse");
  EXPECT_EQ(hit_ctx_a, ref_ctx_a);

  // 3. Mismatch fallback (different tokens and different context): falls back to sync gather cleanly.
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  ExpectSameElements(ref_b, run_ple(toks_b, ctx_b), "token mismatch fallback");

  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  const auto ref_a_ctx_b = run_ple(toks_a, ctx_b);
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  ExpectSameElements(ref_a_ctx_b, run_ple(toks_a, ctx_b), "context mismatch fallback");

  // 4. Failure fallback: a prefetch gather failure invalidates the prefetch so ple_rows falls back to sync gather.
  Arm(QWEN4_PLANE_FAULT_GATHER_SCRATCH, /*skip=*/0, 5000);
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  ExpectSameElements(ref_a, run_ple(toks_a, ctx_a), "prefetch failure fallback");
  Arm(QWEN4_PLANE_FAULT_NONE, 0, 0);

  // 5. Buffer growth invalidation (> 4096 rows triggers unlocked ensure_staged_buffers reallocation).
  std::vector<int64_t> large_toks(4100);
  for (size_t i = 0; i < large_toks.size(); ++i) large_toks[i] = static_cast<int64_t>((i * 31 + 11) % 1024);
  const auto ref_large = run_ple(large_toks, ctx_a);
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  std::vector<int64_t> larger_toks(4200);
  for (size_t i = 0; i < larger_toks.size(); ++i) larger_toks[i] = static_cast<int64_t>((i * 37 + 13) % 1024);
  const auto grown_out = run_ple(larger_toks, ctx_b);
  ExpectSameElements(grown_out, run_ple(larger_toks, ctx_b), "buffer growth invalidation");
  EXPECT_EQ(ref_large.size(), large_toks.size() * kRowValues);

  // 6. Re-registration invalidation: updated table contents must not be shadowed by an earlier prefetch.
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), toks_a.data(), static_cast<int>(toks_a.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  fill_table(17);
  plane_->set_ple_host_params(&params);
  const auto updated_a = run_ple(toks_a, ctx_a);
  EXPECT_NE(updated_a, ref_a) << "re-registration must invalidate previously prefetched rows";
  ExpectSameElements(updated_a, run_ple(toks_a, ctx_a), "re-registration updated rows");

  // 7. Teardown with pending prefetch work drains cleanly without crash or leak.
  ASSERT_EQ(plane_->prefetch_ple_rows(device_params.data(), large_toks.data(), static_cast<int>(large_toks.size()),
                                      ctx_a[0], ctx_a[1]),
            0);
  registration.Unset();
}

using Qwen4PlaneSelectDraftInputsTest = PlaneKernelFixture<::testing::Test>;

// A drafter step queued before the host knows how many rows the verify step committed: the device picks the inputs
// prepared for that count (control word 6 plus 1) and fills in the pending token (control word 0).
TEST_F(Qwen4PlaneSelectDraftInputsTest, TheCommittedRowsSelectTheTemplateAndTheTokenIsFilledIn) {
  ASSERT_TRUE(plane_->select_draft_inputs != nullptr) << "the plane library has no select_draft_inputs";
  KernelTestDevice device{*plane_};
  constexpr int kWords = 21;
  constexpr int kCount = 8;
  std::vector<int32_t> templates(static_cast<size_t>(kWords) * kCount);
  std::iota(templates.begin(), templates.end(), 1000);
  const PlaneBuffer templates_dev = device.Upload(templates);
  const int64_t token = (int64_t{3} << 32) + 7;
  for (const auto& [accepted, selected] :
       std::vector<std::pair<int64_t, int>>{{0, 0}, {4, 4}, {7, 7}, {9, 7}, {-5, 0}}) {
    std::vector<int64_t> control(16, -1);
    control[0] = token;
    control[6] = accepted;
    const PlaneBuffer control_dev = device.Upload(control);
    const PlaneBuffer destination = device.Upload(std::vector<int32_t>(kWords + 1, -9));
    ASSERT_EQ(plane_->select_draft_inputs(device.stream(), destination.data(), templates_dev.data(), kWords, kCount,
                                          control_dev.data()),
              0);
    std::vector<int32_t> expected(templates.begin() + selected * kWords, templates.begin() + (selected + 1) * kWords);
    expected[0] = 7;
    expected[1] = 3;
    expected.push_back(-9);  // nothing is written past the template
    EXPECT_EQ(device.Download<int32_t>(destination, kWords + 1), expected) << "accepted " << accepted;
  }
  EXPECT_NE(
      plane_->select_draft_inputs(device.stream(), nullptr, templates_dev.data(), kWords, kCount, templates_dev.data()),
      0);
}

// What the draft selector reads and writes: the candidates and scores of up to 7 drafts, and the control words that
// receive the chosen candidates. A sentinel word marks every word of the control state that the selector does not write.
// Word 14 is the active verify row request (QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD): zero asks for none, so the selector
// leaves it.
constexpr std::array<size_t, 7> kDflashDraftSlots = {2, 8, 9, 10, 11, 12, 13};
constexpr size_t kDflashControlWords = 16;

std::vector<int64_t> DflashControlSentinels() {
  std::vector<int64_t> control(kDflashControlWords);
  for (size_t i = 0; i < control.size(); ++i) control[i] = -1000 - static_cast<int64_t>(i);
  control[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
  return control;
}

// The candidates of `drafts` steps and their scores: the scores of step s after candidate p of step s - 1 are
// scores[(s * top_k + p) * top_k ...], one for each candidate of step s (step 0 reads the row of p = 0).
struct DflashLattice {
  int drafts;
  int top_k;
  std::vector<int32_t> candidates;  // [drafts, top_k]
  std::vector<float> scores;        // [drafts, top_k, top_k]
};

// The selection on the host: a greedy walk that takes, at every step, the candidate with the highest score in the row of the
// candidate chosen before it. Of equal scores the first wins (std::max_element), like the selector of the drafter on the host
// that the plane's one replaces (src/dflash2_drafter.cpp).
std::vector<int64_t> SelectOnTheHost(const DflashLattice& lattice) {
  std::vector<int64_t> control = DflashControlSentinels();
  const size_t top_k = static_cast<size_t>(lattice.top_k);
  size_t previous = 0;
  for (size_t step = 0; step < static_cast<size_t>(lattice.drafts); ++step) {
    const float* row = lattice.scores.data() + (step * top_k + previous) * top_k;
    const size_t best = static_cast<size_t>(std::max_element(row, row + top_k) - row);
    control[kDflashDraftSlots[step]] = lattice.candidates[step * top_k + best];
    previous = best;
  }
  return control;
}

class Qwen4PlaneDflashSelectTest : public PlaneKernelFixture<::testing::Test> {
 protected:
  // The control words the selector leaves, the sentinels where it writes nothing.
  std::vector<int64_t> SelectOnTheDevice(KernelTestDevice& device, const DflashLattice& lattice) {
    const PlaneBuffer candidates = device.Upload(lattice.candidates);
    const PlaneBuffer scores = device.Upload(lattice.scores);
    const PlaneBuffer control = device.Upload(DflashControlSentinels());
    EXPECT_EQ(plane_->dflash_select(device.stream(), candidates.data(), scores.data(), control.data(), lattice.drafts,
                                    lattice.top_k),
              0);
    return device.Download<int64_t>(control, kDflashControlWords);
  }
};

// The rule that decides a tie: of several candidates with the highest score the one with the LOWEST index wins, because a
// candidate takes over only when its score is strictly greater than that of the best so far. Signed zeros are equal scores.
TEST_F(Qwen4PlaneDflashSelectTest, TheCandidateWithTheLowestIndexWinsATie) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  const float infinity = std::numeric_limits<float>::infinity();
  struct Case {
    const char* name;
    std::vector<float> scores;
    size_t winner;
  };
  const Case cases[] = {
      {"one maximum in the middle", {1, 5, 3, 2}, 1},
      {"one maximum at the first index", {4, 3, 2, 1}, 0},
      {"one maximum at the last index", {1, 2, 3, 4}, 3},
      {"two equal maxima", {1, 5, 5, 2}, 1},
      {"equal maxima at both ends", {5, 1, 2, 5}, 0},
      {"three equal maxima", {1, 5, 5, 5}, 1},
      {"all scores equal", {3, 3, 3, 3}, 0},
      {"equal negative maxima", {-5, -3, -3, -4}, 1},
      {"equal infinite maxima", {1, infinity, infinity, 2}, 1},
      {"all scores minus infinity", {-infinity, -infinity, -infinity, -infinity}, 0},
      {"a zero and a negative zero", {-1, -0.0f, 0.0f, -1}, 1},
      {"a negative zero and a zero", {-1, 0.0f, -0.0f, -1}, 1},
  };
  for (const Case& test_case : cases) {
    const DflashLattice lattice{1, 4, {10, 20, 30, 40}, test_case.scores};
    const std::vector<int64_t> control = SelectOnTheDevice(device, lattice);
    EXPECT_EQ(control[kDflashDraftSlots[0]], lattice.candidates[test_case.winner]) << test_case.name;
    EXPECT_EQ(control, SelectOnTheHost(lattice)) << test_case.name;
  }
}

// The candidate a step chose selects the row of scores the next step reads. The lattice is built so that every step has a row
// for each candidate chosen before it and only one of them leads to the expected token: the ones that are not read hold a
// maximum of their own, which a selector that ignores the walk would pick.
TEST_F(Qwen4PlaneDflashSelectTest, TheChosenCandidateSelectsTheScoresOfTheNextStep) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 4;
  constexpr int kTopK = 3;
  DflashLattice lattice{kDrafts, kTopK, {}, std::vector<float>(kDrafts * kTopK * kTopK, 0.0f)};
  for (int step = 0; step < kDrafts; ++step) {
    for (int k = 0; k < kTopK; ++k) lattice.candidates.push_back(100 * (step + 1) + k);
  }
  const auto set_row = [&lattice](int step, int previous, std::array<float, kTopK> row) {
    std::copy(row.begin(), row.end(), lattice.scores.begin() + (step * kTopK + previous) * kTopK);
  };
  // The walk: step 0 reads the row of previous = 0 and picks index 1; step 1 reads the row of 1 and picks 2; step 2 reads the
  // row of 2, where all scores are equal, and picks 0; step 3 reads the row of 0, where the maximum is shared by 1 and 2, and
  // picks 1.
  set_row(0, 0, {1, 7, 3});
  set_row(0, 1, {9, 0, 0});
  set_row(0, 2, {0, 9, 0});
  set_row(1, 0, {8, 0, 0});
  set_row(1, 1, {4, 4, 6});
  set_row(1, 2, {0, 0, 0});
  set_row(2, 0, {0, 0, 9});
  set_row(2, 1, {0, 9, 0});
  set_row(2, 2, {5, 5, 5});
  set_row(3, 0, {2, 6, 6});
  set_row(3, 1, {0, 0, 9});
  set_row(3, 2, {9, 0, 0});
  const std::vector<int64_t> control = SelectOnTheDevice(device, lattice);
  EXPECT_EQ(control[kDflashDraftSlots[0]], 101);
  EXPECT_EQ(control[kDflashDraftSlots[1]], 202);
  EXPECT_EQ(control[kDflashDraftSlots[2]], 300);
  EXPECT_EQ(control[kDflashDraftSlots[3]], 401);
  EXPECT_EQ(control, SelectOnTheHost(lattice));
}

TEST_F(Qwen4PlaneDflashSelectTest, MatchesTheHostWalkForRandomLatticesWithManyTies) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  WordStream words{4242};
  const float infinity = std::numeric_limits<float>::infinity();
  for (int top_k : {1, 2, 3, 8, 16}) {
    for (int drafts = 1; drafts <= 7; ++drafts) {
      for (int round = 0; round < 4; ++round) {
        DflashLattice lattice{drafts, top_k, {}, {}};
        for (int i = 0; i < drafts * top_k; ++i) lattice.candidates.push_back(static_cast<int32_t>(words.Next() % 248000u));
        // Scores of four distinct values (and some minus infinities) make equal maxima common.
        for (int i = 0; i < drafts * top_k * top_k; ++i) {
          const uint32_t word = words.Next();
          lattice.scores.push_back(word % 11u == 0 ? -infinity : static_cast<float>(word % 4u));
        }
        const std::string what = std::to_string(drafts) + " drafts of " + std::to_string(top_k) + " candidates, round " +
                                 std::to_string(round);
        ExpectSameElements(SelectOnTheHost(lattice), SelectOnTheDevice(device, lattice), what);
      }
    }
  }
}

// The scores of seven drafts of 20000 candidates are 2.8 billion floats: the offset of the row of step 6 does not fit 32 bits.
TEST_F(Qwen4PlaneDflashSelectTest, ReadsTheRowsOfALatticeWhoseOffsetsExceedTheInt32Range) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 20000;
  constexpr size_t kLast = kDrafts - 1;
  constexpr size_t kWinner = 5;
  const size_t scores_bytes = static_cast<size_t>(kDrafts) * kTopK * kTopK * sizeof(float);
  ASSERT_GT(scores_bytes / sizeof(float), static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  std::vector<int32_t> candidates(static_cast<size_t>(kDrafts) * kTopK);
  for (size_t i = 0; i < candidates.size(); ++i) candidates[i] = static_cast<int32_t>(i);
  const PlaneBuffer candidates_dev = device.Upload(candidates);
  PlaneBuffer scores;
  try {
    scores = device.Filled(scores_bytes, 0);
  } catch (const std::exception& e) {
    if (std::string_view{e.what()}.find("out of memory") == std::string_view::npos) throw;
    GTEST_SKIP() << "the device cannot hold " << scores_bytes << " bytes of scores";
  }
  // Every score is zero (each step takes candidate 0 and reads the row of candidate 0) except one in the row of step 6.
  const float peak = 1.0f;
  plane_->Check(plane_->memcpy_h2d(scores.data() + (kLast * kTopK) * kTopK * sizeof(float) + kWinner * sizeof(float), &peak,
                                   sizeof(peak), device.stream()),
                "plant the peak");
  const PlaneBuffer control = device.Upload(DflashControlSentinels());
  ASSERT_EQ(plane_->dflash_select(device.stream(), candidates_dev.data(), scores.data(), control.data(), kDrafts, kTopK), 0);
  const std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
  for (size_t step = 0; step < kLast; ++step) EXPECT_EQ(words[kDflashDraftSlots[step]], static_cast<int64_t>(step * kTopK));
  EXPECT_EQ(words[kDflashDraftSlots[kLast]], static_cast<int64_t>(kLast * kTopK + kWinner));
}

// Only the words of the drafts that were asked for are written (the words between them are not the selector's), and a call it
// cannot serve writes none.
TEST_F(Qwen4PlaneDflashSelectTest, WritesOnlyTheWordsOfTheRequestedDraftsAndRejectsWhatItCannotServe) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  const DflashLattice lattice{3, 2, {1, 2, 3, 4, 5, 6}, std::vector<float>(3 * 2 * 2, 1.0f)};
  const std::vector<int64_t> control = SelectOnTheDevice(device, lattice);
  std::vector<int64_t> expected = DflashControlSentinels();
  expected[2] = 1;
  expected[8] = 3;
  expected[9] = 5;
  EXPECT_EQ(control, expected);

  const PlaneBuffer candidates = device.Upload(lattice.candidates);
  const PlaneBuffer scores = device.Upload(lattice.scores);
  const PlaneBuffer words = device.Upload(DflashControlSentinels());
  void* stream = device.stream();
  EXPECT_EQ(plane_->dflash_select(stream, nullptr, scores.data(), words.data(), 3, 2), kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select(stream, candidates.data(), nullptr, words.data(), 3, 2), kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select(stream, candidates.data(), scores.data(), nullptr, 3, 2), kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select(stream, candidates.data(), scores.data(), words.data(), 0, 2), kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select(stream, candidates.data(), scores.data(), words.data(), 8, 2), kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select(stream, candidates.data(), scores.data(), words.data(), 3, 0), kCudaErrorInvalidValue);
  EXPECT_EQ(device.Download<int64_t>(words, kDflashControlWords), DflashControlSentinels());
}

// A negated request in QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD is answered with a row count: the floor when the floor and the
// cap meet (a cap below the floor is raised to it), and otherwise a count from the floor up to one row per draft plus
// one. The draft words are those of the plain selection.
TEST_F(Qwen4PlaneDflashSelectTest, AnswersAnActiveRowRequestWithARowCountWithinItsBounds) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  const DflashLattice lattice{
      5, 2, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {0, 1, 2, 0, 5, 3, 1, 1, 0, 4, 2, 2, 7, 1, 0, 3, 1, 6, 2, 2}};
  const PlaneBuffer candidates = device.Upload(lattice.candidates);
  const PlaneBuffer scores = device.Upload(lattice.scores);
  const int64_t max_rows = lattice.drafts + 1;
  struct Case {
    int floor_rows;
    int cap_rows;
    int64_t low;
    int64_t high;
  };
  for (const Case& c : {Case{3, 3, 3, 3}, Case{4, 2, 4, 4}, Case{0, 2, 2, 2}, Case{2, 255, 2, max_rows}}) {
    const std::string what = "floor " + std::to_string(c.floor_rows) + ", cap " + std::to_string(c.cap_rows);
    std::vector<int64_t> request = DflashControlSentinels();
    request[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = -static_cast<int64_t>((c.floor_rows << 8) | c.cap_rows);
    const PlaneBuffer control = device.Upload(request);
    ASSERT_EQ(plane_->dflash_select(device.stream(), candidates.data(), scores.data(), control.data(), lattice.drafts,
                                    lattice.top_k),
              0)
        << what;
    std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
    const int64_t rows = words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    EXPECT_GE(rows, c.low) << what;
    EXPECT_LE(rows, c.high) << what;
    words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(words, SelectOnTheHost(lattice)) << what;
  }
}

// Even when scores are strongly peaked across all seven drafts (high confidence), the selector must never exceed the host's
// requested cap in bits 0..7 of word 14.
TEST_F(Qwen4PlaneDflashSelectTest, HighConfidenceScoresStillRespectTheRequestedCap) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0ull);
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 2;
  std::vector<int32_t> candidate_ids(kDrafts * kTopK);
  for (int i = 0; i < kDrafts * kTopK; ++i) candidate_ids[i] = 100 + i;
  // Strongly peaked scores: candidate 0 has logit +20, candidate 1 has logit -20 at every step (joint_step2 ~ 1.0).
  std::vector<float> peaked_scores(kDrafts * kTopK * kTopK, -20.0f);
  for (int step = 0; step < kDrafts; ++step) {
    for (int prev = 0; prev < kTopK; ++prev) {
      peaked_scores[(step * kTopK + prev) * kTopK + 0] = 20.0f;
    }
  }
  const DflashLattice lattice{kDrafts, kTopK, candidate_ids, peaked_scores};
  const PlaneBuffer candidates = device.Upload(lattice.candidates);
  const PlaneBuffer scores = device.Upload(lattice.scores);

  auto run_request = [&](int floor_rows, int cap_rows) -> int64_t {
    std::vector<int64_t> request = DflashControlSentinels();
    request[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = -static_cast<int64_t>((floor_rows << 8) | cap_rows);
    const PlaneBuffer control = device.Upload(request);
    EXPECT_EQ(plane_->dflash_select(device.stream(), candidates.data(), scores.data(), control.data(), lattice.drafts,
                                    lattice.top_k),
              0);
    std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
    const int64_t chosen = words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(words, SelectOnTheHost(lattice));
    return chosen;
  };

  // Cap below window (floor=2, cap=4) must stay bounded at 4, not expand to 8.
  EXPECT_EQ(run_request(2, 4), 4);
  // When cap allows the full window (floor=2, cap=8), the same peaked scores select all 8 rows.
  EXPECT_EQ(run_request(2, 8), 8);
}

TEST_F(Qwen4PlaneDflashSelectTest, ScalarRequestsOverrideStaleWord14WithFloorCapAndCost) {
  ASSERT_TRUE(plane_->dflash_select_req != nullptr) << "the plane library has no dflash_select_req";
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0ull);
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 2;
  const auto pack_req = [](int floor_rows, int cap_rows, int cost_milli) -> int64_t {
    return -((static_cast<int64_t>(cost_milli & 0xFFF) << 16) |
             static_cast<int64_t>(((floor_rows & 0xFF) << 8) | (cap_rows & 0xFF)));
  };

  std::vector<int32_t> candidate_ids(kDrafts * kTopK);
  for (int i = 0; i < kDrafts * kTopK; ++i) candidate_ids[i] = 200 + i;

  std::vector<float> peaked_scores(kDrafts * kTopK * kTopK, -20.0f);
  std::vector<float> moderate_scores(kDrafts * kTopK * kTopK, 0.0f);
  for (int step = 0; step < kDrafts; ++step) {
    for (int prev = 0; prev < kTopK; ++prev) {
      peaked_scores[(step * kTopK + prev) * kTopK + 0] = 20.0f;
      moderate_scores[(step * kTopK + prev) * kTopK + 0] = 2.5f;
    }
  }
  const DflashLattice peaked{kDrafts, kTopK, candidate_ids, peaked_scores};
  const DflashLattice moderate{kDrafts, kTopK, candidate_ids, moderate_scores};
  const PlaneBuffer candidates_dev = device.Upload(candidate_ids);
  const PlaneBuffer peaked_dev = device.Upload(peaked.scores);
  const PlaneBuffer moderate_dev = device.Upload(moderate.scores);

  auto run_over_stale = [&](const DflashLattice& lattice, const PlaneBuffer& scores_dev, int64_t stale_word14,
                            int64_t packed_req, const std::string& what) -> int64_t {
    std::vector<int64_t> init = DflashControlSentinels();
    init[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = stale_word14;
    const PlaneBuffer control = device.Upload(init);
    EXPECT_EQ(plane_->dflash_select_req(device.stream(), candidates_dev.data(), scores_dev.data(), control.data(),
                                        lattice.drafts, lattice.top_k, packed_req),
              0)
        << what;
    std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
    const int64_t chosen = words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(words, SelectOnTheHost(lattice)) << what;
    return chosen;
  };

  // Negative scalar requests override both stale positive row counts and stale negative legacy requests in word 14.
  for (const int64_t stale : {int64_t{7}, pack_req(6, 6, 0)}) {
    EXPECT_EQ(run_over_stale(peaked, peaked_dev, stale, pack_req(3, 3, 50), "exact floor=cap=3"), 3);
    EXPECT_EQ(run_over_stale(peaked, peaked_dev, stale, pack_req(2, 4, 50), "cap=4 on peaked"), 4);
    EXPECT_EQ(run_over_stale(peaked, peaked_dev, stale, pack_req(2, 8, 50), "cap=8 on peaked"), 8);
    // On moderate confidence (p_step ~ 0.67), packed cost_milli bits 16..27 trade verify cost against expected tokens.
    const int64_t low_cost = run_over_stale(moderate, moderate_dev, stale, pack_req(2, 8, 10), "low cost_milli=10");
    const int64_t mid_cost = run_over_stale(moderate, moderate_dev, stale, pack_req(2, 8, 100), "mid cost_milli=100");
    const int64_t high_cost = run_over_stale(moderate, moderate_dev, stale, pack_req(2, 8, 1000), "high cost_milli=1000");
    EXPECT_EQ(low_cost, 8);
    EXPECT_GT(mid_cost, 2);
    EXPECT_LT(mid_cost, 8);
    EXPECT_EQ(high_cost, 2);
  }
}

TEST_F(Qwen4PlaneDflashSelectTest, CalibratedRulesSelectRowsThroughBothRequestPaths) {
  ASSERT_TRUE(plane_->dflash_select != nullptr);
  ASSERT_TRUE(plane_->dflash_select_req != nullptr);
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_DFLASH_RULE_MODE, 0ull);
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 16;
  struct Case {
    std::array<float, kDrafts> conditional;
    int mode;
    int param_milli;
    int floor;
    int cap;
    int64_t chosen;
  };
  constexpr std::array<float, kDrafts> kBelow{.69f, .69f, .69f, .69f, .69f, .69f, .69f};
  constexpr std::array<float, kDrafts> kAbove{.71f, .71f, .71f, .71f, .71f, .71f, .71f};
  constexpr std::array<float, kDrafts> kCurve{.60f, .1375f, .9999f, .9999f, .9999f, .9999f, .9999f};
  const Case cases[] = {
      // The raw tail discount would put both lattices below the 0.70 calibration boundary.
      {kBelow, 1, 30, 2, 8, 5},
      {kAbove, 1, 30, 2, 8, 7},
      // At scale 1, the global peak is 8, but the best allowed count in [2, 4] is 2, not 4.
      {kCurve, 2, 1000, 0, 255, 8},
      {kCurve, 2, 1000, 2, 4, 2},
      {kCurve, 2, 1000, 3, 4, 3},
      {kCurve, 2, 250, 2, 4, 4},
      {kCurve, 2, 1500, 2, 8, 2},
  };
  for (const Case& c : cases) {
    DflashLattice lattice{kDrafts, kTopK, std::vector<int32_t>(kDrafts * kTopK),
                          std::vector<float>(kDrafts * kTopK * kTopK)};
    for (int step = 0; step < kDrafts; ++step) {
      const float p = c.conditional[step];
      const float runner_up = std::log((1.0f - p) / (p * (kTopK - 1)));
      for (int index = 0; index < kTopK; ++index) {
        lattice.candidates[step * kTopK + index] = 100 + step * kTopK + index;
        float* row = lattice.scores.data() + (step * kTopK + index) * kTopK;
        std::fill_n(row, kTopK, runner_up);
        row[step + 1] = 0.0f;
      }
    }
    const PlaneBuffer candidates = device.Upload(lattice.candidates);
    const PlaneBuffer scores = device.Upload(lattice.scores);
    const int64_t packed_req = -((static_cast<int64_t>(c.mode) << 28) | (static_cast<int64_t>(c.param_milli) << 16) |
                                 (c.floor << 8) | c.cap);
    for (bool scalar : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "mode=" << c.mode << ", param=" << c.param_milli << ", floor=" << c.floor
                                        << ", cap=" << c.cap << ", p0=" << c.conditional[0] << ", scalar=" << scalar);
      auto words = DflashControlSentinels();
      words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = scalar ? 8 : packed_req;
      const PlaneBuffer control = device.Upload(words);
      ASSERT_EQ(scalar ? plane_->dflash_select_req(device.stream(), candidates.data(), scores.data(), control.data(),
                                                   kDrafts, kTopK, packed_req)
                       : plane_->dflash_select(device.stream(), candidates.data(), scores.data(), control.data(),
                                               kDrafts, kTopK),
                0);
      words = device.Download<int64_t>(control, kDflashControlWords);
      EXPECT_EQ(words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD], c.chosen);
      words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
      EXPECT_EQ(words, SelectOnTheHost(lattice));
    }
  }
}

TEST_F(Qwen4PlaneDflashSelectTest, PositiveScalarRequestsClearWord14AndZeroRetainsLegacyBehavior) {
  ASSERT_TRUE(plane_->dflash_select_req != nullptr) << "the plane library has no dflash_select_req";
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0ull);
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 2;
  const auto pack_req = [](int floor_rows, int cap_rows, int cost_milli) -> int64_t {
    return -((static_cast<int64_t>(cost_milli & 0xFFF) << 16) |
             static_cast<int64_t>(((floor_rows & 0xFF) << 8) | (cap_rows & 0xFF)));
  };

  std::vector<int32_t> candidate_ids(kDrafts * kTopK);
  for (int i = 0; i < kDrafts * kTopK; ++i) candidate_ids[i] = 300 + i;
  std::vector<float> peaked_scores(kDrafts * kTopK * kTopK, -20.0f);
  for (int step = 0; step < kDrafts; ++step) {
    for (int prev = 0; prev < kTopK; ++prev) {
      peaked_scores[(step * kTopK + prev) * kTopK + 0] = 20.0f;
    }
  }
  const DflashLattice lattice{kDrafts, kTopK, candidate_ids, peaked_scores};
  const PlaneBuffer candidates_dev = device.Upload(lattice.candidates);
  const PlaneBuffer scores_dev = device.Upload(lattice.scores);

  auto run_with = [&](int64_t init_word14, int64_t packed_req, const std::string& what) -> int64_t {
    std::vector<int64_t> init = DflashControlSentinels();
    init[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = init_word14;
    const PlaneBuffer control = device.Upload(init);
    EXPECT_EQ(plane_->dflash_select_req(device.stream(), candidates_dev.data(), scores_dev.data(), control.data(),
                                        lattice.drafts, lattice.top_k, packed_req),
              0)
        << what;
    std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
    const int64_t result_word14 = words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(words, SelectOnTheHost(lattice)) << what;
    return result_word14;
  };

  // Positive scalar requests clear word 14 to 0 regardless of its previous content.
  EXPECT_EQ(run_with(7, 1, "clear positive word14 with packed_req=1"), 0);
  EXPECT_EQ(run_with(pack_req(4, 6, 50), 42, "clear negative word14 with packed_req=42"), 0);

  // packed_req == 0 retains legacy behavior: reads negative requests from word 14 and leaves non-negative words alone.
  EXPECT_EQ(run_with(pack_req(2, 4, 50), 0, "legacy negative word14"), 4);
  EXPECT_EQ(run_with(5, 0, "legacy positive word14 left untouched"), 5);
  EXPECT_EQ(run_with(0, 0, "legacy zero word14 left untouched"), 0);

  // Invalid arguments are rejected without modifying control words.
  const PlaneBuffer untouched = device.Upload(DflashControlSentinels());
  void* stream = device.stream();
  EXPECT_EQ(plane_->dflash_select_req(stream, nullptr, scores_dev.data(), untouched.data(), 3, 2, -1),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select_req(stream, candidates_dev.data(), nullptr, untouched.data(), 3, 2, 1),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select_req(stream, candidates_dev.data(), scores_dev.data(), nullptr, 3, 2, 0),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select_req(stream, candidates_dev.data(), scores_dev.data(), untouched.data(), 0, 2, -1),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select_req(stream, candidates_dev.data(), scores_dev.data(), untouched.data(), 8, 2, 1),
            kCudaErrorInvalidValue);
  EXPECT_EQ(plane_->dflash_select_req(stream, candidates_dev.data(), scores_dev.data(), untouched.data(), 3, 0, -1),
            kCudaErrorInvalidValue);
  EXPECT_EQ(device.Download<int64_t>(untouched, kDflashControlWords), DflashControlSentinels());
}

TEST_F(Qwen4PlaneDflashSelectTest, ConsecutiveScalarRequestsOperateWithoutHostReseeding) {
  ASSERT_TRUE(plane_->dflash_select_req != nullptr) << "the plane library has no dflash_select_req";
  ASSERT_NE(plane_->capabilities & QWEN4_PLANE_CAP_ACTIVE_VERIFY_ROWS, 0ull);
  KernelTestDevice device{*plane_};
  constexpr int kDrafts = 7;
  constexpr int kTopK = 2;
  const auto pack_req = [](int floor_rows, int cap_rows, int cost_milli) -> int64_t {
    return -((static_cast<int64_t>(cost_milli & 0xFFF) << 16) |
             static_cast<int64_t>(((floor_rows & 0xFF) << 8) | (cap_rows & 0xFF)));
  };

  std::vector<int32_t> cand_a(kDrafts * kTopK);
  std::vector<int32_t> cand_b(kDrafts * kTopK);
  for (int i = 0; i < kDrafts * kTopK; ++i) {
    cand_a[i] = 400 + i;
    cand_b[i] = 500 + i;
  }
  std::vector<float> scores_a(kDrafts * kTopK * kTopK, -20.0f);
  std::vector<float> scores_b(kDrafts * kTopK * kTopK, 0.0f);
  for (int step = 0; step < kDrafts; ++step) {
    for (int prev = 0; prev < kTopK; ++prev) {
      scores_a[(step * kTopK + prev) * kTopK + 0] = 20.0f;
      scores_b[(step * kTopK + prev) * kTopK + 1] = 2.5f;
    }
  }
  const DflashLattice lattice_a{kDrafts, kTopK, cand_a, scores_a};
  const DflashLattice lattice_b{kDrafts, kTopK, cand_b, scores_b};
  const PlaneBuffer cand_a_dev = device.Upload(lattice_a.candidates);
  const PlaneBuffer scores_a_dev = device.Upload(lattice_a.scores);
  const PlaneBuffer cand_b_dev = device.Upload(lattice_b.candidates);
  const PlaneBuffer scores_b_dev = device.Upload(lattice_b.scores);

  // One device control buffer reused across consecutive calls with no host writes to word 14 in between.
  const PlaneBuffer control = device.Upload(DflashControlSentinels());
  auto step_and_check = [&](const DflashLattice& lattice, const PlaneBuffer& cands, const PlaneBuffer& scores,
                            int64_t packed_req, const std::string& what) -> int64_t {
    EXPECT_EQ(plane_->dflash_select_req(device.stream(), cands.data(), scores.data(), control.data(), lattice.drafts,
                                        lattice.top_k, packed_req),
              0)
        << what;
    std::vector<int64_t> words = device.Download<int64_t>(control, kDflashControlWords);
    const int64_t word14 = words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD];
    words[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(words, SelectOnTheHost(lattice)) << what;
    return word14;
  };

  EXPECT_EQ(step_and_check(lattice_a, cand_a_dev, scores_a_dev, pack_req(2, 4, 10), "round 1 cap=4"), 4);
  EXPECT_EQ(step_and_check(lattice_b, cand_b_dev, scores_b_dev, pack_req(2, 8, 10), "round 2 low cost overrides 4"), 8);
  const int64_t round3 =
      step_and_check(lattice_b, cand_b_dev, scores_b_dev, pack_req(2, 8, 100), "round 3 mid cost overrides 8");
  EXPECT_GT(round3, 2);
  EXPECT_LT(round3, 8);
  EXPECT_EQ(step_and_check(lattice_b, cand_b_dev, scores_b_dev, pack_req(2, 8, 1000), "round 4 high cost trims to 2"),
            2);
  EXPECT_EQ(step_and_check(lattice_a, cand_a_dev, scores_a_dev, 1, "round 5 positive clears 2 -> 0"), 0);
  EXPECT_EQ(step_and_check(lattice_b, cand_b_dev, scores_b_dev, 0, "round 6 zero keeps cleared 0"), 0);
}

#if defined(ORTGENAI_TEST_CUDA_GRAPHS)
TEST_F(Qwen4PlaneDflashSelectTest, GraphReplaysReplaceStaleActiveRowsWithoutHostSynchronization) {
  ASSERT_NE(plane_->dflash_select_req, nullptr);
  KernelTestDevice device{*plane_};
  const DflashLattice lattice{3, 2, {11, 12, 21, 22, 31, 32}, std::vector<float>(12, 0.0f)};
  const auto candidates = device.Upload(lattice.candidates);
  const auto scores = device.Upload(lattice.scores);
  const auto control = device.Upload(DflashControlSentinels());
  constexpr size_t kRoundBytes = kDflashControlWords * sizeof(int64_t);
  PlaneBuffer snapshots{*plane_, 3 * kRoundBytes, device.stream()};
  const auto stream = static_cast<cudaStream_t>(device.stream());
  const std::array<int64_t, 3> requests{-((3 << 8) | 3), 1, -((2 << 8) | 2)};
  std::array<std::unique_ptr<CUgraphExec_st, decltype(&cudaGraphExecDestroy)>, 3> execs{{{nullptr, cudaGraphExecDestroy}, {nullptr, cudaGraphExecDestroy}, {nullptr, cudaGraphExecDestroy}}};
  for (size_t i = 0; i < requests.size(); ++i) {
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    const int select = plane_->dflash_select_req(device.stream(), candidates.data(), scores.data(), control.data(),
                                                 lattice.drafts, lattice.top_k, requests[i]);
    const int copy = plane_->memcpy_d2d(snapshots.data() + i * kRoundBytes, control.data(), kRoundBytes, device.stream());
    cudaGraph_t captured{};
    const auto end_capture = cudaStreamEndCapture(stream, &captured);
    const std::unique_ptr<CUgraph_st, decltype(&cudaGraphDestroy)> graph{captured, cudaGraphDestroy};
    ASSERT_EQ(end_capture, cudaSuccess);
    ASSERT_EQ(select, 0);
    ASSERT_EQ(copy, 0);
    cudaGraphExec_t executable{};
    ASSERT_EQ(cudaGraphInstantiate(&executable, graph.get(), 0), cudaSuccess);
    execs[i].reset(executable);
  }
  for (const auto& executable : execs) {
    ASSERT_EQ(cudaGraphLaunch(executable.get(), stream), cudaSuccess);
  }
  const auto words = device.Download<int64_t>(snapshots, requests.size() * kDflashControlWords);
  auto expected = SelectOnTheHost(lattice);
  const std::array<int64_t, 3> rows{3, 0, 2};
  for (size_t i = 0; i < rows.size(); ++i) {
    SCOPED_TRACE(i);
    expected[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = rows[i];
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), words.begin() + i * kDflashControlWords));
  }
}
#endif

// The error of an earlier call that nobody read (here a memset of a null pointer) is not the error of the selection that follows.
TEST_F(Qwen4PlaneDflashSelectTest, AnErrorAnEarlierCallLeftUnreadDoesNotFailTheLaunch) {
  ASSERT_TRUE(plane_->dflash_select != nullptr) << "the plane library has no dflash_select";
  KernelTestDevice device{*plane_};
  const DflashLattice lattice{2, 2, {1, 2, 3, 4}, {0, 1, 2, 0, 5, 3, 1, 1}};
  device.LeaveAnUnreadError();
  EXPECT_EQ(SelectOnTheDevice(device, lattice), SelectOnTheHost(lattice));
}

// The speculative-tree commit: tree_gather_rows compacts the accepted root-to-leaf path into prefix order and
// tree_pool_index_keys re-pools the QSA index blocks the path closed, both checked against a host reference.
class Qwen4PlaneTreeCommitTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::filesystem::path plane_lib = GetBuiltPlaneLibraryPath();
    if (!std::filesystem::exists(plane_lib)) {
      GTEST_SKIP() << plane_lib.string() << " not present";
    }
    plane_ = std::make_unique<Qwen4Plane>(plane_lib);
    if (plane_->set_device(0) != 0) {
      GTEST_SKIP() << "No CUDA device available";
    }
    ASSERT_TRUE(plane_->tree_gather_rows != nullptr && plane_->tree_pool_index_keys != nullptr)
        << "the plane library has no tree commit exports";
    stream_ = std::make_unique<PlaneStream>(*plane_);
  }

  void TearDown() override {
    stream_.reset();
    plane_.reset();
  }

  template <typename T>
  PlaneBuffer Upload(const std::vector<T>& values) {
    PlaneBuffer buffer{*plane_, values.size() * sizeof(T), stream_->get()};
    Write(buffer, values);
    return buffer;
  }

  template <typename T>
  void Write(const PlaneBuffer& buffer, const std::vector<T>& values) {
    plane_->Check(plane_->memcpy_h2d(buffer.data(), values.data(), values.size() * sizeof(T), stream_->get()),
                  "memcpy_h2d");
  }

  template <typename T>
  std::vector<T> Read(const PlaneBuffer& buffer) {
    std::vector<T> values(buffer.size() / sizeof(T));
    plane_->Check(plane_->memcpy_d2h(values.data(), buffer.data(), buffer.size(), stream_->get()), "memcpy_d2h");
    plane_->Check(plane_->stream_sync(stream_->get()), "stream_sync");
    return values;
  }

  std::unique_ptr<Qwen4Plane> plane_;
  std::unique_ptr<PlaneStream> stream_;
};

// Moves row path[i] to row i (i ascending) in every row set of a descriptor, as tree_gather_rows does.
void GatherRowsOnTheHost(std::vector<uint32_t>& words, const Qwen4TreeRowsDesc& d, const std::vector<int32_t>& path,
                         int64_t row_offset) {
  const int64_t offset = d.positional ? row_offset : 0;
  for (uint64_t set = 0; set < d.set_count; ++set) {
    for (size_t i = 1; i < path.size(); ++i) {
      const uint64_t source = (set * d.set_stride + static_cast<uint64_t>(offset + path[i]) * d.row_stride) / 4;
      const uint64_t destination =
          (set * d.set_stride + static_cast<uint64_t>(offset + static_cast<int64_t>(i)) * d.row_stride) / 4;
      std::copy_n(words.begin() + static_cast<std::ptrdiff_t>(source), d.row_bytes / 4,
                  words.begin() + static_cast<std::ptrdiff_t>(destination));
    }
  }
}

TEST_F(Qwen4PlaneTreeCommitTest, GatherRowsCompactsTheAcceptedPathOfEveryRowSet) {
  // A plain capture (rows in row order, only the first 16 of 32 bytes move) and a positional KV cache of two heads
  // whose rows sit after the committed length.
  constexpr uint64_t kPlainRows = 8;
  constexpr uint64_t kKvRows = 16;
  constexpr int64_t kCommitted = 3;
  std::vector<uint32_t> plain(kPlainRows * 8);
  std::vector<uint32_t> kv(2 * kKvRows * 4);
  for (size_t i = 0; i < plain.size(); ++i) plain[i] = 0x10000u + static_cast<uint32_t>(i);
  for (size_t i = 0; i < kv.size(); ++i) kv[i] = 0x20000u + static_cast<uint32_t>(i);
  PlaneBuffer d_plain = Upload(plain);
  PlaneBuffer d_kv = Upload(kv);
  std::vector<Qwen4TreeRowsDesc> descs(2);
  descs[0].base = d_plain.data();
  descs[0].row_stride = 32;
  descs[0].row_bytes = 16;
  descs[0].set_count = 1;
  descs[1].base = d_kv.data();
  descs[1].row_stride = 16;
  descs[1].row_bytes = 16;
  descs[1].set_count = 2;
  descs[1].set_stride = kKvRows * 16;
  descs[1].positional = 1;
  PlaneBuffer d_descs = Upload(descs);
  const auto gather = [&](const std::vector<int32_t>& path) {
    return plane_->tree_gather_rows(stream_->get(), d_descs.data(), 2, path.data(), static_cast<int>(path.size()),
                                    kCommitted);
  };

  // Root only and a linear path (every row accepted) move nothing.
  for (const std::vector<int32_t>& path : {std::vector<int32_t>{0}, std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}}) {
    ASSERT_EQ(gather(path), 0);
    EXPECT_EQ(Read<uint32_t>(d_plain), plain);
    EXPECT_EQ(Read<uint32_t>(d_kv), kv);
  }

  // A path through rejected siblings: rows 2, 3 and 6 become rows 1..3, the rest stay.
  const std::vector<int32_t> path = {0, 2, 3, 6};
  ASSERT_EQ(gather(path), 0);
  GatherRowsOnTheHost(plain, descs[0], path, kCommitted);
  GatherRowsOnTheHost(kv, descs[1], path, kCommitted);
  EXPECT_EQ(Read<uint32_t>(d_plain), plain);
  EXPECT_EQ(Read<uint32_t>(d_kv), kv);

  // Paths that do not start at the root or do not increase are refused and move nothing.
  for (const std::vector<int32_t>& invalid :
       {std::vector<int32_t>{1, 2}, std::vector<int32_t>{0, 2, 2}, std::vector<int32_t>{0, 3, 1},
        std::vector<int32_t>(QWEN4_PLANE_MAX_TREE_ROWS + 1, 0)}) {
    EXPECT_EQ(gather(invalid), 1 /*cudaErrorInvalidValue*/);
  }
  EXPECT_EQ(plane_->tree_gather_rows(stream_->get(), d_descs.data(), 2, path.data(), 0, kCommitted), 1);
  EXPECT_EQ(Read<uint32_t>(d_plain), plain);
  EXPECT_EQ(Read<uint32_t>(d_kv), kv);
}

TEST_F(Qwen4PlaneTreeCommitTest, PoolIndexKeysPoolsEveryBlockTheBufferedTokensAndThePathClose) {
  constexpr int kChannels = 128;
  constexpr int kWidth = 64;
  constexpr int kCapacity = 8;
  constexpr int kPositions = 64;
  constexpr float kEpsilon = 1e-6f;
  constexpr float kUntouched = 123.0f;
  std::mt19937 rng{1234};
  std::uniform_real_distribution<float> value{-1.0f, 1.0f};
  const auto random_values = [&](size_t count) {
    std::vector<float> values(count);
    for (float& v : values) v = value(rng);
    return values;
  };
  const std::vector<float> buffer = random_values(3 * kChannels);
  const std::vector<float> raw_keys = random_values(QWEN4_PLANE_MAX_TREE_ROWS * kChannels);
  const std::vector<float> knorm = random_values(kChannels);
  const std::vector<float> cos_table = random_values(kPositions * kWidth);
  const std::vector<float> sin_table = random_values(kPositions * kWidth);
  PlaneBuffer d_index_key{*plane_, kCapacity * kChannels * sizeof(float), stream_->get()};
  PlaneBuffer d_buffer = Upload(buffer);
  PlaneBuffer d_raw_keys = Upload(raw_keys);
  PlaneBuffer d_knorm = Upload(knorm);
  PlaneBuffer d_cos = Upload(cos_table);
  PlaneBuffer d_sin = Upload(sin_table);
  PlaneBuffer d_lengths = Upload(std::vector<int32_t>{0, 0});
  std::vector<Qwen4TreePoolDesc> descs(1);
  descs[0].index_key = reinterpret_cast<float*>(d_index_key.data());
  descs[0].buffer = reinterpret_cast<const float*>(d_buffer.data());
  descs[0].lengths = reinterpret_cast<const int32_t*>(d_lengths.data());
  descs[0].raw_keys = reinterpret_cast<const float*>(d_raw_keys.data());
  descs[0].knorm = reinterpret_cast<const float*>(d_knorm.data());
  descs[0].cos = reinterpret_cast<const float*>(d_cos.data());
  descs[0].sin = reinterpret_cast<const float*>(d_sin.data());
  descs[0].width = kWidth;
  descs[0].epsilon = kEpsilon;
  descs[0].state_capacity = kCapacity;
  PlaneBuffer d_descs = Upload(descs);

  struct Case {
    int committed;
    int buffered;
    int kept;
  };
  std::vector<Case> cases;
  for (int buffered = 0; buffered <= 3; ++buffered) {
    for (int kept : {1, 3, 4, 5, 8}) cases.push_back({2, buffered, kept});
  }
  cases.push_back({7, 3, 8});  // the second closed block lies past the slot's capacity
  for (const Case& c : cases) {
    SCOPED_TRACE("committed " + std::to_string(c.committed) + ", buffered " + std::to_string(c.buffered) + ", kept " +
                 std::to_string(c.kept));
    std::vector<float> expected(kCapacity * kChannels, kUntouched);
    Write(d_index_key, expected);
    Write(d_lengths, std::vector<int32_t>{c.committed, c.buffered});
    for (int k = 0; k < (c.buffered + c.kept) / 4 && c.committed + k < kCapacity; ++k) {
      std::array<float, kChannels> pooled{};
      double square_sum = 0.0;
      for (int ch = 0; ch < kChannels; ++ch) {
        float sum = 0.0f;
        for (int t = 0; t < 4; ++t) {
          const int v = k * 4 + t;
          sum += v < c.buffered ? buffer[static_cast<size_t>(v * kChannels + ch)]
                                : raw_keys[static_cast<size_t>((v - c.buffered) * kChannels + ch)];
        }
        pooled[static_cast<size_t>(ch)] = sum / 4.0f;
        square_sum += static_cast<double>(pooled[static_cast<size_t>(ch)]) * pooled[static_cast<size_t>(ch)];
      }
      const float inverse_rms = static_cast<float>(1.0 / std::sqrt(square_sum / kChannels + kEpsilon));
      for (int ch = 0; ch < kChannels; ++ch) {
        pooled[static_cast<size_t>(ch)] *= inverse_rms * knorm[static_cast<size_t>(ch)];
      }
      const int entry = c.committed + k;
      const size_t row = static_cast<size_t>(entry) * 4 * kWidth;
      for (int ch = 0; ch < kChannels; ++ch) {
        float result = pooled[static_cast<size_t>(ch)];
        if (ch < kWidth) {
          const int half = kWidth / 2;
          const float paired =
              ch < half ? -pooled[static_cast<size_t>(ch + half)] : pooled[static_cast<size_t>(ch - half)];
          result = pooled[static_cast<size_t>(ch)] * cos_table[row + static_cast<size_t>(ch)] +
                   paired * sin_table[row + static_cast<size_t>(ch)];
        }
        expected[static_cast<size_t>(entry * kChannels + ch)] = result;
      }
    }
    ASSERT_EQ(plane_->tree_pool_index_keys(stream_->get(), d_descs.data(), 1, c.kept), 0);
    const std::vector<float> actual = Read<float>(d_index_key);
    for (size_t i = 0; i < actual.size(); ++i) {
      ASSERT_NEAR(actual[i], expected[i], 1e-4f * (1.0f + std::fabs(expected[i]))) << "index " << i;
    }
  }
  EXPECT_EQ(plane_->tree_pool_index_keys(stream_->get(), d_descs.data(), 1, 0), 1 /*cudaErrorInvalidValue*/);
  EXPECT_EQ(plane_->tree_pool_index_keys(stream_->get(), d_descs.data(), 1, QWEN4_PLANE_MAX_TREE_ROWS + 1), 1);
}

// The host polls the result once it has submitted the work of the stream, which the driver may hold back otherwise.
TEST_F(Qwen4PlaneTreeCommitTest, PublishStoresTheResultInHostMemory) {
  ASSERT_TRUE(plane_->publish_tree != nullptr && plane_->submit != nullptr)
      << "the plane library has no qwen4_plane_publish_tree or qwen4_plane_submit";
  PlaneHostBuffer host{*plane_, 8 * sizeof(int64_t)};
  volatile int64_t* result = host.data();
  std::vector<int64_t> control(16);
  std::iota(control.begin(), control.end(), int64_t{100});
  control[5] = 0;
  const PlaneBuffer d_control = Upload(control);
  const PlaneBuffer d_tokens = Upload(std::vector<int64_t>{7, 248319, 9, 11});
  const PlaneBuffer d_passed = Upload(std::vector<int32_t>{0, 0, 0});
  const PlaneBuffer d_failed = Upload(std::vector<int32_t>{0, 4, 0});
  int64_t sequence = 40;
  for (const PlaneBuffer* status : {&d_passed, &d_failed}) {
    ASSERT_EQ(plane_->publish_tree(stream_->get(), status->data(), 3, d_control.data(), d_tokens.data(), 4, host.data(),
                                   ++sequence),
              0);
    ASSERT_EQ(plane_->submit(stream_->get()), 0);
    const auto start = std::chrono::steady_clock::now();
    while (result[0] != sequence && std::chrono::steady_clock::now() - start < std::chrono::seconds(20)) {
      std::this_thread::yield();
    }
    ASSERT_EQ(result[0], sequence);
    control[5] = status == &d_failed ? 2 : 0;
    EXPECT_EQ(result[1], control[5]);
    EXPECT_EQ((std::vector<int64_t>{result[2], result[3], result[4], result[5]}), (std::vector<int64_t>{7, 248319, 9, 11}));
    control[3] = control[QWEN4_PLANE_CTL_ACTIVE_ROWS_WORD] = 0;
    EXPECT_EQ(Read<int64_t>(d_control), control);
  }
}

// The first row of the drafter's features and inputs is where the walk leaves the root. Rows with equal tokens are
// there on purpose: the first child in row order is the one that counts.
TEST_F(Qwen4PlaneTreeCommitTest, ADraftStartsOnTheRowsThatTheTargetAccepted) {
  ASSERT_TRUE(plane_->walk_tree != nullptr && plane_->start_draft != nullptr)
      << "the plane library has no qwen4_plane_walk_tree or qwen4_plane_start_draft";
  constexpr int kRows = 8;
  constexpr int kWords = 53;
  std::mt19937 rng{5};
  std::vector<int32_t> templates(kRows * kWords);
  std::iota(templates.begin(), templates.end(), 1000);
  const PlaneBuffer d_templates = Upload(templates);
  for (const size_t feature_words : {size_t{4}, size_t{6148}}) {
    std::vector<int32_t> features(kRows * feature_words);
    std::iota(features.begin(), features.end(), 7);
    const PlaneBuffer d_features = Upload(features);
    for (int round = 0; round < 40; ++round) {
      SCOPED_TRACE("features " + std::to_string(feature_words) + ", round " + std::to_string(round));
      Qwen4TreeRows tree{};
      tree.nodes = round % kRows;
      std::vector<int64_t> next(kRows);
      for (int row = 0; row < kRows; ++row) {
        tree.parents[row] = row == 0 ? -1 : static_cast<int32_t>(rng() % static_cast<unsigned>(row));
        tree.tokens[row] = 50 + static_cast<int32_t>(rng() % 3);  // padding rows match as well, but are not drafts
        next[static_cast<size_t>(row)] = 50 + static_cast<int64_t>(rng() % 3);
      }
      std::vector<int32_t> path{0};
      for (bool found = true; found;) {
        found = false;
        for (int row = path.back() + 1; row <= tree.nodes && !found; ++row) {
          found = tree.parents[row] == path.back() && tree.tokens[row] == next[static_cast<size_t>(path.back())];
          if (found) path.push_back(row);
        }
      }
      const auto expect_draft = [&](const std::vector<int32_t>& rows, int64_t token, bool writes_kv_rows, const auto& launch) {
        const PlaneBuffer d_inputs = Upload(std::vector<int32_t>(kWords + 1, -9));
        const PlaneBuffer d_draft_features = Upload(std::vector<int32_t>(features.size(), -1));
        const PlaneBuffer d_kv_rows = Upload(std::vector<int32_t>(kRows + 1, -9));
        const Qwen4DraftStart draft{d_features.data(), d_draft_features.data(), feature_words * sizeof(int32_t),
                                    d_inputs.data(), d_templates.data(), kWords, kRows,
                                    reinterpret_cast<int32_t*>(d_kv_rows.data())};
        ASSERT_EQ(launch(draft), 0);
        std::vector<int32_t> inputs(templates.begin() + static_cast<std::ptrdiff_t>((rows.size() - 1) * kWords),
                                    templates.begin() + static_cast<std::ptrdiff_t>(rows.size() * kWords));
        inputs[0] = static_cast<int32_t>(token);
        inputs[1] = static_cast<int32_t>(token >> 32);
        inputs.push_back(-9);
        EXPECT_EQ(Read<int32_t>(d_inputs), inputs);
        std::vector<int32_t> kv_rows(kRows + 1, -9);
        if (writes_kv_rows) {
          std::iota(kv_rows.begin(), kv_rows.end() - 1, 0);
          std::copy(rows.begin(), rows.end(), kv_rows.begin());
        }
        EXPECT_EQ(Read<int32_t>(d_kv_rows), kv_rows);
        const std::vector<int32_t> copied = Read<int32_t>(d_draft_features);
        for (size_t i = 0; i < rows.size(); ++i) {
          const auto at = [&](const std::vector<int32_t>& values, size_t row) {
            const auto first = values.begin() + static_cast<std::ptrdiff_t>(row * feature_words);
            return std::vector<int32_t>(first, first + static_cast<std::ptrdiff_t>(feature_words));
          };
          ASSERT_EQ(at(copied, i), at(features, static_cast<size_t>(rows[i]))) << "row " << i;
        }
      };
      const PlaneBuffer d_next = Upload(next);
      const PlaneBuffer d_tree = Upload(std::vector<Qwen4TreeRows>{tree});
      for (const bool from_device : {false, true}) {
        const PlaneBuffer d_pending = Upload(std::vector<int64_t>{-1, -2});
        const int64_t token = next[static_cast<size_t>(path.back())];
        expect_draft(path, token, true, [&](const Qwen4DraftStart& draft) {
          return plane_->walk_tree(stream_->get(), from_device ? nullptr : &tree,
                                   from_device ? reinterpret_cast<const Qwen4TreeRows*>(d_tree.data()) : nullptr,
                                   d_next.data(), &draft, reinterpret_cast<int64_t*>(d_pending.data()));
        });
        EXPECT_EQ(Read<int64_t>(d_pending), (std::vector<int64_t>{token, static_cast<int64_t>(path.size())}));
      }
      // A chain: the count of accepted drafts, which can be out of range, is a control word.
      const int64_t accepted = static_cast<int64_t>(round) - 5;
      std::vector<int64_t> control(16, -1);
      control[0] = (int64_t{3} << 32) + round;
      control[6] = accepted;
      const PlaneBuffer d_control = Upload(control);
      std::vector<int32_t> prefix(static_cast<size_t>(std::clamp<int64_t>(accepted + 1, 1, kRows)));
      std::iota(prefix.begin(), prefix.end(), 0);
      expect_draft(prefix, control[0], false, [&](const Qwen4DraftStart& draft) {
        return plane_->start_draft(stream_->get(), &draft, d_control.data());
      });
    }
  }
  Qwen4DraftStart draft{d_templates.data(), d_templates.data(), 24 /* no multiple of 16 */, d_templates.data(),
                        d_templates.data(), kWords, kRows};
  EXPECT_NE(plane_->start_draft(stream_->get(), &draft, d_templates.data()), 0);
}

// The device builds the trees of the host's builder, cut to the drafts that are worth their cost.
TEST_F(Qwen4PlaneTreeCommitTest, BuildTreeMatchesTheHostBuilder) {
  ASSERT_TRUE(plane_->build_tree != nullptr) << "the plane library has no qwen4_plane_build_tree";
  constexpr int kRows = 8;
  std::mt19937 rng{9};
  std::normal_distribution<float> score{0.0f, 3.0f};
  const PlaneBuffer d_rows{*plane_, sizeof(Qwen4TreeRows), stream_->get()};
  PlaneHostBuffer copy{*plane_, sizeof(Qwen4TreeRows)};
  std::array<int, kRows> sizes{};
  for (int round = 0; round < 400; ++round) {
    SCOPED_TRACE("round " + std::to_string(round));
    const auto pick = [&](std::initializer_list<float> values) { return *(values.begin() + rng() % values.size()); };
    Qwen4TreeBuild build{};
    build.top_k = static_cast<int32_t>(pick({1, 2, 5, 16, 16, 32}));
    build.budget = 1 + static_cast<int32_t>(rng() % 7);
    build.depth = 1 + static_cast<int32_t>(rng() % 7);
    build.width = 1 + static_cast<int32_t>(rng() % static_cast<unsigned>(build.budget));
    build.rows = kRows;
    build.floor_rows = 2 + static_cast<int32_t>(rng() % 2);
    build.depth_bonus = pick({0.0f, -0.2f});
    build.temperature = pick({1.0f, 0.7f, 0.0f});
    build.row_cost = pick({-1.0f, 0.045f, 0.3f});
    const int64_t accepted = 1 + static_cast<int64_t>(rng() % 8);
    if (round % 3 == 2) {
      build.noise_scale = pick({0.45f, 1.0f});
      build.edge_scale = pick({0.9f, 0.6f});
      build.noise_key = (static_cast<uint64_t>(rng()) << 32) | rng();
      build.root_position = (int64_t{1} << 33) + round;
    }
    BlockDrafterLattice lattice;
    lattice.top_k = static_cast<size_t>(build.top_k);
    lattice.candidate_ids.resize(static_cast<size_t>(build.depth * build.top_k));
    std::iota(lattice.candidate_ids.begin(), lattice.candidate_ids.end(), 100);
    lattice.scores.resize(lattice.candidate_ids.size() * lattice.top_k);
    for (float& s : lattice.scores) s = score(rng);
    if (round % 4 == 1) {  // candidates with the same token, and scores that are no numbers
      for (int32_t& id : lattice.candidate_ids) id = 100 + id % 3;
      for (float& s : lattice.scores) {
        if (rng() % 8 == 0) s = pick({std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()});
      }
    }
    const PlaneBuffer d_scores = Upload(lattice.scores);
    if (build.noise_scale != 0.0f) {
      ApplyQwen4SharedNoise(lattice, build.noise_key, build.root_position + accepted, build.edge_scale, build.noise_scale);
    }
    constexpr int32_t kAnchor = 77;
    std::vector<int32_t> tokens, parents, depths;
    std::vector<float> log_probs, scores;
    BuildUbTreeProposal(lattice, kAnchor, static_cast<size_t>(build.budget), static_cast<size_t>(build.width),
                        build.depth_bonus, tokens, parents, depths, build.temperature, &log_probs, &scores);
    if (build.row_cost >= 0.0f) {
      const size_t worthwhile = BestUbTreeBudget(log_probs, scores, build.row_cost);
      TrimUbTreeProposal(std::max(worthwhile, static_cast<size_t>(build.floor_rows - 1)), tokens, parents, depths,
                         log_probs, scores);
    }
    Qwen4TreeRows expected{};
    expected.sequence = round + 1;
    expected.nodes = static_cast<int32_t>(tokens.size());
    const int active_rows = std::max(expected.nodes + 1, 2);
    expected.active_rows = build.row_cost >= 0.0f && active_rows < kRows ? active_rows : 0;
    for (int row = 0; row < kRows; ++row) {  // a row behind the tree hangs off the root
      const bool draft = row > 0 && row <= expected.nodes;
      expected.tokens[row] = draft ? tokens[static_cast<size_t>(row - 1)] : kAnchor;
      expected.parents[row] = draft ? parents[static_cast<size_t>(row)] : (row == 0 ? -1 : 0);
      expected.depths[row] = draft ? depths[static_cast<size_t>(row)] : (row == 0 ? 0 : 1);
    }
    ++sizes[static_cast<size_t>(expected.nodes)];

    const PlaneBuffer d_candidates = Upload(lattice.candidate_ids);
    const PlaneBuffer d_pending = Upload(std::vector<int64_t>{kAnchor, accepted});
    ASSERT_EQ(plane_->build_tree(stream_->get(), &build, d_candidates.data(), d_scores.data(),
                                 reinterpret_cast<const int64_t*>(d_pending.data()), round + 1,
                                 reinterpret_cast<Qwen4TreeRows*>(d_rows.data()),
                                 reinterpret_cast<Qwen4TreeRows*>(copy.data())),
              0);
    const auto words = [](const Qwen4TreeRows& rows) {
      std::vector<int32_t> values(sizeof(rows) / sizeof(int32_t));
      std::memcpy(values.data(), &rows, sizeof(rows));
      return values;
    };
    ASSERT_EQ(words(Read<Qwen4TreeRows>(d_rows)[0]), words(expected));
    ASSERT_EQ(words(*reinterpret_cast<const Qwen4TreeRows*>(copy.data())), words(expected));
  }
  EXPECT_GT(*std::min_element(sizes.begin() + 1, sizes.end()), 0) << "no tree of one of the sizes";
}

// The largest log p + noise under top_k, temperature and top_p, and so a sample of that distribution.
TEST_F(Qwen4PlaneTreeCommitTest, SampleRowsDrawsFromThePolicyOfTheTurn) {
  ASSERT_TRUE(plane_->sample_rows != nullptr) << "the plane library has no qwen4_plane_sample_rows";
  constexpr int kRows = 8;
  constexpr int kVocab = 5000;
  std::mt19937 rng{31};
  std::normal_distribution<float> value{0.0f, 2.0f};
  const auto as_bfloat16 = [](float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  const auto as_float = [](uint16_t bits) {
    const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
    float result;
    std::memcpy(&result, &expanded, sizeof(result));
    return result;
  };
  // Every row has the same logits. The last places of the top 20 tie.
  std::vector<uint16_t> row(kVocab);
  for (uint16_t& bits : row) bits = as_bfloat16(value(rng));
  for (int i = 0; i < 12; ++i) row[static_cast<size_t>(17 + 300 * i)] = as_bfloat16(8.0f - 0.25f * static_cast<float>(i));
  std::vector<uint16_t> logits;
  for (int r = 0; r < kRows; ++r) logits.insert(logits.end(), row.begin(), row.end());
  std::vector<int32_t> order(kVocab);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int32_t a, int32_t b) { return as_float(row[static_cast<size_t>(a)]) > as_float(row[static_cast<size_t>(b)]); });

  const PlaneBuffer d_logits = Upload(logits);
  const PlaneBuffer workspace{*plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(kRows), stream_->get()};
  const PlaneBuffer d_top{*plane_, kRows * sizeof(Qwen4TopLogits), stream_->get()};
  const PlaneBuffer d_tokens{*plane_, kRows * sizeof(int64_t), stream_->get()};
  auto* const top = reinterpret_cast<Qwen4TopLogits*>(d_top.data());
  struct Policy {
    int top_k;
    float temperature, top_p;
  };
  for (const Policy& policy : {Policy{20, 1.0f, 0.95f}, Policy{128, 1.7f, 1.0f}, Policy{1, 1.0f, 0.5f}, Policy{20, 0.6f, 0.4f}}) {
    SCOPED_TRACE("top_k " + std::to_string(policy.top_k) + ", temperature " + std::to_string(policy.temperature));
    std::map<int32_t, double> expected;
    double sum = 0;
    const auto weight = [&](int i) {
      return std::exp((as_float(row[static_cast<size_t>(order[static_cast<size_t>(i)])]) - as_float(row[static_cast<size_t>(order[0])])) / policy.temperature);
    };
    for (int i = 0; i < policy.top_k; ++i) sum += weight(i);
    double before = 0;
    for (int i = 0; i < policy.top_k && before < policy.top_p; ++i) {
      expected[order[static_cast<size_t>(i)]] = weight(i) / sum;
      before += weight(i) / sum;
    }
    ASSERT_EQ(plane_->top_logits(stream_->get(), d_logits.data(), kRows, kVocab, policy.top_k, workspace.data(), top), 0);
    Qwen4RowSampler sampler{};
    sampler.temperature = policy.temperature;
    sampler.top_p = policy.top_p;
    sampler.top_k = policy.top_k;
    sampler.rows = kRows;
    Qwen4TreeRows tree{};
    for (int r = 0; r < kRows; ++r) sampler.depths[r] = tree.depths[r] = r;
    const PlaneBuffer d_tree = Upload(std::vector<Qwen4TreeRows>{tree});
    std::map<int32_t, int> counts;
    constexpr int kSteps = 600;
    for (int step = 0; step < kSteps; ++step) {
      sampler.noise_key = 0x123456789abcdefull + static_cast<uint64_t>(step % 7);
      sampler.root_position = step * kRows;
      const auto* device_rows = step % 2 ? reinterpret_cast<const Qwen4TreeRows*>(d_tree.data()) : nullptr;
      ASSERT_EQ(plane_->sample_rows(stream_->get(), &sampler, device_rows, top, reinterpret_cast<int64_t*>(d_tokens.data())), 0);
      const std::vector<int64_t> tokens = Read<int64_t>(d_tokens);
      for (int r = 0; r < kRows; ++r) {
        const uint64_t key = Qwen4PositionNoiseKey(sampler.noise_key, sampler.root_position + r + 1);
        int32_t best = -1;
        double best_score = -std::numeric_limits<double>::infinity(), second = best_score;
        for (const auto& [token, p] : expected) {
          const double score = std::log(p) + Qwen4GumbelNoise(key, token);
          if (score > best_score) {
            second = std::exchange(best_score, score);
            best = token;
          } else {
            second = std::max(second, score);
          }
        }
        if (best_score - second > 1e-4) ASSERT_EQ(tokens[static_cast<size_t>(r)], best) << "step " << step << ", row " << r;
        ++counts[static_cast<int32_t>(tokens[static_cast<size_t>(r)])];
      }
    }
    double chi_square = 0;
    double mass = 0;
    for (const auto& [token, p] : expected) mass += p;
    for (const auto& [token, p] : expected) {
      const double want = p / mass * kSteps * kRows;
      chi_square += (counts[token] - want) * (counts[token] - want) / want;
    }
    const double freedom = static_cast<double>(expected.size()) - 1;
    EXPECT_LE(chi_square, freedom + 5 * std::sqrt(2 * freedom)) << expected.size() << " tokens";
  }
  Qwen4RowSampler sampler{};  // no temperature, no rows
  EXPECT_EQ(plane_->sample_rows(stream_->get(), &sampler, nullptr, top, reinterpret_cast<int64_t*>(d_tokens.data())),
            1 /*cudaErrorInvalidValue*/);
}

// Every request of a target pass draws what sample_rows draws for its rows alone, and other rows keep their tokens.
TEST_F(Qwen4PlaneTreeCommitTest, SamplePassSamplesTheRowsOfEveryRequest) {
  ASSERT_TRUE(plane_->sample_pass != nullptr) << "the plane library has no qwen4_plane_sample_pass";
  constexpr int kRows = 32;
  constexpr int kVocab = 3000;
  std::mt19937 rng{7};
  std::normal_distribution<float> value{0.0f, 2.0f};
  std::vector<uint16_t> logits(static_cast<size_t>(kRows * kVocab));
  for (uint16_t& bits : logits) {
    const float v = value(rng);
    uint32_t wide;
    std::memcpy(&wide, &v, sizeof(wide));
    bits = static_cast<uint16_t>(wide >> 16);
  }
  const PlaneBuffer d_logits = Upload(logits);
  const PlaneBuffer workspace{*plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(kRows), stream_->get()};
  const PlaneBuffer d_top{*plane_, kRows * sizeof(Qwen4TopLogits), stream_->get()};
  auto* const top = reinterpret_cast<Qwen4TopLogits*>(d_top.data());
  ASSERT_EQ(plane_->top_logits(stream_->get(), d_logits.data(), kRows, kVocab, 40, workspace.data(), top), 0);

  // Four requests with 1 to 8 rows; rows 9 to 11 and the last ones belong to a request without sampling, or to none.
  const std::vector<int32_t> first_rows{0, 1, 12, 20};
  const std::vector<int32_t> rows{1, 8, 5, 3}, top_k{20, 40, 1, 7};
  std::vector<Qwen4RowSampler> samplers(first_rows.size());
  std::vector<int64_t> expected(kRows, -7);
  const PlaneBuffer d_tokens = Upload(expected), d_alone = Upload(expected);
  for (size_t i = 0; i < samplers.size(); ++i) {
    auto& sampler = samplers[i];
    sampler.noise_key = 0x9e3779b97f4a7c15ull * (i + 1);
    sampler.root_position = 1000 * static_cast<int64_t>(i);
    sampler.temperature = 0.7f + 0.3f * static_cast<float>(i);
    sampler.top_p = i % 2 ? 0.9f : 1.0f;
    sampler.top_k = top_k[i];
    sampler.rows = rows[i];
    for (int r = 0; r < rows[i]; ++r) sampler.depths[r] = (r + 1) / 2;
    auto* const alone = reinterpret_cast<int64_t*>(d_alone.data());
    ASSERT_EQ(plane_->sample_rows(stream_->get(), &sampler, nullptr, top + first_rows[i], alone), 0);
    const std::vector<int64_t> tokens = Read<int64_t>(d_alone);
    std::copy_n(tokens.begin(), rows[i], expected.begin() + first_rows[i]);
  }
  auto* const tokens = reinterpret_cast<int64_t*>(d_tokens.data());
  const int count = static_cast<int>(samplers.size());
  ASSERT_EQ(plane_->sample_pass(stream_->get(), samplers.data(), first_rows.data(), count, top, tokens), 0);
  EXPECT_EQ(Read<int64_t>(d_tokens), expected);

  std::vector<int32_t> outside = first_rows;
  outside.back() = QWEN4_PLANE_MAX_PASS_ROWS - 2;
  EXPECT_EQ(plane_->sample_pass(stream_->get(), samplers.data(), outside.data(), count, top, tokens), 1 /*cudaErrorInvalidValue*/);
}

TEST_F(Qwen4PlaneTreeCommitTest, StoreWordsWritesTheGivenWordsOnly) {
  ASSERT_TRUE(plane_->store_words != nullptr) << "the plane library has no qwen4_plane_store_words";
  std::vector<int32_t> expected(40, -1);
  const PlaneBuffer d_words = Upload(expected);
  std::vector<int32_t> words(QWEN4_PLANE_MAX_STORE_WORDS);
  std::iota(words.begin(), words.end(), 100);
  for (const int count : {25, QWEN4_PLANE_MAX_STORE_WORDS}) {
    ASSERT_EQ(plane_->store_words(stream_->get(), d_words.data(), words.data(), count), 0);
    std::copy_n(words.begin(), count, expected.begin());
    EXPECT_EQ(Read<int32_t>(d_words), expected);
  }
  EXPECT_NE(plane_->store_words(stream_->get(), d_words.data(), words.data(), QWEN4_PLANE_MAX_STORE_WORDS + 1), 0);
}

TEST_F(Qwen4PlaneTreeCommitTest, TopLogitsListsTheLargestValuesOfEveryRow) {
  ASSERT_TRUE(plane_->top_logits != nullptr) << "the plane library has no qwen4_plane_top_logits";
  constexpr int kRows = 4;
  std::mt19937 rng{77};
  std::normal_distribution<float> value{-2.0f, 3.0f};
  PlaneHostBuffer host{*plane_, kRows * sizeof(Qwen4TopLogits)};
  const auto* results = reinterpret_cast<const Qwen4TopLogits*>(host.data());
  const PlaneBuffer workspace{*plane_, QWEN4_PLANE_TOP_LOGITS_WORKSPACE_BYTES(kRows), stream_->get()};
  const auto as_float = [](uint16_t bits) {
    const uint32_t expanded = static_cast<uint32_t>(bits) << 16;
    float result;
    std::memcpy(&result, &expanded, sizeof(result));
    return result;
  };
  for (const int vocab : {150, 8192, 20011}) {
    // Few distinct values, so many tie; the last row has only one. NaN and infinities are among the first rows.
    std::vector<uint16_t> logits(static_cast<size_t>(kRows * vocab));
    for (size_t i = 0; i < logits.size(); ++i) {
      const float v = i / static_cast<size_t>(vocab) == kRows - 1 ? -1.5f : value(rng);
      uint32_t bits;
      std::memcpy(&bits, &v, sizeof(bits));
      logits[i] = static_cast<uint16_t>(bits >> 16);
    }
    logits[3] = 0x7fc0;                                   // NaN
    logits[static_cast<size_t>(vocab) + 5] = 0x7f80;      // infinity
    logits[2 * static_cast<size_t>(vocab) + 7] = 0xff80;  // -infinity
    const PlaneBuffer d_logits = Upload(logits);
    for (const int count : {1, 20, QWEN4_PLANE_MAX_TOP_LOGITS}) {
      SCOPED_TRACE("vocab " + std::to_string(vocab) + ", count " + std::to_string(count));
      ASSERT_EQ(plane_->top_logits(stream_->get(), d_logits.data(), kRows, vocab, count, workspace.data(),
                                   reinterpret_cast<Qwen4TopLogits*>(host.data())),
                0);
      ASSERT_EQ(plane_->stream_sync(stream_->get()), 0);
      for (int r = 0; r < kRows; ++r) {
        SCOPED_TRACE("row " + std::to_string(r));
        std::map<int32_t, float> row;
        std::vector<float> sorted;
        for (int i = 0; i < vocab; ++i) {
          const float v = as_float(logits[static_cast<size_t>(r * vocab + i)]);
          if (std::isnan(v)) continue;
          row[i] = v;
          sorted.push_back(v);
        }
        std::sort(sorted.begin(), sorted.end(), std::greater<>{});
        const float last = sorted[static_cast<size_t>(count) - 1];
        if (r == kRows - 1 && vocab > QWEN4_PLANE_TOP_LOGITS_CAPACITY) {
          EXPECT_EQ(results[r].count, vocab) << "all values tie";
          continue;
        }
        ASSERT_LE(results[r].count, QWEN4_PLANE_TOP_LOGITS_CAPACITY);
        std::set<int32_t> listed;
        for (int i = 0; i < results[r].count; ++i) {
          const auto& entry = results[r].entries[i];
          ASSERT_TRUE(row.count(entry.token));
          EXPECT_EQ(entry.logit, row[entry.token]);
          EXPECT_TRUE(listed.insert(entry.token).second) << "token " << entry.token << " is listed twice";
        }
        for (const auto& [token, v] : row) {
          if (v >= last) EXPECT_TRUE(listed.count(token)) << "token " << token << " with " << v << " is missing";
        }
      }
    }
  }
  EXPECT_EQ(plane_->top_logits(stream_->get(), workspace.data(), 1, 10, QWEN4_PLANE_MAX_TOP_LOGITS + 1, workspace.data(),
                               reinterpret_cast<Qwen4TopLogits*>(host.data())),
            1 /*cudaErrorInvalidValue*/);
}

}  // namespace
#endif

}  // namespace Generators::test
