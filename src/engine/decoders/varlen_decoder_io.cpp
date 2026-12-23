// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "varlen_decoder_io.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__APPLE__)
#include <cerrno>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../../models/decoder_only.h"
#include "../../models/env_utils.h"
#include "../../models/utils.h"
#include "../paged_key_value_cache.h"
#include "../sequence_positions.h"

namespace Generators {

void ValidatePackedPositionIdsInput(
    ONNXTensorElementDataType data_type,
    std::span<const int64_t> shape,
    std::span<const char* const> symbolic_shape) {
  const bool packed_vector = shape.size() == 1 && shape[0] < 0;
  const bool packed_mrope =
      shape.size() == 2 && shape[0] == 3 && shape[1] < 0;
  const char* token_dimension =
      symbolic_shape.size() == shape.size() ? symbolic_shape.back() : nullptr;
  if (data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
      (!packed_vector && !packed_mrope) ||
      (token_dimension &&
       std::string_view{token_dimension} == "batch_size")) {
    throw std::runtime_error(
        "Packed hybrid execution requires position_ids with dynamic int64 "
        "[num_tokens] or [3, num_tokens] geometry");
  }
}

void ValidatePackedHiddenStatesInputShape(
    std::span<const int64_t> shape,
    size_t scheduled_token_rows,
    std::span<const int64_t> model_shape) {
  if (model_shape.size() != 2 || model_shape[1] <= 0) {
    throw std::runtime_error(
        "The decoder hidden_states input must have a positive static width.");
  }
  const std::array<int64_t, 2> expected_shape{
      static_cast<int64_t>(scheduled_token_rows), model_shape[1]};
  if (!std::equal(shape.begin(), shape.end(),
                  expected_shape.begin(), expected_shape.end())) {
    throw std::runtime_error(
        "The packed hidden_states input shape does not match the scheduled token rows.");
  }
}

struct CpuEngram {
#if defined(__APPLE__)
  struct FastPath {
    int fd{-1};
    uint64_t data_offset{0};
    int64_t num_rows{0};
    int64_t row_width{0};
    int64_t max_ngram_size{0};
    int64_t n_head_per_ngram{0};
    int64_t num_heads{0};
    int64_t ngram_pad_id{0};
    int64_t eos_token_id{0};
    bool has_eos{false};
    bool reset_on_eos{false};
    std::vector<int64_t> multipliers;
    std::vector<int64_t> vocab_sizes;
    std::vector<int64_t> head_offsets;
    std::array<uint16_t, 256> lut{};

    // 2-way set-associative in-RAM hot row cache (raw FP8 rows: 128B each).
    static constexpr size_t kWays = 2;
    size_t num_sets{0};
    size_t set_mask{0};
    std::vector<int64_t> cache_tags;
    std::vector<uint8_t> cache_lru;
    std::vector<uint8_t> cache_data;
    mutable std::mutex cache_mutex;

    ~FastPath() {
      if (fd >= 0) ::close(fd);
    }

    static uint16_t FloatToHalfBits(float value) {
      uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      const uint32_t sign = (bits >> 16) & 0x8000u;
      const uint32_t abs_bits = bits & 0x7FFFFFFFu;
      if (abs_bits > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);   // NaN
      if (abs_bits >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf / overflow
      if (abs_bits < 0x38800000u) {
        // Subnormal or underflow to signed zero
        if (abs_bits < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = (abs_bits >> 23) & 0xFFu;
        const uint32_t mant = (abs_bits & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 113u - exp;
        const uint32_t half_mant = mant >> (shift + 13u);
        const uint32_t rem = mant & ((1u << (shift + 13u)) - 1u);
        const uint32_t halfway = 1u << (shift + 12u);
        const uint32_t rounded = half_mant + ((rem > halfway || (rem == halfway && (half_mant & 1u))) ? 1u : 0u);
        return static_cast<uint16_t>(sign | rounded);
      }
      const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
      const uint32_t mant = abs_bits & 0x7FFFFFu;
      const uint32_t half_mant = mant >> 13;
      const uint32_t rem = mant & 0x1FFFu;
      const uint32_t rounded = (exp | half_mant) + ((rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) ? 1u : 0u);
      return static_cast<uint16_t>(sign | rounded);
    }

    static float Fp8E4M3FnToFloat(uint8_t b) {
      const float sign = (b & 0x80u) ? -1.0f : 1.0f;
      const uint32_t exp = (b >> 3) & 0xFu;
      const uint32_t mant = b & 0x7u;
      if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
      if (exp == 0u) return sign * (static_cast<float>(mant) / 8.0f) * (1.0f / 64.0f);
      return sign * (1.0f + static_cast<float>(mant) / 8.0f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
    }

    static int64_t WrappedMultiply(int64_t a, int64_t b) {
      return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
    }
    static int64_t WrappedAdd(int64_t a, int64_t b) {
      return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    }
    static int64_t PositiveMod(int64_t v, int64_t m) {
      int64_t r = v % m;
      if (r < 0) r += m;
      return r;
    }

    // Minimal zero-dependency protobuf reader for engram.onnx (~2 KB).
    struct PbReader {
      const uint8_t* p;
      const uint8_t* end;
      bool ReadVarint(uint64_t& out) {
        out = 0;
        unsigned shift = 0;
        while (p < end && shift < 64) {
          uint8_t byte = *p++;
          out |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
          if ((byte & 0x80u) == 0) return true;
          shift += 7;
        }
        return false;
      }
      bool ReadBytes(std::span<const uint8_t>& out) {
        uint64_t len = 0;
        if (!ReadVarint(len) || len > static_cast<uint64_t>(end - p)) return false;
        out = {p, static_cast<size_t>(len)};
        p += len;
        return true;
      }
      bool Skip(uint32_t wire) {
        uint64_t v = 0;
        std::span<const uint8_t> s;
        switch (wire) {
          case 0:
            return ReadVarint(v);
          case 1:
            if (end - p < 8) return false;
            p += 8;
            return true;
          case 2:
            return ReadBytes(s);
          case 5:
            if (end - p < 4) return false;
            p += 4;
            return true;
          default:
            return false;
        }
      }
    };

    struct ParsedTensor {
      std::string name;
      std::vector<int64_t> dims;
      int32_t data_type{0};
      int32_t data_location{0};
      std::vector<int64_t> int64_data;
      std::vector<float> float_data;
      std::vector<uint8_t> raw_data;
      std::string ext_location;
      uint64_t ext_offset{0};
      uint64_t ext_length{0};
      bool has_ext_length{false};
    };

    struct ParsedNode {
      std::string op_type;
      std::string domain;
      std::vector<std::string> inputs;
      std::vector<std::string> outputs;
      std::vector<std::pair<std::string, int64_t>> int_attrs;
    };

    struct RequestView {
      std::span<const int32_t> tokens;
      std::span<const int32_t> history;
      int64_t processed{};
    };

    static bool IsEnabledByEnv() {
      std::string value = GetEnv("ORTGENAI_FAST_ENGRAM");
      const auto first = value.find_first_not_of(" \t\r\n");
      if (first == std::string::npos) return true;
      const auto last = value.find_last_not_of(" \t\r\n");
      value = value.substr(first, last - first + 1);
      std::transform(value.begin(), value.end(), value.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return value != "0" && value != "false";
    }

    static bool ParseStrictUint64(std::string_view s, uint64_t& out) {
      if (s.empty() || s[0] < '0' || s[0] > '9') return false;
      uint64_t value = 0;
      const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
      if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
      out = value;
      return true;
    }

    static std::filesystem::path ResolveSafePathUnderRoot(
        const std::filesystem::path& config_root,
        const std::filesystem::path& base_dir,
        const std::string& location) {
      if (location.empty() || location.find('\0') != std::string::npos) return {};
      const std::filesystem::path rel(location);
      if (rel.is_absolute() || rel.has_root_path() || rel.has_root_directory() || rel.has_root_name()) {
        return {};
      }
      for (const auto& part : rel) {
        if (part == "..") return {};
      }
      std::error_code ec;
      const auto canonical_root = std::filesystem::weakly_canonical(config_root, ec);
      if (ec || canonical_root.empty()) return {};
      const auto candidate = (base_dir / rel).lexically_normal();
      const auto canonical_target = std::filesystem::weakly_canonical(candidate, ec);
      if (ec || canonical_target.empty()) return {};
      const auto relative = canonical_target.lexically_relative(canonical_root);
      if (relative.empty() || relative == "." || relative.has_root_path() ||
          *relative.begin() == "..") {
        return {};
      }
      return canonical_target;
    }

    static bool ComputeTensorElementCount(const std::vector<int64_t>& dims, uint64_t& count) {
      count = 1;
      for (int64_t d : dims) {
        if (d <= 0) return false;
        const uint64_t ud = static_cast<uint64_t>(d);
        if (ud > std::numeric_limits<uint64_t>::max() / count) return false;
        count *= ud;
      }
      return true;
    }

    static bool ReadExternalBytes(const std::filesystem::path& config_root,
                                  const std::filesystem::path& onnx_dir,
                                  const ParsedTensor& t,
                                  uint64_t expected_bytes,
                                  std::vector<uint8_t>& out) {
      constexpr uint64_t kMaxMetadataBytes = 64u * 1024u * 1024u;
      if (expected_bytes == 0 || expected_bytes > kMaxMetadataBytes) return false;
      if (t.has_ext_length && t.ext_length != expected_bytes) return false;
      const auto path = ResolveSafePathUnderRoot(config_root, onnx_dir, t.ext_location);
      if (path.empty()) return false;
      const int meta_fd = ::open(path.c_str(), O_RDONLY);
      if (meta_fd < 0) return false;
      struct stat st{};
      if (::fstat(meta_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(meta_fd);
        return false;
      }
      const uint64_t file_size = static_cast<uint64_t>(st.st_size);
      if (t.ext_offset > file_size || expected_bytes > file_size - t.ext_offset ||
          t.ext_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - expected_bytes) {
        ::close(meta_fd);
        return false;
      }
      out.resize(static_cast<size_t>(expected_bytes));
      size_t done = 0;
      while (done < out.size()) {
        const ssize_t n = ::pread(meta_fd, out.data() + done, out.size() - done,
                                  static_cast<off_t>(t.ext_offset + done));
        if (n < 0) {
          if (errno == EINTR) continue;
          ::close(meta_fd);
          return false;
        }
        if (n == 0) {
          ::close(meta_fd);
          return false;
        }
        done += static_cast<size_t>(n);
      }
      ::close(meta_fd);
      return true;
    }

    static bool ParseTensor(std::span<const uint8_t> buf, ParsedTensor& out) {
      PbReader r{buf.data(), buf.data() + buf.size()};
      while (r.p < r.end) {
        uint64_t tag = 0;
        if (!r.ReadVarint(tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wire = static_cast<uint32_t>(tag & 7u);
        if (field == 1 && wire == 0) {
          uint64_t v = 0;
          if (!r.ReadVarint(v)) return false;
          out.dims.push_back(static_cast<int64_t>(v));
        } else if (field == 1 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          PbReader pr{s.data(), s.data() + s.size()};
          while (pr.p < pr.end) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) return false;
            out.dims.push_back(static_cast<int64_t>(v));
          }
        } else if (field == 2 && wire == 0) {
          uint64_t v = 0;
          if (!r.ReadVarint(v)) return false;
          out.data_type = static_cast<int32_t>(v);
        } else if (field == 4 && wire == 5) {
          if (r.end - r.p < 4) return false;
          float fv = 0;
          std::memcpy(&fv, r.p, 4);
          r.p += 4;
          out.float_data.push_back(fv);
        } else if (field == 4 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s) || (s.size() % 4) != 0) return false;
          for (size_t i = 0; i < s.size(); i += 4) {
            float fv = 0;
            std::memcpy(&fv, s.data() + i, 4);
            out.float_data.push_back(fv);
          }
        } else if (field == 7 && wire == 0) {
          uint64_t v = 0;
          if (!r.ReadVarint(v)) return false;
          out.int64_data.push_back(static_cast<int64_t>(v));
        } else if (field == 7 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          PbReader pr{s.data(), s.data() + s.size()};
          while (pr.p < pr.end) {
            uint64_t v = 0;
            if (!pr.ReadVarint(v)) return false;
            out.int64_data.push_back(static_cast<int64_t>(v));
          }
        } else if (field == 8 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          out.name.assign(reinterpret_cast<const char*>(s.data()), s.size());
        } else if (field == 9 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          out.raw_data.assign(s.begin(), s.end());
        } else if (field == 13 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          PbReader kr{s.data(), s.data() + s.size()};
          std::string key, val;
          while (kr.p < kr.end) {
            uint64_t kt = 0;
            if (!kr.ReadVarint(kt)) return false;
            uint32_t kf = static_cast<uint32_t>(kt >> 3), kw = static_cast<uint32_t>(kt & 7u);
            if ((kf == 1 || kf == 2) && kw == 2) {
              std::span<const uint8_t> ks;
              if (!kr.ReadBytes(ks)) return false;
              (kf == 1 ? key : val).assign(reinterpret_cast<const char*>(ks.data()), ks.size());
            } else if (!kr.Skip(kw))
              return false;
          }
          if (key == "location")
            out.ext_location = val;
          else if (key == "offset") {
            if (!ParseStrictUint64(val, out.ext_offset)) return false;
          } else if (key == "length") {
            if (!ParseStrictUint64(val, out.ext_length)) return false;
            out.has_ext_length = true;
          }
        } else if (field == 14 && wire == 0) {
          uint64_t v = 0;
          if (!r.ReadVarint(v)) return false;
          out.data_location = static_cast<int32_t>(v);
        } else if (!r.Skip(wire))
          return false;
      }
      return true;
    }

    static bool ParseValueInfoName(std::span<const uint8_t> buf, std::string& out_name) {
      PbReader r{buf.data(), buf.data() + buf.size()};
      while (r.p < r.end) {
        uint64_t tag = 0;
        if (!r.ReadVarint(tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wire = static_cast<uint32_t>(tag & 7u);
        if (field == 1 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          out_name.assign(reinterpret_cast<const char*>(s.data()), s.size());
        } else if (!r.Skip(wire))
          return false;
      }
      return !out_name.empty();
    }

    static bool ParseNode(std::span<const uint8_t> buf, ParsedNode& out) {
      PbReader r{buf.data(), buf.data() + buf.size()};
      while (r.p < r.end) {
        uint64_t tag = 0;
        if (!r.ReadVarint(tag)) return false;
        const uint32_t field = static_cast<uint32_t>(tag >> 3);
        const uint32_t wire = static_cast<uint32_t>(tag & 7u);
        if ((field == 1 || field == 2 || field == 4 || field == 7) && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          std::string str(reinterpret_cast<const char*>(s.data()), s.size());
          if (field == 1)
            out.inputs.push_back(std::move(str));
          else if (field == 2)
            out.outputs.push_back(std::move(str));
          else if (field == 4)
            out.op_type = std::move(str);
          else if (field == 7)
            out.domain = std::move(str);
        } else if (field == 5 && wire == 2) {
          std::span<const uint8_t> s;
          if (!r.ReadBytes(s)) return false;
          PbReader ar{s.data(), s.data() + s.size()};
          std::string aname;
          int64_t aval = 0;
          bool has_i = false;
          while (ar.p < ar.end) {
            uint64_t at = 0;
            if (!ar.ReadVarint(at)) return false;
            uint32_t af = static_cast<uint32_t>(at >> 3), aw = static_cast<uint32_t>(at & 7u);
            if (af == 1 && aw == 2) {
              std::span<const uint8_t> as;
              if (!ar.ReadBytes(as)) return false;
              aname.assign(reinterpret_cast<const char*>(as.data()), as.size());
            } else if (af == 3 && aw == 0) {
              uint64_t v = 0;
              if (!ar.ReadVarint(v)) return false;
              aval = static_cast<int64_t>(v);
              has_i = true;
            } else if (!ar.Skip(aw))
              return false;
          }
          if (has_i) out.int_attrs.emplace_back(std::move(aname), aval);
        } else if (!r.Skip(wire))
          return false;
      }
      return true;
    }

    static std::vector<int64_t> ExtractInt64(const ParsedTensor& t,
                                             const std::filesystem::path& config_root,
                                             const std::filesystem::path& onnx_dir) {
      if (t.data_type != 7) return {};  // ONNX TensorProto::INT64
      if (t.data_location != 0 && t.data_location != 1) return {};
      uint64_t elem_count = 0;
      if (!ComputeTensorElementCount(t.dims, elem_count) ||
          elem_count > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
        return {};
      }
      const uint64_t expected_bytes = elem_count * sizeof(int64_t);
      if (t.data_location == 1 || (!t.ext_location.empty() && t.int64_data.empty() && t.raw_data.empty())) {
        std::vector<uint8_t> raw;
        if (!ReadExternalBytes(config_root, onnx_dir, t, expected_bytes, raw)) return {};
        std::vector<int64_t> out(static_cast<size_t>(elem_count));
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
      }
      if (!t.int64_data.empty()) {
        if (t.int64_data.size() != elem_count) return {};
        return t.int64_data;
      }
      if (!t.raw_data.empty()) {
        if (t.raw_data.size() != expected_bytes) return {};
        std::vector<int64_t> out(static_cast<size_t>(elem_count));
        std::memcpy(out.data(), t.raw_data.data(), t.raw_data.size());
        return out;
      }
      return {};
    }

    static std::vector<float> ExtractFloat(const ParsedTensor& t,
                                           const std::filesystem::path& config_root,
                                           const std::filesystem::path& onnx_dir) {
      if (t.data_type != 1) return {};  // ONNX TensorProto::FLOAT
      if (t.data_location != 0 && t.data_location != 1) return {};
      uint64_t elem_count = 0;
      if (!ComputeTensorElementCount(t.dims, elem_count) ||
          elem_count > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        return {};
      }
      const uint64_t expected_bytes = elem_count * sizeof(float);
      if (t.data_location == 1 || (!t.ext_location.empty() && t.float_data.empty() && t.raw_data.empty())) {
        std::vector<uint8_t> raw;
        if (!ReadExternalBytes(config_root, onnx_dir, t, expected_bytes, raw)) return {};
        std::vector<float> out(static_cast<size_t>(elem_count));
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
      }
      if (!t.float_data.empty()) {
        if (t.float_data.size() != elem_count) return {};
        return t.float_data;
      }
      if (!t.raw_data.empty()) {
        if (t.raw_data.size() != expected_bytes) return {};
        std::vector<float> out(static_cast<size_t>(elem_count));
        std::memcpy(out.data(), t.raw_data.data(), t.raw_data.size());
        return out;
      }
      return {};
    }

    static int64_t GetIntAttr(const ParsedNode& n, std::string_view key, int64_t def = 0) {
      for (const auto& [k, v] : n.int_attrs) {
        if (k == key) return v;
      }
      return def;
    }

    static std::unique_ptr<FastPath> TryCreate(const std::filesystem::path& config_root,
                                               const std::string& onnx_filename,
                                               ONNXTensorElementDataType out_type,
                                               int64_t out_width,
                                               int64_t history_len,
                                               std::string_view expected_input_ids_name = {},
                                               std::string_view expected_past_tokens_name = {},
                                               std::string_view expected_embeddings_name = {},
                                               std::string_view expected_present_tokens_name = {}) {
      if (!IsEnabledByEnv()) return nullptr;
      if (out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 || out_width <= 0) return nullptr;

      const auto onnx_path = ResolveSafePathUnderRoot(config_root, config_root, onnx_filename);
      if (onnx_path.empty()) return nullptr;
      const auto onnx_dir = onnx_path.parent_path();

      std::ifstream file(onnx_path, std::ios::binary | std::ios::ate);
      if (!file) return nullptr;
      const auto file_size = file.tellg();
      if (file_size <= 0 || file_size > 16 * 1024 * 1024) return nullptr;
      std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
      file.seekg(0);
      if (!file.read(reinterpret_cast<char*>(bytes.data()), file_size)) return nullptr;

      // Parse ModelProto -> field 7 is GraphProto.
      std::span<const uint8_t> graph_bytes;
      {
        PbReader mr{bytes.data(), bytes.data() + bytes.size()};
        while (mr.p < mr.end) {
          uint64_t tag = 0;
          if (!mr.ReadVarint(tag)) return nullptr;
          uint32_t field = static_cast<uint32_t>(tag >> 3), wire = static_cast<uint32_t>(tag & 7u);
          if (field == 7 && wire == 2) {
            if (!mr.ReadBytes(graph_bytes)) return nullptr;
          } else if (!mr.Skip(wire))
            return nullptr;
        }
      }
      if (graph_bytes.empty()) return nullptr;

      std::vector<ParsedNode> nodes;
      std::vector<ParsedTensor> inits;
      std::vector<std::string> graph_outputs;
      {
        PbReader gr{graph_bytes.data(), graph_bytes.data() + graph_bytes.size()};
        while (gr.p < gr.end) {
          uint64_t tag = 0;
          if (!gr.ReadVarint(tag)) return nullptr;
          uint32_t field = static_cast<uint32_t>(tag >> 3), wire = static_cast<uint32_t>(tag & 7u);
          if (field == 1 && wire == 2) {
            std::span<const uint8_t> s;
            if (!gr.ReadBytes(s)) return nullptr;
            ParsedNode n;
            if (!ParseNode(s, n)) return nullptr;
            nodes.push_back(std::move(n));
          } else if (field == 5 && wire == 2) {
            std::span<const uint8_t> s;
            if (!gr.ReadBytes(s)) return nullptr;
            ParsedTensor t;
            if (!ParseTensor(s, t)) return nullptr;
            inits.push_back(std::move(t));
          } else if (field == 12 && wire == 2) {
            std::span<const uint8_t> s;
            if (!gr.ReadBytes(s)) return nullptr;
            std::string name;
            if (!ParseValueInfoName(s, name)) return nullptr;
            graph_outputs.push_back(std::move(name));
          } else if (!gr.Skip(wire))
            return nullptr;
        }
      }

      const ParsedNode* hash_node = nullptr;
      const ParsedNode* gather_node = nullptr;
      const ParsedNode* cast_node = nullptr;
      const ParsedNode* reshape_node = nullptr;
      std::vector<const ParsedNode*> constant_nodes;
      for (const auto& n : nodes) {
        if (n.op_type == "NGramHashMapping") {
          if (hash_node) return nullptr;
          hash_node = &n;
        } else if (n.op_type == "GatherBlockQuantized") {
          if (gather_node) return nullptr;
          gather_node = &n;
        } else if (n.op_type == "Cast") {
          if (cast_node) return nullptr;
          cast_node = &n;
        } else if (n.op_type == "Reshape") {
          if (reshape_node) return nullptr;
          reshape_node = &n;
        } else if (n.op_type == "Constant") {
          constant_nodes.push_back(&n);
        } else {
          return nullptr;
        }
      }
      if (!hash_node || !gather_node || !cast_node) return nullptr;
      if (hash_node->domain != "com.microsoft" || gather_node->domain != "com.microsoft") return nullptr;
      if (!cast_node->domain.empty() && cast_node->domain != "ai.onnx") return nullptr;
      if (reshape_node && !reshape_node->domain.empty() && reshape_node->domain != "ai.onnx") return nullptr;

      if (GetIntAttr(*gather_node, "gather_axis", 0) != 0 ||
          GetIntAttr(*gather_node, "quantize_axis", 1) != 1 ||
          GetIntAttr(*gather_node, "block_size", 0) != 0 ||
          GetIntAttr(*cast_node, "to", 0) != 10) return nullptr;

      if (hash_node->inputs.size() < 4 || hash_node->inputs.size() > 7) return nullptr;
      if (hash_node->inputs.size() >= 7 && !hash_node->inputs[6].empty()) return nullptr;  // segment_ids unsupported
      if (hash_node->outputs.empty() || hash_node->outputs[0].empty()) return nullptr;
      if (!expected_input_ids_name.empty() && hash_node->inputs[0] != expected_input_ids_name) return nullptr;
      if (!expected_past_tokens_name.empty() && hash_node->inputs[3] != expected_past_tokens_name) return nullptr;
      if (!expected_present_tokens_name.empty() &&
          (hash_node->outputs.size() < 2 || hash_node->outputs[1] != expected_present_tokens_name)) {
        return nullptr;
      }

      if (gather_node->inputs.size() < 3 || gather_node->inputs.size() > 4) return nullptr;
      if (gather_node->inputs.size() >= 4 && !gather_node->inputs[3].empty()) return nullptr;  // zero_points unsupported
      if (gather_node->inputs[1] != hash_node->outputs[0]) return nullptr;
      if (gather_node->outputs.size() != 1 || gather_node->outputs[0].empty()) return nullptr;

      if (cast_node->inputs.size() != 1 || cast_node->inputs[0] != gather_node->outputs[0]) return nullptr;
      if (cast_node->outputs.size() != 1 || cast_node->outputs[0].empty()) return nullptr;

      std::string final_embeddings_output = cast_node->outputs[0];
      if (reshape_node) {
        if (reshape_node->inputs.size() != 2 || reshape_node->inputs[0] != cast_node->outputs[0]) return nullptr;
        if (reshape_node->outputs.size() != 1 || reshape_node->outputs[0].empty()) return nullptr;
        final_embeddings_output = reshape_node->outputs[0];
      }
      for (const auto* cn : constant_nodes) {
        if (!reshape_node || cn->outputs.size() != 1 || cn->outputs[0] != reshape_node->inputs[1]) {
          return nullptr;
        }
      }
      if (!expected_embeddings_name.empty() && final_embeddings_output != expected_embeddings_name) {
        return nullptr;
      }
      if (!graph_outputs.empty()) {
        const bool has_present = hash_node->outputs.size() >= 2 && !hash_node->outputs[1].empty();
        for (const auto& gout : graph_outputs) {
          if (gout != final_embeddings_output && (!has_present || gout != hash_node->outputs[1])) {
            return nullptr;
          }
        }
      }

      auto find_init = [&](const std::string& name) -> const ParsedTensor* {
        for (const auto& t : inits) {
          if (t.name == name) return &t;
        }
        return nullptr;
      };

      const auto* mult_t = find_init(hash_node->inputs[1]);
      const auto* vocab_t = find_init(hash_node->inputs[2]);
      const auto* offset_t = (hash_node->inputs.size() > 4 && !hash_node->inputs[4].empty())
                                 ? find_init(hash_node->inputs[4])
                                 : nullptr;
      const auto* eos_t = (hash_node->inputs.size() > 5 && !hash_node->inputs[5].empty())
                              ? find_init(hash_node->inputs[5])
                              : nullptr;
      const auto* weight_t = find_init(gather_node->inputs[0]);
      const auto* scale_t = find_init(gather_node->inputs[2]);
      if (!mult_t || !vocab_t || !weight_t || !scale_t) return nullptr;
      if (hash_node->inputs.size() > 4 && !hash_node->inputs[4].empty() && !offset_t) return nullptr;
      if (hash_node->inputs.size() > 5 && !hash_node->inputs[5].empty() && !eos_t) return nullptr;
      if (weight_t->data_type != 17 || weight_t->dims.size() != 2 || weight_t->ext_location.empty()) return nullptr;
      if (weight_t->data_location != 0 && weight_t->data_location != 1) return nullptr;

      auto fp = std::make_unique<FastPath>();
      fp->max_ngram_size = GetIntAttr(*hash_node, "max_ngram_size", 0);
      fp->n_head_per_ngram = GetIntAttr(*hash_node, "n_head_per_ngram", 0);
      fp->ngram_pad_id = GetIntAttr(*hash_node, "pad_id", 0);
      fp->reset_on_eos = GetIntAttr(*hash_node, "reset_on_eos", 0) != 0;
      if (fp->max_ngram_size < 2 || fp->n_head_per_ngram < 1 ||
          (history_len > 0 && fp->max_ngram_size - 1 != history_len)) return nullptr;
      const int64_t state_len = fp->max_ngram_size - 1;
      if (fp->n_head_per_ngram > std::numeric_limits<int64_t>::max() / state_len) return nullptr;
      fp->num_heads = state_len * fp->n_head_per_ngram;
      fp->num_rows = weight_t->dims[0];
      fp->row_width = weight_t->dims[1];
      if (fp->num_rows <= 0 || fp->row_width <= 0) return nullptr;
      if (fp->num_heads > std::numeric_limits<int64_t>::max() / fp->row_width) return nullptr;
      if (fp->num_heads * fp->row_width != out_width) return nullptr;

      fp->multipliers = ExtractInt64(*mult_t, config_root, onnx_dir);
      fp->vocab_sizes = ExtractInt64(*vocab_t, config_root, onnx_dir);
      if (static_cast<int64_t>(fp->multipliers.size()) < fp->max_ngram_size ||
          static_cast<int64_t>(fp->vocab_sizes.size()) != fp->num_heads) return nullptr;
      for (int64_t vs : fp->vocab_sizes) {
        if (vs <= 0) return nullptr;
      }
      if (offset_t) {
        fp->head_offsets = ExtractInt64(*offset_t, config_root, onnx_dir);
        if (static_cast<int64_t>(fp->head_offsets.size()) != fp->num_heads) return nullptr;
        for (int64_t h = 0; h < fp->num_heads; ++h) {
          const int64_t offset = fp->head_offsets[static_cast<size_t>(h)];
          const int64_t vocab_size = fp->vocab_sizes[static_cast<size_t>(h)];
          if (offset < 0 || offset > std::numeric_limits<int64_t>::max() - vocab_size) {
            return nullptr;
          }
        }
      }
      if (eos_t) {
        auto ev = ExtractInt64(*eos_t, config_root, onnx_dir);
        if (ev.empty()) return nullptr;
        fp->has_eos = true;
        fp->eos_token_id = ev[0];
      }
      auto scales = ExtractFloat(*scale_t, config_root, onnx_dir);
      if (scales.size() != 1) return nullptr;
      const float scale = scales[0];
      for (uint32_t b = 0; b < 256; ++b) {
        fp->lut[b] = FloatToHalfBits(Fp8E4M3FnToFloat(static_cast<uint8_t>(b)) * scale);
      }

      const uint64_t u_rows = static_cast<uint64_t>(fp->num_rows);
      const uint64_t u_width = static_cast<uint64_t>(fp->row_width);
      if (u_rows > std::numeric_limits<uint64_t>::max() / u_width) return nullptr;
      const uint64_t table_bytes = u_rows * u_width;
      if (weight_t->has_ext_length && weight_t->ext_length != table_bytes) return nullptr;

      const auto data_path = ResolveSafePathUnderRoot(config_root, onnx_dir, weight_t->ext_location);
      if (data_path.empty()) return nullptr;
      fp->fd = ::open(data_path.c_str(), O_RDONLY);
      if (fp->fd < 0) return nullptr;
      struct stat st{};
      if (::fstat(fp->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return nullptr;
      const uint64_t data_file_size = static_cast<uint64_t>(st.st_size);
      if (weight_t->ext_offset > data_file_size ||
          table_bytes > data_file_size - weight_t->ext_offset ||
          weight_t->ext_offset >
              static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - table_bytes) {
        return nullptr;
      }
      ::fcntl(fp->fd, F_NOCACHE, 1);
      fp->data_offset = weight_t->ext_offset;

      // Configure 2-way set-associative hot row cache (default 262,144 rows = 32 MiB raw FP8).
      constexpr size_t kMaxCacheRows = 4u * 1024u * 1024u;
      constexpr size_t kMaxCacheBytes = 512u * 1024u * 1024u;
      size_t cache_rows = 262144;
      if (const char* env_rows = std::getenv("ORTGENAI_ENGRAM_CACHE_ROWS")) {
        uint64_t parsed = 0;
        if (ParseStrictUint64(env_rows, parsed)) {
          cache_rows = static_cast<size_t>(std::min<uint64_t>(parsed, kMaxCacheRows));
        } else {
          cache_rows = 0;
        }
      }
      const size_t max_rows_by_bytes = kMaxCacheBytes / static_cast<size_t>(fp->row_width);
      cache_rows = std::min(cache_rows, std::min(kMaxCacheRows, max_rows_by_bytes));
      if (cache_rows >= kWays) {
        size_t sets = 1;
        while (sets <= (cache_rows / kWays) / 2) sets <<= 1;
        fp->num_sets = sets;
        fp->set_mask = sets - 1;
        fp->cache_tags.assign(sets * kWays, -1);
        fp->cache_lru.assign(sets, 0);
        fp->cache_data.resize(sets * kWays * static_cast<size_t>(fp->row_width));
      }
      return fp;
    }

    static inline size_t HashRow(int64_t row) {
      uint64_t x = static_cast<uint64_t>(row);
      x ^= x >> 30;
      x *= 0xbf58476d1ce4e5b9ULL;
      x ^= x >> 27;
      x *= 0x94d049bb133111ebULL;
      x ^= x >> 31;
      return static_cast<size_t>(x);
    }

    struct FetchContext {
      int read_fd{-1};
      uint64_t base_off{0};
      size_t n_unique{0};
      size_t workers{0};
      size_t rw{0};
      const int64_t* urows{nullptr};
      uint8_t* fbuf{nullptr};
      std::atomic<int> io_error{0};
    };

    static void FetchWorker(void* raw_ctx, size_t w) {
      auto& ctx = *static_cast<FetchContext*>(raw_ctx);
      const size_t start = (w * ctx.n_unique) / ctx.workers;
      const size_t stop = ((w + 1) * ctx.n_unique) / ctx.workers;
      for (size_t idx = start; idx < stop; ++idx) {
        if (ctx.io_error.load(std::memory_order_relaxed) != 0) return;
        const off_t off =
            static_cast<off_t>(ctx.base_off + static_cast<uint64_t>(ctx.urows[idx]) * ctx.rw);
        uint8_t* dst = ctx.fbuf + idx * ctx.rw;
        size_t done = 0;
        while (done < ctx.rw) {
          const ssize_t n =
              ::pread(ctx.read_fd, dst + done, ctx.rw - done, off + static_cast<off_t>(done));
          if (n < 0) {
            if (errno == EINTR) continue;
            int expected = 0;
            const int err = errno != 0 ? errno : EIO;
            ctx.io_error.compare_exchange_strong(expected, err, std::memory_order_release,
                                                 std::memory_order_relaxed);
            return;
          }
          if (n == 0) {
            int expected = 0;
            ctx.io_error.compare_exchange_strong(expected, EIO, std::memory_order_release,
                                                 std::memory_order_relaxed);
            return;
          }
          done += static_cast<size_t>(n);
        }
      }
    }

    void Run(std::span<const RequestView> requests,
             std::span<uint8_t> out_bytes,
             std::span<int64_t> present_out,
             int64_t history_length,
             int64_t pad_id) const {
      const int64_t state_length = max_ngram_size - 1;
      if (history_length <= 0 || state_length > history_length) {
        throw std::runtime_error("Engine Engram history length is invalid.");
      }
      if (!present_out.empty()) {
        if (requests.size() > present_out.size() / static_cast<size_t>(history_length)) {
          throw std::runtime_error("Engine Engram present_tokens buffer is too small.");
        }
      }
      const size_t rw = static_cast<size_t>(row_width);
      const size_t heads = static_cast<size_t>(num_heads);
      const size_t row_bytes = heads * rw * sizeof(uint16_t);

      size_t total_tokens = 0;
      for (const auto& req : requests) {
        if (req.processed < 0 || static_cast<size_t>(req.processed) > req.history.size()) {
          throw std::runtime_error("Engine Engram request processed length exceeds history size.");
        }
        if (req.tokens.size() > std::numeric_limits<size_t>::max() - total_tokens) {
          throw std::runtime_error("Engine Engram token count overflows size_t.");
        }
        total_tokens += req.tokens.size();
      }
      if (total_tokens > 0) {
        if (out_bytes.size() % sizeof(uint16_t) != 0 ||
            (reinterpret_cast<uintptr_t>(out_bytes.data()) % alignof(uint16_t)) != 0 ||
            total_tokens > out_bytes.size() / row_bytes ||
            total_tokens > std::numeric_limits<size_t>::max() / heads) {
          throw std::runtime_error("Engine Engram output buffer does not match packed decoder rows.");
        }
      }
      const size_t total_lookups = total_tokens * heads;
      if (total_lookups > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Engine Engram lookup count exceeds uint32_t.");
      }

      const int64_t eos_val = has_eos ? eos_token_id : ngram_pad_id;
      const bool do_reset = reset_on_eos && has_eos;
      auto* out_fp16 = total_tokens > 0 ? reinterpret_cast<uint16_t*>(out_bytes.data()) : nullptr;

      std::vector<int64_t> row_indices(total_lookups);
      size_t token_offset = 0;
      size_t history_offset = 0;
      std::vector<int64_t> combined;
      for (const auto& req : requests) {
        const auto tokens = req.tokens;
        const auto history = req.history;
        const auto processed = static_cast<size_t>(req.processed);
        const size_t seq_len = tokens.size();
        combined.resize(static_cast<size_t>(state_length) + seq_len);
        std::fill_n(combined.data(), state_length, pad_id);
        const size_t hcount = std::min(static_cast<size_t>(state_length), processed);
        for (size_t i = 0; i < hcount; ++i) {
          combined[static_cast<size_t>(state_length) - hcount + i] =
              static_cast<int64_t>(history[processed - hcount + i]);
        }
        for (size_t i = 0; i < seq_len; ++i) {
          combined[static_cast<size_t>(state_length) + i] = static_cast<int64_t>(tokens[i]);
        }
        if (!present_out.empty()) {
          for (int64_t j = 0; j < state_length; ++j) {
            present_out[history_offset + static_cast<size_t>(j)] =
                combined[seq_len + static_cast<size_t>(j)];
          }
          for (int64_t j = state_length; j < history_length; ++j) {
            present_out[history_offset + static_cast<size_t>(j)] = pad_id;
          }
          history_offset += static_cast<size_t>(history_length);
        }

        for (size_t t = 0; t < seq_len; ++t) {
          const int64_t idx = state_length + static_cast<int64_t>(t);
          int64_t last_reset = -(state_length + 2);
          if (do_reset) {
            for (int64_t j = idx - 1; j >= idx - state_length && j >= 0; --j) {
              if (combined[static_cast<size_t>(j)] == eos_val) {
                last_reset = j;
                break;
              }
            }
          }
          int64_t* dst_idx = row_indices.data() + (token_offset + t) * heads;
          for (int64_t n = 2; n <= max_ngram_size; ++n) {
            int64_t mix = 0;
            for (int64_t k = 0; k < n; ++k) {
              const int64_t src = idx - k;
              const int64_t tok = (last_reset >= src) ? eos_val : combined[static_cast<size_t>(src)];
              const int64_t prod = WrappedMultiply(tok, multipliers[static_cast<size_t>(k)]);
              mix = (k == 0) ? prod : (mix ^ prod);
            }
            const int64_t base_h = (n - 2) * n_head_per_ngram;
            for (int64_t h = 0; h < n_head_per_ngram; ++h) {
              const int64_t oh = base_h + h;
              int64_t row = PositiveMod(mix, vocab_sizes[static_cast<size_t>(oh)]);
              if (!head_offsets.empty()) row = WrappedAdd(row, head_offsets[static_cast<size_t>(oh)]);
              dst_idx[oh] = row;
            }
          }
        }
        token_offset += seq_len;
      }

      if (total_lookups == 0) return;

      std::vector<uint32_t> miss_slots;
      miss_slots.reserve(total_lookups);

      // Phase 1: Probe in-RAM 2-way cache and immediately LUT-dequantize hits.
      if (num_sets > 0) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto* tags = const_cast<int64_t*>(cache_tags.data());
        auto* lru = const_cast<uint8_t*>(cache_lru.data());
        const uint8_t* cdata = cache_data.data();
        for (size_t i = 0; i < total_lookups; ++i) {
          int64_t row = row_indices[i];
          if (row < 0) row += num_rows;
          if (row < 0 || row >= num_rows) {
            std::fill_n(out_fp16 + i * rw, rw, static_cast<uint16_t>(0));
            continue;
          }
          const size_t set = HashRow(row) & set_mask;
          const size_t base = set * kWays;
          int hit_way = -1;
          if (tags[base] == row)
            hit_way = 0;
          else if (tags[base + 1] == row)
            hit_way = 1;
          if (hit_way >= 0) {
            lru[set] = static_cast<uint8_t>(hit_way ^ 1);
            const uint8_t* src = cdata + (base + static_cast<size_t>(hit_way)) * rw;
            uint16_t* dst = out_fp16 + i * rw;
            for (size_t j = 0; j < rw; ++j) dst[j] = lut[src[j]];
          } else {
            miss_slots.push_back(static_cast<uint32_t>(i));
          }
        }
      } else {
        for (size_t i = 0; i < total_lookups; ++i) {
          int64_t row = row_indices[i];
          if (row < 0) row += num_rows;
          if (row < 0 || row >= num_rows) {
            std::fill_n(out_fp16 + i * rw, rw, static_cast<uint16_t>(0));
          } else {
            miss_slots.push_back(static_cast<uint32_t>(i));
          }
        }
      }

      if (miss_slots.empty()) return;

      // Phase 2: Sort + deduplicate unique miss row indices by disk offset for NVMe locality.
      std::vector<std::pair<int64_t, uint32_t>> sorted_misses;
      sorted_misses.reserve(miss_slots.size());
      for (uint32_t slot : miss_slots) {
        int64_t row = row_indices[slot];
        if (row < 0) row += num_rows;
        sorted_misses.emplace_back(row, slot);
      }
      std::sort(sorted_misses.begin(), sorted_misses.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });

      std::vector<int64_t> unique_rows;
      std::vector<uint32_t> unique_run_end;
      unique_rows.reserve(sorted_misses.size());
      unique_run_end.reserve(sorted_misses.size());
      for (size_t i = 0; i < sorted_misses.size();) {
        const int64_t r = sorted_misses[i].first;
        size_t j = i + 1;
        while (j < sorted_misses.size() && sorted_misses[j].first == r) ++j;
        unique_rows.push_back(r);
        unique_run_end.push_back(static_cast<uint32_t>(j));
        i = j;
      }

      // Phase 3: Parallel F_NOCACHE pread() across up to 32 concurrent GCD workers (saturates Apple NVMe QD).
      const size_t n_unique = unique_rows.size();
      std::vector<uint8_t> fetched(n_unique * rw);
      const size_t workers = std::min<size_t>(n_unique, 32u);
      FetchContext ctx;
      ctx.read_fd = fd;
      ctx.base_off = data_offset;
      ctx.n_unique = n_unique;
      ctx.workers = workers;
      ctx.rw = rw;
      ctx.urows = unique_rows.data();
      ctx.fbuf = fetched.data();

      if (workers <= 1) {
        FetchWorker(&ctx, 0);
      } else {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(workers, q, &ctx, FetchWorker);
      }

      if (const int err = ctx.io_error.load(std::memory_order_acquire); err != 0) {
        throw std::runtime_error("Engine Engram external table read failed: " +
                                 std::string(std::strerror(err)));
      }

      // Phase 4: Populate cache and LUT-dequantize into output buffer.
      if (num_sets > 0) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto* tags = const_cast<int64_t*>(cache_tags.data());
        auto* lru = const_cast<uint8_t*>(cache_lru.data());
        auto* cdata = const_cast<uint8_t*>(cache_data.data());
        for (size_t u = 0; u < n_unique; ++u) {
          const int64_t row = unique_rows[u];
          const size_t set = HashRow(row) & set_mask;
          const size_t base = set * kWays;
          size_t way = (tags[base] == row) ? 0 : ((tags[base + 1] == row) ? 1 : static_cast<size_t>(lru[set]));
          tags[base + way] = row;
          lru[set] = static_cast<uint8_t>(way ^ 1);
          std::memcpy(cdata + (base + way) * rw, ctx.fbuf + u * rw, rw);
        }
      }

      size_t run_start = 0;
      for (size_t u = 0; u < n_unique; ++u) {
        const uint8_t* src = ctx.fbuf + u * rw;
        const size_t run_end = unique_run_end[u];
        for (size_t k = run_start; k < run_end; ++k) {
          uint16_t* dst = out_fp16 + static_cast<size_t>(sorted_misses[k].second) * rw;
          for (size_t j = 0; j < rw; ++j) dst[j] = lut[src[j]];
        }
        run_start = run_end;
      }
    }
  };

  static bool IsPlainCpuProviderName(std::string_view name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) {
      lower.push_back(static_cast<char>(std::tolower(c)));
    }
    return lower == "cpu" || lower == "cpuexecutionprovider";
  }

  static bool CanUseDiskFastPath(const Config& config) {
    if (config.memory_assets_only_ || config.config_path.string().empty()) return false;
    if (config.model_data_spans_.count(config.model.engram.filename) != 0) return false;
    if (!config.external_data_spans_.empty()) return false;
    if (config.model.engram.run_options.has_value() && !config.model.engram.run_options->empty()) {
      return false;
    }
    const bool explicit_engram_opts = config.model.engram.session_options.has_value();
    const auto& opts = explicit_engram_opts
                           ? *config.model.engram.session_options
                           : config.model.decoder.session_options;
    if (opts.enable_profiling.has_value() && !opts.enable_profiling->empty()) return false;
    if (opts.custom_ops_library.has_value() && !opts.custom_ops_library->empty()) return false;
    if (!opts.custom_ops_libraries.empty()) return false;
    for (const auto& provider : opts.providers) {
      if (!IsPlainCpuProviderName(provider)) return false;
    }
    for (const auto& po : opts.provider_options) {
      if (!IsPlainCpuProviderName(po.name) || !po.options.empty()) return false;
    }
    for (const auto& entry : opts.config_entries) {
      if (explicit_engram_opts && !entry.first.empty()) return false;
      if (entry.first == "session.model_external_initializers_file_folder_path" && !entry.second.empty()) {
        return false;
      }
    }
    return true;
  }

  CpuEngram(const DecoderOnly_Model& model, std::unique_ptr<FastPath> fp,
            ONNXTensorElementDataType out_type, int64_t out_width)
      : config{model.config_->model.engram},
        session{nullptr},
        type{out_type},
        width{out_width},
        history_length{fp->max_ngram_size - 1},
        pad_id{model.config_->model.decoder.ple_token_pad_id},
        fast_path{std::move(fp)} {}
#endif

  explicit CpuEngram(const DecoderOnly_Model& model)
      : config{model.config_->model.engram}, session{nullptr}, pad_id{model.config_->model.decoder.ple_token_pad_id} {
    const auto& decoder_input = model.config_->model.decoder.inputs.engram_embeddings;
    const auto decoder_shape = model.session_info_.GetInputShape(decoder_input);
    const auto decoder_type = model.session_info_.GetInputDataType(decoder_input);
#if defined(__APPLE__)
    if (CanUseDiskFastPath(*model.config_) && decoder_shape.size() == 2 && decoder_shape[1] > 0) {
      int64_t expected_history_len = 0;
      bool history_input_ok = true;
      if (model.session_info_.HasInput(config.outputs.present_tokens)) {
        const auto shape = model.session_info_.GetInputShape(config.outputs.present_tokens);
        if (model.session_info_.GetInputDataType(config.outputs.present_tokens) !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            shape.size() != 2 || shape[1] <= 0) {
          history_input_ok = false;
        } else {
          expected_history_len = shape[1];
        }
      }
      if (history_input_ok) {
        fast_path = FastPath::TryCreate(
            std::filesystem::path{model.config_->config_path.string()}, config.filename,
            decoder_type, decoder_shape[1], expected_history_len,
            config.inputs.input_ids, config.inputs.past_tokens,
            config.outputs.embeddings, config.outputs.present_tokens);
      }
    }
    if (fast_path) {
      type = decoder_type;
      width = decoder_shape[1];
      history_length = fast_path->max_ngram_size - 1;
      return;
    }
#endif
    session = model.EnsureEngramSession();
    if (session == nullptr) {
      throw std::runtime_error("Engine Engram requires an engram session.");
    }
    SessionInfo engram_info;
    engram_info.Add(*session);
    const auto history_shape = engram_info.GetInputShape(config.inputs.past_tokens);
    const auto output_shape = engram_info.GetOutputShape(config.outputs.embeddings);
    type = engram_info.GetOutputDataType(config.outputs.embeddings);
    if (engram_info.GetInputDataType(config.inputs.input_ids) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        engram_info.GetInputDataType(config.inputs.past_tokens) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        history_shape.size() != 2 || history_shape[1] <= 0 ||
        output_shape.size() != 3 || output_shape[2] <= 0 ||
        decoder_shape.size() != 2 || decoder_shape[1] != output_shape[2] ||
        decoder_type != type) {
      throw std::runtime_error("Engine Engram output must match the packed decoder Engram input.");
    }
    history_length = history_shape[1];
    width = output_shape[2];
    if (model.session_info_.HasInput(config.outputs.present_tokens)) {
      const auto shape = model.session_info_.GetInputShape(config.outputs.present_tokens);
      if (model.session_info_.GetInputDataType(config.outputs.present_tokens) != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          shape.size() != 2 || shape[1] != history_length) {
        throw std::runtime_error("Engram token history must match the packed decoder history input.");
      }
    }
    run_options = OrtRunOptions::Create();
    if (config.run_options) {
      for (const auto& [key, value] : *config.run_options) {
        run_options->AddConfigEntry(key.c_str(), value.c_str());
      }
    }
  }

  void Run(std::span<const std::shared_ptr<Request>> requests, Tensor& output,
           CpuEmbedding::Workspace& workspace, Tensor* present_tokens) const {
    auto bytes = workspace.Prepare(output);
    auto host = bytes.CpuSpan();
    const size_t row_bytes = static_cast<size_t>(width) * Ort::SizeOf(type);
    DeviceSpan<int64_t> present_span;
    if (present_tokens) present_span = present_tokens->GetDeviceSpan<int64_t>();
#if defined(__APPLE__)
    if (fast_path) {
      std::vector<FastPath::RequestView> views;
      views.reserve(requests.size());
      for (const auto& req : requests) {
        views.push_back({req->UnprocessedTokensCpu(), req->TokensCpu(),
                         static_cast<int64_t>(req->ProcessedSequenceLength())});
      }
      fast_path->Run(views,
                     host,
                     present_tokens ? present_span.CpuSpan() : std::span<int64_t>{},
                     history_length,
                     pad_id);
      if (present_tokens) present_span.CopyCpuToDevice();
      workspace.Upload();
      return;
    }
#endif
    const auto& cpu_memory = GetDeviceInterface(DeviceType::CPU)->GetAllocator().GetInfo();
    size_t offset = 0;
    size_t history_offset = 0;
    for (const auto& request : requests) {
      const auto tokens = request->UnprocessedTokensCpu();
      const auto history = request->TokensCpu();
      const auto processed = static_cast<size_t>(request->ProcessedSequenceLength());
      if (processed > history.size() || (offset + tokens.size()) * row_bytes > host.size_bytes()) {
        throw std::runtime_error("Engine Engram tokens do not match the packed decoder rows.");
      }
      auto& ids = workspace.engram_input_ids;
      auto& past = workspace.engram_past_tokens;
      ids.assign(tokens.begin(), tokens.end());
      past.assign(static_cast<size_t>(history_length), pad_id);
      const size_t count = std::min(past.size(), processed);
      std::transform(history.begin() + processed - count, history.begin() + processed,
                     past.end() - count, [](int32_t token) { return static_cast<int64_t>(token); });
      const std::array<int64_t, 2> ids_shape{1, static_cast<int64_t>(ids.size())};
      const std::array<int64_t, 2> past_shape{1, history_length};
      const std::array<int64_t, 3> embeddings_shape{1, static_cast<int64_t>(ids.size()), width};
      auto ids_tensor = OrtValue::CreateTensor(cpu_memory, ids.data(), ids.size() * sizeof(int64_t),
                                               ids_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      auto past_tensor = OrtValue::CreateTensor(cpu_memory, past.data(), past.size() * sizeof(int64_t),
                                                past_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      // The workspace owns any physical pinning; this is a host tensor, as in CpuEmbedding::Run.
      auto embeddings = OrtValue::CreateTensor(cpu_memory, host.data() + offset * row_bytes,
                                               ids.size() * row_bytes, embeddings_shape, type);
      auto present = present_tokens
                         ? OrtValue::CreateTensor(cpu_memory, present_span.CpuSpan().data() + history_offset,
                                                  static_cast<size_t>(history_length) * sizeof(int64_t),
                                                  past_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
                         : OrtValue::CreateTensor(GetDeviceInterface(DeviceType::CPU)->GetAllocator(),
                                                  past_shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
      const char* input_names[]{config.inputs.input_ids.c_str(), config.inputs.past_tokens.c_str()};
      OrtValue* input_values[]{ids_tensor.get(), past_tensor.get()};
      const char* output_names[]{config.outputs.embeddings.c_str(), config.outputs.present_tokens.c_str()};
      OrtValue* output_values[]{embeddings.get(), present.get()};
      session->Run(run_options.get(), input_names, input_values, 2, output_names, output_values, 2);
      offset += ids.size();
      history_offset += static_cast<size_t>(history_length);
    }
    if (present_tokens) present_span.CopyCpuToDevice();
    workspace.Upload();
  }

  const Config::Model::Engram& config;
  OrtSession* session;
  std::unique_ptr<OrtRunOptions> run_options;
  ONNXTensorElementDataType type{};
  int64_t width{};
  int64_t history_length{};
  int64_t pad_id{};
#if defined(__APPLE__)
  std::unique_ptr<FastPath> fast_path;
#endif
};

std::shared_ptr<const CpuEngram> TryCreateFastCpuEngram(const DecoderOnly_Model& model) {
#if defined(__APPLE__)
  const auto& config = model.config_->model.engram;
  if (config.filename.empty() || !CpuEngram::CanUseDiskFastPath(*model.config_)) return nullptr;
  const auto& decoder_input = model.config_->model.decoder.inputs.engram_embeddings;
  if (!model.session_info_.HasInput(decoder_input)) return nullptr;
  const auto decoder_shape = model.session_info_.GetInputShape(decoder_input);
  const auto decoder_type = model.session_info_.GetInputDataType(decoder_input);
  if (decoder_shape.size() != 2 || decoder_shape[1] <= 0) return nullptr;
  int64_t expected_history_len = 0;
  if (model.session_info_.HasInput(config.outputs.present_tokens)) {
    const auto shape = model.session_info_.GetInputShape(config.outputs.present_tokens);
    if (model.session_info_.GetInputDataType(config.outputs.present_tokens) !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        shape.size() != 2 || shape[1] <= 0) {
      return nullptr;
    }
    expected_history_len = shape[1];
  }
  auto fp = CpuEngram::FastPath::TryCreate(
      std::filesystem::path{model.config_->config_path.string()}, config.filename,
      decoder_type, decoder_shape[1], expected_history_len,
      config.inputs.input_ids, config.inputs.past_tokens,
      config.outputs.embeddings, config.outputs.present_tokens);
  if (!fp) return nullptr;
  return std::make_shared<CpuEngram>(model, std::move(fp), decoder_type, decoder_shape[1]);
#else
  (void)model;
  return nullptr;
#endif
}

#if defined(__APPLE__)
struct FastCpuEngramTestHandle::Impl {
  std::unique_ptr<CpuEngram::FastPath> fast_path;
};

FastCpuEngramTestHandle::FastCpuEngramTestHandle(std::unique_ptr<Impl> impl)
    : impl_{std::move(impl)} {}

FastCpuEngramTestHandle::~FastCpuEngramTestHandle() = default;

bool FastCpuEngramTestHandle::CanUseDiskFastPath(const Config& config) {
  return CpuEngram::CanUseDiskFastPath(config);
}

std::unique_ptr<FastCpuEngramTestHandle> FastCpuEngramTestHandle::TryCreate(
    const std::string& config_dir,
    const std::string& onnx_filename,
    int64_t expected_width,
    int64_t expected_history_length) {
  auto fp = CpuEngram::FastPath::TryCreate(
      std::filesystem::path{config_dir}, onnx_filename,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, expected_width, expected_history_length);
  if (!fp) return nullptr;
  auto impl = std::make_unique<Impl>();
  impl->fast_path = std::move(fp);
  return std::unique_ptr<FastCpuEngramTestHandle>(new FastCpuEngramTestHandle(std::move(impl)));
}

void FastCpuEngramTestHandle::Run(std::span<const FastCpuEngramTestRequest> requests,
                                  std::span<uint8_t> embeddings_out,
                                  std::span<int64_t> present_tokens_out,
                                  int64_t history_length,
                                  int64_t pad_id) const {
  std::vector<CpuEngram::FastPath::RequestView> views;
  views.reserve(requests.size());
  for (const auto& req : requests) {
    views.push_back({req.tokens, req.history, req.processed});
  }
  impl_->fast_path->Run(views, embeddings_out, present_tokens_out, history_length, pad_id);
}

int64_t FastCpuEngramTestHandle::HistoryLength() const {
  return impl_->fast_path->max_ngram_size - 1;
}

int64_t FastCpuEngramTestHandle::Width() const {
  return impl_->fast_path->num_heads * impl_->fast_path->row_width;
}
#endif

namespace {

int32_t CheckedMetadataLength(size_t value, const char* name) {
  if (value > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::runtime_error(std::string{name} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

int32_t CheckedMetadataLength(int64_t value, const char* name) {
  if (value < 0 || value > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error(std::string{name} + " is outside the int32 attention metadata range.");
  }
  return static_cast<int32_t>(value);
}

int32_t CheckedMetadataLength(size_t count, size_t block_size, const char* name) {
  const size_t int32_max = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  if (count > int32_max / block_size) {
    throw std::runtime_error(std::string{name} + " exceeds the int32 attention metadata range.");
  }
  return static_cast<int32_t>(count * block_size);
}

}  // namespace

AttentionMetadataValues GetAttentionMetadataForPlan(const StepPlan& plan) {
  AttentionMetadataValues metadata;
  for (const auto& entry : plan.requests) {
    metadata.max_query_len_bound =
        std::max(metadata.max_query_len_bound,
                 CheckedMetadataLength(entry.unprocessed_token_count, "Query length"));
    metadata.max_kv_len_bound =
        std::max(metadata.max_kv_len_bound,
                 CheckedMetadataLength(entry.target_cache_slots, "KV length"));
  }
  metadata.max_kv_len_lower_bound = metadata.max_kv_len_bound;
  return metadata;
}

AttentionMetadataValues GetAttentionMetadataForGraph(size_t max_query_len, size_t block_table_columns,
                                                     size_t block_size) {
  if (block_table_columns == 0 || block_size == 0) {
    throw std::runtime_error("Captured attention metadata requires non-zero block-table columns and block size.");
  }
  if (max_query_len == 0) {
    throw std::runtime_error("Captured attention metadata requires a non-zero query length.");
  }

  size_t max_kv_len_lower_bound = 1;
  if (block_table_columns > kMinGraphBlockTableColumns) {
    // Graph shapes use 8, 16, 32, ... columns, with the configured maximum possibly truncating the
    // final bucket. Reaching a bucket wider than eight proves that the longest live table exceeded
    // the preceding power-of-two boundary because capturable decode steps reserve exactly the blocks
    // needed by their current KV length. This remains true when the graph is reused for different
    // requests, unlike the exact length observed during capture.
    size_t preceding_bucket = 1;
    while (preceding_bucket <= (block_table_columns - 1) / 2) {
      preceding_bucket *= 2;
    }
    max_kv_len_lower_bound =
        static_cast<size_t>(CheckedMetadataLength(preceding_bucket, block_size, "KV lower bound")) + 1;
  }

  return {
      CheckedMetadataLength(max_query_len, "Query length"),
      CheckedMetadataLength(block_table_columns, block_size, "KV length"),
      CheckedMetadataLength(max_kv_len_lower_bound, "KV lower bound"),
  };
}

AttentionMetadataValues GetAttentionMetadataForGraphStep(
    const AttentionMetadataValues& exact_metadata, size_t block_table_columns, size_t block_size) {
  // Every request in a capturable step carries the same token count, so the step's own query bound
  // is exactly the bound for every step this graph will serve.
  auto metadata = GetAttentionMetadataForGraph(
      static_cast<size_t>(exact_metadata.max_query_len_bound), block_table_columns, block_size);
  if (exact_metadata.max_query_len_bound > metadata.max_query_len_bound ||
      exact_metadata.max_kv_len_bound > metadata.max_kv_len_bound) {
    throw std::runtime_error("Captured attention metadata upper bounds do not cover the current step.");
  }
  if (exact_metadata.max_kv_len_lower_bound < metadata.max_kv_len_lower_bound) {
    // The lower bound is only a backend-selection hint. If reservation policy ever gets ahead of
    // the live KV length, keep the graph correct and conservatively disable lower-bound optimizations.
    metadata.max_kv_len_lower_bound = 1;
  }
  return metadata;
}

AttentionMetadataValues GetAttentionMetadataForGraphStep(
    const StepPlan& plan, size_t block_table_columns, size_t block_size) {
  return GetAttentionMetadataForGraphStep(
      GetAttentionMetadataForPlan(plan), block_table_columns, block_size);
}

std::array<int32_t, kAttentionMetadataElementCount> PackAttentionMetadata(
    const AttentionMetadataValues& metadata) {
  return {
      metadata.max_query_len_bound,
      metadata.max_kv_len_bound,
      metadata.max_kv_len_lower_bound,
  };
}

std::array<int32_t, kSparseAttentionMetadataElementCount> PackSparseAttentionMetadata(
    const AttentionMetadataValues& metadata) {
  return {
      metadata.max_query_len_bound,
      0,
      metadata.max_kv_len_bound,
      0,
      metadata.max_kv_len_bound,
  };
}

std::vector<size_t> GetSelectedLogitsIndices(const StepPlan& plan) {
  size_t row_count = plan.requests.size();
  for (const auto& entry : plan.requests) {
    row_count += entry.draft_token_count;
  }
  std::vector<size_t> indices;
  indices.reserve(row_count);
  for (const auto& entry : plan.requests) {
    if (entry.logits_row_index < entry.packed_token_offset + entry.draft_token_count) {
      throw std::runtime_error("Draft verification logits precede the request's packed token range.");
    }
    // CUDA Gather writes zeros for an out-of-range index instead of failing.
    if (entry.logits_row_index >= plan.token_count) {
      throw std::runtime_error("A selected logits row lies past the step's packed token range.");
    }
    for (size_t draft = entry.draft_token_count; draft > 0; --draft) {
      indices.push_back(entry.logits_row_index - draft);
    }
    indices.push_back(entry.logits_row_index);
  }
  return indices;
}

bool DecoderLogitsArePerToken(const Model& model) {
  // Logits with a symbolic batch_size first dimension hold one row per request. Other first
  // dimensions either hold every packed row or the rows selected through logits_indices.
  const auto logits_symbolic_shape =
      model.session_info_.GetOutputSymbolicShape(model.config_->model.decoder.outputs.logits);
  return logits_symbolic_shape.empty() ||
         logits_symbolic_shape[0] == nullptr ||
         std::string_view(logits_symbolic_shape[0]) != "batch_size";
}

bool DecoderLogitsAreSelected(const Model& model) {
  const auto& name = model.config_->model.decoder.inputs.logits_indices;
  if (name.empty() || !model.session_info_.HasInput(name)) {
    return false;
  }
  if (!DecoderLogitsArePerToken(model)) {
    throw std::runtime_error(
        "A decoder with a logits_indices input must emit the selected rows, not batch_size logits rows.");
  }
  return true;
}

size_t PackedPositionIdPlanes(const Model& model) {
  const auto& position_ids = model.config_->model.decoder.inputs.position_ids;
  if (!model.session_info_.HasInput(position_ids)) {
    return 0;
  }
  return model.session_info_.GetInputShape(position_ids).size() == 2 ? 3 : 1;
}

namespace {

// Every persistent buffer a capturable decode step needs, as a type and a shape. The constructor
// allocates from this list and the engine's memory budget prices it, so the two cannot disagree.
// A buffer the model does not use carries an empty shape.
struct GraphBufferPlan {
  enum Slot {
    kInputIds,
    kEmbeddings,
    kEngramEmbeddings,
    kEngramPresentTokens,
    kCumulativeSequenceLengths,
    kPastSequenceLengths,
    kPositionIds,
    kRotaryPositionIds,
    kLogitsIndices,
    kLogits,
    kHiddenStatesInput,
    kHiddenStates,
    kAuxHiddenStates,
    kTreeParentIds,
    kSlotCount,
  };

  struct Buffer {
    ONNXTensorElementDataType type{};
    std::vector<int64_t> shape;
  };

  size_t max_batch_size{};
  size_t max_query_tokens{};
  size_t max_token_rows{};
  std::array<Buffer, kSlotCount> buffers;
};

GraphBufferPlan PlanGraphBuffers(const Model& model, size_t position_planes,
                                 size_t max_query_tokens_per_request) {
  GraphBufferPlan plan;
  plan.max_batch_size = model.config_->engine.dynamic_batching->max_batch_size;
  const bool logits_are_per_token = DecoderLogitsArePerToken(model);
  // A speculative step submits the drafted tokens plus the token the target always advances, so the
  // packed row count is a multiple of the batch rather than equal to it. A model whose logits carry
  // one row per request cannot verify drafts at all, so its steps are always one token wide.
  plan.max_query_tokens =
      logits_are_per_token ? std::max<size_t>(max_query_tokens_per_request, 1) : 1;
  const auto max_dimension = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  if (plan.max_batch_size == 0 || plan.max_batch_size >= max_dimension ||
      plan.max_batch_size > max_dimension / plan.max_query_tokens) {
    throw std::runtime_error("CUDA graph packed row count is invalid or exceeds int64_t.");
  }
  plan.max_token_rows = plan.max_batch_size * plan.max_query_tokens;
  const size_t scheduled_token_cap = model.config_->engine.dynamic_batching->max_scheduled_tokens;
  if (scheduled_token_cap != 0) {
    plan.max_token_rows =
        std::max(plan.max_batch_size, std::min(plan.max_token_rows, scheduled_token_cap));
  }
  if (position_planes > max_dimension / plan.max_token_rows) {
    throw std::runtime_error("CUDA graph position row count exceeds int64_t.");
  }

  const auto rows = static_cast<int64_t>(plan.max_token_rows);
  const auto batch = static_cast<int64_t>(plan.max_batch_size);
  const int64_t hidden_size = model.config_->model.decoder.hidden_size;

  plan.buffers[GraphBufferPlan::kInputIds] = {Ort::TypeToTensorType<int64_t>, {rows}};
  if (!model.config_->model.embedding.filename.empty()) {
    const auto& name = model.config_->model.decoder.inputs.embeddings;
    plan.buffers[GraphBufferPlan::kEmbeddings] = {
        model.session_info_.GetInputDataType(name),
        {rows, hidden_size}};
  }
  if (!model.config_->model.engram.filename.empty()) {
    const auto& name = model.config_->model.decoder.inputs.engram_embeddings;
    plan.buffers[GraphBufferPlan::kEngramEmbeddings] = {
        model.session_info_.GetInputDataType(name), {rows, model.session_info_.GetInputShape(name).back()}};
  }
  plan.buffers[GraphBufferPlan::kCumulativeSequenceLengths] = {Ort::TypeToTensorType<int32_t>,
                                                               {batch + 1}};
  const auto& engram_tokens_name = model.config_->model.engram.outputs.present_tokens;
  if (!model.config_->model.engram.filename.empty() && model.session_info_.HasInput(engram_tokens_name)) {
    plan.buffers[GraphBufferPlan::kEngramPresentTokens] = {
        Ort::TypeToTensorType<int64_t>, {batch, model.session_info_.GetInputShape(engram_tokens_name)[1]}};
  }
  plan.buffers[GraphBufferPlan::kPastSequenceLengths] = {Ort::TypeToTensorType<int32_t>, {batch}};
  if (position_planes != 0) {
    plan.buffers[GraphBufferPlan::kPositionIds] = {
        Ort::TypeToTensorType<int64_t>, {static_cast<int64_t>(position_planes) * rows}};
  }
  if (!model.config_->model.decoder.inputs.rotary_position_ids.empty()) {
    plan.buffers[GraphBufferPlan::kRotaryPositionIds] = {
        Ort::TypeToTensorType<int64_t>, {3, batch, model.config_->model.context_length}};
  }
  if (DecoderLogitsAreSelected(model)) {
    plan.buffers[GraphBufferPlan::kLogitsIndices] = {
        Ort::TypeToTensorType<int32_t>, {rows}};
  }
  plan.buffers[GraphBufferPlan::kLogits] = {
      model.session_info_.GetOutputDataType(model.config_->model.decoder.outputs.logits),
      {logits_are_per_token ? rows : batch, static_cast<int64_t>(model.config_->model.vocab_size)}};

  const auto& hidden_states_input_name = model.config_->model.decoder.inputs.hidden_states;
  if (!hidden_states_input_name.empty() && model.session_info_.HasInput(hidden_states_input_name)) {
    const auto shape = model.session_info_.GetInputShape(hidden_states_input_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("hidden_states input must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kHiddenStatesInput] = {
        model.session_info_.GetInputDataType(hidden_states_input_name), {rows, shape[1]}};
  }

  const auto& hidden_states_name = model.config_->model.decoder.outputs.hidden_states;
  if (model.config_->engine.hidden_states_output_required &&
      !hidden_states_name.empty() && model.session_info_.HasOutput(hidden_states_name)) {
    const auto shape = model.session_info_.GetOutputShape(hidden_states_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("hidden_states output must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kHiddenStates] = {
        model.session_info_.GetOutputDataType(hidden_states_name), {rows, shape[1]}};
  }

  const auto& aux_hidden_states_name = model.config_->model.decoder.outputs.aux_hidden_states;
  if (model.config_->engine.aux_hidden_states_output_required &&
      !aux_hidden_states_name.empty() && model.session_info_.HasOutput(aux_hidden_states_name)) {
    const auto shape = model.session_info_.GetOutputShape(aux_hidden_states_name);
    if (shape.size() != 2 || shape[1] <= 0) {
      throw std::runtime_error("aux_hidden_states must be 2-D with a static width.");
    }
    plan.buffers[GraphBufferPlan::kAuxHiddenStates] = {
        model.session_info_.GetOutputDataType(aux_hidden_states_name), {rows, shape[1]}};
  }
  const auto& tree_parent_ids_name = model.config_->model.decoder.inputs.tree_parent_ids;
  if (!tree_parent_ids_name.empty() && model.session_info_.HasInput(tree_parent_ids_name)) {
    plan.buffers[GraphBufferPlan::kTreeParentIds] = {Ort::TypeToTensorType<int32_t>, {rows}};
  }
  return plan;
}

}  // namespace

size_t VarlenGraphBufferBytes(const Model& model, size_t position_planes,
                              size_t max_query_tokens_per_request) {
  const auto plan = PlanGraphBuffers(model, position_planes, max_query_tokens_per_request);
  size_t bytes = 0;
  for (const auto& buffer : plan.buffers) {
    if (buffer.shape.empty()) {
      continue;
    }
    const auto elements = static_cast<size_t>(ElementCountFromShape(buffer.shape));
    const size_t element_size = Ort::SizeOf(buffer.type);
    if (element_size != 0 && elements > (std::numeric_limits<size_t>::max() - bytes) / element_size) {
      throw std::runtime_error("CUDA graph buffer bytes overflow size_t.");
    }
    bytes += elements * element_size;
  }
  return bytes;
}

VarlenGraphBuffers::VarlenGraphBuffers(DecoderOnly_Model& model, size_t position_planes,
                                       size_t max_query_tokens_per_request) {
  const auto plan = PlanGraphBuffers(model, position_planes, max_query_tokens_per_request);
  max_batch_size = plan.max_batch_size;
  max_query_tokens = plan.max_query_tokens;
  max_token_rows = plan.max_token_rows;

  auto make = [&](GraphBufferPlan::Slot slot) -> std::unique_ptr<Tensor> {
    const auto& buffer = plan.buffers[slot];
    if (buffer.shape.empty()) {
      return nullptr;
    }
    auto* device = slot == GraphBufferPlan::kLogits
                       ? model.p_device_logits_
                       : model.p_device_inputs_;
    auto tensor = std::make_unique<Tensor>(device, buffer.type);
    tensor->CreateTensor(buffer.shape, /*make_static=*/true);
    return tensor;
  };

  input_ids = make(GraphBufferPlan::kInputIds);
  embeddings = make(GraphBufferPlan::kEmbeddings);
  engram_embeddings = make(GraphBufferPlan::kEngramEmbeddings);
  engram_present_tokens = make(GraphBufferPlan::kEngramPresentTokens);
  cumulative_sequence_lengths = make(GraphBufferPlan::kCumulativeSequenceLengths);
  past_sequence_lengths = make(GraphBufferPlan::kPastSequenceLengths);
  position_ids = make(GraphBufferPlan::kPositionIds);
  rotary_position_ids = make(GraphBufferPlan::kRotaryPositionIds);
  logits_indices = make(GraphBufferPlan::kLogitsIndices);
  logits = make(GraphBufferPlan::kLogits);
  hidden_states_input = make(GraphBufferPlan::kHiddenStatesInput);
  hidden_states = make(GraphBufferPlan::kHiddenStates);
  aux_hidden_states = make(GraphBufferPlan::kAuxHiddenStates);
  tree_parent_ids = make(GraphBufferPlan::kTreeParentIds);
}

std::optional<GraphAnnotationIds::Key> DecodeGraphKey(size_t batch_size, size_t tokens_per_request,
                                                      size_t block_table_columns,
                                                      size_t state_binding_key,
                                                      size_t state_binding_domain,
                                                      const OrtSession* decoder_session,
                                                      bool indexshare_decode,
                                                      size_t extra_binding_layout_key) {
  if (batch_size == 0 || tokens_per_request == 0 || block_table_columns == 0) {
    return std::nullopt;
  }
  // Block table columns are bucketed to powers of two by the cache, so the exponent identifies the
  // bucket. This is only injective because GetGraphBlockTableColumns can hand out nothing but
  // {8, 16, 32, ...} below the configured maximum plus the maximum itself; two genuinely different
  // widths sharing an id would replay launches recorded against the wrong block-table shape.
  size_t columns_bucket = 0;
  while ((size_t{1} << columns_bucket) < block_table_columns) {
    ++columns_bucket;
  }
  return GraphAnnotationIds::Key{batch_size, tokens_per_request, columns_bucket, state_binding_key,
                                 state_binding_domain, reinterpret_cast<size_t>(decoder_session),
                                 static_cast<size_t>(indexshare_decode), extra_binding_layout_key};
}

Tensor* VarlenDecodeWorkspace::AcquireSlot(std::unique_ptr<Tensor>& slot,
                                           size_t& capacity_bytes,
                                           DeviceInterface* device,
                                           ONNXTensorElementDataType type,
                                           std::span<const int64_t> shape,
                                           size_t max_reusable_bytes) {
  if (!device || device->GetType() != DeviceType::CPU) {
    return nullptr;
  }
  const size_t elem_size = Ort::SizeOf(type);
  const size_t elem_count = ElementCountFromShape(shape);
  if (elem_size == 0 || elem_count == 0 || elem_count > max_reusable_bytes / elem_size) {
    return nullptr;
  }
  const size_t needed = elem_size * elem_count;
  if (!slot || slot->GetType() != type || needed > capacity_bytes) {
    auto replacement = std::make_unique<Tensor>(device, type);
    replacement->CreateTensor(shape, /*make_static=*/true, needed);
    slot = std::move(replacement);
    capacity_bytes = needed;
  } else {
    slot->CreateTensor(shape, /*make_static=*/true);
  }
  return slot.get();
}

Tensor* VarlenDecodeWorkspace::AcquireLogits(DeviceInterface* device,
                                             ONNXTensorElementDataType type,
                                             std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableLogitsBytes = 32u * 1024u * 1024u;
  return AcquireSlot(logits_, logits_capacity_bytes_, device, type, shape, kMaxReusableLogitsBytes);
}

Tensor* VarlenDecodeWorkspace::AcquireHiddenStates(DeviceInterface* device,
                                                   ONNXTensorElementDataType type,
                                                   std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableHiddenBytes = 8u * 1024u * 1024u;
  return AcquireSlot(hidden_states_, hidden_capacity_bytes_, device, type, shape,
                     kMaxReusableHiddenBytes);
}

Tensor* VarlenDecodeWorkspace::AcquireAuxHiddenStates(DeviceInterface* device,
                                                      ONNXTensorElementDataType type,
                                                      std::span<const int64_t> shape) {
  constexpr size_t kMaxReusableAuxBytes = 8u * 1024u * 1024u;
  return AcquireSlot(aux_hidden_states_, aux_capacity_bytes_, device, type, shape,
                     kMaxReusableAuxBytes);
}

VarlenDecoderIO::VarlenDecoderIO(std::shared_ptr<DecoderOnly_Model> model,
                                 ScheduledRequests& scheduled_requests,
                                 std::shared_ptr<CacheManager> cache_manager,
                                 const ExecutionContext* execution_context,
                                 VarlenGraphBuffers* graph_buffers,
                                 size_t position_planes,
                                 CpuEmbedding::Workspace* embedding_workspace,
                                 VarlenDecodeWorkspace* decode_workspace)
    : DecoderIO(model, scheduled_requests, cache_manager),
      graph_buffers_{graph_buffers},
      plan_{execution_context ? execution_context->plan : nullptr},
      block_table_columns_{
          execution_context ? execution_context->block_table_columns : 0},
      input_ids_{execution_context ? execution_context->input_ids : DeviceSpan<int32_t>{}},
      hidden_states_input_{
          execution_context ? execution_context->hidden_states_input : nullptr},
      position_planes_{position_planes},
      embedding_workspace_{embedding_workspace ? embedding_workspace : &local_embedding_workspace_},
      decode_workspace_{decode_workspace} {
  logits_are_per_token_ = DecoderLogitsArePerToken(*model);
  logits_are_selected_ = DecoderLogitsAreSelected(*model);

  PrepareInputIds(model, scheduled_requests);
  PreparePositionIds(model, scheduled_requests);
  PrepareTreeParentIds(model, scheduled_requests);
  PrepareRotaryPositionIds(model, scheduled_requests);
  PrepareAttentionMetadata(model, scheduled_requests);
  PrepareHiddenStatesInput(model, scheduled_requests);
  PrepareLogitsIndices(model, scheduled_requests);
  PrepareLogits(model, scheduled_requests);
  PrepareHiddenStates(model, scheduled_requests);
  PrepareAuxHiddenStates(model, scheduled_requests);

  auto cache = cache_manager->Cache();
  for (size_t i = 0; i < cache->input_names_.size(); ++i) {
    input_names_.push_back(cache->input_names_[i]);
    inputs_.push_back(cache->inputs_[i]);
  }

  for (size_t i = 0; i < cache->output_names_.size(); ++i) {
    output_names_.push_back(cache->output_names_[i]);
    outputs_.push_back(cache->outputs_[i]);
  }
}

void VarlenDecoderIO::PrepareHiddenStatesInput(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  const auto& hidden_states_name = model->config_->model.decoder.inputs.hidden_states;
  if (hidden_states_name.empty() || !model->session_info_.HasInput(hidden_states_name)) {
    return;
  }
  if (!hidden_states_input_) {
    throw std::runtime_error(
        "The decoder requires a packed hidden_states input, but the execution context did not provide one.");
  }

  const auto info = hidden_states_input_->GetTensorTypeAndShapeInfo();
  const auto shape = info->GetShape();
  const auto model_shape = model->session_info_.GetInputShape(hidden_states_name);
  ValidatePackedHiddenStatesInputShape(
      shape, TokenCount(scheduled_requests), model_shape);
  if (info->GetElementType() != model->session_info_.GetInputDataType(hidden_states_name)) {
    throw std::runtime_error(
        "The packed hidden_states input type does not match the decoder input type.");
  }

  OrtValue* active_hidden_states_input = hidden_states_input_;
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->hidden_states_input) {
      throw std::runtime_error(
          "Captured decoder step has no persistent hidden_states input buffer.");
    }
    graph_buffers_->hidden_states_input->CreateTensor(shape, /*make_static=*/true);
    graph_buffers_->hidden_states_input->GetByteSpan().CopyFrom(
        ByteWrapTensor(*model->p_device_inputs_, *hidden_states_input_));
    active_hidden_states_input = graph_buffers_->hidden_states_input->GetOrtTensor();
  }

  input_names_.push_back(hidden_states_name.c_str());
  inputs_.push_back(active_hidden_states_input);
}

void VarlenDecoderIO::PrepareInputIds(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const StepPlan* plan = plan_;
  if (plan && plan->requests.size() != scheduled_requests.size()) {
    throw std::runtime_error("Step plan size does not match the scheduled batch.");
  }
  const size_t num_tokens =
      plan ? plan->token_count
           : std::accumulate(scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                             [](size_t sum, const std::shared_ptr<Request>& request) {
                               return sum + request->ScheduledTokenCount();
                             });
  // On a capturable step the tensors are views onto buffers that were allocated once, so their
  // device addresses match the ones recorded in the graph. Otherwise each step allocates its own.
  auto reshape = [&](std::unique_ptr<Tensor>& owned, Tensor* borrowed, ONNXTensorElementDataType type,
                     std::vector<int64_t> shape) -> Tensor* {
    if (borrowed != nullptr) {
      borrowed->CreateTensor(shape, /*make_static=*/true);
      return borrowed;
    }
    owned = std::make_unique<Tensor>(model->p_device_inputs_, type);
    owned->CreateTensor(shape);
    return owned.get();
  };

  std::unique_ptr<Tensor> owned_input_ids, owned_cumulative, owned_sequence_lengths;
  Tensor* input_ids_tensor =
      reshape(owned_input_ids, graph_buffers_ ? graph_buffers_->input_ids.get() : nullptr,
              Ort::TypeToTensorType<int64_t>, {static_cast<int64_t>(num_tokens)});
  Tensor* cumulative_sequence_lengths_tensor =
      reshape(owned_cumulative, graph_buffers_ ? graph_buffers_->cumulative_sequence_lengths.get() : nullptr,
              Ort::TypeToTensorType<int32_t>, {static_cast<int64_t>(scheduled_requests.size() + 1)});
  Tensor* sequence_lengths_tensor =
      reshape(owned_sequence_lengths, graph_buffers_ ? graph_buffers_->past_sequence_lengths.get() : nullptr,
              Ort::TypeToTensorType<int32_t>, {static_cast<int64_t>(scheduled_requests.size())});

  auto device_span = input_ids_tensor->GetDeviceSpan<int64_t>();
  auto cpu_span = device_span.CpuSpan();

  auto cumulative_sequence_lengths_span = cumulative_sequence_lengths_tensor->GetDeviceSpan<int32_t>();
  auto cumulative_sequence_lengths_cpu_span = cumulative_sequence_lengths_span.CpuSpan();
  cumulative_sequence_lengths_cpu_span[0] = 0;

  auto sequence_lengths_span = sequence_lengths_tensor->GetDeviceSpan<int32_t>();
  auto sequence_lengths_cpu_span = sequence_lengths_span.CpuSpan();

  DeviceSpan<int32_t> device_input_ids = input_ids_;
  if (!device_input_ids.empty()) {
    if (device_input_ids.size() != num_tokens) {
      throw std::runtime_error("Packed device input IDs do not match the step token count.");
    }
    CastOrThrow(*model->p_device_inputs_, device_input_ids.Span().data(), device_span.Span().data(),
                Ort::TypeToTensorType<int32_t>, Ort::TypeToTensorType<int64_t>, num_tokens);
  }

  for (size_t i = 0, running_length = 0; i < scheduled_requests.size(); ++i) {
    auto request = scheduled_requests[i];
    const size_t input_id_count = request->ScheduledTokenCount();
    const RequestStepPlan* entry = plan ? &plan->requests[i] : nullptr;
    if (entry && (entry->request != request ||
                  entry->unprocessed_token_count != input_id_count ||
                  entry->packed_token_offset != running_length)) {
      throw std::runtime_error("Step plan token layout does not match the scheduled request.");
    }
    if (device_input_ids.empty()) {
      auto input_ids = request->UnprocessedTokensCpu();
      std::copy(input_ids.begin(), input_ids.end(), cpu_span.begin() + running_length);
    }

    // The batch is represented as three coordinated arrays:
    //   input_ids                  = all pending tokens concatenated
    //   cumulative_sequence_lengths = boundaries of each request in that flat token array
    //   past_sequence_lengths       = the absolute KV-cache write position for each request
    // The operator writes token j at past_sequence_lengths[i] + j. The processed cursor is the
    // number of tokens already in the cache and therefore the base position for this step.
    const int64_t processed_sequence_length = request->ProcessedSequenceLength();
    if (entry && (request->CurrentSequenceLength() !=
                      entry->sequence_length_before +
                          static_cast<int64_t>(entry->draft_token_count) ||
                  SlotsAfterStep(processed_sequence_length, entry->unprocessed_token_count) !=
                      entry->target_cache_slots)) {
      throw std::runtime_error("Step plan processed sequence length does not match the request.");
    }
    sequence_lengths_cpu_span[i] = static_cast<int32_t>(processed_sequence_length);

    running_length += input_id_count;
    cumulative_sequence_lengths_cpu_span[i + 1] = static_cast<int32_t>(running_length);
  }

  if (device_input_ids.empty()) {
    device_span.CopyCpuToDevice();
  }
  cumulative_sequence_lengths_span.CopyCpuToDevice();
  sequence_lengths_span.CopyCpuToDevice();

  const bool has_engram = !model->config_->model.engram.filename.empty();
  if (model->cpu_embedding_ || has_engram) {
    if (!device_input_ids.empty()) {
      device_span.CopyDeviceToCpu();
    }
    if (has_engram) {
      std::call_once(model->cpu_engram_init_, [&] {
        if (!model->cpu_engram_) {
          model->cpu_engram_ = std::make_shared<CpuEngram>(*model);
        }
      });
    }
    const auto* engram = model->cpu_engram_.get();
    if (model->cpu_embedding_) {
      std::unique_ptr<Tensor> owned_embeddings;
      auto* embeddings = reshape(owned_embeddings, graph_buffers_ ? graph_buffers_->embeddings.get() : nullptr,
                                 model->cpu_embedding_->type_,
                                 {static_cast<int64_t>(num_tokens), model->cpu_embedding_->hidden_size_});
      model->cpu_embedding_->Run(cpu_span, *embeddings, *embedding_workspace_);
      const size_t row_bytes = static_cast<size_t>(model->cpu_embedding_->hidden_size_) *
                               Ort::SizeOf(model->cpu_embedding_->type_);
      size_t packed_row = 0;
      for (const auto& request : scheduled_requests) {
        const auto first_row = static_cast<size_t>(request->ProcessedSequenceLength());
        const auto end_row = first_row + request->ScheduledTokenCount();
        for (const auto& span : request->Media()) {
          const auto begin = std::max(first_row, span.start);
          const auto end = std::min(end_row, span.start + span.item->rows);
          if (begin >= end) continue;
          if (!span.item->features) throw std::logic_error("Decoder plan references unprepared image features.");
          embeddings->GetByteSpan().subspan((packed_row + begin - first_row) * row_bytes, (end - begin) * row_bytes).CopyFrom(span.item->features->GetByteSpan().subspan((begin - span.start) * row_bytes, (end - begin) * row_bytes));
        }
        packed_row += request->ScheduledTokenCount();
      }
      input_names_.push_back(model->config_->model.decoder.inputs.embeddings.c_str());
      inputs_.push_back(embeddings->GetOrtTensor());
      if (owned_embeddings) owned_inputs_.push_back(std::move(owned_embeddings));
    }
    if (engram) {
      std::unique_ptr<Tensor> owned_embeddings;
      auto* embeddings = reshape(owned_embeddings, graph_buffers_ ? graph_buffers_->engram_embeddings.get() : nullptr,
                                 engram->type, {static_cast<int64_t>(num_tokens), engram->width});
      std::unique_ptr<Tensor> owned_present_tokens;
      Tensor* present_tokens = nullptr;
      const auto& name = model->config_->model.engram.outputs.present_tokens;
      if (model->session_info_.HasInput(name)) {
        present_tokens = reshape(owned_present_tokens,
                                 graph_buffers_ ? graph_buffers_->engram_present_tokens.get() : nullptr,
                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                 {static_cast<int64_t>(scheduled_requests.size()), engram->history_length});
      }
      engram->Run(scheduled_requests.Requests(), *embeddings, *embedding_workspace_, present_tokens);
      if (present_tokens) {
        input_names_.push_back(name.c_str());
        inputs_.push_back(present_tokens->GetOrtTensor());
        if (owned_present_tokens) owned_inputs_.push_back(std::move(owned_present_tokens));
      }
      input_names_.push_back(model->config_->model.decoder.inputs.engram_embeddings.c_str());
      inputs_.push_back(embeddings->GetOrtTensor());
      if (owned_embeddings) owned_inputs_.push_back(std::move(owned_embeddings));
    }
  }
  if (model->session_info_.HasInput(model->config_->model.decoder.inputs.input_ids)) {
    input_names_.push_back(model->config_->model.decoder.inputs.input_ids.c_str());
    inputs_.push_back(input_ids_tensor->GetOrtTensor());
  }

  input_names_.push_back(model->config_->model.decoder.inputs.cumulative_sequence_lengths.c_str());
  inputs_.push_back(cumulative_sequence_lengths_tensor->GetOrtTensor());

  input_names_.push_back(model->config_->model.decoder.inputs.past_sequence_lengths.c_str());
  inputs_.push_back(sequence_lengths_tensor->GetOrtTensor());

  if (owned_input_ids) owned_inputs_.push_back(std::move(owned_input_ids));
  if (owned_cumulative) owned_inputs_.push_back(std::move(owned_cumulative));
  if (owned_sequence_lengths) owned_inputs_.push_back(std::move(owned_sequence_lengths));
}

void VarlenDecoderIO::PreparePositionIds(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  if (position_planes_ == 0) {
    return;
  }
  const std::string& position_ids_name =
      model->config_->model.decoder.inputs.position_ids;

  const StepPlan* plan = plan_;
  if (plan && plan->requests.size() != scheduled_requests.size()) {
    throw std::logic_error(
        "Step plan size does not match packed position_ids batch.");
  }
  const size_t num_tokens =
      plan ? plan->token_count
           : std::accumulate(
                 scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                 [](size_t sum, const std::shared_ptr<Request>& request) {
                   return sum + request->ScheduledTokenCount();
                 });
  const std::vector<int64_t> position_shape =
      position_planes_ == 1
          ? std::vector<int64_t>{static_cast<int64_t>(num_tokens)}
          : std::vector<int64_t>{3, static_cast<int64_t>(num_tokens)};
  std::unique_ptr<Tensor> owned_position_ids;
  Tensor* position_ids_tensor{};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->position_ids) {
      throw std::runtime_error(
          "Captured decoder step has no persistent position_ids buffer.");
    }
    graph_buffers_->position_ids->CreateTensor(position_shape, /*make_static=*/true);
    position_ids_tensor = graph_buffers_->position_ids.get();
  } else {
    owned_position_ids = std::make_unique<Tensor>(
        model->p_device_inputs_, Ort::TypeToTensorType<int64_t>);
    owned_position_ids->CreateTensor(position_shape);
    position_ids_tensor = owned_position_ids.get();
  }
  auto position_span = position_ids_tensor->GetDeviceSpan<int64_t>();
  auto position_cpu = position_span.CpuSpan();

  size_t packed_offset = 0;
  for (size_t row = 0; row < scheduled_requests.size(); ++row) {
    const auto& request = scheduled_requests[row];
    const size_t token_count = request->ScheduledTokenCount();
    if (plan) {
      const auto& entry = plan->requests[row];
      if (entry.request != request ||
          entry.packed_token_offset != packed_offset ||
          entry.unprocessed_token_count != token_count) {
        throw std::logic_error(
            "Step plan token layout does not match packed position_ids.");
      }
    }
    const int64_t first_position = request->ProcessedSequenceLength();
    if (token_count > 1 && request->HasDraftTree()) {
      const auto depths = request->DraftTreeDepths();
      if (depths.size() < token_count) {
        throw std::logic_error("Draft tree depths do not cover scheduled token count.");
      }
      // Each node sits at logical index first_position + depth; map it like the linear path so a
      // request with media keeps its rotary position offset.
      for (size_t token = 0; token < token_count; ++token) {
        const int64_t logical = first_position + depths[token];
        if (request->Media().empty()) {
          for (size_t plane = 0; plane < position_planes_; ++plane) {
            position_cpu[plane * num_tokens + packed_offset + token] = logical;
          }
        } else {
          const auto positions = request->Position(static_cast<size_t>(logical));
          for (size_t plane = 0; plane < position_planes_; ++plane) {
            position_cpu[plane * num_tokens + packed_offset + token] = positions[plane];
          }
        }
      }
    } else if (request->Media().empty()) {
      for (size_t plane = 0; plane < position_planes_; ++plane) {
        std::iota(position_cpu.begin() + plane * num_tokens + packed_offset,
                  position_cpu.begin() + plane * num_tokens + packed_offset + token_count, first_position);
      }
    } else {
      for (size_t token = 0; token < token_count; ++token) {
        const auto positions = request->Position(static_cast<size_t>(first_position) + token);
        for (size_t plane = 0; plane < position_planes_; ++plane) {
          position_cpu[plane * num_tokens + packed_offset + token] = positions[plane];
        }
      }
    }
    packed_offset += token_count;
  }
  position_span.CopyCpuToDevice();

  input_names_.push_back(position_ids_name.c_str());
  inputs_.push_back(position_ids_tensor->GetOrtTensor());
  if (owned_position_ids) owned_inputs_.push_back(std::move(owned_position_ids));
}

void VarlenDecoderIO::PrepareTreeParentIds(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  bool any_tree = false;
  for (const auto& request : scheduled_requests) {
    if (request->ScheduledTokenCount() > 1 && request->HasDraftTree()) {
      any_tree = true;
      break;
    }
  }
  const std::string& tree_parent_ids_name = model->config_->model.decoder.inputs.tree_parent_ids;
  if (tree_parent_ids_name.empty() || !model->session_info_.HasInput(tree_parent_ids_name)) {
    if (any_tree) {
      throw std::runtime_error(
          "Scheduled draft tree requires a target model with a configured tree_parent_ids input.");
    }
    return;
  }
  const size_t num_tokens = TokenCount(scheduled_requests);
  const std::vector<int64_t> shape{static_cast<int64_t>(num_tokens)};
  std::unique_ptr<Tensor> owned_parents;
  Tensor* parents_tensor{};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->tree_parent_ids) {
      throw std::runtime_error("Captured decoder step has no persistent tree_parent_ids buffer.");
    }
    graph_buffers_->tree_parent_ids->CreateTensor(shape, /*make_static=*/true);
    parents_tensor = graph_buffers_->tree_parent_ids.get();
  } else {
    owned_parents = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
    owned_parents->CreateTensor(shape);
    parents_tensor = owned_parents.get();
  }
  auto span = parents_tensor->GetDeviceSpan<int32_t>();
  auto cpu = span.CpuSpan();
  size_t offset = 0;
  for (const auto& request : scheduled_requests) {
    const size_t count = request->ScheduledTokenCount();
    if (count > 1 && request->HasDraftTree()) {
      const auto parents = request->DraftTreeParentIds();
      if (parents.size() < count) {
        throw std::logic_error("Draft tree parent_ids do not cover scheduled token count.");
      }
      std::copy_n(parents.begin(), count, cpu.begin() + offset);
    } else {
      std::fill_n(cpu.begin() + offset, count, int32_t{-2});
    }
    offset += count;
  }
  span.CopyCpuToDevice();
  input_names_.push_back(tree_parent_ids_name.c_str());
  inputs_.push_back(parents_tensor->GetOrtTensor());
  if (owned_parents) owned_inputs_.push_back(std::move(owned_parents));
}

void VarlenDecoderIO::PrepareRotaryPositionIds(
    std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const auto& name = model->config_->model.decoder.inputs.rotary_position_ids;
  if (name.empty()) return;
  const auto declared = model->session_info_.GetInputShape(name);
  if (model->session_info_.GetInputDataType(name) != Ort::TypeToTensorType<int64_t> ||
      declared.size() != 3 || declared[0] != 3 || model->config_->model.context_length <= 0) {
    throw std::runtime_error("Packed rotary history requires int64 [3, batch, history] geometry");
  }
  const size_t capacity = static_cast<size_t>(model->config_->model.context_length);
  for (const auto& request : scheduled_requests) {
    if (request->ProcessedSequenceLength() < 0 ||
        static_cast<size_t>(request->ProcessedSequenceLength()) + request->ScheduledTokenCount() > capacity) {
      throw std::runtime_error("Packed request exceeds the rotary history capacity");
    }
  }
  const std::array<int64_t, 3> shape{3, static_cast<int64_t>(scheduled_requests.size()),
                                     static_cast<int64_t>(capacity)};
  std::unique_ptr<Tensor> owned;
  auto* tensor = graph_buffers_ ? graph_buffers_->rotary_position_ids.get() : nullptr;
  if (!tensor) {
    owned = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int64_t>);
    tensor = owned.get();
  }
  tensor->CreateTensor(shape, graph_buffers_ != nullptr);
  auto positions = tensor->GetDeviceSpan<int64_t>();
  auto cpu = positions.CpuSpan();
  for (size_t row = 0; row < scheduled_requests.size(); ++row) {
    if (scheduled_requests[row]->Media().empty()) {
      for (size_t plane = 0; plane < 3; ++plane)
        std::iota(cpu.begin() + (plane * scheduled_requests.size() + row) * capacity,
                  cpu.begin() + (plane * scheduled_requests.size() + row + 1) * capacity, int64_t{0});
      continue;
    }
    const auto& request = scheduled_requests[row];
    const size_t history = static_cast<size_t>(request->ProcessedSequenceLength()) + request->ScheduledTokenCount();
    std::array<std::span<int64_t>, 3> planes;
    for (size_t plane = 0; plane < 3; ++plane) {
      const auto start = (plane * scheduled_requests.size() + row) * capacity;
      planes[plane] = cpu.subspan(start, history);
      // Keep fixed capture geometry, but never forecast unprocessed image coordinates into its tail.
      std::iota(cpu.begin() + start + history, cpu.begin() + start + capacity, static_cast<int64_t>(history));
    }
    MediaPositions(request->Media(), 0, planes);
  }
  positions.CopyCpuToDevice();
  input_names_.push_back(name.c_str());
  inputs_.push_back(tensor->GetOrtTensor());
  if (owned) owned_inputs_.push_back(std::move(owned));
}

// PagedAttention accepts an optional three-value `attention_metadata` CPU input. Qwen's selected-only
// SparsePagedAttention uses five values, with local-main and auxiliary bounds set to zero because it
// selects entries exclusively from the main cache. These values select backends and size launch
// dimensions and workspaces; they never form a mask boundary.
//
// The engine already has both quantities on the host while it builds the sequence length inputs, so
// this costs nothing. Eager bounds are exact. Captured bounds describe the entire graph bucket so
// they remain valid when the graph is replayed for different requests.
void VarlenDecoderIO::PrepareAttentionMetadata(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const std::string& metadata_name = model->config_->model.decoder.inputs.attention_metadata;
  if (!model->session_info_.HasInput(metadata_name)) {
    // Model was built before `attention_metadata` existed. The operator falls back to the readback.
    return;
  }

  AttentionMetadataValues metadata;
  if (graph_buffers_ != nullptr) {
    if (plan_ == nullptr) {
      throw std::runtime_error("Captured attention metadata requires a step plan.");
    }
    metadata = GetAttentionMetadataForGraphStep(
        *plan_,
        block_table_columns_,
        model->config_->engine.dynamic_batching->block_size);
  } else if (plan_) {
    metadata = GetAttentionMetadataForPlan(*plan_);
  } else {
    for (auto& request : scheduled_requests) {
      const int32_t query_len =
          CheckedMetadataLength(request->ScheduledTokenCount(), "Query length");
      const int32_t kv_len =
          CheckedMetadataLength(request->ProcessedSequenceLength() + query_len, "KV length");
      metadata.max_query_len_bound = std::max(metadata.max_query_len_bound, query_len);
      metadata.max_kv_len_bound = std::max(metadata.max_kv_len_bound, kv_len);
    }
    metadata.max_kv_len_lower_bound = metadata.max_kv_len_bound;
  }

  const auto metadata_shape = model->session_info_.GetInputShape(metadata_name);
  if (metadata_shape.size() != 1) {
    throw std::runtime_error("attention_metadata must be a one-dimensional input.");
  }

  std::vector<int32_t> packed_metadata;
  if (metadata_shape[0] == static_cast<int64_t>(kAttentionMetadataElementCount)) {
    const auto values = PackAttentionMetadata(metadata);
    packed_metadata.assign(values.begin(), values.end());
  } else if (metadata_shape[0] == static_cast<int64_t>(kSparseAttentionMetadataElementCount)) {
    const auto values = PackSparseAttentionMetadata(metadata);
    packed_metadata.assign(values.begin(), values.end());
  } else {
    throw std::runtime_error("attention_metadata must contain three or five values.");
  }

  auto metadata_tensor = std::make_unique<Tensor>(GetDeviceInterface(DeviceType::CPU), Ort::TypeToTensorType<int32_t>);
  metadata_tensor->CreateTensor(std::vector<int64_t>{static_cast<int64_t>(packed_metadata.size())});
  auto metadata_span = metadata_tensor->GetDeviceSpan<int32_t>().CpuSpan();
  std::copy(packed_metadata.begin(), packed_metadata.end(), metadata_span.begin());

  input_names_.push_back(metadata_name.c_str());
  inputs_.push_back(metadata_tensor->GetOrtTensor());
  owned_inputs_.push_back(std::move(metadata_tensor));
}

size_t VarlenDecoderIO::TokenCount(ScheduledRequests& scheduled_requests) const {
  const StepPlan* plan = plan_;
  if (plan) {
    return plan->token_count;
  }
  return std::accumulate(scheduled_requests.begin(), scheduled_requests.end(), size_t{0},
                         [](size_t sum, const std::shared_ptr<Request>& request) {
                           return sum + request->ScheduledTokenCount();
                         });
}

void VarlenDecoderIO::PrepareLogitsIndices(
    std::shared_ptr<DecoderOnly_Model> model,
    ScheduledRequests& scheduled_requests) {
  if (logits_are_per_token_) {
    if (plan_) {
      if (plan_->requests.size() != scheduled_requests.size()) {
        throw std::runtime_error("Step plan size does not match logits batch size.");
      }
      for (size_t i = 0; i < plan_->requests.size(); ++i) {
        const auto& entry = plan_->requests[i];
        if (entry.request != scheduled_requests[i]) {
          throw std::runtime_error("Step plan order does not match logits batch order.");
        }
      }
      if (logits_are_selected_ && graph_buffers_ == nullptr &&
          model->p_device_inputs_->GetType() == DeviceType::CPU &&
          plan_->requests.size() == 1 && plan_->requests.front().is_prefill &&
          plan_->requests.front().draft_token_count == 0 &&
          !scheduled_requests[0]->IsChunkComplete()) {
        const auto& decoder = model->config_->model.decoder;
        if (decoder.allow_zero_selected_logits) {
          const auto indices_shape = model->session_info_.GetInputShape(decoder.inputs.logits_indices);
          const auto logits_shape = model->session_info_.GetOutputShape(decoder.outputs.logits);
          skip_prefill_logits_ = indices_shape.size() == 1 && indices_shape[0] < 0 &&
                                 logits_shape.size() == 2 && logits_shape[0] < 0;
        }
      }
      if (!skip_prefill_logits_) {
        valid_token_indices_ = GetSelectedLogitsIndices(*plan_);
      }
    } else {
      valid_token_indices_.reserve(scheduled_requests.size());
      size_t running_length = 0;
      for (const auto& request : scheduled_requests) {
        valid_token_indices_.push_back(running_length + request->ScheduledTokenCount() - 1);
        running_length += request->ScheduledTokenCount();
      }
    }
  } else {
    if (plan_ && std::any_of(plan_->requests.begin(), plan_->requests.end(),
                             [](const RequestStepPlan& entry) {
                               return entry.draft_token_count != 0;
                             })) {
      throw std::runtime_error(
          "Verifying draft tokens requires a model whose logits have one row per packed token; "
          "this model returned only one logits row per request.");
    }
    valid_token_indices_.reserve(scheduled_requests.size());
    for (size_t i = 0; i < scheduled_requests.size(); ++i) {
      valid_token_indices_.push_back(i);
    }
  }

  if (!logits_are_selected_) {
    return;
  }

  const auto& name = model->config_->model.decoder.inputs.logits_indices;
  std::unique_ptr<Tensor> owned_indices;
  Tensor* indices{};
  const std::vector<int64_t> shape{static_cast<int64_t>(valid_token_indices_.size())};
  if (graph_buffers_ != nullptr) {
    if (!graph_buffers_->logits_indices) {
      throw std::runtime_error("Captured decoder step has no persistent logits_indices buffer.");
    }
    if (valid_token_indices_.size() > graph_buffers_->max_token_rows) {
      throw std::runtime_error("Selected logits rows exceed the persistent graph buffer capacity.");
    }
    graph_buffers_->logits_indices->CreateTensor(shape, /*make_static=*/true);
    indices = graph_buffers_->logits_indices.get();
  } else {
    owned_indices = std::make_unique<Tensor>(model->p_device_inputs_, Ort::TypeToTensorType<int32_t>);
    owned_indices->CreateTensor(shape);
    indices = owned_indices.get();
  }

  if (!valid_token_indices_.empty()) {
    auto device_span = indices->GetDeviceSpan<int32_t>();
    auto cpu_span = device_span.CpuSpan();
    for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
      if (valid_token_indices_[i] > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("A selected logits row exceeds the int32 graph-input range.");
      }
      cpu_span[i] = static_cast<int32_t>(valid_token_indices_[i]);
    }
    device_span.CopyCpuToDevice();
  }
  input_names_.push_back(name.c_str());
  inputs_.push_back(indices->GetOrtTensor());
  if (owned_indices) {
    owned_inputs_.push_back(std::move(owned_indices));
  }
}

void VarlenDecoderIO::PrepareLogits(std::shared_ptr<DecoderOnly_Model> model, ScheduledRequests& scheduled_requests) {
  const size_t logits_rows = logits_are_selected_
                                 ? valid_token_indices_.size()
                                 : (logits_are_per_token_ ? TokenCount(scheduled_requests)
                                                          : scheduled_requests.size());
  const std::vector<int64_t> logits_shape = {
      static_cast<int64_t>(logits_rows),
      static_cast<int64_t>(model->config_->model.vocab_size)};
  const auto logits_type =
      model->session_info_.GetOutputDataType(model->config_->model.decoder.outputs.logits);
  if (graph_buffers_ != nullptr) {
    graph_buffers_->logits->CreateTensor(logits_shape, /*make_static=*/true);
    active_logits_ = graph_buffers_->logits.get();
  } else if (decode_workspace_ != nullptr &&
             (active_logits_ = decode_workspace_->AcquireLogits(
                  model->p_device_logits_, logits_type, logits_shape)) != nullptr) {
  } else {
    logits_ = std::make_unique<Tensor>(model->p_device_logits_, logits_type);
    logits_->CreateTensor(logits_shape);
    active_logits_ = logits_.get();
  }

  output_names_.push_back(model->config_->model.decoder.outputs.logits.c_str());
  outputs_.push_back(active_logits_->GetOrtTensor());
}

void VarlenDecoderIO::PrepareHiddenStates(std::shared_ptr<DecoderOnly_Model> model,
                                          ScheduledRequests& scheduled_requests) {
  // Bind this optional output only when the Engine declared that it consumes these hidden states.
  // A model may expose hidden states for other clients without requiring the Engine to produce them
  // each step.
  const auto& hidden_states_name = model->config_->model.decoder.outputs.hidden_states;
  if (!model->config_->engine.hidden_states_output_required ||
      hidden_states_name.empty() || !model->session_info_.HasOutput(hidden_states_name)) {
    return;
  }

  // Always one row per packed token, matching the packed input order, so a draft head can be fed
  // the hidden state of whichever tokens the verify step accepted. Note this is not necessarily
  // the logits row count: a pruned LM head emits only one logits row per request.
  const auto shape = model->session_info_.GetOutputShape(hidden_states_name);
  if (shape.size() != 2 || shape[1] <= 0) {
    throw std::runtime_error("hidden_states output must be 2-D with a static width.");
  }
  const std::vector<int64_t> hidden_states_shape = {
      static_cast<int64_t>(TokenCount(scheduled_requests)),
      shape[1]};
  const auto hidden_type = model->session_info_.GetOutputDataType(hidden_states_name);
  if (graph_buffers_ != nullptr && graph_buffers_->hidden_states != nullptr) {
    graph_buffers_->hidden_states->CreateTensor(hidden_states_shape, /*make_static=*/true);
    active_hidden_states_ = graph_buffers_->hidden_states.get();
  } else if (decode_workspace_ != nullptr &&
             (active_hidden_states_ = decode_workspace_->AcquireHiddenStates(
                  model->p_device_inputs_, hidden_type, hidden_states_shape)) != nullptr) {
  } else {
    hidden_states_ = std::make_unique<Tensor>(model->p_device_inputs_, hidden_type);
    hidden_states_->CreateTensor(hidden_states_shape);
    active_hidden_states_ = hidden_states_.get();
  }

  output_names_.push_back(hidden_states_name.c_str());
  outputs_.push_back(active_hidden_states_->GetOrtTensor());
}

void VarlenDecoderIO::PrepareAuxHiddenStates(std::shared_ptr<DecoderOnly_Model> model,
                                             ScheduledRequests& scheduled_requests) {
  // Only models exported with aux_hidden_state_layers expose this; it is what a DFlash 2 drafter
  // turns into its own per-layer K/V. Engine construction points this at
  // model.dflash2.main_aux_hidden_states when a drafter is configured.
  const auto& name = model->config_->model.decoder.outputs.aux_hidden_states;
  if (!model->config_->engine.aux_hidden_states_output_required ||
      name.empty() || !model->session_info_.HasOutput(name)) {
    return;
  }
  const auto shape = model->session_info_.GetOutputShape(name);
  if (shape.size() != 2 || shape[1] <= 0) {
    throw std::runtime_error("aux_hidden_states must be 2-D with a static width.");
  }
  const std::vector<int64_t> output_shape{
      static_cast<int64_t>(TokenCount(scheduled_requests)), shape[1]};
  const auto aux_type = model->session_info_.GetOutputDataType(name);
  if (graph_buffers_ != nullptr && graph_buffers_->aux_hidden_states != nullptr) {
    graph_buffers_->aux_hidden_states->CreateTensor(output_shape, /*make_static=*/true);
    active_aux_hidden_states_ = graph_buffers_->aux_hidden_states.get();
  } else if (decode_workspace_ != nullptr &&
             (active_aux_hidden_states_ = decode_workspace_->AcquireAuxHiddenStates(
                  model->p_device_inputs_, aux_type, output_shape)) != nullptr) {
  } else {
    aux_hidden_states_ = std::make_unique<Tensor>(model->p_device_inputs_, aux_type);
    aux_hidden_states_->CreateTensor(output_shape);
    active_aux_hidden_states_ = aux_hidden_states_.get();
  }

  output_names_.push_back(name.c_str());
  outputs_.push_back(active_aux_hidden_states_->GetOrtTensor());
}

bool VarlenDecoderIO::TryGetCpuFp16LogitsRows(
    std::vector<std::span<const uint16_t>>& rows) const {
  if (skip_prefill_logits_ || active_logits_ == nullptr ||
      model_.p_device_logits_->GetType() != DeviceType::CPU ||
      active_logits_->GetType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    return false;
  }
  const auto shape = active_logits_->GetShape();
  if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0) {
    return false;
  }
  const size_t vocab_size = static_cast<size_t>(shape[1]);
  const size_t total_rows = static_cast<size_t>(shape[0]);
  const auto* base = static_cast<const uint16_t*>(active_logits_->GetRawData());
  rows.clear();
  rows.reserve(valid_token_indices_.size());
  for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
    const size_t output_row = logits_are_selected_ ? i : valid_token_indices_[i];
    if (output_row >= total_rows) {
      rows.clear();
      return false;
    }
    rows.emplace_back(base + output_row * vocab_size, vocab_size);
  }
  return true;
}

std::vector<DeviceSpan<float>> VarlenDecoderIO::ProcessLogits() {
  if (skip_prefill_logits_) {
    // Keep the request-indexed slot; an incomplete prefill never samples it.
    return {DeviceSpan<float>{}};
  }
  // The output shape is either [batch_size, vocab_size] or [num_tokens, vocab_size].
  const auto active_logits_shape = active_logits_->GetShape();
  const int64_t vocab_size = active_logits_shape[1];
  const int64_t element_size = static_cast<int64_t>(Ort::SizeOf(active_logits_->GetType()));

  auto logits_bytes = active_logits_->GetByteSpan();
  std::vector<decltype(logits_bytes)> logits_bytes_vector;
  for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
    const size_t output_row = logits_are_selected_ ? i : valid_token_indices_[i];
    auto logits_of_last_token = logits_bytes.subspan(output_row * vocab_size * element_size, vocab_size * element_size);
    logits_bytes_vector.push_back(logits_of_last_token);
  }

  std::vector<DeviceSpan<float>> logits_vector;
  const std::vector<int64_t> logits_shape{static_cast<int64_t>(valid_token_indices_.size()),
                                          vocab_size};

  const bool requires_cast = active_logits_->GetType() != Ort::TypeToTensorType<float>;
  DeviceSpan<float> logits_fp32_span;
  if (requires_cast) {
    logits_fp32_ = std::make_unique<Tensor>(model_.p_device_logits_, Ort::TypeToTensorType<float>);
    logits_fp32_->CreateTensor(logits_shape);
    // Wrapped once so that every row below is a subspan of the same allocation: GetDeviceSpan()
    // wraps the tensor memory afresh on each call, which would leave the rows unrelated.
    logits_fp32_span = logits_fp32_->GetDeviceSpan<float>();
  }

  // Per-request logits occupy contiguous rows. Per-token logits do too on pure decode steps because
  // every request contributes exactly one token. Convert the whole batch in one launch in either case.
  bool rows_are_contiguous = !valid_token_indices_.empty();
  for (size_t i = 0; i < valid_token_indices_.size() && rows_are_contiguous; ++i) {
    rows_are_contiguous = logits_are_selected_ || valid_token_indices_[i] == i;
  }

  if (requires_cast && rows_are_contiguous) {
    CastOrThrow(*model_.p_device_logits_, logits_bytes.Span().data(), logits_fp32_span.Span().data(),
                active_logits_->GetType(), Ort::TypeToTensorType<float>,
                valid_token_indices_.size() * static_cast<size_t>(vocab_size));
    for (size_t i = 0; i < valid_token_indices_.size(); ++i) {
      logits_vector.push_back(logits_fp32_span.subspan(i * vocab_size, vocab_size));
    }
    return logits_vector;
  }

  for (size_t i = 0; i < logits_bytes_vector.size(); ++i) {
    if (requires_cast) {
      auto logits_of_last_token_fp32 = logits_fp32_span.subspan(i * vocab_size, vocab_size);
      void* src_data = logits_bytes_vector[i].Span().data();
      void* dst_data = logits_of_last_token_fp32.Span().data();
      CastOrThrow(*model_.p_device_logits_, src_data, dst_data, active_logits_->GetType(),
                  Ort::TypeToTensorType<float>, vocab_size);
      logits_vector.push_back(logits_of_last_token_fp32);
    } else {
      auto logits_of_last_token_fp32 = model_.p_device_logits_->WrapMemory<float>(
          std::span(reinterpret_cast<float*>(logits_bytes_vector[i].Span().data()), vocab_size));
      logits_vector.push_back(logits_of_last_token_fp32);
    }
  }

  return logits_vector;
}

}  // namespace Generators
