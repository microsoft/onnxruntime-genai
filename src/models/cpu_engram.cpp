// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "cpu_engram.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <cerrno>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../generator/generators.h"
#include "decoder_only.h"
#include "env_utils.h"
#include "onnx_proto_field_reader.h"
#include "utils.h"

namespace Generators {

#if defined(__APPLE__)
namespace {

bool Reject(std::string* reason, std::string message) {
  if (reason) *reason = std::move(message);
  return false;
}

template <typename T>
std::unique_ptr<T> RejectNull(std::string* reason, std::string message) {
  if (reason) *reason = std::move(message);
  return nullptr;
}

bool ParseStrictUint64(std::string_view s, uint64_t& out) {
  if (s.empty() || s[0] < '0' || s[0] > '9') return false;
  uint64_t value = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
  out = value;
  return true;
}

bool ReadFastEngramEnabledEnv() {
  bool enabled = true;
  GetEnv("ORTGENAI_FAST_ENGRAM", enabled);
  return enabled;
}

std::optional<uint64_t> ReadEngramCacheRowsEnv() {
  const std::string value = GetEnv("ORTGENAI_ENGRAM_CACHE_ROWS");
  if (value.empty()) return std::nullopt;
  uint64_t parsed = 0;
  if (!ParseStrictUint64(value, parsed)) {
    throw std::invalid_argument(
        "Invalid value for ORTGENAI_ENGRAM_CACHE_ROWS: '" + value +
        "'. Expected a non-negative integer.");
  }
  return parsed;
}

bool IsPlainCpuProviderName(std::string_view name) {
  std::string lower;
  lower.reserve(name.size());
  for (unsigned char c : name) {
    lower.push_back(static_cast<char>(std::tolower(c)));
  }
  return lower == "cpu" || lower == "cpuexecutionprovider";
}

bool CanUseDiskFastPathImpl(const Config& config, std::string* reason) {
  if (config.memory_assets_only_ || config.config_path.string().empty()) {
    return Reject(reason, "model is loaded from memory or has no config directory");
  }
  if (config.model_data_spans_.count(config.model.engram.filename) != 0) {
    return Reject(reason, "engram graph is provided as an in-memory buffer");
  }
  if (!config.external_data_spans_.empty()) {
    return Reject(reason, "external initializer buffers are provided in memory");
  }
  if (config.model.engram.run_options.has_value() && !config.model.engram.run_options->empty()) {
    return Reject(reason, "engram run_options are configured");
  }
  const bool explicit_engram_opts = config.model.engram.session_options.has_value();
  const auto& opts = explicit_engram_opts
                         ? *config.model.engram.session_options
                         : config.model.decoder.session_options;
  if (opts.enable_profiling.has_value() && !opts.enable_profiling->empty()) {
    return Reject(reason, "ORT profiling is enabled on engram session options");
  }
  if (opts.custom_ops_library.has_value() && !opts.custom_ops_library->empty()) {
    return Reject(reason, "a custom ops library is configured");
  }
  if (!opts.custom_ops_libraries.empty()) {
    return Reject(reason, "custom ops libraries are configured");
  }
  for (const auto& provider : opts.providers) {
    if (!IsPlainCpuProviderName(provider)) {
      return Reject(reason, "non-CPU execution provider '" + provider + "' is configured");
    }
  }
  for (const auto& po : opts.provider_options) {
    if (!IsPlainCpuProviderName(po.name) || !po.options.empty()) {
      return Reject(reason, "provider options are configured for '" + po.name + "'");
    }
  }
  for (const auto& entry : opts.config_entries) {
    if (explicit_engram_opts && !entry.first.empty()) {
      return Reject(reason, "explicit engram session config entry '" + entry.first + "' is set");
    }
    if (entry.first == "session.model_external_initializers_file_folder_path" && !entry.second.empty()) {
      return Reject(reason, "session.model_external_initializers_file_folder_path is overridden");
    }
  }
  return true;
}

std::filesystem::path ResolveSafePathUnderRoot(const std::filesystem::path& config_root,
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

bool ComputeTensorElementCount(const std::vector<int64_t>& dims, uint64_t& count) {
  count = 1;
  for (int64_t d : dims) {
    if (d <= 0) return false;
    const uint64_t ud = static_cast<uint64_t>(d);
    if (ud > std::numeric_limits<uint64_t>::max() / count) return false;
    count *= ud;
  }
  return true;
}

struct ParsedTensor {
  std::string name;
  std::vector<int64_t> dims;
  int32_t data_type{0};
  int32_t data_location{0};
  std::vector<int64_t> int64_data;
  std::vector<float> float_data;
  std::string raw_data;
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

bool ReadRegularFileBytes(const std::filesystem::path& path, uint64_t max_bytes,
                          std::string& out, std::string* reason) {
  const int file_fd = ::open(path.c_str(), O_RDONLY);
  if (file_fd < 0) {
    return Reject(reason, "failed to open engram graph file '" + path.filename().string() + "'");
  }
  struct stat st{};
  if (::fstat(file_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
    ::close(file_fd);
    return Reject(reason, "engram graph path is not a non-empty regular file");
  }
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  if (file_size > max_bytes) {
    ::close(file_fd);
    return Reject(reason, "engram graph exceeds the 16 MiB fast-path size limit");
  }
  out.resize(static_cast<size_t>(file_size));
  size_t done = 0;
  while (done < out.size()) {
    const ssize_t n = ::pread(file_fd, out.data() + done, out.size() - done,
                              static_cast<off_t>(done));
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(file_fd);
      return Reject(reason, "failed to read engram graph file");
    }
    if (n == 0) {
      ::close(file_fd);
      return Reject(reason, "unexpected EOF while reading engram graph file");
    }
    done += static_cast<size_t>(n);
  }
  ::close(file_fd);
  return true;
}

bool ReadExternalBytes(const std::filesystem::path& config_root,
                       const std::filesystem::path& onnx_dir,
                       const ParsedTensor& t,
                       uint64_t expected_bytes,
                       std::vector<uint8_t>& out,
                       std::string* reason) {
  constexpr uint64_t kMaxMetadataBytes = 64u * 1024u * 1024u;
  if (expected_bytes == 0 || expected_bytes > kMaxMetadataBytes) {
    return Reject(reason, "engram metadata initializer '" + t.name + "' exceeds size bounds");
  }
  if (t.has_ext_length && t.ext_length != expected_bytes) {
    return Reject(reason, "engram metadata initializer '" + t.name + "' external length mismatch");
  }
  const auto path = ResolveSafePathUnderRoot(config_root, onnx_dir, t.ext_location);
  if (path.empty()) {
    return Reject(reason, "engram metadata external path for '" + t.name + "' escapes config directory");
  }
  const int meta_fd = ::open(path.c_str(), O_RDONLY);
  if (meta_fd < 0) {
    return Reject(reason, "failed to open external metadata file for '" + t.name + "'");
  }
  struct stat st{};
  if (::fstat(meta_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    ::close(meta_fd);
    return Reject(reason, "external metadata file for '" + t.name + "' is not a regular file");
  }
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  if (t.ext_offset > file_size || expected_bytes > file_size - t.ext_offset ||
      t.ext_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - expected_bytes) {
    ::close(meta_fd);
    return Reject(reason, "external metadata file for '" + t.name + "' is truncated");
  }
  out.resize(static_cast<size_t>(expected_bytes));
  size_t done = 0;
  while (done < out.size()) {
    const ssize_t n = ::pread(meta_fd, out.data() + done, out.size() - done,
                              static_cast<off_t>(t.ext_offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(meta_fd);
      return Reject(reason, "failed to read external metadata file for '" + t.name + "'");
    }
    if (n == 0) {
      ::close(meta_fd);
      return Reject(reason, "unexpected EOF reading external metadata file for '" + t.name + "'");
    }
    done += static_cast<size_t>(n);
  }
  ::close(meta_fd);
  return true;
}

bool ParseTensor(std::istream& in, uint64_t begin, uint64_t end, ParsedTensor& out) {
  ProtoFieldReader r(in, begin, end);
  ProtoFieldReader::Field f;
  while (r.Next(f)) {
    if (f.number == 1 && f.wire_type == 0) {
      out.dims.push_back(static_cast<int64_t>(f.varint_value));
    } else if (f.number == 1 && f.length_delimited) {
      if (!r.ReadPackedVarints(f, out.dims)) return false;
    } else if (f.number == 2 && f.wire_type == 0) {
      out.data_type = static_cast<int32_t>(f.varint_value);
    } else if (f.number == 4 && f.wire_type == 5) {
      float fv = 0.0f;
      std::memcpy(&fv, &f.fixed32_value, sizeof(float));
      out.float_data.push_back(fv);
    } else if (f.number == 4 && f.length_delimited) {
      std::string payload;
      if (!r.ReadPayload(f, payload) || (payload.size() % sizeof(float)) != 0) return false;
      for (size_t i = 0; i < payload.size(); i += sizeof(float)) {
        float fv = 0.0f;
        std::memcpy(&fv, payload.data() + i, sizeof(float));
        out.float_data.push_back(fv);
      }
    } else if (f.number == 7 && f.wire_type == 0) {
      out.int64_data.push_back(static_cast<int64_t>(f.varint_value));
    } else if (f.number == 7 && f.length_delimited) {
      if (!r.ReadPackedVarints(f, out.int64_data)) return false;
    } else if (f.number == 8 && f.length_delimited) {
      if (!r.ReadPayload(f, out.name)) return false;
    } else if (f.number == 9 && f.length_delimited) {
      if (!r.ReadPayload(f, out.raw_data)) return false;
    } else if (f.number == 13 && f.length_delimited) {
      ProtoFieldReader kr(in, f.payload_begin, f.payload_begin + f.payload_size);
      ProtoFieldReader::Field kf;
      std::string key, val;
      while (kr.Next(kf)) {
        if (kf.number == 1 && kf.length_delimited) {
          if (!kr.ReadPayload(kf, key)) return false;
        } else if (kf.number == 2 && kf.length_delimited) {
          if (!kr.ReadPayload(kf, val)) return false;
        }
      }
      if (kr.Failed()) return false;
      if (key == "location") {
        out.ext_location = std::move(val);
      } else if (key == "offset") {
        if (!ParseStrictUint64(val, out.ext_offset)) return false;
      } else if (key == "length") {
        if (!ParseStrictUint64(val, out.ext_length)) return false;
        out.has_ext_length = true;
      }
    } else if (f.number == 14 && f.wire_type == 0) {
      out.data_location = static_cast<int32_t>(f.varint_value);
    }
  }
  return !r.Failed();
}

bool ParseValueInfoName(std::istream& in, uint64_t begin, uint64_t end, std::string& out_name) {
  ProtoFieldReader r(in, begin, end);
  ProtoFieldReader::Field f;
  while (r.Next(f)) {
    if (f.number == 1 && f.length_delimited) {
      if (!r.ReadPayload(f, out_name)) return false;
    }
  }
  return !r.Failed() && !out_name.empty();
}

bool ParseNode(std::istream& in, uint64_t begin, uint64_t end, ParsedNode& out) {
  ProtoFieldReader r(in, begin, end);
  ProtoFieldReader::Field f;
  while (r.Next(f)) {
    if ((f.number == 1 || f.number == 2 || f.number == 4 || f.number == 7) && f.length_delimited) {
      std::string str;
      if (!r.ReadPayload(f, str)) return false;
      if (f.number == 1)
        out.inputs.push_back(std::move(str));
      else if (f.number == 2)
        out.outputs.push_back(std::move(str));
      else if (f.number == 4)
        out.op_type = std::move(str);
      else
        out.domain = std::move(str);
    } else if (f.number == 5 && f.length_delimited) {
      ProtoFieldReader ar(in, f.payload_begin, f.payload_begin + f.payload_size);
      ProtoFieldReader::Field af;
      std::string aname;
      int64_t aval = 0;
      bool has_i = false;
      while (ar.Next(af)) {
        if (af.number == 1 && af.length_delimited) {
          if (!ar.ReadPayload(af, aname)) return false;
        } else if (af.number == 3 && af.wire_type == 0) {
          aval = static_cast<int64_t>(af.varint_value);
          has_i = true;
        }
      }
      if (ar.Failed()) return false;
      if (has_i) out.int_attrs.emplace_back(std::move(aname), aval);
    }
  }
  return !r.Failed();
}

std::vector<int64_t> ExtractInt64(const ParsedTensor& t,
                                  const std::filesystem::path& config_root,
                                  const std::filesystem::path& onnx_dir,
                                  std::string* reason) {
  if (t.data_type != 7) {  // ONNX TensorProto::INT64
    Reject(reason, "engram metadata initializer '" + t.name + "' is not INT64");
    return {};
  }
  if (t.data_location != 0 && t.data_location != 1) {
    Reject(reason, "engram metadata initializer '" + t.name + "' has unsupported data_location");
    return {};
  }
  uint64_t elem_count = 0;
  if (!ComputeTensorElementCount(t.dims, elem_count) ||
      elem_count > std::numeric_limits<uint64_t>::max() / sizeof(int64_t)) {
    Reject(reason, "engram metadata initializer '" + t.name + "' has invalid shape");
    return {};
  }
  const uint64_t expected_bytes = elem_count * sizeof(int64_t);
  if (t.data_location == 1 || (!t.ext_location.empty() && t.int64_data.empty() && t.raw_data.empty())) {
    std::vector<uint8_t> raw;
    if (!ReadExternalBytes(config_root, onnx_dir, t, expected_bytes, raw, reason)) return {};
    std::vector<int64_t> out(static_cast<size_t>(elem_count));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (!t.int64_data.empty()) {
    if (t.int64_data.size() != elem_count) {
      Reject(reason, "engram metadata initializer '" + t.name + "' int64_data count mismatch");
      return {};
    }
    return t.int64_data;
  }
  if (!t.raw_data.empty()) {
    if (t.raw_data.size() != expected_bytes) {
      Reject(reason, "engram metadata initializer '" + t.name + "' raw_data size mismatch");
      return {};
    }
    std::vector<int64_t> out(static_cast<size_t>(elem_count));
    std::memcpy(out.data(), t.raw_data.data(), t.raw_data.size());
    return out;
  }
  Reject(reason, "engram metadata initializer '" + t.name + "' has no payload");
  return {};
}

std::vector<float> ExtractFloat(const ParsedTensor& t,
                                const std::filesystem::path& config_root,
                                const std::filesystem::path& onnx_dir,
                                std::string* reason) {
  if (t.data_type != 1) {  // ONNX TensorProto::FLOAT
    Reject(reason, "engram scale initializer '" + t.name + "' is not FLOAT32");
    return {};
  }
  if (t.data_location != 0 && t.data_location != 1) {
    Reject(reason, "engram scale initializer '" + t.name + "' has unsupported data_location");
    return {};
  }
  uint64_t elem_count = 0;
  if (!ComputeTensorElementCount(t.dims, elem_count) ||
      elem_count > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
    Reject(reason, "engram scale initializer '" + t.name + "' has invalid shape");
    return {};
  }
  const uint64_t expected_bytes = elem_count * sizeof(float);
  if (t.data_location == 1 || (!t.ext_location.empty() && t.float_data.empty() && t.raw_data.empty())) {
    std::vector<uint8_t> raw;
    if (!ReadExternalBytes(config_root, onnx_dir, t, expected_bytes, raw, reason)) return {};
    std::vector<float> out(static_cast<size_t>(elem_count));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
  }
  if (!t.float_data.empty()) {
    if (t.float_data.size() != elem_count) {
      Reject(reason, "engram scale initializer '" + t.name + "' float_data count mismatch");
      return {};
    }
    return t.float_data;
  }
  if (!t.raw_data.empty()) {
    if (t.raw_data.size() != expected_bytes) {
      Reject(reason, "engram scale initializer '" + t.name + "' raw_data size mismatch");
      return {};
    }
    std::vector<float> out(static_cast<size_t>(elem_count));
    std::memcpy(out.data(), t.raw_data.data(), t.raw_data.size());
    return out;
  }
  Reject(reason, "engram scale initializer '" + t.name + "' has no payload");
  return {};
}

int64_t GetIntAttr(const ParsedNode& n, std::string_view key, int64_t def = 0) {
  for (const auto& [k, v] : n.int_attrs) {
    if (k == key) return v;
  }
  return def;
}

}  // namespace

struct CpuEngram::FastPath {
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

  // 2-way set-associative in-RAM hot row cache (raw FP8 rows).
  static constexpr size_t kWays = 2;
  static constexpr size_t kDefaultCacheBytes = 32u * 1024u * 1024u;
  static constexpr size_t kMaxCacheRows = 4u * 1024u * 1024u;
  static constexpr size_t kMaxCacheBytes = 512u * 1024u * 1024u;
  size_t num_sets{0};
  size_t set_mask{0};
  std::vector<int64_t> cache_tags;
  std::vector<uint8_t> cache_lru;
  std::vector<uint8_t> cache_data;
  mutable std::mutex cache_mutex;

  ~FastPath() {
    if (fd >= 0) ::close(fd);
  }

  size_t CacheCapacityRows() const { return num_sets * kWays; }
  size_t CacheBytes() const { return cache_data.size(); }

  std::string Summary() const {
    return "rows=" + std::to_string(num_rows) +
           ", row_width=" + std::to_string(row_width) +
           ", heads=" + std::to_string(num_heads) +
           ", cache_rows=" + std::to_string(CacheCapacityRows()) +
           ", cache_bytes=" + std::to_string(CacheBytes());
  }

  static uint16_t FloatToHalfBits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);   // NaN
    if (abs_bits >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf / overflow
    if (abs_bits < 0x38800000u) {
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

  static std::unique_ptr<FastPath> TryCreate(const std::filesystem::path& config_root,
                                             const std::string& onnx_filename,
                                             ONNXTensorElementDataType out_type,
                                             int64_t out_width,
                                             int64_t history_len,
                                             std::string_view expected_input_ids_name = {},
                                             std::string_view expected_past_tokens_name = {},
                                             std::string_view expected_embeddings_name = {},
                                             std::string_view expected_present_tokens_name = {},
                                             std::string* reason = nullptr) {
    if (!ReadFastEngramEnabledEnv()) {
      return RejectNull<FastPath>(reason, "disabled by ORTGENAI_FAST_ENGRAM");
    }
    const std::optional<uint64_t> env_cache_rows = ReadEngramCacheRowsEnv();
    if (out_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 || out_width <= 0) {
      return RejectNull<FastPath>(reason, "decoder engram input is not FLOAT16 with positive width");
    }

    const auto onnx_path = ResolveSafePathUnderRoot(config_root, config_root, onnx_filename);
    if (onnx_path.empty()) {
      return RejectNull<FastPath>(reason, "engram graph path escapes config directory");
    }
    const auto onnx_dir = onnx_path.parent_path();

    std::string bytes;
    if (!ReadRegularFileBytes(onnx_path, 16u * 1024u * 1024u, bytes, reason)) {
      return nullptr;
    }

    std::istringstream stream(bytes, std::ios::binary);
    uint64_t graph_begin = 0;
    uint64_t graph_size = 0;
    {
      ProtoFieldReader mr(stream, 0, bytes.size());
      ProtoFieldReader::Field f;
      while (mr.Next(f)) {
        if (f.number == 7 && f.length_delimited) {
          graph_begin = f.payload_begin;
          graph_size = f.payload_size;
        }
      }
      if (mr.Failed() || graph_size == 0) {
        return RejectNull<FastPath>(reason, "engram ONNX model protobuf is malformed or missing GraphProto");
      }
    }

    std::vector<ParsedNode> nodes;
    std::vector<ParsedTensor> inits;
    std::vector<std::string> graph_outputs;
    {
      ProtoFieldReader gr(stream, graph_begin, graph_begin + graph_size);
      ProtoFieldReader::Field f;
      while (gr.Next(f)) {
        if (f.number == 1 && f.length_delimited) {
          ParsedNode n;
          if (!ParseNode(stream, f.payload_begin, f.payload_begin + f.payload_size, n)) {
            return RejectNull<FastPath>(reason, "failed to parse NodeProto in engram graph");
          }
          nodes.push_back(std::move(n));
        } else if (f.number == 5 && f.length_delimited) {
          ParsedTensor t;
          if (!ParseTensor(stream, f.payload_begin, f.payload_begin + f.payload_size, t)) {
            return RejectNull<FastPath>(reason, "failed to parse TensorProto initializer in engram graph");
          }
          inits.push_back(std::move(t));
        } else if (f.number == 12 && f.length_delimited) {
          std::string name;
          if (!ParseValueInfoName(stream, f.payload_begin, f.payload_begin + f.payload_size, name)) {
            return RejectNull<FastPath>(reason, "failed to parse graph output metadata in engram graph");
          }
          graph_outputs.push_back(std::move(name));
        }
      }
      if (gr.Failed()) {
        return RejectNull<FastPath>(reason, "engram GraphProto protobuf is malformed");
      }
    }

    const ParsedNode* hash_node = nullptr;
    const ParsedNode* gather_node = nullptr;
    const ParsedNode* cast_node = nullptr;
    const ParsedNode* reshape_node = nullptr;
    std::vector<const ParsedNode*> constant_nodes;
    for (const auto& n : nodes) {
      if (n.op_type == "NGramHashMapping") {
        if (hash_node) return RejectNull<FastPath>(reason, "duplicate NGramHashMapping node in engram graph");
        hash_node = &n;
      } else if (n.op_type == "GatherBlockQuantized") {
        if (gather_node) return RejectNull<FastPath>(reason, "duplicate GatherBlockQuantized node in engram graph");
        gather_node = &n;
      } else if (n.op_type == "Cast") {
        if (cast_node) return RejectNull<FastPath>(reason, "duplicate Cast node in engram graph");
        cast_node = &n;
      } else if (n.op_type == "Reshape") {
        if (reshape_node) return RejectNull<FastPath>(reason, "duplicate Reshape node in engram graph");
        reshape_node = &n;
      } else if (n.op_type == "Constant") {
        constant_nodes.push_back(&n);
      } else {
        return RejectNull<FastPath>(reason, "unsupported op '" + n.op_type + "' in engram graph");
      }
    }
    if (!hash_node || !gather_node || !cast_node) {
      return RejectNull<FastPath>(reason, "engram graph is missing NGramHashMapping, GatherBlockQuantized, or Cast");
    }
    if (hash_node->domain != "com.microsoft" || gather_node->domain != "com.microsoft") {
      return RejectNull<FastPath>(reason, "engram hash/gather ops are not in com.microsoft domain");
    }
    if (!cast_node->domain.empty() && cast_node->domain != "ai.onnx") {
      return RejectNull<FastPath>(reason, "engram Cast op is not in default ONNX domain");
    }
    if (reshape_node && !reshape_node->domain.empty() && reshape_node->domain != "ai.onnx") {
      return RejectNull<FastPath>(reason, "engram Reshape op is not in default ONNX domain");
    }

    if (GetIntAttr(*gather_node, "gather_axis", 0) != 0 ||
        GetIntAttr(*gather_node, "quantize_axis", 1) != 1 ||
        GetIntAttr(*gather_node, "block_size", 0) != 0 ||
        GetIntAttr(*cast_node, "to", 0) != 10) {
      return RejectNull<FastPath>(reason, "engram GatherBlockQuantized or Cast attributes do not match fast path");
    }

    if (hash_node->inputs.size() < 4 || hash_node->inputs.size() > 7) {
      return RejectNull<FastPath>(reason, "unexpected NGramHashMapping input arity");
    }
    if (hash_node->inputs.size() >= 7 && !hash_node->inputs[6].empty()) {
      return RejectNull<FastPath>(reason, "NGramHashMapping segment_ids input is unsupported");
    }
    if (hash_node->outputs.empty() || hash_node->outputs[0].empty()) {
      return RejectNull<FastPath>(reason, "NGramHashMapping has no output");
    }
    if (!expected_input_ids_name.empty() && hash_node->inputs[0] != expected_input_ids_name) {
      return RejectNull<FastPath>(reason, "NGramHashMapping input_ids name does not match config");
    }
    if (!expected_past_tokens_name.empty() && hash_node->inputs[3] != expected_past_tokens_name) {
      return RejectNull<FastPath>(reason, "NGramHashMapping past_tokens name does not match config");
    }
    if (!expected_present_tokens_name.empty() &&
        (hash_node->outputs.size() < 2 || hash_node->outputs[1] != expected_present_tokens_name)) {
      return RejectNull<FastPath>(reason, "NGramHashMapping present_tokens output does not match config");
    }

    if (gather_node->inputs.size() < 3 || gather_node->inputs.size() > 4) {
      return RejectNull<FastPath>(reason, "unexpected GatherBlockQuantized input arity");
    }
    if (gather_node->inputs.size() >= 4 && !gather_node->inputs[3].empty()) {
      return RejectNull<FastPath>(reason, "GatherBlockQuantized zero_points input is unsupported");
    }
    if (gather_node->inputs[1] != hash_node->outputs[0]) {
      return RejectNull<FastPath>(reason, "GatherBlockQuantized indices input is not wired from NGramHashMapping");
    }
    if (gather_node->outputs.size() != 1 || gather_node->outputs[0].empty()) {
      return RejectNull<FastPath>(reason, "GatherBlockQuantized must have a single output");
    }

    if (cast_node->inputs.size() != 1 || cast_node->inputs[0] != gather_node->outputs[0]) {
      return RejectNull<FastPath>(reason, "Cast input is not wired from GatherBlockQuantized");
    }
    if (cast_node->outputs.size() != 1 || cast_node->outputs[0].empty()) {
      return RejectNull<FastPath>(reason, "Cast must have a single output");
    }

    std::string final_embeddings_output = cast_node->outputs[0];
    if (reshape_node) {
      if (reshape_node->inputs.size() != 2 || reshape_node->inputs[0] != cast_node->outputs[0]) {
        return RejectNull<FastPath>(reason, "Reshape input is not wired from Cast");
      }
      if (reshape_node->outputs.size() != 1 || reshape_node->outputs[0].empty()) {
        return RejectNull<FastPath>(reason, "Reshape must have a single output");
      }
      final_embeddings_output = reshape_node->outputs[0];
    }
    for (const auto* cn : constant_nodes) {
      if (!reshape_node || cn->outputs.size() != 1 || cn->outputs[0] != reshape_node->inputs[1]) {
        return RejectNull<FastPath>(reason, "engram graph contains an unexpected Constant node");
      }
    }
    if (!expected_embeddings_name.empty() && final_embeddings_output != expected_embeddings_name) {
      return RejectNull<FastPath>(reason, "engram embeddings output name does not match config");
    }
    if (!graph_outputs.empty()) {
      const bool has_present = hash_node->outputs.size() >= 2 && !hash_node->outputs[1].empty();
      for (const auto& gout : graph_outputs) {
        if (gout != final_embeddings_output && (!has_present || gout != hash_node->outputs[1])) {
          return RejectNull<FastPath>(reason, "engram graph exposes unexpected output '" + gout + "'");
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
    if (!mult_t || !vocab_t || !weight_t || !scale_t) {
      return RejectNull<FastPath>(reason, "required engram initializers are missing");
    }
    if (hash_node->inputs.size() > 4 && !hash_node->inputs[4].empty() && !offset_t) {
      return RejectNull<FastPath>(reason, "engram head_offsets initializer is missing");
    }
    if (hash_node->inputs.size() > 5 && !hash_node->inputs[5].empty() && !eos_t) {
      return RejectNull<FastPath>(reason, "engram eos_token_id initializer is missing");
    }
    if (weight_t->data_type != 17 || weight_t->dims.size() != 2 || weight_t->ext_location.empty()) {
      return RejectNull<FastPath>(reason, "engram table initializer is not an external 2D FLOAT8E4M3FN tensor");
    }
    if (weight_t->data_location != 0 && weight_t->data_location != 1) {
      return RejectNull<FastPath>(reason, "engram table initializer has unsupported data_location");
    }

    auto fp = std::make_unique<FastPath>();
    fp->max_ngram_size = GetIntAttr(*hash_node, "max_ngram_size", 0);
    fp->n_head_per_ngram = GetIntAttr(*hash_node, "n_head_per_ngram", 0);
    fp->ngram_pad_id = GetIntAttr(*hash_node, "pad_id", 0);
    fp->reset_on_eos = GetIntAttr(*hash_node, "reset_on_eos", 0) != 0;
    if (fp->max_ngram_size < 2 || fp->n_head_per_ngram < 1 ||
        (history_len > 0 && fp->max_ngram_size - 1 != history_len)) {
      return RejectNull<FastPath>(reason, "engram n-gram attributes do not match expected history length");
    }
    const int64_t state_len = fp->max_ngram_size - 1;
    if (fp->n_head_per_ngram > std::numeric_limits<int64_t>::max() / state_len) {
      return RejectNull<FastPath>(reason, "engram head count overflows int64");
    }
    fp->num_heads = state_len * fp->n_head_per_ngram;
    fp->num_rows = weight_t->dims[0];
    fp->row_width = weight_t->dims[1];
    if (fp->num_rows <= 0 || fp->row_width <= 0) {
      return RejectNull<FastPath>(reason, "engram table dimensions must be positive");
    }
    if (fp->num_heads > std::numeric_limits<int64_t>::max() / fp->row_width) {
      return RejectNull<FastPath>(reason, "engram output width overflows int64");
    }
    if (fp->num_heads * fp->row_width != out_width) {
      return RejectNull<FastPath>(reason, "engram table width does not match decoder engram input width");
    }

    fp->multipliers = ExtractInt64(*mult_t, config_root, onnx_dir, reason);
    if (fp->multipliers.empty()) return nullptr;
    fp->vocab_sizes = ExtractInt64(*vocab_t, config_root, onnx_dir, reason);
    if (fp->vocab_sizes.empty()) return nullptr;
    if (static_cast<int64_t>(fp->multipliers.size()) < fp->max_ngram_size ||
        static_cast<int64_t>(fp->vocab_sizes.size()) != fp->num_heads) {
      return RejectNull<FastPath>(reason, "engram multipliers or vocab_sizes length mismatch");
    }
    for (int64_t vs : fp->vocab_sizes) {
      if (vs <= 0) return RejectNull<FastPath>(reason, "engram vocab_sizes contains a non-positive entry");
    }
    if (offset_t) {
      fp->head_offsets = ExtractInt64(*offset_t, config_root, onnx_dir, reason);
      if (static_cast<int64_t>(fp->head_offsets.size()) != fp->num_heads) {
        if (reason && reason->empty()) *reason = "engram head_offsets length mismatch";
        return nullptr;
      }
      for (int64_t h = 0; h < fp->num_heads; ++h) {
        const int64_t offset = fp->head_offsets[static_cast<size_t>(h)];
        const int64_t vocab_size = fp->vocab_sizes[static_cast<size_t>(h)];
        if (offset < 0 || offset > std::numeric_limits<int64_t>::max() - vocab_size) {
          return RejectNull<FastPath>(reason, "engram head_offsets contains a negative or overflowing offset");
        }
      }
    }
    if (eos_t) {
      auto ev = ExtractInt64(*eos_t, config_root, onnx_dir, reason);
      if (ev.empty()) return nullptr;
      fp->has_eos = true;
      fp->eos_token_id = ev[0];
    }
    auto scales = ExtractFloat(*scale_t, config_root, onnx_dir, reason);
    if (scales.size() != 1) {
      if (reason && reason->empty()) *reason = "engram scale initializer must be a scalar FLOAT32";
      return nullptr;
    }
    const float scale = scales[0];
    for (uint32_t b = 0; b < 256; ++b) {
      fp->lut[b] = FloatToHalfBits(Fp8E4M3FnToFloat(static_cast<uint8_t>(b)) * scale);
    }

    const uint64_t u_rows = static_cast<uint64_t>(fp->num_rows);
    const uint64_t u_width = static_cast<uint64_t>(fp->row_width);
    if (u_rows > std::numeric_limits<uint64_t>::max() / u_width) {
      return RejectNull<FastPath>(reason, "engram external table byte size overflows uint64");
    }
    const uint64_t table_bytes = u_rows * u_width;
    if (weight_t->has_ext_length && weight_t->ext_length != table_bytes) {
      return RejectNull<FastPath>(reason, "engram external table declared length does not match shape");
    }

    const auto data_path = ResolveSafePathUnderRoot(config_root, onnx_dir, weight_t->ext_location);
    if (data_path.empty()) {
      return RejectNull<FastPath>(reason, "engram external table path escapes config directory");
    }
    fp->fd = ::open(data_path.c_str(), O_RDONLY);
    if (fp->fd < 0) {
      return RejectNull<FastPath>(reason, "failed to open engram external table file");
    }
    struct stat st{};
    if (::fstat(fp->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
      return RejectNull<FastPath>(reason, "engram external table path is not a regular file");
    }
    const uint64_t data_file_size = static_cast<uint64_t>(st.st_size);
    if (weight_t->ext_offset > data_file_size ||
        table_bytes > data_file_size - weight_t->ext_offset ||
        weight_t->ext_offset >
            static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - table_bytes) {
      return RejectNull<FastPath>(reason, "engram external table file is truncated");
    }
    ::fcntl(fp->fd, F_NOCACHE, 1);
    fp->data_offset = weight_t->ext_offset;

    // Configure 2-way set-associative hot row cache sized by a 32 MiB default byte budget and
    // capped at the table's row count as well as the 4M-row / 512 MiB ceilings.
    const size_t row_bytes = static_cast<size_t>(fp->row_width);
    const size_t max_rows_by_bytes = kMaxCacheBytes / row_bytes;
    const size_t table_rows = static_cast<size_t>(
        std::min<uint64_t>(u_rows, static_cast<uint64_t>(std::numeric_limits<size_t>::max())));
    const size_t max_effective_rows = std::min({kMaxCacheRows, max_rows_by_bytes, table_rows});

    size_t requested_rows = kDefaultCacheBytes / row_bytes;
    if (env_cache_rows.has_value()) {
      requested_rows = static_cast<size_t>(
          std::min<uint64_t>(*env_cache_rows, static_cast<uint64_t>(kMaxCacheRows)));
    }
    const size_t cache_rows = std::min(requested_rows, max_effective_rows);
    if (cache_rows >= kWays) {
      size_t sets = 1;
      while (sets <= (cache_rows / kWays) / 2) sets <<= 1;
      fp->num_sets = sets;
      fp->set_mask = sets - 1;
      fp->cache_tags.assign(sets * kWays, -1);
      fp->cache_lru.assign(sets, 0);
      fp->cache_data.resize(sets * kWays * row_bytes);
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

  void Run(std::span<const EngramRequestView> requests,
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

CpuEngram::CpuEngram(const DecoderOnly_Model& model, std::unique_ptr<FastPath> fp,
                     ONNXTensorElementDataType out_type, int64_t out_width, int64_t out_history_length)
    : config{model.config_->model.engram},
      session{nullptr},
      type{out_type},
      width{out_width},
      history_length{out_history_length},
      pad_id{model.config_->model.decoder.ple_token_pad_id},
      fast_path{std::move(fp)} {}
#endif

CpuEngram::CpuEngram(const DecoderOnly_Model& model)
    : config{model.config_->model.engram},
      session{model.EnsureEngramSession()},
      pad_id{model.config_->model.decoder.ple_token_pad_id} {
  if (session == nullptr) {
    throw std::runtime_error("Engine Engram requires an engram session.");
  }
  const auto& decoder_input = model.config_->model.decoder.inputs.engram_embeddings;
  const auto decoder_shape = model.session_info_.GetInputShape(decoder_input);
  const auto decoder_type = model.session_info_.GetInputDataType(decoder_input);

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

CpuEngram::~CpuEngram() = default;

bool CpuEngram::UsesFastPath() const {
#if defined(__APPLE__)
  return fast_path != nullptr;
#else
  return false;
#endif
}

std::string CpuEngram::FastPathSummary() const {
#if defined(__APPLE__)
  return fast_path ? fast_path->Summary() : std::string{};
#else
  return {};
#endif
}

void CpuEngram::Run(std::span<const EngramRequestView> requests, Tensor& output,
                    CpuEmbedding::Workspace& workspace, Tensor* present_tokens) const {
  auto bytes = workspace.Prepare(output);
  auto host = bytes.CpuSpan();
  const size_t row_bytes = static_cast<size_t>(width) * Ort::SizeOf(type);
  DeviceSpan<int64_t> present_span;
  if (present_tokens) present_span = present_tokens->GetDeviceSpan<int64_t>();
#if defined(__APPLE__)
  if (fast_path) {
    fast_path->Run(requests,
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
    const auto tokens = request.tokens;
    const auto history = request.history;
    if (request.processed < 0 || static_cast<size_t>(request.processed) > history.size() ||
        (offset + tokens.size()) * row_bytes > host.size_bytes()) {
      throw std::runtime_error("Engine Engram tokens do not match the packed decoder rows.");
    }
    const auto processed = static_cast<size_t>(request.processed);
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

std::shared_ptr<const CpuEngram> TryCreateFastCpuEngram(const DecoderOnly_Model& model,
                                                        std::string* fallback_reason) {
#if defined(__APPLE__)
  if (fallback_reason) fallback_reason->clear();
  if (!ReadFastEngramEnabledEnv()) {
    return RejectNull<const CpuEngram>(fallback_reason, "disabled by ORTGENAI_FAST_ENGRAM");
  }
  // Validate ORTGENAI_ENGRAM_CACHE_ROWS eagerly whenever fast Engram is enabled.
  (void)ReadEngramCacheRowsEnv();

  const auto& config = model.config_->model.engram;
  if (config.filename.empty()) {
    return RejectNull<const CpuEngram>(fallback_reason, "engram model filename is empty");
  }
  if (!CanUseDiskFastPathImpl(*model.config_, fallback_reason)) {
    return nullptr;
  }
  const auto& decoder_input = model.config_->model.decoder.inputs.engram_embeddings;
  if (!model.session_info_.HasInput(decoder_input)) {
    return RejectNull<const CpuEngram>(fallback_reason, "decoder model does not expose engram_embeddings input");
  }
  const auto decoder_shape = model.session_info_.GetInputShape(decoder_input);
  const auto decoder_type = model.session_info_.GetInputDataType(decoder_input);
  if (decoder_shape.size() != 2 || decoder_shape[1] <= 0) {
    return RejectNull<const CpuEngram>(fallback_reason, "decoder engram_embeddings input is not 2D with positive width");
  }
  int64_t expected_history_len = 0;
  if (model.session_info_.HasInput(config.outputs.present_tokens)) {
    const auto shape = model.session_info_.GetInputShape(config.outputs.present_tokens);
    if (model.session_info_.GetInputDataType(config.outputs.present_tokens) !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        shape.size() != 2 || shape[1] <= 0) {
      return RejectNull<const CpuEngram>(fallback_reason, "decoder present_tokens input is not 2D INT64 with positive width");
    }
    expected_history_len = shape[1];
  }
  auto fp = CpuEngram::FastPath::TryCreate(
      std::filesystem::path{model.config_->config_path.string()}, config.filename,
      decoder_type, decoder_shape[1], expected_history_len,
      config.inputs.input_ids, config.inputs.past_tokens,
      config.outputs.embeddings, config.outputs.present_tokens,
      fallback_reason);
  if (!fp) return nullptr;
  const int64_t history_len = fp->max_ngram_size - 1;
  return std::make_shared<CpuEngram>(model, std::move(fp), decoder_type, decoder_shape[1], history_len);
#else
  (void)model;
  if (fallback_reason) *fallback_reason = "only supported on Apple platforms";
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

bool FastCpuEngramTestHandle::CanUseDiskFastPath(const Config& config, std::string* reason) {
  return CanUseDiskFastPathImpl(config, reason);
}

std::unique_ptr<FastCpuEngramTestHandle> FastCpuEngramTestHandle::TryCreate(
    const std::string& config_dir,
    const std::string& onnx_filename,
    int64_t expected_width,
    int64_t expected_history_length,
    std::string* fallback_reason) {
  if (fallback_reason) fallback_reason->clear();
  auto fp = CpuEngram::FastPath::TryCreate(
      std::filesystem::path{config_dir}, onnx_filename,
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, expected_width, expected_history_length,
      {}, {}, {}, {}, fallback_reason);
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
  std::vector<EngramRequestView> views;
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

size_t FastCpuEngramTestHandle::CacheCapacityRows() const {
  return impl_->fast_path->CacheCapacityRows();
}

size_t FastCpuEngramTestHandle::CacheBytes() const {
  return impl_->fast_path->CacheBytes();
}
#endif

}  // namespace Generators
