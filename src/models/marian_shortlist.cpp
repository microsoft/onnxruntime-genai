// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "marian_shortlist.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "json.h"

namespace Generators {

namespace {

constexpr std::string_view kShortlistFilename{"vocab_shortlist.json"};
constexpr std::string_view kShortlistEncoding{"bitset_base64_le"};

std::vector<uint8_t> DecodeBase64(std::string_view encoded) {
  static constexpr int8_t kDecTable[256] = {
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -2,
      -2,
      -1,
      -1,
      -2,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -2,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      62,
      -1,
      -1,
      -1,
      63,
      52,
      53,
      54,
      55,
      56,
      57,
      58,
      59,
      60,
      61,
      -1,
      -1,
      -1,
      -3,
      -1,
      -1,
      -1,
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      26,
      27,
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50,
      51,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
      -1,
  };

  std::vector<uint8_t> out;
  out.reserve((encoded.size() * 3) / 4);
  uint32_t val = 0;
  int bits = 0;
  bool seen_pad = false;
  size_t pad_count = 0;

  for (unsigned char ch : encoded) {
    const int8_t d = kDecTable[ch];
    if (d == -2) {
      continue;
    }
    if (d == -1) {
      throw std::runtime_error("vocab_shortlist.json contains invalid base64 character");
    }
    if (d == -3) {
      seen_pad = true;
      ++pad_count;
      continue;
    }
    if (seen_pad) {
      throw std::runtime_error("vocab_shortlist.json contains data after base64 padding");
    }
    val = (val << 6) | static_cast<uint32_t>(d);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
    }
  }
  if (bits >= 6 || pad_count > 2 || (bits > 0 && ((val & ((1u << bits) - 1u)) != 0))) {
    throw std::runtime_error("vocab_shortlist.json contains truncated or non-canonical base64");
  }
  return out;
}

MarianShortlistEntry BuildValidatedEntry(
    int32_t prefix_token_id,
    int64_t active_count,
    std::string_view bitset_b64,
    int64_t vocab_size) {
  if (vocab_size <= 0) {
    throw std::runtime_error("vocab_shortlist.json requires positive vocab_size");
  }
  const size_t expected_bytes = static_cast<size_t>((vocab_size + 7) / 8);
  MarianShortlistEntry entry;
  entry.prefix_token_id = prefix_token_id;
  entry.bitset = DecodeBase64(bitset_b64);
  if (entry.bitset.size() != expected_bytes) {
    throw std::runtime_error(
        "vocab_shortlist.json bitset byte length mismatch: expected " +
        std::to_string(expected_bytes) + ", got " + std::to_string(entry.bitset.size()));
  }
  const int rem_bits = static_cast<int>(vocab_size & 7);
  if (rem_bits != 0) {
    const uint8_t trailing_mask = static_cast<uint8_t>(~((1u << rem_bits) - 1u));
    if ((entry.bitset.back() & trailing_mask) != 0) {
      throw std::runtime_error("vocab_shortlist.json has trailing bits set past vocab_size");
    }
  }
  if (active_count <= 0 || active_count > vocab_size) {
    throw std::runtime_error(
        "vocab_shortlist.json active_count out of range: " + std::to_string(active_count) +
        " (vocab_size=" + std::to_string(vocab_size) + ")");
  }
  entry.sorted_token_ids.reserve(static_cast<size_t>(active_count));
  for (size_t byte_idx = 0; byte_idx < entry.bitset.size(); ++byte_idx) {
    uint8_t b = entry.bitset[byte_idx];
    while (b != 0) {
      int bit = 0;
      while (((b >> bit) & 1u) == 0) {
        ++bit;
      }
      entry.sorted_token_ids.push_back(static_cast<int32_t>(byte_idx * 8u + static_cast<size_t>(bit)));
      b &= static_cast<uint8_t>(b - 1u);
    }
  }
  if (static_cast<int64_t>(entry.sorted_token_ids.size()) != active_count || entry.sorted_token_ids.empty()) {
    throw std::runtime_error(
        "vocab_shortlist.json active_count mismatch: declared " + std::to_string(active_count) +
        ", decoded " + std::to_string(entry.sorted_token_ids.size()));
  }
  return entry;
}

int64_t ParseStrictInt64(JSON::Value value, std::string_view field_name) {
  const double d = JSON::Get<double>(value);
  // Largest exact integer representable in IEEE-754 double is 2^53.
  constexpr double kMaxExactInt = 9007199254740992.0;
  if (!std::isfinite(d) || std::trunc(d) != d || d < -kMaxExactInt || d > kMaxExactInt) {
    throw std::runtime_error(
        "vocab_shortlist.json field '" + std::string(field_name) + "' must be an exact integer");
  }
  return static_cast<int64_t>(d);
}

struct RawShortlistEntryJson : JSON::Element {
  bool has_prefix_id{false};
  bool has_active_count{false};
  bool has_bitset{false};
  int64_t prefix_token_id{-1};
  int64_t active_count{0};
  std::string bitset_b64;

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "prefix_token_id") {
      prefix_token_id = ParseStrictInt64(value, name);
      has_prefix_id = true;
    } else if (name == "active_count") {
      active_count = ParseStrictInt64(value, name);
      has_active_count = true;
    } else if (name == "bitset_b64") {
      bitset_b64 = std::string(JSON::Get<std::string_view>(value));
      has_bitset = true;
    }
  }
};

struct ByPrefixMapJson : JSON::Element {
  std::vector<std::pair<std::string, std::unique_ptr<RawShortlistEntryJson>>> entries;

  JSON::Element& OnObject(std::string_view name) override {
    entries.emplace_back(std::string(name), std::make_unique<RawShortlistEntryJson>());
    return *entries.back().second;
  }
};

struct VocabShortlistRootJson : JSON::Element {
  int64_t version{-1};
  int64_t vocab_size{-1};
  bool include_source_input_ids{true};
  std::string encoding;
  bool has_default_obj{false};
  RawShortlistEntryJson default_obj;
  ByPrefixMapJson by_prefix;

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "version") {
      version = ParseStrictInt64(value, name);
    } else if (name == "vocab_size") {
      vocab_size = ParseStrictInt64(value, name);
    } else if (name == "include_source_input_ids") {
      include_source_input_ids = JSON::Get<bool>(value);
    } else if (name == "encoding") {
      encoding = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "default") {
      JSON::Get<std::nullptr_t>(value);
    }
  }

  JSON::Element& OnObject(std::string_view name) override {
    if (name == "default") {
      has_default_obj = true;
      return default_obj;
    }
    if (name == "by_prefix_token") {
      return by_prefix;
    }
    throw JSON::unknown_value_error{};
  }
};

struct VocabShortlistOuterJson : JSON::Element {
  explicit VocabShortlistOuterJson(VocabShortlistRootJson& inner) : inner_{inner} {}
  JSON::Element& OnObject(std::string_view name) override {
    if (name.empty()) {
      return inner_;
    }
    throw JSON::unknown_value_error{};
  }
  VocabShortlistRootJson& inner_;
};
struct PbCursor {
  const uint8_t* ptr{nullptr};
  const uint8_t* end{nullptr};

  bool Empty() const { return ptr >= end; }

  bool ReadVarint(uint64_t& out) {
    out = 0;
    int shift = 0;
    while (ptr < end && shift < 64) {
      const uint8_t byte = *ptr++;
      out |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
      if ((byte & 0x80u) == 0) {
        return true;
      }
      shift += 7;
    }
    return false;
  }

  bool ReadField(uint32_t& field_num, uint32_t& wire_type, const uint8_t*& payload, size_t& payload_len, uint64_t& varint_val,
                 const uint8_t*& field_raw_begin, size_t& field_raw_len) {
    if (ptr >= end) return false;
    field_raw_begin = ptr;
    uint64_t tag = 0;
    if (!ReadVarint(tag)) return false;
    field_num = static_cast<uint32_t>(tag >> 3);
    wire_type = static_cast<uint32_t>(tag & 7u);
    if (field_num == 0) return false;
    payload = nullptr;
    payload_len = 0;
    varint_val = 0;
    switch (wire_type) {
      case 0:
        if (!ReadVarint(varint_val)) return false;
        break;
      case 1:
        if (static_cast<size_t>(end - ptr) < 8) return false;
        payload = ptr;
        payload_len = 8;
        ptr += 8;
        break;
      case 2: {
        uint64_t len = 0;
        if (!ReadVarint(len) || len > static_cast<uint64_t>(end - ptr)) return false;
        payload = ptr;
        payload_len = static_cast<size_t>(len);
        ptr += payload_len;
        break;
      }
      case 5:
        if (static_cast<size_t>(end - ptr) < 4) return false;
        payload = ptr;
        payload_len = 4;
        ptr += 4;
        break;
      default:
        return false;
    }
    field_raw_len = static_cast<size_t>(ptr - field_raw_begin);
    return true;
  }
};

void AppendVarint(std::vector<uint8_t>& buf, uint64_t v) {
  while (v >= 0x80u) {
    buf.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  buf.push_back(static_cast<uint8_t>(v));
}

void AppendTag(std::vector<uint8_t>& buf, uint32_t field_num, uint32_t wire_type) {
  AppendVarint(buf, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void AppendVarintField(std::vector<uint8_t>& buf, uint32_t field_num, uint64_t v) {
  AppendTag(buf, field_num, 0);
  AppendVarint(buf, v);
}

void AppendBytesField(std::vector<uint8_t>& buf, uint32_t field_num, const void* data, size_t len) {
  AppendTag(buf, field_num, 2);
  AppendVarint(buf, len);
  const auto* bytes = static_cast<const uint8_t*>(data);
  buf.insert(buf.end(), bytes, bytes + len);
}

void AppendStringField(std::vector<uint8_t>& buf, uint32_t field_num, std::string_view s) {
  AppendBytesField(buf, field_num, s.data(), s.size());
}

struct ParsedNode {
  const uint8_t* raw_begin{nullptr};
  size_t raw_len{0};
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::string name;
  std::string op_type;
  std::string domain;
  std::unordered_map<std::string, int64_t> int_attrs;
};

bool ParseNodeProto(const uint8_t* data, size_t len, const uint8_t* raw_begin, size_t raw_len, ParsedNode& out) {
  out = ParsedNode{};
  out.raw_begin = raw_begin;
  out.raw_len = raw_len;
  PbCursor cur{data, data + len};
  while (!cur.Empty()) {
    uint32_t fnum = 0, wtype = 0;
    const uint8_t *pay = nullptr, *fraw = nullptr;
    size_t pay_len = 0, fraw_len = 0;
    uint64_t vval = 0;
    if (!cur.ReadField(fnum, wtype, pay, pay_len, vval, fraw, fraw_len)) return false;
    if (fnum == 1 && wtype == 2) {
      out.inputs.emplace_back(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 2 && wtype == 2) {
      out.outputs.emplace_back(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 3 && wtype == 2) {
      out.name.assign(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 4 && wtype == 2) {
      out.op_type.assign(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 7 && wtype == 2) {
      out.domain.assign(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 5 && wtype == 2) {
      PbCursor acur{pay, pay + pay_len};
      std::string aname;
      int64_t aval = 0;
      bool has_int = false;
      while (!acur.Empty()) {
        uint32_t af = 0, aw = 0;
        const uint8_t *ap = nullptr, *ar = nullptr;
        size_t apl = 0, arl = 0;
        uint64_t av = 0;
        if (!acur.ReadField(af, aw, ap, apl, av, ar, arl)) return false;
        if (af == 1 && aw == 2) {
          aname.assign(reinterpret_cast<const char*>(ap), apl);
        } else if (af == 3 && aw == 0) {
          aval = static_cast<int64_t>(av);
          has_int = true;
        }
      }
      if (!aname.empty() && has_int) {
        out.int_attrs[aname] = aval;
      }
    }
  }
  return true;
}

struct ParsedInitializer {
  const uint8_t* raw_begin{nullptr};
  size_t raw_len{0};
  std::string name;
  int32_t data_type{0};
  std::vector<int64_t> dims;
  int32_t data_location{0};
  const uint8_t* raw_data{nullptr};
  size_t raw_data_len{0};
  std::vector<float> float_data;
  std::string ext_location;
  uint64_t ext_offset{0};
  uint64_t ext_length{0};
  bool has_ext_length{false};
};

bool ParseTensorProto(const uint8_t* data, size_t len, const uint8_t* raw_begin, size_t raw_len, ParsedInitializer& out) {
  out = ParsedInitializer{};
  out.raw_begin = raw_begin;
  out.raw_len = raw_len;
  PbCursor cur{data, data + len};
  while (!cur.Empty()) {
    uint32_t fnum = 0, wtype = 0;
    const uint8_t *pay = nullptr, *fraw = nullptr;
    size_t pay_len = 0, fraw_len = 0;
    uint64_t vval = 0;
    if (!cur.ReadField(fnum, wtype, pay, pay_len, vval, fraw, fraw_len)) return false;
    if (fnum == 1 && wtype == 0) {
      out.dims.push_back(static_cast<int64_t>(vval));
    } else if (fnum == 1 && wtype == 2) {
      PbCursor pcur{pay, pay + pay_len};
      while (!pcur.Empty()) {
        uint64_t d = 0;
        if (!pcur.ReadVarint(d)) return false;
        out.dims.push_back(static_cast<int64_t>(d));
      }
    } else if (fnum == 2 && wtype == 0) {
      out.data_type = static_cast<int32_t>(vval);
    } else if (fnum == 8 && wtype == 2) {
      out.name.assign(reinterpret_cast<const char*>(pay), pay_len);
    } else if (fnum == 9 && wtype == 2) {
      out.raw_data = pay;
      out.raw_data_len = pay_len;
    } else if (fnum == 4 && wtype == 5) {
      float f = 0.0f;
      std::memcpy(&f, pay, 4);
      out.float_data.push_back(f);
    } else if (fnum == 4 && wtype == 2) {
      if (pay_len % 4 != 0) return false;
      const size_t n = pay_len / 4;
      const size_t old = out.float_data.size();
      out.float_data.resize(old + n);
      std::memcpy(out.float_data.data() + old, pay, pay_len);
    } else if (fnum == 14 && wtype == 0) {
      out.data_location = static_cast<int32_t>(vval);
    } else if (fnum == 13 && wtype == 2) {
      PbCursor ecur{pay, pay + pay_len};
      std::string k, v;
      while (!ecur.Empty()) {
        uint32_t ef = 0, ew = 0;
        const uint8_t *ep = nullptr, *er = nullptr;
        size_t epl = 0, erl = 0;
        uint64_t ev = 0;
        if (!ecur.ReadField(ef, ew, ep, epl, ev, er, erl)) return false;
        if (ef == 1 && ew == 2) k.assign(reinterpret_cast<const char*>(ep), epl);
        if (ef == 2 && ew == 2) v.assign(reinterpret_cast<const char*>(ep), epl);
      }
      if (k == "location")
        out.ext_location = v;
      else if (k == "offset")
        out.ext_offset = std::stoull(v);
      else if (k == "length") {
        out.ext_length = std::stoull(v);
        out.has_ext_length = true;
      }
    }
  }
  return true;
}

std::string ParseValueInfoName(const uint8_t* data, size_t len) {
  PbCursor cur{data, data + len};
  while (!cur.Empty()) {
    uint32_t fnum = 0, wtype = 0;
    const uint8_t *pay = nullptr, *fraw = nullptr;
    size_t pay_len = 0, fraw_len = 0;
    uint64_t vval = 0;
    if (!cur.ReadField(fnum, wtype, pay, pay_len, vval, fraw, fraw_len)) return {};
    if (fnum == 1 && wtype == 2) {
      return std::string(reinterpret_cast<const char*>(pay), pay_len);
    }
  }
  return {};
}

std::vector<uint8_t> BuildFloat2DValueInfoField(uint32_t field_num, std::string_view name, std::string_view dim0_param, int64_t dim1_val) {
  std::vector<uint8_t> dim0;
  AppendStringField(dim0, 2, dim0_param);
  std::vector<uint8_t> dim1;
  AppendVarintField(dim1, 1, static_cast<uint64_t>(dim1_val));

  std::vector<uint8_t> shape;
  AppendBytesField(shape, 1, dim0.data(), dim0.size());
  AppendBytesField(shape, 1, dim1.data(), dim1.size());

  std::vector<uint8_t> tensor_type;
  AppendVarintField(tensor_type, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  AppendBytesField(tensor_type, 2, shape.data(), shape.size());

  std::vector<uint8_t> type_proto;
  AppendBytesField(type_proto, 1, tensor_type.data(), tensor_type.size());

  std::vector<uint8_t> vi;
  AppendStringField(vi, 1, name);
  AppendBytesField(vi, 2, type_proto.data(), type_proto.size());

  std::vector<uint8_t> field;
  AppendBytesField(field, field_num, vi.data(), vi.size());
  return field;
}

std::vector<uint8_t> BuildIntAttr(std::string_view name, int64_t val) {
  std::vector<uint8_t> a;
  AppendStringField(a, 1, name);
  AppendVarintField(a, 3, static_cast<uint64_t>(val));
  AppendVarintField(a, 20, 2);  // AttributeProto::INT = 2
  return a;
}

std::vector<uint8_t> BuildRawInitializerProto(
    std::string_view name,
    int32_t elem_type,
    std::span<const int64_t> dims,
    const void* raw_bytes,
    size_t byte_length) {
  std::vector<uint8_t> t;
  t.reserve(byte_length + 64u);
  for (int64_t d : dims) {
    AppendVarintField(t, 1, static_cast<uint64_t>(d));
  }
  AppendVarintField(t, 2, static_cast<uint64_t>(elem_type));
  AppendStringField(t, 8, name);
  AppendBytesField(t, 9, raw_bytes, byte_length);
  return t;
}

// Builds a single fused decoder ModelProto whose final `MatMulNBits` (+ optional `Add` bias) runs directly over the
// `active_n` shortlisted rows, outputting `logits` (`[batch_size, active_n]`) and `hidden_state_name` (when
// `include_source_input_ids` needs `hidden_states` for source-copy rows) in ONE OrtSession::Run call per step!
std::vector<uint8_t> BuildFusedShortlistedDecoderModelProto(
    const MarianExtractedLmHead& lm_head,
    std::string_view logits_output_name,
    bool emit_hidden_state_output,
    int64_t active_n,
    const uint8_t* weight_q4_data,
    size_t weight_q4_bytes,
    const float* scales_data,
    size_t scales_bytes,
    const float* bias_data,
    size_t bias_bytes) {
  const std::string w_name = "__shortlist_lm_head_B";
  const std::string s_name = "__shortlist_lm_head_scales";
  const std::string b_name = "__shortlist_lm_head_bias";
  const std::string mm_out = (bias_data != nullptr && bias_bytes > 0)
                                 ? "__shortlist_lm_head_mm_out"
                                 : std::string(logits_output_name);

  std::vector<uint8_t> mm_node;
  AppendStringField(mm_node, 1, lm_head.hidden_state_name);
  AppendStringField(mm_node, 1, w_name);
  AppendStringField(mm_node, 1, s_name);
  AppendStringField(mm_node, 2, mm_out);
  AppendStringField(mm_node, 3, "node_shortlist_lm_head_Q4");
  AppendStringField(mm_node, 4, "MatMulNBits");
  AppendStringField(mm_node, 7, "com.microsoft");
  for (const auto& [k, v] : std::initializer_list<std::pair<std::string_view, int64_t>>{
           {"K", lm_head.hidden_size},
           {"N", active_n},
           {"bits", lm_head.bits},
           {"block_size", lm_head.block_size},
           {"accuracy_level", lm_head.accuracy_level}}) {
    auto attr = BuildIntAttr(k, v);
    AppendBytesField(mm_node, 5, attr.data(), attr.size());
  }

  std::vector<uint8_t> add_node;
  if (bias_data != nullptr && bias_bytes > 0) {
    AppendStringField(add_node, 1, mm_out);
    AppendStringField(add_node, 1, b_name);
    AppendStringField(add_node, 2, logits_output_name);
    AppendStringField(add_node, 3, "node_shortlist_lm_head_bias");
    AppendStringField(add_node, 4, "Add");
  }

  const int64_t num_blocks = lm_head.hidden_size / lm_head.block_size;
  const int64_t bytes_per_block = (lm_head.block_size * lm_head.bits) / 8;
  const std::array<int64_t, 3> w_dims{active_n, num_blocks, bytes_per_block};
  const std::array<int64_t, 2> s_dims{active_n, num_blocks};
  auto w_init = BuildRawInitializerProto(
      w_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, w_dims, weight_q4_data, weight_q4_bytes);
  auto s_init = BuildRawInitializerProto(
      s_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, s_dims, scales_data, scales_bytes);

  std::vector<uint8_t> graph;
  graph.reserve(lm_head.stripped_graph_body_raw.size() + weight_q4_bytes + scales_bytes + bias_bytes + 1024u);
  graph.insert(graph.end(), lm_head.stripped_graph_body_raw.begin(), lm_head.stripped_graph_body_raw.end());
  AppendBytesField(graph, 1, mm_node.data(), mm_node.size());
  if (!add_node.empty()) {
    AppendBytesField(graph, 1, add_node.data(), add_node.size());
    const std::array<int64_t, 2> b_dims{1, active_n};
    auto b_init = BuildRawInitializerProto(
        b_name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, b_dims, bias_data, bias_bytes);
    AppendBytesField(graph, 5, b_init.data(), b_init.size());
  }
  AppendBytesField(graph, 5, w_init.data(), w_init.size());
  AppendBytesField(graph, 5, s_init.data(), s_init.size());

  bool has_hidden_state_output = false;
  for (const auto& [oname, opayload] : lm_head.original_outputs_raw) {
    if (oname == lm_head.hidden_state_name) {
      has_hidden_state_output = true;
    }
    if (oname == logits_output_name) {
      auto logits_vi = BuildFloat2DValueInfoField(12, logits_output_name, "batch_size", active_n);
      graph.insert(graph.end(), logits_vi.begin(), logits_vi.end());
    } else {
      AppendBytesField(graph, 12, opayload.data(), opayload.size());
    }
  }
  if (emit_hidden_state_output && !has_hidden_state_output) {
    auto hid_vi = BuildFloat2DValueInfoField(12, lm_head.hidden_state_name, "batch_size", lm_head.hidden_size);
    graph.insert(graph.end(), hid_vi.begin(), hid_vi.end());
  }

  std::vector<uint8_t> model;
  model.reserve(lm_head.model_other_fields_raw.size() + graph.size() + 32u);
  model.insert(model.end(), lm_head.model_other_fields_raw.begin(), lm_head.model_other_fields_raw.end());
  AppendBytesField(model, 7, graph.data(), graph.size());
  return model;
}

constexpr const char* kExtDirConfigKey = "session.model_external_initializers_file_folder_path";

fs::path ResolveDecoderExternalDataDir(const Config& config) {
  std::string configured_dir;
  for (const auto& entry : config.model.decoder.session_options.config_entries) {
    if (entry.first == kExtDirConfigKey && !entry.second.empty()) {
      configured_dir = entry.second;
    }
  }
  if (!configured_dir.empty()) {
    return config.ResolvePath(configured_dir);
  }
  const fs::path dec_path = config.ResolvePath(config.model.decoder.filename);
  const fs::path dec_dir = dec_path.parent_path();
  return dec_dir.string().empty() ? config.config_path : dec_dir;
}

void ConfigureShortlistSessionExternalData(OrtSessionOptions& opts, const Config& config) {
  if (config.memory_assets_only_) {
    if (!config.external_data_spans_.empty()) {
      std::vector<fs::path> paths;
      std::vector<char*> buffers;
      std::vector<size_t> lengths;
      paths.reserve(config.external_data_spans_.size());
      for (const auto& [name, data] : config.external_data_spans_) {
        paths.emplace_back(name);
        buffers.push_back(const_cast<char*>(reinterpret_cast<const char*>(data.data())));
        lengths.push_back(data.size());
      }
      std::vector<const ORTCHAR_T*> names;
      for (const auto& path : paths) {
        names.push_back(path.c_str());
      }
      Ort::ThrowOnError(Ort::api->AddExternalInitializersFromFilesInMemory(
          &opts, names.data(), buffers.data(), lengths.data(), names.size()));
      opts.AddConfigEntry("session.use_external_initializer_file_buffers_directly", "1");
    }
    return;
  }

  if (!opts.HasConfigEntry(kExtDirConfigKey)) {
    const fs::path ext_dir = ResolveDecoderExternalDataDir(config);
    if (!ext_dir.string().empty()) {
      opts.AddConfigEntry(kExtDirConfigKey, fs::absolute(ext_dir).string().c_str());
    }
  }
}

bool LoadInitializerBytes(
    const Config& config,
    const ParsedInitializer& init,
    size_t expected_bytes,
    uint8_t* dst) {
  if (init.data_location == 1) {  // EXTERNAL
    if (init.ext_location.empty()) return false;
    if (init.has_ext_length && init.ext_length != expected_bytes) return false;

    if (config.memory_assets_only_) {
      auto it = config.external_data_spans_.find(init.ext_location);
      if (it == config.external_data_spans_.end()) return false;
      if (init.ext_offset > it->second.size() || expected_bytes > it->second.size() - init.ext_offset) return false;
      std::memcpy(dst, it->second.data() + init.ext_offset, expected_bytes);
      return true;
    }

    if (auto it = config.external_data_spans_.find(init.ext_location);
        it != config.external_data_spans_.end()) {
      if (init.ext_offset > it->second.size() || expected_bytes > it->second.size() - init.ext_offset) return false;
      std::memcpy(dst, it->second.data() + init.ext_offset, expected_bytes);
      return true;
    }

    const fs::path loc(init.ext_location);
    const std::filesystem::path rel_path(loc.c_str());
    if (rel_path.has_root_path() ||
        std::find(rel_path.begin(), rel_path.end(), "..") != rel_path.end()) {
      return false;
    }
    const fs::path ext_dir = ResolveDecoderExternalDataDir(config);
    const fs::path ext_path = ext_dir / init.ext_location;
    std::error_code ec;
    const auto canonical_root = std::filesystem::weakly_canonical(ext_dir.c_str(), ec);
    if (ec) return false;
    const auto canonical_target = std::filesystem::weakly_canonical(ext_path.c_str(), ec);
    if (ec) return false;
    const auto relative_to_root = canonical_target.lexically_relative(canonical_root);
    if (relative_to_root.empty() || relative_to_root.has_root_path() ||
        *relative_to_root.begin() == "..") {
      return false;
    }
    if (init.ext_offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        expected_bytes > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
      return false;
    }
    std::ifstream in = ext_path.open(std::ios::binary);
    if (!in) return false;
    in.seekg(static_cast<std::streamoff>(init.ext_offset));
    if (!in) return false;
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(expected_bytes));
    return static_cast<size_t>(in.gcount()) == expected_bytes;
  }

  if (init.raw_data != nullptr) {
    if (init.raw_data_len != expected_bytes) return false;
    std::memcpy(dst, init.raw_data, expected_bytes);
    return true;
  }

  if (!init.float_data.empty() && init.data_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    if (init.float_data.size() * sizeof(float) != expected_bytes) return false;
    std::memcpy(dst, init.float_data.data(), expected_bytes);
    return true;
  }
  return false;
}

}  // namespace

MarianVocabShortlist ParseMarianVocabShortlist(std::string_view json_text, int64_t expected_vocab_size) {
  VocabShortlistRootJson root;
  VocabShortlistOuterJson outer{root};
  JSON::Parse(outer, json_text);

  if (root.version != 1) {
    throw std::runtime_error("Unsupported vocab_shortlist.json version: " + std::to_string(root.version));
  }
  if (root.encoding != kShortlistEncoding) {
    throw std::runtime_error("Unsupported vocab_shortlist.json encoding: " + root.encoding);
  }
  if (root.vocab_size != expected_vocab_size) {
    throw std::runtime_error(
        "vocab_shortlist.json vocab_size (" + std::to_string(root.vocab_size) +
        ") does not match genai_config vocab_size (" + std::to_string(expected_vocab_size) + ")");
  }

  MarianVocabShortlist shortlist;
  shortlist.vocab_size = root.vocab_size;
  shortlist.include_source_input_ids = root.include_source_input_ids;

  if (root.has_default_obj) {
    if (!root.default_obj.has_active_count || !root.default_obj.has_bitset) {
      throw std::runtime_error("vocab_shortlist.json default entry is missing active_count or bitset_b64");
    }
    shortlist.default_entry = BuildValidatedEntry(
        -1, root.default_obj.active_count, root.default_obj.bitset_b64, root.vocab_size);
  }

  for (const auto& [tag_str, raw_entry_ptr] : root.by_prefix.entries) {
    const auto& raw_entry = *raw_entry_ptr;
    if (!raw_entry.has_prefix_id || !raw_entry.has_active_count || !raw_entry.has_bitset) {
      throw std::runtime_error("vocab_shortlist.json entry '" + tag_str + "' is missing required fields");
    }
    if (raw_entry.prefix_token_id < 0 || raw_entry.prefix_token_id >= root.vocab_size) {
      throw std::runtime_error("vocab_shortlist.json entry '" + tag_str + "' has out-of-range prefix_token_id");
    }
    const auto pid = static_cast<int32_t>(raw_entry.prefix_token_id);
    shortlist.by_prefix_token.emplace(
        pid, BuildValidatedEntry(pid, raw_entry.active_count, raw_entry.bitset_b64, root.vocab_size));
    shortlist.prefix_tag_to_token_id[tag_str] = pid;
  }
  return shortlist;
}

const MarianShortlistEntry* ResolveMarianShortlistPrewarmEntry(
    const MarianVocabShortlist& shortlist,
    const std::vector<Config::NamedString>& decoder_config_entries) {
  for (auto it = decoder_config_entries.rbegin(); it != decoder_config_entries.rend(); ++it) {
    if (it->first == kMarianShortlistPrewarmPrefixConfigKey) {
      if (!it->second.empty()) {
        const auto tag_it = shortlist.prefix_tag_to_token_id.find(it->second);
        if (tag_it != shortlist.prefix_tag_to_token_id.end()) {
          const auto entry_it = shortlist.by_prefix_token.find(tag_it->second);
          if (entry_it != shortlist.by_prefix_token.end()) {
            return &entry_it->second;
          }
        }
      }
      return shortlist.default_entry.has_value() ? &*shortlist.default_entry : nullptr;
    }
  }
  if (shortlist.default_entry.has_value() && shortlist.by_prefix_token.empty()) {
    return &*shortlist.default_entry;
  }
  if (!shortlist.default_entry.has_value() && shortlist.by_prefix_token.size() == 1) {
    return &shortlist.by_prefix_token.begin()->second;
  }
  return nullptr;
}

std::optional<MarianVocabShortlist> TryLoadMarianVocabShortlist(const Config& config) {
  if (config.memory_assets_only_ || config.config_path.string().empty()) {
    return std::nullopt;
  }
  const fs::path sl_path = config.config_path / std::string(kShortlistFilename);
  if (!sl_path.exists() || sl_path.is_directory()) {
    return std::nullopt;
  }
  std::ifstream in = sl_path.open(std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open " + sl_path.string());
  }
  std::string contents((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto parsed = ParseMarianVocabShortlist(contents, config.model.vocab_size);
  if (!parsed.HasAnyShortlist()) {
    return std::nullopt;
  }
  return parsed;
}

std::optional<MarianExtractedLmHead> TryExtractMarianShortlistLmHead(
    const Config& config,
    std::span<const uint8_t> decoder_onnx_bytes) {
  if (decoder_onnx_bytes.empty()) return std::nullopt;

  MarianExtractedLmHead result;
  result.hidden_size = config.model.encoder.hidden_size;
  result.vocab_size = config.model.vocab_size;
  if (result.hidden_size <= 0 || result.vocab_size <= 0) return std::nullopt;

  // 1. Parse top-level ModelProto fields, preserving everything except GraphProto verbatim.
  struct RawSpan {
    const uint8_t* ptr;
    size_t len;
  };
  std::vector<RawSpan> model_other_fields;
  const uint8_t* graph_pay = nullptr;
  size_t graph_len = 0;

  PbCursor mcur{decoder_onnx_bytes.data(), decoder_onnx_bytes.data() + decoder_onnx_bytes.size()};
  while (!mcur.Empty()) {
    uint32_t fnum = 0, wtype = 0;
    const uint8_t *pay = nullptr, *fraw = nullptr;
    size_t pay_len = 0, fraw_len = 0;
    uint64_t vval = 0;
    if (!mcur.ReadField(fnum, wtype, pay, pay_len, vval, fraw, fraw_len)) return std::nullopt;
    if (fnum == 7 && wtype == 2) {
      graph_pay = pay;
      graph_len = pay_len;
      continue;
    }
    if (fnum == 1 && wtype == 0) {
      result.ir_version = static_cast<int64_t>(vval);
    } else if (fnum == 8 && wtype == 2) {
      PbCursor ocur{pay, pay + pay_len};
      std::string dom;
      int64_t ver = 0;
      while (!ocur.Empty()) {
        uint32_t of = 0, ow = 0;
        const uint8_t *op = nullptr, *oraw = nullptr;
        size_t opl = 0, orl = 0;
        uint64_t ov = 0;
        if (!ocur.ReadField(of, ow, op, opl, ov, oraw, orl)) return std::nullopt;
        if (of == 1 && ow == 2) dom.assign(reinterpret_cast<const char*>(op), opl);
        if (of == 2 && ow == 0) ver = static_cast<int64_t>(ov);
      }
      if (dom.empty() && ver > 0)
        result.onnx_opset = ver;
      else if (dom == "com.microsoft" && ver > 0)
        result.ms_opset = ver;
    }
    model_other_fields.push_back({fraw, fraw_len});
  }
  if (!graph_pay) return std::nullopt;

  // 2. Parse GraphProto fields.
  std::vector<ParsedNode> nodes;
  std::unordered_map<std::string, ParsedInitializer> initializers;
  std::vector<std::pair<std::string, RawSpan>> outputs;
  std::vector<std::pair<std::string, RawSpan>> value_info_fields;
  std::vector<std::pair<std::string, RawSpan>> initializer_fields;
  std::vector<RawSpan> graph_passthrough_fields;

  PbCursor gcur{graph_pay, graph_pay + graph_len};
  while (!gcur.Empty()) {
    uint32_t fnum = 0, wtype = 0;
    const uint8_t *pay = nullptr, *fraw = nullptr;
    size_t pay_len = 0, fraw_len = 0;
    uint64_t vval = 0;
    if (!gcur.ReadField(fnum, wtype, pay, pay_len, vval, fraw, fraw_len)) return std::nullopt;
    if (fnum == 1 && wtype == 2) {
      ParsedNode pn;
      if (!ParseNodeProto(pay, pay_len, fraw, fraw_len, pn)) return std::nullopt;
      nodes.push_back(std::move(pn));
    } else if (fnum == 5 && wtype == 2) {
      ParsedInitializer pi;
      if (!ParseTensorProto(pay, pay_len, fraw, fraw_len, pi)) return std::nullopt;
      std::string iname = pi.name;
      if (!iname.empty()) initializers.emplace(iname, std::move(pi));
      initializer_fields.push_back({std::move(iname), {fraw, fraw_len}});
    } else if (fnum == 12 && wtype == 2) {
      outputs.push_back({ParseValueInfoName(pay, pay_len), {pay, pay_len}});
    } else if (fnum == 13 && wtype == 2) {
      value_info_fields.push_back({ParseValueInfoName(pay, pay_len), {fraw, fraw_len}});
    } else {
      graph_passthrough_fields.push_back({fraw, fraw_len});
    }
  }

  // 3. Match the `logits` output producer: either `MatMulNBits` directly, or `Add(MatMulNBits, bias_init)`.
  const std::string& logits_name = config.model.decoder.outputs.logits;
  std::unordered_map<std::string, size_t> producer_idx;
  std::unordered_map<std::string, size_t> consumer_count;
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].outputs.size() == 1 && !nodes[i].outputs[0].empty()) {
      producer_idx[nodes[i].outputs[0]] = i;
    }
    for (const auto& inp : nodes[i].inputs) {
      if (!inp.empty()) ++consumer_count[inp];
    }
  }

  auto tail_it = producer_idx.find(logits_name);
  if (tail_it == producer_idx.end()) return std::nullopt;

  size_t mm_idx = tail_it->second;
  std::optional<size_t> add_idx;
  std::string bias_init_name;

  const ParsedNode& tail_node = nodes[tail_it->second];
  if (tail_node.op_type == "Add" && tail_node.domain.empty() && tail_node.inputs.size() == 2) {
    const bool in0_init = initializers.count(tail_node.inputs[0]) > 0;
    const bool in1_init = initializers.count(tail_node.inputs[1]) > 0;
    if (in0_init == in1_init) return std::nullopt;
    const std::string& mm_out = in1_init ? tail_node.inputs[0] : tail_node.inputs[1];
    bias_init_name = in1_init ? tail_node.inputs[1] : tail_node.inputs[0];
    if (consumer_count[mm_out] != 1) return std::nullopt;
    if (std::any_of(outputs.begin(), outputs.end(),
                    [&](const auto& out) { return out.first == mm_out; })) {
      return std::nullopt;
    }
    auto mmit = producer_idx.find(mm_out);
    if (mmit == producer_idx.end()) return std::nullopt;
    add_idx = tail_it->second;
    mm_idx = mmit->second;
  }

  const ParsedNode& mm_node = nodes[mm_idx];
  if (mm_node.op_type != "MatMulNBits" || mm_node.domain != "com.microsoft" || mm_node.inputs.size() != 3) {
    return std::nullopt;
  }
  const int64_t k_attr = mm_node.int_attrs.count("K") ? mm_node.int_attrs.at("K") : 0;
  const int64_t n_attr = mm_node.int_attrs.count("N") ? mm_node.int_attrs.at("N") : 0;
  const int64_t bits_attr = mm_node.int_attrs.count("bits") ? mm_node.int_attrs.at("bits") : 4;
  const int64_t bs_attr = mm_node.int_attrs.count("block_size") ? mm_node.int_attrs.at("block_size") : 32;
  const int64_t acc_attr = mm_node.int_attrs.count("accuracy_level") ? mm_node.int_attrs.at("accuracy_level") : 0;

  if (k_attr != result.hidden_size || n_attr != result.vocab_size || bits_attr != 4 || bs_attr != 32 ||
      (result.hidden_size % 32) != 0) {
    return std::nullopt;
  }
  result.hidden_state_name = mm_node.inputs[0];
  result.bits = bits_attr;
  result.block_size = bs_attr;
  result.accuracy_level = acc_attr;

  const auto w_it = initializers.find(mm_node.inputs[1]);
  const auto s_it = initializers.find(mm_node.inputs[2]);
  if (w_it == initializers.end() || s_it == initializers.end()) return std::nullopt;
  if (w_it->second.data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 ||
      s_it->second.data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return std::nullopt;
  }

  const size_t num_blocks = static_cast<size_t>(result.hidden_size / 32);
  const size_t w_bytes = static_cast<size_t>(result.vocab_size) * num_blocks * 16u;
  const size_t s_bytes = static_cast<size_t>(result.vocab_size) * num_blocks * sizeof(float);

  result.weight_q4.resize(w_bytes);
  result.scales.resize(static_cast<size_t>(result.vocab_size) * num_blocks);
  if (!LoadInitializerBytes(config, w_it->second, w_bytes, result.weight_q4.data()) ||
      !LoadInitializerBytes(config, s_it->second, s_bytes, reinterpret_cast<uint8_t*>(result.scales.data()))) {
    return std::nullopt;
  }

  if (!bias_init_name.empty()) {
    const auto b_it = initializers.find(bias_init_name);
    if (b_it == initializers.end() || b_it->second.data_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      return std::nullopt;
    }
    const size_t b_bytes = static_cast<size_t>(result.vocab_size) * sizeof(float);
    result.bias.resize(static_cast<size_t>(result.vocab_size));
    if (!LoadInitializerBytes(config, b_it->second, b_bytes, reinterpret_cast<uint8_t*>(result.bias.data()))) {
      return std::nullopt;
    }
  }

  // 4. Save stripped graph body + original output descriptors so `EnsureMarianShortlistEntrySession` can synthesize
  //    a single fused shortlisted decoder `OrtSession` per active target prefix on first use.
  const std::string removed_mm_out = mm_node.outputs.empty() ? std::string{} : mm_node.outputs[0];
  result.stripped_graph_body_raw.reserve(graph_len);
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (i == mm_idx || (add_idx.has_value() && i == *add_idx)) continue;
    result.stripped_graph_body_raw.insert(
        result.stripped_graph_body_raw.end(), nodes[i].raw_begin, nodes[i].raw_begin + nodes[i].raw_len);
  }
  for (const auto& [iname, ispan] : initializer_fields) {
    if ((!bias_init_name.empty() && iname == bias_init_name && consumer_count[iname] == 1) ||
        (iname == mm_node.inputs[1] && consumer_count[iname] == 1) ||
        (iname == mm_node.inputs[2] && consumer_count[iname] == 1)) {
      continue;
    }
    result.stripped_graph_body_raw.insert(result.stripped_graph_body_raw.end(), ispan.ptr, ispan.ptr + ispan.len);
  }
  for (const auto& [vname, vspan] : value_info_fields) {
    if (vname == logits_name || (!removed_mm_out.empty() && vname == removed_mm_out)) continue;
    result.stripped_graph_body_raw.insert(result.stripped_graph_body_raw.end(), vspan.ptr, vspan.ptr + vspan.len);
  }
  for (const auto& span : graph_passthrough_fields) {
    result.stripped_graph_body_raw.insert(result.stripped_graph_body_raw.end(), span.ptr, span.ptr + span.len);
  }
  bool found_logits_output = false;
  for (const auto& [oname, ospan] : outputs) {
    if (oname == logits_name) found_logits_output = true;
    result.original_outputs_raw.emplace_back(oname, std::vector<uint8_t>(ospan.ptr, ospan.ptr + ospan.len));
  }
  if (!found_logits_output) return std::nullopt;

  for (const auto& span : model_other_fields) {
    result.model_other_fields_raw.insert(result.model_other_fields_raw.end(), span.ptr, span.ptr + span.len);
  }
  return result;
}

bool DetectMarianMatMulNBitsInt8Support(OrtEnv& ort_env, const OrtSessionOptions& decoder_session_options) {
  try {
    MarianExtractedLmHead probe_head;
    probe_head.hidden_state_name = "a";
    probe_head.hidden_size = 32;
    probe_head.vocab_size = 1;
    probe_head.bits = 4;
    probe_head.block_size = 32;
    probe_head.accuracy_level = 4;
    probe_head.onnx_opset = 21;
    probe_head.ms_opset = 1;
    probe_head.ir_version = 9;

    // Model fields: ir_version=9, opset ""=21, opset "com.microsoft"=1.
    AppendVarintField(probe_head.model_other_fields_raw, 1, probe_head.ir_version);
    std::vector<uint8_t> opset_default;
    AppendStringField(opset_default, 1, "");
    AppendVarintField(opset_default, 2, probe_head.onnx_opset);
    AppendBytesField(probe_head.model_other_fields_raw, 8, opset_default.data(), opset_default.size());
    std::vector<uint8_t> opset_ms;
    AppendStringField(opset_ms, 1, "com.microsoft");
    AppendVarintField(opset_ms, 2, probe_head.ms_opset);
    AppendBytesField(probe_head.model_other_fields_raw, 8, opset_ms.data(), opset_ms.size());

    // Graph input "a": float[1, 32].
    auto input_vi = BuildFloat2DValueInfoField(11, "a", "batch", 32);
    probe_head.stripped_graph_body_raw.insert(
        probe_head.stripped_graph_body_raw.end(), input_vi.begin(), input_vi.end());
    probe_head.original_outputs_raw.emplace_back("y", std::vector<uint8_t>{});

    // W = [0, +1, 0, ..., 0] (packed nibbles: w0=0 -> 8, w1=+1 -> 9 => 0x98, rest 0x88), scale = 1.0f.
    std::vector<uint8_t> w_q4(16, 0x88);
    w_q4[0] = 0x98;
    const float scale = 1.0f;

    auto proto_bytes = BuildFusedShortlistedDecoderModelProto(
        probe_head,
        "y",
        /*emit_hidden_state_output=*/false,
        /*active_n=*/1,
        w_q4.data(),
        w_q4.size(),
        &scale,
        sizeof(scale),
        nullptr,
        0);

    auto opts = decoder_session_options.Clone();
    opts->SetIntraOpNumThreads(1);
    auto sess = OrtSession::Create(ort_env, proto_bytes.data(), proto_bytes.size(), opts.get());

    // A = [127.0, 0.4, 0, ..., 0]: INT8 quantizes 0.4 -> 0 (output 0.0), FP32 computes 0.4.
    std::array<float, 32> a_data{};
    a_data[0] = 127.0f;
    a_data[1] = 0.4f;
    float y_data = 0.0f;
    std::array<int64_t, 2> a_shape{1, 32};
    std::array<int64_t, 2> y_shape{1, 1};
    auto mem_info = OrtMemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    auto a_val = OrtValue::CreateTensor<float>(*mem_info, a_data, a_shape);
    auto y_val = OrtValue::CreateTensor<float>(*mem_info, std::span<float>(&y_data, 1), y_shape);
    const char* in_names[] = {"a"};
    const char* out_names[] = {"y"};
    OrtValue* in_vals[] = {a_val.get()};
    OrtValue* out_vals[] = {y_val.get()};
    sess->Run(nullptr, in_names, in_vals, 1, out_names, out_vals, 1);
    return std::fabs(y_data) < 0.2f;
  } catch (...) {
    return false;
  }
}

OrtSession& EnsureMarianShortlistEntrySession(
    const MarianShortlistEntry& entry,
    const MarianExtractedLmHead& lm_head,
    const Config& config,
    OrtEnv& ort_env,
    const OrtSessionOptions& decoder_session_options) {
  auto& rt = *entry.runtime;
  std::lock_guard<std::mutex> lock(rt.session_mutex);
  if (rt.full_shortlisted_decoder_session) {
    return *rt.full_shortlisted_decoder_session;
  }

  const size_t active_n = entry.sorted_token_ids.size();
  const size_t num_blocks = lm_head.NumBlocks();
  const size_t row_q4_bytes = lm_head.Q4RowBytes();

  std::vector<uint8_t> weight_q4_slice(active_n * row_q4_bytes);
  std::vector<float> scales_slice(active_n * num_blocks);
  if (!lm_head.bias.empty() && rt.bias_slice.empty()) {
    rt.bias_slice.resize(active_n);
    for (size_t j = 0; j < active_n; ++j) {
      rt.bias_slice[j] = lm_head.bias[static_cast<size_t>(entry.sorted_token_ids[j])];
    }
  }

  for (size_t j = 0; j < active_n; ++j) {
    const auto tid = static_cast<size_t>(entry.sorted_token_ids[j]);
    std::memcpy(weight_q4_slice.data() + j * row_q4_bytes,
                lm_head.weight_q4.data() + tid * row_q4_bytes,
                row_q4_bytes);
    std::memcpy(scales_slice.data() + j * num_blocks,
                lm_head.scales.data() + tid * num_blocks,
                num_blocks * sizeof(float));
  }

  // Always expose `lm_head.hidden_state_name` as an available GraphProto output so one pre-warmed
  // OrtSession serves both standard requests (`output_names_ = {logits, rnn_states}`) and source-copy
  // requests (`output_names_ = {logits, rnn_states, hidden_state_name}`) without building a second session.
  auto proto_bytes = BuildFusedShortlistedDecoderModelProto(
      lm_head,
      config.model.decoder.outputs.logits,
      /*emit_hidden_state_output=*/true,
      static_cast<int64_t>(active_n),
      weight_q4_slice.data(),
      weight_q4_slice.size(),
      scales_slice.data(),
      scales_slice.size() * sizeof(float),
      rt.bias_slice.empty() ? nullptr : rt.bias_slice.data(),
      rt.bias_slice.size() * sizeof(float));

  auto opts = decoder_session_options.Clone();
  ConfigureShortlistSessionExternalData(*opts, config);

  rt.full_shortlisted_decoder_session =
      OrtSession::Create(ort_env, proto_bytes.data(), proto_bytes.size(), opts.get());
  return *rt.full_shortlisted_decoder_session;
}

std::unique_ptr<OrtSession> CreateMarianFullDecoderSessionFromLmHead(
    const MarianExtractedLmHead& lm_head,
    const Config& config,
    OrtEnv& ort_env,
    const OrtSessionOptions& decoder_session_options) {
  auto proto_bytes = BuildFusedShortlistedDecoderModelProto(
      lm_head,
      config.model.decoder.outputs.logits,
      /*emit_hidden_state_output=*/false,
      lm_head.vocab_size,
      lm_head.weight_q4.data(),
      lm_head.weight_q4.size(),
      lm_head.scales.data(),
      lm_head.scales.size() * sizeof(float),
      lm_head.bias.empty() ? nullptr : lm_head.bias.data(),
      lm_head.bias.size() * sizeof(float));

  auto opts = decoder_session_options.Clone();
  ConfigureShortlistSessionExternalData(*opts, config);
  return OrtSession::Create(ort_env, proto_bytes.data(), proto_bytes.size(), opts.get());
}

void EvaluateMarianExtraShortlistRowsCpu(
    const float* hidden_states,
    size_t batch_size,
    const MarianExtractedLmHead& lm_head,
    std::span<const int32_t> extra_token_ids,
    float* logits_out,
    std::optional<bool> use_int8_activations) {
  if (extra_token_ids.empty() || batch_size == 0) return;

  const size_t hidden = static_cast<size_t>(lm_head.hidden_size);
  const size_t vocab = static_cast<size_t>(lm_head.vocab_size);
  const size_t num_blocks = lm_head.NumBlocks();
  const size_t row_q4_bytes = lm_head.Q4RowBytes();
  const bool use_int8_act = use_int8_activations.value_or(lm_head.accuracy_level >= 4);

  std::vector<int8_t> q_a;
  std::vector<float> scale_a;
  if (use_int8_act) {
    q_a.resize(batch_size * hidden);
    scale_a.resize(batch_size * num_blocks);
    for (size_t b = 0; b < batch_size; ++b) {
      const float* row_a = hidden_states + b * hidden;
      int8_t* row_q = q_a.data() + b * hidden;
      for (size_t blk = 0; blk < num_blocks; ++blk) {
        const float* blk_a = row_a + blk * 32u;
        float amax = 0.0f;
        for (size_t i = 0; i < 32u; ++i) {
          amax = std::max(amax, std::fabs(blk_a[i]));
        }
        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        scale_a[b * num_blocks + blk] = sc;
        int8_t* blk_q = row_q + blk * 32u;
        for (size_t i = 0; i < 32u; ++i) {
          const int q = static_cast<int>(std::nearbyint(blk_a[i] * inv));
          blk_q[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
      }
    }
  }

  for (int32_t tid_i32 : extra_token_ids) {
    if (tid_i32 < 0 || static_cast<size_t>(tid_i32) >= vocab) continue;
    const size_t tid = static_cast<size_t>(tid_i32);
    const uint8_t* w_row = lm_head.weight_q4.data() + tid * row_q4_bytes;
    const float* s_row = lm_head.scales.data() + tid * num_blocks;
    const float bias_val = lm_head.bias.empty() ? 0.0f : lm_head.bias[tid];

    for (size_t b = 0; b < batch_size; ++b) {
      float acc = 0.0f;
      if (use_int8_act) {
        const int8_t* row_q = q_a.data() + b * hidden;
        const float* row_sa = scale_a.data() + b * num_blocks;
        for (size_t blk = 0; blk < num_blocks; ++blk) {
          const uint8_t* wb = w_row + blk * 16u;
          const int8_t* aq = row_q + blk * 32u;
          int32_t isum = 0;
          for (size_t byte_i = 0; byte_i < 16u; ++byte_i) {
            const uint8_t packed = wb[byte_i];
            const int32_t w0 = static_cast<int32_t>(packed & 0x0Fu) - 8;
            const int32_t w1 = static_cast<int32_t>(packed >> 4) - 8;
            isum += static_cast<int32_t>(aq[2u * byte_i]) * w0 +
                    static_cast<int32_t>(aq[2u * byte_i + 1u]) * w1;
          }
          acc += static_cast<float>(isum) * (row_sa[blk] * s_row[blk]);
        }
      } else {
        const float* row_a = hidden_states + b * hidden;
        for (size_t blk = 0; blk < num_blocks; ++blk) {
          const uint8_t* wb = w_row + blk * 16u;
          const float* af = row_a + blk * 32u;
          float bsum = 0.0f;
          for (size_t byte_i = 0; byte_i < 16u; ++byte_i) {
            const uint8_t packed = wb[byte_i];
            const float w0 = static_cast<float>(static_cast<int>(packed & 0x0Fu) - 8);
            const float w1 = static_cast<float>(static_cast<int>(packed >> 4) - 8);
            bsum += af[2u * byte_i] * w0 + af[2u * byte_i + 1u] * w1;
          }
          acc += bsum * s_row[blk];
        }
      }
      logits_out[b * vocab + tid] = acc + bias_val;
    }
  }
}

}  // namespace Generators
