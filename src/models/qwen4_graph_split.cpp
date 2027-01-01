// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "qwen4_graph_split.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace Generators {

namespace {

size_t OnnxElemTypeBytes(int32_t elem_type) noexcept {
  switch (elem_type) {
    case 1:   // FLOAT
    case 6:   // INT32
    case 12:  // UINT32
      return 4;
    case 7:   // INT64
    case 11:  // DOUBLE
    case 13:  // UINT64
      return 8;
    case 10:  // FLOAT16
    case 16:  // BFLOAT16
    case 4:   // UINT16
    case 5:   // INT16
      return 2;
    case 2:   // UINT8
    case 3:   // INT8
    case 9:   // BOOL
    case 17:  // FLOAT8E4M3FN
    case 19:  // FLOAT8E5M2
      return 1;
    default:
      return 2;
  }
}

struct WireField {
  uint32_t number{};
  uint32_t wire_type{};
  uint64_t varint_val{};
  const uint8_t* raw_begin{};  // start of tag
  const uint8_t* raw_end{};    // end of field
  const uint8_t* payload{};    // start of length-delimited payload
  size_t payload_size{};
};

class WireReader {
 public:
  WireReader(const uint8_t* begin, const uint8_t* end) noexcept : p_(begin), end_(end) {}
  explicit WireReader(std::span<const std::byte> bytes) noexcept
      : p_(reinterpret_cast<const uint8_t*>(bytes.data())),
        end_(reinterpret_cast<const uint8_t*>(bytes.data()) + bytes.size()) {}

  bool Next(WireField& out) {
    if (p_ >= end_) return false;
    out.raw_begin = p_;
    uint64_t tag = 0;
    if (!ReadVarint(tag) || tag == 0) {
      throw std::runtime_error("qwen4_graph_split: malformed protobuf tag");
    }
    out.number = static_cast<uint32_t>(tag >> 3);
    out.wire_type = static_cast<uint32_t>(tag & 0x7u);
    out.varint_val = 0;
    out.payload = nullptr;
    out.payload_size = 0;
    switch (out.wire_type) {
      case 0:  // varint
        if (!ReadVarint(out.varint_val)) {
          throw std::runtime_error("qwen4_graph_split: truncated protobuf varint");
        }
        break;
      case 1:  // 64-bit
        if (static_cast<size_t>(end_ - p_) < 8) {
          throw std::runtime_error("qwen4_graph_split: truncated 64-bit protobuf field");
        }
        p_ += 8;
        break;
      case 2: {  // length-delimited
        uint64_t len = 0;
        if (!ReadVarint(len) || len > static_cast<uint64_t>(end_ - p_)) {
          throw std::runtime_error("qwen4_graph_split: truncated length-delimited protobuf field");
        }
        out.payload = p_;
        out.payload_size = static_cast<size_t>(len);
        p_ += out.payload_size;
        break;
      }
      case 5:  // 32-bit
        if (static_cast<size_t>(end_ - p_) < 4) {
          throw std::runtime_error("qwen4_graph_split: truncated 32-bit protobuf field");
        }
        p_ += 4;
        break;
      default:
        throw std::runtime_error("qwen4_graph_split: unsupported protobuf wire type " +
                                 std::to_string(out.wire_type));
    }
    out.raw_end = p_;
    return true;
  }

  bool ReadVarint(uint64_t& val) noexcept {
    val = 0;
    int shift = 0;
    while (p_ < end_ && shift < 64) {
      const uint8_t b = *p_++;
      if (shift == 63 && b > 1) return false;
      val |= static_cast<uint64_t>(b & 0x7Fu) << shift;
      if ((b & 0x80u) == 0) return true;
      shift += 7;
    }
    return false;
  }

  bool Empty() const noexcept { return p_ >= end_; }

 private:
  const uint8_t* p_{};
  const uint8_t* end_{};
};

class WireWriter {
 public:
  void WriteVarint(uint64_t val) {
    while (val >= 0x80u) {
      buf_.push_back(static_cast<std::byte>((val & 0x7Fu) | 0x80u));
      val >>= 7;
    }
    buf_.push_back(static_cast<std::byte>(val));
  }

  void WriteTag(uint32_t field_number, uint32_t wire_type) {
    WriteVarint((static_cast<uint64_t>(field_number) << 3) | wire_type);
  }

  void WriteVarintField(uint32_t field_number, uint64_t val) {
    WriteTag(field_number, 0);
    WriteVarint(val);
  }

  void WriteLengthDelimited(uint32_t field_number, const void* data, size_t size) {
    WriteTag(field_number, 2);
    WriteVarint(size);
    const auto* b = static_cast<const std::byte*>(data);
    buf_.insert(buf_.end(), b, b + size);
  }

  void WriteString(uint32_t field_number, std::string_view s) {
    WriteLengthDelimited(field_number, s.data(), s.size());
  }

  void WriteRawBytes(const uint8_t* begin, const uint8_t* end) {
    const auto* b0 = reinterpret_cast<const std::byte*>(begin);
    const auto* b1 = reinterpret_cast<const std::byte*>(end);
    buf_.insert(buf_.end(), b0, b1);
  }

  const std::vector<std::byte>& Bytes() const noexcept { return buf_; }
  std::vector<std::byte> Take() noexcept { return std::move(buf_); }

 private:
  std::vector<std::byte> buf_;
};

std::string FieldAsString(const WireField& f) {
  return std::string(reinterpret_cast<const char*>(f.payload), f.payload_size);
}

// Synthesizes a serialized onnx::ValueInfoProto for a tensor of `elem_type` and shape either
// `["batch", "sequence_length", last_dim]` (`sequence_scaled == true`) or `[last_dim]` (`false`).
std::vector<std::byte> MakeBridgeValueInfoProto(const Qwen4BridgeTensorSpec& spec) {
  auto make_dim_param = [](std::string_view param) {
    WireWriter dw;
    dw.WriteString(2, param);  // TensorShapeProto.Dimension.dim_param = 2
    return dw.Take();
  };
  auto make_dim_val = [](int64_t v) {
    WireWriter dw;
    dw.WriteVarintField(1, static_cast<uint64_t>(v));  // TensorShapeProto.Dimension.dim_value = 1
    return dw.Take();
  };

  WireWriter shape_w;
  if (spec.sequence_scaled) {
    const auto d0 = make_dim_param("batch");
    const auto d1 = make_dim_param("sequence_length");
    const auto d2 = make_dim_val(spec.last_dim);
    shape_w.WriteLengthDelimited(1, d0.data(), d0.size());
    shape_w.WriteLengthDelimited(1, d1.data(), d1.size());
    shape_w.WriteLengthDelimited(1, d2.data(), d2.size());
  } else {
    const auto d0 = make_dim_val(spec.last_dim);
    shape_w.WriteLengthDelimited(1, d0.data(), d0.size());
  }
  const auto shape_bytes = shape_w.Take();

  WireWriter tensor_type_w;
  tensor_type_w.WriteVarintField(1, static_cast<uint64_t>(spec.elem_type));       // elem_type = 1
  tensor_type_w.WriteLengthDelimited(2, shape_bytes.data(), shape_bytes.size());  // shape = 2
  const auto tensor_type_bytes = tensor_type_w.Take();

  WireWriter type_w;
  type_w.WriteLengthDelimited(1, tensor_type_bytes.data(), tensor_type_bytes.size());  // tensor_type = 1
  const auto type_bytes = type_w.Take();

  WireWriter vi_w;
  vi_w.WriteString(1, spec.name);                                      // ValueInfoProto.name = 1
  vi_w.WriteLengthDelimited(2, type_bytes.data(), type_bytes.size());  // ValueInfoProto.type = 2
  return vi_w.Take();
}

struct ParsedNode {
  const uint8_t* raw_begin{};
  const uint8_t* raw_end{};
  std::string name;
  std::string op_type;
  std::string domain;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
};

struct ParsedValueInfo {
  const uint8_t* raw_begin{};
  const uint8_t* raw_end{};
  std::string name;
  int32_t elem_type{0};
  std::vector<int64_t> dims;  // <= 0 for symbolic
};

struct ParsedInitializer {
  const uint8_t* raw_begin{};
  const uint8_t* raw_end{};
  std::string name;
  int32_t elem_type{0};
  std::vector<int64_t> dims;
  uint64_t raw_bytes{0};
  uint64_t ext_bytes{0};
  bool is_external{false};
};

ParsedNode ParseNodeProto(const WireField& nf) {
  ParsedNode node;
  node.raw_begin = nf.raw_begin;
  node.raw_end = nf.raw_end;
  WireReader r(nf.payload, nf.payload + nf.payload_size);
  WireField f;
  while (r.Next(f)) {
    if (f.wire_type != 2) continue;
    if (f.number == 1)
      node.inputs.push_back(FieldAsString(f));
    else if (f.number == 2)
      node.outputs.push_back(FieldAsString(f));
    else if (f.number == 3)
      node.name = FieldAsString(f);
    else if (f.number == 4)
      node.op_type = FieldAsString(f);
    else if (f.number == 7)
      node.domain = FieldAsString(f);
  }
  return node;
}

ParsedValueInfo ParseValueInfoProto(const WireField& vf) {
  ParsedValueInfo vi;
  vi.raw_begin = vf.raw_begin;
  vi.raw_end = vf.raw_end;
  WireReader r(vf.payload, vf.payload + vf.payload_size);
  WireField f;
  while (r.Next(f)) {
    if (f.number == 1 && f.wire_type == 2) {
      vi.name = FieldAsString(f);
    } else if (f.number == 2 && f.wire_type == 2) {
      WireReader tr(f.payload, f.payload + f.payload_size);
      WireField tf;
      while (tr.Next(tf)) {
        if (tf.number == 1 && tf.wire_type == 2) {
          WireReader ttr(tf.payload, tf.payload + tf.payload_size);
          WireField ttf;
          while (ttr.Next(ttf)) {
            if (ttf.number == 1 && ttf.wire_type == 0) {
              vi.elem_type = static_cast<int32_t>(ttf.varint_val);
            } else if (ttf.number == 2 && ttf.wire_type == 2) {
              WireReader sr(ttf.payload, ttf.payload + ttf.payload_size);
              WireField sf;
              while (sr.Next(sf)) {
                if (sf.number == 1 && sf.wire_type == 2) {
                  int64_t dv = -1;
                  WireReader dr(sf.payload, sf.payload + sf.payload_size);
                  WireField df;
                  while (dr.Next(df)) {
                    if (df.number == 1 && df.wire_type == 0) {
                      dv = static_cast<int64_t>(df.varint_val);
                    }
                  }
                  vi.dims.push_back(dv);
                }
              }
            }
          }
        }
      }
    }
  }
  return vi;
}

ParsedInitializer ParseInitializerProto(const WireField& tf) {
  ParsedInitializer init;
  init.raw_begin = tf.raw_begin;
  init.raw_end = tf.raw_end;
  WireReader r(tf.payload, tf.payload + tf.payload_size);
  WireField f;
  while (r.Next(f)) {
    if (f.number == 1) {
      if (f.wire_type == 0) {
        init.dims.push_back(static_cast<int64_t>(f.varint_val));
      } else if (f.wire_type == 2) {
        WireReader pr(f.payload, f.payload + f.payload_size);
        uint64_t v = 0;
        while (!pr.Empty() && pr.ReadVarint(v)) {
          init.dims.push_back(static_cast<int64_t>(v));
        }
      }
    } else if (f.number == 2 && f.wire_type == 0) {
      init.elem_type = static_cast<int32_t>(f.varint_val);
    } else if (f.number == 8 && f.wire_type == 2) {
      init.name = FieldAsString(f);
    } else if (f.number == 9 && f.wire_type == 2) {
      init.raw_bytes = f.payload_size;
    } else if (f.number == 14 && f.wire_type == 0) {
      init.is_external = (f.varint_val == 1);
    } else if (f.number == 13 && f.wire_type == 2) {
      std::string k, v;
      WireReader er(f.payload, f.payload + f.payload_size);
      WireField ef;
      while (er.Next(ef)) {
        if (ef.number == 1 && ef.wire_type == 2) k = FieldAsString(ef);
        if (ef.number == 2 && ef.wire_type == 2) v = FieldAsString(ef);
      }
      if (k == "length" && !v.empty()) {
        try {
          init.ext_bytes = std::stoull(v);
        } catch (...) {
        }
      }
    }
  }
  return init;
}

uint64_t EstimateInitializerBytes(const ParsedInitializer& init,
                                  const std::unordered_map<std::string, uint64_t>* external_tensor_bytes) noexcept {
  if (external_tensor_bytes) {
    auto it = external_tensor_bytes->find(init.name);
    if (it != external_tensor_bytes->end() && it->second > 0) return it->second;
  }
  if (init.ext_bytes > 0) return init.ext_bytes;
  if (init.raw_bytes > 0) return init.raw_bytes;
  uint64_t elems = 1;
  for (int64_t d : init.dims) {
    if (d <= 0) return 0;
    elems *= static_cast<uint64_t>(d);
  }
  return elems * OnnxElemTypeBytes(init.elem_type);
}

std::optional<int> ExtractLayerIndexFromText(std::string_view text) noexcept {
  for (std::string_view prefix : {"layers.", "layer.", "blocks.", "past_key_values.", "present.", "state_update."}) {
    size_t pos = text.find(prefix);
    while (pos != std::string_view::npos) {
      const size_t start = pos + prefix.size();
      if (start < text.size() && std::isdigit(static_cast<unsigned char>(text[start]))) {
        uint64_t val = 0;
        size_t i = start;
        while (i < text.size() && std::isdigit(static_cast<unsigned char>(text[i]))) {
          val = val * 10 + static_cast<uint64_t>(text[i] - '0');
          if (val > 10000) break;
          ++i;
        }
        if (val <= 10000 && (i == text.size() || !std::isalnum(static_cast<unsigned char>(text[i])))) {
          return static_cast<int>(val);
        }
      }
      pos = text.find(prefix, start);
    }
  }
  return std::nullopt;
}

bool NodeMentionsLayer(const ParsedNode& node, int layer) {
  const std::string p1 = "layers." + std::to_string(layer) + "/";
  const std::string p2 = "layers." + std::to_string(layer) + ".";
  if (node.name.find(p1) != std::string::npos || node.name.find(p2) != std::string::npos) return true;
  for (const auto& s : node.inputs) {
    if (s.find(p1) != std::string::npos || s.find(p2) != std::string::npos) return true;
  }
  for (const auto& s : node.outputs) {
    if (s.find(p1) != std::string::npos || s.find(p2) != std::string::npos) return true;
  }
  return false;
}

std::vector<std::byte> ReadBinaryFileBytes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("qwen4_graph_split: failed to open ONNX file: " + path.string());
  const auto sz = f.tellg();
  if (sz <= 0) throw std::runtime_error("qwen4_graph_split: empty ONNX file: " + path.string());
  std::vector<std::byte> buf(static_cast<size_t>(sz));
  f.seekg(0, std::ios::beg);
  if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("qwen4_graph_split: failed to read ONNX file: " + path.string());
  }
  return buf;
}

std::vector<std::pair<int32_t, int32_t>> LoadStrpRankedPairs(const std::filesystem::path& path) {
  std::vector<std::pair<int32_t, int32_t>> pairs;
  if (path.empty()) return pairs;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) return pairs;
  const uint64_t fsz = std::filesystem::file_size(path, ec);
  if (ec) return pairs;
  std::ifstream pf(path, std::ios::binary);
  uint32_t hdr[6]{};
  if (!pf || !pf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) return pairs;
  const uint32_t magic = hdr[0], ver = hdr[1], n_layers = hdr[2], n_exp = hdr[3], n_ranked = hdr[5];
  if (magic != 0x50525453u || ver != 1u || n_layers == 0 || n_exp == 0 ||
      static_cast<uint64_t>(n_ranked) > static_cast<uint64_t>(n_layers) * n_exp) {
    return pairs;
  }
  // The file must hold n_ranked entries of at least 4 bytes each before anything is allocated from the header.
  if (fsz < sizeof(hdr) + static_cast<uint64_t>(n_ranked) * 4ULL) return pairs;
  const bool has_8b = fsz >= sizeof(hdr) + static_cast<uint64_t>(n_ranked) * 8ULL;
  const size_t stride = has_8b ? 4 : 2;
  std::vector<uint16_t> raw(static_cast<size_t>(n_ranked) * stride);
  if (!pf.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * sizeof(uint16_t)))) {
    return pairs;
  }
  pairs.reserve(n_ranked);
  for (uint32_t i = 0; i < n_ranked; ++i) {
    const int32_t l = static_cast<int32_t>(raw[stride * i]);
    const int32_t e = static_cast<int32_t>(raw[stride * i + 1]);
    if (l >= 0 && static_cast<uint32_t>(l) < n_layers && e >= 0 && static_cast<uint32_t>(e) < n_exp) {
      pairs.emplace_back(l, e);
    }
  }
  return pairs;
}

std::string TrimAscii(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  std::string out(s.substr(b, e - b));
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

}  // namespace

size_t Qwen4BridgeTensorSpec::ElementBytes() const noexcept {
  return OnnxElemTypeBytes(elem_type);
}

std::vector<int64_t> Qwen4BridgeTensorSpec::ShapeFor(int batch, int64_t seq_len) const {
  if (sequence_scaled) {
    return {static_cast<int64_t>(batch), seq_len, last_dim};
  }
  return {last_dim};
}

size_t Qwen4BridgeTensorSpec::BytesFor(int batch, int64_t seq_len) const noexcept {
  const size_t elems = sequence_scaled
                           ? (static_cast<size_t>(batch) * static_cast<size_t>(seq_len) * static_cast<size_t>(last_dim))
                           : static_cast<size_t>(last_dim);
  return elems * ElementBytes();
}

std::optional<std::pair<int, int>> ResolveQwen4PipelineDevices(
    const std::string& spec,
    const std::vector<Qwen4GpuDeviceSpec>& visible_devices) {
  const std::string s = TrimAscii(spec);
  if (s.empty() || s == "off" || s == "none" || s == "single") return std::nullopt;
  if (s == "auto") {
    std::vector<const Qwen4GpuDeviceSpec*> eligible;
    for (const auto& d : visible_devices) {
      if (d.compute_major >= 8 && d.total_vram_bytes >= (6ULL << 30)) {
        eligible.push_back(&d);
      }
    }
    if (eligible.size() < 2) return std::nullopt;
    std::sort(eligible.begin(), eligible.end(), [](const Qwen4GpuDeviceSpec* a, const Qwen4GpuDeviceSpec* b) {
      if (a->total_vram_bytes != b->total_vram_bytes) return a->total_vram_bytes > b->total_vram_bytes;
      const double sa = static_cast<double>(a->sm_count) * static_cast<double>(a->clock_khz);
      const double sb = static_cast<double>(b->sm_count) * static_cast<double>(b->clock_khz);
      if (sa != sb) return sa > sb;
      return a->device_id < b->device_id;
    });
    // Place Stage 1 (upper layers + lm_head + SpeculativePrefixCommit + dflash2) on the larger/faster GPU,
    // and Stage 0 (lower layers) on the secondary GPU.
    return std::make_pair(eligible[1]->device_id, eligible[0]->device_id);
  }
  const size_t comma = s.find(',');
  if (comma == std::string::npos) {
    throw std::invalid_argument("qwen4_graph: invalid pipeline_devices '" + spec +
                                "'; expected 'd0,d1', 'auto' or 'off'");
  }
  if (s.find(',', comma + 1) != std::string::npos) {
    throw std::invalid_argument("qwen4_graph: pipeline_devices supports exactly two GPUs ('d0,d1' or 'auto'), got '" +
                                spec + "'");
  }
  int d0 = -1, d1 = -1;
  try {
    size_t c0 = 0, c1 = 0;
    const std::string p0 = TrimAscii(std::string_view(s).substr(0, comma));
    const std::string p1 = TrimAscii(std::string_view(s).substr(comma + 1));
    d0 = std::stoi(p0, &c0);
    d1 = std::stoi(p1, &c1);
    if (c0 != p0.size() || c1 != p1.size()) throw std::invalid_argument("bad int");
  } catch (...) {
    throw std::invalid_argument("qwen4_graph: invalid pipeline_devices '" + spec + "'; expected 'd0,d1' or 'auto'");
  }
  if (d0 < 0 || d1 < 0 || d0 == d1) {
    throw std::invalid_argument("qwen4_graph: pipeline_devices must name two distinct non-negative GPU ids, got '" +
                                spec + "'");
  }
  if (!visible_devices.empty()) {
    auto has_dev = [&](int id) {
      return std::any_of(visible_devices.begin(), visible_devices.end(),
                         [id](const Qwen4GpuDeviceSpec& d) { return d.device_id == id; });
    };
    if (!has_dev(d0) || !has_dev(d1)) {
      throw std::runtime_error("qwen4_graph: pipeline_devices '" + spec + "' references unavailable CUDA device");
    }
  }
  return std::make_pair(d0, d1);
}

std::vector<int> ResolveQwen4ParallelDevices(
    const std::string& spec,
    const std::vector<Qwen4GpuDeviceSpec>& visible_devices) {
  std::string s = TrimAscii(spec);
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s.empty() || s == "off" || s == "none" || s == "single") return {};
  if (s == "auto") {
    std::vector<const Qwen4GpuDeviceSpec*> eligible;
    for (const auto& d : visible_devices) {
      if (d.compute_major >= 8 && d.total_vram_bytes >= (6ULL << 30)) {
        eligible.push_back(&d);
      }
    }
    if (eligible.size() < 2) return {};
    std::sort(eligible.begin(), eligible.end(), [](const Qwen4GpuDeviceSpec* a, const Qwen4GpuDeviceSpec* b) {
      if (a->total_vram_bytes != b->total_vram_bytes) return a->total_vram_bytes > b->total_vram_bytes;
      const double sa = static_cast<double>(a->sm_count) * static_cast<double>(a->clock_khz);
      const double sb = static_cast<double>(b->sm_count) * static_cast<double>(b->clock_khz);
      if (sa != sb) return sa > sb;
      return a->device_id < b->device_id;
    });
    if (eligible.size() > kQwen4MaxParallelDevices) {
      eligible.resize(kQwen4MaxParallelDevices);
    }
    std::vector<int> resolved;
    resolved.reserve(eligible.size());
    for (const auto* g : eligible) resolved.push_back(g->device_id);
    return resolved;
  }

  std::vector<int> resolved;
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t comma = s.find(',', pos);
    const std::string tok = TrimAscii(std::string_view(s).substr(pos, comma - pos));
    if (tok.empty()) {
      throw std::invalid_argument(
          "qwen4_graph: invalid parallel_devices '" + spec + "'; expected 'd0,d1[,...]' (2..8 GPUs) or 'auto'");
    }
    int dev_id = -1;
    try {
      size_t consumed = 0;
      dev_id = std::stoi(tok, &consumed);
      if (consumed != tok.size()) throw std::invalid_argument("bad int");
    } catch (...) {
      throw std::invalid_argument(
          "qwen4_graph: invalid parallel_devices '" + spec + "'; expected 'd0,d1[,...]' (2..8 GPUs) or 'auto'");
    }
    if (dev_id < 0) {
      throw std::invalid_argument(
          "qwen4_graph: parallel_devices GPU ordinals must be non-negative, got '" + spec + "'");
    }
    if (std::find(resolved.begin(), resolved.end(), dev_id) != resolved.end()) {
      throw std::invalid_argument(
          "qwen4_graph: parallel_devices must name distinct GPU ids, got '" + spec + "'");
    }
    resolved.push_back(dev_id);
    if (resolved.size() > kQwen4MaxParallelDevices) {
      throw std::invalid_argument(
          "qwen4_graph: parallel_devices supports at most " + std::to_string(kQwen4MaxParallelDevices) +
          " GPUs, got '" + spec + "'");
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
    if (pos == s.size()) {
      throw std::invalid_argument("qwen4_graph: trailing comma in parallel_devices '" + spec + "'");
    }
  }
  if (resolved.size() < 2) {
    throw std::invalid_argument(
        "qwen4_graph: parallel_devices requires at least two GPUs ('d0,d1[,...]' or 'auto'), got '" + spec + "'");
  }
  if (!visible_devices.empty()) {
    auto has_dev = [&](int id) {
      return std::any_of(visible_devices.begin(), visible_devices.end(),
                         [id](const Qwen4GpuDeviceSpec& d) { return d.device_id == id; });
    };
    for (int d : resolved) {
      if (!has_dev(d)) {
        throw std::runtime_error("qwen4_graph: parallel_devices '" + spec + "' references unavailable CUDA device " +
                                 std::to_string(d));
      }
    }
  }
  return resolved;
}

Qwen4MultiGpuLayout StoreResolvedQwen4MultiGpuLayout(const std::string& pipeline_spec, const std::string& parallel_spec,
                                                     const std::vector<Qwen4GpuDeviceSpec>& visible_devices,
                                                     std::string& pipeline_devices, std::string& parallel_devices) {
  Qwen4MultiGpuLayout layout;
  layout.pipeline = ResolveQwen4PipelineDevices(pipeline_spec, visible_devices);
  layout.parallel = ResolveQwen4ParallelDevices(parallel_spec, visible_devices);
  if (layout.pipeline && !layout.parallel.empty()) {
    throw std::invalid_argument(
        "qwen4_graph: cannot enable both pipeline_devices and parallel_devices simultaneously");
  }
  pipeline_devices.clear();
  if (layout.pipeline) {
    pipeline_devices = std::to_string(layout.pipeline->first) + "," + std::to_string(layout.pipeline->second);
  }
  parallel_devices.clear();
  for (size_t i = 0; i < layout.parallel.size(); ++i) {
    if (i > 0) parallel_devices += ",";
    parallel_devices += std::to_string(layout.parallel[i]);
  }
  return layout;
}

Qwen4MultiGpuLayout ReadResolvedQwen4MultiGpuLayout(const std::string& pipeline_devices,
                                                    const std::string& parallel_devices) {
  // No visible devices: an explicit list is taken as is, and an unresolved "auto" stays inactive.
  return Qwen4MultiGpuLayout{ResolveQwen4PipelineDevices(pipeline_devices, {}),
                             ResolveQwen4ParallelDevices(parallel_devices, {})};
}

int ParseQwen4SplitLayerOverride(std::string_view raw) {
  const std::string s = TrimAscii(raw);
  if (s.empty() || s == "0" || s == "auto") return 0;
  int value = -1;
  try {
    size_t consumed = 0;
    value = std::stoi(s, &consumed);
    if (consumed != s.size()) throw std::invalid_argument("trailing characters");
  } catch (...) {
    throw std::invalid_argument("qwen4_graph: invalid split_layer override '" + std::string(raw) +
                                "'; expected 'auto', '0', or a positive layer index");
  }
  if (value < 0) {
    throw std::invalid_argument("qwen4_graph: split_layer must be non-negative, got '" + std::string(raw) + "'");
  }
  return value;
}

Qwen4ModelLayerFootprint InspectQwen4OnnxLayerFootprint(
    std::span<const std::byte> model_bytes,
    int kv_capacity,
    int max_batch,
    int num_banks,
    const std::unordered_map<std::string, uint64_t>* external_tensor_bytes) {
  Qwen4ModelLayerFootprint fp;
  WireReader mr(model_bytes);
  WireField mf;
  const uint8_t* graph_payload = nullptr;
  size_t graph_size = 0;
  while (mr.Next(mf)) {
    if (mf.number == 7 && mf.wire_type == 2) {
      graph_payload = mf.payload;
      graph_size = mf.payload_size;
      break;
    }
  }
  if (!graph_payload) throw std::runtime_error("qwen4_graph_split: ONNX ModelProto contains no GraphProto");

  std::vector<ParsedNode> nodes;
  std::unordered_map<std::string, ParsedInitializer> inits;
  std::vector<ParsedValueInfo> inputs;

  WireReader gr(graph_payload, graph_payload + graph_size);
  WireField gf;
  int max_layer = -1;
  while (gr.Next(gf)) {
    if (gf.wire_type != 2) continue;
    if (gf.number == 1) {
      nodes.push_back(ParseNodeProto(gf));
      if (auto lid = ExtractLayerIndexFromText(nodes.back().name)) {
        max_layer = std::max(max_layer, *lid);
      }
      for (const auto& out_name : nodes.back().outputs) {
        if (auto lid = ExtractLayerIndexFromText(out_name)) max_layer = std::max(max_layer, *lid);
      }
    } else if (gf.number == 5) {
      auto pi = ParseInitializerProto(gf);
      if (auto lid = ExtractLayerIndexFromText(pi.name)) max_layer = std::max(max_layer, *lid);
      inits.emplace(pi.name, std::move(pi));
    } else if (gf.number == 11) {
      inputs.push_back(ParseValueInfoProto(gf));
      if (auto lid = ExtractLayerIndexFromText(inputs.back().name)) max_layer = std::max(max_layer, *lid);
    }
  }

  fp.num_layers = std::max(0, max_layer + 1);
  if (fp.num_layers == 0) return fp;

  fp.dense_weight_bytes.assign(static_cast<size_t>(fp.num_layers), 0);
  fp.moe_expert_bytes.assign(static_cast<size_t>(fp.num_layers), 0);
  fp.moe_base_bytes.assign(static_cast<size_t>(fp.num_layers), 0);
  fp.moe_num_experts.assign(static_cast<size_t>(fp.num_layers), 256);
  fp.kv_state_bytes.assign(static_cast<size_t>(fp.num_layers), 0);

  // Identify MoE expert weight tensors per layer (QMoE inputs 2..7 or MoEPacked inputs 2..4).
  std::unordered_map<std::string, int> moe_init_layer;
  for (const auto& node : nodes) {
    if (node.op_type == "QMoE" || node.op_type == "MoEPacked") {
      ++(node.op_type == "QMoE" ? fp.num_qmoe_nodes : fp.num_moe_packed_nodes);
      auto lid = ExtractLayerIndexFromText(node.name);
      if (!lid && !node.inputs.empty()) {
        for (const auto& in_n : node.inputs) {
          lid = ExtractLayerIndexFromText(in_n);
          if (lid) break;
        }
      }
      if (!lid || *lid < 0 || *lid >= fp.num_layers) continue;
      const size_t first_w = 2;
      const size_t last_w = (node.op_type == "MoEPacked") ? 4 : 7;
      int32_t n_exp = 256;
      for (size_t idx = first_w; idx <= last_w && idx < node.inputs.size(); ++idx) {
        const std::string& wname = node.inputs[idx];
        if (wname.empty()) continue;
        moe_init_layer[wname] = *lid;
        auto it = inits.find(wname);
        if (it != inits.end() && !it->second.dims.empty() && it->second.dims[0] > 0) {
          n_exp = static_cast<int32_t>(it->second.dims[0]);
        }
      }
      fp.moe_num_experts[static_cast<size_t>(*lid)] = n_exp;
      fp.moe_base_bytes[static_cast<size_t>(*lid)] = 2ULL << 20;  // lookup table + dummy slot margin
    }
  }

  // Attribute every initializer to MoE, per-layer dense, pre-layer, or post-layer.
  // For unnamed/grouped initializers (e.g. skinny_gemm/<g>.0), infer layer from the first consuming node's position.
  std::vector<int> first_node_of_layer(static_cast<size_t>(fp.num_layers), static_cast<int>(nodes.size()));
  for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
    for (int l = 0; l < fp.num_layers; ++l) {
      if (first_node_of_layer[static_cast<size_t>(l)] == static_cast<int>(nodes.size()) &&
          NodeMentionsLayer(nodes[static_cast<size_t>(i)], l)) {
        first_node_of_layer[static_cast<size_t>(l)] = i;
      }
    }
  }
  auto node_belongs_to_layer = [](const ParsedNode& node, int layer) {
    if (node.name.rfind("dflash_aux/", 0) == 0) return false;
    const std::string ls = std::to_string(layer);
    const std::string p1 = "layers." + ls + "/";
    const std::string p2 = "layers." + ls + ".";
    const std::string p3 = "present." + ls + ".";
    const std::string p4 = "state_update." + ls + ".";
    if (node.name.find(p1) != std::string::npos || node.name.find(p2) != std::string::npos) return true;
    for (const auto& s : node.outputs) {
      if (s.find(p1) != std::string::npos || s.find(p2) != std::string::npos ||
          s.find(p3) != std::string::npos || s.find(p4) != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  int post_layer_start = static_cast<int>(nodes.size());
  for (int i = static_cast<int>(nodes.size()) - 1; i >= 0; --i) {
    if (node_belongs_to_layer(nodes[static_cast<size_t>(i)], fp.num_layers - 1)) {
      post_layer_start = i + 1;
      break;
    }
  }

  std::unordered_map<std::string, int> init_first_consumer;
  for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
    for (const auto& inp : nodes[static_cast<size_t>(i)].inputs) {
      if (!inp.empty() && init_first_consumer.find(inp) == init_first_consumer.end()) {
        init_first_consumer.emplace(inp, i);
      }
    }
  }

  for (const auto& [name, init] : inits) {
    const uint64_t bytes = EstimateInitializerBytes(init, external_tensor_bytes);
    if (bytes == 0) continue;
    if (auto mit = moe_init_layer.find(name); mit != moe_init_layer.end()) {
      fp.moe_expert_bytes[static_cast<size_t>(mit->second)] += bytes;
      continue;
    }
    if (auto lid = ExtractLayerIndexFromText(name); lid && *lid >= 0 && *lid < fp.num_layers) {
      fp.dense_weight_bytes[static_cast<size_t>(*lid)] += bytes;
      continue;
    }
    auto cit = init_first_consumer.find(name);
    if (cit == init_first_consumer.end()) continue;
    const int nidx = cit->second;
    if (nidx < first_node_of_layer[0]) {
      fp.pre_layer_dense_bytes += bytes;
    } else if (nidx >= post_layer_start) {
      fp.post_layer_dense_bytes += bytes;
    } else {
      int owner = 0;
      for (int l = 0; l < fp.num_layers; ++l) {
        if (first_node_of_layer[static_cast<size_t>(l)] <= nidx) owner = l;
      }
      fp.dense_weight_bytes[static_cast<size_t>(owner)] += bytes;
    }
  }

  // Per-layer KV / index_key / bank state bytes at `kv_capacity`.
  for (const auto& vi : inputs) {
    if (vi.name == "inputs_embeds" && vi.dims.size() == 3 && vi.dims[2] > 0) {
      fp.hidden_size = static_cast<int>(vi.dims[2]);
    }
    if (vi.name.rfind("past_key_values.", 0) != 0) continue;
    auto lid = ExtractLayerIndexFromText(vi.name);
    if (!lid || *lid < 0 || *lid >= fp.num_layers) continue;
    const size_t dot = vi.name.find('.', 16);
    const std::string suffix = (dot != std::string::npos) ? vi.name.substr(dot + 1) : "";
    uint64_t elems = static_cast<uint64_t>(std::max(max_batch, 1));
    for (size_t di = 1; di < vi.dims.size(); ++di) {
      int64_t d = vi.dims[di];
      if (d <= 0) {
        if ((suffix == "key" || suffix == "value") && di == 2)
          d = kv_capacity;
        else if (suffix == "index_key" && di == 1)
          d = (kv_capacity / 4) + 1;
        else
          d = 1;
      }
      elems *= static_cast<uint64_t>(d);
    }
    uint64_t bytes = elems * OnnxElemTypeBytes(vi.elem_type);
    if (suffix != "key" && suffix != "value" && suffix != "index_key") {
      bytes *= static_cast<uint64_t>(std::max(num_banks, 2));
    }
    fp.kv_state_bytes[static_cast<size_t>(*lid)] += bytes;
  }

  return fp;
}

Qwen4ModelLayerFootprint InspectQwen4OnnxLayerFootprintFile(
    const std::filesystem::path& model_file,
    int kv_capacity,
    int max_batch,
    int num_banks,
    const std::unordered_map<std::string, uint64_t>* external_tensor_bytes) {
  const auto bytes = ReadBinaryFileBytes(model_file);
  return InspectQwen4OnnxLayerFootprint(bytes, kv_capacity, max_batch, num_banks, external_tensor_bytes);
}

Qwen4DualGpuSplitPlan PlanQwen4DualGpuSplit(
    const Qwen4GpuDeviceSpec& stage0_gpu,
    const Qwen4GpuDeviceSpec& stage1_gpu,
    const Qwen4ModelLayerFootprint& fp,
    bool has_dflash,
    int prefill_chunk,
    const std::filesystem::path& popularity_file,
    int explicit_split_layer,
    uint64_t stage1_already_allocated_dense_bytes) {
  if (fp.num_layers < 2) {
    throw std::invalid_argument("qwen4_graph_split: model must have at least 2 layers to split across two GPUs");
  }
  Qwen4DualGpuSplitPlan plan;
  plan.stage0_device_id = stage0_gpu.device_id;
  plan.stage1_device_id = stage1_gpu.device_id;
  plan.num_layers = fp.num_layers;

  const uint64_t chunk = static_cast<uint64_t>(std::clamp(prefill_chunk > 0 ? prefill_chunk : 4096, 512, 8192));
  // Unified Qwen3.8 graphs slice hidden_states to the trailing verify rows before lm_head (logits <= 8 MiB), so Stage 1
  // prefill scratch consists of fixed ORT/cuBLAS workspace (~1.12 GiB) plus ~288 MiB / 1K chunk tokens (hidden_states,
  // aux_hidden_states, double-buffered pipeline bridge, and single-layer QSA/GDN/MoE prefill activations).
  const uint64_t chunk_act_bytes0 = (192ULL << 20) + (((chunk * 192ULL) / 1024ULL) << 20);
  const uint64_t chunk_act_bytes1 = (1152ULL << 20) + (((chunk * 288ULL) / 1024ULL) << 20);
  const uint64_t dflash_bytes = has_dflash ? (1024ULL << 20) : (192ULL << 20);
  const uint64_t wddm_margin0 = (stage0_gpu.total_vram_bytes < (15ULL << 30)) ? (640ULL << 20) : (640ULL << 20);
  const uint64_t wddm_margin1 = (stage1_gpu.total_vram_bytes < (15ULL << 30)) ? (640ULL << 20) : (640ULL << 20);

  plan.stage0_working_bytes = (stage0_gpu.total_vram_bytes >= (15ULL << 30)) ? (560ULL << 20) : (384ULL << 20);
  plan.stage1_working_bytes = (stage1_gpu.total_vram_bytes >= (15ULL << 30)) ? (560ULL << 20) : (384ULL << 20);

  // Post-session reserve passed to QMoESessionController (covers engine KV/GDN allocations, dflash2, and prefill activations).
  auto stage0_post_reserve = [&](int k) -> uint64_t {
    uint64_t kv = 0;
    for (int l = 0; l < k; ++l) kv += fp.kv_state_bytes[static_cast<size_t>(l)];
    return kv + chunk_act_bytes0 + wddm_margin0;
  };
  auto stage1_post_reserve = [&](int k) -> uint64_t {
    uint64_t kv = 0;
    for (int l = k; l < fp.num_layers; ++l) kv += fp.kv_state_bytes[static_cast<size_t>(l)];
    return kv + dflash_bytes + chunk_act_bytes1 + wddm_margin1;
  };
  auto stage0_pre_session_dense = [&](int k) -> uint64_t {
    uint64_t d = fp.pre_layer_dense_bytes;
    for (int l = 0; l < k; ++l) d += fp.dense_weight_bytes[static_cast<size_t>(l)];
    return d;
  };
  auto stage1_pre_session_dense = [&](int k) -> uint64_t {
    uint64_t d = fp.post_layer_dense_bytes;
    for (int l = k; l < fp.num_layers; ++l) d += fp.dense_weight_bytes[static_cast<size_t>(l)];
    return (d > stage1_already_allocated_dense_bytes) ? (d - stage1_already_allocated_dense_bytes) : 0ULL;
  };

  auto arch_throughput_factor = [](const Qwen4GpuDeviceSpec& gpu) -> double {
    if (gpu.compute_major >= 12) return 1.20;                           // Blackwell GDDR7 + 5th-gen Tensor Cores
    if (gpu.compute_major >= 9) return 1.12;                            // Hopper
    if (gpu.compute_major == 8 && gpu.compute_minor >= 9) return 1.08;  // Ada Lovelace
    return 1.0;                                                         // Ampere (SM 8.0 / 8.6) and baseline
  };
  const double speed0 = std::max(
      1.0, arch_throughput_factor(stage0_gpu) * static_cast<double>(std::max(stage0_gpu.sm_count, 1)) *
               static_cast<double>(std::max(stage0_gpu.clock_khz, 1000000)) / 1e6);
  const double speed1 = std::max(
      1.0, arch_throughput_factor(stage1_gpu) * static_cast<double>(std::max(stage1_gpu.sm_count, 1)) *
               static_cast<double>(std::max(stage1_gpu.clock_khz, 1000000)) / 1e6);
  const double layer_ms0 = 0.045 * (84.0 * 2.617) / speed0;
  const double layer_ms1 = 0.045 * (84.0 * 2.617) / speed1;
  const double stage1_head_ms = 1.5 * layer_ms1;
  constexpr double kColdMissMs = 240.0;

  const auto ranked_pairs = LoadStrpRankedPairs(popularity_file);
  std::vector<double> pair_mass(ranked_pairs.size(), 0.0);
  double total_mass = 0.0;
  for (size_t r = 0; r < ranked_pairs.size(); ++r) {
    // Empirical MoE Zipfian tail across 12K-24K (layer, expert) pairs (~40-45% hit rate at 20% residency).
    pair_mass[r] = std::pow(static_cast<double>(r) + 64.0, -0.55);
    total_mass += pair_mass[r];
  }

  auto slot_bytes_of = [&](int l) -> uint64_t {
    const int32_t ne = std::max<int32_t>(fp.moe_num_experts[static_cast<size_t>(l)], 1);
    const uint64_t eb = fp.moe_expert_bytes[static_cast<size_t>(l)];
    return ((eb / static_cast<uint64_t>(ne)) + 255ULL) & ~255ULL;
  };

  struct EvalResult {
    bool feasible{false};
    double cost_ms{1e30};
    double held_mass{0.0};
    uint64_t non_moe0{0}, non_moe1{0};
    uint64_t exp_budget0{0}, exp_budget1{0};
    uint64_t reserve0{0}, reserve1{0};
    int64_t slots0{0}, slots1{0};
  };

  auto evaluate_cut = [&](int k) -> EvalResult {
    EvalResult res;
    if (k < 1 || k >= fp.num_layers) return res;
    res.reserve0 = stage0_post_reserve(k);
    res.reserve1 = stage1_post_reserve(k);
    res.non_moe0 = stage0_pre_session_dense(k) + res.reserve0 + plan.stage0_working_bytes;
    res.non_moe1 = stage1_pre_session_dense(k) + res.reserve1 + plan.stage1_working_bytes;

    uint64_t base0 = 0, base1 = 0, full_moe0 = 0, full_moe1 = 0;
    for (int l = 0; l < k; ++l) {
      base0 += fp.moe_base_bytes[static_cast<size_t>(l)];
      full_moe0 += fp.moe_expert_bytes[static_cast<size_t>(l)] + fp.moe_base_bytes[static_cast<size_t>(l)];
    }
    for (int l = k; l < fp.num_layers; ++l) {
      base1 += fp.moe_base_bytes[static_cast<size_t>(l)];
      full_moe1 += fp.moe_expert_bytes[static_cast<size_t>(l)] + fp.moe_base_bytes[static_cast<size_t>(l)];
    }

    if (stage0_gpu.free_vram_bytes <= res.non_moe0 + base0 ||
        stage1_gpu.free_vram_bytes <= res.non_moe1 + base1) {
      return res;
    }
    res.feasible = true;
    res.exp_budget0 = std::min(stage0_gpu.free_vram_bytes - res.non_moe0, full_moe0);
    res.exp_budget1 = std::min(stage1_gpu.free_vram_bytes - res.non_moe1, full_moe1);

    const uint64_t cap0 = res.exp_budget0 - base0;
    const uint64_t cap1 = res.exp_budget1 - base1;

    if (!ranked_pairs.empty() && total_mass > 0.0) {
      uint64_t used0 = 0, used1 = 0;
      bool full0 = false, full1 = false;
      std::vector<int32_t> layer_slots(static_cast<size_t>(fp.num_layers), 0);
      double hm = 0.0;
      for (size_t r = 0; r < ranked_pairs.size(); ++r) {
        const int l = ranked_pairs[r].first;
        if (l < 0 || l >= fp.num_layers) continue;
        if (layer_slots[static_cast<size_t>(l)] >= fp.moe_num_experts[static_cast<size_t>(l)]) continue;
        const uint64_t sc = slot_bytes_of(l);
        if (sc == 0) continue;
        if (l < k) {
          if (full0) continue;
          if (used0 + sc > cap0) {
            full0 = true;
            continue;
          }
          used0 += sc;
          ++layer_slots[static_cast<size_t>(l)];
          ++res.slots0;
          hm += pair_mass[r];
        } else {
          if (full1) continue;
          if (used1 + sc > cap1) {
            full1 = true;
            continue;
          }
          used1 += sc;
          ++layer_slots[static_cast<size_t>(l)];
          ++res.slots1;
          hm += pair_mass[r];
        }
      }
      res.held_mass = hm / total_mass;
      // Combine expert residency proportionality with pipeline stage compute balance (Stage 0 vs Stage 1 + lm_head).
      const double frac0 = full_moe0 > 0 ? static_cast<double>(res.exp_budget0) / static_cast<double>(full_moe0) : 1.0;
      const double frac1 = full_moe1 > 0 ? static_cast<double>(res.exp_budget1) / static_cast<double>(full_moe1) : 1.0;
      const double stage0_dense_ms = static_cast<double>(k) * layer_ms0;
      const double stage1_dense_ms = static_cast<double>(fp.num_layers - k) * layer_ms1 + stage1_head_ms;
      const double balance_penalty =
          16.0 * std::abs(frac0 - frac1) + 0.5 * std::abs(stage0_dense_ms - stage1_dense_ms);
      res.cost_ms = kColdMissMs * (1.0 - res.held_mass) + stage0_dense_ms + stage1_dense_ms + balance_penalty;
    } else {
      for (int l = 0; l < k; ++l) {
        const uint64_t sc = slot_bytes_of(l);
        if (sc > 0) res.slots0 += static_cast<int64_t>((cap0 / static_cast<uint64_t>(k)) / sc);
      }
      for (int l = k; l < fp.num_layers; ++l) {
        const uint64_t sc = slot_bytes_of(l);
        if (sc > 0) res.slots1 += static_cast<int64_t>((cap1 / static_cast<uint64_t>(fp.num_layers - k)) / sc);
      }
      const double frac0 = full_moe0 > 0 ? std::clamp(static_cast<double>(res.exp_budget0) / static_cast<double>(full_moe0), 0.0, 1.0) : 1.0;
      const double frac1 = full_moe1 > 0 ? std::clamp(static_cast<double>(res.exp_budget1) / static_cast<double>(full_moe1), 0.0, 1.0) : 1.0;
      const uint64_t full_total = full_moe0 + full_moe1;
      // Zipfian MoE routing CDF (~r^-0.55 => cumulative mass ~ frac^0.45) captures diminishing returns near 100% residency.
      res.held_mass = full_total > 0
                          ? (static_cast<double>(full_moe0) * std::pow(frac0, 0.45) +
                             static_cast<double>(full_moe1) * std::pow(frac1, 0.45)) /
                                static_cast<double>(full_total)
                          : 1.0;
      const double stage0_dense_ms = static_cast<double>(k) * layer_ms0;
      const double stage1_dense_ms = static_cast<double>(fp.num_layers - k) * layer_ms1 + stage1_head_ms;
      res.cost_ms = kColdMissMs * (1.0 - res.held_mass) + stage0_dense_ms + stage1_dense_ms +
                    22.0 * std::abs(frac0 - frac1) + 0.5 * std::abs(stage0_dense_ms - stage1_dense_ms);
    }
    return res;
  };

  int best_k = -1;
  EvalResult best_eval;
  if (explicit_split_layer > 0) {
    if (explicit_split_layer >= fp.num_layers) {
      throw std::out_of_range("qwen4_graph_split: explicit split_layer " + std::to_string(explicit_split_layer) +
                              " must be in [1, " + std::to_string(fp.num_layers - 1) + "]");
    }
    best_k = explicit_split_layer;
    best_eval = evaluate_cut(best_k);
    if (!best_eval.feasible) {
      throw std::runtime_error("qwen4_graph_split: explicit split_layer " + std::to_string(best_k) +
                               " exceeds free VRAM on stage 0 or stage 1 GPU");
    }
  } else {
    // Every cut 1..L-1 is a valid split; an edge cut can be the only feasible one on very asymmetric GPUs.
    for (int k = 1; k < fp.num_layers; ++k) {
      const EvalResult ev = evaluate_cut(k);
      if (ev.feasible && ev.cost_ms < best_eval.cost_ms) {
        best_eval = ev;
        best_k = k;
      }
    }
    if (best_k < 0) {
      // Fallback: proportional VRAM split across total free VRAM if tight reserves rejected all interior cuts.
      const double total_free = static_cast<double>(stage0_gpu.free_vram_bytes + stage1_gpu.free_vram_bytes);
      const double r0 = total_free > 0.0 ? static_cast<double>(stage0_gpu.free_vram_bytes) / total_free : 0.5;
      best_k = std::clamp(static_cast<int>(std::llround(r0 * fp.num_layers)), 1, fp.num_layers - 1);
      best_eval = evaluate_cut(best_k);
      if (!best_eval.feasible) {
        throw std::runtime_error("qwen4_graph_split: insufficient combined GPU VRAM to partition " +
                                 std::to_string(fp.num_layers) + " layers across devices " +
                                 std::to_string(stage0_gpu.device_id) + " and " +
                                 std::to_string(stage1_gpu.device_id));
      }
    }
  }

  plan.split_layer = best_k;
  plan.stage0_non_moe_bytes = best_eval.non_moe0;
  plan.stage1_non_moe_bytes = best_eval.non_moe1;
  plan.stage0_device_expert_bytes = best_eval.exp_budget0;
  plan.stage1_device_expert_bytes = best_eval.exp_budget1;
  plan.stage0_reserve_device_bytes = best_eval.reserve0;
  plan.stage1_reserve_device_bytes = best_eval.reserve1;
  plan.estimated_stage0_slots = best_eval.slots0;
  plan.estimated_stage1_slots = best_eval.slots1;
  plan.estimated_held_mass = best_eval.held_mass;
  return plan;
}

Qwen4SplitOnnxModels SplitQwen4OnnxModel(
    std::span<const std::byte> model_bytes,
    int split_layer,
    int hidden_size,
    int num_branches) {
  if (split_layer <= 0) {
    throw std::invalid_argument("qwen4_graph_split: split_layer must be positive");
  }

  WireReader mr(model_bytes);
  WireField mf;
  std::vector<std::pair<const uint8_t*, const uint8_t*>> model_other_fields;
  const uint8_t* graph_payload = nullptr;
  size_t graph_size = 0;
  while (mr.Next(mf)) {
    if (mf.number == 7 && mf.wire_type == 2) {
      graph_payload = mf.payload;
      graph_size = mf.payload_size;
    } else {
      model_other_fields.emplace_back(mf.raw_begin, mf.raw_end);
    }
  }
  if (!graph_payload) throw std::runtime_error("qwen4_graph_split: ONNX ModelProto contains no GraphProto");

  std::vector<ParsedNode> nodes;
  std::vector<ParsedInitializer> inits;
  std::vector<ParsedValueInfo> graph_inputs;
  std::vector<ParsedValueInfo> graph_outputs;
  std::unordered_map<std::string, ParsedValueInfo> orig_value_infos;
  std::vector<std::pair<const uint8_t*, const uint8_t*>> graph_other_fields;
  int max_layer = -1;

  WireReader gr(graph_payload, graph_payload + graph_size);
  WireField gf;
  while (gr.Next(gf)) {
    if (gf.number == 1 && gf.wire_type == 2) {
      nodes.push_back(ParseNodeProto(gf));
      if (auto lid = ExtractLayerIndexFromText(nodes.back().name)) max_layer = std::max(max_layer, *lid);
      for (const auto& o : nodes.back().outputs) {
        if (auto lid = ExtractLayerIndexFromText(o)) max_layer = std::max(max_layer, *lid);
      }
    } else if (gf.number == 2 && gf.wire_type == 2) {
      // graph.name replaced per stage
    } else if (gf.number == 5 && gf.wire_type == 2) {
      inits.push_back(ParseInitializerProto(gf));
    } else if (gf.number == 11 && gf.wire_type == 2) {
      graph_inputs.push_back(ParseValueInfoProto(gf));
      if (graph_inputs.back().name == "inputs_embeds" && graph_inputs.back().dims.size() == 3 &&
          graph_inputs.back().dims[2] > 0) {
        hidden_size = static_cast<int>(graph_inputs.back().dims[2]);
      }
    } else if (gf.number == 12 && gf.wire_type == 2) {
      graph_outputs.push_back(ParseValueInfoProto(gf));
    } else if (gf.number == 13 && gf.wire_type == 2) {
      // Record declared intermediate shapes/types for bridge tensor inference while omitting stale whole-graph entries.
      ParsedValueInfo vi = ParseValueInfoProto(gf);
      if (!vi.name.empty()) orig_value_infos.emplace(vi.name, std::move(vi));
    } else {
      graph_other_fields.emplace_back(gf.raw_begin, gf.raw_end);
    }
  }

  const int num_layers = max_layer + 1;
  if (split_layer >= num_layers) {
    throw std::out_of_range("qwen4_graph_split: split_layer " + std::to_string(split_layer) +
                            " must be < num_layers (" + std::to_string(num_layers) + ")");
  }

  int cut_idx = -1;
  for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
    if (NodeMentionsLayer(nodes[static_cast<size_t>(i)], split_layer)) {
      cut_idx = i;
      break;
    }
  }
  if (cut_idx < 0) {
    throw std::runtime_error("qwen4_graph_split: could not locate first node of layers." +
                             std::to_string(split_layer));
  }

  std::unordered_set<std::string> orig_in_names;
  for (const auto& vi : graph_inputs) orig_in_names.insert(vi.name);
  std::unordered_set<std::string> orig_init_names;
  for (const auto& init : inits) orig_init_names.insert(init.name);

  std::vector<const ParsedNode*> s0_nodes;
  std::vector<const ParsedNode*> s1_nodes;
  std::unordered_set<std::string> s0_produced;
  std::unordered_map<std::string, std::pair<std::string, int>> producer_op_slot;

  for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
    const ParsedNode& n = nodes[static_cast<size_t>(i)];
    for (int slot = 0; slot < static_cast<int>(n.outputs.size()); ++slot) {
      if (!n.outputs[static_cast<size_t>(slot)].empty()) {
        producer_op_slot.emplace(n.outputs[static_cast<size_t>(slot)], std::make_pair(n.op_type, slot));
      }
    }
    const bool is_seqlens_k = (n.outputs.size() == 1 && n.outputs[0] == "capture.seqlens_k");
    const bool is_pos_identity =
        (n.inputs.size() == 1 && n.inputs[0] == "past_position_ids" &&
         n.outputs.size() == 1 && n.outputs[0] == "present_position_ids");

    if (is_seqlens_k) {
      s0_nodes.push_back(&n);
      s1_nodes.push_back(&n);
      s0_produced.insert(n.outputs[0]);
    } else if (is_pos_identity) {
      s1_nodes.push_back(&n);
    } else if (i < cut_idx) {
      s0_nodes.push_back(&n);
      for (const auto& o : n.outputs) {
        if (!o.empty()) s0_produced.insert(o);
      }
    } else if (n.name.rfind("dflash_aux/layer_", 0) == 0 && !n.inputs.empty() &&
               s0_produced.count(n.inputs[0]) > 0) {
      s0_nodes.push_back(&n);
      for (const auto& o : n.outputs) {
        if (!o.empty()) s0_produced.insert(o);
      }
    } else {
      s1_nodes.push_back(&n);
    }
  }

  std::unordered_set<std::string> s0_needed_inputs;
  std::unordered_set<std::string> s0_needed_inits;
  for (const ParsedNode* n : s0_nodes) {
    for (const auto& inp : n->inputs) {
      if (inp.empty()) continue;
      if (orig_init_names.count(inp))
        s0_needed_inits.insert(inp);
      else if (orig_in_names.count(inp))
        s0_needed_inputs.insert(inp);
    }
  }

  std::unordered_set<std::string> s1_internal_outputs;
  for (const ParsedNode* n : s1_nodes) {
    for (const auto& o : n->outputs) {
      if (!o.empty()) s1_internal_outputs.insert(o);
    }
  }

  std::unordered_set<std::string> s1_needed_inputs;
  std::unordered_set<std::string> s1_needed_inits;
  std::vector<std::string> bridge_names;
  std::unordered_set<std::string> bridge_seen;

  for (const ParsedNode* n : s1_nodes) {
    for (const auto& inp : n->inputs) {
      if (inp.empty()) continue;
      if (orig_init_names.count(inp)) {
        s1_needed_inits.insert(inp);
      } else if (s1_internal_outputs.count(inp)) {
        // Produced internally within Stage 1 (including duplicated capture.seqlens_k).
      } else if (orig_in_names.count(inp)) {
        s1_needed_inputs.insert(inp);
      } else {
        if (s0_produced.count(inp) == 0) {
          throw std::runtime_error("qwen4_graph_split: Stage 1 node '" + n->name + "' consumes unknown tensor '" +
                                   inp + "'");
        }
        if (bridge_seen.insert(inp).second) {
          bridge_names.push_back(inp);
        }
      }
    }
  }
  std::sort(bridge_names.begin(), bridge_names.end());

  Qwen4SplitOnnxModels result;
  result.split_layer = split_layer;
  result.num_layers = num_layers;
  result.stage0_initializers = s0_needed_inits;
  result.stage1_initializers = s1_needed_inits;

  std::vector<std::vector<std::byte>> bridge_vi_protos;
  result.bridge_tensors.reserve(bridge_names.size());
  bridge_vi_protos.reserve(bridge_names.size());

  for (const std::string& bname : bridge_names) {
    Qwen4BridgeTensorSpec spec;
    spec.name = bname;
    auto vit = orig_value_infos.find(bname);
    if (vit != orig_value_infos.end() && vit->second.elem_type > 0 && !vit->second.dims.empty() &&
        vit->second.dims.back() > 0) {
      spec.elem_type = vit->second.elem_type;
      spec.sequence_scaled = (vit->second.dims.size() >= 3);
      spec.last_dim = vit->second.dims.back();
    } else if (bname.rfind("validation.", 0) == 0) {
      spec.elem_type = 6;  // INT32
      spec.sequence_scaled = false;
      spec.last_dim = 1;
    } else {
      spec.elem_type = 16;  // BFLOAT16
      spec.sequence_scaled = true;
      spec.last_dim = hidden_size;
      auto pit = producer_op_slot.find(bname);
      if (pit != producer_op_slot.end()) {
        const auto& [op, slot] = pit->second;
        if (op == "HyperConnectionLowRankMix" && slot == 1) {
          spec.last_dim = num_branches;
        } else if ((op == "HyperConnectionLowRankMix" && slot == 2) ||
                   (split_layer == 1 && op == "Reshape")) {
          spec.last_dim = static_cast<int64_t>(num_branches) * static_cast<int64_t>(hidden_size);
        }
      }
    }
    bridge_vi_protos.push_back(MakeBridgeValueInfoProto(spec));
    result.bridge_tensors.push_back(std::move(spec));
  }

  auto build_stage_model = [&](std::string_view graph_name,
                               const std::vector<const ParsedNode*>& stage_nodes,
                               const std::unordered_set<std::string>& keep_inits,
                               const std::unordered_set<std::string>& keep_inputs,
                               bool add_bridge_as_inputs,
                               bool is_stage0) -> std::vector<std::byte> {
    WireWriter gw;
    gw.WriteString(2, graph_name);  // GraphProto.name = 2
    for (const ParsedNode* n : stage_nodes) {
      gw.WriteRawBytes(n->raw_begin, n->raw_end);
    }
    for (const auto& init : inits) {
      if (keep_inits.count(init.name)) {
        gw.WriteRawBytes(init.raw_begin, init.raw_end);
      }
    }
    for (const auto& vi : graph_inputs) {
      if (keep_inputs.count(vi.name)) {
        gw.WriteRawBytes(vi.raw_begin, vi.raw_end);
      }
    }
    if (add_bridge_as_inputs) {
      for (const auto& bvi : bridge_vi_protos) {
        gw.WriteLengthDelimited(11, bvi.data(), bvi.size());  // GraphProto.input = 11
      }
    }
    for (const auto& vo : graph_outputs) {
      const bool in_s1 = s1_internal_outputs.count(vo.name) > 0;
      const bool in_s0 = s0_produced.count(vo.name) > 0 && !in_s1;
      if ((is_stage0 && in_s0) || (!is_stage0 && in_s1)) {
        gw.WriteRawBytes(vo.raw_begin, vo.raw_end);
      }
    }
    if (is_stage0) {
      for (const auto& bvi : bridge_vi_protos) {
        gw.WriteLengthDelimited(12, bvi.data(), bvi.size());  // GraphProto.output = 12
      }
    }
    for (const auto& [b, e] : graph_other_fields) {
      gw.WriteRawBytes(b, e);
    }
    const auto stage_graph_bytes = gw.Take();

    WireWriter mw;
    for (const auto& [b, e] : model_other_fields) {
      mw.WriteRawBytes(b, e);
    }
    mw.WriteLengthDelimited(7, stage_graph_bytes.data(), stage_graph_bytes.size());  // ModelProto.graph = 7
    return mw.Take();
  };

  result.stage0_model_bytes = build_stage_model("qwen4_stage0", s0_nodes, s0_needed_inits, s0_needed_inputs,
                                                /*add_bridge_as_inputs=*/false, /*is_stage0=*/true);
  result.stage1_model_bytes = build_stage_model("qwen4_stage1", s1_nodes, s1_needed_inits, s1_needed_inputs,
                                                /*add_bridge_as_inputs=*/true, /*is_stage0=*/false);
  return result;
}

Qwen4SplitOnnxModels SplitQwen4OnnxModelFile(
    const std::filesystem::path& model_file,
    int split_layer,
    int hidden_size,
    int num_branches) {
  const auto bytes = ReadBinaryFileBytes(model_file);
  return SplitQwen4OnnxModel(bytes, split_layer, hidden_size, num_branches);
}

std::filesystem::path ResolveQwen4SplitModelDumpDir(std::string_view env_value) {
  const auto is_space = [](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; };
  while (!env_value.empty() && is_space(env_value.front())) env_value.remove_prefix(1);
  while (!env_value.empty() && is_space(env_value.back())) env_value.remove_suffix(1);
  if (env_value.empty()) return {};
  const std::string value{env_value};
  std::filesystem::path dir{value};
  if (!dir.is_absolute()) {
    throw std::invalid_argument("qwen4_graph: ORT_QWEN4_SPLIT_MODEL_DIR must be an absolute directory, got '" + value +
                                "'");
  }
  return dir;
}

std::filesystem::path Qwen4SplitExternalInitializersFolder(const std::filesystem::path& package_root,
                                                           const std::string& target_filename) {
  return std::filesystem::absolute(package_root / std::filesystem::path{target_filename}).parent_path();
}

void WriteQwen4SplitModelsToDirectory(
    const Qwen4SplitOnnxModels& split_models,
    const Qwen4DualGpuSplitPlan& plan,
    const std::filesystem::path& output_dir,
    std::string_view source_model_name) {
  std::filesystem::create_directories(output_dir);
  auto write_checked = [](const std::filesystem::path& dst, std::span<const std::byte> data) {
  // C11 exclusive creation is one operation: concurrent dumps and symlinks cannot overwrite an existing file.
#ifdef _WIN32
    FILE* opened = nullptr;
    (void)_wfopen_s(&opened, dst.c_str(), L"wbx");
    std::unique_ptr<FILE, decltype(&std::fclose)> f{opened, &std::fclose};
#else
    std::unique_ptr<FILE, decltype(&std::fclose)> f{std::fopen(dst.c_str(), "wbx"), &std::fclose};
#endif
    if (!f) {
      throw std::runtime_error("qwen4_graph_split: refusing to overwrite or unable to create output file: " + dst.string());
    }
    if ((!data.empty() && std::fwrite(data.data(), 1, data.size(), f.get()) != data.size()) ||
        std::fflush(f.get()) != 0) {
      throw std::runtime_error("qwen4_graph_split: failed while writing output file: " + dst.string());
    }
  };
  write_checked(output_dir / "model_stage0.onnx", split_models.stage0_model_bytes);
  write_checked(output_dir / "model_stage1.onnx", split_models.stage1_model_bytes);

  auto escape_json = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
      if (c == '\\' || c == '"') out.push_back('\\');
      out.push_back(c);
    }
    return out;
  };
  std::ostringstream js;
  js << "{\n"
     << "  \"source_model\": \"" << escape_json(source_model_name) << "\",\n"
     << "  \"num_layers\": " << split_models.num_layers << ",\n"
     << "  \"split_layer\": " << split_models.split_layer << ",\n"
     << "  \"stage0_device_id\": " << plan.stage0_device_id << ",\n"
     << "  \"stage1_device_id\": " << plan.stage1_device_id << ",\n"
     << "  \"stage0_device_expert_bytes\": " << plan.stage0_device_expert_bytes << ",\n"
     << "  \"stage1_device_expert_bytes\": " << plan.stage1_device_expert_bytes << ",\n"
     << "  \"bridge_tensors\": [\n";
  for (size_t i = 0; i < split_models.bridge_tensors.size(); ++i) {
    const auto& b = split_models.bridge_tensors[i];
    js << "    {\"name\": \"" << escape_json(b.name) << "\", \"elem_type\": " << b.elem_type
       << ", \"sequence_scaled\": " << (b.sequence_scaled ? "true" : "false")
       << ", \"last_dim\": " << b.last_dim << "}" << (i + 1 < split_models.bridge_tensors.size() ? "," : "") << "\n";
  }
  js << "  ]\n}\n";
  const std::string manifest_str = js.str();
  write_checked(output_dir / "split_manifest.json",
                std::span<const std::byte>(reinterpret_cast<const std::byte*>(manifest_str.data()),
                                           manifest_str.size()));
}

}  // namespace Generators
