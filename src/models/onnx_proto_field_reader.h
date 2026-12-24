// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <istream>
#include <string>
#include <vector>

namespace Generators {

// Walks the fields of one protobuf message that occupies the bytes [begin, end) of a stream. Only the headers of the fields
// are read: a length-delimited payload is skipped unless ReadPayload() asks for it, so the initializers that make up the bulk
// of a model file are never touched. A malformed message (a truncated field, a length that leaves the message, a group) ends
// the walk with Failed() set.
class ProtoFieldReader {
 public:
  struct Field {
    uint32_t number{};
    uint8_t wire_type{};
    bool length_delimited{};
    uint64_t payload_begin{};
    uint64_t payload_size{};
    uint64_t varint_value{};
    uint32_t fixed32_value{};
  };

  ProtoFieldReader(std::istream& in, uint64_t begin, uint64_t end) : in_(in), pos_(begin), end_(end) {}

  bool Failed() const { return failed_; }

  // Moves to the next field; false at the end of the message and when it is malformed.
  bool Next(Field& field) {
    if (failed_ || pos_ >= end_) return false;
    uint64_t tag = 0;
    if (!ReadVarint(tag)) return Fail();
    const uint64_t number = tag >> 3;
    const uint8_t wire_type = static_cast<uint8_t>(tag & 7u);
    if (number == 0 || number > kMaxFieldNumber) return Fail();
    field = Field{static_cast<uint32_t>(number), wire_type, false, 0, 0, 0, 0};
    switch (wire_type) {
      case 0: {  // varint
        return ReadVarint(field.varint_value) || Fail();
      }
      case 1:  // 64-bit
        return Skip(8);
      case 2: {  // length-delimited
        uint64_t size = 0;
        if (!ReadVarint(size) || size > end_ - pos_) return Fail();
        field.length_delimited = true;
        field.payload_begin = pos_;
        field.payload_size = size;
        return Skip(size);
      }
      case 5: {  // 32-bit
        return ReadFixed32(field.fixed32_value) || Fail();
      }
      default:  // groups and unknown wire types
        return Fail();
    }
  }

  // The payload of a length-delimited field that Next() returned.
  bool ReadPayload(const Field& field, std::string& bytes) {
    if (!field.length_delimited) return Fail();
    bytes.resize(static_cast<size_t>(field.payload_size));
    in_.clear();
    in_.seekg(static_cast<std::streamoff>(field.payload_begin));
    in_.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    stream_at_pos_ = false;
    return static_cast<bool>(in_) || Fail();
  }

  // Reads a packed repeated varint payload (such as TensorProto.dims or int64_data) into values.
  bool ReadPackedVarints(const Field& field, std::vector<int64_t>& values) {
    if (!field.length_delimited) return Fail();
    const uint64_t saved_pos = pos_;
    const uint64_t saved_end = end_;
    pos_ = field.payload_begin;
    end_ = field.payload_begin + field.payload_size;
    stream_at_pos_ = false;
    bool ok = true;
    while (pos_ < end_) {
      uint64_t v = 0;
      if (!ReadVarint(v)) {
        ok = false;
        break;
      }
      values.push_back(static_cast<int64_t>(v));
    }
    pos_ = saved_pos;
    end_ = saved_end;
    stream_at_pos_ = false;
    return ok || Fail();
  }

 private:
  bool Fail() {
    failed_ = true;
    return false;
  }

  bool Skip(uint64_t count) {
    if (count > end_ - pos_) return Fail();
    pos_ += count;
    stream_at_pos_ = false;
    return true;
  }

  bool ReadFixed32(uint32_t& value) {
    if (end_ - pos_ < 4) return false;
    if (!stream_at_pos_) {
      in_.clear();
      in_.seekg(static_cast<std::streamoff>(pos_));
      stream_at_pos_ = true;
    }
    unsigned char buf[4]{};
    in_.read(reinterpret_cast<char*>(buf), 4);
    if (!in_ || in_.gcount() != 4) return false;
    pos_ += 4;
    value = static_cast<uint32_t>(buf[0]) |
            (static_cast<uint32_t>(buf[1]) << 8) |
            (static_cast<uint32_t>(buf[2]) << 16) |
            (static_cast<uint32_t>(buf[3]) << 24);
    return true;
  }

  bool ReadVarint(uint64_t& value) {
    value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      if (pos_ >= end_) return false;
      if (!stream_at_pos_) {
        in_.clear();
        in_.seekg(static_cast<std::streamoff>(pos_));
        stream_at_pos_ = true;
      }
      const std::istream::int_type byte = in_.get();
      if (byte == std::istream::traits_type::eof()) return false;
      ++pos_;
      if (shift == 63 && byte > 1) return false;
      value |= static_cast<uint64_t>(byte & 0x7F) << shift;
      if ((byte & 0x80) == 0) return true;
    }
    return false;
  }

  std::istream& in_;
  uint64_t pos_;
  uint64_t end_;
  bool stream_at_pos_{false};  // whether the stream is positioned at pos_
  bool failed_{false};

  static constexpr uint64_t kMaxFieldNumber = (uint64_t{1} << 29) - 1;  // the protobuf limit
};

}  // namespace Generators
