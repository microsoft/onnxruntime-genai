// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <type_traits>

#include "generator/generators.h"
#include "models/io/adapters.h"

namespace Generators {

namespace {

// Reads parameter names from an ORT .onnx_adapter FlatBuffer ("TORT", schema onnxruntime.adapters.Adapter)
// by seeking only table/vtable headers and name strings without reading raw tensor payloads.
class AdapterFlatBufferMetadataReader {
 public:
  static std::unordered_set<std::string> ReadParameterNames(const std::filesystem::path& file_path) {
    std::ifstream stream(file_path, std::ios::binary | std::ios::ate);
    if (!stream) {
      throw std::runtime_error("Failed to open adapter file: " + file_path.string());
    }
    const auto end_pos = stream.tellg();
    if (end_pos < 8) {
      throw std::runtime_error("Invalid adapter file (too small): " + file_path.string());
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);

    char identifier[4]{};
    ReadBytes(stream, file_size, 4, identifier, sizeof(identifier));
    if (std::memcmp(identifier, "TORT", 4) != 0) {
      throw std::runtime_error("Invalid adapter file identifier: " + file_path.string());
    }

    const uint32_t root_table_pos = ReadScalar<uint32_t>(stream, file_size, 0);
    // Adapter.parameters is field index 3 (after format_version, adapter_version, model_version).
    const uint16_t params_field_rel = ReadTableFieldOffset(stream, file_size, root_table_pos, /*field_index=*/3);
    if (params_field_rel == 0) {
      return {};
    }

    const uint64_t params_field_pos = AddChecked(root_table_pos, params_field_rel, file_size);
    const uint32_t params_vec_uoffset = ReadScalar<uint32_t>(stream, file_size, params_field_pos);
    const uint64_t params_vec_pos = AddChecked(params_field_pos, params_vec_uoffset, file_size);
    const uint32_t num_params = ReadScalar<uint32_t>(stream, file_size, params_vec_pos);

    const uint64_t vec_items_pos = AddChecked(params_vec_pos, 4, file_size);
    const uint64_t vec_bytes = static_cast<uint64_t>(num_params) * sizeof(uint32_t);
    if (vec_bytes > file_size - vec_items_pos) {
      throw std::runtime_error("Corrupt adapter parameter vector bounds.");
    }

    std::unordered_set<std::string> names;
    names.reserve(num_params);
    for (uint32_t i = 0; i < num_params; ++i) {
      const uint64_t elem_offset_pos = vec_items_pos + static_cast<uint64_t>(i) * sizeof(uint32_t);
      const uint32_t param_uoffset = ReadScalar<uint32_t>(stream, file_size, elem_offset_pos);
      const uint64_t param_table_pos = AddChecked(elem_offset_pos, param_uoffset, file_size);

      // Parameter.name is field index 0.
      const uint16_t name_field_rel = ReadTableFieldOffset(stream, file_size, param_table_pos, /*field_index=*/0);
      if (name_field_rel == 0) {
        continue;
      }
      const uint64_t name_field_pos = AddChecked(param_table_pos, name_field_rel, file_size);
      const uint32_t str_uoffset = ReadScalar<uint32_t>(stream, file_size, name_field_pos);
      const uint64_t str_pos = AddChecked(name_field_pos, str_uoffset, file_size);
      const uint32_t str_len = ReadScalar<uint32_t>(stream, file_size, str_pos);
      const uint64_t str_chars_pos = AddChecked(str_pos, 4, file_size);

      std::string name(str_len, '\0');
      if (str_len > 0) {
        ReadBytes(stream, file_size, str_chars_pos, name.data(), str_len);
      }
      names.insert(std::move(name));
    }
    return names;
  }

 private:
  static uint64_t AddChecked(uint64_t base, uint64_t delta, uint64_t file_size) {
    if (base > file_size || delta > file_size - base) {
      throw std::runtime_error("Corrupt adapter FlatBuffer offset.");
    }
    return base + delta;
  }

  static void ReadBytes(std::ifstream& stream, uint64_t file_size, uint64_t pos, char* dest, size_t count) {
    if (pos > file_size || count > file_size - pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer read bounds.");
    }
    stream.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    stream.read(dest, static_cast<std::streamsize>(count));
    if (!stream || static_cast<size_t>(stream.gcount()) != count) {
      throw std::runtime_error("Failed reading adapter FlatBuffer metadata.");
    }
  }

  template <typename T>
  static T ReadScalar(std::ifstream& stream, uint64_t file_size, uint64_t pos) {
    static_assert(std::is_integral_v<T> && (sizeof(T) == 2 || sizeof(T) == 4));
    using UnsignedT = std::make_unsigned_t<T>;
    char buf[sizeof(T)]{};
    ReadBytes(stream, file_size, pos, buf, sizeof(T));
    UnsignedT raw = 0;
    for (size_t i = 0; i < sizeof(T); ++i) {
      raw |= static_cast<UnsignedT>(static_cast<uint8_t>(buf[i])) << (i * 8);
    }
    return static_cast<T>(raw);
  }

  static uint16_t ReadTableFieldOffset(std::ifstream& stream, uint64_t file_size,
                                       uint64_t table_pos, uint16_t field_index) {
    const int32_t vtable_soffset = ReadScalar<int32_t>(stream, file_size, table_pos);
    const int64_t vtable_pos_signed = static_cast<int64_t>(table_pos) - static_cast<int64_t>(vtable_soffset);
    if (vtable_pos_signed < 0 || static_cast<uint64_t>(vtable_pos_signed) > file_size) {
      throw std::runtime_error("Corrupt adapter FlatBuffer vtable offset.");
    }
    const uint64_t vtable_pos = static_cast<uint64_t>(vtable_pos_signed);
    const uint16_t vtable_size = ReadScalar<uint16_t>(stream, file_size, vtable_pos);
    if (vtable_size < 4 || vtable_size > file_size - vtable_pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer vtable size.");
    }
    const uint64_t slot_offset = 4 + static_cast<uint64_t>(field_index) * sizeof(uint16_t);
    if (slot_offset + sizeof(uint16_t) > vtable_size) {
      return 0;
    }
    const uint16_t field_rel = ReadScalar<uint16_t>(stream, file_size, vtable_pos + slot_offset);
    if (field_rel != 0 && field_rel > file_size - table_pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer field offset.");
    }
    return field_rel;
  }
};

}  // namespace

Adapter::Adapter(const char* adapter_file_path)
    // Keep adapter parameters CPU-backed so ORT copies them through the session's
    // data transfer manager, which supports both plugin and provider-bridge EPs.
    : adapter_{OrtLoraAdapter::Create(fs::path(adapter_file_path).c_str())},
      parameter_names_{AdapterFlatBufferMetadataReader::ReadParameterNames(
          std::filesystem::path{fs::path(adapter_file_path).c_str()})} {}

const OrtLoraAdapter* Adapter::AcquireRef() {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_
  // and therefore serializes all access to ref_count_.
  ref_count_++;
  return adapter_.get();
}

void Adapter::ReleaseRef() {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_.
  ref_count_--;
  if (ref_count_ < 0) {
    // Restore invariant so a caller catching the exception doesn't leave the
    // counter in a negative state that would trip later releases too.
    ref_count_++;
    throw std::runtime_error("Adapter ref count went negative.");
  }
}

int32_t Adapter::RefCount() const {
  // Private; only callable by Adapters (friend), which holds Adapters::mutex_.
  return ref_count_;
}

Adapters::Adapters(const Model*) {}

void Adapters::LoadAdapter(const char* adapter_file_path, const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (adapters_.find(adapter_name) != adapters_.end()) {
    throw std::runtime_error("Adapter already loaded: " + std::string{adapter_name});
  }

  adapters_.emplace(adapter_name, std::make_unique<Adapter>(adapter_file_path));
}

void Adapters::UnloadAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  // Check-and-erase must happen atomically with respect to AcquireAdapter /
  // ReleaseAdapter, which also acquire mutex_. This closes the TOCTOU window
  // where another thread could AcquireRef() between the RefCount() check and
  // the erase(), producing a use-after-free.
  if (adapter->second->RefCount() > 0) {
    throw std::runtime_error("Adapter still in use: " + std::string{adapter_name});
  }

  adapters_.erase(adapter);
}

const OrtLoraAdapter* Adapters::AcquireAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  return adapter->second->AcquireRef();
}

void Adapters::ReleaseAdapter(const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  adapter->second->ReleaseRef();
}

const OrtLoraAdapter* Adapters::GetAdapter(const std::string& adapter_name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  return adapter->second->Get();
}

std::pair<const OrtLoraAdapter*, std::unordered_set<std::string>> Adapters::AcquireAdapterWithParameterNames(
    const std::string& adapter_name) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  auto names = adapter->second->ParameterNames();
  return {adapter->second->AcquireRef(), std::move(names)};
}

}  // namespace Generators
