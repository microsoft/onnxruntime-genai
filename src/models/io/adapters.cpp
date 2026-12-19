// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <type_traits>
#include <vector>

#include "filesystem.h"
#include "generator/generators.h"
#include "models/io/adapters.h"
#include "models/model.h"

namespace Generators {

namespace {

// Reads parameter names from an ORT .onnx_adapter FlatBuffer ("TORT", schema onnxruntime.adapters.Adapter)
// by bulk-reading the parameter-offset vector once, caching vtable field offsets, and reading only each
// Parameter table's local header + name range (512-byte window) so interspersed tensor weights are skipped.
class AdapterFlatBufferMetadataReader {
 public:
  static std::unordered_set<std::string> ReadParameterNames(const fs::path& file_path) {
    AdapterFlatBufferMetadataReader reader{file_path};
    return reader.ParseParameterNames();
  }

 private:
  static constexpr size_t kWindowBytes = 512;
  static constexpr uint32_t kMaxAdapterParameters = 1u << 20;

  explicit AdapterFlatBufferMetadataReader(const fs::path& file_path)
      : stream_(file_path.open(std::ios::binary | std::ios::ate)), window_(kWindowBytes) {
    if (!stream_) {
      throw std::runtime_error("Failed to open adapter file: " + file_path.string());
    }
    const auto end_pos = stream_.tellg();
    if (end_pos < 8) {
      throw std::runtime_error("Invalid adapter file (too small): " + file_path.string());
    }
    if (static_cast<uint64_t>(end_pos) > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
      throw std::runtime_error("Adapter file exceeds addressable stream range: " + file_path.string());
    }
    file_size_ = static_cast<uint64_t>(end_pos);
  }

  std::unordered_set<std::string> ParseParameterNames() {
    char identifier[4]{};
    ReadBytes(4, identifier, sizeof(identifier));
    if (std::memcmp(identifier, "TORT", 4) != 0) {
      throw std::runtime_error("Invalid adapter file identifier.");
    }

    const uint32_t root_table_pos = ReadScalar<uint32_t>(0);
    // Adapter.parameters is field index 3 (after format_version, adapter_version, model_version).
    const uint16_t params_field_rel = ReadTableFieldOffset(root_table_pos, /*field_index=*/3);
    if (params_field_rel == 0) {
      return {};
    }

    const uint64_t params_field_pos = AddChecked(root_table_pos, params_field_rel);
    const uint32_t params_vec_uoffset = ReadScalar<uint32_t>(params_field_pos);
    const uint64_t params_vec_pos = AddChecked(params_field_pos, params_vec_uoffset);
    const uint32_t num_params = ReadScalar<uint32_t>(params_vec_pos);
    if (num_params == 0) {
      return {};
    }
    if (num_params > kMaxAdapterParameters) {
      throw std::runtime_error("Adapter parameter count exceeds limit.");
    }

    const uint64_t vec_items_pos = AddChecked(params_vec_pos, 4);
    const uint64_t vec_bytes = static_cast<uint64_t>(num_params) * sizeof(uint32_t);
    if (vec_bytes > file_size_ - vec_items_pos) {
      throw std::runtime_error("Corrupt adapter parameter vector bounds.");
    }

    // Read the contiguous parameter-offset vector in one sequential read so per-parameter
    // lookups do not jump back and forth to the vector header.
    std::vector<char> raw_offsets(static_cast<size_t>(vec_bytes));
    ReadExact(vec_items_pos, raw_offsets.data(), raw_offsets.size());

    std::unordered_set<std::string> names;
    names.reserve(num_params);
    for (uint32_t i = 0; i < num_params; ++i) {
      const uint64_t elem_offset_pos = vec_items_pos + static_cast<uint64_t>(i) * sizeof(uint32_t);
      const uint32_t param_uoffset = DecodeLittleEndian<uint32_t>(&raw_offsets[static_cast<size_t>(i) * 4]);
      const uint64_t param_table_pos = AddChecked(elem_offset_pos, param_uoffset);

      // Parameter.name is field index 0.
      const uint16_t name_field_rel = ReadTableFieldOffset(param_table_pos, /*field_index=*/0);
      if (name_field_rel == 0) {
        continue;
      }
      const uint64_t name_field_pos = AddChecked(param_table_pos, name_field_rel);
      const uint32_t str_uoffset = ReadScalar<uint32_t>(name_field_pos);
      const uint64_t str_pos = AddChecked(name_field_pos, str_uoffset);
      const uint32_t str_len = ReadScalar<uint32_t>(str_pos);
      const uint64_t str_chars_pos = AddChecked(str_pos, 4);
      if (str_len > file_size_ - str_chars_pos) {
        throw std::runtime_error("Corrupt adapter parameter name bounds.");
      }

      std::string name(str_len, '\0');
      if (str_len > 0) {
        ReadBytes(str_chars_pos, name.data(), str_len);
      }
      names.insert(std::move(name));
    }
    return names;
  }

  uint64_t AddChecked(uint64_t base, uint64_t delta) const {
    if (base > file_size_ || delta > file_size_ - base) {
      throw std::runtime_error("Corrupt adapter FlatBuffer offset.");
    }
    return base + delta;
  }

  void ReadExact(uint64_t pos, char* dest, size_t count) {
    if (pos > file_size_ || count > file_size_ - pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer read bounds.");
    }
    if (count == 0) {
      return;
    }
    stream_.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    stream_.read(dest, static_cast<std::streamsize>(count));
    if (!stream_ || static_cast<size_t>(stream_.gcount()) != count) {
      throw std::runtime_error("Failed reading adapter FlatBuffer metadata.");
    }
  }

  void ReadBytes(uint64_t pos, char* dest, size_t count) {
    if (pos > file_size_ || count > file_size_ - pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer read bounds.");
    }
    if (count == 0) {
      return;
    }
    if (window_len_ > 0 && pos >= window_pos_ && pos - window_pos_ <= window_len_ &&
        count <= window_len_ - static_cast<size_t>(pos - window_pos_)) {
      std::memcpy(dest, window_.data() + static_cast<size_t>(pos - window_pos_), count);
      return;
    }
    if (count > window_.size()) {
      ReadExact(pos, dest, count);
      return;
    }
    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(window_.size(), file_size_ - pos));
    ReadExact(pos, window_.data(), to_read);
    window_pos_ = pos;
    window_len_ = to_read;
    std::memcpy(dest, window_.data(), count);
  }

  template <typename T>
  static T DecodeLittleEndian(const char* buf) {
    static_assert(std::is_integral_v<T> && (sizeof(T) == 2 || sizeof(T) == 4));
    uint32_t raw = 0;
    for (size_t i = 0; i < sizeof(T); ++i) {
      raw |= static_cast<uint32_t>(static_cast<uint8_t>(buf[i])) << (i * 8);
    }
    return static_cast<T>(raw);
  }

  template <typename T>
  T ReadScalar(uint64_t pos) {
    char buf[sizeof(T)]{};
    ReadBytes(pos, buf, sizeof(T));
    return DecodeLittleEndian<T>(buf);
  }

  uint16_t ReadTableFieldOffset(uint64_t table_pos, uint16_t field_index) {
    const int32_t vtable_soffset = ReadScalar<int32_t>(table_pos);
    const int64_t vtable_pos_signed = static_cast<int64_t>(table_pos) - static_cast<int64_t>(vtable_soffset);
    if (vtable_pos_signed < 0 || static_cast<uint64_t>(vtable_pos_signed) > file_size_) {
      throw std::runtime_error("Corrupt adapter FlatBuffer vtable offset.");
    }
    const uint64_t vtable_pos = static_cast<uint64_t>(vtable_pos_signed);
    const std::pair<uint64_t, uint16_t> cache_key{vtable_pos, field_index};
    uint16_t field_rel = 0;
    if (const auto cached = vtable_field_cache_.find(cache_key); cached != vtable_field_cache_.end()) {
      field_rel = cached->second;
    } else {
      char hdr[2]{};
      ReadExact(vtable_pos, hdr, sizeof(hdr));
      const uint16_t vtable_size = DecodeLittleEndian<uint16_t>(hdr);
      if (vtable_size < 4 || vtable_size > file_size_ - vtable_pos) {
        throw std::runtime_error("Corrupt adapter FlatBuffer vtable size.");
      }
      const uint64_t slot_offset = 4 + static_cast<uint64_t>(field_index) * sizeof(uint16_t);
      if (slot_offset + sizeof(uint16_t) <= vtable_size) {
        char slot[2]{};
        ReadExact(vtable_pos + slot_offset, slot, sizeof(slot));
        field_rel = DecodeLittleEndian<uint16_t>(slot);
      }
      vtable_field_cache_.emplace(cache_key, field_rel);
    }
    if (field_rel != 0 && field_rel > file_size_ - table_pos) {
      throw std::runtime_error("Corrupt adapter FlatBuffer field offset.");
    }
    return field_rel;
  }

  std::ifstream stream_;
  uint64_t file_size_{0};
  std::vector<char> window_;
  uint64_t window_pos_{0};
  size_t window_len_{0};
  std::map<std::pair<uint64_t, uint16_t>, uint16_t> vtable_field_cache_;
};

}  // namespace

Adapter::Adapter(const char* adapter_file_path, bool collect_parameter_names) {
  const fs::path parsed_path{adapter_file_path};
  // Keep adapter parameters CPU-backed so ORT copies them through the session's
  // data transfer manager, which supports both plugin and provider-bridge EPs.
  adapter_ = OrtLoraAdapter::Create(parsed_path.c_str());
  if (collect_parameter_names) {
    parameter_names_ = AdapterFlatBufferMetadataReader::ReadParameterNames(parsed_path);
  }
}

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

Adapters::Adapters(const Model* model)
    : collect_parameter_names_{model != nullptr && model->config_ != nullptr &&
                               !model->config_->model.decoder.pipeline.empty()} {}

void Adapters::LoadAdapter(const char* adapter_file_path, const std::string& adapter_name) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (adapters_.find(adapter_name) != adapters_.end()) {
      throw std::runtime_error("Adapter already loaded: " + std::string{adapter_name});
    }
  }

  // Construct outside mutex_ so file mapping and FlatBuffer header reads do not block concurrent acquire/release.
  auto loaded_adapter = std::make_unique<Adapter>(adapter_file_path, collect_parameter_names_);

  std::lock_guard<std::mutex> lock(mutex_);
  if (adapters_.find(adapter_name) != adapters_.end()) {
    throw std::runtime_error("Adapter already loaded: " + std::string{adapter_name});
  }
  adapters_.emplace(adapter_name, std::move(loaded_adapter));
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
  if (!collect_parameter_names_) {
    throw std::runtime_error("Adapter parameter metadata was not collected for a non-pipeline model.");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto adapter = adapters_.find(adapter_name);
  if (adapter == adapters_.end()) {
    throw std::runtime_error("Adapter not found: " + std::string{adapter_name});
  }

  auto names = adapter->second->ParameterNames();
  return {adapter->second->AcquireRef(), std::move(names)};
}

void Adapters::ValidateNoParameterOverlap(const std::vector<std::string>& active_names,
                                          const std::string& candidate_name,
                                          const std::unordered_set<std::string>& candidate_params) const {
  if (!collect_parameter_names_) {
    throw std::runtime_error("Adapter parameter metadata was not collected for a non-pipeline model.");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& existing_name : active_names) {
    if (existing_name == candidate_name) {
      throw std::runtime_error("LoRA adapter is already active: " + candidate_name);
    }
    const auto it = adapters_.find(existing_name);
    if (it == adapters_.end()) {
      continue;
    }
    const auto& existing_params = it->second->ParameterNames();
    for (const auto& param : candidate_params) {
      if (existing_params.find(param) != existing_params.end()) {
        throw std::runtime_error("LoRA adapter '" + candidate_name + "' overlaps active adapter '" +
                                 existing_name + "' on parameter '" + param + "'.");
      }
    }
  }
}

}  // namespace Generators
