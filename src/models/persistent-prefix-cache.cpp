// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "state-checkpoint.h"

#include <array>
#include <bit>
#include <fstream>
#include <random>

#ifndef _WIN32
#include <cerrno>
#include <sys/stat.h>
#endif

namespace Generators {
namespace {

constexpr size_t kTransferBytes = 1024 * 1024;
constexpr size_t kMaxPrefixTokens = 1024 * 1024;
constexpr size_t kMaxSchemaBytes = 16 * 1024 * 1024;
constexpr uint64_t kHashBasis = 14695981039346656037ull;
constexpr char kPayload[] = "checkpoint.bin";

std::array<uint8_t, 8> Encode(uint64_t value) {
  std::array<uint8_t, 8> bytes{};
  for (auto& byte : bytes) {
    byte = static_cast<uint8_t>(value);
    value >>= 8;
  }
  return bytes;
}

void Append(std::vector<uint8_t>& bytes, uint64_t value) {
  const auto encoded = Encode(value);
  bytes.insert(bytes.end(), encoded.begin(), encoded.end());
}

void Append(std::vector<uint8_t>& bytes, std::string_view value) {
  Append(bytes, value.size());
  bytes.insert(bytes.end(), value.begin(), value.end());
}

uint64_t Hash(uint64_t hash, std::span<const uint8_t> bytes) {
  // An accidental-corruption check, not authentication. Cache directories must be private.
  for (const auto byte : bytes) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  return hash;
}

bool Write(std::ostream& file, std::span<const uint8_t> bytes, uint64_t& hash) {
  hash = Hash(hash, bytes);
  return !!file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

bool Read(std::istream& file, std::span<uint8_t> bytes, uint64_t& hash) {
  if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) return false;
  hash = Hash(hash, bytes);
  return true;
}

bool ReadNumber(std::istream& file, uint64_t& value, uint64_t& hash) {
  std::array<uint8_t, 8> bytes{};
  if (!Read(file, bytes, hash)) return false;
  value = 0;
  for (size_t i = 0; i < bytes.size(); ++i) value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
  return true;
}

enum class Scalar : uint64_t { Bool = 1,
                               Int32 = 2 };

std::optional<Scalar> ScalarType(const std::any& value) {
  if (std::any_cast<bool>(&value)) return Scalar::Bool;
  if (std::any_cast<int32_t>(&value)) return Scalar::Int32;
  return std::nullopt;
}

bool Schema(const StateCheckpointCache::Entry& entry, std::string_view identity, size_t granularity,
            std::vector<uint8_t>& schema) {
  if (std::endian::native != std::endian::little || identity.empty() || identity.size() > 4096 ||
      entry.tokens.empty() || entry.tokens.size() > kMaxPrefixTokens ||
      entry.length != entry.tokens.size() || entry.length % granularity != 0 ||
      entry.group_count != 0 || entry.buffers.empty() || entry.binding_count != entry.buffers.size())
    return false;
  Append(schema, "OGA-CPU-KV-PREFIX");
  Append(schema, 1);  // Format and control-binding ABI version.
  Append(schema, identity);
  Append(schema, granularity);
  Append(schema, entry.compatibility.chunk_size);
  Append(schema, static_cast<uint64_t>(entry.compatibility.rope_regime));
  Append(schema, entry.tokens.size());
  for (const auto token : entry.tokens) Append(schema, std::bit_cast<uint32_t>(token));
  Append(schema, entry.buffers.size());
  for (const auto& buffer : entry.buffers) {
    const auto& layout = buffer.layout;
    if (buffer.group != 0 || buffer.first_position != 0 || buffer.rows != entry.length ||
        layout.kind != StateCheckpointLayout::Kind::Sequence || layout.axis != 2 ||
        layout.compression != 1 || layout.extra_rows != 0 || layout.clamp ||
        buffer.shape.size() != 4 || buffer.shape[0] != 1)
      return false;
    Append(schema, buffer.name);
    Append(schema, static_cast<uint64_t>(buffer.type));
    for (size_t axis = 0; axis < buffer.shape.size(); ++axis)
      Append(schema, axis == 2 ? entry.length : static_cast<uint64_t>(buffer.shape[axis]));
  }
  Append(schema, entry.values.size());
  for (const auto& value : entry.values) {
    const auto type = ScalarType(value);
    if (!type) return false;
    Append(schema, static_cast<uint64_t>(*type));
  }
  return schema.size() <= kMaxSchemaBytes;
}

std::unique_ptr<Tensor> Scratch(DeviceInterface* cpu, std::vector<uint8_t>& bytes) {
  auto tensor = std::make_unique<Tensor>(OrtValue::CreateTensor(
      cpu->GetAllocator().GetInfo(), bytes.data(), bytes.size(),
      std::array<int64_t, 1>{static_cast<int64_t>(bytes.size())}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8));
  tensor->p_device_ = cpu;
  return tensor;
}

struct StagingDirectory {
  std::filesystem::path path;
  ~StagingDirectory() {
    if (path.empty()) return;
    std::error_code error;
    std::filesystem::remove(path / kPayload, error);
    std::filesystem::remove(path, error);
  }

  bool Create(const std::filesystem::path& parent) {
    std::random_device random;
    for (size_t attempt = 0; attempt < 32; ++attempt) {
      const auto candidate = parent / ("oga-persistent-" + std::to_string(random()) + "-" + std::to_string(random()));
#ifdef _WIN32
      if (!std::filesystem::create_directory(candidate)) continue;
#else
      if (::mkdir(candidate.c_str(), S_IRWXU) != 0) {
        if (errno == EEXIST) continue;
        return false;
      }
#endif
      path = candidate;
      std::filesystem::permissions(path, std::filesystem::perms::owner_all,
                                   std::filesystem::perm_options::replace);
      return true;
    }
    return false;
  }
};

}  // namespace

bool StateCheckpointCache::Save(const std::filesystem::path& directory, std::string_view identity,
                                std::span<const int32_t> tokens, DeviceInterface* device,
                                Compatibility compatibility) {
  if (!device || device->GetType() != DeviceType::CPU) return false;
  const auto* indexed = entries_.Find(tokens, [&](const auto& entry) {
    return entry.checkpoint->compatibility == compatibility && entry.Tokens().size() == tokens.size();
  });
  if (!indexed) return false;
  const auto& entry = *indexed->checkpoint;
  std::vector<uint8_t> schema;
  if (!Schema(entry, identity, granularity_, schema)) return false;
  try {
    const auto destination = std::filesystem::absolute(directory);
    if (std::filesystem::exists(destination)) return false;
    StagingDirectory staging;
    if (!staging.Create(destination.parent_path())) return false;
    std::ofstream file{staging.path / kPayload, std::ios::binary};
    uint64_t hash = kHashBasis;
    if (!Write(file, schema, hash)) return false;
    for (const auto& value : entry.values) {
      const uint64_t number = ScalarType(value) == Scalar::Bool
                                  ? static_cast<uint64_t>(std::any_cast<bool>(value))
                                  : std::bit_cast<uint32_t>(std::any_cast<int32_t>(value));
      if (!Write(file, Encode(number), hash)) return false;
    }
    std::vector<uint8_t> scratch(std::min(kTransferBytes, entry.bytes));
    auto tensor = Scratch(device, scratch);
    for (size_t layer = 0; layer < entry.shapes.size(); ++layer) {
      const auto bytes = static_cast<size_t>(entry.shapes[layer][0]);
      for (size_t offset = 0; offset < bytes;) {
        const auto count = std::min(scratch.size(), bytes - offset);
        entry.Read(layer, offset, *tensor, 0, count);
        if (!Write(file, std::span{scratch}.first(count), hash)) return false;
        offset += count;
      }
    }
    const auto checksum = Encode(hash);
    file.write(reinterpret_cast<const char*>(checksum.data()), checksum.size());
    file.close();
    if (!file) return false;
    std::filesystem::rename(staging.path, destination);
    staging.path.clear();
    return true;
  } catch (const std::system_error&) {
    return false;
  }
}

bool StateCheckpointCache::Load(const std::filesystem::path& directory, std::string_view identity,
                                std::span<const int32_t> tokens, const StateCheckpointDescription& description,
                                DeviceInterface* device, size_t max_file_bytes, Compatibility compatibility) {
  if (!device || device->GetType() != DeviceType::CPU || tokens.empty() ||
      tokens.size() > kMaxPrefixTokens || tokens.size() % granularity_ != 0)
    return false;
  auto entry = std::make_shared<Entry>();
  entry->tokens.assign(tokens.begin(), tokens.end());
  entry->compatibility = compatibility;
  entry->exact_match_only = true;
  try {
    description.PrepareSnapshot(entry, tokens.size());
    std::vector<uint8_t> schema;
    if (!Schema(*entry, identity, granularity_, schema)) return false;
    const uint64_t overhead = static_cast<uint64_t>(schema.size()) + entry->values.size() * 8 + 8;
    if (overhead > max_file_bytes || entry->bytes > max_file_bytes - overhead) return false;
    const uint64_t file_bytes = overhead + entry->bytes;
    const auto payload = directory / kPayload;
    if (std::filesystem::file_size(payload) != file_bytes) return false;
    std::ifstream file{payload, std::ios::binary};
    uint64_t hash = kHashBasis;
    std::vector<uint8_t> saved_schema(schema.size());
    if (!Read(file, saved_schema, hash) || saved_schema != schema) return false;
    for (auto& value : entry->values) {
      uint64_t number{};
      if (!ReadNumber(file, number, hash)) return false;
      if (ScalarType(value) == Scalar::Bool) {
        if (number > 1) return false;
        value = number != 0;
      } else {
        if (number > std::numeric_limits<uint32_t>::max()) return false;
        value = std::bit_cast<int32_t>(static_cast<uint32_t>(number));
      }
    }
    bool loaded = false;
    entries_.TryPublish(metrics_, [&]() -> std::optional<IndexedEntry> {
      // Protect existing entries even if allocation succeeds but the record later fails validation.
      if (!storage_->Allocate(entry, device, component_, std::numeric_limits<size_t>::max(), true))
        return std::nullopt;
      std::vector<uint8_t> scratch(std::min(kTransferBytes, entry->bytes));
      auto tensor = Scratch(device, scratch);
      for (size_t layer = 0; layer < entry->shapes.size(); ++layer) {
        const auto bytes = static_cast<size_t>(entry->shapes[layer][0]);
        for (size_t offset = 0; offset < bytes;) {
          const auto count = std::min(scratch.size(), bytes - offset);
          if (!Read(file, std::span{scratch}.first(count), hash)) return std::nullopt;
          entry->Write(layer, offset, *tensor, 0, count);
          offset += count;
        }
      }
      uint64_t checksum{}, ignored = kHashBasis;
      if (!ReadNumber(file, checksum, ignored) || checksum != hash) return std::nullopt;
      entry->Flush();
      metrics_.registered_blocks += tokens.size() / granularity_;
      loaded = true;
      return IndexedEntry{entry};
    });
    if (!loaded && entry->state == PrefixSnapshotCache::State::Resident) storage_->Discard(*entry);
    return loaded;
  } catch (const std::system_error&) {
    return false;
  } catch (const std::logic_error&) {
    return false;
  } catch (const std::overflow_error&) {
    return false;
  }
}

}  // namespace Generators
