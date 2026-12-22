// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "paged_cache_graph.h"
#include "onnx_proto_field_reader.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Generators {
namespace {

using Field = ProtoFieldReader::Field;

struct Binding {
  std::string_view present;
  size_t slot;
  size_t layer;
  bool consumed{};
  bool produced{};
};

using Bindings = std::unordered_map<std::string_view, Binding>;

bool ReadName(ProtoFieldReader& reader, const Field& field, std::string& value) {
  return field.length_delimited && field.payload_size <= 65536 && reader.ReadPayload(field, value);
}

bool CheckGraph(std::istream& file, const Field& graph_field, std::string_view block_table,
                Bindings& bindings, const std::unordered_set<std::string_view>& present) {
  ProtoFieldReader graph{file, graph_field.payload_begin, graph_field.payload_begin + graph_field.payload_size};
  std::unordered_set<std::string> inputs, outputs, initializers, produced, static_scales;
  Field field;
  while (graph.Next(field)) {
    if (field.number == 15) return false;  // Sparse initializer names are nested.
    if (field.number != 1 && field.number != 5 && field.number != 11 && field.number != 12) continue;
    if (!field.length_delimited) return false;
    ProtoFieldReader entry{file, field.payload_begin, field.payload_begin + field.payload_size};
    Field item;
    if (field.number != 1) {
      std::string name;
      while (entry.Next(item)) {
        if (item.number == (field.number == 5 ? 8u : 1u) && !ReadName(entry, item, name)) return false;
      }
      if (entry.Failed() || name.empty()) return false;
      if (field.number == 5) {
        if (bindings.count(name) || present.count(name) || name == block_table) return false;
        initializers.insert(std::move(name));
      } else {
        auto& names = field.number == 11 ? inputs : outputs;
        if (!names.insert(std::move(name)).second) return false;
      }
      continue;
    }

    std::vector<std::string> node_inputs, node_outputs;
    std::string op, domain;
    while (entry.Next(item)) {
      switch (item.number) {
        case 1:
        case 2: {
          auto& names = item.number == 1 ? node_inputs : node_outputs;
          if (!ReadName(entry, item, names.emplace_back())) return false;
          break;
        }
        case 4:
        case 7:
          if (!ReadName(entry, item, item.number == 4 ? op : domain)) return false;
          break;
        case 5: {
          if (!item.length_delimited) return false;
          ProtoFieldReader attr{file, item.payload_begin, item.payload_begin + item.payload_size};
          Field attr_field;
          while (attr.Next(attr_field)) {
            if (attr_field.number == 6 || attr_field.number == 11) return false;  // Nested graph.
          }
          if (attr.Failed()) return false;
          break;
        }
        case 8:
          return false;  // Local function overload.
      }
    }
    if (entry.Failed() || op.empty() || op == "EPContext") return false;
    const auto input_is_set = [&](size_t i) {
      return i < node_inputs.size() && !node_inputs[i].empty();
    };
    const bool paged = domain == "com.microsoft" && op == "PagedAttention" &&
                       node_inputs.size() >= 8 && node_outputs.size() == 3 &&
                       node_inputs[7] == block_table && !input_is_set(10) &&
                       node_inputs.size() <= 17;
    if (paged) {
      if (input_is_set(14)) static_scales.insert(node_inputs[14]);
      if (input_is_set(15)) static_scales.insert(node_inputs[15]);
    }
    const Binding* key = nullptr;
    const Binding* value = nullptr;
    for (size_t i = 0; i < node_inputs.size(); ++i) {
      const auto& name = node_inputs[i];
      if (present.count(name)) return false;
      const auto it = bindings.find(name);
      if (it == bindings.end()) continue;
      auto& binding = it->second;
      if (!paged || i != binding.slot || binding.consumed || node_outputs[i - 2] != binding.present) return false;
      binding.consumed = true;
      (i == 3 ? key : value) = &binding;
    }
    if ((key || value) && (!key || !value || key->layer != value->layer)) return false;
    for (size_t i = 0; i < node_outputs.size(); ++i) {
      const auto& name = node_outputs[i];
      if (!name.empty()) produced.insert(name);
      if (bindings.count(name) || name == block_table) return false;
      if (!present.count(name)) continue;
      if (!paged || (i != 1 && i != 2)) return false;
      const auto it = bindings.find(node_inputs[i + 2]);
      if (it == bindings.end() || it->second.present != name || it->second.produced) return false;
      it->second.produced = true;
    }
  }
  return !graph.Failed() && inputs.count(std::string{block_table}) &&
         !outputs.count(std::string{block_table}) &&
         std::all_of(static_scales.begin(), static_scales.end(), [&](const std::string& name) {
           return initializers.count(name) && !inputs.count(name) && !outputs.count(name) && !produced.count(name);
         }) &&
         std::all_of(bindings.begin(), bindings.end(), [&](const auto& entry) {
           const auto& [past, b] = entry;
           return b.consumed && b.produced && inputs.count(std::string{past}) &&
                  outputs.count(std::string{b.present}) && !outputs.count(std::string{past}) &&
                  !inputs.count(std::string{b.present});
         });
}

}  // namespace

std::string ReadPagedCacheGraphFile(const std::filesystem::path& path) {
  // Keep the real graph path for ORT's symlink-aware external weight resolution.
  std::error_code ec;
  if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)) || ec) return {};

  // Large inline-weight models keep the normal ORT file loader.
  constexpr std::streamoff max_graph_bytes = 16 * 1024 * 1024;
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff length = file.tellg();
  if (!file || length <= 0 || length > max_graph_bytes) return {};
  std::string bytes(static_cast<size_t>(length), '\0');
  file.seekg(0);
  if (!file.read(bytes.data(), static_cast<std::streamsize>(length))) return {};
  return bytes;
}

bool HasIsolatedPagedCacheBindings(
    const std::string& model_bytes, std::string_view block_table,
    std::span<const std::pair<std::string, std::string>> keys,
    std::span<const std::pair<std::string, std::string>> values) {
  if (block_table.empty() || keys.empty() || keys.size() != values.size()) return false;
  Bindings bindings;
  std::unordered_set<std::string_view> present;
  for (const auto& [pairs, slot] : {std::pair{keys, size_t{3}}, std::pair{values, size_t{4}}}) {
    for (size_t layer = 0; layer < pairs.size(); ++layer) {
      const auto& [in, out] = pairs[layer];
      if (in.empty() || out.empty() || in == block_table || out == block_table ||
          !bindings.emplace(in, Binding{out, slot, layer}).second || !present.insert(out).second) return false;
    }
  }
  if (std::any_of(present.begin(), present.end(), [&](std::string_view out) { return bindings.count(out) != 0; }))
    return false;
  std::istringstream file{model_bytes, std::ios::binary};
  ProtoFieldReader model{file, 0, model_bytes.size()};
  Field field;
  bool checked = false;
  while (model.Next(field)) {
    if (field.number == 20 || field.number == 25) return false;  // Training or local functions.
    if (field.number != 7) continue;
    if (checked || !field.length_delimited || !CheckGraph(file, field, block_table, bindings, present)) return false;
    checked = true;
  }
  return checked && !model.Failed();
}

}  // namespace Generators
