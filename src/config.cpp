// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
#include "generator/generators.h"
#include "models/env_utils.h"
#include "models/model_state_manifest.h"
#include "models/model_type.h"
#include "runtime_settings.h"
#include "json.h"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace Generators {

int64_t SafeDoubleToInt64(double x, std::string_view name);

namespace {

void InheritNamedStrings(const std::vector<Config::NamedString>& parent,
                         std::vector<Config::NamedString>& child) {
  for (const auto& parent_entry : parent) {
    const bool overridden = std::any_of(
        child.begin(), child.end(),
        [&parent_entry](const Config::NamedString& entry) {
          return entry.first == parent_entry.first;
        });
    if (!overridden) {
      child.push_back(parent_entry);
    }
  }
}

void InheritProviderOptions(const Config::SessionOptions& parent,
                            Config::SessionOptions& child) {
  if (child.providers.empty()) {
    child.providers = parent.providers;
  }

  for (const auto& parent_provider : parent.provider_options) {
    auto child_provider = std::find_if(
        child.provider_options.begin(), child.provider_options.end(),
        [&parent_provider](const Config::ProviderOptions& provider) {
          return provider.name == parent_provider.name;
        });
    if (child_provider == child.provider_options.end()) {
      child.provider_options.push_back(parent_provider);
      continue;
    }

    if (!child_provider->device_filtering_options) {
      child_provider->device_filtering_options = parent_provider.device_filtering_options;
    }
    for (const auto& parent_option : parent_provider.options) {
      const bool overridden = std::any_of(
          child_provider->options.begin(), child_provider->options.end(),
          [&parent_option](const Config::NamedString& option) {
            return option.first == parent_option.first;
          });
      if (!overridden) {
        child_provider->options.push_back(parent_option);
      }
    }
  }
}

void InheritSessionOptions(const Config::SessionOptions& parent,
                           Config::SessionOptions& child) {
  std::optional<std::string> child_cuda_graph_entry;
  for (auto it = child.config_entries.rbegin(); it != child.config_entries.rend(); ++it) {
    if (it->first == "ep.cuda.enable_cuda_graph") {
      child_cuda_graph_entry = it->second;
      break;
    }
  }
  const bool child_cuda_graph_option = std::any_of(
      child.provider_options.begin(), child.provider_options.end(), [](const Config::ProviderOptions& provider) {
        return provider.name == "cuda" &&
               std::any_of(provider.options.begin(), provider.options.end(), [](const Config::NamedString& option) {
                 return option.first == "enable_cuda_graph";
               });
      });

  if (!child.intra_op_num_threads) child.intra_op_num_threads = parent.intra_op_num_threads;
  if (!child.inter_op_num_threads) child.inter_op_num_threads = parent.inter_op_num_threads;
  if (!child.enable_cpu_mem_arena) child.enable_cpu_mem_arena = parent.enable_cpu_mem_arena;
  if (!child.enable_mem_pattern) child.enable_mem_pattern = parent.enable_mem_pattern;
  if (!child.use_deterministic_compute) child.use_deterministic_compute = parent.use_deterministic_compute;
  if (!child.log_id) child.log_id = parent.log_id;
  if (!child.log_severity_level) child.log_severity_level = parent.log_severity_level;
  if (!child.log_verbosity_level) child.log_verbosity_level = parent.log_verbosity_level;
  if (!child.enable_profiling) child.enable_profiling = parent.enable_profiling;
  // custom_ops_library and custom_ops_libraries form one setting: the child inherits both only when it sets neither.
  // Because custom_ops_libraries is stored as a vector, an explicit `"custom_ops_libraries": []` leaves it empty and
  // still inherits the parent's custom-op libraries unless custom_ops_library is set.
  if (!child.custom_ops_library && child.custom_ops_libraries.empty()) {
    child.custom_ops_library = parent.custom_ops_library;
    child.custom_ops_libraries = parent.custom_ops_libraries;
  }
  if (!child.graph_optimization_level) child.graph_optimization_level = parent.graph_optimization_level;
  InheritNamedStrings(parent.config_entries, child.config_entries);
  InheritProviderOptions(parent, child);
  if (child_cuda_graph_option && !child_cuda_graph_entry) {
    child.config_entries.erase(
        std::remove_if(child.config_entries.begin(), child.config_entries.end(),
                       [](const Config::NamedString& entry) {
                         return entry.first == "ep.cuda.enable_cuda_graph";
                       }),
        child.config_entries.end());
  } else if (child_cuda_graph_entry && !child_cuda_graph_option) {
    for (auto& provider : child.provider_options) {
      if (provider.name != "cuda") continue;
      bool found = false;
      for (auto& option : provider.options) {
        if (option.first == "enable_cuda_graph") {
          option.second = *child_cuda_graph_entry;
          found = true;
        }
      }
      if (!found) provider.options.emplace_back("enable_cuda_graph", *child_cuda_graph_entry);
    }
  }
}

}  // namespace

void InheritSessionOptionsFromParent(const Config::SessionOptions& parent, Config::SessionOptions& child) {
  InheritSessionOptions(parent, child);
}

std::unique_ptr<Config> CreateMtpDecoderConfig(const Config& config) {
  const auto& mtp = config.model.mtp;
  if (!mtp.enabled) {
    throw std::runtime_error("model.mtp is disabled by model.mtp.enabled.");
  }
  if (mtp.filename.empty()) {
    throw std::runtime_error("model.mtp.filename is required to create an MTP decoder.");
  }
  if (mtp.num_hidden_layers != 1) {
    throw std::runtime_error("model.mtp.num_hidden_layers must be 1.");
  }
  if (mtp.num_key_value_heads <= 0 || mtp.head_size <= 0) {
    throw std::runtime_error("model.mtp KV head count and head size must be positive.");
  }
  if (config.model.decoder.hidden_size <= 0) {
    throw std::runtime_error("model.decoder.hidden_size must be positive to create an MTP decoder.");
  }

  auto projected = std::make_unique<Config>(config);
  auto& decoder = projected->model.decoder;
  decoder.filename = mtp.filename;
  // The MTP head binds its own native unquantized cache, not the target's KV format or overrides.
  decoder.kv_cache.reset();
  if (mtp.session_options) {
    Config::SessionOptions inherited_parent = config.model.decoder.session_options;
    decoder.session_options = *mtp.session_options;
    InheritSessionOptions(inherited_parent, decoder.session_options);
  }
  if (mtp.run_options) {
    decoder.run_options = *mtp.run_options;
    if (config.model.decoder.run_options) {
      InheritNamedStrings(*config.model.decoder.run_options, *decoder.run_options);
    }
  }
  // An empty MTP list intentionally disables sharing the main decoder's initializers.
  decoder.shared_initializers = mtp.shared_initializers;
  decoder.gguf_initializers = mtp.gguf_initializers;
  if (mtp.index_share.enabled || mtp.index_share.base_capacity != 0) {
    if (mtp.index_share.indices_input.empty() || mtp.index_share.counts_input.empty() ||
        mtp.index_share.indices_output.empty() || mtp.index_share.counts_output.empty() ||
        mtp.index_share.status_output.empty() ||
        mtp.index_share.base_capacity <= 0 || mtp.index_share.max_draft_tokens < 1 ||
        mtp.index_share.max_draft_tokens > 7 ||
        mtp.index_share.base_capacity > std::numeric_limits<int>::max() - mtp.index_share.max_draft_tokens + 1) {
      throw std::runtime_error("MTP IndexShare requires complete selection metadata.");
    }
  }
  decoder.num_hidden_layers = mtp.num_hidden_layers;
  decoder.num_key_value_heads = mtp.num_key_value_heads;
  decoder.head_size = mtp.head_size;

  decoder.inputs.input_ids = mtp.inputs.input_ids;
  // The head has no selected-logits input contract; target-only row selection must not leak into
  // its one-row projection even when the target uses an indexed LM head.
  decoder.inputs.logits_indices.clear();
  decoder.inputs.hidden_states = mtp.inputs.hidden_states;
  decoder.inputs.position_ids = mtp.inputs.position_ids;
  decoder.inputs.rotary_position_ids = mtp.inputs.rotary_position_ids;
  decoder.inputs.past_key_names = mtp.inputs.past_key_names;
  decoder.inputs.past_value_names = mtp.inputs.past_value_names;
  decoder.inputs.past_indexer_names = mtp.inputs.past_indexer_names;
  decoder.inputs.past_sequence_length = mtp.inputs.past_sequence_length;
  decoder.inputs.logits_indices = mtp.inputs.logits_indices;
  // The projection starts from a copy of the target config, so a per-token quantized target would
  // otherwise leak its scale name templates into the head. The head is always an unquantized
  // full-attention layer and declares no scale tensors, so clear them: leaving them in place would
  // make PagedKeyValueCacheBytesPerBlock() and CacheManager::Create() look up the target's scale
  // tensor names in the head's own session.
  decoder.inputs.past_key_scale_names.clear();
  decoder.inputs.past_value_scale_names.clear();
  decoder.outputs.logits = mtp.outputs.logits;
  decoder.outputs.hidden_states = mtp.outputs.hidden_states;
  decoder.outputs.present_key_names = mtp.outputs.present_key_names;
  decoder.outputs.present_value_names = mtp.outputs.present_value_names;
  decoder.outputs.present_indexer_names = mtp.outputs.present_indexer_names;
  decoder.outputs.present_key_scale_names.clear();
  decoder.outputs.present_value_scale_names.clear();

  // The MTP graph is one decoder layer. Paged-attention metadata and block-table names are
  // deliberately inherited above; fixed recurrent state and a main-model sliding window are not.
  decoder.layer_types.assign(static_cast<size_t>(mtp.num_hidden_layers), "full_attention");
  decoder.conv_cache_size = 0;
  decoder.sliding_window.reset();
  decoder.state_update_capacity = 0;
  decoder.allow_zero_selected_logits = false;
  if (!mtp.inputs.past_indexer_names.empty() ||
      !mtp.outputs.present_indexer_names.empty()) {
    if (mtp.inputs.past_indexer_names.empty() ||
        mtp.outputs.present_indexer_names.empty() ||
        !decoder.state_groups) {
      throw std::runtime_error(
          "MTP indexer state requires matching input/output templates and a target fixed_indexer group.");
    }
    const auto indexer = std::find_if(
        decoder.state_groups->begin(), decoder.state_groups->end(),
        [](const Config::Model::Decoder::StateGroup& group) {
          return group.kind == Config::Model::Decoder::StateGroupKind::FixedIndexer;
        });
    if (indexer == decoder.state_groups->end() || !indexer->state_update) {
      throw std::runtime_error(
          "MTP indexer state requires the target fixed_indexer state_update contract.");
    }
    auto projected_indexer = *indexer;
    projected_indexer.layer_ids = {0};
    // Chained head runs consume full present state. Compact replay is reserved for the target's
    // verify transaction, which captures a whole speculative block in one invocation.
    projected_indexer.state_update->enabled = false;
    decoder.state_groups = std::vector<Config::Model::Decoder::StateGroup>{
        {Config::Model::Decoder::StateGroupKind::PagedKeyValue, {0}, std::nullopt},
        std::move(projected_indexer)};
  } else {
    decoder.state_groups.reset();
  }
  decoder.pipeline.clear();
  // A chained draft feeds every stage the previous stage's hidden states, so the head must emit its
  // own hidden states. Record that before clearing the MTP section the demand was inferred from.
  projected->engine.hidden_states_output_required = true;
  projected->model.engram = {};
  projected->model.mtp = {};
  return projected;
}

// Normalizes historical casings, short aliases, and full ORT names (e.g.
// "CUDAExecutionProvider") to the canonical dispatch-table name; unknown names pass through.
std::string_view NormalizeProviderName(std::string_view name) {
  std::string lower_name(name);
  std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), [](unsigned char c) { return static_cast<unsigned char>(std::tolower(c)); });
  // Strip the shared "ExecutionProvider" suffix so full ORT names normalize like the aliases.
  constexpr std::string_view kEpSuffix = "executionprovider";
  if (lower_name.size() > kEpSuffix.size() &&
      lower_name.compare(lower_name.size() - kEpSuffix.size(), kEpSuffix.size(), kEpSuffix) == 0) {
    lower_name.resize(lower_name.size() - kEpSuffix.size());
  }
  if (lower_name == "cpu") {
    return "CPU";
  } else if (lower_name == "cuda") {
    return "cuda";
  } else if (lower_name == "qnn") {
    return "QNN";
  } else if (lower_name == "webgpu") {
    return "WebGPU";
  } else if (lower_name == "dml") {
    return "DML";
  } else if (lower_name == "openvino") {
    return "OpenVINO";
  } else if (lower_name == "vitisai") {
    return "VitisAI";
  } else if (lower_name == "ryzenai") {
    return "RyzenAI";
  } else if (lower_name == "nvtensorrtrtx") {
    return "NvTensorRtRtx";
  } else if (lower_name == "amdgpu" ||
             lower_name == "amdgpuexecutionprovider") {
    // Accept canonical and catalog forms, all route to AMDGPU.
    return "AMDGPU";
  }
  return name;  // Return name unchanged
}

ONNXTensorElementDataType TranslateTensorType(std::string_view value) {
  if (value == "float32") {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  if (value == "float16") {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  }
  throw std::runtime_error("Invalid tensor type: " + std::string(value));
}

OrtHardwareDeviceType ParseHardwareDeviceType(std::string_view value) {
  std::string lower_value(value);
  std::transform(lower_value.begin(), lower_value.end(), lower_value.begin(),
                 [](unsigned char c) { return static_cast<unsigned char>(std::tolower(c)); });
  if (lower_value == "cpu") {
    return OrtHardwareDeviceType_CPU;
  } else if (lower_value == "gpu") {
    return OrtHardwareDeviceType_GPU;
  } else if (lower_value == "npu") {
    return OrtHardwareDeviceType_NPU;
  } else {
    throw std::runtime_error("Unsupported hardware device type: " + std::string(value));
  }
}

struct NamedStrings_Element : JSON::Element {
  explicit NamedStrings_Element(std::vector<Config::NamedString>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_.emplace_back(name, JSON::Get<std::string_view>(value));
  }

 private:
  std::vector<Config::NamedString>& v_;
};

struct Int_Array_Element : JSON::Element {
  explicit Int_Array_Element(std::vector<int>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_.emplace_back(SafeDoubleToInt(JSON::Get<double>(value), name));
  }

 private:
  std::vector<int>& v_;
};

struct DeviceFilteringOptions_Element : JSON::Element {
  explicit DeviceFilteringOptions_Element(Config::DeviceFilteringOptions& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "hardware_device_type") {
      v_.hardware_device_type = ParseHardwareDeviceType(JSON::Get<std::string_view>(value));
    } else if (name == "hardware_device_id") {
      v_.hardware_device_id = static_cast<uint32_t>(JSON::Get<double>(value));
    } else if (name == "hardware_vendor_id") {
      v_.hardware_vendor_id = static_cast<uint32_t>(JSON::Get<double>(value));
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::DeviceFilteringOptions& v_;
};

struct ProviderOptions_Element : JSON::Element {
  explicit ProviderOptions_Element(Config::ProviderOptions& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    // An overlay (runtime profile or Config::Overlay) re-enters an existing provider entry: a key it sets replaces
    // the earlier value instead of adding a duplicate, so every consumer sees the same (last) value.
    const auto new_value = JSON::Get<std::string_view>(value);
    for (auto& [key, existing] : v_.options) {
      if (key == name) {
        existing = new_value;
        return;
      }
    }
    v_.options.emplace_back(name, new_value);
  }

  JSON::Element& OnObject(std::string_view name) override {
    if (name == "device_filtering_options") {
      v_.device_filtering_options = Config::DeviceFilteringOptions{};
      device_filtering_options_element_ = std::make_unique<DeviceFilteringOptions_Element>(*v_.device_filtering_options);
      return *device_filtering_options_element_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::ProviderOptions& v_;
  std::unique_ptr<DeviceFilteringOptions_Element> device_filtering_options_element_;
};

struct ProviderOptionsObject_Element : JSON::Element {
  explicit ProviderOptionsObject_Element(std::vector<Config::ProviderOptions>& v) : v_{v} {}

  JSON::Element& OnObject(std::string_view name) override {
    for (auto& v : v_) {
      if (v.name == name) {
        options_element_ = std::make_unique<ProviderOptions_Element>(v);
        return *options_element_;
      }
    }

    auto& options = v_.emplace_back();
    options.name = name;
    options_element_ = std::make_unique<ProviderOptions_Element>(options);
    return *options_element_;
  }

 private:
  std::vector<Config::ProviderOptions>& v_;
  std::unique_ptr<ProviderOptions_Element> options_element_;
};

struct ProviderOptionsArray_Element : JSON::Element {
  explicit ProviderOptionsArray_Element(std::vector<Config::ProviderOptions>& v) : v_{v} {}

  JSON::Element& OnObject(std::string_view name) override { return object_; }

  void OnComplete(bool /*empty*/) override {
    // For backwards compatibility turn our old names like 'qnn' into 'QNN', and 'webgpu' to 'WebGPU'
    for (auto& v : v_) {
      v.name = NormalizeProviderName(v.name);
    }
  }

 private:
  std::vector<Config::ProviderOptions>& v_;
  ProviderOptionsObject_Element object_{v_};
};

GraphOptimizationLevel GetGraphOptimizationLevel(std::string_view name) {
  if (name == "ORT_DISABLE_ALL") {
    return ORT_DISABLE_ALL;
  } else if (name == "ORT_ENABLE_BASIC") {
    return ORT_ENABLE_BASIC;
  } else if (name == "ORT_ENABLE_EXTENDED") {
    return ORT_ENABLE_EXTENDED;
  } else if (name == "ORT_ENABLE_ALL") {
    return ORT_ENABLE_ALL;
  } else {
    throw std::runtime_error("Unrecognized value:" + std::string(name));
  }
}

// Appends parsed string elements to `v`; an empty array leaves `v` unchanged.
struct StringArray_Element : JSON::Element {
  explicit StringArray_Element(std::vector<std::string>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_.push_back(std::string{JSON::Get<std::string_view>(value)});
  }

 private:
  std::vector<std::string>& v_;
};

struct SessionOptions_Element : JSON::Element {
  explicit SessionOptions_Element(Config::SessionOptions& v) : v_{v} {}

  // The typed options handled here are listed in IsTypedSessionOptionName; keep the two in sync.
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "log_id") {
      v_.log_id = JSON::Get<std::string_view>(value);
    } else if (name == "enable_profiling") {
      v_.enable_profiling = JSON::Get<std::string_view>(value);
    } else if (name == "intra_op_num_threads") {
      v_.intra_op_num_threads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "inter_op_num_threads") {
      v_.inter_op_num_threads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "log_severity_level") {
      v_.log_severity_level = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "log_verbosity_level") {
      v_.log_verbosity_level = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "enable_cpu_mem_arena") {
      v_.enable_cpu_mem_arena = JSON::Get<bool>(value);
    } else if (name == "enable_mem_pattern") {
      v_.enable_mem_pattern = JSON::Get<bool>(value);
    } else if (name == "use_deterministic_compute") {
      v_.use_deterministic_compute = JSON::Get<bool>(value);
    } else if (name == "graph_optimization_level") {
      v_.graph_optimization_level = GetGraphOptimizationLevel(JSON::Get<std::string_view>(value));
    } else if (name == "custom_ops_library") {
      v_.custom_ops_library = JSON::Get<std::string_view>(value);
    } else if (name == "custom_ops_libraries") {
      throw std::runtime_error("custom_ops_libraries must be an array of strings");
    } else {
      // Session options that are set with AddConfigEntry
      v_.config_entries.emplace_back(name, JSON::Get<std::string_view>(value));
    }
  }

  JSON::Element& OnArray(std::string_view name) override {
    if (name == "provider_options") {
      return provider_options_;
    }
    if (name == "custom_ops_libraries") {
      // Overlays append to custom_ops_libraries (and [] leaves existing entries unchanged), matching config_entries
      // and provider_options.
      return custom_ops_libraries_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::SessionOptions& v_;
  ProviderOptionsArray_Element provider_options_{v_.provider_options};
  StringArray_Element custom_ops_libraries_{v_.custom_ops_libraries};
};

struct RunOptions_Element : JSON::Element {
  explicit RunOptions_Element(Config::RunOptions& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    // Run options that are set with AddConfigEntry
    v_.emplace_back(name, JSON::Get<std::string_view>(value));
  }

 private:
  Config::RunOptions& v_;
};

struct EncoderInputs_Element : JSON::Element {
  explicit EncoderInputs_Element(Config::Model::Encoder::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "inputs_embeds") {
      v_.embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "attention_mask") {
      v_.attention_mask = JSON::Get<std::string_view>(value);
    } else if (name == "position_ids") {
      v_.position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "audio_features") {
      v_.audio_features = JSON::Get<std::string_view>(value);
    } else if (name == "input_lengths") {
      v_.input_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_channel") {
      v_.cache_last_channel = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_time") {
      v_.cache_last_time = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_channel_len") {
      v_.cache_last_channel_len = JSON::Get<std::string_view>(value);
    } else if (name == "lang_id") {
      v_.lang_id = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Encoder::Inputs& v_;
};

struct EncoderOutputs_Element : JSON::Element {
  explicit EncoderOutputs_Element(Config::Model::Encoder::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "encoder_hidden_states") {
      v_.hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "encoder_outputs") {
      v_.encoder_outputs = JSON::Get<std::string_view>(value);
    } else if (name == "output_lengths") {
      v_.output_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_channel_next") {
      v_.cache_last_channel_next = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_time_next") {
      v_.cache_last_time_next = JSON::Get<std::string_view>(value);
    } else if (name == "cache_last_channel_len_next") {
      v_.cache_last_channel_len_next = JSON::Get<std::string_view>(value);
    } else if (name == "cross_present_key_names") {
      v_.cross_present_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "cross_present_value_names") {
      v_.cross_present_value_names = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Encoder::Outputs& v_;
};

struct DecoderInputs_Element : JSON::Element {
  explicit DecoderInputs_Element(Config::Model::Decoder::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "inputs_embeds") {
      v_.embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "engram_embeddings") {
      v_.engram_embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "rotary_position_ids") {
      v_.rotary_position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "attention_mask") {
      v_.attention_mask = JSON::Get<std::string_view>(value);
    } else if (name == "position_ids") {
      v_.position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_names") {
      v_.past_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_value_names") {
      v_.past_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_indexer_names") {
      v_.past_indexer_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_scale_names") {
      v_.past_key_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_value_scale_names") {
      v_.past_value_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_names") {
      v_.past_names = JSON::Get<std::string_view>(value);
    } else if (name == "cross_past_key_names") {
      v_.cross_past_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "cross_past_value_names") {
      v_.cross_past_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_sequence_length") {
      v_.past_sequence_length = JSON::Get<std::string_view>(value);
    } else if (name == "current_sequence_length") {
      v_.current_sequence_length = JSON::Get<std::string_view>(value);
    } else if (name == "total_sequence_length") {
      v_.total_sequence_length = JSON::Get<std::string_view>(value);
    } else if (name == "encoder_hidden_states") {
      v_.encoder_hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "encoder_attention_mask") {
      v_.encoder_attention_mask = JSON::Get<std::string_view>(value);
    } else if (name == "rnn_states_prev") {
      v_.rnn_prev_states = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_values_length") {
      v_.past_key_values_length = JSON::Get<std::string_view>(value);
    } else if (name == "cache_indirection") {
      v_.cache_indirection = JSON::Get<std::string_view>(value);
    } else if (name == "cache_write_indices") {
      v_.cache_write_indices = JSON::Get<std::string_view>(value);
    } else if (name == "cumulative_sequence_lengths") {
      v_.cumulative_sequence_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "past_sequence_lengths") {
      v_.past_sequence_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "block_table") {
      v_.block_table = JSON::Get<std::string_view>(value);
    } else if (name == "block_table_windowed") {
      v_.block_table_windowed = JSON::Get<std::string_view>(value);
    } else if (name == "attention_metadata") {
      v_.attention_metadata = JSON::Get<std::string_view>(value);
    } else if (name == "logits_indices") {
      v_.logits_indices = JSON::Get<std::string_view>(value);
    } else if (name == "past_conv_names") {
      v_.past_conv_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_recurrent_names") {
      v_.past_recurrent_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_ple_token_names") {
      v_.past_ple_token_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_ple_conv_names") {
      v_.past_ple_conv_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_indexer_kv_buffer_names") {
      v_.past_indexer_kv_buffer_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_indexer_state_lengths_names") {
      v_.past_indexer_state_lengths_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_capture_count") {
      v_.state_update_capture_count = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_active") {
      v_.state_update_active = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_pending_count") {
      v_.state_update_pending_count = JSON::Get<std::string_view>(value);
    } else if (name == "past_state_update_conv_value_names") {
      v_.past_state_update_conv_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_state_update_recurrent_capsule_names") {
      v_.past_state_update_recurrent_capsule_names = JSON::Get<std::string_view>(value);
    } else if (name == "hidden_states") {
      v_.hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "targets") {
      v_.targets = JSON::Get<std::string_view>(value);
    } else if (name == "lstm_hidden_state") {
      v_.lstm_hidden_state = JSON::Get<std::string_view>(value);
    } else if (name == "lstm_cell_state") {
      v_.lstm_cell_state = JSON::Get<std::string_view>(value);
    } else if (name == "per_layer_inputs") {
      v_.per_layer_inputs = JSON::Get<std::string_view>(value);
    } else if (name == "targets_length") {
      v_.targets_length = JSON::Get<std::string_view>(value);
    } else if (name == "tree_parent_ids") {
      v_.tree_parent_ids = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Decoder::Inputs& v_;
};

struct DecoderOutputs_Element : JSON::Element {
  explicit DecoderOutputs_Element(Config::Model::Decoder::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "logits") {
      v_.logits = JSON::Get<std::string_view>(value);
    } else if (name == "present_key_names") {
      v_.present_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_value_names") {
      v_.present_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_indexer_names") {
      v_.present_indexer_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_indexer_value_names") {
      v_.state_update_indexer_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_indexer_row_names") {
      v_.state_update_indexer_row_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_key_scale_names") {
      v_.present_key_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_value_scale_names") {
      v_.present_value_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_names") {
      v_.present_names = JSON::Get<std::string_view>(value);
    } else if (name == "output_cross_qk_names") {
      v_.output_cross_qk_names = JSON::Get<std::string_view>(value);
    } else if (name == "rnn_states") {
      v_.rnn_states = JSON::Get<std::string_view>(value);
    } else if (name == "present_conv_names") {
      v_.present_conv_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_recurrent_names") {
      v_.present_recurrent_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_ple_token_names") {
      v_.present_ple_token_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_ple_conv_names") {
      v_.present_ple_conv_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_indexer_kv_buffer_names") {
      v_.present_indexer_kv_buffer_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_indexer_state_lengths_names") {
      v_.present_indexer_state_lengths_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_conv_value_names") {
      v_.state_update_conv_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_recurrent_capsule_names") {
      v_.state_update_recurrent_capsule_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_ple_token_names") {
      v_.state_update_ple_token_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_ple_conv_value_names") {
      v_.state_update_ple_conv_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "state_update_indexer_names") {
      v_.state_update_indexer_names = JSON::Get<std::string_view>(value);
    } else if (name == "hidden_states") {
      v_.hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "aux_hidden_states") {
      v_.aux_hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "outputs") {
      v_.outputs = JSON::Get<std::string_view>(value);
    } else if (name == "lstm_hidden_state") {
      v_.lstm_hidden_state = JSON::Get<std::string_view>(value);
    } else if (name == "lstm_cell_state") {
      v_.lstm_cell_state = JSON::Get<std::string_view>(value);
    } else if (name == "outputs_length") {
      v_.outputs_length = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Decoder::Outputs& v_;
};

struct IntArray_Element : JSON::Element {
  explicit IntArray_Element(std::vector<int>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_.push_back(SafeDoubleToInt(JSON::Get<double>(value), name));
  }

 private:
  std::vector<int>& v_;
};

struct Int64Array_Element : JSON::Element {
  explicit Int64Array_Element(std::vector<int64_t>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_.push_back(SafeDoubleToInt64(JSON::Get<double>(value), name));
  }

 private:
  std::vector<int64_t>& v_;
};

struct SharedInitializer_Element : JSON::Element {
  explicit SharedInitializer_Element(Config::Model::SharedInitializer& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "name") {
      v_.name = JSON::Get<std::string_view>(value);
    } else if (name == "data_file") {
      v_.data_file = JSON::Get<std::string_view>(value);
    } else if (name == "offset") {
      v_.offset = JSON::Get<std::string_view>(value);
    } else if (name == "length") {
      v_.length = JSON::Get<std::string_view>(value);
    } else if (name == "data_type") {
      v_.data_type = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnArray(std::string_view name) override {
    if (name == "shape") {
      return shape_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::SharedInitializer& v_;
  Int64Array_Element shape_{v_.shape};
};

struct SharedInitializers_Element : JSON::Element {
  explicit SharedInitializers_Element(std::vector<Config::Model::SharedInitializer>& v) : v_{v} {}

  Element& OnObject(std::string_view /*name*/) override {
    auto& initializer = v_.emplace_back();
    element_ = std::make_unique<SharedInitializer_Element>(initializer);
    return *element_;
  }

 private:
  std::vector<Config::Model::SharedInitializer>& v_;
  std::unique_ptr<SharedInitializer_Element> element_;
};

struct GgufTensorMapping_Element : JSON::Element {
  explicit GgufTensorMapping_Element(Config::Model::GgufTensorMapping& v) : v_{v} {}

  // The ONNX initializer name is this object's key in "tensors", so it is not a field.
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "gguf_name") {
      v_.gguf_name = JSON::Get<std::string_view>(value);
    } else if (name == "file") {
      v_.file = JSON::Get<std::string_view>(value);
    } else if (name == "data_type") {
      v_.data_type = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "share") {
      v_.share = JSON::Get<bool>(value);
      v_.has_share = true;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnArray(std::string_view name) override {
    if (name == "shape") {
      v_.has_shape = true;
      return shape_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::GgufTensorMapping& v_;
  Int64Array_Element shape_{v_.shape};
};

struct GgufTensorsObject_Element : JSON::Element {
  explicit GgufTensorsObject_Element(std::vector<Config::Model::GgufTensorMapping>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    auto& entry = v_.emplace_back();
    entry.onnx_name = std::string{name};
    entry.gguf_name = std::string{JSON::Get<std::string_view>(value)};
  }

  Element& OnObject(std::string_view name) override {
    auto& entry = v_.emplace_back();
    entry.onnx_name = std::string{name};
    element_ = std::make_unique<GgufTensorMapping_Element>(entry);
    return *element_;
  }

 private:
  std::vector<Config::Model::GgufTensorMapping>& v_;
  std::unique_ptr<GgufTensorMapping_Element> element_;
};

struct GgufFilesArray_Element : JSON::Element {
  explicit GgufFilesArray_Element(std::vector<std::string>& v) : v_{v} {}

  void OnValue(std::string_view /*name*/, JSON::Value value) override {
    v_.emplace_back(JSON::Get<std::string_view>(value));
  }

 private:
  std::vector<std::string>& v_;
};

struct GgufInitializers_Element : JSON::Element {
  explicit GgufInitializers_Element(Config::Model::GgufInitializers& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "config_file") {
      v_.config_file = JSON::Get<std::string_view>(value);
    } else if (name == "share") {
      v_.share = JSON::Get<bool>(value);
      v_.has_share = true;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "tensors") {
      return tensors_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "files") {
      return files_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::GgufInitializers& v_;
  GgufFilesArray_Element files_{v_.files};
  GgufTensorsObject_Element tensors_{v_.tensors};
};

struct GgufInitializersRoot_Element : JSON::Element {
  explicit GgufInitializersRoot_Element(Config::Model::GgufInitializers& v) : inner_{v} {}

  Element& OnObject(std::string_view /*name*/) override { return inner_; }

 private:
  GgufInitializers_Element inner_;
};

using DecoderStateGroup = Config::Model::Decoder::StateGroup;
using DecoderStateGroupKind = Config::Model::Decoder::StateGroupKind;
using DecoderStateUpdate = Config::Model::Decoder::StateUpdate;

struct StateUpdate_Element : JSON::Element {
  explicit StateUpdate_Element(DecoderStateUpdate& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "enabled") {
      v_.enabled = JSON::Get<bool>(value);
    } else if (name == "capacity") {
      const auto capacity = SafeDoubleToInt64(
          JSON::Get<double>(value), "model.decoder.state_groups.state_update.capacity");
      if (capacity < 1 || capacity > Config::Model::Decoder::MaxStateUpdateCapacity) {
        throw std::runtime_error("Decoder state update capacity must be in [1, " +
                                 std::to_string(Config::Model::Decoder::MaxStateUpdateCapacity) + "]");
      }
      v_.capacity = static_cast<int>(capacity);
    } else if (name == "key_head_count") {
      const auto count = SafeDoubleToInt64(
          JSON::Get<double>(value), "model.decoder.state_groups.state_update.key_head_count");
      if (count < 1 || count > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Decoder state update key_head_count must be positive");
      }
      v_.key_head_count = static_cast<int>(count);
    } else if (name == "transitions_per_token") {
      const auto count = SafeDoubleToInt64(
          JSON::Get<double>(value), "model.decoder.state_groups.state_update.transitions_per_token");
      if (count < 1 || count > 8) {
        throw std::runtime_error("Decoder state update transitions_per_token must be in [1, 8]");
      }
      v_.transitions_per_token = static_cast<int>(count);
    } else if (name == "compress_ratio") {
      const auto ratio = SafeDoubleToInt64(
          JSON::Get<double>(value), "model.decoder.state_groups.state_update.compress_ratio");
      if (ratio < 1 || ratio > std::numeric_limits<int>::max()) {
        throw std::runtime_error("Decoder state update compress_ratio must be positive");
      }
      v_.compress_ratio = static_cast<int>(ratio);
    } else if (name == "kind" || name == "capture_count" || name == "value" ||
               name == "active" || name == "capsule") {
      throw std::runtime_error(
          "Legacy decoder state_update field '" + std::string{name} +
          "' is no longer supported; move state-update binding templates to "
          "model.decoder.inputs and model.decoder.outputs");
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  DecoderStateUpdate& v_;
};

struct StateGroup_Element : JSON::Element {
  explicit StateGroup_Element(DecoderStateGroup& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "kind") {
      const auto kind = JSON::Get<std::string_view>(value);
      if (kind == "paged_kv") {
        v_.kind = DecoderStateGroupKind::PagedKeyValue;
      } else if (kind == "fixed_conv") {
        v_.kind = DecoderStateGroupKind::FixedConv;
      } else if (kind == "fixed_recurrent") {
        v_.kind = DecoderStateGroupKind::FixedRecurrent;
      } else if (kind == "fixed_ple") {
        v_.kind = DecoderStateGroupKind::FixedPle;
      } else if (kind == "fixed_indexer") {
        v_.kind = DecoderStateGroupKind::FixedIndexer;
      } else if (kind == "fixed") {
        throw std::runtime_error(
            "Decoder state group kind 'fixed' is no longer supported; use 'fixed_conv' or "
            "'fixed_recurrent' and move binding templates to model.decoder.inputs and "
            "model.decoder.outputs");
      } else {
        throw std::runtime_error("Unsupported decoder state group kind '" + std::string{kind} + "'");
      }
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "state_update") {
      if (v_.state_update) {
        throw std::runtime_error("Duplicate decoder state_update declaration");
      }
      v_.state_update.emplace(DecoderStateUpdate{});
      state_update_ = std::make_unique<StateUpdate_Element>(*v_.state_update);
      return *state_update_;
    }
    if (name == "bindings") {
      throw std::runtime_error(
          "Legacy decoder state group bindings are no longer supported; move binding templates "
          "to model.decoder.inputs and model.decoder.outputs");
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "layer_ids") {
      return layer_ids_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  DecoderStateGroup& v_;
  IntArray_Element layer_ids_{v_.layer_ids};
  std::unique_ptr<StateUpdate_Element> state_update_;
};

struct StateGroups_Element : JSON::Element {
  explicit StateGroups_Element(std::vector<DecoderStateGroup>& v) : v_{v} {}

  Element& OnObject(std::string_view /*name*/) override {
    auto& group = v_.emplace_back();
    current_ = std::make_unique<StateGroup_Element>(group);
    return *current_;
  }

 private:
  std::vector<DecoderStateGroup>& v_;
  std::unique_ptr<StateGroup_Element> current_;
};

struct StringStringMap_Element : JSON::Element {
  explicit StringStringMap_Element(std::unordered_map<std::string, std::string>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    v_[std::string(name)] = std::string(JSON::Get<std::string_view>(value));
  }

 private:
  std::unordered_map<std::string, std::string>& v_;
};

struct PipelineModel_Element : JSON::Element {
  explicit PipelineModel_Element(Config::Model::Decoder::PipelineModel& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "run_on_prompt") {
      v_.run_on_prompt = JSON::Get<bool>(value);
    } else if (name == "run_on_token_gen") {
      v_.run_on_token_gen = JSON::Get<bool>(value);
    } else if (name == "is_lm_head") {
      v_.is_lm_head = JSON::Get<bool>(value);
    } else if (name == "inherit_session_options") {
      v_.inherit_session_options = JSON::Get<bool>(value);
    } else if (name == "reset_session_idx") {
      v_.reset_session_idx = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  JSON::Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      if (!v_.session_options) {
        v_.session_options.emplace();
      }
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "output_names_forwarder") {
      return output_names_forwarder_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "inputs") {
      return inputs_;
    } else if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Decoder::PipelineModel& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  StringArray_Element inputs_{v_.inputs};
  StringArray_Element outputs_{v_.outputs};
  StringStringMap_Element output_names_forwarder_{v_.output_names_forwarder};
};

namespace {

template <typename PipelineModel>
PipelineModel& GetOrCreatePipelineModel(std::vector<PipelineModel>& models, std::string_view model_id) {
  auto model = std::find_if(models.begin(), models.end(),
                            [model_id](const auto& model) { return model.model_id == model_id; });
  if (model != models.end()) {
    return *model;
  }

  auto& new_model = models.emplace_back();
  new_model.model_id = model_id;
  return new_model;
}

}  // namespace

struct PipelineModelObject_Element : JSON::Element {
  explicit PipelineModelObject_Element(std::vector<Config::Model::Decoder::PipelineModel>& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    pipeline_model_element_.reset();  // Appending below may reallocate v_.
    auto& model = GetOrCreatePipelineModel(v_, name);
    pipeline_model_element_ = std::make_unique<PipelineModel_Element>(model);
    return *pipeline_model_element_;
  }

 private:
  std::vector<Config::Model::Decoder::PipelineModel>& v_;
  std::unique_ptr<PipelineModel_Element> pipeline_model_element_;
};

struct Pipeline_Element : JSON::Element {
  explicit Pipeline_Element(std::vector<Config::Model::Decoder::PipelineModel>& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    return object_;
  }

 private:
  std::vector<Config::Model::Decoder::PipelineModel>& v_;
  PipelineModelObject_Element object_{v_};
};

struct SlidingWindow_Element : JSON::Element {
  explicit SlidingWindow_Element(std::optional<Config::Model::Decoder::SlidingWindow>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "window_size") {
      v_->window_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "pad_value") {
      v_->pad_value = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "alignment") {
      v_->alignment = JSON::Get<std::string_view>(value);
    } else if (name == "slide_key_value_cache") {
      v_->slide_key_value_cache = JSON::Get<bool>(value);
    } else if (name == "slide_inputs") {
      v_->slide_inputs = JSON::Get<bool>(value);
    } else if (name == "cache_slack") {
      v_->cache_slack = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnArray(std::string_view name) override {
    if (name == "layers") {
      // Lazy initialize layers_ when first accessed
      if (!layers_) {
        layers_ = std::make_unique<IntArray_Element>(v_->layers);
      }
      return *layers_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  std::optional<Config::Model::Decoder::SlidingWindow>& v_;
  std::unique_ptr<IntArray_Element> layers_;
};

struct Encoder_Element : JSON::Element {
  explicit Encoder_Element(Config::Model::Encoder& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "hidden_size") {
      v_.hidden_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_attention_heads") {
      v_.num_attention_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_hidden_layers") {
      v_.num_hidden_layers = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_key_value_heads") {
      v_.num_key_value_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "head_size") {
      v_.head_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Encoder& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  EncoderInputs_Element inputs_{v_.inputs};
  EncoderOutputs_Element outputs_{v_.outputs};
};

struct KvSideFormat_Element : JSON::Element {
  explicit KvSideFormat_Element(Config::Model::Decoder::KvCache::SideFormat& v) : v_{v} {}
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "dtype") {
      v_.dtype = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "granularity") {
      v_.granularity = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "spec") {
      v_.spec = std::string(JSON::Get<std::string_view>(value));
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Decoder::KvCache::SideFormat& v_;
};

struct KvFormatOverride_Element : JSON::Element {
  explicit KvFormatOverride_Element(Config::Model::Decoder::KvCache::FormatOverride& v) : v_{v} {}
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "kind") {
      v_.kind = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "preset") {
      v_.preset = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "k") {
      v_.k.dtype = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "v") {
      v_.v.dtype = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "kv") {
      const auto s = std::string(JSON::Get<std::string_view>(value));
      v_.k.dtype = s;
      v_.v.dtype = s;
    } else {
      throw JSON::unknown_value_error{};
    }
  }
  Element& OnObject(std::string_view name) override {
    if (name == "k") {
      k_elem_ = std::make_unique<KvSideFormat_Element>(v_.k);
      return *k_elem_;
    }
    if (name == "v") {
      v_elem_ = std::make_unique<KvSideFormat_Element>(v_.v);
      return *v_elem_;
    }
    throw JSON::unknown_value_error{};
  }
  Element& OnArray(std::string_view name) override {
    if (name == "layers") {
      layers_elem_ = std::make_unique<IntArray_Element>(v_.layers);
      return *layers_elem_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Decoder::KvCache::FormatOverride& v_;
  std::unique_ptr<KvSideFormat_Element> k_elem_;
  std::unique_ptr<KvSideFormat_Element> v_elem_;
  std::unique_ptr<IntArray_Element> layers_elem_;
};

struct KvFormatOverrides_Element : JSON::Element {
  explicit KvFormatOverrides_Element(std::vector<Config::Model::Decoder::KvCache::FormatOverride>& v) : v_{v} {}
  Element& OnObject(std::string_view name) override {
    if (!name.empty()) throw JSON::unknown_value_error{};
    v_.emplace_back();
    elem_ = std::make_unique<KvFormatOverride_Element>(v_.back());
    return *elem_;
  }

 private:
  std::vector<Config::Model::Decoder::KvCache::FormatOverride>& v_;
  std::unique_ptr<KvFormatOverride_Element> elem_;
};

struct KvCacheFormat_Element : JSON::Element {
  explicit KvCacheFormat_Element(Config::Model::Decoder::KvCache::Format& v) : v_{v} {}
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "preset") {
      v_.preset = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "k") {
      v_.k.dtype = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "v") {
      v_.v.dtype = std::string(JSON::Get<std::string_view>(value));
    } else if (name == "kv") {
      const auto s = std::string(JSON::Get<std::string_view>(value));
      v_.k.dtype = s;
      v_.v.dtype = s;
    } else if (name == "granularity") {
      const auto s = std::string(JSON::Get<std::string_view>(value));
      v_.k.granularity = s;
      v_.v.granularity = s;
    } else if (name == "strict") {
      v_.strict = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }
  Element& OnObject(std::string_view name) override {
    if (name == "k") {
      k_elem_ = std::make_unique<KvSideFormat_Element>(v_.k);
      return *k_elem_;
    }
    if (name == "v") {
      v_elem_ = std::make_unique<KvSideFormat_Element>(v_.v);
      return *v_elem_;
    }
    throw JSON::unknown_value_error{};
  }
  Element& OnArray(std::string_view name) override {
    if (name == "overrides") {
      overrides_elem_ = std::make_unique<KvFormatOverrides_Element>(v_.overrides);
      return *overrides_elem_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Decoder::KvCache::Format& v_;
  std::unique_ptr<KvSideFormat_Element> k_elem_;
  std::unique_ptr<KvSideFormat_Element> v_elem_;
  std::unique_ptr<KvFormatOverrides_Element> overrides_elem_;
};

struct KvCache_Element : JSON::Element {
  explicit KvCache_Element(std::optional<Config::Model::Decoder::KvCache>& v) : v_{v} {}
  Element& OnObject(std::string_view name) override {
    if (!v_) v_ = Config::Model::Decoder::KvCache{};
    if (name == "format") {
      format_elem_ = std::make_unique<KvCacheFormat_Element>(v_->format);
      return *format_elem_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  std::optional<Config::Model::Decoder::KvCache>& v_;
  std::unique_ptr<KvCacheFormat_Element> format_elem_;
};

struct Decoder_Element : JSON::Element {
  explicit Decoder_Element(Config::Model::Decoder& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "prefill_sequence_length") {
      v_.prefill_sequence_length = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "hidden_size") {
      v_.hidden_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_attention_heads") {
      v_.num_attention_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_hidden_layers") {
      v_.num_hidden_layers = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_key_value_heads") {
      v_.num_key_value_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "head_size") {
      v_.head_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "state_update_capacity") {
      // The kernel packs every captured transition for a layer into one fixed-width capsule output.
      // Keep this limit synchronized with check_extra_options in builder.py and the model-builder README.
      v_.state_update_capacity = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.state_update_capacity < 0 ||
          v_.state_update_capacity > Config::Model::Decoder::MaxStateUpdateCapacity)
        throw std::runtime_error("state_update_capacity must be between 0 and " +
                                 std::to_string(Config::Model::Decoder::MaxStateUpdateCapacity));
    } else if (name == "allow_zero_selected_logits") {
      v_.allow_zero_selected_logits = JSON::Get<bool>(value);
    } else if (name == "conv_cache_size") {
      v_.conv_cache_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "ple_token_pad_id") {
      v_.ple_token_pad_id = SafeDoubleToInt64(JSON::Get<double>(value), name);
      if (v_.ple_token_pad_id < 0)
        throw std::runtime_error("ple_token_pad_id must be nonnegative");
    } else if (name == "indexer_compress_ratio") {
      v_.indexer_compress_ratio = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.indexer_compress_ratio <= 0)
        throw std::runtime_error("indexer_compress_ratio must be positive");
    } else if (name == "gguf_initializers") {
      v_.gguf_initializers.config_file = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      return session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    if (name == "sliding_window") {
      v_.sliding_window = Config::Model::Decoder::SlidingWindow{};
      return sliding_window_;
    }
    if (name == "kv_cache") {
      v_.kv_cache = Config::Model::Decoder::KvCache{};
      kv_cache_ = std::make_unique<KvCache_Element>(v_.kv_cache);
      return *kv_cache_;
    }
    if (name == "gguf_initializers") {
      return gguf_initializers_;
    }
    // Support object-style pipeline: "pipeline": { "embeddings": { ... }, ... }
    if (name == "pipeline") {
      pipeline_object_ = std::make_unique<PipelineModelObject_Element>(v_.pipeline);
      return *pipeline_object_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "pipeline") {
      return pipeline_;
    }
    if (name == "layer_types") {
      layer_types_ = std::make_unique<StringArray_Element>(v_.layer_types);
      return *layer_types_;
    }
    if (name == "shared_initializers") {
      return shared_initializers_;
    }
    if (name == "state_groups") {
      v_.state_groups.emplace();
      state_groups_ = std::make_unique<StateGroups_Element>(*v_.state_groups);
      return *state_groups_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Decoder& v_;
  SessionOptions_Element session_options_{v_.session_options};
  std::unique_ptr<RunOptions_Element> run_options_;
  DecoderInputs_Element inputs_{v_.inputs};
  DecoderOutputs_Element outputs_{v_.outputs};
  Pipeline_Element pipeline_{v_.pipeline};
  SlidingWindow_Element sliding_window_{v_.sliding_window};
  std::unique_ptr<KvCache_Element> kv_cache_;
  std::unique_ptr<PipelineModelObject_Element> pipeline_object_;  // object-style pipeline support
  std::unique_ptr<StringArray_Element> layer_types_;
  SharedInitializers_Element shared_initializers_{v_.shared_initializers};
  GgufInitializers_Element gguf_initializers_{v_.gguf_initializers};
  std::unique_ptr<StateGroups_Element> state_groups_;
};

struct MtpInputs_Element : JSON::Element {
  explicit MtpInputs_Element(Config::Model::Mtp& mtp) : v_{mtp.inputs}, index_share_{mtp.index_share} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "hidden_states") {
      v_.hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "rotary_position_ids") {
      v_.rotary_position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "attention_mask") {
      v_.attention_mask = JSON::Get<std::string_view>(value);
    } else if (name == "position_ids") {
      v_.position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_names") {
      v_.past_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_value_names") {
      v_.past_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_indexer_names") {
      v_.past_indexer_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_sequence_length") {
      v_.past_sequence_length = JSON::Get<std::string_view>(value);
    } else if (name == "past_indices") {
      index_share_.indices_input = JSON::Get<std::string_view>(value);
    } else if (name == "past_counts") {
      index_share_.counts_input = JSON::Get<std::string_view>(value);
    } else if (name == "logits_indices") {
      v_.logits_indices = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Mtp::Inputs& v_;
  Config::Model::Mtp::IndexShare& index_share_;
};

struct MtpOutputs_Element : JSON::Element {
  explicit MtpOutputs_Element(Config::Model::Mtp& mtp) : v_{mtp.outputs}, index_share_{mtp.index_share} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "logits") {
      v_.logits = JSON::Get<std::string_view>(value);
    } else if (name == "hidden_states") {
      v_.hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "present_key_names") {
      v_.present_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_value_names") {
      v_.present_value_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_indexer_names") {
      v_.present_indexer_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_indices") {
      index_share_.indices_output = JSON::Get<std::string_view>(value);
    } else if (name == "present_counts") {
      index_share_.counts_output = JSON::Get<std::string_view>(value);
    } else if (name == "indexer_status") {
      index_share_.status_output = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Mtp::Outputs& v_;
  Config::Model::Mtp::IndexShare& index_share_;
};

struct Mtp_Element : JSON::Element {
  explicit Mtp_Element(Config::Model::Mtp& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "enabled") {
      v_.enabled = JSON::Get<bool>(value);
    } else if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "num_hidden_layers") {
      v_.num_hidden_layers = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.num_hidden_layers <= 0) throw std::out_of_range("num_hidden_layers must be > 0");
    } else if (name == "num_key_value_heads") {
      v_.num_key_value_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.num_key_value_heads <= 0) throw std::out_of_range("num_key_value_heads must be > 0");
    } else if (name == "head_size") {
      v_.head_size = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.head_size <= 0) throw std::out_of_range("head_size must be > 0");
    } else if (name == "main_hidden_states") {
      v_.main_hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "base_capacity") {
      v_.index_share.base_capacity = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.index_share.base_capacity <= 0) throw std::out_of_range("base_capacity must be > 0");
      v_.index_share.enabled = true;
      if (v_.index_share.max_draft_tokens == 0) v_.index_share.max_draft_tokens = 7;
    } else if (name == "gguf_initializers") {
      v_.gguf_initializers.config_file = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    if (name == "gguf_initializers") {
      return gguf_initializers_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "shared_initializers") {
      return shared_initializers_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Mtp& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  MtpInputs_Element inputs_{v_};
  MtpOutputs_Element outputs_{v_};
  SharedInitializers_Element shared_initializers_{v_.shared_initializers};
  GgufInitializers_Element gguf_initializers_{v_.gguf_initializers};
};

struct Dflash2Inputs_Element : JSON::Element {
  explicit Dflash2Inputs_Element(Config::Model::Dflash2::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "aux_hidden_states") {
      v_.aux_hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "inputs_embeds") {
      v_.embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "q_row_map") {
      v_.q_row_map = JSON::Get<std::string_view>(value);
    } else if (name == "qkv_row_map") {
      v_.qkv_row_map = JSON::Get<std::string_view>(value);
    } else if (name == "block_row_index") {
      v_.block_row_index = JSON::Get<std::string_view>(value);
    } else if (name == "anchor_row_index") {
      v_.anchor_row_index = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_scale_names") {
      v_.past_key_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_value_scale_names") {
      v_.past_value_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "cumulative_sequence_lengths") {
      v_.cumulative_sequence_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "past_sequence_lengths") {
      v_.past_sequence_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "block_table") {
      v_.block_table = JSON::Get<std::string_view>(value);
    } else if (name == "attention_metadata") {
      v_.attention_metadata = JSON::Get<std::string_view>(value);
    } else if (name == "past_key_names") {
      v_.past_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "past_value_names") {
      v_.past_value_names = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Dflash2::Inputs& v_;
};

struct Dflash2Outputs_Element : JSON::Element {
  explicit Dflash2Outputs_Element(Config::Model::Dflash2::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "candidate_ids") {
      v_.candidate_ids = JSON::Get<std::string_view>(value);
    } else if (name == "scores") {
      v_.scores = JSON::Get<std::string_view>(value);
    } else if (name == "present_key_scale_names") {
      v_.present_key_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_value_scale_names") {
      v_.present_value_scale_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_key_names") {
      v_.present_key_names = JSON::Get<std::string_view>(value);
    } else if (name == "present_value_names") {
      v_.present_value_names = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Dflash2::Outputs& v_;
};

struct Dflash2_Element : JSON::Element {
  explicit Dflash2_Element(Config::Model::Dflash2& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "num_hidden_layers") {
      v_.num_hidden_layers = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.num_hidden_layers <= 0) throw std::out_of_range("num_hidden_layers must be > 0");
    } else if (name == "num_key_value_heads") {
      v_.num_key_value_heads = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.num_key_value_heads <= 0) throw std::out_of_range("num_key_value_heads must be > 0");
    } else if (name == "head_size") {
      v_.head_size = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.head_size <= 0) throw std::out_of_range("head_size must be > 0");
    } else if (name == "block_size") {
      v_.block_size = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.block_size <= 1) throw std::out_of_range("block_size must be > 1");
    } else if (name == "num_draft_tokens") {
      v_.num_draft_tokens = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.num_draft_tokens <= 0) throw std::out_of_range("num_draft_tokens must be > 0");
    } else if (name == "selector_top_k") {
      v_.selector_top_k = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.selector_top_k <= 0) throw std::out_of_range("selector_top_k must be > 0");
    } else if (name == "max_drafting_requests") {
      v_.max_drafting_requests = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.max_drafting_requests < 0) throw std::out_of_range("max_drafting_requests must be >= 0");
    } else if (name == "max_verify_rows") {
      v_.max_verify_rows = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.max_verify_rows < 0) throw std::out_of_range("max_verify_rows must be >= 0");
    } else if (name == "context_only_steps") {
      v_.context_only_steps = JSON::Get<bool>(value);
    } else if (name == "mask_token_id") {
      v_.mask_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "sliding_window") {
      v_.sliding_window = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "is_ubtree") {
      is_ubtree_ = JSON::Get<bool>(value);
    } else if (name == "tree_budget") {
      v_.tree_budget = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.tree_budget < 0 || v_.tree_budget > 31) {
        throw std::runtime_error("tree_budget must be in [0, 31]");
      }
    } else if (name == "tree_budget_multibatch") {
      v_.tree_budget_multibatch = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.tree_budget_multibatch < 0 || v_.tree_budget_multibatch > 31) {
        throw std::runtime_error("tree_budget_multibatch must be in [0, 31]");
      }
    } else if (name == "tree_budget_long_context") {
      v_.tree_budget_long_context = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.tree_budget_long_context < 0 || v_.tree_budget_long_context > 31) {
        throw std::runtime_error("tree_budget_long_context must be in [0, 31]");
      }
    } else if (name == "supertree_width") {
      v_.supertree_width = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.supertree_width <= 0) {
        throw std::runtime_error("supertree_width must be > 0");
      }
    } else if (name == "tree_depth_bonus") {
      const double bonus = JSON::Get<double>(value);
      if (!std::isfinite(bonus) || bonus > 0.0) {
        throw std::runtime_error("tree_depth_bonus must be finite and <= 0");
      }
      v_.tree_depth_bonus = static_cast<float>(bonus);
    } else if (name == "tree_temperature" || name == "tree_tail_temperature" || name == "tree_noise_temperature") {
      const double temperature = JSON::Get<double>(value);
      if (!std::isfinite(temperature) || temperature <= 0.0) {
        throw std::runtime_error(std::string{name} + " must be finite and > 0");
      }
      (name == "tree_temperature"        ? v_.tree_temperature
       : name == "tree_tail_temperature" ? v_.tree_tail_temperature
                                         : v_.tree_noise_temperature) = static_cast<float>(temperature);
    } else if (name == "tree_noise_weight") {
      const double weight = JSON::Get<double>(value);
      if (!std::isfinite(weight) || weight <= 0.0) throw std::runtime_error("tree_noise_weight must be finite and > 0");
      v_.tree_noise_weight = static_cast<float>(weight);
    } else if (name == "copy_min_match") {
      v_.copy_min_match = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.copy_min_match != 0 && (v_.copy_min_match < 4 || v_.copy_min_match > 48)) {
        throw std::runtime_error("copy_min_match must be 0 or in [4, 48]");
      }
    } else if (name == "adaptive_tree_budget") {
      v_.adaptive_tree_budget = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.adaptive_tree_budget < 0 || v_.adaptive_tree_budget > 31) {
        throw std::runtime_error("adaptive_tree_budget must be in [0, 31]");
      }
    } else if (name == "adaptive_tree_cost_ratio") {
      const double ratio = JSON::Get<double>(value);
      if (!std::isfinite(ratio) || ratio <= 0.0) {
        throw std::runtime_error("adaptive_tree_cost_ratio must be finite and > 0");
      }
      v_.adaptive_tree_cost_ratio = static_cast<float>(ratio);
    } else if (name == "independent_sampling") {
      independent_sampling_ = JSON::Get<bool>(value);
    } else if (name == "sampled_proposal") {
      using Proposal = Config::Model::Dflash2::SampledProposal;
      const auto proposal = JSON::Get<std::string_view>(value);
      if (proposal == "none") {
        sampled_proposal_ = Proposal::None;
      } else if (proposal == "greedy_path") {
        sampled_proposal_ = Proposal::GreedyPath;
      } else if (proposal == "independent") {
        sampled_proposal_ = Proposal::Independent;
      } else if (proposal == "lattice") {
        sampled_proposal_ = Proposal::Lattice;
      } else if (proposal == "shared_noise") {
        sampled_proposal_ = Proposal::SharedNoise;
      } else {
        throw std::out_of_range(
            "sampled_proposal must be one of none, greedy_path, independent, lattice, shared_noise");
      }
    } else if (name == "sampling_temperature") {
      const double sampling_temperature = JSON::Get<double>(value);
      if (!std::isfinite(sampling_temperature) || sampling_temperature <= 0.0 ||
          sampling_temperature > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::out_of_range("sampling_temperature must be finite and > 0");
      }
      v_.sampling_temperature = static_cast<float>(sampling_temperature);
      if (!std::isfinite(v_.sampling_temperature) || !(v_.sampling_temperature > 0.0f)) {
        throw std::out_of_range("sampling_temperature must be finite and > 0");
      }
    } else if (name == "sampling_top_p") {
      v_.sampling_top_p = static_cast<float>(JSON::Get<double>(value));
      if (!(v_.sampling_top_p > 0.0f && v_.sampling_top_p <= 1.0f)) {
        throw std::out_of_range("sampling_top_p must be in (0, 1]");
      }
    } else if (name == "sampling_min_p") {
      v_.sampling_min_p = static_cast<float>(JSON::Get<double>(value));
      if (!(v_.sampling_min_p >= 0.0f && v_.sampling_min_p <= 1.0f)) {
        throw std::out_of_range("sampling_min_p must be in [0, 1]");
      }
    } else if (name == "main_aux_hidden_states") {
      v_.main_aux_hidden_states = JSON::Get<std::string_view>(value);
    } else if (name == "gguf_initializers") {
      v_.gguf_initializers.config_file = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    if (name == "gguf_initializers") {
      return gguf_initializers_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "shared_initializers") {
      return shared_initializers_;
    }
    if (name == "aux_hidden_state_layers") {
      return aux_hidden_state_layers_;
    }
    throw JSON::unknown_value_error{};
  }

  // Resolved once the section is complete so the result does not depend on key order.
  void OnComplete(bool /*empty*/) override {
    using Proposal = Config::Model::Dflash2::SampledProposal;
    const auto sampled_proposal = std::exchange(sampled_proposal_, std::nullopt);
    const auto independent_sampling = std::exchange(independent_sampling_, std::nullopt);
    if (sampled_proposal) {
      if (independent_sampling &&
          *independent_sampling != (*sampled_proposal == Proposal::Independent)) {
        throw std::out_of_range(
            "independent_sampling conflicts with sampled_proposal; set only sampled_proposal");
      }
      v_.sampled_proposal = *sampled_proposal;
    } else if (independent_sampling) {
      if (*independent_sampling) {
        v_.sampled_proposal = Proposal::Independent;
      } else if (v_.sampled_proposal == Proposal::Independent) {
        v_.sampled_proposal = Proposal::Lattice;
      }
    }
    v_.independent_sampling = v_.sampled_proposal == Proposal::Independent;

    // v_.is_ubtree is already true here when the section came from the model.ubtree alias.
    const auto is_ubtree = std::exchange(is_ubtree_, std::nullopt);
    if (is_ubtree && !*is_ubtree && (v_.is_ubtree || v_.tree_budget > 0)) {
      throw std::runtime_error(
          "is_ubtree is false but the section is a UBTree drafter (model.ubtree or tree_budget > 0)");
    }
    v_.is_ubtree = v_.is_ubtree || v_.tree_budget > 0 || is_ubtree.value_or(false);
    if (v_.tree_budget > 0 && v_.sampled_proposal == Proposal::Independent) {
      throw std::runtime_error(
          "UBTree tree verification (tree_budget > 0) supports sampled_proposal none, greedy_path, "
          "lattice or shared_noise, not independent");
    }
    if (v_.adaptive_tree_budget > 0 &&
        (v_.adaptive_tree_budget >= v_.tree_budget || !(v_.adaptive_tree_cost_ratio > 0.0f))) {
      throw std::runtime_error(
          "adaptive_tree_budget must be smaller than tree_budget and needs adaptive_tree_cost_ratio > 0");
    }
    if (v_.sampled_proposal == Proposal::SharedNoise && v_.tree_budget <= 0) {
      throw std::runtime_error("sampled_proposal shared_noise needs tree verification (tree_budget > 0)");
    }
    if (v_.is_dspine2) {
      // The drafter graph proposes one greedy chain or one best-first tree of seven tokens: its geometry is fixed by the
      // package contract. A smaller tree_budget verifies only the best nodes of the tree.
      if (v_.is_ubtree && (v_.tree_budget < 1 || v_.tree_budget > 7)) {
        throw std::runtime_error("model.dspine2.tree_budget must be in [1, 7], or 0 for a chain");
      }
      if (v_.sampled_proposal == Proposal::Independent || v_.sampled_proposal == Proposal::Lattice) {
        throw std::runtime_error("model.dspine2.sampled_proposal must be greedy_path, shared_noise or none");
      }
      const auto require = [](int& value, int required, const char* key) {
        if (value != 0 && value != required) {
          throw std::runtime_error(std::string{"model.dspine2."} + key + " must be " + std::to_string(required));
        }
        value = required;
      };
      require(v_.block_size, 8, "block_size");
      require(v_.num_draft_tokens, 7, "num_draft_tokens");
      require(v_.selector_top_k, 1, "selector_top_k");
    }
  }

 private:
  Config::Model::Dflash2& v_;
  std::optional<bool> is_ubtree_;
  std::optional<Config::Model::Dflash2::SampledProposal> sampled_proposal_;
  std::optional<bool> independent_sampling_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  Dflash2Inputs_Element inputs_{v_.inputs};
  Dflash2Outputs_Element outputs_{v_.outputs};
  SharedInitializers_Element shared_initializers_{v_.shared_initializers};
  GgufInitializers_Element gguf_initializers_{v_.gguf_initializers};
  IntArray_Element aux_hidden_state_layers_{v_.aux_hidden_state_layers};
};

struct VisionInputs_Element : JSON::Element {
  explicit VisionInputs_Element(Config::Model::Vision::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "pixel_values") {
      v_.pixel_values = JSON::Get<std::string_view>(value);
    } else if (name == "pixel_position_ids") {
      v_.pixel_position_ids = JSON::Get<std::string_view>(value);
    } else if (name == "image_sizes") {
      v_.image_sizes = JSON::Get<std::string_view>(value);
    } else if (name == "image_grid_thw") {
      v_.image_grid_thw = JSON::Get<std::string_view>(value);
    } else if (name == "attention_mask") {
      v_.attention_mask = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Vision::Inputs& v_;
};

struct VisionOutputs_Element : JSON::Element {
  explicit VisionOutputs_Element(Config::Model::Vision::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "image_features") {
      v_.image_features = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Vision::Outputs& v_;
};

// Vision pipeline support structures
struct VisionPipelineModel_Element : JSON::Element {
  explicit VisionPipelineModel_Element(Config::Model::Vision::PipelineModel& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "run_on_cpu") {
      v_.run_on_cpu = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      if (!v_.session_options) {
        v_.session_options.emplace();
      }
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Vision::PipelineModel& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  StringArray_Element inputs_{v_.inputs};
  StringArray_Element outputs_{v_.outputs};
};

struct VisionPipelineModelObject_Element : JSON::Element {
  explicit VisionPipelineModelObject_Element(std::vector<Config::Model::Vision::PipelineModel>& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    element_.reset();  // Appending below may reallocate v_.
    auto& model = GetOrCreatePipelineModel(v_, name);
    element_ = std::make_unique<VisionPipelineModel_Element>(model);
    return *element_;
  }

 private:
  std::vector<Config::Model::Vision::PipelineModel>& v_;
  std::unique_ptr<VisionPipelineModel_Element> element_;
};

struct VisionPipeline_Element : JSON::Element {
  explicit VisionPipeline_Element(std::vector<Config::Model::Vision::PipelineModel>& v) : v_{v} {}

  Element& OnObject(std::string_view name) override { return object_; }

 private:
  std::vector<Config::Model::Vision::PipelineModel>& v_;
  VisionPipelineModelObject_Element object_{v_};
};

struct Vision_Element : JSON::Element {
  explicit Vision_Element(Config::Model::Vision& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "config_filename") {
      v_.config_filename = JSON::Get<std::string_view>(value);
    } else if (name == "adapter_filename") {
      v_.adapter_filename = JSON::Get<std::string_view>(value);
    } else if (name == "spatial_merge_size") {
      v_.spatial_merge_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "tokens_per_second") {
      v_.tokens_per_second = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "patch_size") {
      v_.patch_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_visual_tokens") {
      v_.num_visual_tokens = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "window_size") {
      v_.window_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "max_num_patches") {
      v_.max_num_patches = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    // Support object-style pipeline for vision: "pipeline": { "patch_embed": { ... }, ... }
    if (name == "pipeline") {
      vision_pipeline_object_ = std::make_unique<VisionPipelineModelObject_Element>(v_.pipeline);
      return *vision_pipeline_object_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "pipeline") {
      return pipeline_element_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Vision& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  VisionInputs_Element inputs_{v_.inputs};
  VisionOutputs_Element outputs_{v_.outputs};
  VisionPipeline_Element pipeline_element_{v_.pipeline};
  std::unique_ptr<VisionPipelineModelObject_Element> vision_pipeline_object_;  // object-style pipeline support
};

struct SpeechInputs_Element : JSON::Element {
  explicit SpeechInputs_Element(Config::Model::Speech::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "audio_embeds") {
      v_.audio_embeds = JSON::Get<std::string_view>(value);
    } else if (name == "attention_mask") {
      v_.attention_mask = JSON::Get<std::string_view>(value);
    } else if (name == "audio_sizes") {
      v_.audio_sizes = JSON::Get<std::string_view>(value);
    } else if (name == "audio_lengths") {
      v_.audio_lengths = JSON::Get<std::string_view>(value);
    } else if (name == "audio_projection_mode") {
      v_.audio_projection_mode = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Speech::Inputs& v_;
};

struct SpeechOutputs_Element : JSON::Element {
  explicit SpeechOutputs_Element(Config::Model::Speech::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "audio_features") {
      v_.audio_features = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Speech::Outputs& v_;
};

struct Speech_Element : JSON::Element {
  explicit Speech_Element(Config::Model::Speech& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "config_filename") {
      v_.config_filename = JSON::Get<std::string_view>(value);
    } else if (name == "adapter_filename") {
      v_.adapter_filename = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Speech& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  SpeechInputs_Element inputs_{v_.inputs};
  SpeechOutputs_Element outputs_{v_.outputs};
};

struct AudioOutputGraph_Element : JSON::Element {
  explicit AudioOutputGraph_Element(Config::Model::AudioOutput::Graph& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::AudioOutput::Graph& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
};

struct AudioOutput_Element : JSON::Element {
  explicit AudioOutput_Element(Config::Model::AudioOutput& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "num_codebooks") {
      v_.num_codebooks = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "codebook_size") {
      v_.codebook_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "audio_start_token_id") {
      v_.audio_start_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "text_end_token_id") {
      v_.text_end_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "interleaved_n_text") {
      v_.interleaved_n_text = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "interleaved_n_audio") {
      v_.interleaved_n_audio = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "depthformer") {
      return depthformer_;
    }
    if (name == "embedding") {
      return embedding_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::AudioOutput& v_;
  AudioOutputGraph_Element depthformer_{v_.depthformer};
  AudioOutputGraph_Element embedding_{v_.embedding};
};

struct JoinerInputs_Element : JSON::Element {
  explicit JoinerInputs_Element(Config::Model::Joiner::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "encoder_outputs") {
      v_.encoder_outputs = JSON::Get<std::string_view>(value);
    } else if (name == "decoder_outputs") {
      v_.decoder_outputs = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Joiner::Inputs& v_;
};

struct JoinerOutputs_Element : JSON::Element {
  explicit JoinerOutputs_Element(Config::Model::Joiner::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "logits") {
      v_.logits = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Joiner::Outputs& v_;
};

struct Joiner_Element : JSON::Element {
  explicit Joiner_Element(Config::Model::Joiner& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Joiner& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  JoinerInputs_Element inputs_{v_.inputs};
  JoinerOutputs_Element outputs_{v_.outputs};
};

struct VAD_Element : JSON::Element {
  explicit VAD_Element(Config::Model::VAD& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "threshold") {
      v_.threshold = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "silence_duration_ms") {
      v_.silence_duration_ms = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "prefix_padding_ms") {
      v_.prefix_padding_ms = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::VAD& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
};

struct MoonshineFrontendInputs_Element : JSON::Element {
  explicit MoonshineFrontendInputs_Element(Config::Model::Moonshine::Frontend::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "audio_chunk") {
      v_.audio_chunk = JSON::Get<std::string_view>(value);
    } else if (name == "sample_buffer") {
      v_.sample_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "sample_len") {
      v_.sample_len = JSON::Get<std::string_view>(value);
    } else if (name == "conv1_buffer") {
      v_.conv1_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "conv2_buffer") {
      v_.conv2_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "frame_count") {
      v_.frame_count = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Frontend::Inputs& v_;
};

struct MoonshineFrontendOutputs_Element : JSON::Element {
  explicit MoonshineFrontendOutputs_Element(Config::Model::Moonshine::Frontend::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "features") {
      v_.features = JSON::Get<std::string_view>(value);
    } else if (name == "sample_buffer") {
      v_.sample_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "sample_len") {
      v_.sample_len = JSON::Get<std::string_view>(value);
    } else if (name == "conv1_buffer") {
      v_.conv1_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "conv2_buffer") {
      v_.conv2_buffer = JSON::Get<std::string_view>(value);
    } else if (name == "frame_count") {
      v_.frame_count = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Frontend::Outputs& v_;
};

struct MoonshineFrontend_Element : JSON::Element {
  explicit MoonshineFrontend_Element(Config::Model::Moonshine::Frontend& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine::Frontend& v_;
  MoonshineFrontendInputs_Element inputs_{v_.inputs};
  MoonshineFrontendOutputs_Element outputs_{v_.outputs};
};

struct MoonshineEncoderInputs_Element : JSON::Element {
  explicit MoonshineEncoderInputs_Element(Config::Model::Moonshine::Encoder::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "features") {
      v_.features = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Encoder::Inputs& v_;
};

struct MoonshineEncoderOutputs_Element : JSON::Element {
  explicit MoonshineEncoderOutputs_Element(Config::Model::Moonshine::Encoder::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "encoded") {
      v_.encoded = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Encoder::Outputs& v_;
};

struct MoonshineEncoder_Element : JSON::Element {
  explicit MoonshineEncoder_Element(Config::Model::Moonshine::Encoder& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine::Encoder& v_;
  MoonshineEncoderInputs_Element inputs_{v_.inputs};
  MoonshineEncoderOutputs_Element outputs_{v_.outputs};
};

struct MoonshineAdapterInputs_Element : JSON::Element {
  explicit MoonshineAdapterInputs_Element(Config::Model::Moonshine::Adapter::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "encoded") {
      v_.encoded = JSON::Get<std::string_view>(value);
    } else if (name == "pos_offset") {
      v_.pos_offset = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Adapter::Inputs& v_;
};

struct MoonshineAdapterOutputs_Element : JSON::Element {
  explicit MoonshineAdapterOutputs_Element(Config::Model::Moonshine::Adapter::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "memory") {
      v_.memory = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::Adapter::Outputs& v_;
};

struct MoonshineAdapter_Element : JSON::Element {
  explicit MoonshineAdapter_Element(Config::Model::Moonshine::Adapter& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine::Adapter& v_;
  MoonshineAdapterInputs_Element inputs_{v_.inputs};
  MoonshineAdapterOutputs_Element outputs_{v_.outputs};
};

struct MoonshineCrossKvInputs_Element : JSON::Element {
  explicit MoonshineCrossKvInputs_Element(Config::Model::Moonshine::CrossKv::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "memory") {
      v_.memory = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::CrossKv::Inputs& v_;
};

struct MoonshineCrossKvOutputs_Element : JSON::Element {
  explicit MoonshineCrossKvOutputs_Element(Config::Model::Moonshine::CrossKv::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "k_cross") {
      v_.k_cross = JSON::Get<std::string_view>(value);
    } else if (name == "v_cross") {
      v_.v_cross = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::CrossKv::Outputs& v_;
};

struct MoonshineCrossKv_Element : JSON::Element {
  explicit MoonshineCrossKv_Element(Config::Model::Moonshine::CrossKv& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine::CrossKv& v_;
  MoonshineCrossKvInputs_Element inputs_{v_.inputs};
  MoonshineCrossKvOutputs_Element outputs_{v_.outputs};
};

struct MoonshineDecoderKvInputs_Element : JSON::Element {
  explicit MoonshineDecoderKvInputs_Element(Config::Model::Moonshine::DecoderKv::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "token") {
      v_.token = JSON::Get<std::string_view>(value);
    } else if (name == "k_self") {
      v_.k_self = JSON::Get<std::string_view>(value);
    } else if (name == "v_self") {
      v_.v_self = JSON::Get<std::string_view>(value);
    } else if (name == "k_cross") {
      v_.k_cross = JSON::Get<std::string_view>(value);
    } else if (name == "v_cross") {
      v_.v_cross = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::DecoderKv::Inputs& v_;
};

struct MoonshineDecoderKvOutputs_Element : JSON::Element {
  explicit MoonshineDecoderKvOutputs_Element(Config::Model::Moonshine::DecoderKv::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "logits") {
      v_.logits = JSON::Get<std::string_view>(value);
    } else if (name == "k_self") {
      v_.k_self = JSON::Get<std::string_view>(value);
    } else if (name == "v_self") {
      v_.v_self = JSON::Get<std::string_view>(value);
    } else if (name == "k_cross") {
      v_.k_cross = JSON::Get<std::string_view>(value);
    } else if (name == "v_cross") {
      v_.v_cross = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Moonshine::DecoderKv::Outputs& v_;
};

struct MoonshineDecoderKv_Element : JSON::Element {
  explicit MoonshineDecoderKv_Element(Config::Model::Moonshine::DecoderKv& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine::DecoderKv& v_;
  MoonshineDecoderKvInputs_Element inputs_{v_.inputs};
  MoonshineDecoderKvOutputs_Element outputs_{v_.outputs};
};

struct Moonshine_Element : JSON::Element {
  explicit Moonshine_Element(Config::Model::Moonshine& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "frontend_filename") {
      v_.frontend_filename = JSON::Get<std::string_view>(value);
    } else if (name == "encoder_filename") {
      v_.encoder_filename = JSON::Get<std::string_view>(value);
    } else if (name == "adapter_filename") {
      v_.adapter_filename = JSON::Get<std::string_view>(value);
    } else if (name == "cross_kv_filename") {
      v_.cross_kv_filename = JSON::Get<std::string_view>(value);
    } else if (name == "decoder_kv_filename") {
      v_.decoder_kv_filename = JSON::Get<std::string_view>(value);
    } else if (name == "sample_buffer_size") {
      v_.sample_buffer_size = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "conv1_buffer_size") {
      v_.conv1_buffer_size = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "conv2_buffer_size") {
      v_.conv2_buffer_size = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "total_lookahead") {
      v_.total_lookahead = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "left_context_frames") {
      v_.left_context_frames = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "max_seq_len") {
      v_.max_seq_len = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "tokens_per_second") {
      v_.tokens_per_second = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "seconds_per_memory_frame") {
      v_.seconds_per_memory_frame = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "max_segment_memory_frames") {
      v_.max_segment_memory_frames = static_cast<int>(JSON::Get<double>(value));
    } else if (name == "min_segment_memory_frames") {
      v_.min_segment_memory_frames = static_cast<int>(JSON::Get<double>(value));
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "frontend") return frontend_;
    if (name == "encoder") return encoder_;
    if (name == "adapter") return adapter_;
    if (name == "cross_kv") return cross_kv_;
    if (name == "decoder_kv") return decoder_kv_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Moonshine& v_;
  MoonshineFrontend_Element frontend_{v_.frontend};
  MoonshineEncoder_Element encoder_{v_.encoder};
  MoonshineAdapter_Element adapter_{v_.adapter};
  MoonshineCrossKv_Element cross_kv_{v_.cross_kv};
  MoonshineDecoderKv_Element decoder_kv_{v_.decoder_kv};
};

struct EmbeddingInputs_Element : JSON::Element {
  explicit EmbeddingInputs_Element(Config::Model::Embedding::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "image_features") {
      v_.image_features = JSON::Get<std::string_view>(value);
    } else if (name == "audio_features") {
      v_.audio_features = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Embedding::Inputs& v_;
};

struct EmbeddingOutputs_Element : JSON::Element {
  explicit EmbeddingOutputs_Element(Config::Model::Embedding::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "inputs_embeds") {
      v_.embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "per_layer_inputs") {
      v_.per_layer_inputs = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Embedding::Outputs& v_;
};

struct Embedding_Element : JSON::Element {
  explicit Embedding_Element(Config::Model::Embedding& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "prefault") {
      v_.prefault = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") {
      return inputs_;
    }
    if (name == "outputs") {
      return outputs_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "shared_initializers") {
      return shared_initializers_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Embedding& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  EmbeddingInputs_Element inputs_{v_.inputs};
  EmbeddingOutputs_Element outputs_{v_.outputs};
  SharedInitializers_Element shared_initializers_{v_.shared_initializers};
};

struct EngramInputs_Element : JSON::Element {
  explicit EngramInputs_Element(Config::Model::Engram::Inputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "input_ids") {
      v_.input_ids = JSON::Get<std::string_view>(value);
    } else if (name == "past_ple_token_names" || name == "past_tokens") {
      v_.past_tokens = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Engram::Inputs& v_;
};

struct EngramOutputs_Element : JSON::Element {
  explicit EngramOutputs_Element(Config::Model::Engram::Outputs& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "embeddings") {
      v_.embeddings = JSON::Get<std::string_view>(value);
    } else if (name == "present_ple_token_names" || name == "present_tokens") {
      v_.present_tokens = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Engram::Outputs& v_;
};

struct Engram_Element : JSON::Element {
  explicit Engram_Element(Config::Model::Engram& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "cache_capacity") {
      const double capacity = JSON::Get<double>(value);
      if (capacity < 0 || capacity != std::trunc(capacity)) {
        throw std::runtime_error("model.engram.cache_capacity must be a non-negative integer");
      }
      v_.cache_capacity = static_cast<size_t>(capacity);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    if (name == "run_options") {
      v_.run_options = Config::RunOptions{};
      run_options_ = std::make_unique<RunOptions_Element>(*v_.run_options);
      return *run_options_;
    }
    if (name == "inputs") return inputs_;
    if (name == "outputs") return outputs_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Engram& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
  std::unique_ptr<RunOptions_Element> run_options_;
  EngramInputs_Element inputs_{v_.inputs};
  EngramOutputs_Element outputs_{v_.outputs};
};

struct Qwen4GraphHead_Element : JSON::Element {
  explicit Qwen4GraphHead_Element(Config::Model::Qwen4Graph::Head& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename_s1") {
      v_.filename_s1 = JSON::Get<std::string_view>(value);
    } else if (name == "filename_s2") {
      v_.filename_s2 = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph::Head& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
};

struct Qwen4GraphMtp_Element : JSON::Element {
  explicit Qwen4GraphMtp_Element(Config::Model::Qwen4Graph::Mtp& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "enabled") {
      v_.enabled = JSON::Get<bool>(value);
    } else if (name == "prefill_head") {
      v_.prefill_head = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Model::Qwen4Graph::Mtp& v_;
};

struct Qwen4GraphFoldHeadR2_Element : JSON::Element {
  explicit Qwen4GraphFoldHeadR2_Element(Config::Model::Qwen4Graph::Fold::HeadR2& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else if (name == "graph_id") {
      const int id = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (id <= 0) throw std::runtime_error("fold.head_r2.graph_id must be a positive integer");
      v_.legacy_graph_id = id;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph::Fold::HeadR2& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
};

struct Qwen4GraphFold_Element : JSON::Element {
  explicit Qwen4GraphFold_Element(Config::Model::Qwen4Graph::Fold& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "enabled") {
      v_.enabled = JSON::Get<bool>(value);
    } else if (name == "target_graph_id") {
      const int id = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (id <= 0) throw std::runtime_error("fold.target_graph_id must be a positive integer");
      if (v_.head_r2.legacy_graph_id && *v_.head_r2.legacy_graph_id == id)
        throw std::runtime_error("fold.target_graph_id and fold.head_r2.graph_id must be distinct");
      v_.legacy_target_graph_id = id;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  void OnComplete(bool empty) override {
    (void)empty;
    if (v_.legacy_target_graph_id && v_.head_r2.legacy_graph_id &&
        *v_.legacy_target_graph_id == *v_.head_r2.legacy_graph_id) {
      throw std::runtime_error("fold.target_graph_id and fold.head_r2.graph_id must be distinct");
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "head_r2") return head_r2_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph::Fold& v_;
  Qwen4GraphFoldHeadR2_Element head_r2_{v_.head_r2};
};

struct Qwen4GraphPrefillModel_Element : JSON::Element {
  explicit Qwen4GraphPrefillModel_Element(Config::Model::Qwen4Graph::Prefill::Model& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.filename = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      v_.session_options = Config::SessionOptions{};
      session_options_ = std::make_unique<SessionOptions_Element>(*v_.session_options);
      return *session_options_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph::Prefill::Model& v_;
  std::unique_ptr<SessionOptions_Element> session_options_;
};

struct Qwen4GraphPrefill_Element : JSON::Element {
  explicit Qwen4GraphPrefill_Element(Config::Model::Qwen4Graph::Prefill& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "enabled") {
      v_.enabled = JSON::Get<bool>(value);
    } else if (name == "chunk") {
      v_.chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.chunk < 0) throw std::runtime_error("prefill.chunk must not be negative (0 selects the default)");
    } else if (name == "max_chunk") {
      const int max_chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (max_chunk <= 0) throw std::out_of_range("prefill.max_chunk must be > 0");
      v_.max_chunk = max_chunk;
    } else if (name == "min_chunk") {
      const int min_chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (min_chunk <= 0) throw std::out_of_range("prefill.min_chunk must be > 0");
      v_.min_chunk = min_chunk;
    } else if (name == "weights_pool") {
      v_.weights_pool = JSON::Get<std::string_view>(value);
    } else if (name == "constants") {
      v_.constants = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "dense") return dense_;
    if (name == "head_kv") return head_kv_;
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "warmup_lengths") {
      v_.warmup_lengths.clear();
      return warmup_lengths_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph::Prefill& v_;
  Qwen4GraphPrefillModel_Element dense_{v_.dense};
  Qwen4GraphPrefillModel_Element head_kv_{v_.head_kv};
  Int_Array_Element warmup_lengths_{v_.warmup_lengths};
};

static float GetVerifyRowCost(JSON::Value value) {
  const double cost = JSON::Get<double>(value);
  if (!(cost >= 0.001 && cost <= 4.095)) {
    throw std::out_of_range("verify_row_cost must be in [0.001, 4.095], got " + std::to_string(cost));
  }
  return static_cast<float>(cost);
}

static int GetTreeBatchRows(JSON::Value value) {
  const int rows = SafeDoubleToInt(JSON::Get<double>(value), "tree_batch_rows");
  if (rows < 16 || rows > 64) {
    throw std::out_of_range("tree_batch_rows must be in [16, 64], got " + std::to_string(rows));
  }
  return rows;
}

struct Qwen4Graph_Element : JSON::Element {
  explicit Qwen4Graph_Element(Config::Model::Qwen4Graph& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "plane_library") {
      v_.plane_library = JSON::Get<std::string_view>(value);
    } else if (name == "ple_table") {
      v_.ple_table = JSON::Get<std::string_view>(value);
    } else if (name == "pipeline_devices") {
      v_.pipeline_devices = JSON::Get<std::string_view>(value);
    } else if (name == "parallel_devices") {
      v_.parallel_devices = JSON::Get<std::string_view>(value);
    } else if (name == "split_layer") {
      v_.split_layer = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.split_layer < 0) {
        throw std::out_of_range("split_layer must be non-negative, got " + std::to_string(v_.split_layer));
      }
    } else if (name == "kv_capacity") {
      v_.kv_capacity = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "max_batch_size") {
      v_.max_batch_size = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.max_batch_size < 1 || v_.max_batch_size > Config::Model::Qwen4Graph::kMaxBatchSize) {
        throw std::out_of_range("max_batch_size must be in [1, " +
                                std::to_string(Config::Model::Qwen4Graph::kMaxBatchSize) + "], got " +
                                std::to_string(v_.max_batch_size));
      }
    } else if (name == "warmup") {
      v_.warmup = JSON::Get<bool>(value);
    } else if (name == "verify_active_rows_margin") {
      const int margin = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (margin < 0) {
        throw std::out_of_range("verify_active_rows_margin must be >= 0, got " + std::to_string(margin));
      }
      v_.verify_active_rows_margin = margin;
    } else if (name == "verify_row_cost") {
      v_.verify_row_cost = GetVerifyRowCost(value);
    } else if (name == "tree_batch_rows") {
      v_.tree_batch_rows = GetTreeBatchRows(value);
    } else if (name == "share_tree_rows") {
      v_.share_tree_rows = JSON::Get<bool>(value);
    } else if (name == "host_embedding") {
      v_.host_embedding = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "head") return head_;
    if (name == "mtp") return mtp_;
    if (name == "fold") return fold_;
    if (name == "prefill") return prefill_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model::Qwen4Graph& v_;
  Qwen4GraphHead_Element head_{v_.head};
  Qwen4GraphMtp_Element mtp_{v_.mtp};
  Qwen4GraphFold_Element fold_{v_.fold};
  Qwen4GraphPrefill_Element prefill_{v_.prefill};
};

// Accepts the legacy "qwen38_graph" spelling of the qwen4_graph section, but not both spellings in one JSON object, where
// key order would silently decide which values win. `seen` is reset when that object completes.
static void CheckQwen4GraphSpelling(std::optional<std::string>& seen, std::string_view name, std::string_view path) {
  if (seen && *seen != name) {
    throw std::runtime_error("Only one of " + std::string(path) + ".qwen4_graph and " + std::string(path) +
                             ".qwen38_graph may be configured");
  }
  seen = std::string(name);
}

struct Model_Element : JSON::Element {
  explicit Model_Element(Config::Model& v)
      : v_{v}, block_drafter_alias_{v_.dflash2.configured_alias_is_dspark} {}

  void OnComplete(bool /*empty*/) override {
    graph_spelling_.reset();
    local_block_drafter_alias_.reset();
  }

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "type") {
      v_.type = JSON::Get<std::string_view>(value);
    } else if (name == "tokenizer_dir") {
      v_.tokenizer_dir = JSON::Get<std::string_view>(value);
    } else if (name == "vocab_size") {
      v_.vocab_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "context_length") {
      v_.context_length = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (v_.context_length <= 0)
        throw std::out_of_range("context_length must be > 0, got " + std::to_string(v_.context_length));
    } else if (name == "pad_token_id") {
      v_.pad_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "eos_token_id") {
      v_.eos_token_id.assign(1, SafeDoubleToInt(JSON::Get<double>(value), name));
    } else if (name == "bos_token_id") {
      v_.bos_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "decoder_start_token_id") {
      v_.decoder_start_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "sep_token_id") {
      v_.sep_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "image_token_id") {
      v_.image_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "audio_token_id") {
      v_.audio_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "boa_token_id") {
      v_.boa_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "video_token_id") {
      v_.video_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "vision_start_token_id") {
      v_.vision_start_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_mels") {
      v_.num_mels = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "fft_size") {
      v_.fft_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "hop_length") {
      v_.hop_length = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "win_length") {
      v_.win_length = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "preemph") {
      v_.preemph = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "log_eps") {
      v_.log_eps = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "norm_eps") {
      v_.norm_eps = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "subsampling_factor") {
      v_.subsampling_factor = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "left_context") {
      v_.left_context = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "conv_context") {
      v_.conv_context = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "pre_encode_cache_size") {
      v_.pre_encode_cache_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "sample_rate") {
      v_.sample_rate = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "chunk_samples") {
      v_.chunk_samples = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "blank_id") {
      v_.blank_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "max_symbols_per_step") {
      v_.max_symbols_per_step = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "timestamp_level") {
      const auto level = JSON::Get<std::string_view>(value);
      if (level == "off") {
        v_.timestamp_level = Config::TimestampLevel::Off;
      } else if (level == "word") {
        v_.timestamp_level = Config::TimestampLevel::Word;
      } else if (level == "segment") {
        v_.timestamp_level = Config::TimestampLevel::Segment;
      } else if (level == "all") {
        v_.timestamp_level = Config::TimestampLevel::All;
      } else {
        throw std::runtime_error("timestamp_level must be one of: off, word, segment, all");
      }
    } else if (name == "segment_gap_threshold_seconds") {
      if (std::holds_alternative<std::nullptr_t>(value)) {
        v_.segment_gap_threshold_seconds.reset();
      } else {
        const double threshold = JSON::Get<double>(value);
        if (!std::isfinite(threshold) || threshold < 0.0) {
          throw std::runtime_error("segment_gap_threshold_seconds must be finite and >= 0");
        }
        v_.segment_gap_threshold_seconds = threshold;
      }
    } else if (name == "left_context_samples") {
      v_.left_context_samples = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "right_context_samples") {
      v_.right_context_samples = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == Config::Defaults::BotTokenIdName) {
      v_.bot_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == Config::Defaults::EotTokenIdName) {
      v_.eot_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == Config::Defaults::BorTokenIdName) {
      v_.bor_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == Config::Defaults::EorTokenIdName) {
      v_.eor_token_id = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnArray(std::string_view name) override {
    if (name == "eos_token_id")
      return eos_token_id_;
    if (name == "tdt_durations")
      return tdt_durations_;
    if (name == "segment_separators") {
      v_.segment_separators.clear();
      return segment_separators_;
    }
    throw JSON::unknown_value_error{};
  }

  Element& OnObject(std::string_view name) override {
    if (name == "encoder") {
      return encoder_;
    }
    if (name == "decoder") {
      return decoder_;
    }
    if (name == "draft") {
      if (!v_.draft)
        v_.draft = Config::Model::Decoder{};
      if (!draft_)
        draft_ = std::make_unique<Decoder_Element>(*v_.draft);
      return *draft_;
    }
    if (name == "vision") {
      return vision_;
    }
    if (name == "embedding") {
      return embedding_;
    }
    if (name == "engram") {
      return engram_;
    }
    if (name == "speech") {
      return speech_;
    }
    if (name == "audio_output") {
      return audio_output_;
    }
    if (name == "joiner") {
      return joiner_;
    }
    if (name == "vad") {
      return vad_;
    }
    if (name == "moonshine") {
      return moonshine_;
    }
    if (name == "mtp") {
      return mtp_;
    }
    if (name == "qwen4_graph" || name == "qwen38_graph") {
      CheckQwen4GraphSpelling(graph_spelling_, name, "model");
      return qwen4_graph_;
    }
    if (name == "dflash2" || name == "dspark" || name == "ubtree" || name == "dspine2") {
      // DSpark, UBTree and DSpine2 share the block-drafter section under model.dflash2.
      const bool is_dspark = name == "dspark";
      const bool is_dspine2 = name == "dspine2";
      if ((local_block_drafter_alias_.has_value() && *local_block_drafter_alias_ != name) ||
          (block_drafter_alias_.has_value() && *block_drafter_alias_ != is_dspark) ||
          (block_drafter_alias_.has_value() && v_.dflash2.is_dspine2 != is_dspine2)) {
        throw std::runtime_error("Only one block drafter (dflash2, dspark, ubtree, or dspine2) may be configured");
      }
      if (is_dspine2 && !block_drafter_alias_.has_value()) {
        // The drafter proposes one greedy path; a package that leaves the policy out gets sampled turns with drafts.
        v_.dflash2.sampled_proposal = Config::Model::Dflash2::SampledProposal::GreedyPath;
      }
      local_block_drafter_alias_ = std::string{name};
      block_drafter_alias_ = is_dspark;
      v_.dflash2.is_dspark = is_dspark;
      v_.dflash2.is_dspine2 = is_dspine2;
      if (name == "ubtree") v_.dflash2.is_ubtree = true;
      v_.dflash2.configured_alias_is_dspark = is_dspark;
      return dflash2_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Model& v_;
  Encoder_Element encoder_{v_.encoder};
  Decoder_Element decoder_{v_.decoder};
  std::unique_ptr<Decoder_Element> draft_;
  Int_Array_Element eos_token_id_{v_.eos_token_id};
  Int_Array_Element tdt_durations_{v_.tdt_durations};
  StringArray_Element segment_separators_{v_.segment_separators};
  Vision_Element vision_{v_.vision};
  Embedding_Element embedding_{v_.embedding};
  Engram_Element engram_{v_.engram};
  Speech_Element speech_{v_.speech};
  AudioOutput_Element audio_output_{v_.audio_output};
  Joiner_Element joiner_{v_.joiner};
  VAD_Element vad_{v_.vad};
  Moonshine_Element moonshine_{v_.moonshine};
  Mtp_Element mtp_{v_.mtp};
  Qwen4Graph_Element qwen4_graph_{v_.qwen4_graph};
  Dflash2_Element dflash2_{v_.dflash2};
  std::optional<bool> block_drafter_alias_;
  // Spelling of the graph section seen in the current "model" object; distinct documents may use different spellings.
  std::optional<std::string> graph_spelling_;
  std::optional<std::string> local_block_drafter_alias_;
};

// Throws std::runtime_error (rather than std::overflow_error/std::invalid_argument) on failure.
// JSON::Parse_Value only re-throws with the offending field's path prepended when it sees a
// std::runtime_error, and the public C API boundary reports std::runtime_error, so every config
// parsing error must use that single type to keep messages (and behavior) consistent.
int SafeDoubleToInt(double x, std::string_view name) {
  // 1. Check for non-finite values (NaN, infinity)
  if (!std::isfinite(x)) {
    std::stringstream ss;
    ss << "Field '" << name << "' cannot be converted to int32 (NaN or Inf)";
    throw std::runtime_error(ss.str());
  }

  // 2. Check if the value is outside the representable range of an integer.
  constexpr double min_int_val = static_cast<double>(std::numeric_limits<int>::min());
  constexpr double max_int_val = static_cast<double>(std::numeric_limits<int>::max());

  if (x < min_int_val || x > max_int_val) {
    std::stringstream ss;
    ss << "Field '" << name << "' value " << x << " is out of int32 range ["
       << std::numeric_limits<int>::min() << ", " << std::numeric_limits<int>::max() << "]";
    throw std::runtime_error(ss.str());
  }

  // 3. Reject fractional values — these fields must be integral.
  if (x != std::trunc(x)) {
    std::stringstream ss;
    ss << "Field '" << name << "' value " << x << " is not an integer";
    throw std::runtime_error(ss.str());
  }

  // 4. Perform the cast.
  return static_cast<int>(x);
}

void ValidateTimestampConfiguration(const Config::Model& model) {
  if (model.timestamp_level == Config::TimestampLevel::Off) return;
  if (!ModelType::IsRNNT(model.type))
    throw std::runtime_error("Timestamp metadata requires a nemotron_speech model");
  if (model.sample_rate <= 0 || model.hop_length <= 0 || model.subsampling_factor <= 0)
    throw std::runtime_error("Timestamp metadata requires positive sample_rate, hop_length, and subsampling_factor");
  (void)GetSegmentGapThresholdFrames(model);
}

std::optional<int> GetSegmentGapThresholdFrames(const Config::Model& model) {
  return GetSegmentGapThresholdFrames(model.segment_gap_threshold_seconds, model.sample_rate,
                                      model.hop_length, model.subsampling_factor);
}

std::optional<int> GetSegmentGapThresholdFrames(std::optional<double> seconds, int sample_rate,
                                                int hop_length, int subsampling_factor) {
  if (!seconds) return std::nullopt;
  if (!std::isfinite(*seconds) || *seconds < 0.0) {
    throw std::runtime_error("segment_gap_threshold_seconds must be finite and >= 0");
  }
  if (sample_rate <= 0 || hop_length <= 0 || subsampling_factor <= 0) {
    throw std::runtime_error(
        "segment_gap_threshold_seconds requires positive sample_rate, hop_length, and subsampling_factor");
  }

  const int64_t samples_per_frame = static_cast<int64_t>(hop_length) * subsampling_factor;
  const double rounded_frames = std::round(
      *seconds * sample_rate / samples_per_frame);
  if (rounded_frames > std::numeric_limits<int>::max()) {
    throw std::runtime_error("segment_gap_threshold_seconds is too large");
  }
  return static_cast<int>(rounded_frames);
}

int64_t SafeDoubleToInt64(double x, std::string_view name) {
  if (!std::isfinite(x)) {
    throw std::runtime_error("Field '" + std::string(name) +
                             "' cannot be converted to int64 (NaN or Inf)");
  }

  // int64_t::max() rounds up to 2^63 as a double, so use an exclusive upper bound.
  constexpr double min_int64_val = -9223372036854775808.0;
  constexpr double max_int64_exclusive = 9223372036854775808.0;
  if (x < min_int64_val || x >= max_int64_exclusive) {
    std::stringstream ss;
    ss << "Field '" << name << "' value " << x << " is out of int64 range ["
       << std::numeric_limits<int64_t>::min() << ", " << std::numeric_limits<int64_t>::max() << "]";
    throw std::runtime_error(ss.str());
  }

  if (x != std::trunc(x)) {
    std::stringstream ss;
    ss << "Field '" << name << "' value " << x << " is not an integer";
    throw std::runtime_error(ss.str());
  }

  return static_cast<int64_t>(x);
}

struct Search_Element : JSON::Element {
  explicit Search_Element(Config::Search& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "min_length") {
      v_.min_length = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "max_length") {
      v_.max_length = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "batch_size") {
      v_.batch_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_beams") {
      v_.num_beams = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "num_return_sequences") {
      v_.num_return_sequences = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "top_k") {
      v_.top_k = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "top_p") {
      v_.top_p = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "temperature") {
      v_.temperature = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "repetition_penalty") {
      v_.repetition_penalty = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "length_penalty") {
      v_.length_penalty = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "no_repeat_ngram_size") {
      v_.no_repeat_ngram_size = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "diversity_penalty") {
      v_.diversity_penalty = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "length_penalty") {
      v_.length_penalty = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "random_seed") {
      v_.random_seed = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else if (name == "chunk_size") {
      double chunk_value = JSON::Get<double>(value);
      if (chunk_value > 0) {
        v_.chunk_size = static_cast<size_t>(chunk_value);
      } else {
        v_.chunk_size = std::nullopt;
      }
    } else if (name == "do_sample") {
      v_.do_sample = JSON::Get<bool>(value);
    } else if (name == "past_present_share_buffer") {
      v_.past_present_share_buffer = JSON::Get<bool>(value);
    } else if (name == "early_stopping") {
      v_.early_stopping = JSON::Get<bool>(value);
    } else if (name == "blank_penalty") {
      v_.blank_penalty = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "audio_interleaved") {
      v_.audio_interleaved = JSON::Get<bool>(value);
    } else if (name == "audio_temperature") {
      v_.audio_temperature = static_cast<float>(JSON::Get<double>(value));
    } else if (name == "audio_top_k") {
      v_.audio_top_k = SafeDoubleToInt(JSON::Get<double>(value), name);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Search& v_;
};

struct Speculative_Element : JSON::Element {
  explicit Speculative_Element(Config::Speculative& v, bool allow_target_only = false)
      : v_{v}, allow_target_only_{allow_target_only} {}

  // Draft widths (max_draft_tokens, min_adaptive_k) must be within [kMinK, kMaxDraftTokens].
  // This is a parse-time sanity bound, not a capability: the engine clamps the width again at
  // dispatch against the drafter geometry, the state-update capacity and kMaxDraftTokensPerStep.
  static constexpr int kMinK = 1;
  static constexpr int kMaxDraftTokens = Config::Speculative::kMaxDraftTokens;
  // ngram_size is the lookup key length, not a token count, so it does not share the draft bound.
  static constexpr int kMaxNGramSize = 16;

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "max_draft_tokens") {
      int k = SafeDoubleToInt(JSON::Get<double>(value), name);
      const int minimum = allow_target_only_ ? 0 : kMinK;
      if (k < minimum || k > kMaxDraftTokens)
        throw std::runtime_error(
            "speculative.max_draft_tokens must be between " + std::to_string(minimum) + " and " +
            std::to_string(kMaxDraftTokens) + " Got: " + std::to_string(k) + ".");
      v_.max_draft_tokens = k;
    } else if (name == "ngram_size") {
      const int ngram_size = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (ngram_size != 0 && (ngram_size < 2 || ngram_size > kMaxNGramSize))
        throw std::runtime_error(
            "speculative.ngram_size must be 0 or between 2 and " + std::to_string(kMaxNGramSize) +
            ". Got: " + std::to_string(ngram_size) + ".");
      v_.ngram_size = ngram_size;
    } else if (name == "ngram_chained_lookup") {
      v_.ngram_chained_lookup = JSON::Get<bool>(value);
    } else if (name == "min_adaptive_k") {
      const int min_adaptive_k = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (min_adaptive_k < 0 || min_adaptive_k > kMaxDraftTokens)
        throw std::runtime_error(
            "speculative.min_adaptive_k must be 0 or between " + std::to_string(kMinK) +
            " and " + std::to_string(kMaxDraftTokens) + ". Got: " +
            std::to_string(min_adaptive_k) + ".");
      v_.min_adaptive_k = min_adaptive_k;
    } else if (name == "cooldown") {
      v_.cooldown = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::Speculative& v_;
  bool allow_target_only_{};
};

uint64_t ParseRuntimeProfileMemoryBytes(JSON::Value& value, std::string_view name);

struct SnapshotCache_Element : JSON::Element {
  explicit SnapshotCache_Element(Config::Engine::DynamicBatching::SnapshotCache& v) : v_{v} {}
  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "directory") {
      v_.directory = JSON::Get<std::string_view>(value);
      return;
    }
    if (name != "vram_bytes" && name != "ram_bytes" && name != "disk_bytes") {
      throw JSON::unknown_value_error{};
    }
    const auto bytes = ParseRuntimeProfileMemoryBytes(value, name);
    if (bytes > std::numeric_limits<size_t>::max()) {
      throw std::out_of_range(std::string{name} + " exceeds size_t");
    }
    if (name == "vram_bytes") v_.vram_bytes = static_cast<size_t>(bytes);
    if (name == "ram_bytes") v_.ram_bytes = static_cast<size_t>(bytes);
    if (name == "disk_bytes") v_.disk_bytes = static_cast<size_t>(bytes);
  }

 private:
  Config::Engine::DynamicBatching::SnapshotCache& v_;
};

struct DynamicBatching_Element : JSON::Element {
  explicit DynamicBatching_Element(std::optional<Config::Engine::DynamicBatching>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (!v_)
      v_ = Config::Engine::DynamicBatching{};

    if (name == "block_size") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value <= 0)
        throw std::out_of_range("block_size must be > 0");
      v_->block_size = static_cast<size_t>(parsed_value);
    } else if (name == "num_blocks") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value <= 0)
        throw std::out_of_range("num_blocks must be > 0");
      v_->num_blocks = static_cast<size_t>(parsed_value);
    } else if (name == "device_memory_budget_bytes") {
      const auto bytes = ParseRuntimeProfileMemoryBytes(value, name);
      if (bytes == 0)
        throw std::out_of_range("device_memory_budget_bytes must be > 0");
      v_->device_memory_budget_bytes = bytes;
    } else if (name == "device_memory_headroom_bytes") {
      v_->device_memory_headroom_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "media_host_bytes" || name == "media_device_bytes") {
      const auto bytes = ParseRuntimeProfileMemoryBytes(value, name);
      if (bytes == 0 || bytes > std::numeric_limits<size_t>::max())
        throw std::out_of_range(std::string{name} + " must be positive and fit size_t");
      if (name == "media_host_bytes")
        v_->media_host_bytes = static_cast<size_t>(bytes);
      else
        v_->media_device_bytes = static_cast<size_t>(bytes);
    } else if (name == "gpu_utilization_factor") {
      const auto parsed_value = JSON::Get<double>(value);
      if (!std::isfinite(parsed_value) || parsed_value <= 0 || parsed_value > 1)
        throw std::out_of_range("gpu_utilization_factor must be > 0 and <= 1");
      v_->gpu_utilization_factor = static_cast<float>(parsed_value);
    } else if (name == "max_batch_size") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value <= 0)
        throw std::out_of_range("max_batch_size must be > 0");
      v_->max_batch_size = static_cast<size_t>(parsed_value);
    } else if (name == "max_scheduled_tokens") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value <= 0)
        throw std::out_of_range("max_scheduled_tokens must be > 0");
      v_->max_scheduled_tokens = static_cast<size_t>(parsed_value);
    } else if (name == "prefix_caching") {
      v_->prefix_caching = JSON::Get<bool>(value);
    } else if (name == "max_snapshots") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value < 0) throw std::out_of_range("max_snapshots must be >= 0");
      v_->max_snapshots = static_cast<size_t>(parsed_value);
    } else if (name == "dflash2_max_snapshots") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value < 0)
        throw std::out_of_range("dflash2_max_snapshots must be >= 0");
      v_->dflash2_max_snapshots = static_cast<size_t>(parsed_value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name != "snapshot_cache") throw JSON::unknown_value_error{};
    if (!v_) v_ = Config::Engine::DynamicBatching{};
    v_->snapshot_cache = {};
    v_->snapshot_cache.explicitly_set = true;
    snapshot_cache_ = std::make_unique<SnapshotCache_Element>(v_->snapshot_cache);
    return *snapshot_cache_;
  }

 private:
  std::optional<Config::Engine::DynamicBatching>& v_;
  std::unique_ptr<SnapshotCache_Element> snapshot_cache_;
};

struct StaticBatching_Element : JSON::Element {
  explicit StaticBatching_Element(std::optional<Config::Engine::StaticBatching>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (!v_)
      v_ = Config::Engine::StaticBatching{};

    if (name == "max_batch_size") {
      const auto parsed_value = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (parsed_value <= 0)
        throw std::runtime_error("max_batch_size must be > 0");
      v_->max_batch_size = static_cast<size_t>(parsed_value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  std::optional<Config::Engine::StaticBatching>& v_;
};

struct Engine_Element : JSON::Element {
  explicit Engine_Element(Config::Engine& v) : v_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "dynamic_batching") {
      if (v_.static_batching)
        v_.static_batching.reset();
      return dynamic_batching_;
    } else if (name == "static_batching") {
      if (v_.dynamic_batching)
        v_.dynamic_batching.reset();
      return static_batching_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::Engine& v_;
  DynamicBatching_Element dynamic_batching_{v_.dynamic_batching};
  StaticBatching_Element static_batching_{v_.static_batching};
};

uint64_t ParseRuntimeProfileMemoryBytes(JSON::Value& value, std::string_view name) {
  constexpr double kLargestExactlyRepresentableInteger = 9007199254740991.0;
  const double parsed = JSON::Get<double>(value);
  if (!std::isfinite(parsed) || parsed < 0 || std::floor(parsed) != parsed ||
      parsed > kLargestExactlyRepresentableInteger) {
    throw std::out_of_range(std::string{name} + " must be a non-negative integer byte count");
  }
  return static_cast<uint64_t>(parsed);
}

struct RuntimeProfileEligibility_Element : JSON::Element {
  explicit RuntimeProfileEligibility_Element(Config::RuntimeProfile::Eligibility& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "minimum_total_device_memory_bytes") {
      v_.minimum_total_device_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "maximum_total_device_memory_bytes") {
      v_.maximum_total_device_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "minimum_free_device_memory_bytes") {
      v_.minimum_free_device_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "maximum_free_device_memory_bytes") {
      v_.maximum_free_device_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "minimum_effective_host_memory_bytes") {
      v_.minimum_effective_host_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "maximum_effective_host_memory_bytes") {
      v_.maximum_effective_host_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "minimum_available_host_memory_bytes") {
      v_.minimum_available_host_memory_bytes = ParseRuntimeProfileMemoryBytes(value, name);
    } else if (name == "is_integrated" || name == "is_integrated_device") {
      v_.is_integrated = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::RuntimeProfile::Eligibility& v_;
};

struct RuntimeProfileDynamicBatching_Element : JSON::Element {
  explicit RuntimeProfileDynamicBatching_Element(Config::RuntimeProfile::Overlay::DynamicBatching& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "media_host_bytes" || name == "media_device_bytes") {
      const auto bytes = ParseRuntimeProfileMemoryBytes(value, name);
      if (bytes == 0 || bytes > std::numeric_limits<size_t>::max())
        throw std::out_of_range(std::string{name} + " must be a positive size_t byte count.");
      if (name == "media_host_bytes")
        v_.media_host_bytes = static_cast<size_t>(bytes);
      else
        v_.media_device_bytes = static_cast<size_t>(bytes);
      return;
    }
    if (name == "device_memory_headroom_bytes") {
      v_.device_memory_headroom_bytes = ParseRuntimeProfileMemoryBytes(value, name);
      return;
    }
    if (name == "prefix_caching") {
      v_.prefix_caching = JSON::Get<bool>(value);
      return;
    }
    const auto parsed = SafeDoubleToInt(JSON::Get<double>(value), name);
    if (parsed < 0 ||
        (parsed == 0 && name != "max_snapshots" && name != "dflash2_max_snapshots")) {
      throw std::out_of_range(std::string{name} +
                              (name == "max_snapshots" || name == "dflash2_max_snapshots"
                                   ? " must be >= 0"
                                   : " must be > 0"));
    }
    if (name == "num_blocks") {
      v_.num_blocks = static_cast<size_t>(parsed);
    } else if (name == "max_batch_size") {
      v_.max_batch_size = static_cast<size_t>(parsed);
    } else if (name == "max_scheduled_tokens") {
      v_.max_scheduled_tokens = static_cast<size_t>(parsed);
    } else if (name == "max_snapshots") {
      v_.max_snapshots = static_cast<size_t>(parsed);
    } else if (name == "dflash2_max_snapshots") {
      v_.dflash2_max_snapshots = static_cast<size_t>(parsed);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name != "snapshot_cache") throw JSON::unknown_value_error{};
    v_.snapshot_cache = Config::Engine::DynamicBatching::SnapshotCache{};
    v_.snapshot_cache->explicitly_set = true;
    snapshot_cache_ = std::make_unique<SnapshotCache_Element>(*v_.snapshot_cache);
    return *snapshot_cache_;
  }

 private:
  Config::RuntimeProfile::Overlay::DynamicBatching& v_;
  std::unique_ptr<SnapshotCache_Element> snapshot_cache_;
};

// The session options that SessionOptions_Element parses into typed fields. Everything else is an ORT config entry.
bool IsTypedSessionOptionName(std::string_view name) {
  static constexpr std::string_view kTypedNames[] = {
      "log_id", "enable_profiling", "intra_op_num_threads", "inter_op_num_threads", "log_severity_level",
      "log_verbosity_level", "enable_cpu_mem_arena", "enable_mem_pattern", "use_deterministic_compute",
      "graph_optimization_level", "custom_ops_library", "custom_ops_libraries"};
  return std::find(std::begin(kTypedNames), std::end(kTypedNames), name) != std::end(kTypedNames);
}

struct RuntimeProfileSessionOptions_Element : JSON::Element {
  explicit RuntimeProfileSessionOptions_Element(std::map<std::string, std::string>& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    // A profile only overlays ORT config entries. A typed option would be passed to AddConfigEntry and have no effect.
    if (IsTypedSessionOptionName(name)) {
      throw std::runtime_error("runtime profile session_options only accept ORT config entries; '" +
                               std::string{name} + "' is a typed session option");
    }
    v_[std::string{name}] = std::string{JSON::Get<std::string_view>(value)};
  }

 private:
  std::map<std::string, std::string>& v_;
};

struct RuntimeProfileDecoder_Element : JSON::Element {
  explicit RuntimeProfileDecoder_Element(Config::RuntimeProfile::Overlay::Model& v)
      : v_{v}, session_options_{v.decoder_session_options} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.decoder_filename = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") {
      return session_options_;
    }
    if (name == "kv_cache") {
      v_.decoder_kv_cache = Config::Model::Decoder::KvCache{};
      kv_cache_ = std::make_unique<KvCache_Element>(v_.decoder_kv_cache);
      return *kv_cache_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::RuntimeProfile::Overlay::Model& v_;
  RuntimeProfileSessionOptions_Element session_options_;
  std::unique_ptr<KvCache_Element> kv_cache_;
};

struct RuntimeProfileFilename_Element : JSON::Element {
  explicit RuntimeProfileFilename_Element(std::optional<std::string>& filename) : filename_{filename} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name != "filename") throw JSON::unknown_value_error{};
    filename_ = JSON::Get<std::string_view>(value);
  }

 private:
  std::optional<std::string>& filename_;
};

struct RuntimeProfileDflash2_Element : JSON::Element {
  explicit RuntimeProfileDflash2_Element(Config::RuntimeProfile::Overlay::Model& v)
      : v_{v}, session_options_{v.dflash2_session_options} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "filename") {
      v_.dflash2_filename = JSON::Get<std::string_view>(value);
      return;
    }
    Config::Model::Dflash2 parsed;
    Dflash2_Element element{parsed};  // checks the range as in the base config
    element.OnValue(name, value);
    if (name == "max_verify_rows") {
      v_.dflash2.max_verify_rows = parsed.max_verify_rows;
    } else if (name == "max_drafting_requests") {
      v_.dflash2.max_drafting_requests = parsed.max_drafting_requests;
    } else if (name == "tree_budget") {
      v_.dflash2.tree_budget = parsed.tree_budget;
    } else if (name == "supertree_width") {
      v_.dflash2.supertree_width = parsed.supertree_width;
    } else if (name == "adaptive_tree_budget") {
      v_.dflash2.adaptive_tree_budget = parsed.adaptive_tree_budget;
    } else if (name == "adaptive_tree_cost_ratio") {
      v_.dflash2.adaptive_tree_cost_ratio = parsed.adaptive_tree_cost_ratio;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "session_options") return session_options_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::RuntimeProfile::Overlay::Model& v_;
  RuntimeProfileSessionOptions_Element session_options_;
};

struct RuntimeProfileQwen4GraphPrefill_Element : JSON::Element {
  explicit RuntimeProfileQwen4GraphPrefill_Element(Config::RuntimeProfile::Overlay::Model::Qwen4GraphPrefill& v)
      : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "chunk") {
      const int chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (chunk < 0) throw std::runtime_error("prefill.chunk must not be negative (0 selects the default)");
      v_.chunk = chunk;
    } else if (name == "max_chunk") {
      const int max_chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (max_chunk <= 0) throw std::out_of_range("prefill.max_chunk must be > 0");
      v_.max_chunk = max_chunk;
    } else if (name == "min_chunk") {
      const int min_chunk = SafeDoubleToInt(JSON::Get<double>(value), name);
      if (min_chunk <= 0) throw std::out_of_range("prefill.min_chunk must be > 0");
      v_.min_chunk = min_chunk;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::RuntimeProfile::Overlay::Model::Qwen4GraphPrefill& v_;
};

struct RuntimeProfileQwen4Graph_Element : JSON::Element {
  explicit RuntimeProfileQwen4Graph_Element(Config::RuntimeProfile::Overlay::Model& v)
      : v_{v}, prefill_{v.qwen4_graph_prefill} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "warmup") {
      v_.qwen4_graph_warmup = JSON::Get<bool>(value);
    } else if (name == "verify_row_cost") {
      v_.qwen4_graph_verify_row_cost = GetVerifyRowCost(value);
    } else if (name == "tree_batch_rows") {
      v_.qwen4_graph_tree_batch_rows = GetTreeBatchRows(value);
    } else if (name == "share_tree_rows") {
      v_.qwen4_graph_share_tree_rows = JSON::Get<bool>(value);
    } else if (name == "host_embedding") {
      v_.qwen4_graph_host_embedding = JSON::Get<bool>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "prefill") return prefill_;
    throw JSON::unknown_value_error{};
  }

 private:
  Config::RuntimeProfile::Overlay::Model& v_;
  RuntimeProfileQwen4GraphPrefill_Element prefill_;
};

struct RuntimeProfileMtp_Element : JSON::Element {
  explicit RuntimeProfileMtp_Element(std::optional<bool>& enabled) : enabled_{enabled} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name != "enabled") throw JSON::unknown_value_error{};
    enabled_ = JSON::Get<bool>(value);
  }

 private:
  std::optional<bool>& enabled_;
};

struct RuntimeProfileModel_Element : JSON::Element {
  explicit RuntimeProfileModel_Element(Config::RuntimeProfile::Overlay::Model& v)
      : decoder_{v},
        embedding_{v.embedding_filename},
        dflash2_{v},
        mtp_{v.mtp_enabled},
        qwen4_graph_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "decoder") return decoder_;
    if (name == "embedding") return embedding_;
    if (name == "dflash2" || name == "ubtree") return dflash2_;
    if (name == "mtp") return mtp_;
    if (name == "qwen4_graph" || name == "qwen38_graph") {
      CheckQwen4GraphSpelling(graph_spelling_, name, "overlay.model");
      return qwen4_graph_;
    }
    throw JSON::unknown_value_error{};
  }

  void OnComplete(bool /*empty*/) override { graph_spelling_.reset(); }

 private:
  RuntimeProfileDecoder_Element decoder_;
  RuntimeProfileFilename_Element embedding_;
  RuntimeProfileDflash2_Element dflash2_;
  RuntimeProfileMtp_Element mtp_;
  RuntimeProfileQwen4Graph_Element qwen4_graph_;
  std::optional<std::string> graph_spelling_;
};

struct RuntimeProfileEngine_Element : JSON::Element {
  explicit RuntimeProfileEngine_Element(Config::RuntimeProfile::Overlay::DynamicBatching& v)
      : dynamic_batching_{v} {}

  Element& OnObject(std::string_view name) override {
    if (name == "dynamic_batching") return dynamic_batching_;
    throw JSON::unknown_value_error{};
  }

 private:
  RuntimeProfileDynamicBatching_Element dynamic_batching_;
};

struct RuntimeProfileSearch_Element : JSON::Element {
  explicit RuntimeProfileSearch_Element(Config::RuntimeProfile::Overlay::Search& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    const auto parsed = SafeDoubleToInt(JSON::Get<double>(value), name);
    if (parsed <= 0) {
      throw std::out_of_range(std::string{name} + " must be > 0");
    }
    if (name == "chunk_size") {
      v_.chunk_size = static_cast<size_t>(parsed);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::RuntimeProfile::Overlay::Search& v_;
};

struct RuntimeProfileSpeculative_Element : JSON::Element {
  explicit RuntimeProfileSpeculative_Element(Config::RuntimeProfile::Overlay::Speculative& v) : v_{v} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    const auto parsed = SafeDoubleToInt(JSON::Get<double>(value), name);
    if (parsed <= 0) {
      throw std::out_of_range(std::string{name} + " must be > 0");
    }
    if (name == "max_draft_tokens") {
      if (parsed > Speculative_Element::kMaxDraftTokens) {
        throw std::out_of_range("max_draft_tokens must be <= " + std::to_string(Speculative_Element::kMaxDraftTokens));
      }
      v_.max_draft_tokens = parsed;
    } else {
      throw JSON::unknown_value_error{};
    }
  }

 private:
  Config::RuntimeProfile::Overlay::Speculative& v_;
};

struct RuntimeProfileOverlay_Element : JSON::Element {
  explicit RuntimeProfileOverlay_Element(Config::RuntimeProfile::Overlay& v)
      : model_{v.model}, engine_{v.dynamic_batching}, search_{v.search}, speculative_{v.speculative} {}

  Element& OnObject(std::string_view name) override {
    if (name == "model") return model_;
    if (name == "engine") return engine_;
    if (name == "search") return search_;
    if (name == "speculative") return speculative_;
    throw JSON::unknown_value_error{};
  }

 private:
  RuntimeProfileModel_Element model_;
  RuntimeProfileEngine_Element engine_;
  RuntimeProfileSearch_Element search_;
  RuntimeProfileSpeculative_Element speculative_;
};

struct RuntimeProfile_Element : JSON::Element {
  explicit RuntimeProfile_Element(Config::RuntimeProfile& v)
      : v_{v}, eligibility_{v.eligibility}, overlay_{v.overlay} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name == "id") {
      v_.id = JSON::Get<std::string_view>(value);
    } else {
      throw JSON::unknown_value_error{};
    }
  }

  Element& OnObject(std::string_view name) override {
    if (name == "eligibility") {
      return eligibility_;
    }
    if (name == "overlay") {
      return overlay_;
    }
    throw JSON::unknown_value_error{};
  }

 private:
  Config::RuntimeProfile& v_;
  RuntimeProfileEligibility_Element eligibility_;
  RuntimeProfileOverlay_Element overlay_;
};

struct RuntimeProfiles_Element : JSON::Element {
  explicit RuntimeProfiles_Element(std::vector<Config::RuntimeProfile>& v) : v_{v} {}

  Element& OnObject(std::string_view) override {
    auto& profile = v_.emplace_back();
    element_ = std::make_unique<RuntimeProfile_Element>(profile);
    return *element_;
  }

 private:
  std::vector<Config::RuntimeProfile>& v_;
  std::unique_ptr<RuntimeProfile_Element> element_;
};

// Validates that a config-specified filename/path stays inside the model directory.
// Throws std::runtime_error if the path is absolute, contains a Windows drive/UNC root,
// or contains a ".." path traversal component. Empty paths are allowed (no-op). The
// optional context label is prepended to error messages so callers can identify which
// config field caused the failure.
void ValidateConfigPath(const std::string& path, std::string_view context) {
  if (path.empty()) return;

  auto make_error = [&](const std::string& msg) -> std::string {
    return context.empty() ? msg : (std::string{context} + ": " + msg);
  };

  // Reject absolute paths: Unix "/" or Windows drive letters "C:" / "C:\" or UNC "\\"
  if (path[0] == '/' || path[0] == '\\') {
    throw std::runtime_error(make_error("Config path must be a relative path under the model directory, got: " + path));
  }
#ifdef _WIN32
  if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':') {
    throw std::runtime_error(make_error("Config path must be a relative path under the model directory, got: " + path));
  }
#endif

  // Reject path traversal ".." components. Split on '/' and '\\' and check each component.
  std::string component;
  for (size_t i = 0; i <= path.size(); ++i) {
    if (i == path.size() || path[i] == '/' || path[i] == '\\') {
      if (component == "..") {
        throw std::runtime_error(make_error("Config path must not contain path traversal (..): " + path));
      }
      component.clear();
    } else {
      component += path[i];
    }
  }
}

template <typename T>
bool ExactConditionsIntersect(const std::optional<T>& first, const std::optional<T>& second) {
  return !first || !second || *first == *second;
}

bool EligibilitiesIntersect(const Config::RuntimeProfile::Eligibility& a,
                            const Config::RuntimeProfile::Eligibility& b) {
  const auto minimum_total = std::max(*a.minimum_total_device_memory_bytes,
                                      *b.minimum_total_device_memory_bytes);
  const auto maximum_total = std::min(a.maximum_total_device_memory_bytes.value_or(
                                          std::numeric_limits<uint64_t>::max()),
                                      b.maximum_total_device_memory_bytes.value_or(
                                          std::numeric_limits<uint64_t>::max()));
  const auto minimum_free = std::max(a.minimum_free_device_memory_bytes.value_or(0),
                                     b.minimum_free_device_memory_bytes.value_or(0));
  const auto maximum_free = std::min(a.maximum_free_device_memory_bytes.value_or(
                                         std::numeric_limits<uint64_t>::max()),
                                     b.maximum_free_device_memory_bytes.value_or(
                                         std::numeric_limits<uint64_t>::max()));
  const auto minimum_host = std::max(a.minimum_effective_host_memory_bytes.value_or(0),
                                     b.minimum_effective_host_memory_bytes.value_or(0));
  const auto maximum_host = std::min(a.maximum_effective_host_memory_bytes.value_or(
                                         std::numeric_limits<uint64_t>::max()),
                                     b.maximum_effective_host_memory_bytes.value_or(
                                         std::numeric_limits<uint64_t>::max()));
  const auto minimum_available_host = std::max(a.minimum_available_host_memory_bytes.value_or(0),
                                               b.minimum_available_host_memory_bytes.value_or(0));
  return minimum_total <= maximum_total && minimum_free <= maximum_free &&
         minimum_free <= maximum_total && minimum_host <= maximum_host &&
         minimum_available_host <= maximum_host &&
         ExactConditionsIntersect(a.is_integrated, b.is_integrated);
}

bool MatchesEligibility(const Config::RuntimeProfile::Eligibility& eligibility,
                        const RuntimeProfileDeviceFacts& device) {
  return device.total_device_memory_bytes >= *eligibility.minimum_total_device_memory_bytes &&
         (!eligibility.maximum_total_device_memory_bytes ||
          device.total_device_memory_bytes <= *eligibility.maximum_total_device_memory_bytes) &&
         (!eligibility.minimum_free_device_memory_bytes ||
          (device.free_device_memory_bytes &&
           *device.free_device_memory_bytes >= *eligibility.minimum_free_device_memory_bytes)) &&
         (!eligibility.maximum_free_device_memory_bytes ||
          (device.free_device_memory_bytes &&
           *device.free_device_memory_bytes <= *eligibility.maximum_free_device_memory_bytes)) &&
         (!eligibility.minimum_effective_host_memory_bytes ||
          (device.effective_host_memory_bytes &&
           *device.effective_host_memory_bytes >= *eligibility.minimum_effective_host_memory_bytes)) &&
         (!eligibility.maximum_effective_host_memory_bytes ||
          (device.effective_host_memory_bytes &&
           *device.effective_host_memory_bytes <= *eligibility.maximum_effective_host_memory_bytes)) &&
         (!eligibility.minimum_available_host_memory_bytes ||
          (device.available_host_memory_bytes &&
           *device.available_host_memory_bytes >= *eligibility.minimum_available_host_memory_bytes)) &&
         (!eligibility.is_integrated ||
          (device.is_integrated && *device.is_integrated == *eligibility.is_integrated));
}

void ValidateRuntimeProfiles(const Config& config) {
  std::unordered_set<std::string> ids;
  for (const auto& profile : config.runtime_profiles) {
    if (profile.id.empty()) {
      throw std::runtime_error("runtime profile id must not be empty");
    }
    if (!ids.insert(profile.id).second) {
      throw std::runtime_error("duplicate runtime profile id: " + profile.id);
    }
    if (!profile.eligibility.minimum_total_device_memory_bytes) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' is missing minimum_total_device_memory_bytes");
    }
    if (profile.eligibility.maximum_total_device_memory_bytes &&
        *profile.eligibility.maximum_total_device_memory_bytes <
            *profile.eligibility.minimum_total_device_memory_bytes) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' has maximum_total_device_memory_bytes below its minimum");
    }
    if (profile.eligibility.maximum_free_device_memory_bytes &&
        *profile.eligibility.maximum_free_device_memory_bytes <
            profile.eligibility.minimum_free_device_memory_bytes.value_or(0)) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' has maximum_free_device_memory_bytes below its minimum");
    }
    if (profile.eligibility.minimum_free_device_memory_bytes &&
        profile.eligibility.maximum_total_device_memory_bytes &&
        *profile.eligibility.minimum_free_device_memory_bytes >
            *profile.eligibility.maximum_total_device_memory_bytes) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' requires more free device memory than its maximum total");
    }
    if (profile.eligibility.maximum_effective_host_memory_bytes &&
        *profile.eligibility.maximum_effective_host_memory_bytes <
            profile.eligibility.minimum_effective_host_memory_bytes.value_or(0)) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' has maximum_effective_host_memory_bytes below its minimum");
    }
    // The available host memory never exceeds the effective host memory.
    if (profile.eligibility.minimum_available_host_memory_bytes &&
        profile.eligibility.maximum_effective_host_memory_bytes &&
        *profile.eligibility.minimum_available_host_memory_bytes >
            *profile.eligibility.maximum_effective_host_memory_bytes) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' requires more available host memory than its maximum effective host memory");
    }
    const auto& batching = profile.overlay.dynamic_batching;
    const auto& search = profile.overlay.search;
    if (profile.overlay.model.decoder_filename && profile.overlay.model.decoder_filename->empty()) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' has an empty model.decoder.filename");
    }
    if (profile.overlay.model.decoder_filename) {
      ValidateConfigPath(*profile.overlay.model.decoder_filename,
                         "runtime profile '" + profile.id + "' model.decoder.filename");
    }
    for (const auto& [filename, field] : {
             std::pair{profile.overlay.model.embedding_filename, "embedding"},
             std::pair{profile.overlay.model.dflash2_filename, "dflash2"}}) {
      if (!filename) continue;
      const std::string path = "runtime profile '" + profile.id + "' model." + field + ".filename";
      if (filename->empty()) {
        throw std::runtime_error(path + " must be non-empty");
      }
      ValidateConfigPath(*filename, path);
    }
    const auto& prefill = profile.overlay.model.qwen4_graph_prefill;
    const bool has_graph_overlay = prefill.chunk || prefill.max_chunk || prefill.min_chunk ||
                                   profile.overlay.model.qwen4_graph_warmup ||
                                   profile.overlay.model.qwen4_graph_verify_row_cost ||
                                   profile.overlay.model.qwen4_graph_tree_batch_rows ||
                                   profile.overlay.model.qwen4_graph_share_tree_rows ||
                                   profile.overlay.model.qwen4_graph_host_embedding;
    if (has_graph_overlay && !ModelType::IsQwen4Graph(config.model.type)) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' model.qwen4_graph applies only to model.type qwen4_graph, not '" +
                               config.model.type + "'");
    }
    if (!profile.overlay.model.decoder_filename &&
        !profile.overlay.model.embedding_filename && !profile.overlay.model.dflash2_filename &&
        !profile.overlay.model.dflash2.HasAny() && profile.overlay.model.dflash2_session_options.empty() &&
        profile.overlay.model.decoder_session_options.empty() &&
        !profile.overlay.model.decoder_kv_cache && !profile.overlay.model.mtp_enabled && !has_graph_overlay &&
        !batching.num_blocks && !batching.device_memory_headroom_bytes && !batching.max_batch_size &&
        !batching.max_scheduled_tokens && !batching.prefix_caching &&
        !batching.max_snapshots && !batching.snapshot_cache && !search.chunk_size &&
        !batching.dflash2_max_snapshots && !batching.media_host_bytes && !batching.media_device_bytes &&
        !profile.overlay.speculative.max_draft_tokens) {
      throw std::runtime_error("runtime profile '" + profile.id +
                               "' does not contain any overlay fields");
    }
  }

  for (size_t first = 0; first < config.runtime_profiles.size(); ++first) {
    const auto& a = config.runtime_profiles[first];
    for (size_t second = first + 1; second < config.runtime_profiles.size(); ++second) {
      const auto& b = config.runtime_profiles[second];
      if (EligibilitiesIntersect(a.eligibility, b.eligibility)) {
        throw std::runtime_error("runtime profile eligibility ranges overlap: '" +
                                 a.id + "' and '" + b.id + "'");
      }
    }
  }
}

void SetSearchNumber(Config::Search& search, std::string_view name, double value) {
  try {
    Search_Element(search).OnValue(name, value);
  } catch (...) {
    JSON::TranslateException(name);
  }
}

void SetSearchBool(Config::Search& search, std::string_view name, bool value) {
  try {
    Search_Element(search).OnValue(name, value);
  } catch (...) {
    JSON::TranslateException(name);
  }
}

void SetSpeculativeNumber(Config::Speculative& speculative, std::string_view name, double value) {
  try {
    Speculative_Element(speculative).OnValue(name, value);
  } catch (...) {
    JSON::TranslateException(name);
  }
}

void SetSpeculativeBool(Config::Speculative& speculative, std::string_view name, bool value) {
  try {
    Speculative_Element(speculative).OnValue(name, value);
  } catch (...) {
    JSON::TranslateException(name);
  }
}

void ClearProviders(Config& config) {
  config.model.decoder.session_options.providers.clear();
}

// Escape a string for safe embedding inside a JSON string literal. Prevents JSON
// injection when caller-supplied values are concatenated into a JSON document that
// will subsequently be parsed (e.g. in SetProviderOption below). Handles the
// mandatory JSON escapes: quote, backslash, and the C0 control-character shortcuts
// that the local JSON parser understands (\b \f \n \r \t).
//
// Other C0 control characters (< 0x20) have no shortcut and would require a
// \uXXXX escape, which the local JSON parser in src/json.cpp does not support
// (it throws "Unsupported uXXXX code used"). Since provider option names and
// values are configuration strings that are not expected to contain raw
// control characters, reject them here with a clear error rather than
// producing JSON that the parser cannot consume.
static std::string EscapeJsonString(std::string_view s) {
  std::string result;
  result.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '"':
        result += "\\\"";
        break;
      case '\\':
        result += "\\\\";
        break;
      case '\b':
        result += "\\b";
        break;
      case '\f':
        result += "\\f";
        break;
      case '\n':
        result += "\\n";
        break;
      case '\r':
        result += "\\r";
        break;
      case '\t':
        result += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          throw std::runtime_error(
              "Unsupported control character in provider option string (code " +
              std::to_string(static_cast<unsigned char>(c)) + ")");
        }
        result += c;
        break;
    }
  }
  return result;
}

void SetProviderOption(Config& config, std::string_view provider_name, std::string_view option_name, std::string_view option_value) {
  // Normalize the provider name once
  auto normalized_provider = NormalizeProviderName(provider_name);

  // Ensure provider is in the providers list
  if (!contains(config.model.decoder.session_options.providers, normalized_provider)) {
    config.model.decoder.session_options.providers.push_back(std::string(normalized_provider));
  }

  // Remove any existing options with the same name to avoid duplicates
  for (auto& provider_options : config.model.decoder.session_options.provider_options) {
    if (provider_options.name == normalized_provider && !option_name.empty()) {
      provider_options.options.erase(
          std::remove_if(provider_options.options.begin(),
                         provider_options.options.end(),
                         [&option_name](const Config::NamedString& opt) {
                           return opt.first == option_name;
                         }),
          provider_options.options.end());
    }
  }

  // JSON-escape all caller-supplied string fragments before concatenating them into the
  // JSON document. Without escaping, quote/backslash characters in the provider name,
  // option_name, or option_value would let a caller inject arbitrary JSON structure
  // (sibling keys, new provider entries, etc.) into the parsed configuration.
  std::ostringstream json;
  json << R"({")" << EscapeJsonString(normalized_provider) << R"(":{)";
  if (!option_name.empty()) {
    json << R"(")" << EscapeJsonString(option_name) << R"(":")" << EscapeJsonString(option_value) << R"(")";
  }
  json << R"(}})";

  ProviderOptionsArray_Element element{config.model.decoder.session_options.provider_options};
  JSON::Parse(element, json.str());
  if (normalized_provider == "cuda" && option_name == "enable_cuda_graph") {
    for (auto& entry : config.model.decoder.session_options.config_entries) {
      if (entry.first == "ep.cuda.enable_cuda_graph") entry.second = option_value;
    }
  }
}

size_t GraphTimingWarmupRuns(const Config::SessionOptions& session_options) {
  // CUDA EP variants warm up eagerly before recording a graph. The current default is two
  // eager runs; include the capture run itself. Allow extra warmup from either the provider
  // bridge or plugin settings without depending on which CUDA EP was loaded.
  size_t warmup_and_capture = 3;
  const auto consider = [&](const std::string& value) {
    try {
      const int warmup = std::stoi(value);
      if (warmup >= 0) {
        warmup_and_capture = std::max(warmup_and_capture, static_cast<size_t>(warmup) + 1);
      }
    } catch (const std::invalid_argument&) {
      // Not a warmup count.
    } catch (const std::out_of_range&) {
      // Not a warmup count supported by the provider.
    }
  };
  for (const auto& provider : session_options.provider_options) {
    if (provider.name != "cuda") continue;
    for (const auto& [key, value] : provider.options) {
      if (key == "min_num_runs_before_cuda_graph_capture") consider(value);
    }
  }
  for (const auto& [key, value] : session_options.config_entries) {
    if (key == "ep.cuda.min_num_runs_before_cuda_graph_capture" ||
        key == "ep.cudaexecutionprovider.min_num_runs_before_cuda_graph_capture") {
      consider(value);
    }
  }
  return warmup_and_capture;
}

bool IsGraphCaptureEnabled(const Config::SessionOptions& session_options) {
  for (const auto& provider : session_options.providers) {
    const auto provider_options = std::find_if(session_options.provider_options.begin(),
                                               session_options.provider_options.end(),
                                               [&provider](const Config::ProviderOptions& po) {
                                                 return po.name == provider;
                                               });
    if (provider_options != session_options.provider_options.end()) {
      if (provider_options->name == "cuda") {
        for (auto it = session_options.config_entries.rbegin(); it != session_options.config_entries.rend(); ++it) {
          if (it->first == "ep.cuda.enable_cuda_graph") {
            return it->second == "1";
          }
        }
        for (const auto& value : provider_options->options) {
          if (value.first == "enable_cuda_graph" && value.second == "1") {
            return true;
          }
        }
        return false;
      } else if (provider_options->name == "DML") {
        // Graph capture defaults to ON for DML but can be opted out via the
        // provider option "enable_graph_capture": "0". Captured-command-list
        // replay computes wrong logits on some D3D12 devices (observed on the
        // Xbox Series S Dev-Mode driver: deterministic garbage from the same
        // model that is correct on CPU EP and on non-captured ORT sessions).
        for (const auto& value : provider_options->options) {
          if (value.first == "enable_graph_capture" && value.second == "0") {
            return false;
          }
        }
        return true;
      } else if (provider_options->name == "AMDGPU") {
        // Graph capture defaults to ON for the AMDGPU umbrella EP (both the MIGraphX and DirectX
        // backends) and can be opted out per model via the provider option "enable_graph_capture": "0"
        // (like DML). The MIGraphX backend relies on capture being on by default; non-decoder
        // sub-sessions are already forced off via the disable_graph_capture flag in
        // AppendExecutionProvider.
        for (const auto& value : provider_options->options) {
          if (value.first == "enable_graph_capture" && value.second == "0") {
            return false;
          }
        }
        return true;
      } else if (provider_options->name == "WebGPU") {
        for (const auto& value : provider_options->options) {
          if (value.first == "enableGraphCapture" && value.second == "1") {
            return true;
          }
        }
        return false;
      } else if (provider_options->name == "NvTensorRtRtx") {
        for (const auto& value : provider_options->options) {
          if (value.first == "enable_cuda_graph" && value.second == "1") {
            return true;
          }
        }
        return false;
      }
    }
  }

  return false;
}

bool SyncCudaGraphProviderOption(Config::SessionOptions& session_options) {
  const auto entry = std::find_if(session_options.config_entries.rbegin(), session_options.config_entries.rend(),
                                  [](const auto& e) { return e.first == "ep.cuda.enable_cuda_graph"; });
  if (entry == session_options.config_entries.rend()) return false;
  bool changed = false;
  for (auto& po : session_options.provider_options) {
    if (po.name != "cuda") continue;
    bool found = false;
    for (auto& opt : po.options) {
      if (opt.first == "enable_cuda_graph") {
        changed = changed || opt.second != entry->second;
        opt.second = entry->second;
        found = true;
      }
    }
    if (!found) {
      po.options.emplace_back("enable_cuda_graph", entry->second);
      changed = true;
    }
  }
  return changed;
}

std::optional<std::string> GetCudaGraphProviderOption(const Config::SessionOptions& session_options) {
  std::optional<std::string> value;
  for (const auto& po : session_options.provider_options) {
    if (po.name != "cuda") continue;
    for (const auto& opt : po.options) {
      if (opt.first == "enable_cuda_graph") value = opt.second;
    }
  }
  return value;
}

bool IsMultiProfileEnabled(const Config::SessionOptions& session_options) {
  for (const auto& provider : session_options.providers) {
    const auto provider_options = std::find_if(session_options.provider_options.begin(),
                                               session_options.provider_options.end(),
                                               [&provider](const Config::ProviderOptions& po) {
                                                 return po.name == provider;
                                               });
    if (provider_options != session_options.provider_options.end()) {
      if (provider_options->name == "NvTensorRtRtx") {
        for (const auto& value : provider_options->options) {
          if (value.first == "nv_multi_profile_enable" && value.second == "1") {
            return true;
          }
        }
      }
    }
  }
  return false;
}

void SetDecoderProviderOptionsHardwareDeviceType(Config& config, std::string_view provider_name, std::string_view hardware_device_type) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider) {
      if (!provider_option.device_filtering_options) {
        provider_option.device_filtering_options = Config::DeviceFilteringOptions{};
      }
      provider_option.device_filtering_options->hardware_device_type = ParseHardwareDeviceType(hardware_device_type);
    }
  }
}

void SetDecoderProviderOptionsHardwareDeviceId(Config& config, std::string_view provider_name, uint32_t hardware_device_id) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider) {
      if (!provider_option.device_filtering_options) {
        provider_option.device_filtering_options = Config::DeviceFilteringOptions{};
      }
      provider_option.device_filtering_options->hardware_device_id = hardware_device_id;
    }
  }
}

void SetDecoderProviderOptionsHardwareVendorId(Config& config, std::string_view provider_name, uint32_t hardware_vendor_id) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider) {
      if (!provider_option.device_filtering_options) {
        provider_option.device_filtering_options = Config::DeviceFilteringOptions{};
      }
      provider_option.device_filtering_options->hardware_vendor_id = hardware_vendor_id;
    }
  }
}

void ClearDecoderProviderOptionsHardwareDeviceType(Config& config, std::string_view provider_name) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider && provider_option.device_filtering_options) {
      provider_option.device_filtering_options->hardware_device_type = std::nullopt;
    }
  }
}

void ClearDecoderProviderOptionsHardwareDeviceId(Config& config, std::string_view provider_name) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider && provider_option.device_filtering_options) {
      provider_option.device_filtering_options->hardware_device_id = std::nullopt;
    }
  }
}

void ClearDecoderProviderOptionsHardwareVendorId(Config& config, std::string_view provider_name) {
  auto normalized_provider = NormalizeProviderName(provider_name);
  for (auto& provider_option : config.model.decoder.session_options.provider_options) {
    if (provider_option.name == normalized_provider && provider_option.device_filtering_options) {
      provider_option.device_filtering_options->hardware_vendor_id = std::nullopt;
    }
  }
}

struct Root_Element : JSON::Element {
  explicit Root_Element(Config& config) : config_{config} {}

  void OnValue(std::string_view /*name*/, JSON::Value /*value*/) override {
    // No top-level scalar values currently supported
  }

  Element& OnObject(std::string_view name) override {
    if (name == "model") return model_element_;
    if (name == "search") return search_element_;
    if (name == "speculative") return speculative_element_;
    if (name == "engine") return engine_element_;
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "runtime_profiles") return runtime_profiles_element_;
    throw JSON::unknown_value_error{};
  }

  Config& config_;
  Model_Element model_element_{config_.model};
  Search_Element search_element_{config_.search};
  Speculative_Element speculative_element_{config_.speculative, true};
  Engine_Element engine_element_{config_.engine};
  RuntimeProfiles_Element runtime_profiles_element_{config_.runtime_profiles};
};

struct RootObject_Element : JSON::Element {
  explicit RootObject_Element(JSON::Element& t) : t_{t} {}

  Element& OnObject(std::string_view /*name*/) override {
    return t_;
  }

  JSON::Element& t_;
};

void ValidateStandaloneSpeculativeWidths(const Config::Model& model, const Config::Speculative& speculative) {
  // Only engine-hosted drafters accept the wider bound; the standalone strategies keep theirs.
  if (model.draft || speculative.ngram_size > 0) {
    constexpr int limit = Config::Speculative::kMaxStandaloneDraftTokens;
    if (speculative.max_draft_tokens > limit || speculative.min_adaptive_k > limit)
      throw std::runtime_error(
          "speculative.max_draft_tokens and speculative.min_adaptive_k must be at most " +
          std::to_string(limit) + " for draft-model and n-gram speculative decoding. Got: " +
          std::to_string(speculative.max_draft_tokens) + " and " +
          std::to_string(speculative.min_adaptive_k) + ".");
  }
}

void ValidateSpeculativeConfig(const Config& config) {
  // Model type and draft width may be supplied by different documents.
  if (config.speculative.max_draft_tokens == 0 && config.model.type != "nemotron_bolt")
    throw std::runtime_error("speculative.max_draft_tokens must be between 1 and " +
                             std::to_string(Config::Speculative::kMaxDraftTokens) + ". Got: 0.");
  ValidateStandaloneSpeculativeWidths(config.model, config.speculative);
}

void ParseConfig(const fs::path& filename, std::string_view json_overlay, Config& config,
                 std::optional<std::string_view> memory_json) {
  std::vector<char> buffer;
  if (!memory_json) {
    std::ifstream file = filename.open(std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
      throw std::runtime_error("Error opening " + filename.string());
    }
    std::streamsize const size = file.tellg();
    file.seekg(0, std::ios::beg);
    buffer.resize(size);
    if (!file.read(buffer.data(), size)) {
      throw std::runtime_error("Error reading " + filename.string());
    }
  }

  Root_Element root{config};
  RootObject_Element root_object{root};
  try {
    JSON::Parse(root_object, memory_json.value_or(std::string_view(buffer.data(), buffer.size())));
  } catch (const std::exception& message) {
    std::ostringstream oss;
    oss << "Error encountered while parsing '" << filename.string() << "' " << message.what();
    throw std::runtime_error(oss.str());
  }

  if (!json_overlay.empty()) {
    try {
      JSON::Parse(root_object, json_overlay);
    } catch (const std::exception& message) {
      std::ostringstream oss;
      oss << "Error encountered while parsing config overlay: " << message.what();
      throw std::runtime_error(oss.str());
    }
  }
  ValidateSpeculativeConfig(config);
  ValidateRuntimeProfiles(config);
}

void RefreshEngramProviders(Config& config) {
  if (config.model.engram.session_options) {
    auto& options = *config.model.engram.session_options;
    options.providers.clear();
    for (const auto& provider : options.provider_options)
      options.providers.push_back(provider.name);
  }
}

namespace {

// ORT Extensions validates the processor pipeline; only parse native settings here.
struct IgnoreProcessorElement : JSON::Element {
  void OnValue(std::string_view, JSON::Value) override {}
  Element& OnArray(std::string_view) override { return *this; }
  Element& OnObject(std::string_view) override { return *this; }
};

struct ChannelValuesElement : JSON::Element {
  explicit ChannelValuesElement(std::array<float, 3>& values) : values_{values} {}

  void OnValue(std::string_view, JSON::Value value) override {
    if (count_ == values_.size())
      throw std::runtime_error("must contain exactly three channel values");
    const double number = JSON::Get<double>(value);
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max())
      throw std::runtime_error("channel values must be finite float32 numbers");
    values_[count_++] = static_cast<float>(number);
  }

  void OnComplete(bool) override {
    if (count_ != values_.size())
      throw std::runtime_error("must contain exactly three channel values");
  }

  std::array<float, 3>& values_;
  size_t count_{};
};

struct VisionProcessingElement : JSON::Element {
  explicit VisionProcessingElement(VisionProcessingConfig& config)
      : config_{config}, mean_{config.image_mean}, std_{config.image_std} {}

  void OnValue(std::string_view name, JSON::Value value) override {
    if (name != "image_height" && name != "image_width")
      throw JSON::unknown_value_error{};
    const auto dimension = SafeDoubleToInt64(JSON::Get<double>(value), name);
    if (dimension <= 0)
      throw std::runtime_error(std::string{name} + " must be positive");
    (name == "image_height" ? config_.image_height : config_.image_width) = dimension;
  }

  Element& OnObject(std::string_view name) override {
    if (name.empty()) return *this;
    if (name == "processor") return processor_;
    throw JSON::unknown_value_error{};
  }

  Element& OnArray(std::string_view name) override {
    if (name == "image_mean") return mean_;
    if (name == "image_std") return std_;
    throw JSON::unknown_value_error{};
  }

  void OnComplete(bool) override {
    if (mean_.count_ != 3 || std_.count_ != 3)
      throw std::runtime_error("image_mean and image_std are required; re-export the model's vision processing config");
    if (std::any_of(config_.image_std.begin(), config_.image_std.end(), [](float value) { return value <= 0; }))
      throw std::runtime_error("image_std values must be positive");
  }

  VisionProcessingConfig& config_;
  ChannelValuesElement mean_;
  ChannelValuesElement std_;
  IgnoreProcessorElement processor_;
};

}  // namespace

VisionProcessingConfig LoadVisionProcessingConfig(const fs::path& path) {
  auto file = path.open(std::ios::binary);
  if (!file.is_open())
    throw std::runtime_error("Cannot open vision processing config: " + path.string());
  std::ostringstream document;
  document << file.rdbuf();
  if (file.bad())
    throw std::runtime_error("Cannot read vision processing config: " + path.string());
  VisionProcessingConfig config;
  VisionProcessingElement root{config};
  try {
    JSON::Parse(root, document.str());
  } catch (const std::exception& error) {
    throw std::runtime_error("Invalid vision processing config '" + path.string() + "': " + error.what());
  }
  return config;
}

namespace {
void ValidateModelPaths(const Config& config);
}  // namespace

void OverlayConfig(Config& config, std::string_view json) {
  Config candidate{config};
  Root_Element root{candidate};
  RootObject_Element element{root};
  JSON::Parse(element, json);
  RefreshEngramProviders(candidate);
  ValidateSpeculativeConfig(candidate);
  ValidateRuntimeProfiles(candidate);
  ModelStateManifest::ValidateConfig(candidate.model.decoder);
  ValidateModelPaths(candidate);
  ValidateTimestampConfiguration(candidate.model);
  std::swap(config, candidate);
}

void LogRuntimeProfileSelection(std::string_view profile_id, const RuntimeProfileDeviceFacts& device) {
  if (!g_log.enabled) return;

  auto& stream = Log("info");
  stream << "Runtime profile: " << profile_id
         << " (total_device_memory_bytes=" << device.total_device_memory_bytes
         << ", free_device_memory_bytes=";
  if (device.free_device_memory_bytes) {
    stream << *device.free_device_memory_bytes;
  } else {
    stream << "unknown";
  }
  stream << ", is_integrated=" << (device.is_integrated ? (*device.is_integrated ? "true" : "false") : "unknown")
         << ')' << std::endl;
}

void ApplyRuntimeProfile(Config& config, RuntimeProfileDeviceFacts device) {
  ValidateRuntimeProfiles(config);
  const Config::RuntimeProfile* selected = nullptr;
  // ORTGENAI_ENABLE_RUNTIME_PROFILE=<id> applies that profile whatever the device facts are, to try the profile of a
  // smaller GPU on a larger one. A profile that is actually named "none" is resolved first; only when no profile has that
  // id does "none" skip the runtime profiles and keep the base config.
  const std::string forced_id = GetEnv("ORTGENAI_ENABLE_RUNTIME_PROFILE");
  if (!forced_id.empty()) {
    const auto forced = std::find_if(config.runtime_profiles.begin(), config.runtime_profiles.end(),
                                     [&](const Config::RuntimeProfile& profile) { return profile.id == forced_id; });
    if (forced == config.runtime_profiles.end() && forced_id == "none") {
      if (!config.runtime_profiles.empty()) {
        LogRuntimeProfileSelection("base config (forced by ORTGENAI_ENABLE_RUNTIME_PROFILE=none)", device);
      }
      return;
    }
    if (forced == config.runtime_profiles.end()) {
      throw std::runtime_error("ORTGENAI_ENABLE_RUNTIME_PROFILE='" + forced_id + "' not found in runtime_profiles");
    }
    selected = &*forced;
  } else {
    for (const auto& profile : config.runtime_profiles) {
      if (!MatchesEligibility(profile.eligibility, device)) {
        continue;
      }
      if (selected) {
        throw std::runtime_error("multiple runtime profiles match device eligibility: '" +
                                 selected->id + "' and '" + profile.id + "'");
      }
      selected = &profile;
    }
  }
  if (!selected) {
    if (!config.runtime_profiles.empty()) {
      LogRuntimeProfileSelection("base config", device);
    }
    return;
  }
  const auto& batching = selected->overlay.dynamic_batching;
  const bool has_batching_overlay = batching.num_blocks || batching.device_memory_headroom_bytes || batching.max_batch_size ||
                                    batching.max_scheduled_tokens || batching.prefix_caching ||
                                    batching.max_snapshots || batching.snapshot_cache ||
                                    batching.dflash2_max_snapshots || batching.media_host_bytes || batching.media_device_bytes;
  if (has_batching_overlay && !config.engine.dynamic_batching) {
    throw std::runtime_error("runtime profile '" + selected->id +
                             "' requires engine.dynamic_batching in the base config");
  }
  // The stages of a decoder pipeline name their own graph files, which a profile cannot switch.
  if (!config.model.decoder.pipeline.empty() &&
      (selected->overlay.model.decoder_filename || selected->overlay.model.decoder_kv_cache)) {
    throw std::runtime_error("runtime profile '" + selected->id + "' sets model.decoder." +
                             (selected->overlay.model.decoder_filename ? "filename" : "kv_cache") +
                             ", but model.decoder.pipeline loads the graph files its stages name. Use a separate "
                             "genai_config.json for each set of pipeline graphs.");
  }
  Config candidate{config};
  if (selected->overlay.model.decoder_filename) {
    // A unified qwen4_graph prefill can name the decoder graph as its dense graph; keep it unified.
    auto& dense = candidate.model.qwen4_graph.prefill.dense.filename;
    if (!dense.empty() && dense == candidate.model.decoder.filename) dense = *selected->overlay.model.decoder_filename;
    candidate.model.decoder.filename = *selected->overlay.model.decoder_filename;
  }
  if (selected->overlay.model.decoder_kv_cache) {
    candidate.model.decoder.kv_cache = *selected->overlay.model.decoder_kv_cache;
  }
  if (selected->overlay.model.embedding_filename) {
    candidate.model.embedding.filename = *selected->overlay.model.embedding_filename;
  }
  if (selected->overlay.model.dflash2_filename) {
    candidate.model.dflash2.filename = *selected->overlay.model.dflash2_filename;
  }
  {
    const auto& overlay = selected->overlay.model.dflash2;
    auto& drafter = candidate.model.dflash2;
    if (overlay.tree_budget && (*overlay.tree_budget > 0) != (drafter.tree_budget > 0)) {
      throw std::runtime_error("runtime profile '" + selected->id +
                               "' cannot turn tree verification on or off (model.dflash2.tree_budget)");
    }
    if (overlay.max_verify_rows) drafter.max_verify_rows = *overlay.max_verify_rows;
    if (overlay.max_drafting_requests) drafter.max_drafting_requests = *overlay.max_drafting_requests;
    if (overlay.tree_budget) drafter.tree_budget = *overlay.tree_budget;
    if (overlay.supertree_width) drafter.supertree_width = *overlay.supertree_width;
    if (overlay.adaptive_tree_budget) drafter.adaptive_tree_budget = *overlay.adaptive_tree_budget;
    if (overlay.adaptive_tree_cost_ratio) drafter.adaptive_tree_cost_ratio = *overlay.adaptive_tree_cost_ratio;
    if (drafter.adaptive_tree_budget > 0 &&
        (drafter.adaptive_tree_budget >= drafter.tree_budget || !(drafter.adaptive_tree_cost_ratio > 0.0f))) {
      throw std::runtime_error("runtime profile '" + selected->id +
                               "': model.dflash2.adaptive_tree_budget must be smaller than tree_budget and needs "
                               "adaptive_tree_cost_ratio > 0");
    }
  }
  if (selected->overlay.model.mtp_enabled) {
    candidate.model.mtp.enabled = *selected->overlay.model.mtp_enabled;
  }
  if (selected->overlay.model.qwen4_graph_prefill.chunk) {
    candidate.model.qwen4_graph.prefill.chunk = *selected->overlay.model.qwen4_graph_prefill.chunk;
  }
  if (selected->overlay.model.qwen4_graph_prefill.max_chunk) {
    candidate.model.qwen4_graph.prefill.max_chunk = *selected->overlay.model.qwen4_graph_prefill.max_chunk;
  }
  if (selected->overlay.model.qwen4_graph_prefill.min_chunk) {
    candidate.model.qwen4_graph.prefill.min_chunk = *selected->overlay.model.qwen4_graph_prefill.min_chunk;
  }
  if (selected->overlay.model.qwen4_graph_warmup) {
    candidate.model.qwen4_graph.warmup = *selected->overlay.model.qwen4_graph_warmup;
  }
  if (selected->overlay.model.qwen4_graph_verify_row_cost) {
    candidate.model.qwen4_graph.verify_row_cost = *selected->overlay.model.qwen4_graph_verify_row_cost;
  }
  if (selected->overlay.model.qwen4_graph_tree_batch_rows) {
    candidate.model.qwen4_graph.tree_batch_rows = *selected->overlay.model.qwen4_graph_tree_batch_rows;
  }
  if (selected->overlay.model.qwen4_graph_share_tree_rows) {
    candidate.model.qwen4_graph.share_tree_rows = *selected->overlay.model.qwen4_graph_share_tree_rows;
  }
  if (selected->overlay.model.qwen4_graph_host_embedding) {
    candidate.model.qwen4_graph.host_embedding = *selected->overlay.model.qwen4_graph_host_embedding;
  }
  const auto set_config_entries = [](const std::map<std::string, std::string>& overlay, auto& entries) {
    for (const auto& [k, v] : overlay) {
      // Overlays append to config_entries, so one key can appear more than once. Update every occurrence so that a stale
      // duplicate cannot override the profile value.
      bool found = false;
      for (auto& entry : entries) {
        if (entry.first == k) {
          entry.second = v;
          found = true;
        }
      }
      if (!found) {
        entries.emplace_back(k, v);
      }
    }
  };
  set_config_entries(selected->overlay.model.decoder_session_options,
                     candidate.model.decoder.session_options.config_entries);
  if (!selected->overlay.model.dflash2_session_options.empty()) {
    auto& options = candidate.model.dflash2.session_options;
    if (!options) {
      throw std::runtime_error("runtime profile '" + selected->id +
                               "' overlays model.dflash2.session_options, which the model does not have");
    }
    set_config_entries(selected->overlay.model.dflash2_session_options, options->config_entries);
  }
  SyncCudaGraphProviderOption(candidate.model.decoder.session_options);
  if (has_batching_overlay) {
    auto& effective = *candidate.engine.dynamic_batching;
    if (batching.num_blocks) effective.num_blocks = batching.num_blocks;
    if (batching.device_memory_headroom_bytes) effective.device_memory_headroom_bytes = batching.device_memory_headroom_bytes;
    if (batching.max_batch_size) effective.max_batch_size = *batching.max_batch_size;
    if (batching.max_scheduled_tokens) effective.max_scheduled_tokens = *batching.max_scheduled_tokens;
    if (batching.prefix_caching) effective.prefix_caching = *batching.prefix_caching;
    if (batching.max_snapshots) effective.max_snapshots = *batching.max_snapshots;
    if (batching.snapshot_cache) effective.snapshot_cache = *batching.snapshot_cache;
    if (batching.dflash2_max_snapshots) effective.dflash2_max_snapshots = *batching.dflash2_max_snapshots;
    if (batching.media_host_bytes) effective.media_host_bytes = *batching.media_host_bytes;
    if (batching.media_device_bytes) effective.media_device_bytes = *batching.media_device_bytes;
  }
  const auto& search = selected->overlay.search;
  if (search.chunk_size) candidate.search.chunk_size = search.chunk_size;
  if (selected->overlay.speculative.max_draft_tokens) {
    candidate.speculative.max_draft_tokens = *selected->overlay.speculative.max_draft_tokens;
  }
  std::swap(config, candidate);
  if (selected->overlay.speculative.max_draft_tokens) {
    WarnOnClampedDraftWidth(config);
  }
  LogRuntimeProfileSelection(
      forced_id.empty() ? selected->id : selected->id + " (forced by ORTGENAI_ENABLE_RUNTIME_PROFILE)", device);
}

void ApplyRuntimeProfile(Config& config, uint64_t total_device_memory_bytes) {
  ApplyRuntimeProfile(config, RuntimeProfileDeviceFacts{total_device_memory_bytes, std::nullopt});
}

fs::path Config::ResolvePath(std::string_view value) const {
  if (value.empty()) {
    return config_path;
  }
  if (package_resolver) {
    // Loaded from a model package: ORT owns all path-reference resolution (sha256: shared
    // assets with manifest overrides, relative paths, confinement).
    return package_resolver(config_path, value);
  }
  // Flat directory: sha256: shared-asset references are only meaningful inside a model package.
  constexpr std::string_view kSharedAssetPrefix = "sha256:";
  if (value.substr(0, kSharedAssetPrefix.size()) == kSharedAssetPrefix) {
    throw std::runtime_error(
        "\"" + std::string{value} +
        "\" is a sha256: shared-asset reference, which is only valid when loading from a model "
        "package; this model was loaded from a plain directory.");
  }
  return config_path / std::string{value};
}

// Validates every config-driven filename/path field after parsing so downstream code
// (model/processor/adapter loading) can rely on paths being safe. Centralising the checks
// here keeps individual model families free of path-validation calls.
namespace {

void ValidateModelPaths(const Config& config) {
  const auto& m = config.model;
  ValidateConfigPath(m.encoder.filename, "model.encoder.filename");
  ValidateConfigPath(m.embedding.filename, "model.embedding.filename");

  ValidateConfigPath(m.vision.filename, "model.vision.filename");
  ValidateConfigPath(m.vision.config_filename, "model.vision.config_filename");
  if (m.vision.adapter_filename.has_value()) {
    ValidateConfigPath(*m.vision.adapter_filename, "model.vision.adapter_filename");
  }
  for (const auto& stage : m.vision.pipeline) {
    ValidateConfigPath(stage.filename, "model.vision.pipeline.filename");
  }

  ValidateConfigPath(m.speech.filename, "model.speech.filename");
  ValidateConfigPath(m.speech.config_filename, "model.speech.config_filename");
  if (m.speech.adapter_filename.has_value()) {
    ValidateConfigPath(*m.speech.adapter_filename, "model.speech.adapter_filename");
  }

  ValidateConfigPath(m.joiner.filename, "model.joiner.filename");
  ValidateConfigPath(m.vad.filename, "model.vad.filename");

  ValidateConfigPath(m.moonshine.frontend_filename, "model.moonshine.frontend_filename");
  ValidateConfigPath(m.moonshine.encoder_filename, "model.moonshine.encoder_filename");
  ValidateConfigPath(m.moonshine.adapter_filename, "model.moonshine.adapter_filename");
  ValidateConfigPath(m.moonshine.cross_kv_filename, "model.moonshine.cross_kv_filename");
  ValidateConfigPath(m.moonshine.decoder_kv_filename, "model.moonshine.decoder_kv_filename");

  ValidateConfigPath(m.qwen4_graph.head.filename_s1, "model.qwen4_graph.head.filename_s1");
  ValidateConfigPath(m.qwen4_graph.head.filename_s2, "model.qwen4_graph.head.filename_s2");
  ValidateConfigPath(m.qwen4_graph.fold.head_r2.filename, "model.qwen4_graph.fold.head_r2.filename");
  ValidateConfigPath(m.qwen4_graph.prefill.weights_pool, "model.qwen4_graph.prefill.weights_pool");
  ValidateConfigPath(m.qwen4_graph.prefill.constants, "model.qwen4_graph.prefill.constants");
  ValidateConfigPath(m.qwen4_graph.prefill.dense.filename, "model.qwen4_graph.prefill.dense.filename");
  ValidateConfigPath(m.qwen4_graph.prefill.head_kv.filename, "model.qwen4_graph.prefill.head_kv.filename");
  ValidateConfigPath(m.qwen4_graph.plane_library, "model.qwen4_graph.plane_library");
  ValidateConfigPath(m.qwen4_graph.ple_table, "model.qwen4_graph.ple_table");

  ValidateConfigPath(m.decoder.filename, "model.decoder.filename");
  for (const auto& stage : m.decoder.pipeline) {
    ValidateConfigPath(stage.filename, "model.decoder.pipeline.filename");
  }
  auto validate_gguf = [](const Config::Model::GgufInitializers& g, std::string_view prefix) {
    ValidateConfigPath(g.config_file, std::string{prefix} + ".config_file");
    for (const auto& f : g.files) {
      ValidateConfigPath(f, std::string{prefix} + ".files");
    }
    for (const auto& t : g.tensors) {
      ValidateConfigPath(t.file, std::string{prefix} + ".tensors.file");
    }
  };
  validate_gguf(m.decoder.gguf_initializers, "model.decoder.gguf_initializers");
  if (m.draft) {
    validate_gguf(m.draft->gguf_initializers, "model.draft.gguf_initializers");
  }
  validate_gguf(m.dflash2.gguf_initializers, "model.dflash2.gguf_initializers");
  validate_gguf(m.mtp.gguf_initializers, "model.mtp.gguf_initializers");

  auto validate_shared_initializers = [](const std::vector<Config::Model::SharedInitializer>& initializers,
                                         std::string_view prefix) {
    for (const auto& init : initializers) {
      ValidateConfigPath(init.data_file, std::string{prefix} + ".data_file");
    }
  };
  validate_shared_initializers(m.embedding.shared_initializers, "model.embedding.shared_initializers");
  validate_shared_initializers(m.decoder.shared_initializers, "model.decoder.shared_initializers");
  if (m.draft) {
    validate_shared_initializers(m.draft->shared_initializers, "model.draft.shared_initializers");
  }
  validate_shared_initializers(m.dflash2.shared_initializers, "model.dflash2.shared_initializers");
  validate_shared_initializers(m.mtp.shared_initializers, "model.mtp.shared_initializers");
}

}  // namespace

// The engine picks the per-step draft width as the minimum of every bound it knows, so a config
// asking for more than the drafter can deliver is silently clamped rather than rejected. Surface
// that at load time, where the value can still be edited. The engine-side bounds (state-update
// capacity, paged query limit, kMaxDraftTokensPerStep) depend on which speculative path is
// actually hosted, so Engine setup warns about those instead.
void WarnOnClampedDraftWidth(const Config& config) {
  if (!g_log.enabled || !g_log.warning) {
    return;
  }
  // DFlash 2 and its DSpark alias are the only drafters whose geometry is known from the config
  // alone. MTP's depends on an ONNX output that no session has loaded yet.
  const auto& dflash2 = config.model.dflash2;
  if (dflash2.filename.empty() || dflash2.num_draft_tokens <= 0) {
    return;
  }

  const int drafter_cap = dflash2.tree_budget > 0 ? dflash2.tree_budget : dflash2.num_draft_tokens;
  const int requested = config.speculative.max_draft_tokens;
  if (requested <= drafter_cap) {
    return;
  }
  const char* alias = dflash2.is_dspark ? "dspark" : (dflash2.is_dspine2 ? "dspine2" : "dflash2");
  const std::string field =
      dflash2.tree_budget > 0
          ? "model.ubtree.tree_budget"
          : (std::string{"model."} + alias + ".num_draft_tokens");
  try {
    Log("warning", "speculative.max_draft_tokens is " + std::to_string(requested) + " but " +
                       field + " is " + std::to_string(drafter_cap) +
                       ", which caps each step to at most " +
                       std::to_string(drafter_cap) +
                       " drafted tokens. The engine may cap it further.");
  } catch (...) {
    // Diagnostics must not turn a loadable config into a load failure.
  }
}

Config::Config(const fs::path& path, std::string_view json_overlay,
               std::optional<std::string_view> memory_json)
    : config_path{path}, memory_assets_only_{memory_json.has_value()} {
  ParseConfig(path / "genai_config.json", json_overlay, *this, memory_json);
  ModelStateManifest::ValidateConfig(model.decoder);

  if (model.context_length == 0 && !ModelType::IsRNNT(model.type) && !ModelType::IsStreamingEncDecASR(model.type)) {
    throw std::runtime_error("model context_length is 0 or was not set. It must be greater than 0");
  }

  if (search.max_length == 0) {
    search.max_length = model.context_length;
  }

  // If no eos_token_id was set, set it to the pad token id
  if (model.eos_token_id.empty()) {
    model.eos_token_id.push_back(model.pad_token_id);
  }

  for (const auto& provider_option : model.decoder.session_options.provider_options) {
    model.decoder.session_options.providers.push_back(provider_option.name);
  }

  if (model.draft) {
    for (const auto& provider_option : model.draft->session_options.provider_options) {
      model.draft->session_options.providers.push_back(provider_option.name);
    }
  }

  if (model.qwen4_graph.head.session_options.has_value()) {
    for (const auto& provider_option : model.qwen4_graph.head.session_options->provider_options) {
      model.qwen4_graph.head.session_options->providers.push_back(provider_option.name);
    }
  }

  for (auto* extra : {&model.qwen4_graph.fold.head_r2.session_options, &model.qwen4_graph.prefill.dense.session_options,
                      &model.qwen4_graph.prefill.head_kv.session_options}) {
    if (extra->has_value()) {
      for (const auto& provider_option : (*extra)->provider_options) {
        (*extra)->providers.push_back(provider_option.name);
      }
    }
  }

  if (model.encoder.session_options.has_value()) {
    for (const auto& provider_option : model.encoder.session_options->provider_options) {
      model.encoder.session_options->providers.push_back(provider_option.name);
    }
  }

  if (model.vision.session_options.has_value()) {
    for (const auto& provider_option : model.vision.session_options->provider_options) {
      model.vision.session_options->providers.push_back(provider_option.name);
    }
  }

  if (model.speech.session_options.has_value()) {
    for (const auto& provider_option : model.speech.session_options->provider_options) {
      model.speech.session_options->providers.push_back(provider_option.name);
    }
  }

  if (model.embedding.session_options.has_value()) {
    for (const auto& provider_option : model.embedding.session_options->provider_options) {
      model.embedding.session_options->providers.push_back(provider_option.name);
    }
  }
  RefreshEngramProviders(*this);

  if ((!model.engram.filename.empty() || !model.decoder.inputs.past_ple_token_names.empty()) &&
      model.decoder.ple_token_pad_id < 0) {
    throw std::runtime_error("Engram/PLE models require model.decoder.ple_token_pad_id");
  }

  // Validate all config-specified filenames/paths after parsing so downstream loaders
  // (model/processor/adapter creation) can rely on them being safe.
  ValidateModelPaths(*this);

  ValidateTimestampConfiguration(model);

  WarnOnClampedDraftWidth(*this);
}

void Config::AddMapping(const std::string& nominal_name, const std::string& graph_name) {
  auto [it, emplaced] = nominal_names_to_graph_names_.emplace(nominal_name, graph_name);
  if (it->second != graph_name) {
    std::ostringstream oss;
    oss << "Duplicate nominal name: " << nominal_name << " with graph names: "
        << graph_name << " and " << it->second;
    throw std::runtime_error(oss.str());
  }
}

std::pair<std::string, bool> Config::GetGraphName(const std::string& nominal_name) const {
  auto it = nominal_names_to_graph_names_.find(nominal_name);
  if (it == nominal_names_to_graph_names_.end()) {
    return {nominal_name, false};
  }
  return {it->second, true};
}

void LoadGgufInitializersConfig(const fs::path& path, Config::Model::GgufInitializers& v) {
  std::ifstream file = path.open(std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    throw std::runtime_error("Error opening GGUF initializers config at " + path.string());
  }
  const std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> buffer(size);
  if (size > 0 && !file.read(buffer.data(), size)) {
    throw std::runtime_error("Error reading GGUF initializers config at " + path.string());
  }
  GgufInitializersRoot_Element root{v};
  try {
    JSON::Parse(root, std::string_view(buffer.data(), buffer.size()));
    // Model::AddGgufInitializers loads a single mapping file, so a chained reference would be silently ignored.
    if (!v.config_file.empty()) {
      throw std::runtime_error("gguf_initializers.config_file: nested mapping files are not supported, got: " +
                               v.config_file);
    }
    for (const auto& f : v.files) {
      ValidateConfigPath(f, "gguf_initializers.files");
    }
    for (const auto& t : v.tensors) {
      ValidateConfigPath(t.file, "gguf_initializers.tensors.file");
    }
  } catch (const std::exception& message) {
    std::ostringstream oss;
    oss << "Error encountered while parsing '" << path.string() << "' " << message.what();
    throw std::runtime_error(oss.str());
  }
}

}  // namespace Generators
