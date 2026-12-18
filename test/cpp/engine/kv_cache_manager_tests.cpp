// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../src/config.h"
#include "../../../src/engine/kv_cache_plan.h"
#include "../../../src/engine/paged_key_value_cache.h"
#include "../../../src/models/onnxruntime_api.h"
#include "engine_test_helpers.h"

namespace Generators {
namespace {

class FakeKvMetadata final : public ModelStateMetadata {
 public:
  void AddInput(const std::string& name, ONNXTensorElementDataType type, std::vector<int64_t> shape) {
    inputs_.insert_or_assign(name, std::pair{type, std::move(shape)});
  }
  void AddOutput(const std::string& name, ONNXTensorElementDataType type, std::vector<int64_t> shape) {
    outputs_.insert_or_assign(name, std::pair{type, std::move(shape)});
  }
  void RemoveInput(const std::string& name) { inputs_.erase(name); }
  void RemoveOutput(const std::string& name) { outputs_.erase(name); }
  bool HasInput(const std::string& name) const override { return inputs_.contains(name); }
  bool HasOutput(const std::string& name) const override { return outputs_.contains(name); }
  ONNXTensorElementDataType GetInputDataType(const std::string& name) const override { return inputs_.at(name).first; }
  ONNXTensorElementDataType GetOutputDataType(const std::string& name) const override { return outputs_.at(name).first; }
  std::vector<int64_t> GetInputShape(const std::string& name) const override { return inputs_.at(name).second; }
  std::vector<int64_t> GetOutputShape(const std::string& name) const override { return outputs_.at(name).second; }

 private:
  std::unordered_map<std::string, std::pair<ONNXTensorElementDataType, std::vector<int64_t>>> inputs_;
  std::unordered_map<std::string, std::pair<ONNXTensorElementDataType, std::vector<int64_t>>> outputs_;
};

Config MakeFormatConfig(int num_layers = 4) {
  Config cfg;
  cfg.model.decoder.num_hidden_layers = num_layers;
  cfg.model.decoder.num_key_value_heads = 2;
  cfg.model.decoder.head_size = 128;
  cfg.model.decoder.inputs.past_key_names = "past_key_values.%d.key";
  cfg.model.decoder.inputs.past_value_names = "past_key_values.%d.value";
  cfg.model.decoder.outputs.present_key_names = "present.%d.key";
  cfg.model.decoder.outputs.present_value_names = "present.%d.value";
  cfg.model.decoder.kv_cache = Config::Model::Decoder::KvCache{};
  return cfg;
}

Config::Model::Decoder::KvCache::FormatOverride MakeOverride(std::vector<int> layers, std::string kind = {}) {
  Config::Model::Decoder::KvCache::FormatOverride ov;
  ov.layers = std::move(layers);
  ov.kind = std::move(kind);
  ov.preset = "fp8_token_head";
  return ov;
}

TEST(KvCachePlanTest, AllPresetsResolveToOrtPhysicalRowLayouts) {
  struct Expected {
    const char* preset;
    size_t k_bytes;
    size_t v_bytes;
  };
  // Bytes of one (token, kv_head) row at head_dim 256: payload plus side plane.
  const Expected cases[] = {
      {"bf16k_fp16v", 512, 512},
      {"int8_g64", 256 + 8, 256 + 8},
      {"fp8_token_head", 256 + 2, 256 + 2},
      {"nvfp4_g16", 128 + 16, 128 + 16},
      {"k8v4", 256 + 2, 128 + 16},
      {"k4v4_cptc", 128 + 12, 128 + 12},
      {"k4v2_cptc", 128 + 12, 64 + 12},
      {"k2v2_cptc", 64 + 12, 64 + 12},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.preset);
    KvCacheFormatPair pair;
    std::string err;
    ASSERT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(c.preset, pair, err)) << err;
    EXPECT_EQ(pair.k.Layout(256, onnxruntime::kv_cache::kDataTypeBFloat16).PhysicalBytes(), c.k_bytes);
    EXPECT_EQ(pair.v.Layout(256, onnxruntime::kv_cache::kDataTypeBFloat16).PhysicalBytes(), c.v_bytes);
  }
}

TEST(KvCachePlanTest, GeneratedSessionEntriesReachInheritingPipelineOptions) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
  config->model.decoder.kv_cache.emplace();
  config->model.decoder.kv_cache->format.preset = "fp16";
  config->model.decoder.kv_cache->format.strict = false;
  for (const char* id : {"inherited", "overridden", "independent"}) {
    auto& pipeline = config->model.decoder.pipeline.emplace_back();
    pipeline.model_id = id;
    pipeline.session_options.emplace();
    pipeline.inherit_session_options = pipeline.model_id != "independent";
    if (pipeline.model_id == "overridden")
      pipeline.session_options->config_entries.emplace_back("session.kv_cache.preset", "bf16");
  }
  const auto model = CreateModel(GetOrtEnv(), std::move(config));
  const auto read_preset = [](OrtSessionOptions* options) {
    size_t size = 0;
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options, "session.kv_cache.preset", nullptr, &size));
    std::string value(size, '\0');
    Ort::ThrowOnError(Ort::api->GetSessionConfigEntry(options, "session.kv_cache.preset", value.data(), &size));
    if (!value.empty() && value.back() == '\0') value.pop_back();
    return value;
  };
  EXPECT_EQ(read_preset(model->session_options_.get()), "fp16");
  EXPECT_EQ(read_preset(model->GetSessionOptions("inherited")), "fp16");
  EXPECT_EQ(read_preset(model->GetSessionOptions("overridden")), "bf16");
  EXPECT_FALSE(model->GetSessionOptions("independent")->HasConfigEntry("session.kv_cache.preset"));
}

TEST(KvCachePlanTest, ConfiguredSidesResolveLikeOrt) {
  // Shorthand int8 has one fp32 scale per (token, kv_head); a per_group:64 granularity gives fp16 group scales.
  Config cfg = MakeFormatConfig();
  cfg.model.decoder.kv_cache->format.k.dtype = "int8";
  cfg.model.decoder.kv_cache->format.v.dtype = "int8";
  cfg.model.decoder.kv_cache->format.v.granularity = "per_group:64";
  auto pair = ResolveGlobalKvFormat(cfg);
  EXPECT_EQ(pair.k.Layout(128).side_extent, 1);
  EXPECT_EQ(pair.k.Layout(128).side_type, onnxruntime::kv_cache::kDataTypeFloat);
  EXPECT_EQ(pair.v.Layout(128).side_extent, 2);
  EXPECT_EQ(pair.v.Layout(128).side_type, onnxruntime::kv_cache::kDataTypeFloat16);

  // A canonical spec is honored, and unknown names are an error instead of silently falling back.
  cfg.model.decoder.kv_cache->format.k = {};
  cfg.model.decoder.kv_cache->format.k.spec = "linear;elem=fp8e4m3;scale=token_head;st=f16;rot=hd";
  pair = ResolveGlobalKvFormat(cfg);
  EXPECT_EQ(pair.k.Layout(128).data_type, onnxruntime::kv_cache::kDataTypeFloat8E4M3FN);
  EXPECT_EQ(pair.k.Layout(128).side_type, onnxruntime::kv_cache::kDataTypeFloat16);
  cfg.model.decoder.kv_cache->format.preset = "fp8_row";  // renamed to fp8_token_head
  EXPECT_THROW(BuildKvCacheFormatSessionEntries(cfg), std::invalid_argument);
}

TEST(KvCachePlanTest, LayerOverridesEmitResolvedPairsPerKey) {
  Config cfg = MakeFormatConfig();
  auto& fmt = cfg.model.decoder.kv_cache->format;
  fmt.preset = "int8_g64";
  Config::Model::Decoder::KvCache::FormatOverride ov;
  ov.layers = {2};
  ov.v.spec = "linear;elem=fp8e4m3;scale=token_head;st=f16";  // only V named: K keeps the global int8_g64
  fmt.overrides.push_back(ov);

  const auto entries = BuildKvCacheFormatSessionEntries(cfg);
  std::string layer2;
  size_t layer_keys = 0;
  for (const auto& [k, v] : entries) {
    if (k.rfind("session.kv_cache.layer_format.", 0) == 0) ++layer_keys;
    if (k == "session.kv_cache.layer_format.past_key_values.2.key") layer2 = v;
  }
  EXPECT_EQ(layer_keys, 1U);
  ASSERT_FALSE(layer2.empty());
  KvCacheFormatPair parsed, global;
  std::string err;
  ASSERT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(layer2, parsed, err)) << err;
  ASSERT_TRUE(onnxruntime::kv_cache::ResolveKvPreset("int8_g64", global));
  EXPECT_EQ(parsed.k, global.k);
  EXPECT_EQ(parsed.v.element, onnxruntime::kv_cache::KvLogicalType::kFloat8E4M3FN);
}

TEST(KvCachePlanTest, OverridesCoverOnlyThePagedStateGroup) {
  Config cfg = MakeFormatConfig(6);
  Config::Model::Decoder::StateGroup paged;
  paged.kind = Config::Model::Decoder::StateGroupKind::PagedKeyValue;
  paged.layer_ids = {3, 5};
  Config::Model::Decoder::StateGroup recurrent;
  recurrent.kind = Config::Model::Decoder::StateGroupKind::FixedRecurrent;
  recurrent.layer_ids = {0, 1, 2, 4};
  cfg.model.decoder.state_groups = std::vector<Config::Model::Decoder::StateGroup>{recurrent, paged};
  EXPECT_EQ(PagedKeyValueLayerIds(cfg), (std::vector<int>{3, 5}));
  cfg.model.decoder.kv_cache->format.overrides.push_back(MakeOverride({}, "full"));
  std::vector<std::string> layer_keys;
  for (const auto& [k, v] : BuildKvCacheFormatSessionEntries(cfg)) {
    if (k.rfind("session.kv_cache.layer_format.", 0) == 0) layer_keys.push_back(k);
  }
  EXPECT_EQ(layer_keys, (std::vector<std::string>{"session.kv_cache.layer_format.past_key_values.3.key",
                                                  "session.kv_cache.layer_format.past_key_values.5.key"}));
}

TEST(KvCachePlanTest, StrictOverridesRejectSelectorsThatMatchNoPagedLayer) {
  Config cfg = MakeFormatConfig(6);
  Config::Model::Decoder::StateGroup paged;
  paged.kind = Config::Model::Decoder::StateGroupKind::PagedKeyValue;
  paged.layer_ids = {3, 5};
  cfg.model.decoder.state_groups = std::vector<Config::Model::Decoder::StateGroup>{paged};
  auto& fmt = cfg.model.decoder.kv_cache->format;
  const auto message = [&] {
    try {
      static_cast<void>(BuildKvCacheFormatSessionEntries(cfg));
    } catch (const std::invalid_argument& error) {
      return std::string{error.what()};
    }
    return std::string{};
  };

  // A layer outside the paged group would otherwise silently keep the global format.
  fmt.overrides = {MakeOverride({4})};
  EXPECT_NE(message().find("selects layer 4, which is not a paged KV cache layer"), std::string::npos) << message();
  // No sliding layers: the kind selector matches nothing.
  fmt.overrides = {MakeOverride({}, "sliding")};
  EXPECT_NE(message().find("overrides[0] matches no paged KV cache layer"), std::string::npos) << message();
  // An override shadowed by an earlier one never takes effect.
  fmt.overrides = {MakeOverride({3, 5}), MakeOverride({5})};
  EXPECT_NE(message().find("overrides[1] matches no paged KV cache layer"), std::string::npos) << message();
  // Malformed selectors fail regardless of strictness.
  fmt.overrides = {MakeOverride({}, "global")};
  EXPECT_NE(message().find("kind must be 'full' or 'sliding'"), std::string::npos) << message();
  fmt.overrides = {MakeOverride({})};
  EXPECT_NE(message().find("needs 'layers' or 'kind'"), std::string::npos) << message();

  // Non-strict selection falls back to the global format for the layers it cannot apply to.
  fmt.strict = false;
  fmt.overrides = {MakeOverride({4, 5})};
  std::vector<std::string> layer_keys;
  for (const auto& [k, v] : BuildKvCacheFormatSessionEntries(cfg)) {
    if (k.rfind("session.kv_cache.layer_format.", 0) == 0) layer_keys.push_back(k);
  }
  EXPECT_EQ(layer_keys, (std::vector<std::string>{"session.kv_cache.layer_format.past_key_values.5.key"}));
}

// Declares the layout ORT's KvCacheLayoutTransformer gives a k8v4 layer at head_size 128: FP8 K with one fp16 scale per
// (token, head), and packed NVFP4 V (64 bytes) with eight fp8 group-16 scales stored as uint8.
void AddTransformedK8v4Layer(FakeKvMetadata& metadata, int layer) {
  const std::string l = std::to_string(layer);
  metadata.AddInput("past_key_values." + l + ".key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN, {-1, 16, 2, 128});
  metadata.AddInput("past_key_values." + l + ".key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  metadata.AddInput("past_key_values." + l + ".value", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 64});
  metadata.AddInput("past_key_values." + l + ".value_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 8});
}

std::string EffectiveLayoutError(const Config& cfg, const FakeKvMetadata& metadata) {
  try {
    ValidateEffectiveKvCacheLayouts(cfg, metadata);
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return {};
}

TEST(KvCachePlanTest, StrictFormatChecksTheLayoutTheSessionDeclares) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.preset = "k8v4";
  FakeKvMetadata transformed;
  AddTransformedK8v4Layer(transformed, 0);
  AddTransformedK8v4Layer(transformed, 1);
  EXPECT_EQ(EffectiveLayoutError(cfg, transformed), "");

  // An ORT build without runtime formats keeps the exported fp16 cache and adds no side planes.
  FakeKvMetadata untransformed;
  for (const std::string name : {"past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key",
                                 "past_key_values.1.value"}) {
    untransformed.AddInput(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 128});
  }
  EXPECT_NE(EffectiveLayoutError(cfg, untransformed).find("declares float16 storage instead of float8e4m3fn"),
            std::string::npos)
      << EffectiveLayoutError(cfg, untransformed);

  auto partial = transformed;
  partial.RemoveInput("past_key_values.1.value_side");
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("has no side plane input 'past_key_values.1.value_side'"),
            std::string::npos);
  partial = transformed;
  partial.AddInput("past_key_values.1.value_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 4});
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("extent 4 instead of 8"), std::string::npos);
  partial = transformed;
  partial.AddInput("past_key_values.1.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 128});
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("head extent 128 instead of 64"), std::string::npos);

  // A layer override is checked per layer; a layer the session has no cache for fails only when named explicitly.
  cfg.model.decoder.kv_cache->format.preset.clear();
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  FakeKvMetadata layer1_only;
  AddTransformedK8v4Layer(layer1_only, 1);
  EXPECT_EQ(EffectiveLayoutError(cfg, layer1_only), "");
  FakeKvMetadata layer0_only = untransformed;
  layer0_only.RemoveInput("past_key_values.1.key");
  layer0_only.RemoveInput("past_key_values.1.value");
  EXPECT_NE(EffectiveLayoutError(cfg, layer0_only).find("selects layer 1, but the decoder session has no KV cache input"),
            std::string::npos);

  // Non-strict formats accept ORT's fallback to the exported layout.
  cfg.model.decoder.kv_cache->format.strict = false;
  EXPECT_EQ(EffectiveLayoutError(cfg, untransformed), "");
}

TEST(KvCachePlanTest, SessionEntriesRequireCacheInputsOnlyForNamedLayers) {
  const auto session_error = [](const Config& cfg, const FakeKvMetadata& metadata,
                                const std::vector<Config::NamedString>& user_entries = {}) {
    auto options = OrtSessionOptions::Create();
    // Like Model::CreateSessionOptions: config-supplied entries win, and only the entries GenAI adds itself can be
    // kind-only.
    std::unordered_map<std::string, std::string> kind_only;
    const auto generated_kind_only = KindOnlyKvCacheLayerFormatEntries(cfg);
    for (const auto& [key, value] : user_entries) {
      options->AddConfigEntry(key.c_str(), value.c_str());
    }
    for (const auto& [key, value] : BuildKvCacheFormatSessionEntries(cfg)) {
      if (options->HasConfigEntry(key.c_str())) continue;
      options->AddConfigEntry(key.c_str(), value.c_str());
      if (const auto it = generated_kind_only.find(key); it != generated_kind_only.end()) kind_only.insert(*it);
    }
    try {
      ValidateEffectiveKvCacheLayouts(cfg, metadata, PagedKeyValueLayerIds(cfg), *options, kind_only);
    } catch (const std::runtime_error& error) {
      return std::string{error.what()};
    }
    return std::string{};
  };
  Config cfg = MakeFormatConfig(2);
  FakeKvMetadata layer0_only;
  AddTransformedK8v4Layer(layer0_only, 0);

  // A rule by kind writes a per-layer entry for every full layer, but layer 1 was never named.
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({}, "full")};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  EXPECT_EQ(session_error(cfg, layer0_only), "");

  // A layer entry the config supplies directly names its layer, even with the value the kind rule would write.
  const auto kind_entries = KindOnlyKvCacheLayerFormatEntries(cfg);
  const auto layer1_entry = kind_entries.find("session.kv_cache.layer_format.past_key_values.1.key");
  ASSERT_NE(layer1_entry, kind_entries.end());
  EXPECT_NE(session_error(cfg, layer0_only, {{layer1_entry->first, layer1_entry->second}})
                .find("selects layer 1, but the decoder session has no KV cache input"),
            std::string::npos);

  // Naming layer 1 still requires its cache input.
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({0, 1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  EXPECT_NE(session_error(cfg, layer0_only).find("selects layer 1, but the decoder session has no KV cache input"),
            std::string::npos)
      << session_error(cfg, layer0_only);
}

TEST(KvCachePlanTest, DecoderPartitionsValidateOnlyTheirOwnLayers) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({0, 1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  FakeKvMetadata stage0, stage1;
  AddTransformedK8v4Layer(stage0, 0);
  AddTransformedK8v4Layer(stage1, 1);
  const std::vector<int> layers0{0}, layers1{1};
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0, layers0));
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1, layers1));
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0), std::runtime_error);
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1), std::runtime_error);
  stage0.AddInput("past_key_values.0.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 128});
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0, layers0), std::runtime_error);
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1, layers1));
}

TEST(KvCachePlanTest, PipelineStageEntriesNameTheirLayersButInheritedEntriesDoNot) {
  Config cfg = MakeFormatConfig(2);
  FakeKvMetadata stage0;
  AddTransformedK8v4Layer(stage0, 0);
  const std::vector<Config::NamedString> none;
  EXPECT_EQ(PipelineStageKvCacheLayers(cfg, stage0, none), std::vector<int>{0});

  // A layer entry inherited from the decoder belongs to the stage that owns the layer.
  const Config::NamedString layer1{"session.kv_cache.layer_format.past_key_values.1.key", "k8v4"};
  auto options = OrtSessionOptions::Create();
  options->AddConfigEntry(layer1.first.c_str(), layer1.second.c_str());
  const std::unordered_map<std::string, std::string> no_kind_only;
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0, PipelineStageKvCacheLayers(cfg, stage0, none), *options,
                                                  no_kind_only));

  // The same entry in the stage's own session options names layer 1 for that stage, which has no cache for it.
  const std::vector<Config::NamedString> stage_entries{layer1,
                                                       {"session.kv_cache.layer_format.past_key_values.0.key", ""}};
  const auto layers = PipelineStageKvCacheLayers(cfg, stage0, stage_entries);
  EXPECT_EQ(layers, (std::vector<int>{0, 1}));
  try {
    ValidateEffectiveKvCacheLayouts(cfg, stage0, layers, *options, no_kind_only);
    ADD_FAILURE() << "a stage entry for a layer the stage lacks was ignored";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("selects layer 1, but the decoder session has no KV cache input"),
              std::string::npos)
        << error.what();
  }
}

TEST(KvCachePlanTest, StrictLayoutValidationCannotDistinguishRotationCodecs) {
  Config cfg = MakeFormatConfig(1);
  auto& format = cfg.model.decoder.kv_cache->format;
  format.preset = "int8_g64";
  FakeKvMetadata metadata;
  for (const std::string side : {"key", "value"}) {
    metadata.AddInput("past_key_values.0." + side, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {-1, 16, 2, 128});
    metadata.AddInput("past_key_values.0." + side + "_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 2});
  }
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, metadata));
  auto unrotated = ResolveGlobalKvFormat(cfg).k;
  unrotated.rotation = onnxruntime::kv_cache::KvRotation::kNone;
  format.k.spec = onnxruntime::kv_cache::KvFormatToString(unrotated);
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, metadata));
}

TEST(KvCachePlanTest, SideBindingsRequireBothHalvesAndConfiguredScaleCaches) {
  Config cfg = MakeFormatConfig(1);
  auto& decoder = cfg.model.decoder;
  FakeKvMetadata metadata;
  metadata.AddInput("past_key_values.0.key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  metadata.AddOutput("present.0.key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  const auto side = ResolvePagedKeyValueSideBinding(decoder, metadata, 0, /*is_key=*/true);
  EXPECT_TRUE(side.present);
  EXPECT_TRUE(side.is_auto_side);
  EXPECT_EQ(side.output_name, "present.0.key_side");
  EXPECT_FALSE(ResolvePagedKeyValueSideBinding(decoder, metadata, 0, /*is_key=*/false).present);

  // Half of an auto-discovered pair fails at load time, whichever half is missing.
  metadata.RemoveOutput("present.0.key_side");
  EXPECT_THROW(ResolvePagedKeyValueSideBinding(decoder, metadata, 0, true), std::runtime_error);
  metadata.RemoveInput("past_key_values.0.key_side");
  metadata.AddOutput("present.0.key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  EXPECT_THROW(ResolvePagedKeyValueSideBinding(decoder, metadata, 0, true), std::runtime_error);
  metadata.RemoveOutput("present.0.key_side");

  // A configured scale cache the session does not declare is an error, not a silently unbound buffer.
  decoder.inputs.past_value_scale_names = "past_key_values.%d.value_scale";
  decoder.outputs.present_value_scale_names = "present.%d.value_scale";
  EXPECT_THROW(ResolvePagedKeyValueSideBinding(decoder, metadata, 0, false), std::runtime_error);
  metadata.AddInput("past_key_values.0.value_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2});
  EXPECT_THROW(ResolvePagedKeyValueSideBinding(decoder, metadata, 0, false), std::runtime_error);
  metadata.AddOutput("present.0.value_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2});
  const auto scale = ResolvePagedKeyValueSideBinding(decoder, metadata, 0, false);
  EXPECT_TRUE(scale.present);
  EXPECT_FALSE(scale.is_auto_side);
}

TEST(KvCachePlanTest, NonCptcSideOverrideClearsInheritedRecentWindow) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.preset = "k4v4_cptc";
  auto ov = MakeOverride({0});
  ov.k.dtype = "bf16";
  ov.v.dtype = "bf16";
  cfg.model.decoder.kv_cache->format.overrides = {ov};

  const auto global = ResolveGlobalKvFormat(cfg);
  ASSERT_TRUE(global.window.has_value());
  const auto layer0 = ResolveLayerKvFormat(cfg, 0, /*is_sliding=*/false, global);
  EXPECT_FALSE(layer0.window.has_value());
  const auto layer1 = ResolveLayerKvFormat(cfg, 1, /*is_sliding=*/false, global);
  EXPECT_TRUE(layer1.window.has_value());

  const auto entries = BuildKvCacheFormatSessionEntries(cfg);
  bool checked_layer0 = false;
  for (const auto& [k, v] : entries) {
    if (k == "session.kv_cache.layer_format.past_key_values.0.key") {
      EXPECT_EQ(v.find("|window="), std::string::npos) << v;
      checked_layer0 = true;
    }
  }
  EXPECT_TRUE(checked_layer0);
}

TEST(KvCachePlanTest, GlobalNonCptcSidesSendTheResolvedPairWithoutTheWindow) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.preset = "k4v4_cptc";
  cfg.model.decoder.kv_cache->format.k.dtype = "bf16";
  cfg.model.decoder.kv_cache->format.v.dtype = "bf16";

  const auto global = ResolveGlobalKvFormat(cfg);
  ASSERT_FALSE(global.window.has_value());
  const auto entries = BuildKvCacheFormatSessionEntries(cfg);
  const std::map<std::string, std::string> by_key(entries.begin(), entries.end());
  EXPECT_EQ(by_key.at("session.kv_cache.format_k"), "bf16");
  EXPECT_EQ(by_key.at("session.kv_cache.format_v"), "bf16");
  const auto& preset = by_key.at("session.kv_cache.preset");
  // ORT parses the preset it receives; it must yield the same pair GenAI planned, with no CPTC window.
  onnxruntime::kv_cache::KvCacheFormatPair sent;
  std::string err;
  ASSERT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(preset, sent, err)) << err;
  EXPECT_FALSE(sent.window.has_value()) << preset;
  EXPECT_EQ(onnxruntime::kv_cache::KvFormatPairToString(sent), onnxruntime::kv_cache::KvFormatPairToString(global));
}

}  // namespace
}  // namespace Generators
