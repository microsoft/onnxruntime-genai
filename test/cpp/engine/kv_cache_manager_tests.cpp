// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../src/config.h"
#include "../../../src/engine/kv_cache_plan.h"
#include "../../../src/engine/paged_key_value_cache.h"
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
      {"k=bf16|v=fp16", 512, 512},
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

// The KV cache format is part of the model, so a session option asking ORT for another one fails instead of being
// silently ignored.
TEST(KvCachePlanTest, KvCacheSessionOptionsAreRejected) {
  auto config = CreateConfig(GetOrtEnv(), MODEL_PATH "engine/dummy-decoder");
  config->model.decoder.session_options.config_entries.emplace_back("session.kv_cache.preset", "k8v4");
  try {
    static_cast<void>(CreateModel(GetOrtEnv(), std::move(config)));
    FAIL() << "session.kv_cache.preset was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string{error.what()}.find("kv_cache_format_variant"), std::string::npos) << error.what();
  }
}

// A config granularity re-scales the resolved side, as a spec written that way would.
TEST(KvCachePlanTest, ConfigGranularityResolvesIntoThePair) {
  Config cfg = MakeFormatConfig(2);
  auto& fmt = cfg.model.decoder.kv_cache->format;
  fmt.preset = "fp8_tensor";
  fmt.k.granularity = "per_token_head";  // re-scales the preset's K: fp8 per (token, head) with fp16 scales
  const KvCacheFormatPair global = ResolveGlobalKvFormat(cfg);
  EXPECT_EQ(onnxruntime::kv_cache::ClassifyKvSideCodec(global.k, onnxruntime::kv_cache::kDataTypeBFloat16).kind,
            onnxruntime::kv_cache::KvSideCodecKind::kFp8PerTokenHeadFp16);
  EXPECT_EQ(onnxruntime::kv_cache::ClassifyKvSideCodec(global.v, onnxruntime::kv_cache::kDataTypeBFloat16).kind,
            onnxruntime::kv_cache::KvSideCodecKind::kFp8StaticFp32);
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
  EXPECT_THROW(ResolveGlobalKvFormat(cfg), std::invalid_argument);
}

TEST(KvCachePlanTest, LayerOverridesResolveOnTopOfTheGlobalPair) {
  Config cfg = MakeFormatConfig();
  auto& fmt = cfg.model.decoder.kv_cache->format;
  fmt.preset = "int8_g64";
  Config::Model::Decoder::KvCache::FormatOverride ov;
  ov.layers = {2};
  ov.v.spec = "linear;elem=fp8e4m3;scale=token_head;st=f16";  // only V named: K keeps the global int8_g64
  fmt.overrides.push_back(ov);

  const auto pairs = ResolvePagedLayerKvFormats(cfg);
  ASSERT_EQ(pairs.size(), 4U);
  KvCacheFormatPair global;
  ASSERT_TRUE(onnxruntime::kv_cache::ResolveKvPreset("int8_g64", global));
  for (const int layer : {0, 1, 3}) EXPECT_EQ(pairs[layer], global) << layer;
  EXPECT_EQ(pairs[2].k, global.k);
  EXPECT_EQ(pairs[2].v.element, onnxruntime::kv_cache::KvLogicalType::kFloat8E4M3FN);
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
  KvCacheFormatPair fp8_token_head;
  ASSERT_TRUE(onnxruntime::kv_cache::ResolveKvPreset("fp8_token_head", fp8_token_head));
  EXPECT_EQ(ResolvePagedLayerKvFormats(cfg), (std::vector<KvCacheFormatPair>{fp8_token_head, fp8_token_head}));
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
      ValidateEffectiveKvCacheLayouts(cfg, FakeKvMetadata{});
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
  EXPECT_EQ(message(), "");
  const auto pairs = ResolvePagedLayerKvFormats(cfg);  // layers 3 and 5
  ASSERT_EQ(pairs.size(), 2U);
  EXPECT_EQ(pairs[0], ResolveGlobalKvFormat(cfg));
  EXPECT_NE(pairs[1], ResolveGlobalKvFormat(cfg));
  // ... but an override format that does not parse still fails.
  fmt.overrides[0].preset = "not-a-format";
  EXPECT_NE(message().find("not-a-format"), std::string::npos) << message();
}

// Preset names earlier configs used, which the vendored grammar parks, still declare the same formats.
TEST(KvCachePlanTest, LegacyPresetNamesDeclareTheirFormats) {
  const auto resolve = [](const std::string& preset) {
    Config cfg = MakeFormatConfig(2);
    cfg.model.decoder.kv_cache->format.preset = preset;
    return ResolveGlobalKvFormat(cfg);
  };
  const std::vector<std::pair<std::string, std::string>> names = {
      {"bf16k_fp16v", "k=bf16|v=fp16"}, {"int8_token_head", "int8"}, {"int4_token_head", "int4"}, {"sealkv_k4v4", "k4v4_cptc"}, {"sealkv_k4v2", "k4v2_cptc"}, {"SealKV_K2V2", "k2v2_cptc"}};
  for (const auto& [legacy, current] : names) {
    SCOPED_TRACE(legacy);
    EXPECT_EQ(resolve(legacy), resolve(current));
  }
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "int8_token_head";
  EXPECT_EQ(ResolvePagedLayerKvFormats(cfg)[1], resolve("int8"));
}

// A granularity keeps an FP4 side's FP8 group scales, which the shared parser does not infer.
TEST(KvCachePlanTest, Fp4GranularityKeepsItsFp8GroupScales) {
  Config cfg = MakeFormatConfig(2);
  auto& fmt = cfg.model.decoder.kv_cache->format;
  fmt.preset = "nvfp4_g16";
  fmt.k.granularity = "per_group:16";
  const auto pair = ResolveGlobalKvFormat(cfg);
  EXPECT_EQ(pair.k, pair.v);
  EXPECT_EQ(pair.k.Layout(128).side_type, onnxruntime::kv_cache::kDataTypeUint8);
  EXPECT_EQ(pair.k.Layout(128).side_extent, 8);
}

// Declares the layout a k8v4 layer has at head_size 128: FP8 K with one fp16 scale per (token, head), and packed NVFP4 V
// (64 bytes) with eight fp8 group-16 scales stored as uint8.
void AddK8v4Layer(FakeKvMetadata& metadata, int layer) {
  const std::string l = std::to_string(layer);
  metadata.AddInput("past_key_values." + l + ".key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN, {-1, 16, 2, 128});
  metadata.AddInput("past_key_values." + l + ".key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  metadata.AddInput("past_key_values." + l + ".value", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 64});
  metadata.AddInput("past_key_values." + l + ".value_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 8});
  metadata.AddOutput("present." + l + ".key_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 1});
  metadata.AddOutput("present." + l + ".value_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 8});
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
  FakeKvMetadata k8v4;
  AddK8v4Layer(k8v4, 0);
  AddK8v4Layer(k8v4, 1);
  EXPECT_EQ(EffectiveLayoutError(cfg, k8v4), "");

  // A graph that stores fp16 caches has no side planes.
  FakeKvMetadata fp16;
  for (const std::string name : {"past_key_values.0.key", "past_key_values.0.value", "past_key_values.1.key",
                                 "past_key_values.1.value"}) {
    fp16.AddInput(name, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 128});
  }
  EXPECT_NE(EffectiveLayoutError(cfg, fp16).find("declares float16 storage instead of float8e4m3fn"),
            std::string::npos)
      << EffectiveLayoutError(cfg, fp16);

  auto partial = k8v4;
  partial.RemoveInput("past_key_values.1.value_side");
  partial.RemoveOutput("present.1.value_side");
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("has no side plane input 'past_key_values.1.value_side'"),
            std::string::npos);
  partial = k8v4;
  partial.AddInput("past_key_values.1.value_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 4});
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("extent 4 instead of 8"), std::string::npos);
  partial = k8v4;
  partial.AddInput("past_key_values.1.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, {-1, 16, 2, 128});
  EXPECT_NE(EffectiveLayoutError(cfg, partial).find("head extent 128 instead of 64"), std::string::npos);

  // A layer override is checked per layer; a layer the session has no cache for fails only when named explicitly.
  cfg.model.decoder.kv_cache->format.preset.clear();
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  FakeKvMetadata layer1_only;
  AddK8v4Layer(layer1_only, 1);
  EXPECT_EQ(EffectiveLayoutError(cfg, layer1_only), "");
  FakeKvMetadata layer0_only = fp16;
  layer0_only.RemoveInput("past_key_values.1.key");
  layer0_only.RemoveInput("past_key_values.1.value");
  EXPECT_NE(EffectiveLayoutError(cfg, layer0_only).find("selects layer 1, but the decoder session has no KV cache input"),
            std::string::npos);

  // A relaxed declaration accepts the graph's own layout.
  cfg.model.decoder.kv_cache->format.strict = false;
  EXPECT_EQ(EffectiveLayoutError(cfg, fp16), "");
}

// A variant can keep a scale input's original name and its rank-3 shape, which the paged cache binds through the
// configured scale templates with one value per (token, head).
TEST(KvCachePlanTest, StrictFormatChecksTheSidePlaneThePagedCacheBinds) {
  Config cfg = MakeFormatConfig(1);
  auto& decoder = cfg.model.decoder;
  decoder.kv_cache->format.preset = "fp8_token_head";
  decoder.inputs.past_key_scale_names = "past_key_values.%d.key_scale";
  decoder.inputs.past_value_scale_names = "past_key_values.%d.value_scale";
  decoder.outputs.present_key_scale_names = "present.%d.key_scale";
  decoder.outputs.present_value_scale_names = "present.%d.value_scale";
  FakeKvMetadata metadata;
  for (const std::string side : {"key", "value"}) {
    metadata.AddInput("past_key_values.0." + side, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN, {-1, 16, 2, 128});
    metadata.AddInput("past_key_values.0." + side + "_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2});
    metadata.AddOutput("present.0." + side + "_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2});
  }
  EXPECT_EQ(EffectiveLayoutError(cfg, metadata), "");

  auto wrong = metadata;
  wrong.AddInput("past_key_values.0.key_scale", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 16, 2});
  EXPECT_NE(EffectiveLayoutError(cfg, wrong).find("'past_key_values.0.key_scale' as float32 instead of float16"),
            std::string::npos)
      << EffectiveLayoutError(cfg, wrong);
  // One value per row cannot hold a format's group scales.
  decoder.kv_cache->format.preset = "int8_g64";
  for (const std::string side : {"key", "value"}) {
    metadata.AddInput("past_key_values.0." + side, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {-1, 16, 2, 128});
  }
  EXPECT_NE(EffectiveLayoutError(cfg, metadata).find("extent 1 instead of 2"), std::string::npos)
      << EffectiveLayoutError(cfg, metadata);
}

TEST(KvCachePlanTest, OnlyLayersAnOverrideNamesRequireCacheInputs) {
  Config cfg = MakeFormatConfig(2);
  FakeKvMetadata layer0_only;
  AddK8v4Layer(layer0_only, 0);

  // A rule by kind declares a format for every full layer, but layer 1 was never named.
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({}, "full")};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  EXPECT_EQ(EffectiveLayoutError(cfg, layer0_only), "");

  // Naming layer 1 requires its cache input.
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({0, 1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  EXPECT_NE(EffectiveLayoutError(cfg, layer0_only).find("selects layer 1, but the decoder session has no KV cache input"),
            std::string::npos)
      << EffectiveLayoutError(cfg, layer0_only);
}

TEST(KvCachePlanTest, DecoderPartitionsValidateOnlyTheirOwnLayers) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.overrides = {MakeOverride({0, 1})};
  cfg.model.decoder.kv_cache->format.overrides[0].preset = "k8v4";
  FakeKvMetadata stage0, stage1;
  AddK8v4Layer(stage0, 0);
  AddK8v4Layer(stage1, 1);
  const std::vector<int> layers0{0}, layers1{1};
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0, layers0));
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1, layers1));
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0), std::runtime_error);
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1), std::runtime_error);
  stage0.AddInput("past_key_values.0.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 128});
  EXPECT_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage0, layers0), std::runtime_error);
  EXPECT_NO_THROW(ValidateEffectiveKvCacheLayouts(cfg, stage1, layers1));
}

TEST(KvCachePlanTest, StrictLayoutValidationCannotDistinguishRotationCodecs) {
  Config cfg = MakeFormatConfig(1);
  auto& format = cfg.model.decoder.kv_cache->format;
  format.preset = "int8_g64";
  FakeKvMetadata metadata;
  for (const std::string side : {"key", "value"}) {
    metadata.AddInput("past_key_values.0." + side, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, {-1, 16, 2, 128});
    metadata.AddInput("past_key_values.0." + side + "_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 2});
    metadata.AddOutput("present.0." + side + "_side", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {-1, 16, 2, 2});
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
}

TEST(KvCachePlanTest, GlobalNonCptcSidesDropTheRecentWindow) {
  Config cfg = MakeFormatConfig(2);
  cfg.model.decoder.kv_cache->format.preset = "k4v4_cptc";
  cfg.model.decoder.kv_cache->format.k.dtype = "bf16";
  cfg.model.decoder.kv_cache->format.v.dtype = "bf16";

  const auto global = ResolveGlobalKvFormat(cfg);
  EXPECT_FALSE(global.window.has_value());
  // The declared pair round-trips through the parser the kernels use.
  onnxruntime::kv_cache::KvCacheFormatPair parsed;
  std::string err;
  ASSERT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(onnxruntime::kv_cache::KvFormatPairToString(global), parsed, err))
      << err;
  EXPECT_EQ(parsed, global);
}

}  // namespace
}  // namespace Generators
