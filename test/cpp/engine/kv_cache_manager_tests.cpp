// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../src/config.h"
#include "../../../src/engine/kv_cache_plan.h"
#include "../../../src/engine/tiered_layer_pool.h"

namespace Generators {
namespace {

std::vector<KvLayerGeometry> MakeGptOssLayers(int num_layers, const std::string& preset, int kv_heads = 8, int head_dim = 256) {
  std::vector<KvLayerGeometry> layers;
  KvCacheFormatPair pair;
  std::string err;
  EXPECT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(preset, pair, err)) << err;
  for (int i = 0; i < num_layers; ++i) {
    KvLayerGeometry g;
    g.layer_id = i;
    g.key_input_name = "past_key_values." + std::to_string(i) + ".key";
    // Alternate sliding (even) and full (odd) layers like gpt-oss.
    g.kind = (i % 2 == 0) ? KvLayerGeometry::Kind::kSliding : KvLayerGeometry::Kind::kFull;
    g.op = KvLayerGeometry::Op::kPaged;
    FillKvSideGeometry(pair.k, kv_heads, head_dim, onnxruntime::kv_cache::kDataTypeBFloat16, g.k);
    FillKvSideGeometry(pair.v, kv_heads, head_dim, onnxruntime::kv_cache::kDataTypeBFloat16, g.v);
    layers.push_back(std::move(g));
  }
  return layers;
}

Config MakeFormatConfig(int num_layers = 4) {
  Config cfg;
  cfg.model.decoder.num_hidden_layers = num_layers;
  cfg.model.decoder.num_key_value_heads = 2;
  cfg.model.decoder.head_size = 128;
  cfg.model.decoder.inputs.past_key_names = "past_key_values.%d.key";
  cfg.model.decoder.kv_cache = Config::Model::Decoder::KvCache{};
  return cfg;
}

TEST(KvCachePlanTest, AllPresetsByteAccountingD256) {
  struct Expected {
    const char* preset;
    size_t k_payload;
    size_t k_side;
    size_t v_payload;
    size_t v_side;
    size_t total;
  };
  const Expected cases[] = {
      {"bf16k_fp16v", 512, 0, 512, 0, 1024},
      {"int8_g64", 256, 8, 256, 8, 528},
      {"fp8_token_head", 256, 2, 256, 2, 516},
      {"nvfp4_g16", 128, 16, 128, 16, 288},
      {"k8v4", 256, 2, 128, 16, 402},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.preset);
    KvCacheFormatPair pair;
    std::string err;
    ASSERT_TRUE(onnxruntime::kv_cache::ParseKvFormatPair(c.preset, pair, err)) << err;
    KvSideGeometry k, v;
    FillKvSideGeometry(pair.k, 1, 256, onnxruntime::kv_cache::kDataTypeBFloat16, k);
    FillKvSideGeometry(pair.v, 1, 256, onnxruntime::kv_cache::kDataTypeBFloat16, v);
    EXPECT_EQ(k.payload_bytes_per_token, c.k_payload);
    EXPECT_EQ(k.side_bytes_per_token, c.k_side);
    EXPECT_EQ(v.payload_bytes_per_token, c.v_payload);
    EXPECT_EQ(v.side_bytes_per_token, c.v_side);
    EXPECT_EQ(k.payload_bytes_per_token + k.side_bytes_per_token + v.payload_bytes_per_token + v.side_bytes_per_token,
              c.total);
  }
}

TEST(KvCachePlanTest, ConfiguredSidesSizeExactlyLikeOrt) {
  // Shorthand int8 has one fp32 scale per (token, kv_head): 128 payload + 4 side bytes per head.
  Config cfg = MakeFormatConfig();
  cfg.model.decoder.kv_cache->format.k.dtype = "int8";
  cfg.model.decoder.kv_cache->format.v.dtype = "int8";
  cfg.model.decoder.kv_cache->format.v.granularity = "per_group:64";  // -> Int8Group64 with fp16 scales
  auto geoms = BuildKvLayerGeometries(cfg);
  ASSERT_EQ(geoms.size(), 4U);
  EXPECT_EQ(geoms[0].k.payload_bytes_per_token, 2U * 128U);
  EXPECT_EQ(geoms[0].k.side_bytes_per_token, 2U * 4U);
  EXPECT_EQ(geoms[0].v.side_bytes_per_token, 2U * 2U * 2U);  // two fp16 group scales per head

  // A canonical spec is honored, and unknown names are an error instead of silently sized as bf16.
  cfg.model.decoder.kv_cache->format.k = {};
  cfg.model.decoder.kv_cache->format.k.spec = "linear;elem=fp8e4m3;scale=token_head;st=f16;rot=hd";
  geoms = BuildKvLayerGeometries(cfg);
  EXPECT_EQ(geoms[0].k.payload_bytes_per_token, 2U * 128U);
  EXPECT_EQ(geoms[0].k.side_bytes_per_token, 2U * 2U);
  cfg.model.decoder.kv_cache->format.preset = "fp8_row";  // renamed to fp8_token_head
  EXPECT_THROW(BuildKvLayerGeometries(cfg), std::invalid_argument);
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

  // Sizing uses the per-layer pair too.
  const auto geoms = BuildKvLayerGeometries(cfg);
  EXPECT_EQ(geoms[2].v.side_bytes_per_token, 2U * 2U);
  EXPECT_EQ(geoms[1].v.side_bytes_per_token, 2U * 2U * 2U);
}

TEST(KvCachePlanTest, RelativeScalesFileResolvesAgainstModelFolder) {
  Config cfg = MakeFormatConfig();
  cfg.config_path = fs::path(std::string("model_dir"));
  auto& fmt = cfg.model.decoder.kv_cache->format;
  const auto scales_entry = [&] {
    for (const auto& [k, v] : BuildKvCacheFormatSessionEntries(cfg)) {
      if (k == "session.kv_cache.scales_file") return v;
    }
    return std::string{};
  };
  fmt.scales_file = "kv_scales.safetensors";
  EXPECT_EQ(scales_entry(), (fs::path(std::string("model_dir")) / "kv_scales.safetensors").string());
#if defined(_WIN32)
  const std::string absolute = "C:\\scales\\kv_scales.safetensors";
#else
  const std::string absolute = "/scales/kv_scales.safetensors";
#endif
  fmt.scales_file = absolute;
  EXPECT_EQ(scales_entry(), absolute);
}

TEST(KvCachePlanTest, GeometryCoversOnlyThePagedStateGroup) {
  Config cfg = MakeFormatConfig(6);
  Config::Model::Decoder::StateGroup paged;
  paged.kind = Config::Model::Decoder::StateGroupKind::PagedKeyValue;
  paged.layer_ids = {3, 5};
  Config::Model::Decoder::StateGroup recurrent;
  recurrent.kind = Config::Model::Decoder::StateGroupKind::FixedRecurrent;
  recurrent.layer_ids = {0, 1, 2, 4};
  cfg.model.decoder.state_groups = std::vector<Config::Model::Decoder::StateGroup>{recurrent, paged};
  const auto geoms = BuildKvLayerGeometries(cfg);
  ASSERT_EQ(geoms.size(), 2U);
  EXPECT_EQ(geoms[0].key_input_name, "past_key_values.3.key");
  EXPECT_EQ(geoms[1].key_input_name, "past_key_values.5.key");
}

TEST(KvCachePlanTest, DeviceBytesBudgetDisablesStreamingWhenWindowCoversContext) {
  Config cfg;
  cfg.model.decoder.kv_cache = Config::Model::Decoder::KvCache{};
  cfg.model.decoder.kv_cache->offload.mode = "on";
  cfg.model.decoder.kv_cache->offload.device_kv_bytes = 1ULL << 30;
  cfg.model.decoder.kv_cache->offload.host_pinned_bytes = 16ULL << 30;
  const auto layers = MakeGptOssLayers(4, "bf16", 2, 128);
  // chunk 256 >= capacity 256 - R: the minimum resident window already covers the context.
  const auto plan = PlanKvCache(cfg, layers, /*capacity=*/256, /*max_batch=*/1, /*block_size=*/16,
                                /*chunk_size=*/256, KvHostInfo{64ULL << 30}, /*read_env_aliases=*/false);
  EXPECT_FALSE(plan.streaming);
}

TEST(KvCachePlanTest, PrecedenceResidentTokensOverDeviceBytesAndBatchScaling) {
  Config cfg;
  cfg.model.decoder.kv_cache = Config::Model::Decoder::KvCache{};
  cfg.model.decoder.kv_cache->format.preset = "k8v4";
  cfg.model.decoder.kv_cache->offload.mode = "on";
  cfg.model.decoder.kv_cache->offload.device_resident_tokens = 1024;
  cfg.model.decoder.kv_cache->offload.device_kv_bytes = 1ULL << 20;  // tiny, should be ignored because tokens > 0
  cfg.model.decoder.kv_cache->offload.host_pinned_bytes = 16ULL << 30;

  const auto layers = MakeGptOssLayers(8, "k8v4", /*kv_heads=*/4, /*head_dim=*/256);
  const KvHostInfo host{64ULL << 30};
  const auto plan = PlanKvCache(cfg, layers, /*capacity=*/8192, /*max_batch=*/2, /*block_size=*/16,
                                /*chunk_size=*/256, host, /*read_env_aliases=*/false);
  ASSERT_TRUE(plan.streaming);
  EXPECT_EQ(plan.streamed_layers, (std::vector<int>{1, 3, 5, 7}));  // only full layers stream
  EXPECT_EQ(plan.device_resident_tokens, 1024);
  EXPECT_EQ(plan.rewind_slack_tokens, 16);
  // devB = B * (ceil((1024+16)/16) + ceil(256/16) + 1) = 2 * (65 + 16 + 1) = 164
  EXPECT_EQ(plan.device_blocks_per_layer, 164U);
  // hostB = B * ceil(8192/16) = 2 * 512 = 1024
  EXPECT_EQ(plan.host_blocks_per_layer, 1024U);
  // Verify k8v4 bytes_per_token = 4 * 402 = 1608; 4 streamed layers * 1024 blocks * 16 tok * 1608 B
  EXPECT_EQ(plan.host_pinned_bytes, 4ULL * 1024ULL * 16ULL * 1608ULL);
}

TEST(KvCachePlanTest, DeviceBytesBinarySearchAndLaterLayersFirstWithinHostBudget) {
  Config cfg;
  cfg.model.decoder.kv_cache = Config::Model::Decoder::KvCache{};
  cfg.model.decoder.kv_cache->format.preset = "bf16k_fp16v";
  cfg.model.decoder.kv_cache->offload.mode = "on";
  cfg.model.decoder.kv_cache->offload.device_resident_tokens = 0;

  // 4 full layers (1,3,5,7), each 4 heads * 1024 B = 4096 B/tok -> at 4096 cap, 16 MiB/layer.
  // Cap host budget at 50 MiB so only the 3 LATEST full layers (3, 5, 7) fit (48 MiB).
  // Cap device_kv_bytes at 40 MiB so N is solved below capacity.
  cfg.model.decoder.kv_cache->offload.device_kv_bytes = 40ULL << 20;
  cfg.model.decoder.kv_cache->offload.host_pinned_bytes = 50ULL << 20;
  const auto layers = MakeGptOssLayers(8, "bf16k_fp16v", /*kv_heads=*/4, /*head_dim=*/256);
  const KvHostInfo host{64ULL << 30};
  const auto plan = PlanKvCache(cfg, layers, /*capacity=*/4096, /*max_batch=*/1, /*block_size=*/16,
                                /*chunk_size=*/128, host, /*read_env_aliases=*/false);
  ASSERT_TRUE(plan.streaming);
  EXPECT_EQ(plan.streamed_layers, (std::vector<int>{3, 5, 7}));
  EXPECT_LE(plan.host_pinned_bytes, 50ULL << 20);
  EXPECT_LE(plan.device_kv_bytes + plan.stage_bytes, 40ULL << 20);
  EXPECT_LT(plan.device_resident_tokens, 4096);
}

TEST(TieredLayerPoolTest, ExclusiveEndCutoffAndVersionMonotonicityAndDeepRewindPromotion) {
  // block_size=16, Dsz=8, Hsz=8, N=32, R=16 => keep_tokens = 48.
  TieredLayerPool pool(/*block_size=*/16, /*num_device_blocks=*/8, /*num_host_blocks=*/8);
  pool.AddSequence(1);
  // Append 55 tokens -> 4 blocks: [0..16), [16..32), [32..48), [48..55)
  // cutoff = 55 - 48 = 7 < 16 => NO block migrates (even though block 0 starts at 0 < 55-32!).
  pool.Append(1, 55);
  EXPECT_EQ(pool.MigrateAgedBlocks(32, 16), 0U);

  // Append 10 more tokens -> length = 65 -> 5 blocks: [0..16), [16..32), [32..48), [48..64), [64..65).
  // cutoff = 65 - 48 = 17 => ONLY block 0 (exclusive end 16 <= 17) migrates!
  pool.Append(1, 10);
  std::vector<TieredBlockTransfer> recorded;
  const size_t migrated = pool.MigrateAgedBlocks(32, 16, [&](std::span<const TieredBlockTransfer> ops) {
    recorded.insert(recorded.end(), ops.begin(), ops.end());
  });
  ASSERT_EQ(migrated, 1U);
  ASSERT_EQ(recorded.size(), 1U);
  EXPECT_EQ(recorded[0].direction, TieredBlockTransfer::Direction::kDeviceToHost);
  EXPECT_EQ(recorded[0].new_host_version, 1);
  const int32_t first_host_id = recorded[0].host_block_id;
  EXPECT_EQ(pool.SequenceTieredBlocks(1)[0], static_cast<int32_t>(8 + first_host_id));
  EXPECT_LT(pool.SequenceTieredBlocks(1)[1], 8);  // still on device

  // Append 16 more -> length = 81, cutoff = 33 => block 1 migrates too.
  pool.Append(1, 16);
  EXPECT_EQ(pool.MigrateAgedBlocks(32, 16), 1U);
  EXPECT_GE(pool.SequenceTieredBlocks(1)[0], 8);
  EXPECT_GE(pool.SequenceTieredBlocks(1)[1], 8);

  // Short rewind within R (81 -> 70): touches device blocks only, zero H2D promotions!
  std::vector<TieredBlockTransfer> promos;
  pool.Rewind(1, 70, 32, 16, [&](std::span<const TieredBlockTransfer> ops) {
    promos.insert(promos.end(), ops.begin(), ops.end());
  });
  EXPECT_TRUE(promos.empty());
  EXPECT_EQ(pool.SequenceLength(1), 70U);

  // Deep rewind into host block 0 (70 -> 10): frees blocks 1..4, promotes host block 0 back to device!
  pool.Rewind(1, 10, 32, 16, [&](std::span<const TieredBlockTransfer> ops) {
    promos.insert(promos.end(), ops.begin(), ops.end());
  });
  ASSERT_EQ(promos.size(), 1U);
  EXPECT_EQ(promos[0].direction, TieredBlockTransfer::Direction::kHostToDevice);
  EXPECT_EQ(promos[0].host_block_id, first_host_id);
  ASSERT_EQ(pool.SequenceTieredBlocks(1).size(), 1U);
  EXPECT_LT(pool.SequenceTieredBlocks(1)[0], 8);  // tail is now writable on device!

  // Remove seq 1 and add seq 2: reusing the same host block MUST bump its version (> 1)!
  pool.Remove(1);
  pool.AddSequence(2);
  pool.Append(2, 65);
  std::vector<TieredBlockTransfer> seq2_ops;
  ASSERT_EQ(pool.MigrateAgedBlocks(32, 16, [&](std::span<const TieredBlockTransfer> ops) {
    seq2_ops.insert(seq2_ops.end(), ops.begin(), ops.end());
  }),
            1U);
  EXPECT_GT(pool.HostVersions()[1 + static_cast<size_t>(seq2_ops[0].host_block_id)], 1);

  // Reset increments pool generation host_version_[0].
  const int32_t gen_before = pool.HostVersions()[0];
  pool.Reset();
  EXPECT_EQ(pool.HostVersions()[0], gen_before + 1);
  EXPECT_EQ(pool.FreeDeviceBlocks(), 8U);
  EXPECT_EQ(pool.FreeHostBlocks(), 8U);
}

}  // namespace
}  // namespace Generators
