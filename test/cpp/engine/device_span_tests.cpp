// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include <gtest/gtest.h>

#include "engine_test_helpers.h"
#include "smartptrs.h"

namespace Generators::test {
namespace {

struct UploadRecorder : DeviceBuffer {
  explicit UploadRecorder(size_t bytes) : storage{std::make_unique<uint8_t[]>(bytes)} {
    size_in_bytes_ = bytes;
    p_device_ = p_cpu_ = storage.get();
  }

  const char* GetType() const override { return "recorder"; }
  void AllocateCpu() override {}
  void CopyDeviceToCpu() override {}
  void CopyCpuToDevice() override { ++whole_uploads; }
  void CopyFrom(size_t, DeviceBuffer&, size_t, size_t) override {}
  void Zero() override {}

  std::unique_ptr<uint8_t[]> storage;
  size_t whole_uploads{};
};

struct RangeUploadRecorder final : UploadRecorder {
  using UploadRecorder::UploadRecorder;

  void CopyCpuRangeToDevice(size_t begin_bytes, size_t size_in_bytes) override {
    range = std::pair{begin_bytes, size_in_bytes};
  }

  std::optional<std::pair<size_t, size_t>> range;
};

}  // namespace

// DeviceBuffer objects are created by the dynamically loaded add-ons and called through by the host (and the other way
// around), so adding the virtual CopyCpuRangeToDevice moved the slots of CopyFrom, Zero and the methods after them. A host
// that accepted an add-on built before it would dispatch to the wrong methods; the version the host demands must therefore
// stay past the layout that introduced it. An add-on built from a tree without the ranged upload reports at most 17, the
// version that added the qwen4_graph member to Config::Model.
TEST(DeviceInterfaceVersionTest, IsPastTheDeviceBufferRangedUploadLayout) {
  constexpr uint32_t kVersionOfTheRangedUpload = 18;
  EXPECT_GE(kDeviceInterfaceVersion, kVersionOfTheRangedUpload);
}

// Config is built by the host and read by the dynamically loaded add-ons, so the max_batch_size member that Qwen4Graph
// gained moved the offsets of the members of Config::Model and Config after it. An add-on built before it would read
// them from the wrong place; the version the host demands must therefore stay past the layout that introduced it. An
// add-on built from a tree without the member reports at most 18.
TEST(DeviceInterfaceVersionTest, IsPastTheQwen4GraphMaxBatchSizeConfigLayout) {
  constexpr uint32_t kVersionOfTheMaxBatchSize = 19;
  EXPECT_GE(kDeviceInterfaceVersion, kVersionOfTheMaxBatchSize);
}

// Config::Model::Qwen4Graph::Prefill gained max_chunk and the runtime-profile model overlay gained qwen4_graph_prefill,
// moving the offsets of the Config members after them. The host must reject an add-on built before that layout (which
// reports at most 25) as well as one built after a later bump, and accept only its own version.
TEST(DeviceInterfaceVersionTest, RejectsAnAddOnFromBeforeOrAfterThePrefillMaxChunkConfigLayout) {
  constexpr uint32_t kVersionOfThePrefillMaxChunk = 26;
  EXPECT_GE(kDeviceInterfaceVersion, kVersionOfThePrefillMaxChunk);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kVersionOfThePrefillMaxChunk - 1), std::runtime_error);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion - 1), std::runtime_error);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion + 1), std::runtime_error);
  EXPECT_NO_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion));
}

// Config::Model::Decoder gained the kv_cache member, which moved the offsets of the decoder members after it. The host
// must reject an add-on built before it (which reports at most 27) instead of letting it read Config at stale offsets.
TEST(DeviceInterfaceVersionTest, RejectsAnAddOnBuiltBeforeTheDecoderKvCacheConfigLayout) {
  constexpr uint32_t kVersionOfTheDecoderKvCache = 28;
  EXPECT_GE(kDeviceInterfaceVersion, kVersionOfTheDecoderKvCache);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kVersionOfTheDecoderKvCache - 1), std::runtime_error);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion + 1), std::runtime_error);
  EXPECT_NO_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion));
}

// Config::Model::Decoder gained allow_zero_selected_logits, moving the offsets of the decoder members after it. The
// host must reject an add-on built before it (which reports at most 29) instead of letting it read Config at stale
// offsets.
TEST(DeviceInterfaceVersionTest, RejectsAnAddOnBuiltBeforeTheAllowZeroSelectedLogitsConfigLayout) {
  constexpr uint32_t kVersionOfAllowZeroSelectedLogits = 30;
  EXPECT_GE(kDeviceInterfaceVersion, kVersionOfAllowZeroSelectedLogits);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kVersionOfAllowZeroSelectedLogits - 1), std::runtime_error);
  EXPECT_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion + 1), std::runtime_error);
  EXPECT_NO_THROW(CheckDeviceInterfaceVersion(kDeviceInterfaceVersion));
}

TEST(DeviceSpanTest, RangeUploadForwardsTheByteRangeOfTheSubspan) {
  auto buffer = std::make_shared<RangeUploadRecorder>(16 * sizeof(int32_t));
  auto* recorder = buffer.get();
  DeviceSpan<int32_t> whole{std::move(buffer)};

  whole.subspan(4, 3).CopyCpuRangeToDevice();

  ASSERT_TRUE(recorder->range.has_value());
  EXPECT_EQ(recorder->range->first, 4 * sizeof(int32_t));
  EXPECT_EQ(recorder->range->second, 3 * sizeof(int32_t));
  EXPECT_EQ(recorder->whole_uploads, 0u);
}

TEST(DeviceSpanTest, RangeUploadFallsBackToTheWholeBufferWithoutAnOverride) {
  auto buffer = std::make_shared<UploadRecorder>(16 * sizeof(int32_t));
  auto* recorder = buffer.get();
  DeviceSpan<int32_t> whole{std::move(buffer)};

  whole.subspan(4, 3).CopyCpuRangeToDevice();

  EXPECT_EQ(recorder->whole_uploads, 1u);
}

TEST(DeviceSpanTest, CopyCpuToDeviceStillUploadsTheWholeBufferForASubspan) {
  auto buffer = std::make_shared<RangeUploadRecorder>(16 * sizeof(int32_t));
  auto* recorder = buffer.get();
  DeviceSpan<int32_t> whole{std::move(buffer)};

  whole.subspan(4, 3).CopyCpuToDevice();

  EXPECT_EQ(recorder->whole_uploads, 1u);
  EXPECT_FALSE(recorder->range.has_value());
}

#if USE_CUDA
TEST(HostExchangeTest, DeviceWorkWaitsForWhatTheHostMakesOfItsResults) {
  std::shared_ptr<Model> model;
  try {
    model = LoadSyntheticPagedCudaModel();
  } catch (const std::exception& error) {
    GTEST_SKIP() << "CUDA EP unavailable: " << error.what();
  }
  auto& device = *model->p_device_;
  constexpr size_t kCount = 1000, kBytes = kCount * sizeof(int32_t);
  auto exchange = device.CreateHostExchange(2 * kBytes);
  ASSERT_NE(exchange, nullptr);
  ASSERT_EQ(exchange->Host().size(), 2 * kBytes);
  auto source = device.Allocate<int32_t>(kCount);
  auto target = device.Allocate<int32_t>(kCount);
  std::iota(source.CpuSpan().begin(), source.CpuSpan().end(), 1);
  source.CopyCpuToDevice();
  std::fill(target.CpuSpan().begin(), target.CpuSpan().end(), -1);
  target.CopyCpuToDevice();
  const std::array publish{HostExchange::Copy{source.Span().data(), 0, kBytes}};
  const std::array gate{HostExchange::Copy{target.Span().data(), kBytes, kBytes}};

  for (uint32_t ticket = 1; ticket <= 3; ++ticket) {
    exchange->QueuePublish(publish, ticket);
    exchange->QueueGate(gate, ticket);
    exchange->AwaitPublish(ticket);
    const auto* received = reinterpret_cast<const int32_t*>(exchange->Host().data());
    auto* reply = reinterpret_cast<int32_t*>(exchange->Host().data() + kBytes);
    for (size_t i = 0; i < kCount; ++i) reply[i] = received[i] * static_cast<int32_t>(ticket);
    exchange->OpenGate(ticket);
    const auto result = target.CopyDeviceToCpu();
    EXPECT_FALSE(exchange->GateTimedOut(ticket));
    for (size_t i = 0; i < kCount; ++i) ASSERT_EQ(result[i], static_cast<int32_t>((i + 1) * ticket)) << i;
  }

  // Nobody opens this gate. The device gives up, says so and leaves the target alone.
  exchange->QueueGate(gate, 4);
  device.Synchronize();
  EXPECT_TRUE(exchange->GateTimedOut(4));
  EXPECT_EQ(target.CopyDeviceToCpu()[0], 3);

  const std::array unaligned{HostExchange::Copy{target.Span().data(), 2, 4}};
  const std::array outside{HostExchange::Copy{target.Span().data(), 2 * kBytes, 4}};
  EXPECT_THROW(exchange->QueueGate(unaligned, 5), std::invalid_argument);
  EXPECT_THROW(exchange->QueueGate(outside, 5), std::invalid_argument);
  EXPECT_THROW(exchange->QueueGate(gate, 0), std::invalid_argument);
}
#endif

}  // namespace Generators::test
