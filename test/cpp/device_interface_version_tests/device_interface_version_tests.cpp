// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cstdint>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "generator/generators.h"
#include "telemetry_test_environment.h"

#if defined(_WIN32)
#define LEGACY_ADDON_IMPORT __declspec(dllimport)
#else
#define LEGACY_ADDON_IMPORT
#endif

extern "C" {
LEGACY_ADDON_IMPORT uint32_t GetInterfaceVersion();
LEGACY_ADDON_IMPORT void SetLegacyInterfaceVersion(uint32_t version);
LEGACY_ADDON_IMPORT uint32_t GetLegacyInterfaceCallCount();
}

namespace Generators::test {

class LegacyDeviceInterfaceVersionTest : public ::testing::TestWithParam<DeviceType> {
 protected:
  void RejectsVersionBeforeUsingInterface(uint32_t version) {
    SetLegacyInterfaceVersion(version);
    ASSERT_EQ(GetInterfaceVersion(), version);
    const auto calls_before = GetLegacyInterfaceCallCount();
    try {
      GetDeviceInterface(GetParam());
      ADD_FAILURE() << "An add-on without the matching Engine policy/config layouts must be rejected.";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string{error.what()},
                "Cuda interface not available: CUDA add-on interface version mismatch: expected " +
                    std::to_string(kDeviceInterfaceVersion) +
                    ", got " + std::to_string(version) +
                    "; install a matching onnxruntime-genai-cuda package");
    }
    EXPECT_EQ(GetLegacyInterfaceCallCount(), calls_before);
  }
};

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion19BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(19);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion20BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(20);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion21BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(21);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion22BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(22);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion23BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(23);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion24BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(24);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsPreemptionBranchVersion25BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(25);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsMainVersion28BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(28);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion29BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(29);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsVersion30BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(30);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion31BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(31);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion32BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(32);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion33BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(33);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion34BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(34);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion35BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(35);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion36BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(36);
}

TEST_P(LegacyDeviceInterfaceVersionTest, RejectsEitherParentVersion37BeforeUsingItsInterface) {
  RejectsVersionBeforeUsingInterface(37);
}

INSTANTIATE_TEST_SUITE_P(
    CudaAndTensorRtRtx, LegacyDeviceInterfaceVersionTest,
    ::testing::Values(DeviceType::CUDA, DeviceType::NvTensorRtRtx));

}  // namespace Generators::test

int main(int argc, char** argv) {
  Generators::test::SuppressTelemetryForTests();
  ::testing::InitGoogleTest(&argc, argv);
  const int result = RUN_ALL_TESTS();
  Generators::Shutdown();
  return result;
}
