// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include <cassert>
#include <cstdint>

#include "ortx_utils.h"
#include "../span.h"
#include "onnxruntime_api.h"
#include "config.h"

namespace Generators {

template <typename T>
struct OrtxPtr {
  ~OrtxPtr() { OrtxDispose(&p_); }
  T** Address() {
    assert(!p_);
    return &p_;
  }
  operator T*() { return p_; }
  operator const T*() const { return p_; }

  T* p_{};
};

const char* TypeToString(ONNXTensorElementDataType type);
// A consumer must finish reading a handoff slot before the producer can reuse it.
bool HasAsyncRunOption(const std::optional<Config::RunOptions>& options);
const OrtMemoryInfo* GetDeviceInputMemory(const OrtSession& session, const char* name);

int64_t ElementCountFromShape(std::span<const int64_t> shape);

// NOTE: Until all compilers fully support C++23 and give us float16_t and bfloat16_t, we have to do it ourselves:

// Slower fp16 to fp32 conversion that handles NaN and Inf (useful for debugging vs runtime conversion)
float Float16ToFloat32(uint16_t v);
float BFloat16ToFloat32(uint16_t v);
uint16_t Float32ToBFloat16(float v);
uint16_t Float32ToBFloat16RoundNearestEven(float v);

inline float ToFloat32(Ort::Float16_t v) { return Float16ToFloat32(v); }
inline float ToFloat32(Ort::BFloat16_t v) { return BFloat16ToFloat32(v); }

// Fast fp16<->fp32 conversions that do not handle NaN and Inf but are fast (as these are not typical values)
float FastFloat16ToFloat32(const uint16_t x);
uint16_t FastFloat32ToFloat16(float v);

// Bulk conversions used by the CPU cast. On x86 these use F16C / SSE2 when the CPU supports them.
void ConvertFloat16ToFloat32(const uint16_t* src, float* dst, size_t count);
void ConvertFloat32ToFloat16(const float* src, uint16_t* dst, size_t count);
void ConvertBFloat16ToFloat32(const uint16_t* src, float* dst, size_t count);
void ConvertFloat32ToBFloat16(const float* src, uint16_t* dst, size_t count);

}  // namespace Generators
