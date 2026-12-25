// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared device helpers of the glue ops (region `glue` of the fused DSpine2 drafter): bf16 <-> fp32 vector packing,
// multi-value warp reductions and the programmatic-dependent-launch helpers.
#pragma once

#include "common.h"

namespace dspine2 {
namespace {
namespace glue {

constexpr int kRows = 7;       // proposals of a block
constexpr int kHidden = 2048;  // model width
constexpr int kGroups = 128;   // groups of the sub-layer convolution (16 channels each)
constexpr int kProj = 512;     // kernel projection of a sub-layer convolution: [side 2][tap 2][group 128]
constexpr int kThreads = 256;  // 8 channels per thread

using bf16 = __nv_bfloat16;

// ---- vectors of 8 bf16 (one 16-byte load) ----------------------------------------------------------------------
__device__ __forceinline__ void Unpack8(const uint4& v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xffff0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xffff0000u);
  f[4] = __uint_as_float(v.z << 16);
  f[5] = __uint_as_float(v.z & 0xffff0000u);
  f[6] = __uint_as_float(v.w << 16);
  f[7] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ uint32_t Pack2(float lo, float hi) {
  const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 Pack8(const float (&f)[8]) {
  return make_uint4(Pack2(f[0], f[1]), Pack2(f[2], f[3]), Pack2(f[4], f[5]), Pack2(f[6], f[7]));
}

// BF16 rounding of two values in place with one packed conversion (RoundBf16 of common.h converts one value at a time
// on the slow scalar conversion path, which dominates the norm kernels).
__device__ __forceinline__ void RoundBf16x2(float& a, float& b) {
  const uint32_t packed = Pack2(a, b);
  a = __uint_as_float(packed << 16);
  b = __uint_as_float(packed & 0xffff0000u);
}

// Weights / constants (never written by a kernel of the same graph run before this one): read-only path.
__device__ __forceinline__ uint4 LoadW(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
// Activations written by earlier kernels: L2 path.
__device__ __forceinline__ uint4 LoadA(const void* p) { return __ldcg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float LoadBf16(const bf16* p) { return __bfloat162float(__ldcg(p)); }

// silu / tanh exactly as the torch CUDA kernels compute them (opmath fp32).
__device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }

// ---- programmatic dependent launch (sm_90) ---------------------------------------------------------------------
// Launch() starts a kernel while its predecessor in the stream is still draining (the CUDA graph gets a programmatic
// edge). The kernel loads the weights (which no kernel writes) first, then calls GridDependencyWait(), which returns once
// the predecessor has completed and its results are visible; only then may it read activations or write results.
// GridDependencyTrigger() lets the successor start early, it does not weaken the wait of the successor. Both are no-ops
// where there is no programmatic dependency (sm_80, launches without the attribute).
__device__ __forceinline__ void GridDependencyWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void GridDependencyTrigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool SupportsProgrammaticLaunch() {
  static const bool supported = [] {
    int device = 0, major = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 9;
  }();
  return supported;
}

template <typename... KernelArgs, typename... Args>
void Launch(void (*kernel)(KernelArgs...), int grid, int block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(grid);
  config.blockDim = dim3(block);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = SupportsProgrammaticLaunch() ? 1 : 0;
  DSPINE2_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
}

// ---- warp reductions ------------------------------------------------------------------------------------------
// Sums N values per lane over the lanes of a group (a group = the lanes that differ in the bits of kStartMask and below,
// kStartMask = 16: the whole warp) with N - 1 + (the remaining butterfly steps) shuffles instead of N * log2(lanes):
// every step halves the number of values a lane keeps. Lane l ends with the total of output (l & (2 * kStartMask - 1))
// >> (log2(2 * kStartMask) - log2(N)) in v[0] (and as the return value); lanes with the same output hold bit-identical
// totals. The recursion keeps every index a compile-time constant, so v stays in registers.
template <int N, int kMask>
__device__ __forceinline__ float WarpSumMany(float* v, int lane) {
  static_assert(N >= 1 && (N & (N - 1)) == 0, "N must be a power of two");
  if constexpr (N == 1) {
    float x = v[0];
#pragma unroll
    for (int m = kMask; m >= 1; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    v[0] = x;
    return x;
  } else {
    constexpr int half = N / 2;
    const bool upper = (lane & kMask) != 0;
#pragma unroll
    for (int i = 0; i < half; ++i) {
      const float send = upper ? v[i] : v[i + half];
      const float keep = upper ? v[i + half] : v[i];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, kMask);
    }
    return WarpSumMany<half, kMask / 2>(v, lane);
  }
}

}  // namespace glue
}  // namespace
}  // namespace dspine2
