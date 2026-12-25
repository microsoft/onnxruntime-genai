// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared constants and device helpers of the QSP bridge-hop kernels (ops/hop_*.cu, region `hop`).
#pragma once

#include "common.h"

namespace dspine2 {
namespace hop {

constexpr int kHidden = 2048;
constexpr int kRows = 7;               // 6 senders + the anchor row
constexpr int kSenders = 6;
constexpr int kReadGd = 768;           // gate | up of the read MLP
constexpr int kReadUp = 384;
constexpr int kCoreVocab = 8192;
constexpr int kRouterRows = 1024;      // clusters
constexpr int kClusterSize = 256;
constexpr int kSlots = 2 * kClusterSize;  // dynamic candidates per sender (top-2 clusters)
constexpr int kLatent = 512;           // the spine u
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kCoreRouter = kCoreVocab + kRouterRows;
constexpr int kEnHn = 2560 + 1536;     // columns of the merged en | hn GEMM
constexpr int kEnCols = 2560;
constexpr int kFlagCount = 64;         // int32 counters shared by the kernels of one hop: [0, 6) route, [8, 14) expect

// ---- bf16 <-> float -----------------------------------------------------------------------------------------------
__device__ __forceinline__ float Lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float Hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ void Unpack8(const uint4& v, float (&f)[8]) {
  f[0] = Lo(v.x); f[1] = Hi(v.x); f[2] = Lo(v.y); f[3] = Hi(v.y);
  f[4] = Lo(v.z); f[5] = Hi(v.z); f[6] = Lo(v.w); f[7] = Hi(v.w);
}

__device__ __forceinline__ uint32_t Pack2(float lo, float hi) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint4 Pack8(const float (&f)[8]) {
  return make_uint4(Pack2(f[0], f[1]), Pack2(f[2], f[3]), Pack2(f[4], f[5]), Pack2(f[6], f[7]));
}

__device__ __forceinline__ float BfToFloat(__nv_bfloat16 v) { return __bfloat162float(v); }

// ---- activation functions, written like the FP32 kernels of torch ----------------------------------------------
__device__ __forceinline__ float Sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float Silu(float x) { return x / (1.0f + expf(-x)); }

// ---- reductions -----------------------------------------------------------------------------------------------------
// One stage of a butterfly reduce-scatter: v holds 2 * Step live values per lane, the lane keeps half of them (the half
// selected by its lane bit `Step`) summed with the partner's copy.
template <int Step>
__device__ __forceinline__ void ScatterStage(float* v, int lane) {
  const bool upper = (lane & Step) != 0;
#pragma unroll
  for (int j = 0; j < Step; ++j) {
    const float keep = upper ? v[j + Step] : v[j];
    const float send = upper ? v[j] : v[j + Step];
    v[j] = keep + __shfl_xor_sync(0xffffffffu, send, Step);
  }
}

// Sum over the 32 lanes of v[0..31]; lane l returns the sum of the values v[l] (31 shuffles instead of 5 * 32).
__device__ __forceinline__ float ReduceScatter32(float (&v)[32], int lane) {
  ScatterStage<16>(v, lane);
  ScatterStage<8>(v, lane);
  ScatterStage<4>(v, lane);
  ScatterStage<2>(v, lane);
  ScatterStage<1>(v, lane);
  return v[0];
}

// Block sum / max over kWarps warps; `scratch` holds kWarps floats and must not be in use by another reduction.
template <int kWarps>
__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  v = WarpSum(v);
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) total += scratch[i];
  __syncthreads();
  return total;
}

template <int kWarps>
__device__ __forceinline__ float BlockMax(float v, float* scratch) {
  v = WarpMax(v);
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float best = scratch[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) best = fmaxf(best, scratch[i]);
  __syncthreads();
  return best;
}

// Row-wise RMS norm of 2048 BF16 values spread over 256 threads (8 contiguous values each): returns the scale
// rsqrt(mean(x^2) + eps) of the row.
__device__ __forceinline__ float RowScale256(const float (&x)[8], float epsilon, float* scratch) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += x[i] * x[i];
  const float total = BlockSum<8>(sum, scratch);
  return rsqrtf(total / kHidden + epsilon);
}

// ---- cached loads of read-once weights / cross-CTA data ---------------------------------------------------------
__device__ __forceinline__ uint4 LoadStream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 LoadGlobal(const uint4* p) { return __ldcg(p); }

// Like LoadStream, but a plain (coherent) load: ptxas cannot move it across a __syncthreads(), which is how a batch of loads
// is pinned in front of the arithmetic that uses it.
__device__ __forceinline__ uint4 LoadPinned(const void* p) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// Scalar versions of LoadPinned for the small kernels (Attn, ReadUp): all loads are issued in front of the first barrier.
__device__ __forceinline__ unsigned short LoadU16Pinned(const void* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float LoadF32Pinned(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float Bf16Bits(unsigned short v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }

// ---- "the last CTA of a group finishes the work" -------------------------------------------------------------------
// Called by one thread after a __syncthreads() that follows the CTA's global writes: releases them and returns the number
// of CTAs that arrived before this one. The CTA that sees the group size - 1 calls AcquireAll() (one thread), then
// __syncthreads(), before it reads what the others wrote (with __ldcg, never through the L1).
__device__ __forceinline__ int ArriveRelease(int* counter) {
  int previous;
  asm volatile("fence.acq_rel.gpu;\n\tatom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(previous) : "l"(counter) : "memory");
  return previous;
}

__device__ __forceinline__ void AcquireAll() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

}  // namespace hop
}  // namespace dspine2
