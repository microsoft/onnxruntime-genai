// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The prologue of the DSpine2 drafter (the initial block states and the per-layer context injections) as four custom
// ops that sit between three GEMM nodes of the graph (regions/prologue.py). The reference chain is ~100 small kernels;
// the three GEMMs read the 160 MB of weights once:
//
//   Dspine2ProEmbedNorm  aux norms of the last accepted row, anchor embedding and its two norms   -> x_a, raw_e_a, e_n
//     GEMM  y_a  = x_a  @ w_a^T    [aux_down | ctx_proj]  (aux_down padded to K = 12288)           [2, 2560]
//   Dspine2ProMid        silu + aux_up GEMV + h_fused + the h norms (16 CTA cluster), the context
//                        projection residual and its norms                                          -> x_c, x_e
//     GEMM  y_c  = x_c  @ w_c^T    [mtp_eh ; si_down]                                              [2, 5120]
//   Dspine2ProPack       block-diagonal GEMM input of the context injection / tail up projection    -> x_de
//     GEMM  y_de = x_de @ w_de^T   [w_ctx_inject | si_up]  (rows 0-4: the 5 layers, 5-10: the tail) [11, 2048]
//   Dspine2ProFinish     anchor row, tail rows and the context deltas (one output per layer)        -> h, delta_0..4
//
// Every kernel rounds like ``Dspine2Onnx._prologue_reference`` (FP32 math, BF16 at the same points); only the order of
// the FP32 reductions differs. The weights are BF16; the GEMM inputs are BF16.
#include <cooperative_groups.h>

#include <cstdlib>

#include "common.h"

namespace dspine2 {
namespace {

namespace cg = cooperative_groups;

constexpr int kHidden = 2048;
constexpr int kThreads = 256;
constexpr int kVec = 8;  // BF16 of one 16 byte vector, kThreads * kVec == kHidden
constexpr int kAuxRows = 8;
constexpr int kTaps = 5;                              // aux feature taps
constexpr int kFeatureCols = kTaps * kHidden;         // 10240
constexpr int kHPrevCol = kFeatureCols + 2 * kHidden;  // 14336, h_prev of an aux row
constexpr int kTapsCols = (kTaps + 1) * kHidden;      // 12288, aux taps + h_prev: the reduction width of GEMM A
constexpr int kLatent = 512;                          // aux / tail latent width
constexpr int kYaCols = kLatent + kHidden;            // 2560, GEMM A: [aux_down | ctx_proj]
constexpr int kTailRows = 6;
constexpr int kMtpCols = 2 * kHidden;                 // 4096, GEMM C reduction width: [embedding | h] norms
constexpr int kSiLatent = kTailRows * kLatent;        // 3072
constexpr int kYcCols = kHidden + kSiLatent;          // 5120, GEMM C: [mtp_eh ; si_down]
constexpr int kDeCols = kTaps * kHidden + kSiLatent;  // 13312, GEMM DE reduction width: [w_ctx_inject | si_up]
constexpr int kDeRows = kTaps + kTailRows;            // 11

__device__ __forceinline__ void Unpack(const uint4& packed, float (&out)[kVec]) {
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < kVec / 2; ++i) {
    const float2 v = __bfloat1622float2(pairs[i]);
    out[2 * i] = v.x;
    out[2 * i + 1] = v.y;
  }
}

__device__ __forceinline__ uint4 Pack(const float (&in)[kVec]) {
  uint4 packed;
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < kVec / 2; ++i) pairs[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
  return packed;
}

__device__ __forceinline__ uint4 LoadVec(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void StoreVec(__nv_bfloat16* p, const uint4& v) { *reinterpret_cast<uint4*>(p) = v; }

__device__ __forceinline__ float SquareSum(const float (&x)[kVec]) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kVec; ++i) sum += x[i] * x[i];
  return sum;
}

// Sum over the 256 threads of the block, the same value in every thread. ``scratch`` holds 8 floats; a second call with
// the same scratch needs a __syncthreads() in between.
__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  v = WarpSum(v);
  if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) total += scratch[i];
  return total;
}

// bf16((x * scale) * weight): the rounding of ``dspine2_reference.rmsnorm``.
__device__ __forceinline__ uint4 ScaleVec(const float (&x)[kVec], float scale, const uint4& weight) {
  float w[kVec], out[kVec];
  Unpack(weight, w);
#pragma unroll
  for (int i = 0; i < kVec; ++i) out[i] = x[i] * scale * w[i];
  return Pack(out);
}

__device__ __forceinline__ float Silu(float x) { return x / (1.f + expf(-x)); }

// ---- Dspine2ProEmbedNorm ----------------------------------------------------------------------------------------
// 7 CTAs: 0-4 one aux tap each, 5 h_prev and the padding, 6 the anchor embedding.
__global__ void __launch_bounds__(kThreads)
    EmbedNormKernel(const __nv_bfloat16* __restrict__ aux, int aux_stride, const int64_t* __restrict__ num_rows,
                    const int64_t* __restrict__ anchor, const __nv_bfloat16* __restrict__ embed, int64_t vocab,
                    const __nv_bfloat16* __restrict__ aux_norm_w, const __nv_bfloat16* __restrict__ mtp_ew,
                    const __nv_bfloat16* __restrict__ si_ew, __nv_bfloat16* __restrict__ x_a,
                    __nv_bfloat16* __restrict__ raw_e_a, __nv_bfloat16* __restrict__ e_n, float eps) {
  __shared__ float scratch[kThreads / 32];
  const int block = blockIdx.x;
  const int col = threadIdx.x * kVec;
  if (block <= kTaps) {
    const int64_t last = min(max(num_rows[0] - 1, static_cast<int64_t>(0)), static_cast<int64_t>(kAuxRows - 1));
    const __nv_bfloat16* row = aux + last * aux_stride;
    if (block < kTaps) {
      const uint4 raw = LoadVec(row + block * kHidden + col);
      float x[kVec];
      Unpack(raw, x);
      const float total = BlockSum(SquareSum(x), scratch);
      const float scale = rsqrtf(total / kHidden + eps);
      StoreVec(x_a + block * kHidden + col, ScaleVec(x, scale, LoadVec(aux_norm_w + block * kHidden + col)));
      StoreVec(x_a + kTapsCols + block * kHidden + col, raw);  // taps6 of the context projection
    } else {
      StoreVec(x_a + kTapsCols + kFeatureCols + col, LoadVec(row + kHPrevCol + col));
      StoreVec(x_a + kFeatureCols + col, make_uint4(0u, 0u, 0u, 0u));  // K padding of the aux_down row
    }
  } else {
    const int64_t token = min(max(anchor[0], static_cast<int64_t>(0)), vocab - 1);
    const uint4 raw = LoadVec(embed + token * kHidden + col);
    StoreVec(raw_e_a + col, raw);
    float x[kVec];
    Unpack(raw, x);
    const float total = BlockSum(SquareSum(x), scratch);
    const float scale = rsqrtf(total / kHidden + eps);
    StoreVec(e_n + col, ScaleVec(x, scale, LoadVec(mtp_ew + col)));
    StoreVec(e_n + kHidden + col, ScaleVec(x, scale, LoadVec(si_ew + col)));
  }
}

// ---- Dspine2ProMid ----------------------------------------------------------------------------------------------
constexpr int kCluster = 16;                                 // CTAs of the h path: one cluster, no global atomics
constexpr int kOutPerCta = kHidden / kCluster;               // 128 outputs of aux_up per CTA
constexpr int kRowsPerWarp = kOutPerCta / (kThreads / 32);   // 16
constexpr int kLaneK = kLatent / 32;                         // 16 reduction elements per lane and row
constexpr int kMidBlocks = 2 * kCluster;                     // cluster 0: h path, cluster 1: the 5 context rows

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// Split cluster barrier: the arrive is a release, the wait an acquire, so a CTA can publish early and block late.
__device__ __forceinline__ void ClusterArrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void ClusterWait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
#endif

// Sums the 16 per-lane partial values over the warp with 15 instead of 80 shuffles: afterwards the lanes 2 k and
// 2 k + 1 both hold the sum of row k.
__device__ __forceinline__ float ReduceScatter16(const float (&v)[16], int lane) {
  float k8[8], k4[4], k2[2];
  bool upper = (lane & 16) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float send = upper ? v[i] : v[8 + i];
    const float keep = upper ? v[8 + i] : v[i];
    k8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
  upper = (lane & 8) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float send = upper ? k8[i] : k8[4 + i];
    const float keep = upper ? k8[4 + i] : k8[i];
    k4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  upper = (lane & 4) != 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float send = upper ? k4[i] : k4[2 + i];
    const float keep = upper ? k4[2 + i] : k4[i];
    k2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  upper = (lane & 2) != 0;
  const float send = upper ? k2[0] : k2[1];
  const float keep = upper ? k2[1] : k2[0];
  const float pair = keep + __shfl_xor_sync(0xffffffffu, send, 2);
  return pair + __shfl_xor_sync(0xffffffffu, pair, 1);
}

// The h path of the CTA `rank`: its slice of the embedding halves of x_c, and its 128 values of
// h_fused = bf16(h_prev + bf16(aux_up @ silu(aux_down output))) in h_values. Returns the sum of their squares.
__device__ __forceinline__ float MidHidden(int rank, const __nv_bfloat16* __restrict__ y_a, const __nv_bfloat16* __restrict__ x_a,
                                           const __nv_bfloat16* __restrict__ e_n, const __nv_bfloat16* __restrict__ aux_up,
                                           __nv_bfloat16* __restrict__ x_c, float* latent, float* h_values, float* warp_sum) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int out_base = rank * kOutPerCta;

  // x_c = [mtp_e | h_mtp ; si_e | h_si]: this CTA's slice of the embedding halves
  if (threadIdx.x >= 16 && threadIdx.x < 48) {
    const int row = (threadIdx.x - 16) >> 4;
    const int c = out_base + ((threadIdx.x - 16) & 15) * kVec;
    StoreVec(x_c + row * kMtpCols + c, LoadVec(e_n + row * kHidden + c));
  }

  // the weights of the GEMV are requested first: their latency overlaps the SiLU. A lane reads the 16 byte slices
  // k = 8 lane and k = 256 + 8 lane of the 512 reduction elements of each row (coalesced)
  const int warp_base = out_base + warp * kRowsPerWarp;
  uint4 w[kRowsPerWarp][2];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const __nv_bfloat16* src = aux_up + static_cast<size_t>(warp_base + r) * kLatent + lane * kVec;
    w[r][0] = LoadVec(src);
    w[r][1] = LoadVec(src + kLatent / 2);
  }

  // latent = silu(aux_down output) rounded to BF16
  for (int k = threadIdx.x; k < kLatent; k += kThreads) {
    const float pre = __bfloat162float(y_a[k]);
    latent[k] = RoundBf16(Silu(pre));
  }
  __syncthreads();

  // aux_up GEMV: a warp owns 16 outputs, the lanes split each row
  float a[kLaneK];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const float4* src = reinterpret_cast<const float4*>(latent + q * (kLatent / 2) + lane * kVec);
    const float4 t0 = src[0];
    const float4 t1 = src[1];
    a[q * kVec] = t0.x;
    a[q * kVec + 1] = t0.y;
    a[q * kVec + 2] = t0.z;
    a[q * kVec + 3] = t0.w;
    a[q * kVec + 4] = t1.x;
    a[q * kVec + 5] = t1.y;
    a[q * kVec + 6] = t1.z;
    a[q * kVec + 7] = t1.w;
  }
  float sums[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    float f0[kVec], f1[kVec];
    Unpack(w[r][0], f0);
    Unpack(w[r][1], f1);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) sum = fmaf(a[j], f0[j], sum);
#pragma unroll
    for (int j = 0; j < kVec; ++j) sum = fmaf(a[kVec + j], f1[j], sum);
    sums[r] = sum;
  }
  const float gemv = ReduceScatter16(sums, lane);  // output (lane / 2) of this warp, in both lanes of a pair
  const int row = lane >> 1;
  const float prev = __bfloat162float(x_a[kTapsCols + kFeatureCols + warp_base + row]);
  const float h = RoundBf16(prev + RoundBf16(gemv));  // h_fused = bf16(h_prev + bf16(aux_lat @ aux_up^T))
  if ((lane & 1) == 0) h_values[warp * kRowsPerWarp + row] = h;
  const float square = WarpSum((lane & 1) == 0 ? h * h : 0.f);
  if (lane == 0) warp_sum[warp] = square;
  __syncthreads();
  float cta_sum = 0.f;
#pragma unroll
  for (int i = 0; i < kThreads / 32; ++i) cta_sum += warp_sum[i];
  return cta_sum;
}

// context row i: raw_ctx = bf16(base_ctx + bf16(taps6^T @ probs[:, i])), then its norm
__device__ __forceinline__ void MidContext(int i, const __nv_bfloat16* __restrict__ y_a, const __nv_bfloat16* __restrict__ x_a,
                                           const __nv_bfloat16* __restrict__ probs, const __nv_bfloat16* __restrict__ ctx_norm_w,
                                           __nv_bfloat16* __restrict__ x_e, float eps, float* scratch) {
  const int col = threadIdx.x * kVec;
  float base[kVec];
  Unpack(LoadVec(y_a + kYaCols + kLatent + col), base);
  float res[kVec];
#pragma unroll
  for (int j = 0; j < kVec; ++j) res[j] = 0.f;
#pragma unroll
  for (int t = 0; t <= kTaps; ++t) {
    const float p = __bfloat162float(probs[t * kTaps + i]);
    float tap[kVec];
    Unpack(LoadVec(x_a + kTapsCols + t * kHidden + col), tap);
#pragma unroll
    for (int j = 0; j < kVec; ++j) res[j] = fmaf(tap[j], p, res[j]);
  }
  float raw[kVec];
#pragma unroll
  for (int j = 0; j < kVec; ++j) raw[j] = RoundBf16(base[j] + RoundBf16(res[j]));
  const float total = BlockSum(SquareSum(raw), scratch);
  const float scale = rsqrtf(total / kHidden + eps);
  StoreVec(x_e + i * kHidden + col, ScaleVec(raw, scale, LoadVec(ctx_norm_w + col)));
}

__global__ void __launch_bounds__(kThreads)
    MidKernel(const __nv_bfloat16* __restrict__ y_a, const __nv_bfloat16* __restrict__ x_a,
              const __nv_bfloat16* __restrict__ e_n, const __nv_bfloat16* __restrict__ aux_up,
              const __nv_bfloat16* __restrict__ mtp_hw, const __nv_bfloat16* __restrict__ si_hw,
              const __nv_bfloat16* __restrict__ probs, const __nv_bfloat16* __restrict__ ctx_norm_w,
              __nv_bfloat16* __restrict__ x_c, __nv_bfloat16* __restrict__ x_e, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  __shared__ __align__(16) float latent[kLatent];
  __shared__ __align__(16) float h_values[kOutPerCta];
  __shared__ float warp_sum[kThreads / 32];
  __shared__ float cta_sums[kCluster];  // the sums of squares of the CTAs of the cluster, pushed by the peers
  __shared__ float scratch[kThreads / 32];

  if (blockIdx.x < kCluster) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = static_cast<int>(cluster.block_rank());
    const int out_base = rank * kOutPerCta;
    ClusterArrive();  // this CTA is running: its shared memory may be written once every peer has arrived
    const float cta_sum = MidHidden(rank, y_a, x_a, e_n, aux_up, x_c, latent, h_values, warp_sum);

    // sum of squares of the whole h: every CTA pushes its partial sum into the slot [rank] of all the CTAs
    ClusterWait();
    if (threadIdx.x < kCluster) *cluster.map_shared_rank(&cta_sums[rank], threadIdx.x) = cta_sum;
    ClusterArrive();
    ClusterWait();
    float total = 0.f;
#pragma unroll
    for (int r = 0; r < kCluster; ++r) total += cta_sums[r];

    if (threadIdx.x < kOutPerCta / kVec) {
      const int c = out_base + threadIdx.x * kVec;
      float x[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) x[i] = h_values[threadIdx.x * kVec + i];
      const float scale = rsqrtf(total / kHidden + eps);
      StoreVec(x_c + kHidden + c, ScaleVec(x, scale, LoadVec(mtp_hw + c)));
      StoreVec(x_c + kMtpCols + kHidden + c, ScaleVec(x, scale, LoadVec(si_hw + c)));
    }
  } else if (blockIdx.x < kCluster + kTaps) {
    MidContext(blockIdx.x - kCluster, y_a, x_a, probs, ctx_norm_w, x_e, eps, scratch);
  }
#else
  __trap();  // clusters need sm_90
#endif
}

// The same without clusters, for GPUs below sm_90: MidPartsKernel leaves h_fused where x_c gets h_mtp, and one CTA turns it
// into the two norms.
__global__ void __launch_bounds__(kThreads)
    MidPartsKernel(const __nv_bfloat16* __restrict__ y_a, const __nv_bfloat16* __restrict__ x_a,
                   const __nv_bfloat16* __restrict__ e_n, const __nv_bfloat16* __restrict__ aux_up,
                   const __nv_bfloat16* __restrict__ probs, const __nv_bfloat16* __restrict__ ctx_norm_w,
                   __nv_bfloat16* __restrict__ x_c, __nv_bfloat16* __restrict__ x_e, float eps) {
  __shared__ __align__(16) float latent[kLatent];
  __shared__ __align__(16) float h_values[kOutPerCta];
  __shared__ float scratch[kThreads / 32];
  const int block = blockIdx.x;
  if (block < kCluster) {
    MidHidden(block, y_a, x_a, e_n, aux_up, x_c, latent, h_values, scratch);
    if (threadIdx.x < kOutPerCta / kVec) {
      float x[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) x[i] = h_values[threadIdx.x * kVec + i];
      StoreVec(x_c + kHidden + block * kOutPerCta + threadIdx.x * kVec, Pack(x));
    }
  } else {
    MidContext(block - kCluster, y_a, x_a, probs, ctx_norm_w, x_e, eps, scratch);
  }
}

__global__ void __launch_bounds__(kThreads)
    MidNormKernel(const __nv_bfloat16* __restrict__ mtp_hw, const __nv_bfloat16* __restrict__ si_hw, __nv_bfloat16* x_c, float eps) {
  __shared__ float scratch[kThreads / 32];
  const int col = threadIdx.x * kVec;
  float x[kVec];
  Unpack(*reinterpret_cast<const uint4*>(x_c + kHidden + col), x);
  const float total = BlockSum(SquareSum(x), scratch);
  const float scale = rsqrtf(total / kHidden + eps);
  StoreVec(x_c + kHidden + col, ScaleVec(x, scale, LoadVec(mtp_hw + col)));
  StoreVec(x_c + kMtpCols + kHidden + col, ScaleVec(x, scale, LoadVec(si_hw + col)));
}

// ---- Dspine2ProPack ---------------------------------------------------------------------------------------------
// x_de [11, 13312]: row i < 5 holds the normalised context row i in the columns [2048 i, 2048 (i + 1)), row 5 + g the
// SiLU of the tail latent g in the columns [10240 + 512 g, +512); everything else is zero (a block diagonal GEMM input).
constexpr int kPackVecPerRow = kDeCols / kVec;
constexpr int kPackBlocks = (kDeRows * kPackVecPerRow + kThreads - 1) / kThreads;

__global__ void __launch_bounds__(kThreads) PackKernel(const __nv_bfloat16* __restrict__ y_c,
                                                       const __nv_bfloat16* __restrict__ x_e,
                                                       __nv_bfloat16* __restrict__ x_de) {
  const int vec = blockIdx.x * kThreads + threadIdx.x;
  if (vec >= kDeRows * kPackVecPerRow) return;
  const int row = vec / kPackVecPerRow;
  const int col = (vec % kPackVecPerRow) * kVec;
  uint4 out = make_uint4(0u, 0u, 0u, 0u);
  if (row < kTaps) {
    const int offset = col - row * kHidden;
    if (offset >= 0 && offset < kHidden) out = LoadVec(x_e + row * kHidden + offset);
  } else {
    const int group = row - kTaps;
    const int offset = col - kTaps * kHidden - group * kLatent;
    if (offset >= 0 && offset < kLatent) {
      float pre[kVec];
      Unpack(LoadVec(y_c + kYcCols + kHidden + group * kLatent + offset), pre);
#pragma unroll
      for (int j = 0; j < kVec; ++j) pre[j] = Silu(pre[j]);
      out = Pack(pre);
    }
  }
  StoreVec(x_de + static_cast<size_t>(row) * kDeCols + col, out);
}

// ---- Dspine2ProFinish -------------------------------------------------------------------------------------------
// 12 CTAs: 0 the anchor row, 1-6 the tail rows, 7-11 the context deltas. The deltas are five separate outputs: ORT
// fuses the per-layer row indexing of a single [5, 1, 2048] output into one Split kernel only for single-output
// producers, otherwise it runs five Gather kernels.
constexpr int kFinishBlocks = 1 + kTailRows + kTaps;

struct DeltaRows {
  __nv_bfloat16* row[kTaps];
};

__global__ void __launch_bounds__(kThreads)
    FinishKernel(const __nv_bfloat16* __restrict__ y_c, const __nv_bfloat16* __restrict__ y_de,
                 const __nv_bfloat16* __restrict__ raw_e_a, const __nv_bfloat16* __restrict__ si_embed,
                 __nv_bfloat16* __restrict__ h, DeltaRows deltas) {
  __shared__ float scratch[kThreads / 32];
  const int block = blockIdx.x;
  const int col = threadIdx.x * kVec;
  if (block == 0) {
    float e[kVec], d[kVec], o[kVec];
    Unpack(LoadVec(raw_e_a + col), e);
    Unpack(LoadVec(y_c + col), d);  // mtp_delta
#pragma unroll
    for (int j = 0; j < kVec; ++j) o[j] = e[j] + d[j];
    StoreVec(h + col, Pack(o));
  } else if (block <= kTailRows) {
    const int s = block - 1;
    float e[kVec];
    Unpack(LoadVec(raw_e_a + col), e);
    const float mean = BlockSum(SquareSum(e), scratch) / kHidden;
    const float anchor_rms = sqrtf(fmaxf(mean, 1e-6f));
    float slot[kVec], delta[kVec], o[kVec];
    Unpack(LoadVec(si_embed + s * kHidden + col), slot);
    Unpack(LoadVec(y_de + (kTaps + s) * kHidden + col), delta);  // tail_delta
#pragma unroll
    for (int j = 0; j < kVec; ++j) o[j] = anchor_rms * (slot[j] + delta[j]);
    StoreVec(h + (1 + s) * kHidden + col, Pack(o));
  } else {
    const int i = block - 1 - kTailRows;
    StoreVec(deltas.row[i] + col, LoadVec(y_de + i * kHidden + col));
  }
}

// ---- ORT ops ----------------------------------------------------------------------------------------------------
void CheckShape(const char* op, const char* name, const std::vector<int64_t>& shape, std::vector<int64_t> expected) {
  if (shape != expected) throw std::invalid_argument(std::string(op) + ": unexpected shape of " + name);
}

struct ProEmbedNorm {
  ProEmbedNorm(const OrtApi*, const OrtKernelInfo* info) {
    epsilon_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon");
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& aux, const Ort::Custom::Tensor<int64_t>& num_rows,
               const Ort::Custom::Tensor<int64_t>& anchor, const Ort::Custom::Tensor<BF16>& embed,
               const Ort::Custom::Tensor<BF16>& aux_norm_w, const Ort::Custom::Tensor<BF16>& mtp_ew,
               const Ort::Custom::Tensor<BF16>& si_ew, Ort::Custom::Tensor<BF16>& x_a, Ort::Custom::Tensor<BF16>& raw_e_a,
               Ort::Custom::Tensor<BF16>& e_n) {
    const auto& aux_shape = aux.Shape();
    if (aux_shape.size() != 2 || aux_shape[0] != kAuxRows || aux_shape[1] < kHPrevCol + kHidden) {
      throw std::invalid_argument("Dspine2ProEmbedNorm: aux_hidden_states must be [8, >= 16384]");
    }
    const auto& embed_shape = embed.Shape();
    if (embed_shape.size() != 2 || embed_shape[1] != kHidden) {
      throw std::invalid_argument("Dspine2ProEmbedNorm: embed must be [vocab, 2048]");
    }
    CheckShape("Dspine2ProEmbedNorm", "aux_norm_w", aux_norm_w.Shape(), {kTaps, kHidden});
    __nv_bfloat16* x_a_out = Alloc(x_a, {2, kTapsCols});
    __nv_bfloat16* raw_out = Alloc(raw_e_a, {1, kHidden});
    __nv_bfloat16* e_out = Alloc(e_n, {2, kHidden});
    EmbedNormKernel<<<kTaps + 2, kThreads, 0, Stream(context)>>>(
        Ptr(aux), static_cast<int>(aux_shape[1]), num_rows.Data(), anchor.Data(), Ptr(embed), embed_shape[0],
        Ptr(aux_norm_w), Ptr(mtp_ew), Ptr(si_ew), x_a_out, raw_out, e_out, epsilon_);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }

  float epsilon_{};
};

struct ProMid {
  ProMid(const OrtApi*, const OrtKernelInfo* info) {
    epsilon_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon");
    int device = 0, major = 0;
    DSPINE2_CUDA_CHECK(cudaGetDevice(&device));
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    // DSPINE2_PRO_LEGACY_MID=1 selects the kernels without clusters on any device
    const char* legacy = std::getenv("DSPINE2_PRO_LEGACY_MID");
    use_cluster_ = major >= 9 && !(legacy != nullptr && legacy[0] == '1');
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y_a, const Ort::Custom::Tensor<BF16>& x_a,
               const Ort::Custom::Tensor<BF16>& e_n, const Ort::Custom::Tensor<BF16>& aux_up,
               const Ort::Custom::Tensor<BF16>& mtp_hw, const Ort::Custom::Tensor<BF16>& si_hw,
               const Ort::Custom::Tensor<BF16>& probs, const Ort::Custom::Tensor<BF16>& ctx_norm_w,
               Ort::Custom::Tensor<BF16>& x_c, Ort::Custom::Tensor<BF16>& x_e) {
    CheckShape("Dspine2ProMid", "y_a", y_a.Shape(), {2, kYaCols});
    CheckShape("Dspine2ProMid", "x_a", x_a.Shape(), {2, kTapsCols});
    CheckShape("Dspine2ProMid", "aux_up", aux_up.Shape(), {kHidden, kLatent});
    CheckShape("Dspine2ProMid", "probs", probs.Shape(), {kTaps + 1, kTaps});
    __nv_bfloat16* x_c_out = Alloc(x_c, {2, kMtpCols});
    __nv_bfloat16* x_e_out = Alloc(x_e, {kTaps, kHidden});

    if (!use_cluster_) {
      MidPartsKernel<<<kCluster + kTaps, kThreads, 0, Stream(context)>>>(Ptr(y_a), Ptr(x_a), Ptr(e_n), Ptr(aux_up), Ptr(probs),
                                                                         Ptr(ctx_norm_w), x_c_out, x_e_out, epsilon_);
      MidNormKernel<<<1, kThreads, 0, Stream(context)>>>(Ptr(mtp_hw), Ptr(si_hw), x_c_out, epsilon_);
      DSPINE2_CUDA_CHECK(cudaGetLastError());
      return;
    }

    // a cluster of 16 CTAs is above the portable limit of 8
    DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(MidKernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kMidBlocks);
    config.blockDim = dim3(kThreads);
    config.stream = Stream(context);
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = kCluster;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    config.attrs = &attribute;
    config.numAttrs = 1;
    DSPINE2_CUDA_CHECK(cudaLaunchKernelEx(&config, MidKernel, Ptr(y_a), Ptr(x_a), Ptr(e_n), Ptr(aux_up), Ptr(mtp_hw),
                                          Ptr(si_hw), Ptr(probs), Ptr(ctx_norm_w), x_c_out, x_e_out, epsilon_));
  }

  float epsilon_{};
  bool use_cluster_{};
};

struct ProPack {
  ProPack(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y_c, const Ort::Custom::Tensor<BF16>& x_e,
               Ort::Custom::Tensor<BF16>& x_de) {
    CheckShape("Dspine2ProPack", "y_c", y_c.Shape(), {2, kYcCols});
    CheckShape("Dspine2ProPack", "x_e", x_e.Shape(), {kTaps, kHidden});
    __nv_bfloat16* out = Alloc(x_de, {kDeRows, kDeCols});
    PackKernel<<<kPackBlocks, kThreads, 0, Stream(context)>>>(Ptr(y_c), Ptr(x_e), out);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

struct ProFinish {
  ProFinish(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y_c, const Ort::Custom::Tensor<BF16>& y_de,
               const Ort::Custom::Tensor<BF16>& raw_e_a, const Ort::Custom::Tensor<BF16>& si_embed,
               Ort::Custom::Tensor<BF16>& h, Ort::Custom::Tensor<BF16>& delta_0, Ort::Custom::Tensor<BF16>& delta_1,
               Ort::Custom::Tensor<BF16>& delta_2, Ort::Custom::Tensor<BF16>& delta_3, Ort::Custom::Tensor<BF16>& delta_4) {
    CheckShape("Dspine2ProFinish", "y_c", y_c.Shape(), {2, kYcCols});
    CheckShape("Dspine2ProFinish", "y_de", y_de.Shape(), {kDeRows, kHidden});
    CheckShape("Dspine2ProFinish", "si_embed", si_embed.Shape(), {kTailRows, kHidden});
    __nv_bfloat16* h_out = Alloc(h, {1 + kTailRows, kHidden});
    Ort::Custom::Tensor<BF16>* delta_tensors[kTaps] = {&delta_0, &delta_1, &delta_2, &delta_3, &delta_4};
    DeltaRows rows;
    for (int i = 0; i < kTaps; ++i) rows.row[i] = Alloc(*delta_tensors[i], {1, kHidden});
    FinishKernel<<<kFinishBlocks, kThreads, 0, Stream(context)>>>(Ptr(y_c), Ptr(y_de), Ptr(raw_e_a), Ptr(si_embed), h_out,
                                                                 rows);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<ProEmbedNorm>("Dspine2ProEmbedNorm", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<ProMid>("Dspine2ProMid", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<ProPack>("Dspine2ProPack", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<ProFinish>("Dspine2ProFinish", kProvider));

}  // namespace
}  // namespace dspine2
