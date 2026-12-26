// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2GdnCoreRo / Dspine2GdnCoreWy: the gated-delta-net reader of a drafter layer over the committed recurrent state
// of a target layer, everything between the projection GEMM and the output projection (region gdn).
//
// Input ``y`` [17, N] BF16 is ``F.linear(x, cat(w_q, w_z))`` (Ro, N = 6144) or ``F.linear(x, cat(w_q, w_kvzab))`` (Wy,
// N = 12352) of the rows x = [bf16(hn_conv + q_steer) (7); hn_conv (7); tap_rows (3)] made by Dspine2GdnPrep:
//
//   Ro  y[0:7, :2048] = q   y[14:17, :2048] = boundary q       y[7:14, 2048:6144] = z
//   Wy  y[0:7, :2048] = q   y[7:14, 2048:8192] = k | v         y[7:14, 8192:12288] = z   y[7:14, 12288:12352] = a | b
//       y[14:17, :8192] = boundary q | k | v
//
// per v-head h (k-head g = h / 2) with the state S = state[h] [V=128, K=128] FP32:
//
//   q, k, v   = silu(causal conv4 over [boundary (masked by valid); rows]),  q, k *= rsqrt(sum(x^2) + 1e-6)
//   Ro:  o_i = scale * q_i S^T
//   Wy:  decay = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), c = cumsum(decay), e = exp(c)
//        L_ij = beta_i exp(c_i - c_j) k_i.k_j (i > j), delta = (I + L)^-1 (beta * (v - e * k S^T)),
//        o_i = scale * e_i q_i S^T + sum_{j <= i} (scale q_i.k_j) exp(c_i - c_j) delta_j
//   out = rmsnorm(o, norm_w, eps) * sigmoid(z)  -> [7, 4096] BF16
//
// Two kernels with the same math:
//  * sm_90 (default) GdnCoreClusterKernel: a cluster of 4 CTAs per v-head (32 V rows = state rows each). The state slice
//    arrives by TMA bulk copies; q . S, k . S and the Gram matrix of the 14 q / k rows run on the tensor cores in 3xTF32
//    (fp32 accuracy); the sums of squares of the final rmsnorm are exchanged through st.async into the shared memory of
//    the peer CTAs.
//  * GdnCoreKernel (any device; DSPINE2_GDN_LEGACY_CORE=1 or sm < 90): one CTA per v-head, 128 "main" threads (thread = V
//    index) hold their state row in shared memory and form the dot products with the 7 q and 7 k rows; 64 "aux" threads
//    compute the 7x7 matrices of the head concurrently.
// The q / k normalisation is applied to the sums afterwards (rq_i * (q_i . S_v)), so the state loop does not wait for it.
#include <cstdlib>

#include "common.h"

namespace dspine2 {
namespace {

constexpr int kHeadDim = 128;
constexpr int kRows = 7;
constexpr int kKDim = 16 * kHeadDim;  // 2048 q (and k) channels
constexpr int kVDim = 32 * kHeadDim;  // 4096 v (and z) channels
constexpr int kVHeads = 32;
constexpr int kProjRows = 17;
constexpr int kLdyRo = kKDim + kVDim;                       // q | z
constexpr int kLdyWy = kKDim + kKDim + kVDim + kVDim + 64;  // q | k | v | z | a | b
constexpr int kStride = 132;                                // padded shared row stride (floats): conflict free float4
constexpr int kMainThreads = 128;
constexpr int kAuxThreads = 64;
constexpr int kThreads = kMainThreads + kAuxThreads;
constexpr int kStateChunks = kHeadDim * kHeadDim / 4;  // 16-byte chunks of one state head
constexpr float kScale = 0.08838834764831845f;           // 128 ** -0.5
constexpr float kNormEps = 1e-6f;

// shared memory layout (floats)
constexpr int kOffQ = kHeadDim * kStride;
constexpr int kOffK = kOffQ + kRows * kStride;
constexpr int kOffDots = kOffK + kRows * kStride;  // 64 raw dot products
constexpr int kOffVec = kOffDots + 64;              // decay[8] beta[8] cum[8] exp[8]
constexpr int kOffL = kOffVec + 32;                 // L[8][8], A[8][8]
constexpr int kOffA = kOffL + 64;
constexpr int kOffRed = kOffA + 64;                 // 4 warps x 8 partial sums
constexpr int kSmemFloats = kOffRed + 32;
constexpr size_t kSmemBytes = kSmemFloats * sizeof(float);

__device__ __forceinline__ void CpAsync16(void* shared_ptr, const void* global_ptr) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(global_ptr));
}

__device__ __forceinline__ void NamedBarrier(int id, int count) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count)); }

__device__ __forceinline__ float Silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float Sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// silu(causal conv4) of one channel: rows [history 0..2 (masked by valid), x 0..6] -> 7 outputs.
__device__ __forceinline__ void ConvChannel(const __nv_bfloat16* __restrict__ y, int ldy, int x_row, int channel,
                                            const __nv_bfloat16* __restrict__ conv_w, const bool (&history_valid)[3],
                                            float (&out)[kRows]) {
  float r[kRows + 3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const float boundary = __bfloat162float(y[(2 * kRows + t) * ldy + channel]);
    r[t] = history_valid[t] ? boundary : 0.f;
  }
#pragma unroll
  for (int s = 0; s < kRows; ++s) r[3 + s] = __bfloat162float(y[(x_row + s) * ldy + channel]);
  const uint2 raw = *reinterpret_cast<const uint2*>(conv_w + channel * 4);
  const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&raw);
  const float w0 = __bfloat162float(wp[0]), w1 = __bfloat162float(wp[1]), w2 = __bfloat162float(wp[2]),
              w3 = __bfloat162float(wp[3]);
#pragma unroll
  for (int s = 0; s < kRows; ++s) {
    float acc = r[s + 3] * w3;
    acc = fmaf(r[s + 2], w2, acc);
    acc = fmaf(r[s + 1], w1, acc);
    acc = fmaf(r[s], w0, acc);
    out[s] = Silu(acc);
  }
}

__device__ __forceinline__ float Dot128(const float* __restrict__ a, const float* __restrict__ b) {
  const float4* a4 = reinterpret_cast<const float4*>(a);
  const float4* b4 = reinterpret_cast<const float4*>(b);
  float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
#pragma unroll 8
  for (int i = 0; i < kHeadDim / 4; ++i) {
    const float4 u = a4[i], v = b4[i];
    x = fmaf(u.x, v.x, x);
    y = fmaf(u.y, v.y, y);
    z = fmaf(u.z, v.z, z);
    w = fmaf(u.w, v.w, w);
  }
  return (x + y) + (z + w);
}

template <bool kWy>
__global__ void __launch_bounds__(kThreads)
    GdnCoreKernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ valid, const float* __restrict__ state,
                  const __nv_bfloat16* __restrict__ conv_w, const __nv_bfloat16* __restrict__ norm_w,
                  const float* __restrict__ a_log, const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ out,
                  float eps) {
  constexpr int ldy = kWy ? kLdyWy : kLdyRo;
  constexpr int z_col = kWy ? 2 * kKDim + kVDim : kKDim;
  extern __shared__ __align__(16) float smem[];
  float* tile = smem;  // state [128 v][kStride k]
  float* qs = smem + kOffQ;
  float* ks = smem + kOffK;
  float* dots = smem + kOffDots;
  float* decay_s = smem + kOffVec;
  float* beta_s = decay_s + 8;
  float* cum_s = beta_s + 8;
  float* exp_s = cum_s + 8;
  float* lower = smem + kOffL;
  float* attn = smem + kOffA;
  float* red = smem + kOffRed;

  const int head = blockIdx.x;
  const int khead = head >> 1;
  const int tid = threadIdx.x;

  // the state of this head: HBM / L2 -> shared memory, overlapped with the prologue
  const float* state_head = state + static_cast<size_t>(head) * kHeadDim * kHeadDim;
  for (int c = tid; c < kStateChunks; c += kThreads) {
    CpAsync16(tile + (c >> 5) * kStride + (c & 31) * 4, state_head + c * 4);
  }
  asm volatile("cp.async.commit_group;\n" ::);

  bool history_valid[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) history_valid[t] = valid[t] != 0;

  float vv[kRows];  // conv output of v (Wy): this thread's V channel
  float zz[kRows];
  float norm_scale = 0.f;
  if (tid < kMainThreads) {
    float qc[kRows];
    ConvChannel(y, ldy, 0, khead * kHeadDim + tid, conv_w, history_valid, qc);
#pragma unroll
    for (int s = 0; s < kRows; ++s) qs[s * kStride + tid] = qc[s];
    if constexpr (kWy) {
      float kc[kRows];
      ConvChannel(y, ldy, kRows, kKDim + khead * kHeadDim + tid, conv_w, history_valid, kc);
#pragma unroll
      for (int s = 0; s < kRows; ++s) ks[s * kStride + tid] = kc[s];
      ConvChannel(y, ldy, kRows, 2 * kKDim + head * kHeadDim + tid, conv_w, history_valid, vv);
    }
#pragma unroll
    for (int s = 0; s < kRows; ++s) zz[s] = __bfloat162float(y[(kRows + s) * ldy + z_col + head * kHeadDim + tid]);
    norm_scale = __bfloat162float(norm_w[tid]);
  } else if constexpr (kWy) {
    // decay / beta of the 7 rows, then their cumulative sums
    const int p = tid - kMainThreads;
    if (p < kRows) {
      const float a = __bfloat162float(y[(kRows + p) * ldy + 2 * kKDim + 2 * kVDim + head]);
      const float b = __bfloat162float(y[(kRows + p) * ldy + 2 * kKDim + 2 * kVDim + kVHeads + head]);
      const float x = a + dt_bias[head];
      const float softplus = x > 20.f ? x : log1pf(__expf(x));
      decay_s[p] = -__expf(a_log[head]) * softplus;
      beta_s[p] = Sigmoid(b);
    }
    NamedBarrier(2, kAuxThreads);
    if (p < kRows) {
      float c = 0.f;
      for (int j = 0; j <= p; ++j) c += decay_s[j];
      cum_s[p] = c;
      exp_s[p] = __expf(c);
    }
  }

  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();  // state tile, q / k rows, decay / cumsum visible

  float acc_q[kRows], acc_k[kRows];
#pragma unroll
  for (int s = 0; s < kRows; ++s) acc_q[s] = acc_k[s] = 0.f;

  if (tid < kMainThreads) {
    const float4* row = reinterpret_cast<const float4*>(tile + tid * kStride);
#pragma unroll 2
    for (int kk = 0; kk < kHeadDim / 4; ++kk) {
      const float4 sv = row[kk];
#pragma unroll
      for (int s = 0; s < kRows; ++s) {
        const float4 q4 = reinterpret_cast<const float4*>(qs + s * kStride)[kk];
        acc_q[s] = fmaf(q4.x, sv.x, acc_q[s]);
        acc_q[s] = fmaf(q4.y, sv.y, acc_q[s]);
        acc_q[s] = fmaf(q4.z, sv.z, acc_q[s]);
        acc_q[s] = fmaf(q4.w, sv.w, acc_q[s]);
      }
      if constexpr (kWy) {
#pragma unroll
        for (int s = 0; s < kRows; ++s) {
          const float4 k4 = reinterpret_cast<const float4*>(ks + s * kStride)[kk];
          acc_k[s] = fmaf(k4.x, sv.x, acc_k[s]);
          acc_k[s] = fmaf(k4.y, sv.y, acc_k[s]);
          acc_k[s] = fmaf(k4.z, sv.z, acc_k[s]);
          acc_k[s] = fmaf(k4.w, sv.w, acc_k[s]);
        }
      }
    }
  } else {
    // aux threads: raw dot products of the q / k rows (sums of squares included), then the 7x7 matrices
    const int p = tid - kMainThreads;
    if (kWy ? p < 63 : p < kRows) {
      const float *a, *b;
      if (p < kRows) {
        a = b = qs + p * kStride;
      } else if (p < 2 * kRows) {
        a = b = ks + (p - kRows) * kStride;
      } else if (p < 2 * kRows + 21) {  // k_i . k_j, i > j
        int i = 1, idx = p - 2 * kRows;
        while (idx >= i) idx -= i++;
        a = ks + i * kStride;
        b = ks + idx * kStride;
      } else {  // q_i . k_j, j <= i
        int i = 0, idx = p - (2 * kRows + 21);
        while (idx > i) idx -= ++i;
        a = qs + i * kStride;
        b = ks + idx * kStride;
      }
      dots[p] = Dot128(a, b);
    }
    NamedBarrier(2, kAuxThreads);
    if constexpr (kWy) {
      if (p < 49) {
        int i, j;
        bool is_lower = p < 21;
        if (is_lower) {
          i = 1;
          int idx = p;
          while (idx >= i) idx -= i++;
          j = idx;
        } else {
          i = 0;
          int idx = p - 21;
          while (idx > i) idx -= ++i;
          j = idx;
        }
        const float rk_j = rsqrtf(dots[kRows + j] + kNormEps);
        const float pd = i == j ? 1.f : __expf(cum_s[i] - cum_s[j]);
        if (is_lower) {
          const float rk_i = rsqrtf(dots[kRows + i] + kNormEps);
          lower[i * 8 + j] = dots[2 * kRows + p] * rk_i * rk_j * beta_s[i] * pd;
        } else {
          const float rq_i = rsqrtf(dots[i] + kNormEps);
          attn[i * 8 + j] = dots[2 * kRows + 21 + (p - 21)] * (rq_i * kScale) * rk_j * pd;
        }
      }
    }
  }
  __syncthreads();  // dots / L / A done, state loop done

  if (tid >= kMainThreads) return;

  float o[kRows];
  if constexpr (kWy) {
    float rhs[kRows], delta[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const float rk_i = rsqrtf(dots[kRows + i] + kNormEps);
      rhs[i] = (vv[i] - (acc_k[i] * rk_i) * exp_s[i]) * beta_s[i];
    }
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      float d = rhs[i];
#pragma unroll
      for (int j = 0; j < i; ++j) d -= lower[i * 8 + j] * delta[j];
      delta[i] = d;
    }
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      float intra = 0.f;
#pragma unroll
      for (int j = 0; j <= i; ++j) intra = fmaf(attn[i * 8 + j], delta[j], intra);
      const float rq_i = rsqrtf(dots[i] + kNormEps);
      o[i] = (acc_q[i] * (rq_i * kScale)) * exp_s[i] + intra;
    }
  } else {
#pragma unroll
    for (int i = 0; i < kRows; ++i) o[i] = acc_q[i] * (rsqrtf(dots[i] + kNormEps) * kScale);
  }

  // rmsnorm over the 128 V channels of the head, per row
  float sq[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) sq[i] = WarpSum(o[i] * o[i]);
  const int warp = tid >> 5;
  if ((tid & 31) == 0) {
#pragma unroll
    for (int i = 0; i < kRows; ++i) red[warp * 8 + i] = sq[i];
  }
  NamedBarrier(1, kMainThreads);
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    const float total = (red[i] + red[8 + i]) + (red[16 + i] + red[24 + i]);
    const float inv = rsqrtf(total * (1.f / kHeadDim) + eps);
    out[i * kVDim + head * kHeadDim + tid] = __float2bfloat16_rn(o[i] * inv * norm_scale * Sigmoid(zz[i]));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Cluster variant (sm_90): the v-head is split over a cluster of kCluster CTAs (32 V rows = state rows each). The state
// slice arrives by TMA bulk copies; everything that is a dot product over the 128 keys (q . S, k . S and the 14 x 14
// Gram matrix of the q / k rows) runs on the tensor cores as 3xTF32 (fp32 accuracy) with fragments read straight from
// shared memory. The only cross-CTA exchange is the 7 sums of squares of the final rmsnorm (st.async into the
// distributed shared memory of the peers, completed on an mbarrier). Without kBulk the slice arrives by 16-byte copies: on
// consumer GPUs the driver reserves gigabytes (3.4 GB on an RTX 5090) when a kernel first uses the bulk copy engine.
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kCluster = 4;               // CTAs per v-head
constexpr int kVR = kHeadDim / kCluster;  // V rows (state rows) per CTA
constexpr int kCThreads = 256;
constexpr int kCStride = 144;  // padded row stride (floats) of the q / k rows: conflict free 16-byte fragments
constexpr int kDsmStride = 24;
constexpr int kGroupRows = 4;                                // state rows per bulk copy (contiguous in global memory)
constexpr int kGroups = kVR / kGroupRows;
constexpr int kGroupStride = kGroupRows * kHeadDim + 16;     // floats; the 16-float pad staggers the banks of the groups
constexpr unsigned kStateBytes = kVR * kHeadDim * sizeof(float);
constexpr unsigned kRecvBytes = kRows * kCluster * sizeof(float);

struct ClusterSmem {
  alignas(128) float tile[kGroups * kGroupStride];  // state rows, 4 per group
  alignas(16) float xs[16 * kCStride];              // operand rows: 0..6 q, 8..14 k, 7 and 15 zero
  alignas(16) float dsm[kVR * kDsmStride];          // [v][row]: q . S (0..6), k . S (8..14)
  alignas(16) float gram[16 * kDsmStride];          // [row][row] raw dot products of the q / k rows
  float vv[kRows * kVR];                            // conv output of v (Wy), [row][v]
  float zz[kRows * kVR];
  float nw[kVR];
  float beta[8], cum[8], expc[8];
  float lower[64], attn[64];
  float rq[8], rk[8];
  float recv[kRows * kCluster];  // sums of squares of the 4 CTAs, [row][rank]
  alignas(8) unsigned long long mbar_state;
  alignas(8) unsigned long long mbar_recv;
};

__device__ __forceinline__ unsigned SharedAddr(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ float FastRcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float SiluFast(float x) { return x * FastRcp(1.f + __expf(-x)); }
__device__ __forceinline__ float SigmoidFast(float x) { return FastRcp(1.f + __expf(-x)); }

__device__ __forceinline__ void MbarrierInit(unsigned bar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void FenceMbarrierInit() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void MbarrierExpectTx(unsigned bar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void MbarrierWait(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
// same with acquire semantics at cluster scope (the phase is completed by st.async of the peer CTAs)
__device__ __forceinline__ void MbarrierWaitCluster(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void BulkCopy(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}

__device__ __forceinline__ unsigned ClusterRank() {
  unsigned rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
  return rank;
}
__device__ __forceinline__ void ClusterArriveRelaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void ClusterWait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }

// address (shared::cluster window) of a shared variable of this CTA in the CTA ``rank`` of the cluster
__device__ __forceinline__ unsigned PeerAddr(const void* local, unsigned rank) {
  unsigned remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(SharedAddr(local)), "r"(rank));
  return remote;
}
// asynchronous store of 4 bytes into a peer CTA, signalled on the peer's mbarrier (complete_tx of 4 bytes)
__device__ __forceinline__ void StAsync(unsigned peer_addr, float value, unsigned peer_bar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(peer_addr),
               "r"(__float_as_uint(value)), "r"(peer_bar)
               : "memory");
}
__device__ __forceinline__ void NamedBarrierArrive(int id, int count) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}

// x = hi + lo: hi keeps the 10 mantissa bits of a tf32 and lo = x - hi is exact (the tensor cores ignore the 13 low
// bits of an operand), so 3xTF32 gives ~fp32 accuracy without any slow conversion instruction
__device__ __forceinline__ void SplitTf32(float x, unsigned& hi, unsigned& lo) {
  hi = __float_as_uint(x) & 0xffffe000u;
  lo = __float_as_uint(x - __uint_as_float(hi));
}

__device__ __forceinline__ void MmaTf32(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// d += A B over one k8 step in 3xTF32; the fragment values are the fp32 elements of A (16x8, row) and B (8x8, col)
__device__ __forceinline__ void Mma3(float (&d)[4], float a0, float a1, float a2, float a3, float b0, float b1) {
  unsigned ah[4], al[4], bh[2], bl[2];
  SplitTf32(a0, ah[0], al[0]);
  SplitTf32(a1, ah[1], al[1]);
  SplitTf32(a2, ah[2], al[2]);
  SplitTf32(a3, ah[3], al[3]);
  SplitTf32(b0, bh[0], bl[0]);
  SplitTf32(b1, bh[1], bl[1]);
  MmaTf32(d, al, bh);
  MmaTf32(d, ah, bl);
  MmaTf32(d, ah, bh);
}

// silu(causal conv4) of two adjacent channels (even ``channel``): rows [history 0..2 (masked by valid), x 0..6]
__device__ __forceinline__ void ConvPair(const __nv_bfloat16* __restrict__ y, int ldy, int x_row, int channel,
                                         const __nv_bfloat16* __restrict__ conv_w, const bool (&history_valid)[3],
                                         float (&out0)[kRows], float (&out1)[kRows]) {
  float r0[kRows + 3], r1[kRows + 3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const float2 boundary =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(y + (2 * kRows + t) * ldy + channel));
    r0[t] = history_valid[t] ? boundary.x : 0.f;
    r1[t] = history_valid[t] ? boundary.y : 0.f;
  }
#pragma unroll
  for (int s = 0; s < kRows; ++s) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(y + (x_row + s) * ldy + channel));
    r0[3 + s] = v.x;
    r1[3 + s] = v.y;
  }
  const uint4 raw = *reinterpret_cast<const uint4*>(conv_w + channel * 4);
  const float2 wa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 wa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const float2 wb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
  const float2 wb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
#pragma unroll
  for (int s = 0; s < kRows; ++s) {
    float acc = r0[s + 3] * wa23.y;
    acc = fmaf(r0[s + 2], wa23.x, acc);
    acc = fmaf(r0[s + 1], wa01.y, acc);
    acc = fmaf(r0[s], wa01.x, acc);
    out0[s] = SiluFast(acc);
    float acc1 = r1[s + 3] * wb23.y;
    acc1 = fmaf(r1[s + 2], wb23.x, acc1);
    acc1 = fmaf(r1[s + 1], wb01.y, acc1);
    acc1 = fmaf(r1[s], wb01.x, acc1);
    out1[s] = SiluFast(acc1);
  }
}

// D (16 x 8) = A (16 x 128) B^T (B: 8 rows of 128) in 3xTF32. a_row0 / a_row1 point at the keys 4 t.. of the A rows g and
// g + 8 (g = lane / 4, t = lane % 4), b_row at those of the B row g. K is permuted identically for both operands
// (column t <-> 4t + 2s, t + 4 <-> 4t + 2s + 1 of every 16 keys) so that one float4 per operand serves two k8 steps.
__device__ __forceinline__ void MmaRows128(const float* a_row0, const float* a_row1, const float* b_row, float (&d)[4]) {
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int u = 0; u < kHeadDim / 16; ++u) {
    const float4 a0 = *reinterpret_cast<const float4*>(a_row0 + 16 * u);
    const float4 a1 = *reinterpret_cast<const float4*>(a_row1 + 16 * u);
    const float4 b = *reinterpret_cast<const float4*>(b_row + 16 * u);
    Mma3(acc[(u & 1) * 2], a0.x, a1.x, a0.y, a1.y, b.x, b.y);
    Mma3(acc[(u & 1) * 2 + 1], a0.z, a1.z, a0.w, a1.w, b.z, b.w);
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) d[e] = (acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e]);
}

template <bool kWy, bool kBulk>
__global__ void __launch_bounds__(kCThreads, 1)
    GdnCoreClusterKernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ valid,
                         const float* __restrict__ state, const __nv_bfloat16* __restrict__ conv_w,
                         const __nv_bfloat16* __restrict__ norm_w, const float* __restrict__ a_log,
                         const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ out, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int ldy = kWy ? kLdyWy : kLdyRo;
  constexpr int z_col = kWy ? 2 * kKDim + kVDim : kKDim;
  __shared__ ClusterSmem sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const unsigned rank = ClusterRank();
  const int head = blockIdx.x / kCluster;
  const int khead = head >> 1;
  const int v0 = static_cast<int>(rank) * kVR;
  const unsigned bar_state = SharedAddr(&sm.mbar_state);
  const unsigned bar_recv = SharedAddr(&sm.mbar_recv);

  if (warp == 7) {
    // mbarriers (state slice, exchange of the sums of squares), then the state slice of this CTA: kGroups bulk copies
    // of 4 rows (2 KB) each, one per lane
    if (lane == 0) {
      if constexpr (kBulk) MbarrierInit(bar_state, 1);
      MbarrierInit(bar_recv, 1);
      FenceMbarrierInit();
      if constexpr (kBulk) MbarrierExpectTx(bar_state, kStateBytes);
      MbarrierExpectTx(bar_recv, kRecvBytes);
    }
    __syncwarp();
    ClusterArriveRelaxed();  // the peers' shared memory (mbarrier, recv) is only touched after the matching wait
    const float* slice = state + (static_cast<size_t>(head) * kHeadDim + v0) * kHeadDim;
    constexpr int kGroupFloats = kGroupRows * kHeadDim;
    if constexpr (kBulk) {
      if (lane < kGroups) {
        BulkCopy(SharedAddr(sm.tile + lane * kGroupStride), slice + lane * kGroupFloats, kGroupFloats * sizeof(float), bar_state);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kGroups * kGroupFloats / (4 * 32); ++i) {
        const int column = (4 * (32 * i + lane)) % kGroupFloats, group = (32 * i + lane) / (kGroupFloats / 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(SharedAddr(sm.tile + group * kGroupStride + column)),
                     "l"(slice + group * kGroupFloats + column) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
    ClusterArriveRelaxed();
  }

  bool history_valid[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) history_valid[t] = valid[t] != 0;

  // prologue: every warp issues its global loads at once, then converts (one memory round trip in total)
  if (warp < 2) {  // q channels of the k-head, two per thread
    float c0[kRows], c1[kRows];
    ConvPair(y, ldy, 0, khead * kHeadDim + 2 * tid, conv_w, history_valid, c0, c1);
#pragma unroll
    for (int s = 0; s < kRows; ++s) {
      *reinterpret_cast<float2*>(sm.xs + s * kCStride + 2 * tid) = make_float2(c0[s], c1[s]);
    }
  } else if (warp < 4) {
    if constexpr (kWy) {  // k channels
      const int c = 2 * (tid - 64);
      float c0[kRows], c1[kRows];
      ConvPair(y, ldy, kRows, kKDim + khead * kHeadDim + c, conv_w, history_valid, c0, c1);
#pragma unroll
      for (int s = 0; s < kRows; ++s) {
        *reinterpret_cast<float2*>(sm.xs + (8 + s) * kCStride + c) = make_float2(c0[s], c1[s]);
      }
    }
  } else if (warp == 4) {
    if constexpr (kWy) {  // v channels of this CTA
      if (lane < kVR / 2) {
        float c0[kRows], c1[kRows];
        ConvPair(y, ldy, kRows, 2 * kKDim + head * kHeadDim + v0 + 2 * lane, conv_w, history_valid, c0, c1);
#pragma unroll
        for (int s = 0; s < kRows; ++s) *reinterpret_cast<float2*>(sm.vv + s * kVR + 2 * lane) = make_float2(c0[s], c1[s]);
      }
    }
  } else if (warp == 5) {  // z and the norm weight of this CTA's V channels
    if (lane < kVR / 2) {
      float2 z[kRows];
#pragma unroll
      for (int s = 0; s < kRows; ++s) {
        z[s] = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(y + (kRows + s) * ldy + z_col + head * kHeadDim + v0 + 2 * lane));
      }
      const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + v0 + 2 * lane));
#pragma unroll
      for (int s = 0; s < kRows; ++s) *reinterpret_cast<float2*>(sm.zz + s * kVR + 2 * lane) = z[s];
      *reinterpret_cast<float2*>(sm.nw + 2 * lane) = w;
    }
  } else if (warp == 6) {
    if constexpr (kWy) {  // decay / beta of the 7 rows and their cumulative sums (sequential, as torch.cumsum)
      float decay = 0.f, beta = 0.f;
      if (lane < kRows) {
        const float a = __bfloat162float(y[(kRows + lane) * ldy + 2 * kKDim + 2 * kVDim + head]);
        const float b = __bfloat162float(y[(kRows + lane) * ldy + 2 * kKDim + 2 * kVDim + kVHeads + head]);
        const float x = a + dt_bias[head];
        const float softplus = x > 20.f ? x : log1pf(__expf(x));
        decay = -__expf(a_log[head]) * softplus;
        beta = SigmoidFast(b);
      }
      float c = 0.f;
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        const float d = __shfl_sync(0xffffffffu, decay, j);
        if (j <= lane) c += d;
      }
      if (lane < kRows) {
        sm.beta[lane] = beta;
        sm.cum[lane] = c;
        sm.expc[lane] = __expf(c);
      }
    }
  } else {  // zero operand rows 7 and 15 (padding of the tensor core tiles)
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(sm.xs + 7 * kCStride + 4 * lane) = zero;
    *reinterpret_cast<float4*>(sm.xs + 15 * kCStride + 4 * lane) = zero;
    if constexpr (!kBulk) asm volatile("cp.async.wait_group 0;" ::: "memory");  // the state slice
  }
  __syncthreads();  // q / k rows, v, z, decay ready

  if (warp < 4) {
    // q . S and k . S on the tensor cores: warp = tile of 16 state rows x 8 operand rows, all of K in 3xTF32. MMA row g
    // of half j (tile mt: j = 2 mt, 2 mt + 1) is the state row 4 g + ((g + j) & 3): one group per g and a rotated row per
    // half keep both the fragment loads and the result stores free of bank conflicts.
    if (kWy || warp < 2) {
      const int mt = warp & 1;
      const int nt = warp >> 1;
      const int g = lane >> 2;
      const int t = lane & 3;
      const int r0 = (g + 2 * mt) & 3;
      const int r1 = (g + 2 * mt + 1) & 3;
      const float* a_row0 = sm.tile + g * kGroupStride + r0 * kHeadDim + 4 * t;
      const float* a_row1 = sm.tile + g * kGroupStride + r1 * kHeadDim + 4 * t;
      if constexpr (kBulk) MbarrierWait(bar_state, 0);  // the state slice has arrived
      float d[4];
      MmaRows128(a_row0, a_row1, sm.xs + (8 * nt + g) * kCStride + 4 * t, d);
      *reinterpret_cast<float2*>(sm.dsm + (4 * g + r0) * kDsmStride + 8 * nt + 2 * t) = make_float2(d[0], d[1]);
      *reinterpret_cast<float2*>(sm.dsm + (4 * g + r1) * kDsmStride + 8 * nt + 2 * t) = make_float2(d[2], d[3]);
    }
  } else if (warp < 6) {
    // 16 x 16 Gram matrix of the q / k rows (all raw dot products of the head), one n8 tile per warp (Ro: q tile only)
    if (kWy || warp == 4) {
      const int nt = warp - 4;
      const int g = lane >> 2;
      const int t = lane & 3;
      float d[4];
      MmaRows128(sm.xs + g * kCStride + 4 * t, sm.xs + (g + 8) * kCStride + 4 * t,
                 sm.xs + (8 * nt + g) * kCStride + 4 * t, d);
      *reinterpret_cast<float2*>(sm.gram + g * kDsmStride + 8 * nt + 2 * t) = make_float2(d[0], d[1]);
      *reinterpret_cast<float2*>(sm.gram + (g + 8) * kDsmStride + 8 * nt + 2 * t) = make_float2(d[2], d[3]);
    }
    NamedBarrierArrive(1, kCThreads / 2);
  } else {
    // the 7x7 matrices and the q / k scales from the Gram matrix, one element per thread
    NamedBarrier(1, kCThreads / 2);
    const int ap = tid - 6 * 32;
    const int i = ap >> 3;
    const int j = ap & 7;
    if constexpr (kWy) {
      if (i < kRows && j <= i) {
        const float rk_j = rsqrtf(sm.gram[(8 + j) * kDsmStride + 8 + j] + kNormEps);
        const float pd = i == j ? 1.f : __expf(sm.cum[i] - sm.cum[j]);
        if (j < i) {
          const float rk_i = rsqrtf(sm.gram[(8 + i) * kDsmStride + 8 + i] + kNormEps);
          sm.lower[i * 8 + j] = sm.gram[(8 + i) * kDsmStride + 8 + j] * rk_i * rk_j * sm.beta[i] * pd;
        }
        const float rq_i = rsqrtf(sm.gram[i * kDsmStride + i] + kNormEps);
        sm.attn[i * 8 + j] = sm.gram[i * kDsmStride + 8 + j] * (rq_i * kScale) * rk_j * pd;
      } else if (i == kRows && j < kRows) {
        sm.rq[j] = rsqrtf(sm.gram[j * kDsmStride + j] + kNormEps);
        sm.rk[j] = rsqrtf(sm.gram[(8 + j) * kDsmStride + 8 + j] + kNormEps);
      }
    } else {
      if (ap < kRows) sm.rq[ap] = rsqrtf(sm.gram[ap * kDsmStride + ap] + kNormEps);
    }
  }
  __syncthreads();  // tensor core results, L / A done
  ClusterWait();    // all CTAs of the cluster are running

  float o[kRows];
  if (warp == 0) {  // lane = V row of this CTA
    const float4* d4 = reinterpret_cast<const float4*>(sm.dsm + lane * kDsmStride);
    const float4 q0 = d4[0], q1 = d4[1];
    const float acc_q[kRows] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z};
    if constexpr (kWy) {
      const float4 k0 = d4[2], k1 = d4[3];
      const float acc_k[kRows] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z};
      float rhs[kRows], delta[kRows];
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        rhs[i] = (sm.vv[i * kVR + lane] - (acc_k[i] * sm.rk[i]) * sm.expc[i]) * sm.beta[i];
      }
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float d = rhs[i];
#pragma unroll
        for (int j = 0; j < i; ++j) d -= sm.lower[i * 8 + j] * delta[j];
        delta[i] = d;
      }
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float intra = 0.f;
#pragma unroll
        for (int j = 0; j <= i; ++j) intra = fmaf(sm.attn[i * 8 + j], delta[j], intra);
        o[i] = (acc_q[i] * (sm.rq[i] * kScale)) * sm.expc[i] + intra;
      }
    } else {
#pragma unroll
      for (int i = 0; i < kRows; ++i) o[i] = acc_q[i] * (sm.rq[i] * kScale);
    }
    float sq[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i) sq[i] = WarpSum(o[i] * o[i]);
    if (lane < kRows * kCluster) {  // push the partial sums of the rows to all CTAs of the cluster
      const int row = lane >> 2;
      const unsigned dest = lane & 3;
      float s = sq[0];
#pragma unroll
      for (int i = 1; i < kRows; ++i) s = row == i ? sq[i] : s;
      StAsync(PeerAddr(sm.recv + row * kCluster + rank, dest), s, PeerAddr(&sm.mbar_recv, dest));
    }
    MbarrierWaitCluster(bar_recv, 0);  // the sums of all CTAs of the cluster have arrived
    const float norm_scale = sm.nw[lane];
#pragma unroll
    for (int i = 0; i < kRows; ++i) {
      const float* r = sm.recv + i * kCluster;
      const float total = (r[0] + r[1]) + (r[2] + r[3]);
      const float inv = rsqrtf(total * (1.f / kHeadDim) + eps);
      out[i * kVDim + head * kHeadDim + v0 + lane] =
          __float2bfloat16_rn(o[i] * inv * norm_scale * SigmoidFast(sm.zz[i * kVR + lane]));
    }
  }
#endif
}

template <bool kWy>
struct GdnCore {
  GdnCore(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    eps_ = kernel_info.GetAttribute<float>("eps");
    int device = 0, major = 0;
    DSPINE2_CUDA_CHECK(cudaGetDevice(&device));
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    // clusters of CTAs need sm_90; DSPINE2_GDN_LEGACY_CORE=1 selects the one-CTA-per-head kernel on any device
    const char* legacy = std::getenv("DSPINE2_GDN_LEGACY_CORE");
    use_cluster_ = major >= 9 && !(legacy != nullptr && legacy[0] == '1');
    use_bulk_copies_ = major == 9;
    if (!use_cluster_) {
      DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(GdnCoreKernel<kWy>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(kSmemBytes)));
    }
  }

  void Launch(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y, const Ort::Custom::Tensor<int32_t>& valid,
              const Ort::Custom::Tensor<float>& state, const Ort::Custom::Tensor<BF16>& conv_w,
              const Ort::Custom::Tensor<BF16>& norm_w, const float* a_log, const float* dt_bias,
              Ort::Custom::Tensor<BF16>& out) {
    const std::vector<int64_t> y_shape{kProjRows, kWy ? kLdyWy : kLdyRo};
    if (y.Shape() != y_shape) throw std::invalid_argument("Dspine2GdnCore: y must be [17, 6144] (Ro) / [17, 12352] (Wy)");
    if (valid.NumberOfElement() != 3) throw std::invalid_argument("Dspine2GdnCore: valid must have 3 elements");
    if (state.NumberOfElement() != kVHeads * kHeadDim * kHeadDim) {
      throw std::invalid_argument("Dspine2GdnCore: state must be [32, 128, 128]");
    }
    if (conv_w.NumberOfElement() != (kWy ? 2 * kKDim + kVDim : kKDim) * 4) {
      throw std::invalid_argument("Dspine2GdnCore: conv_w must be [channels, 4]");
    }
    if (norm_w.NumberOfElement() != kHeadDim) throw std::invalid_argument("Dspine2GdnCore: norm_w must have 128 elements");
    __nv_bfloat16* out_ptr = Alloc(out, {kRows, kVDim});
    if (use_cluster_) {
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(kVHeads * kCluster);
      config.blockDim = dim3(kCThreads);
      config.stream = Stream(context);
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeClusterDimension;
      attribute.val.clusterDim.x = kCluster;
      attribute.val.clusterDim.y = 1;
      attribute.val.clusterDim.z = 1;
      config.attrs = &attribute;
      config.numAttrs = 1;
      const auto kernel = use_bulk_copies_ ? GdnCoreClusterKernel<kWy, true> : GdnCoreClusterKernel<kWy, false>;
      DSPINE2_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, Ptr(y), valid.Data(), state.Data(),
                                            Ptr(conv_w), Ptr(norm_w), a_log, dt_bias, out_ptr, eps_));
    } else {
      GdnCoreKernel<kWy><<<kVHeads, kThreads, kSmemBytes, Stream(context)>>>(
          Ptr(y), valid.Data(), state.Data(), Ptr(conv_w), Ptr(norm_w), a_log, dt_bias, out_ptr, eps_);
    }
  }

  float eps_{};
  bool use_cluster_{};
  bool use_bulk_copies_{};
};

struct GdnCoreRo : GdnCore<false> {
  using GdnCore<false>::GdnCore;
  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y, const Ort::Custom::Tensor<int32_t>& valid,
               const Ort::Custom::Tensor<float>& state, const Ort::Custom::Tensor<BF16>& conv_w,
               const Ort::Custom::Tensor<BF16>& norm_w, Ort::Custom::Tensor<BF16>& out) {
    Launch(context, y, valid, state, conv_w, norm_w, nullptr, nullptr, out);
  }
};

struct GdnCoreWy : GdnCore<true> {
  using GdnCore<true>::GdnCore;
  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& y, const Ort::Custom::Tensor<int32_t>& valid,
               const Ort::Custom::Tensor<float>& state, const Ort::Custom::Tensor<BF16>& conv_w,
               const Ort::Custom::Tensor<BF16>& norm_w, const Ort::Custom::Tensor<float>& a_log,
               const Ort::Custom::Tensor<float>& dt_bias, Ort::Custom::Tensor<BF16>& out) {
    if (a_log.NumberOfElement() != kVHeads || dt_bias.NumberOfElement() != kVHeads) {
      throw std::invalid_argument("Dspine2GdnCoreWy: A_log / dt_bias must have 32 elements");
    }
    Launch(context, y, valid, state, conv_w, norm_w, a_log.Data(), dt_bias.Data(), out);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GdnCoreRo>("Dspine2GdnCoreRo", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GdnCoreWy>("Dspine2GdnCoreWy", kProvider));

}  // namespace
}  // namespace dspine2
