// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Read half of a QSP bridge hop (region `hop`): the RMS norm of the six sender rows and the SwiGLU read MLP.
//
//   Dspine2HopReadGd:  sender = rmsnorm(h[:6], read_norm_w)            [6, 2048] BF16
//                      gd     = sender @ w_read_gd^T                   [6, 768]  BF16 (gate | up)
//                      flags  = 0                                      [64] int32 (counters of the later kernels)
//   Dspine2HopReadUp:  h_q    = sender + bf16(silu(gate) * up) @ read_up_w^T      [6, 2048] BF16
//
// Both read-MLP weights (3.1 MB and 1.6 MB) are streamed by the kernels themselves (a GEMV with M = 6 per CTA slice).
#include "hop_common.h"

namespace dspine2 {
namespace {

using namespace hop;

// ---- gate | up projection ------------------------------------------------------------------------------------
constexpr int kGdThreads = 256;
constexpr int kGdCols = 4;  // output columns per CTA
constexpr int kGdCtas = kReadGd / kGdCols;

// Every CTA norms the six rows (cheap, L2 resident) and produces 4 columns x 6 senders of gd: warp w owns the K slice
// [256 w, 256 w + 256), lane l the 8 values [8 l, 8 l + 8) of it; the 24 partial dot products of a lane are reduced over
// the lanes with a reduce-scatter (the padded senders 6 and 7 stay zero) and over the warps through shared memory.
__global__ void __launch_bounds__(kGdThreads)
    ReadGdKernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ norm_w,
                 const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ sender, __nv_bfloat16* __restrict__ gd,
                 int* __restrict__ flags, float epsilon) {
  __shared__ __align__(16) uint4 s_sender[kSenders][kHidden / 8];
  __shared__ float s_part[kGdThreads / 32][32];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int col0 = blockIdx.x * kGdCols;

  // the weights do not depend on the norm: start their loads first
  uint4 wv[kGdCols];
  const uint4* wp = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(col0) * (kHidden / 8) + warp * 32 + lane;
#pragma unroll
  for (int c = 0; c < kGdCols; ++c) wv[c] = LoadStream(wp + c * (kHidden / 8));

  if (warp < kSenders) {
    const uint4* hp = reinterpret_cast<const uint4*>(h) + warp * (kHidden / 8);
    const uint4* np = reinterpret_cast<const uint4*>(norm_w);
    uint4 hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = hp[i * 32 + lane];
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float f[8];
      Unpack8(hv[i], f);
#pragma unroll
      for (int e = 0; e < 8; ++e) sum += f[e] * f[e];
    }
    sum = WarpSum(sum);
    const float scale = rsqrtf(sum / kHidden + epsilon);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float f[8], g[8];
      Unpack8(hv[i], f);
      Unpack8(np[i * 32 + lane], g);
#pragma unroll
      for (int e = 0; e < 8; ++e) f[e] = f[e] * scale * g[e];
      const uint4 out = Pack8(f);
      s_sender[warp][i * 32 + lane] = out;
      if (blockIdx.x == warp) reinterpret_cast<uint4*>(sender)[warp * (kHidden / 8) + i * 32 + lane] = out;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x < kFlagCount) flags[threadIdx.x] = 0;
  __syncthreads();

  float sf[kSenders][8];
#pragma unroll
  for (int s = 0; s < kSenders; ++s) Unpack8(s_sender[s][warp * 32 + lane], sf[s]);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
  for (int c = 0; c < kGdCols; ++c) {
    float wf[8];
    Unpack8(wv[c], wf);
#pragma unroll
    for (int s = 0; s < kSenders; ++s) {
      float a = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) a = fmaf(sf[s][e], wf[e], a);
      acc[s * kGdCols + c] = a;
    }
  }
  s_part[warp][lane] = ReduceScatter32(acc, lane);
  __syncthreads();
  if (warp == 0) {
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < kGdThreads / 32; ++i) total += s_part[i][lane];
    const int s = lane / kGdCols;
    if (s < kSenders) gd[s * kReadGd + col0 + (lane % kGdCols)] = __float2bfloat16_rn(total);
  }
}

struct HopReadGd {
  HopReadGd(const OrtApi*, const OrtKernelInfo* info) {
    epsilon_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon");
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h, const Ort::Custom::Tensor<BF16>& norm_w,
               const Ort::Custom::Tensor<BF16>& w_gd, Ort::Custom::Tensor<BF16>& sender, Ort::Custom::Tensor<BF16>& gd,
               Ort::Custom::Tensor<int32_t>& flags) {
    if (h.Shape() != std::vector<int64_t>{kRows, kHidden} || norm_w.Shape() != std::vector<int64_t>{kHidden} ||
        w_gd.Shape() != std::vector<int64_t>{kReadGd, kHidden}) {
      throw std::invalid_argument("Dspine2HopReadGd: h [7, 2048], norm_w [2048], w_read_gd [768, 2048] expected");
    }
    __nv_bfloat16* sender_out = Alloc(sender, {kSenders, kHidden});
    __nv_bfloat16* gd_out = Alloc(gd, {kSenders, kReadGd});
    int32_t* flags_out = flags.Allocate({kFlagCount});
    ReadGdKernel<<<kGdCtas, kGdThreads, 0, Stream(context)>>>(Ptr(h), Ptr(norm_w), Ptr(w_gd), sender_out, gd_out,
                                                              flags_out, epsilon_);
  }

  float epsilon_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopReadGd>("Dspine2HopReadGd", kProvider));

// ---- SwiGLU activation + down projection + residual -------------------------------------------------------------
constexpr int kUpThreads = 128;
constexpr int kUpCols = 16;  // output columns per CTA: 4 warps x 4 columns
constexpr int kUpCtas = kHidden / kUpCols;
constexpr int kUpChunks = kReadUp / 8;  // 16-byte vectors per weight row
constexpr int kActVecs = kSenders * kUpChunks;                        // gate | up vector pairs of all senders
constexpr int kActRounds = (kActVecs + kUpThreads - 1) / kUpThreads;  // per thread

// A column group of 8 lanes dots one weight row (6 vectors per lane); the 8 partial sums of every lane (one per sender)
// are reduced over the group with a reduce-scatter, so lane kq ends up with the sender kq (senders 6 and 7 are padding).
// All loads (weights, gate | up of every sender, the residual) are issued before the first one is consumed.
__global__ void __launch_bounds__(kUpThreads)
    ReadUpKernel(const __nv_bfloat16* __restrict__ sender, const __nv_bfloat16* __restrict__ gd,
                 const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ h_q) {
  __shared__ __align__(16) uint4 s_act[kSenders][kUpChunks];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kq = lane & 7;
  const int col = blockIdx.x * kUpCols + warp * 4 + (lane >> 3);

  uint4 wv[kUpChunks / 8];
  const uint4* wp = reinterpret_cast<const uint4*>(w) + static_cast<size_t>(col) * kUpChunks + kq;
#pragma unroll
  for (int i = 0; i < kUpChunks / 8; ++i) wv[i] = LoadStream(wp + 8 * i);

  uint4 gate[kActRounds], up[kActRounds];
#pragma unroll
  for (int r = 0; r < kActRounds; ++r) {
    const int idx = threadIdx.x + r * kUpThreads;
    if (idx < kActVecs) {
      const int s = idx / kUpChunks;
      const int c = idx % kUpChunks;
      gate[r] = LoadPinned(gd + s * kReadGd + c * 8);
      up[r] = LoadPinned(gd + s * kReadGd + kReadUp + c * 8);
    }
  }
  const size_t at = static_cast<size_t>(kq < kSenders ? kq : 0) * kHidden + col;
  const float residual = Bf16Bits(LoadU16Pinned(sender + at));

#pragma unroll
  for (int r = 0; r < kActRounds; ++r) {
    const int idx = threadIdx.x + r * kUpThreads;
    if (idx < kActVecs) {
      float g[8], u[8];
      Unpack8(gate[r], g);
      Unpack8(up[r], u);
#pragma unroll
      for (int e = 0; e < 8; ++e) g[e] = Silu(g[e]) * u[e];
      s_act[idx / kUpChunks][idx % kUpChunks] = Pack8(g);
    }
  }
  __syncthreads();

  float acc[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) acc[s] = 0.f;
#pragma unroll
  for (int i = 0; i < kUpChunks / 8; ++i) {
    float wf[8];
    Unpack8(wv[i], wf);
#pragma unroll
    for (int s = 0; s < kSenders; ++s) {
      float af[8];
      Unpack8(s_act[s][kq + 8 * i], af);
      float a = acc[s];
#pragma unroll
      for (int e = 0; e < 8; ++e) a = fmaf(af[e], wf[e], a);
      acc[s] = a;
    }
  }
  ScatterStage<4>(acc, lane);
  ScatterStage<2>(acc, lane);
  ScatterStage<1>(acc, lane);
  if (kq < kSenders) {
    const float down = RoundBf16(acc[0]);
    h_q[at] = __float2bfloat16_rn(residual + down);
  }
}

struct HopReadUp {
  HopReadUp(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& sender, const Ort::Custom::Tensor<BF16>& gd,
               const Ort::Custom::Tensor<BF16>& w_up, Ort::Custom::Tensor<BF16>& h_q) {
    if (sender.Shape() != std::vector<int64_t>{kSenders, kHidden} ||
        gd.Shape() != std::vector<int64_t>{kSenders, kReadGd} || w_up.Shape() != std::vector<int64_t>{kHidden, kReadUp}) {
      throw std::invalid_argument("Dspine2HopReadUp: sender [6, 2048], gd [6, 768], read_up_w [2048, 384] expected");
    }
    __nv_bfloat16* out = Alloc(h_q, {kSenders, kHidden});
    ReadUpKernel<<<kUpCtas, kUpThreads, 0, Stream(context)>>>(Ptr(sender), Ptr(gd), Ptr(w_up), out);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopReadUp>("Dspine2HopReadUp", kProvider));

}  // namespace
}  // namespace dspine2
