// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2GluePre / Dspine2GlueTailA: the "norm -> 512-wide kernel projection -> convolution" kernels of a DSpine2 layer.
//
//   pre   (start of a layer):  x = h + ctx_delta                          [ctx_delta: one row, broadcast]
//   tail_a (after the attention mix): x = h + conv1(ao, ak)               [finish half of the attention convolution]
//   then, for both:  xn = rmsnorm(x, norm_w, eps)                         [FP32 math, BF16 result]
//                    pk = xn @ proj_w^T  ([7, 512], BF16 result)          [kernel projection of the next convolution]
//                    xc = conv0(xn, pk)                                   [prepare half of the next convolution]
//   outputs: x, xc, pk.
//
// sublayer_conv(x, proj, base, side): out[r, g, c] = (base[side, 0, g, c] + d0[r, g]) * x[r, g, c]
//                                                  + (base[side, 1, g, c] + d1[r, g]) * x[r - 1, g, c]   (x[-1] = 0)
// with d_tap[r, g] = proj[r, side * 256 + tap * 128 + g] (g = group of 16 channels). Every operation is rounded exactly as
// the torch reference does (separate fp32 multiplies and add, BF16 rounding of the sublayer output and of the residual).
//
// One CTA per group g (128 CTAs, 256 threads of 8 channels): every CTA recomputes the (tiny) residual and the RMS norm of
// all 7 rows (a few KB from L2) and the 4 x 7 projection outputs of its group (4 rows of the 2 MB weight), so the whole op
// needs no grid synchronisation.
#include "glue_common.h"

namespace dspine2 {
namespace {
namespace glue {

struct NormProjParams {
  const bf16* h;          // [7, 2048]
  const bf16* a;          // pre: ctx_delta [1 or 7, 2048]; tail: attention output ao [7, 2048]
  const bf16* ak_in;      // tail: projection of the attention convolution [7, 512] (side 1 is used)
  const float* base_in;   // tail: attention convolution base kernel [2, 2, 2048] (side 1 is used)
  const bf16* norm_w;     // [2048]
  const bf16* proj_w;     // [512, 2048]
  const float* base_out;  // base kernel of the convolution that is prepared here [2, 2, 2048] (side 0 is used)
  bf16* x_out;            // [7, 2048] the residual stream after the update
  bf16* xc_out;           // [7, 2048] prepared convolution
  bf16* proj_out;         // [7, 512]
  float eps;
  int a_stride;           // pre: 0 when ctx_delta has a single row
};

constexpr int kGroupChannels = 16;
constexpr int kOutThreads = kRows * kGroupChannels;  // (row, channel) pairs of the group: one prepared-conv output each

template <bool kTail>
__global__ void __launch_bounds__(kThreads) NormProjConvKernel(const NormProjParams p) {
  __shared__ float s_ss[kThreads / 32][8];
  __shared__ float s_dot[kThreads / 32][32];
  __shared__ __align__(16) float s_xn[kRows][kGroupChannels];

  const int g = blockIdx.x;  // group of 16 channels owned by this CTA
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int col = t * 8;
  const bool own = (t >> 1) == g;  // the 8 channels of this thread are channels of group g

  // loads that do not depend on earlier kernels first
  uint4 wv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wv[j] = LoadW(p.proj_w + static_cast<size_t>(j * kGroups + g) * kHidden + col);
  const uint4 nwv = LoadW(p.norm_w + col);
  const int out_ch = kGroupChannels * g + (t & (kGroupChannels - 1));  // channel of the output of thread t < kOutThreads
  float bo0 = 0.f, bo1 = 0.f;
  if (t < kOutThreads) {
    bo0 = __ldg(p.base_out + out_ch);
    bo1 = __ldg(p.base_out + kHidden + out_ch);
  }
  float bi[2][8];
  if constexpr (kTail) {
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
      const float4* src = reinterpret_cast<const float4*>(p.base_in + (2 + tap) * kHidden + col);
      const float4 lo = __ldg(src), hi = __ldg(src + 1);
      bi[tap][0] = lo.x; bi[tap][1] = lo.y; bi[tap][2] = lo.z; bi[tap][3] = lo.w;
      bi[tap][4] = hi.x; bi[tap][5] = hi.y; bi[tap][6] = hi.z; bi[tap][7] = hi.w;
    }
  }

  GridDependencyWait();

  uint4 hv[kRows], av[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    hv[r] = LoadA(p.h + r * kHidden + col);
    av[r] = LoadA(p.a + r * p.a_stride + col);
  }

  float x[kRows][8];  // residual stream after the update (exact BF16 values)
  if constexpr (!kTail) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      float hf[8], df[8];
      Unpack8(hv[r], hf);
      Unpack8(av[r], df);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        x[r][i] = hf[i] + df[i];
        x[r][i + 1] = hf[i + 1] + df[i + 1];
        RoundBf16x2(x[r][i], x[r][i + 1]);
      }
    }
  } else {
    float prev[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) prev[i] = 0.f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float d0 = LoadBf16(p.ak_in + r * kProj + 2 * kGroups + (t >> 1));
      const float d1 = LoadBf16(p.ak_in + r * kProj + 3 * kGroups + (t >> 1));
      float hf[8], cur[8];
      Unpack8(hv[r], hf);
      Unpack8(av[r], cur);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        float c0 = __fadd_rn(__fmul_rn(bi[0][i] + d0, cur[i]), __fmul_rn(bi[1][i] + d1, prev[i]));
        float c1 = __fadd_rn(__fmul_rn(bi[0][i + 1] + d0, cur[i + 1]), __fmul_rn(bi[1][i + 1] + d1, prev[i + 1]));
        RoundBf16x2(c0, c1);
        x[r][i] = hf[i] + c0;
        x[r][i + 1] = hf[i + 1] + c1;
        RoundBf16x2(x[r][i], x[r][i + 1]);
        prev[i] = cur[i];
        prev[i + 1] = cur[i + 1];
      }
    }
  }

  if (own) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      uint4 v;
      float tmp[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = x[r][i];
      v = Pack8(tmp);
      *reinterpret_cast<uint4*>(p.x_out + r * kHidden + col) = v;
    }
  }

  // RMS of every row: per-thread sums of squares, warp reduction, 8 warps through shared memory
  float ss[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float s = 0.f;
    if (r < kRows) {
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(x[r][i], x[r][i], s);
    }
    ss[r] = s;
  }
  WarpSumMany<8, 16>(ss, lane);
  if ((lane & 3) == 0) s_ss[warp][lane >> 2] = ss[0];
  __syncthreads();

  float nw[8];
  Unpack8(nwv, nw);
  float inv[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) total += s_ss[w][r];
    inv[r] = rsqrtf(total / kHidden + p.eps);
  }

  // xn (BF16-exact values, kept in x) and the partial dot products with the 4 projection rows of this group
  float wf[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) Unpack8(wv[j], wf[j]);
  float part[32];
#pragma unroll
  for (int o = 0; o < 32; ++o) part[o] = 0.f;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      x[r][i] = x[r][i] * inv[r] * nw[i];
      x[r][i + 1] = x[r][i + 1] * inv[r] * nw[i + 1];
      RoundBf16x2(x[r][i], x[r][i + 1]);
    }
    if (own) {
      float4* dst = reinterpret_cast<float4*>(&s_xn[r][(t & 1) * 8]);
      dst[0] = make_float4(x[r][0], x[r][1], x[r][2], x[r][3]);
      dst[1] = make_float4(x[r][4], x[r][5], x[r][6], x[r][7]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(x[r][i], wf[j][i], s);
      part[r * 4 + j] = s;
    }
  }
  WarpSumMany<32, 16>(part, lane);
  s_dot[warp][lane] = part[0];
  __syncthreads();

  // projection outputs: o = r * 4 + j -> proj[r, j * 128 + g]
  if (warp == 0 && lane < 4 * kRows) {
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) total += s_dot[w][lane];
    p.proj_out[(lane >> 2) * kProj + (lane & 3) * kGroups + g] = __float2bfloat16_rn(total);
  }

  // prepare half of the next convolution: one (row, channel) of this group per thread
  if (t < kOutThreads) {
    const int r = t >> 4;
    const int c = t & (kGroupChannels - 1);
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) {
      d0 += s_dot[w][r * 4 + 0];
      d1 += s_dot[w][r * 4 + 1];
    }
    RoundBf16x2(d0, d1);
    const float cur = s_xn[r][c];
    const float prev = r > 0 ? s_xn[r - 1][c] : 0.f;
    p.xc_out[r * kHidden + out_ch] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(bo0 + d0, cur), __fmul_rn(bo1 + d1, prev)));
  }
}

template <bool kTail>
void CheckShapes(const char* name, const std::vector<int64_t>& h, const std::vector<int64_t>& a) {
  if (h.size() != 2 || h[0] != kRows || h[1] != kHidden || a.size() != 2 || a[1] != kHidden ||
      (kTail ? a[0] != kRows : (a[0] != 1 && a[0] != kRows)))
    throw std::invalid_argument(std::string(name) + ": h must be [7, 2048] and the second input [" + (kTail ? "7" : "1 or 7") +
                                ", 2048]");
}

// h, ctx_delta, norm_w, proj_w, base -> h_new, xc, pk
struct GluePre {
  GluePre(const OrtApi*, const OrtKernelInfo* info) { eps_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon"); }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h, const Ort::Custom::Tensor<BF16>& delta,
               const Ort::Custom::Tensor<BF16>& norm_w, const Ort::Custom::Tensor<BF16>& proj_w,
               const Ort::Custom::Tensor<float>& base, Ort::Custom::Tensor<BF16>& h_out, Ort::Custom::Tensor<BF16>& xc_out,
               Ort::Custom::Tensor<BF16>& proj_out) {
    CheckShapes<false>("Dspine2GluePre", h.Shape(), delta.Shape());
    NormProjParams p{};
    p.h = Ptr(h);
    p.a = Ptr(delta);
    p.a_stride = delta.Shape()[0] == 1 ? 0 : kHidden;
    p.norm_w = Ptr(norm_w);
    p.proj_w = Ptr(proj_w);
    p.base_out = base.Data();
    p.x_out = Alloc(h_out, {kRows, kHidden});
    p.xc_out = Alloc(xc_out, {kRows, kHidden});
    p.proj_out = Alloc(proj_out, {kRows, kProj});
    p.eps = eps_;
    Launch(NormProjConvKernel<false>, kGroups, kThreads, Stream(context), p);
  }

  float eps_{};
};

// h, ao, ak, attn_base, norm_w, proj_w, mlp_base -> h2, xc, mk
struct GlueTailA {
  GlueTailA(const OrtApi*, const OrtKernelInfo* info) { eps_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon"); }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h, const Ort::Custom::Tensor<BF16>& ao,
               const Ort::Custom::Tensor<BF16>& ak, const Ort::Custom::Tensor<float>& attn_base,
               const Ort::Custom::Tensor<BF16>& norm_w, const Ort::Custom::Tensor<BF16>& proj_w,
               const Ort::Custom::Tensor<float>& mlp_base, Ort::Custom::Tensor<BF16>& h_out,
               Ort::Custom::Tensor<BF16>& xc_out, Ort::Custom::Tensor<BF16>& proj_out) {
    CheckShapes<true>("Dspine2GlueTailA", h.Shape(), ao.Shape());
    NormProjParams p{};
    p.h = Ptr(h);
    p.a = Ptr(ao);
    p.a_stride = kHidden;
    p.ak_in = Ptr(ak);
    p.base_in = attn_base.Data();
    p.norm_w = Ptr(norm_w);
    p.proj_w = Ptr(proj_w);
    p.base_out = mlp_base.Data();
    p.x_out = Alloc(h_out, {kRows, kHidden});
    p.xc_out = Alloc(xc_out, {kRows, kHidden});
    p.proj_out = Alloc(proj_out, {kRows, kProj});
    p.eps = eps_;
    Launch(NormProjConvKernel<true>, kGroups, kThreads, Stream(context), p);
  }

  float eps_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GluePre>("Dspine2GluePre", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GlueTailA>("Dspine2GlueTailA", kProvider));

}  // namespace glue
}  // namespace
}  // namespace dspine2
