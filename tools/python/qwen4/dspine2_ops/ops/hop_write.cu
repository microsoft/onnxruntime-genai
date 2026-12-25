// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2HopWrite: write-back of a QSP bridge hop into the block states (region `hop`).
//
// Input g6 [14, 4096] BF16 = a6 @ [write_proj | 0; steer_out]^T: rows 0..6, columns 0..2047 are `wproj`, rows 7..13,
// columns 2048..4095 are `q_steer`.
//   h_wb    = bf16(h + sqrt(max(mean(h^2), 1e-30)) * write_scale * wproj)     [7, 2048] (FP32 math, separate roundings)
//   q_steer = g6[7:14, 2048:4096]                                             [7, 2048]
// One CTA per row.
#include "hop_common.h"

namespace dspine2 {
namespace {

using namespace hop;

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads)
    WriteKernel(const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ g6,
                const float* __restrict__ write_scale, __nv_bfloat16* __restrict__ h_wb,
                __nv_bfloat16* __restrict__ q_steer) {
  __shared__ float s_red[kThreads / 32];
  const int row = blockIdx.x;
  const int vec = threadIdx.x;
  const uint4 hv = reinterpret_cast<const uint4*>(h + static_cast<size_t>(row) * kHidden)[vec];
  const uint4 wv = reinterpret_cast<const uint4*>(g6 + static_cast<size_t>(row) * kEnHn)[vec];
  const uint4 qv = reinterpret_cast<const uint4*>(g6 + static_cast<size_t>(kRows + row) * kEnHn + kHidden)[vec];
  const float scale_w = *write_scale;

  float x[8], w[8];
  Unpack8(hv, x);
  Unpack8(wv, w);
  float sum = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) sum += x[e] * x[e];
  const float mean = BlockSum<kThreads / 32>(sum, s_red) / kHidden;
  const float factor = __fmul_rn(sqrtf(fmaxf(mean, 1.0e-30f)), scale_w);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = __fadd_rn(x[e], __fmul_rn(factor, w[e]));
  reinterpret_cast<uint4*>(h_wb + static_cast<size_t>(row) * kHidden)[vec] = Pack8(x);
  reinterpret_cast<uint4*>(q_steer + static_cast<size_t>(row) * kHidden)[vec] = qv;
}

struct HopWrite {
  HopWrite(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h, const Ort::Custom::Tensor<BF16>& g6,
               const Ort::Custom::Tensor<float>& write_scale, Ort::Custom::Tensor<BF16>& h_wb,
               Ort::Custom::Tensor<BF16>& q_steer) {
    if (h.Shape() != std::vector<int64_t>{kRows, kHidden} || g6.Shape() != std::vector<int64_t>{2 * kRows, kEnHn}) {
      throw std::invalid_argument("Dspine2HopWrite: h [7, 2048], g6 [14, 4096] expected");
    }
    __nv_bfloat16* h_out = Alloc(h_wb, {kRows, kHidden});
    __nv_bfloat16* q_out = Alloc(q_steer, {kRows, kHidden});
    WriteKernel<<<kRows, kThreads, 0, Stream(context)>>>(Ptr(h), Ptr(g6), write_scale.Data(), h_out, q_out);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopWrite>("Dspine2HopWrite", kProvider));

}  // namespace
}  // namespace dspine2
