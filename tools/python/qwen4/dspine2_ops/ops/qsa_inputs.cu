// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2QsaInputs (region `qsa`): the stacked input of the QSA projection GEMM of the layers that take a hop steer,
//
//   x_cat = [ hn + q_steer ; hn + 0.5 * q_steer ]          [2 * rows, 2048] BF16 (each sum rounded once to BF16)
//
// so one GEMM against the whole qkv weight produces the q part (rows 0..6) and the kv part (rows 7..13).
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kHidden = 2048;
constexpr int kThreads = 256;
constexpr int kPerThread = kHidden / kThreads;  // 8 BF16 = one 16-byte vector

__global__ void __launch_bounds__(kThreads)
    QsaInputsKernel(const __nv_bfloat16* __restrict__ hn, const __nv_bfloat16* __restrict__ steer,
                    __nv_bfloat16* __restrict__ out, int rows) {
  const int row = blockIdx.x;
  const int variant = blockIdx.y;  // 0: q input, 1: kv input
  const float factor = variant == 0 ? 1.0f : 0.5f;
  const int base = row * kHidden + threadIdx.x * kPerThread;
  const uint4 hv = *reinterpret_cast<const uint4*>(hn + base);
  const uint4 sv = *reinterpret_cast<const uint4*>(steer + base);
  const __nv_bfloat16* hs = reinterpret_cast<const __nv_bfloat16*>(&hv);
  const __nv_bfloat16* ss = reinterpret_cast<const __nv_bfloat16*>(&sv);
  uint4 result;
  __nv_bfloat16* os = reinterpret_cast<__nv_bfloat16*>(&result);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    os[i] = __float2bfloat16_rn(__bfloat162float(hs[i]) + factor * __bfloat162float(ss[i]));
  }
  *reinterpret_cast<uint4*>(out + (variant * rows + row) * kHidden + threadIdx.x * kPerThread) = result;
}

struct QsaInputs {
  QsaInputs(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& hn, const Ort::Custom::Tensor<BF16>& steer,
               Ort::Custom::Tensor<BF16>& x_cat) {
    const auto& shape = hn.Shape();
    if (shape.size() != 2 || shape[1] != kHidden) throw std::invalid_argument("Dspine2QsaInputs: hn must be [rows, 2048]");
    const int rows = static_cast<int>(shape[0]);
    __nv_bfloat16* out = Alloc(x_cat, {2 * rows, kHidden});
    QsaInputsKernel<<<dim3(rows, 2), kThreads, 0, Stream(context)>>>(Ptr(hn), Ptr(steer), out, rows);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<QsaInputs>("Dspine2QsaInputs", kProvider));

}  // namespace
}  // namespace dspine2
