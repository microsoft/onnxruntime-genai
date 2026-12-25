// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2GdnPrep: the input assembly of the GDN reader GEMM (region gdn).
//
//   x[0:7]   = bf16(hn_conv + q_steer)   (or hn_conv when has_steer == 0)   rows of the q projection
//   x[7:14]  = hn_conv                                                       rows of the k / v / z / a / b projections
//   x[14:17] = tap_rows                                                      the conv history of the target layer
//
// so ONE projection ``y = F.linear(x, cat(w_q, w_kvzab))`` replaces the five GEMMs of the reference reader (and the
// separate ``w_qkv_bnd`` copy). It also pulls the 2 MB recurrent ``state`` into the L2 cache (evict_last) while the GEMM
// streams its weights, so the Dspine2GdnCore* kernel that follows reads the state from L2. Shapes: hn_conv, q_steer
// [7, 2048] BF16, tap_rows [3, 2048] BF16, state [32, 128, 128] FP32 -> x [17, 2048] BF16.
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kHidden = 2048;
constexpr int kBlockRows = 7;
constexpr int kTapRows = 3;
constexpr int kProjRows = 2 * kBlockRows + kTapRows;
constexpr int kChunksPerRow = kHidden / 8;  // 16-byte chunks (8 BF16)
constexpr int kThreads = 128;
constexpr int kBlocks = kProjRows * kChunksPerRow / kThreads;
constexpr int kStateLines = 32 * 128 * 128 * 4 / 128;  // 128-byte cache lines of the state
constexpr int kTotalThreads = kBlocks * kThreads;

// BF16 add the way torch does it: FP32 sum, one rounding to BF16
__device__ __forceinline__ uint4 AddBf16(uint4 a, uint4 b) {
  uint4 out;
  const __nv_bfloat16* pa = reinterpret_cast<const __nv_bfloat16*>(&a);
  const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&b);
  __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) po[i] = __float2bfloat16_rn(__bfloat162float(pa[i]) + __bfloat162float(pb[i]));
  return out;
}

__global__ void __launch_bounds__(kThreads)
    GdnPrepKernel(const __nv_bfloat16* __restrict__ hn, const __nv_bfloat16* __restrict__ steer,
                  const __nv_bfloat16* __restrict__ tap, const float* __restrict__ state, __nv_bfloat16* __restrict__ x,
                  int has_steer) {
  const int chunk = blockIdx.x * kThreads + threadIdx.x;
  const int row = chunk / kChunksPerRow;
  const int col = (chunk % kChunksPerRow) * 8;

  // the state is not an input of the projection: only warm the L2 cache
  for (int line = chunk; line < kStateLines; line += kTotalThreads) {
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(state + line * 32));
  }

  uint4 value;
  if (row < kBlockRows) {
    value = *reinterpret_cast<const uint4*>(hn + row * kHidden + col);
    if (has_steer) value = AddBf16(value, *reinterpret_cast<const uint4*>(steer + row * kHidden + col));
  } else if (row < 2 * kBlockRows) {
    value = *reinterpret_cast<const uint4*>(hn + (row - kBlockRows) * kHidden + col);
  } else {
    value = *reinterpret_cast<const uint4*>(tap + (row - 2 * kBlockRows) * kHidden + col);
  }
  *reinterpret_cast<uint4*>(x + row * kHidden + col) = value;
}

struct GdnPrep {
  GdnPrep(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    has_steer_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("has_steer"));
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& hn, const Ort::Custom::Tensor<BF16>& steer,
               const Ort::Custom::Tensor<BF16>& tap, const Ort::Custom::Tensor<float>& state,
               Ort::Custom::Tensor<BF16>& x) {
    if (hn.Shape() != std::vector<int64_t>{kBlockRows, kHidden} || steer.Shape() != hn.Shape() ||
        tap.Shape() != std::vector<int64_t>{kTapRows, kHidden}) {
      throw std::invalid_argument("Dspine2GdnPrep: hn_conv / q_steer must be [7, 2048] and tap_rows [3, 2048]");
    }
    if (state.NumberOfElement() != 32 * 128 * 128) throw std::invalid_argument("Dspine2GdnPrep: state must be [32, 128, 128]");
    __nv_bfloat16* out = Alloc(x, {kProjRows, kHidden});
    GdnPrepKernel<<<kBlocks, kThreads, 0, Stream(context)>>>(Ptr(hn), Ptr(steer), Ptr(tap), state.Data(), out, has_steer_);
  }

  int has_steer_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GdnPrep>("Dspine2GdnPrep", kProvider));

}  // namespace
}  // namespace dspine2
