// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2HopAttn / Dspine2HopAttn0: the causal 8-head attention over the seven rows of a QSP bridge hop and the gated
// spine update (region `hop`).
//
// Input g5 [14, 4096] BF16 = a5 @ [w_en_all; w_hn_all]^T: rows 0..6, columns 0..2559 are `en_all` (k | v | adjacent |
// gate_e | steer, 512 each), rows 7..13, columns 2560..4095 are `hn_all` (q | gate_q | context). Per head (64 columns):
//   scores = (q k^T) * 0.125 + alibi, causal, FP32 softmax, prefix = probs v
//   u_next = sigmoid(gate_q + gate_e + gate_bias) * (prefix + adjacent) [+ sigmoid(rec_bias) * u_prev for hops > 0]
//   u_mod  = bf16(u_next * (1 + tanh(context)))
// Outputs: u_next [7, 512] FP32 and a6 [14, 1024] BF16, the input of the merged write_proj | steer_out GEMM:
//   rows 0..6 = [u_mod | 0], rows 7..13 = [steer | bf16(u_next)].
// Grid: one CTA per (head, row), one thread per column of the head.
#include "hop_common.h"

namespace dspine2 {
namespace {

using namespace hop;

constexpr int kThreads = kHeadDim;
constexpr int kStride = kEnHn;

template <bool kHasPrev>
__global__ void __launch_bounds__(kThreads)
    AttnKernel(const __nv_bfloat16* __restrict__ g5, const float* __restrict__ alibi, const float* __restrict__ gate_bias,
               const float* __restrict__ rec_bias, const float* __restrict__ u_prev, float* __restrict__ u_next,
               __nv_bfloat16* __restrict__ a6) {
  __shared__ float s_dot[2][kRows];
  const int head = blockIdx.x / kRows;
  const int row = blockIdx.x % kRows;
  const int d = threadIdx.x;
  const int col = head * kHeadDim + d;
  const int lane = d & 31;

  // every global load is issued before the first reduction / barrier (ptxas would otherwise sink most of them behind it)
  const __nv_bfloat16* en = g5;
  const __nv_bfloat16* hn = g5 + static_cast<size_t>(kRows) * kStride + kEnCols;
  const float q = Bf16Bits(LoadU16Pinned(hn + row * kStride + col));
  float key[kRows], value[kRows], bias[kRows];
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    key[j] = 0.f;
    value[j] = 0.f;
    bias[j] = 0.f;
    if (j <= row) {
      key[j] = Bf16Bits(LoadU16Pinned(en + j * kStride + col));
      value[j] = Bf16Bits(LoadU16Pinned(en + j * kStride + kLatent + col));
      bias[j] = LoadF32Pinned(alibi + (head * kRows + row) * kRows + j);
    }
  }
  const float gate_q = Bf16Bits(LoadU16Pinned(hn + row * kStride + kLatent + col));
  const float context = Bf16Bits(LoadU16Pinned(hn + row * kStride + 2 * kLatent + col));
  const float adjacent = Bf16Bits(LoadU16Pinned(en + row * kStride + 2 * kLatent + col));
  const float gate_e = Bf16Bits(LoadU16Pinned(en + row * kStride + 3 * kLatent + col));
  const unsigned short steer = LoadU16Pinned(en + row * kStride + 4 * kLatent + col);
  const float gate_b = LoadF32Pinned(gate_bias + col);
  float rec = 0.f, prev = 0.f;
  if (kHasPrev) {
    rec = LoadF32Pinned(rec_bias + col);
    prev = LoadF32Pinned(u_prev + row * kLatent + col);
  }

#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    const float dot = WarpSum(q * key[j]);
    if (lane == 0) s_dot[d >> 5][j] = dot;
  }
  __syncthreads();

  float score[kRows];
  float best = -INFINITY;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    score[j] = 0.f;
    if (j <= row) {
      score[j] = (s_dot[0][j] + s_dot[1][j]) * 0.125f + bias[j];
      best = fmaxf(best, score[j]);
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    if (j <= row) {
      score[j] = expf(score[j] - best);
      sum += score[j];
    }
  }
  float prefix = 0.f;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    if (j <= row) prefix = fmaf(score[j] / sum, value[j], prefix);
  }

  const float gate = Sigmoid(gate_q + gate_e + gate_b);
  float u = gate * (prefix + adjacent);
  if (kHasPrev) u = __fadd_rn(__fmul_rn(Sigmoid(rec), prev), u);
  const float u_mod = __fmul_rn(u, __fadd_rn(1.0f, tanhf(context)));

  u_next[row * kLatent + col] = u;
  a6[row * (2 * kLatent) + col] = __float2bfloat16_rn(u_mod);
  a6[row * (2 * kLatent) + kLatent + col] = __float2bfloat16_rn(0.f);
  reinterpret_cast<unsigned short*>(a6)[(kRows + row) * (2 * kLatent) + col] = steer;
  a6[(kRows + row) * (2 * kLatent) + kLatent + col] = __float2bfloat16_rn(u);
}

void CheckShapes(const char* op, const std::vector<int64_t>& g5, const std::vector<int64_t>& alibi,
                 const std::vector<int64_t>& gate_bias) {
  if (g5 != std::vector<int64_t>{2 * kRows, kEnHn} || alibi != std::vector<int64_t>{kHeads, kRows, kRows} ||
      gate_bias != std::vector<int64_t>{kLatent}) {
    throw std::invalid_argument(std::string(op) + ": g5 [14, 4096], alibi [8, 7, 7], gate_bias [512] expected");
  }
}

struct HopAttn0 {
  HopAttn0(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& g5, const Ort::Custom::Tensor<float>& alibi,
               const Ort::Custom::Tensor<float>& gate_bias, Ort::Custom::Tensor<float>& u_next,
               Ort::Custom::Tensor<BF16>& a6) {
    CheckShapes("Dspine2HopAttn0", g5.Shape(), alibi.Shape(), gate_bias.Shape());
    float* u_out = u_next.Allocate({kRows, kLatent});
    __nv_bfloat16* a6_out = Alloc(a6, {2 * kRows, 2 * kLatent});
    AttnKernel<false><<<kHeads * kRows, kThreads, 0, Stream(context)>>>(Ptr(g5), alibi.Data(), gate_bias.Data(), nullptr,
                                                                         nullptr, u_out, a6_out);
  }
};

struct HopAttn {
  HopAttn(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& g5, const Ort::Custom::Tensor<float>& alibi,
               const Ort::Custom::Tensor<float>& gate_bias, const Ort::Custom::Tensor<float>& rec_bias,
               const Ort::Custom::Tensor<float>& u_prev, Ort::Custom::Tensor<float>& u_next, Ort::Custom::Tensor<BF16>& a6) {
    CheckShapes("Dspine2HopAttn", g5.Shape(), alibi.Shape(), gate_bias.Shape());
    if (rec_bias.Shape() != std::vector<int64_t>{kLatent} || u_prev.Shape() != std::vector<int64_t>{kRows, kLatent}) {
      throw std::invalid_argument("Dspine2HopAttn: rec_bias [512], u_prev [7, 512] expected");
    }
    float* u_out = u_next.Allocate({kRows, kLatent});
    __nv_bfloat16* a6_out = Alloc(a6, {2 * kRows, 2 * kLatent});
    AttnKernel<true><<<kHeads * kRows, kThreads, 0, Stream(context)>>>(Ptr(g5), alibi.Data(), gate_bias.Data(),
                                                                       rec_bias.Data(), u_prev.Data(), u_out, a6_out);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopAttn0>("Dspine2HopAttn0", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopAttn>("Dspine2HopAttn", kProvider));

}  // namespace
}  // namespace dspine2
