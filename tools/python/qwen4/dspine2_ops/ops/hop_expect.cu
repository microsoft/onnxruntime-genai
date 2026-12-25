// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2HopExpect: expected-embedding half of a QSP bridge hop (region `hop`).
//
//   pred  = bf16(pc + sum_k p_dyn[k] * embed_w[ids[k]])          (FP32 sum over the 512 dynamic slots of each sender)
//   e_in  = [raw_e_a; pred]                                      [7, 2048] BF16
//   a5    = [rmsnorm(e_in, emb_norm_w); rmsnorm(h, state_norm_w)] [14, 2048] BF16 (the input of the merged en | hn GEMM)
//
// pc [6, 2048] BF16 is the core part of the prediction (p_core @ emb_core, a GEMM node of the graph). Grid: 6 senders x 32
// column chunks (64 columns = 128 bytes of every gathered row) + 8 CTAs for the norms that do not depend on the gather.
// The last chunk CTA of a sender normalises the finished e_in row. `flags[8 + sender]` counts the chunks (zero on entry, left
// zero); `part` [6, 32] FP32 is scratch (partial sums of squares).
#include "hop_common.h"

namespace dspine2 {
namespace {

using namespace hop;

constexpr int kThreads = 256;
constexpr int kColsPerCta = 64;
constexpr int kChunks = kHidden / kColsPerCta;  // 32
constexpr int kGatherCtas = kSenders * kChunks;
constexpr int kNormCtas = kRows + 1;  // the 7 rows of h and the anchor embedding
constexpr int kRowsPerThread = kSlots / 32;
constexpr int kRowVectors = kHidden / 8;

// out_row = bf16(x * rsqrt(mean(x^2) + epsilon) * weight) of one row of 2048 BF16 values, 8 per thread.
__device__ __forceinline__ void NormRow(const uint4& x_vec, const uint4* __restrict__ weight, uint4* out_row, float epsilon,
                                        float* scratch) {
  float x[8], w[8];
  Unpack8(x_vec, x);
  Unpack8(weight[threadIdx.x], w);
  const float scale = RowScale256(x, epsilon, scratch);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = x[e] * scale * w[e];
  out_row[threadIdx.x] = Pack8(x);
}

__global__ void __launch_bounds__(kThreads)
    ExpectKernel(const __nv_bfloat16* __restrict__ pc, const __nv_bfloat16* __restrict__ p_dyn,
                 const int* __restrict__ ids, const __nv_bfloat16* __restrict__ embed_w,
                 const __nv_bfloat16* __restrict__ raw_e_a, const __nv_bfloat16* __restrict__ h,
                 const __nv_bfloat16* __restrict__ emb_norm_w, const __nv_bfloat16* __restrict__ state_norm_w, int* flags,
                 __nv_bfloat16* e_in, __nv_bfloat16* __restrict__ a5, float* part, float epsilon, int64_t vocab) {
  __shared__ float s_red[kThreads / 32];
  __shared__ __align__(16) float s_rows[32][kColsPerCta];
  __shared__ __align__(16) float s_p[kSlots];
  __shared__ float s_square[2];
  __shared__ int s_last;

  if (blockIdx.x >= kGatherCtas) {
    // rows that do not depend on the gather: h -> a5[7 + r], raw_e_a -> e_in[0] and a5[0]
    const int r = blockIdx.x - kGatherCtas;
    const uint4* weight = reinterpret_cast<const uint4*>(r < kRows ? state_norm_w : emb_norm_w);
    const uint4* x_row = reinterpret_cast<const uint4*>(r < kRows ? h + static_cast<size_t>(r) * kHidden : raw_e_a);
    const uint4 x = x_row[threadIdx.x];
    if (r == kRows) reinterpret_cast<uint4*>(e_in)[threadIdx.x] = x;
    NormRow(x, weight, reinterpret_cast<uint4*>(a5) + (r < kRows ? kRows + r : 0) * kRowVectors, epsilon, s_red);
    return;
  }

  const int sender = blockIdx.x / kChunks;
  const int chunk = blockIdx.x % kChunks;
  const int cv = threadIdx.x & 7;   // 8-column vector inside the chunk
  const int rl = threadIdx.x >> 3;  // row lane: the 16 consecutive slots rl * 16 ... rl * 16 + 15

  // the norm weight of the finishing CTA, loaded in the shadow of the gather
  const uint4 norm_w = reinterpret_cast<const uint4*>(emb_norm_w)[threadIdx.x];

  // every row is loaded (a masked slot has p == 0 and costs one more row)
  const int slot0 = sender * kSlots + rl * kRowsPerThread;
  int4 iv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) iv[i] = __ldg(reinterpret_cast<const int4*>(ids + slot0) + i);
  const int* id32 = reinterpret_cast<const int*>(iv);
  uint4 rv[kRowsPerThread];
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    const int64_t id = min(max(static_cast<int64_t>(id32[i]), static_cast<int64_t>(0)), vocab - 1);
    rv[i] = LoadPinned(reinterpret_cast<const uint4*>(embed_w + static_cast<size_t>(id) * kHidden + chunk * kColsPerCta) + cv);
  }
  // The probabilities come through shared memory after this barrier: the FMAs below cannot be hoisted above it, so ptxas
  // issues all 16 row loads first (left alone it interleaves them with the FMAs and keeps only ~3 loads in flight).
  s_p[threadIdx.x] = __bfloat162float(p_dyn[sender * kSlots + threadIdx.x]);
  s_p[threadIdx.x + kThreads] = __bfloat162float(p_dyn[sender * kSlots + threadIdx.x + kThreads]);
  __syncthreads();
  float p[kRowsPerThread];
#pragma unroll
  for (int j = 0; j < kRowsPerThread / 4; ++j) {
    const float4 q = reinterpret_cast<const float4*>(&s_p[rl * kRowsPerThread])[j];
    p[4 * j] = q.x;
    p[4 * j + 1] = q.y;
    p[4 * j + 2] = q.z;
    p[4 * j + 3] = q.w;
  }
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    float f[8];
    Unpack8(rv[i], f);
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(p[i], f[e], acc[e]);
  }
  float4* dst = reinterpret_cast<float4*>(&s_rows[rl][cv * 8]);
  dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  __syncthreads();

  float square = 0.f;
  if (threadIdx.x < kColsPerCta) {
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) sum += s_rows[r][threadIdx.x];
    const size_t at = static_cast<size_t>(sender) * kHidden + chunk * kColsPerCta + threadIdx.x;
    const __nv_bfloat16 pred = __float2bfloat16_rn(__bfloat162float(pc[at]) + sum);
    e_in[(static_cast<size_t>(sender) + 1) * kHidden + chunk * kColsPerCta + threadIdx.x] = pred;
    const float value = __bfloat162float(pred);
    square = WarpSum(value * value);
    if ((threadIdx.x & 31) == 0) s_square[threadIdx.x >> 5] = square;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    part[sender * kChunks + chunk] = s_square[0] + s_square[1];
    s_last = ArriveRelease(&flags[kSenders + 2 + sender]) == kChunks - 1;
  }
  __syncthreads();
  if (!s_last) return;
  if (threadIdx.x == 0) AcquireAll();
  __syncthreads();

  // finish the row: norm of e_in[1 + sender]
  const float total = WarpSum(__ldcg(part + sender * kChunks + (threadIdx.x & 31)));
  const float scale = rsqrtf(total / kHidden + epsilon);
  float x[8], w[8];
  Unpack8(__ldcg(reinterpret_cast<const uint4*>(e_in) + (sender + 1) * kRowVectors + threadIdx.x), x);
  Unpack8(norm_w, w);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = x[e] * scale * w[e];
  reinterpret_cast<uint4*>(a5)[(sender + 1) * kRowVectors + threadIdx.x] = Pack8(x);
  if (threadIdx.x == 0) flags[kSenders + 2 + sender] = 0;
}

struct HopExpect {
  HopExpect(const OrtApi*, const OrtKernelInfo* info) {
    epsilon_ = Ort::ConstKernelInfo(info).GetAttribute<float>("epsilon");
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& pc, const Ort::Custom::Tensor<BF16>& p_dyn,
               const Ort::Custom::Tensor<int32_t>& ids, const Ort::Custom::Tensor<BF16>& embed_w,
               const Ort::Custom::Tensor<BF16>& raw_e_a, const Ort::Custom::Tensor<BF16>& h,
               const Ort::Custom::Tensor<BF16>& emb_norm_w, const Ort::Custom::Tensor<BF16>& state_norm_w,
               const Ort::Custom::Tensor<int32_t>& flags, Ort::Custom::Tensor<BF16>& e_in, Ort::Custom::Tensor<BF16>& a5,
               Ort::Custom::Tensor<float>& part) {
    const auto& table = embed_w.Shape();
    if (pc.Shape() != std::vector<int64_t>{kSenders, kHidden} || p_dyn.Shape() != std::vector<int64_t>{kSenders, kSlots} ||
        ids.Shape() != std::vector<int64_t>{kSenders, kSlots} || table.size() != 2 || table[1] != kHidden ||
        raw_e_a.Shape() != std::vector<int64_t>{1, kHidden} || h.Shape() != std::vector<int64_t>{kRows, kHidden} ||
        emb_norm_w.Shape() != std::vector<int64_t>{kHidden} || state_norm_w.Shape() != std::vector<int64_t>{kHidden} ||
        flags.Shape() != std::vector<int64_t>{kFlagCount}) {
      throw std::invalid_argument("Dspine2HopExpect: pc [6, 2048], p_dyn / ids [6, 512], embed_w [vocab, 2048], raw_e_a [1, 2048], h [7, 2048]");
    }
    __nv_bfloat16* e_in_out = Alloc(e_in, {kRows, kHidden});
    __nv_bfloat16* a5_out = Alloc(a5, {2 * kRows, kHidden});
    float* part_out = part.Allocate({kSenders, kChunks});
    ExpectKernel<<<kGatherCtas + kNormCtas, kThreads, 0, Stream(context)>>>(
        Ptr(pc), Ptr(p_dyn), ids.Data(), Ptr(embed_w), Ptr(raw_e_a), Ptr(h), Ptr(emb_norm_w), Ptr(state_norm_w),
        const_cast<int*>(flags.Data()), e_in_out, a5_out, part_out, epsilon_, table[0]);
  }

  float epsilon_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopExpect>("Dspine2HopExpect", kProvider));

}  // namespace
}  // namespace dspine2
