// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2GlueSwiglu / Dspine2GlueTailC: the glue between the two (cuBLAS) MLP projections of a DSpine2 layer.
//
//   swiglu : act = bf16(silu(gate) * up)  with gate = gu[:, :6144], up = gu[:, 6144:] of the gate/up projection output
//            (FP32 math, silu and the product rounded separately, as the torch reference does)
//   tail_c : out = bf16(h2 + bf16(conv1(mo, mk, mlp_base)))   the finish half of the MLP convolution on the down projection
//            output with its residual (conv1 = side 1 of the sub-layer convolution, see glue_norm_proj.cu)
#include "glue_common.h"

namespace dspine2 {
namespace {
namespace glue {

constexpr int kFfn = 6144;  // width of the MLP activation (half of the gate/up projection)

constexpr int kSwigluThreads = 64;
constexpr int kSwigluItems = kRows * (kFfn / 8);  // 8 columns per thread
constexpr int kSwigluCtas = kSwigluItems / kSwigluThreads;
static_assert(kSwigluItems % kSwigluThreads == 0, "swiglu grid must cover the items exactly");

__global__ void __launch_bounds__(kSwigluThreads) SwigluKernel(const bf16* __restrict__ gu, bf16* __restrict__ act) {
  GridDependencyWait();
  const int item = blockIdx.x * kSwigluThreads + threadIdx.x;
  const int r = item / (kFfn / 8);
  const int c = (item - r * (kFfn / 8)) * 8;
  const bf16* row = gu + static_cast<size_t>(r) * 2 * kFfn;
  const uint4 gv = LoadA(row + c);
  const uint4 uv = LoadA(row + kFfn + c);
  float gf[8], uf[8], o[8];
  Unpack8(gv, gf);
  Unpack8(uv, uf);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(Silu(gf[i]), uf[i]);
  *reinterpret_cast<uint4*>(act + static_cast<size_t>(r) * kFfn + c) = Pack8(o);
}

constexpr int kTailCThreads = 32;
constexpr int kTailCCtasPerRow = kHidden / 8 / kTailCThreads;  // 8 channels per thread

struct TailCParams {
  const bf16* h2;     // [7, 2048]
  const bf16* mo;     // [7, 2048] down projection output
  const bf16* mk;     // [7, 512] kernel projection of the MLP convolution (side 1 is used)
  const float* base;  // [2, 2, 2048] (side 1 is used)
  bf16* out;          // [7, 2048]
};

// One row of 8 channels per thread (one row per CTA row-block): the shift of the convolution reads the row above.
__global__ void __launch_bounds__(kTailCThreads) TailCKernel(const TailCParams p) {
  const int r = blockIdx.x / kTailCCtasPerRow;
  const int c = (blockIdx.x % kTailCCtasPerRow) * kTailCThreads + threadIdx.x;  // chunk of 8 channels
  const int col = c * 8;
  const int g = c >> 1;

  float b[2][8];
#pragma unroll
  for (int tap = 0; tap < 2; ++tap) {
    const float4* src = reinterpret_cast<const float4*>(p.base + (2 + tap) * kHidden + col);
    const float4 lo = __ldg(src), hi = __ldg(src + 1);
    b[tap][0] = lo.x; b[tap][1] = lo.y; b[tap][2] = lo.z; b[tap][3] = lo.w;
    b[tap][4] = hi.x; b[tap][5] = hi.y; b[tap][6] = hi.z; b[tap][7] = hi.w;
  }

  GridDependencyWait();

  const uint4 mv = LoadA(p.mo + r * kHidden + col);
  const uint4 pv = r > 0 ? LoadA(p.mo + (r - 1) * kHidden + col) : make_uint4(0, 0, 0, 0);
  const uint4 hv = LoadA(p.h2 + r * kHidden + col);
  const float d0 = LoadBf16(p.mk + r * kProj + 2 * kGroups + g);
  const float d1 = LoadBf16(p.mk + r * kProj + 3 * kGroups + g);

  float cur[8], prev[8], hf[8], o[8];
  Unpack8(mv, cur);
  Unpack8(pv, prev);
  Unpack8(hv, hf);
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float c0 = __fadd_rn(__fmul_rn(b[0][i] + d0, cur[i]), __fmul_rn(b[1][i] + d1, prev[i]));
    float c1 = __fadd_rn(__fmul_rn(b[0][i + 1] + d0, cur[i + 1]), __fmul_rn(b[1][i + 1] + d1, prev[i + 1]));
    RoundBf16x2(c0, c1);
    o[i] = hf[i] + c0;
    o[i + 1] = hf[i + 1] + c1;
  }
  *reinterpret_cast<uint4*>(p.out + r * kHidden + col) = Pack8(o);
}

// gu [7, 12288] -> act [7, 6144]
struct GlueSwiglu {
  GlueSwiglu(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& gu, Ort::Custom::Tensor<BF16>& act) {
    const auto& s = gu.Shape();
    if (s.size() != 2 || s[0] != kRows || s[1] != 2 * kFfn)
      throw std::invalid_argument("Dspine2GlueSwiglu: gu must be [7, 12288]");
    Launch(SwigluKernel, kSwigluCtas, kSwigluThreads, Stream(context), Ptr(gu), Alloc(act, {kRows, kFfn}));
  }
};

// h2, mo, mk, mlp_base -> out
struct GlueTailC {
  GlueTailC(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h2, const Ort::Custom::Tensor<BF16>& mo,
               const Ort::Custom::Tensor<BF16>& mk, const Ort::Custom::Tensor<float>& base,
               Ort::Custom::Tensor<BF16>& out) {
    const auto& hs = h2.Shape();
    const auto& ms = mk.Shape();
    if (hs.size() != 2 || hs[0] != kRows || hs[1] != kHidden || mo.Shape() != hs || ms.size() != 2 || ms[0] != kRows ||
        ms[1] != kProj)
      throw std::invalid_argument("Dspine2GlueTailC: h2 and mo must be [7, 2048], mk [7, 512]");
    TailCParams p{};
    p.h2 = Ptr(h2);
    p.mo = Ptr(mo);
    p.mk = Ptr(mk);
    p.base = base.Data();
    p.out = Alloc(out, {kRows, kHidden});
    Launch(TailCKernel, kRows * kTailCCtasPerRow, kTailCThreads, Stream(context), p);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GlueSwiglu>("Dspine2GlueSwiglu", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GlueTailC>("Dspine2GlueTailC", kProvider));

}  // namespace glue
}  // namespace
}  // namespace dspine2
