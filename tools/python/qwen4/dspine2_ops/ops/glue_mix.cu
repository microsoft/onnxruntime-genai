// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2GlueOadapt / Dspine2GlueOadaptGate: the attention mix of a DSpine2 layer (`_attn_mix`).
//
//   ao = ao + up(silu_bf16(down(ao)))                         down [256, 2048], up [2048, 256]   (all layers)
//   GDN layers, additionally:
//     s_lat = qsa_stats @ gate_s_down^T + b                   fp32 [7, 128]
//     lat   = bf16(silu(bf16(hn_conv @ gate_h_down^T) + s_lat))
//     dyn   = lat @ gate_up^T                                 gate_up [2048, 128]
//     ao    = bf16(ao + bf16(go * (gate_base + 0.5 * tanh(dyn))))
//
// Two phases that need all outputs of the previous one (down: K = 2048 -> 256 [+128] latents, then up: K = 256 [+128] ->
// 2048 columns), so two kernels: MixDown spreads the 256 (+128) latent columns over 64 (+32) CTAs of 4 columns, MixUp spreads
// the 2048 output columns over 128 CTAs of 16 columns. The latents travel through two small scratch outputs.
#include "glue_common.h"

namespace dspine2 {
namespace {
namespace glue {

constexpr int kDownCols = 256;     // latent width of the o-adapter
constexpr int kGateCols = 128;     // latent width of the gate
constexpr int kDownCtas = kDownCols / 4;
constexpr int kGateCtas = kGateCols / 4;
constexpr int kUpCols = 16;        // output columns per CTA of MixUp

struct MixDownParams {
  const bf16* ao;        // [7, 2048]
  const bf16* hn_conv;   // [7, 2048] (gate)
  const float* stats;    // [7, 32] (gate)
  const bf16* w_down;    // [256, 2048]
  const bf16* w_gate_h;  // [128, 2048] (gate)
  const float* w_gate_s; // [128, 32] (gate)
  const float* b_gate_s; // [128] (gate)
  bf16* lat_down;        // [7, 256] scratch
  bf16* lat_gate;        // [7, 128] scratch (gate)
};

// CTAs [0, 64): 4 columns of the o-adapter down projection; CTAs [64, 96) (gate only): 4 columns of the gate latent.
// All 7 rows x 4 columns of a CTA are K = 2048 dot products; thread t owns the channels [8 t, 8 t + 8).
template <bool kGate>
__global__ void __launch_bounds__(kThreads) MixDownKernel(const MixDownParams p) {
  __shared__ float s_dot[kThreads / 32][32];

  const int b = blockIdx.x;
  const bool gate = kGate && b >= kDownCtas;
  const int first = 4 * (gate ? b - kDownCtas : b);  // first of the 4 latent columns of this CTA
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int col = t * 8;
  const bf16* x = gate ? p.hn_conv : p.ao;
  const bf16* w = gate ? p.w_gate_h : p.w_down;

  uint4 wv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wv[j] = LoadW(w + static_cast<size_t>(first + j) * kHidden + col);

  // gate: the output thread (r, j) = lane >> 2, lane & 3 of warp 0 prepares s_lat[r, first + j] while the dots run
  const bool lat_thread = kGate && gate && warp == 0 && lane < 4 * kRows;
  float4 ws[8];
  float bias = 0.f;
  if (lat_thread) {
    const float4* wp = reinterpret_cast<const float4*>(p.w_gate_s + (first + (lane & 3)) * 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) ws[k] = __ldg(wp + k);
    bias = __ldg(p.b_gate_s + first + (lane & 3));
  }

  GridDependencyWait();
  GridDependencyTrigger();  // MixUp may start loading its weights

  uint4 xv[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) xv[r] = LoadA(x + r * kHidden + col);

  float s_lat = 0.f;
  if (lat_thread) {
    const float4* st = reinterpret_cast<const float4*>(p.stats + (lane >> 2) * 32);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float4 a = __ldcg(st + k), c = ws[k];
      acc = fmaf(a.x, c.x, acc);
      acc = fmaf(a.y, c.y, acc);
      acc = fmaf(a.z, c.z, acc);
      acc = fmaf(a.w, c.w, acc);
    }
    s_lat = acc + bias;
  }
  float wf[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) Unpack8(wv[j], wf[j]);
  float part[32];
#pragma unroll
  for (int o = 0; o < 32; ++o) part[o] = 0.f;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float xf[8];
    Unpack8(xv[r], xf);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(xf[i], wf[j][i], s);
      part[r * 4 + j] = s;
    }
  }
  WarpSumMany<32, 16>(part, lane);
  s_dot[warp][lane] = part[0];
  __syncthreads();

  if (warp == 0 && lane < 4 * kRows) {
    float total = 0.f;
#pragma unroll
    for (int w8 = 0; w8 < kThreads / 32; ++w8) total += s_dot[w8][lane];
    const int r = lane >> 2;
    const int n = first + (lane & 3);
    const float v = RoundBf16(total);
    if (!gate) {
      p.lat_down[r * kDownCols + n] = __float2bfloat16_rn(Silu(v));
    } else if (kGate) {
      p.lat_gate[r * kGateCols + n] = __float2bfloat16_rn(Silu(v + s_lat));
    }
  }
}

struct MixUpParams {
  const bf16* ao;         // [7, 2048]
  const bf16* go;         // [7, 2048] (gate)
  const bf16* lat_down;   // [7, 256]
  const bf16* lat_gate;   // [7, 128] (gate)
  const bf16* w_up;       // [2048, 256]
  const bf16* w_gate_up;  // [2048, 128] (gate)
  const float* gate_base; // [2048] (gate)
  bf16* out;              // [7, 2048]
};

// 16 output columns per CTA: thread (c, j) = (t >> 4, t & 15) takes the k-slice j of the up (16 of 256) and the gate-up (8 of
// 128) products of column 16 b + c for all 7 rows; the 16 slices are summed with shuffles, the combination of both products
// with the residual / the gated GDN output runs on 7 x 16 threads. All 128 CTAs read the whole latent matrix (<= 5 KB), which
// is staged once through shared memory.
template <bool kGate>
__global__ void __launch_bounds__(kThreads) MixUpKernel(const MixUpParams p) {
  __shared__ __align__(16) uint4 s_t[2][kRows][16];  // lat_down in chunks of 8 channels: [chunk & 1][row][chunk >> 1]
  __shared__ __align__(16) uint4 s_g[kRows][16];     // lat_gate (gate): [row][chunk]
  __shared__ float s_res[kUpCols][16];

  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int c = t >> 4;
  const int j = t & 15;
  const int n = kUpCols * b + c;

  uint4 wu[2], wg = make_uint4(0, 0, 0, 0);
  wu[0] = LoadW(p.w_up + static_cast<size_t>(n) * kDownCols + 16 * j);
  wu[1] = LoadW(p.w_up + static_cast<size_t>(n) * kDownCols + 16 * j + 8);
  if (kGate) wg = LoadW(p.w_gate_up + static_cast<size_t>(n) * kGateCols + 8 * j);

  // epilogue operands of thread (r, c') = (t >> 4, t & 15)
  const int er = t >> 4;
  const int en = kUpCols * b + (t & 15);
  float ao_v = 0.f, go_v = 0.f, base_v = 0.f;
  if (kGate && t < kRows * kUpCols) base_v = __ldg(p.gate_base + en);

  GridDependencyWait();
  GridDependencyTrigger();  // TailA may start loading its weights

  if (t < kRows * 32) {
    const int r = t >> 5;
    const int q = t & 31;
    s_t[q & 1][r][q >> 1] = LoadA(p.lat_down + r * kDownCols + 8 * q);
  }
  if (kGate && t < kRows * 16) s_g[t >> 4][t & 15] = LoadA(p.lat_gate + (t >> 4) * kGateCols + 8 * (t & 15));
  if (t < kRows * kUpCols) {
    ao_v = LoadBf16(p.ao + er * kHidden + en);
    if (kGate) go_v = LoadBf16(p.go + er * kHidden + en);
  }
  __syncthreads();

  float wuf[2][8], wgf[8];
  Unpack8(wu[0], wuf[0]);
  Unpack8(wu[1], wuf[1]);
  Unpack8(wg, wgf);

  float part[16];
#pragma unroll
  for (int o = 0; o < 16; ++o) part[o] = 0.f;
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float xf[8];
      Unpack8(s_t[h][r][j], xf);
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(xf[i], wuf[h][i], s);
    }
    part[r] = s;
    if (kGate) {
      float lf[8];
      Unpack8(s_g[r][j], lf);
      float g = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) g = fmaf(lf[i], wgf[i], g);
      part[kRows + r] = g;
    }
  }
  WarpSumMany<16, 8>(part, lane);
  s_res[c][j] = part[0];  // output j of column c: [0, 7) up products, [7, 14) gate products (all lanes of a half warp)
  __syncthreads();

  if (t < kRows * kUpCols) {
    const int cc = t & 15;
    const float up = RoundBf16(s_res[cc][er]);
    float out = RoundBf16(ao_v + up);
    if (kGate) {
      const float dyn = RoundBf16(s_res[cc][kRows + er]);
      const float scale = __fadd_rn(base_v, __fmul_rn(0.5f, tanhf(dyn)));
      out = RoundBf16(out + RoundBf16(__fmul_rn(go_v, scale)));
    }
    p.out[er * kHidden + en] = __float2bfloat16_rn(out);
  }
}

void CheckMixShapes(const char* name, const std::vector<int64_t>& ao, const std::vector<int64_t>& w_down,
                    const std::vector<int64_t>& w_up) {
  if (ao.size() != 2 || ao[0] != kRows || ao[1] != kHidden || w_down.size() != 2 || w_down[0] != kDownCols ||
      w_down[1] != kHidden || w_up.size() != 2 || w_up[0] != kHidden || w_up[1] != kDownCols)
    throw std::invalid_argument(std::string(name) + ": ao must be [7, 2048], down [256, 2048], up [2048, 256]");
}

// ao, down, up -> out, scratch
struct GlueOadapt {
  GlueOadapt(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& ao, const Ort::Custom::Tensor<BF16>& w_down,
               const Ort::Custom::Tensor<BF16>& w_up, Ort::Custom::Tensor<BF16>& out, Ort::Custom::Tensor<BF16>& lat_down) {
    CheckMixShapes("Dspine2GlueOadapt", ao.Shape(), w_down.Shape(), w_up.Shape());
    MixDownParams d{};
    d.ao = Ptr(ao);
    d.w_down = Ptr(w_down);
    d.lat_down = Alloc(lat_down, {kRows, kDownCols});
    MixUpParams u{};
    u.ao = Ptr(ao);
    u.lat_down = d.lat_down;
    u.w_up = Ptr(w_up);
    u.out = Alloc(out, {kRows, kHidden});
    const cudaStream_t stream = Stream(context);
    Launch(MixDownKernel<false>, kDownCtas, kThreads, stream, d);
    Launch(MixUpKernel<false>, kHidden / kUpCols, kThreads, stream, u);
  }
};

// ao, go, hn_conv, stats, down, up, gate_h_down, gate_s_down, gate_s_bias, gate_up, gate_base -> out, scratch x 2
struct GlueOadaptGate {
  GlueOadaptGate(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& ao, const Ort::Custom::Tensor<BF16>& go,
               const Ort::Custom::Tensor<BF16>& hn_conv, const Ort::Custom::Tensor<float>& stats,
               const Ort::Custom::Tensor<BF16>& w_down, const Ort::Custom::Tensor<BF16>& w_up,
               const Ort::Custom::Tensor<BF16>& w_gate_h, const Ort::Custom::Tensor<float>& w_gate_s,
               const Ort::Custom::Tensor<float>& b_gate_s, const Ort::Custom::Tensor<BF16>& w_gate_up,
               const Ort::Custom::Tensor<float>& gate_base, Ort::Custom::Tensor<BF16>& out,
               Ort::Custom::Tensor<BF16>& lat_down, Ort::Custom::Tensor<BF16>& lat_gate) {
    CheckMixShapes("Dspine2GlueOadaptGate", ao.Shape(), w_down.Shape(), w_up.Shape());
    const auto& gh = w_gate_h.Shape();
    const auto& gu = w_gate_up.Shape();
    const auto& st = stats.Shape();
    if (gh.size() != 2 || gh[0] != kGateCols || gh[1] != kHidden || gu.size() != 2 || gu[0] != kHidden ||
        gu[1] != kGateCols || st.size() != 2 || st[0] != kRows || st[1] != 32 || go.Shape() != ao.Shape() ||
        hn_conv.Shape() != ao.Shape())
      throw std::invalid_argument("Dspine2GlueOadaptGate: bad gate shapes");
    MixDownParams d{};
    d.ao = Ptr(ao);
    d.hn_conv = Ptr(hn_conv);
    d.stats = stats.Data();
    d.w_down = Ptr(w_down);
    d.w_gate_h = Ptr(w_gate_h);
    d.w_gate_s = w_gate_s.Data();
    d.b_gate_s = b_gate_s.Data();
    d.lat_down = Alloc(lat_down, {kRows, kDownCols});
    d.lat_gate = Alloc(lat_gate, {kRows, kGateCols});
    MixUpParams u{};
    u.ao = Ptr(ao);
    u.go = Ptr(go);
    u.lat_down = d.lat_down;
    u.lat_gate = d.lat_gate;
    u.w_up = Ptr(w_up);
    u.w_gate_up = Ptr(w_gate_up);
    u.gate_base = gate_base.Data();
    u.out = Alloc(out, {kRows, kHidden});
    const cudaStream_t stream = Stream(context);
    Launch(MixDownKernel<true>, kDownCtas + kGateCtas, kThreads, stream, d);
    Launch(MixUpKernel<true>, kHidden / kUpCols, kThreads, stream, u);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GlueOadapt>("Dspine2GlueOadapt", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<GlueOadaptGate>("Dspine2GlueOadaptGate", kProvider));

}  // namespace glue
}  // namespace
}  // namespace dspine2
