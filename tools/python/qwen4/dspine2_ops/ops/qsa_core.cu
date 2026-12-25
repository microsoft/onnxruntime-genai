// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2QsaCore (region `qsa`): the attention of one QSA reader layer over the INT8 target KV cache.
//
// Inputs: qkv [rows, 9216] BF16 (the projection GEMM output: q (16 heads x [256 q | 256 gate]) then k, v of the two KV heads;
// the kv part is read from row `kv_row`..+6), pos_list [5, 2048] int32 / counts [5] int32 (Dspine2QsaPrepare), committed
// [1] int64, inv_freq [32], the INT8 cache key / value [1, 2, capacity, 256] and the layer constants.
// Outputs: out [7, 4096] BF16 (the gated attention output, input of o_proj), stats [7, 32] FP32 and `partials`, the scratch
// of the split-KV reduction.
//
// Kernel 1 (grid (33, 2, 2), 256 threads: per KV head one block-key CTA (x = 0, z = 0) and 32 history chunks of 64 keys, each
// chunk handled by 2 CTAs (z) that take 32 of the 56 queries each):
//   * every CTA prepares the queries it needs (rmsnorm -> BF16, rotary -> BF16, scale -> BF16, exactly the rounding points of
//     the reference; two rows per warp iteration, the preparation is latency bound);
//   * history CTAs: the INT8 keys and values of the chunk are gathered by cp.async (two commit groups: S needs the keys only).
//     S = q' K^T on the tensor cores (mma.sync m16n8k16, FP16 operands, FP32 accumulation): the INT8 keys are converted
//     exactly, q' = q * 0.0625 * key_scale is split into an FP16 high and low part (about 22 bits). Warp = (query tile of 16,
//     16 keys); the scores go through shared memory, every warp softmaxes the 64 keys of its tile and multiplies P (FP16)
//     with the INT8 values of its 64 head dims (ldmatrix.trans + exact conversion), scaled by the value scale. Output: a
//     partial (max, sum, O[256]) per query;
//   * the block-key CTA does the same for the 7 BF16 keys of the block (causal) on the tensor cores: q is exact in FP16, so
//     S needs no split, P is split into an FP16 high and low part for the PV product.
// Kernel 2 combines the 33 partials of every (head, query), applies the attention sink and the output gate and writes the
// stats. It reads every slot without looking at the count: a history CTA past counts[layer] writes a partial of weight 0.
#include <cmath>

#include "common.h"

namespace dspine2 {
namespace {

constexpr int kKvHeads = 2;
constexpr int kGroup = 8;                      // query heads per KV head
constexpr int kRows = 7;
constexpr int kQueries = kRows * kGroup;       // 56 queries per KV head, query r = row * 8 + g
constexpr int kQPad = 64;                      // 4 MMA row tiles
constexpr int kDim = 256;
constexpr int kQHeads = kKvHeads * kGroup;
constexpr int kQkvWidth = 9216;
constexpr int kKvCol = kQHeads * 512;          // first column of the kv part of qkv
constexpr int kSlots = 2048;                   // capacity of the position list of a layer
constexpr int kChunk = 64;                     // history keys per CTA
constexpr int kSplits = kSlots / kChunk;
constexpr int kParts = kSplits + 1;            // slot 0: the block keys, slots 1..: history chunks
constexpr int kPartStride = 264;               // floats per partial: max, sum, 6 pad (32 B), O[256]
constexpr int kPartData = 8;                   // offset of O within a partial
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kQStride = 272;                  // halves per smem row of q' (544 B: conflict free 8-byte fragment loads)
constexpr int kKvStride = 272;                 // bytes per smem row of K / V
constexpr float kQScale = 256.0f;              // q' is scaled by 2^8 before the FP16 split (keeps the low part normal)
constexpr int kHalves = 2;                     // CTAs per history chunk: each takes 2 of the 4 query tiles (32 queries)
constexpr int kCtaQueries = kQPad / kHalves;
constexpr int kSStride = 72;                   // floats per smem row of S (64 keys + 8: conflict free float2 accesses)

constexpr int kSmemQ = 2 * kCtaQueries * kQStride * 2;
constexpr int kSmemKv = kChunk * kKvStride;
constexpr int kSmemS = kCtaQueries * kSStride * 4;
constexpr int kSmemAux = 2 * kRows * 32 * 4 + kChunk * 4;
constexpr int kSmemBytes = kSmemQ + 2 * kSmemKv + kSmemS + kSmemAux;
constexpr int kSmemBlock = kQPad * kQStride * 2 + 2 * 8 * kQStride * 2 + 2 * kRows * 32 * 4;
static_assert(kSmemBytes >= kSmemBlock, "the block-key CTA uses the same dynamic shared memory");

struct QsaArgs {
  const __nv_bfloat16* qkv;
  const int32_t* pos_list;
  const int32_t* counts;
  const int64_t* committed;
  const float* inv_freq;
  const int8_t* key;
  const int8_t* value;
  const float* q_norm;
  const float* k_norm;
  const float* q_scale;
  const float* k_scale;
  const float* v_scale;
  float* partials;
  int layer;
  int kv_row;
  int64_t capacity;
  float eps;
};

// ---- PTX helpers ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t SmemAddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void CpAsync16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(SmemAddr(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void CpAsyncCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void Mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void LdmatrixX4Trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(SmemAddr(p))
               : "memory");
}

__device__ __forceinline__ uint32_t SubHalf2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("sub.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t PackHalf2(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// An INT8 -> FP16 conversion without a convert instruction: flipping the sign bit of every byte gives x + 128 in
// [0, 255], the halves 0x64xx are 1024 + xx exactly, and 1152 is subtracted.
constexpr uint32_t kBias1152 = 0x64806480u;
constexpr uint32_t kExp1024 = 0x64646464u;

// bytes (0, 1) and (2, 3) of w as two half2
__device__ __forceinline__ void Int8ToHalf(uint32_t w, uint32_t& lo, uint32_t& hi) {
  w ^= 0x80808080u;
  lo = SubHalf2(__byte_perm(w, kExp1024, 0x4140), kBias1152);
  hi = SubHalf2(__byte_perm(w, kExp1024, 0x4342), kBias1152);
}

// bytes (0, 2) and (1, 3) of w as two half2
__device__ __forceinline__ void Int8ToHalfEvenOdd(uint32_t w, uint32_t& even, uint32_t& odd) {
  w ^= 0x80808080u;
  even = SubHalf2(__byte_perm(w, kExp1024, 0x4240), kBias1152);
  odd = SubHalf2(__byte_perm(w, kExp1024, 0x4341), kBias1152);
}

// ---- query / key preparation ------------------------------------------------------------------------------------
// The rotary tables of the 7 rows: angle = (committed + row) * inv_freq, accurate sincos like torch's cos / sin.
__device__ __forceinline__ void FillCosSin(const QsaArgs& a, long long committed, float* cos_table, float* sin_table) {
  const int tid = threadIdx.x;
  if (tid < kRows * 32) {
    const float angle = static_cast<float>(committed + (tid >> 5)) * a.inv_freq[tid & 31];
    sincosf(angle, &sin_table[tid], &cos_table[tid]);
  }
}

// the queries of this warp: r = warp + 8 * i (row i, query head 8 h + warp)
__device__ __forceinline__ uint4 LoadQueryRow(const QsaArgs& a, int h, int warp, int lane, int i) {
  return *reinterpret_cast<const uint4*>(a.qkv + static_cast<size_t>(i) * kQkvWidth + (h * kGroup + warp) * 512 + lane * 8);
}

// ---- lean batched query preparation: rmsnorm / rotary / scale of NQ rows at once, BF16 pairs packed ---------------------
__device__ __forceinline__ uint32_t PackBf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float BfLo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float BfHi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

__device__ __forceinline__ void LoadVec8(const float* p, float (&v)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// rmsnorm * w (BF16) and rotary (dims 0..63, BF16) of NQ head rows (lane l holds the dims 8l..8l+7 of each); the
// products are not contracted into FMAs, the reference rounds every operation.
template <int NQ>
__device__ __forceinline__ void NormRotateRows(const uint4 (&raw)[NQ], int lane, const float (&w)[NQ][8],
                                               const float* (&cos_row)[NQ], const float* (&sin_row)[NQ], float eps,
                                               uint32_t (&out)[NQ][4]) {
  float v[NQ][8];
  float sum[NQ];
#pragma unroll
  for (int qi = 0; qi < NQ; ++qi) {
    const uint32_t words[4] = {raw[qi].x, raw[qi].y, raw[qi].z, raw[qi].w};
    sum[qi] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[qi][2 * i] = BfLo(words[i]);
      v[qi][2 * i + 1] = BfHi(words[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[qi] = fmaf(v[qi][i], v[qi][i], sum[qi]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) sum[qi] += __shfl_xor_sync(0xffffffffu, sum[qi], offset);
  }
  uint32_t n[NQ][4];
  uint32_t other[NQ][4];
#pragma unroll
  for (int qi = 0; qi < NQ; ++qi) {
    const float inv = rsqrtf(sum[qi] * (1.0f / kDim) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      n[qi][i] = PackBf16(__fmul_rn(__fmul_rn(v[qi][2 * i], inv), w[qi][2 * i]),
                          __fmul_rn(__fmul_rn(v[qi][2 * i + 1], inv), w[qi][2 * i + 1]));
      other[qi][i] = __shfl_xor_sync(0xffffffffu, n[qi][i], 4);
      out[qi][i] = n[qi][i];
    }
  }
  if (lane < 8) {
    const int d0 = (lane & 3) * 8;
    const bool first = lane < 4;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
      const float4 c0 = *reinterpret_cast<const float4*>(cos_row[qi] + d0);
      const float4 c1 = *reinterpret_cast<const float4*>(cos_row[qi] + d0 + 4);
      const float4 s0 = *reinterpret_cast<const float4*>(sin_row[qi] + d0);
      const float4 s1 = *reinterpret_cast<const float4*>(sin_row[qi] + d0 + 4);
      const float c[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      const float s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float nv = e == 0 ? BfLo(n[qi][i]) : BfHi(n[qi][i]);
          const float ov = e == 0 ? BfLo(other[qi][i]) : BfHi(other[qi][i]);
          const float cn = __fmul_rn(nv, c[2 * i + e]);
          const float sn = __fmul_rn(ov, s[2 * i + e]);
          r[e] = first ? __fsub_rn(cn, sn) : __fadd_rn(cn, sn);
        }
        out[qi][i] = PackBf16(r[0], r[1]);
      }
    }
  }
}

// BF16 pairs times the per head q_scale, rounded to BF16
__device__ __forceinline__ void ScaleRow(uint32_t (&q)[4], const float (&s)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = PackBf16(__fmul_rn(BfLo(q[i]), s[2 * i]), __fmul_rn(BfHi(q[i]), s[2 * i + 1]));
}

// q' = q * 0.0625 * key_scale * 2^8 split into FP16 high and low parts (ks16 = key_scale * 16), stored for query r
__device__ __forceinline__ void StoreQueryHalves(const uint32_t (&q)[4], const float (&ks16)[8], __half* sQh, __half* sQl,
                                                 int r, int lane) {
  uint32_t hi[4], lo[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float x0 = BfLo(q[e]) * ks16[2 * e];
    const float x1 = BfHi(q[e]) * ks16[2 * e + 1];
    const uint32_t packed = PackHalf2(x0, x1);
    const __half2 back = *reinterpret_cast<const __half2*>(&packed);
    hi[e] = packed;
    lo[e] = PackHalf2(x0 - __low2float(back), x1 - __high2float(back));
  }
  *reinterpret_cast<uint4*>(sQh + r * kQStride + lane * 8) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
  *reinterpret_cast<uint4*>(sQl + r * kQStride + lane * 8) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
}

// ---- the block-key partial: the 7 BF16 keys of the block (causal) on the tensor cores ------------------------------------
// q is exact in FP16 (BF16 has 8 significant bits), so S = (q K^T) / 16 needs no split; P = exp(S - max) is split into an
// FP16 high and low part for the PV product (about 22 bits). The partial is stored un-normalised, without value scale.
__device__ __forceinline__ void Mma1688(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

// the raw head row of item `it` of a warp: its query rows 0..6, then (warps 0..6) the key row `warp` of the block
__device__ __forceinline__ uint4 LoadBlockItem(const QsaArgs& a, int h, int warp, int lane, int it) {
  if (it < kRows) return LoadQueryRow(a, h, warp, lane, it);
  const int j = warp < kRows ? warp : kRows - 1;
  return *reinterpret_cast<const uint4*>(a.qkv + static_cast<size_t>(a.kv_row + j) * kQkvWidth + kKvCol + h * kDim + lane * 8);
}

__device__ __forceinline__ void StoreHalves(const uint32_t (&q)[4], __half* dst) {
  *reinterpret_cast<uint4*>(dst) = make_uint4(PackHalf2(BfLo(q[0]), BfHi(q[0])), PackHalf2(BfLo(q[1]), BfHi(q[1])),
                                              PackHalf2(BfLo(q[2]), BfHi(q[2])), PackHalf2(BfLo(q[3]), BfHi(q[3])));
}

__device__ void BlockKeyPart(const QsaArgs& a, int h, long long committed, unsigned char* smem) {
  __half* sQ = reinterpret_cast<__half*>(smem);   // [64][272] q
  __half* sK = sQ + kQPad * kQStride;             // [8][272] keys, row 7 zero
  __half* sV = sK + 8 * kQStride;                 // [8][272] values, row 7 zero
  float* sCos = reinterpret_cast<float*>(sV + 8 * kQStride);
  float* sSin = sCos + kRows * 32;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  float wq[8], wk[8], qsc[8];
  LoadVec8(a.q_norm + lane * 8, wq);
  LoadVec8(a.k_norm + lane * 8, wk);
  LoadVec8(a.q_scale + (h * kGroup + warp) * kDim + lane * 8, qsc);
  uint4 cur[2] = {LoadBlockItem(a, h, warp, lane, 0), LoadBlockItem(a, h, warp, lane, 1)};
  if (warp < kRows) {
    const uint4 vraw = *reinterpret_cast<const uint4*>(
        a.qkv + static_cast<size_t>(a.kv_row + warp) * kQkvWidth + kKvCol + (kKvHeads + h) * kDim + lane * 8);
    const uint32_t v[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
    StoreHalves(v, sV + warp * kQStride + lane * 8);
  } else {
    *reinterpret_cast<uint4*>(sK + 7 * kQStride + lane * 8) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(sV + 7 * kQStride + lane * 8) = make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < (kQPad - kQueries) * kQStride / 2; i += kThreads) {
    reinterpret_cast<uint32_t*>(sQ + kQueries * kQStride)[i] = 0u;
  }
  FillCosSin(a, committed, sCos, sSin);
  __syncthreads();

  // 8 items per warp, two at a time: the 7 query rows, then the key row of the warp (warp 7 has none)
#pragma unroll 1
  for (int p = 0; p < 4; ++p) {
    const bool key1 = p == 3;
    const uint4 next[2] = {LoadBlockItem(a, h, warp, lane, 2 * p + 2 < 8 ? 2 * p + 2 : 7),
                           LoadBlockItem(a, h, warp, lane, 2 * p + 3 < 8 ? 2 * p + 3 : 7)};
    const int krow = warp < kRows ? warp : kRows - 1;
    const int row1 = key1 ? krow : 2 * p + 1;
    float w[2][8], sc[2][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w[0][i] = wq[i];
      w[1][i] = key1 ? wk[i] : wq[i];
      sc[0][i] = qsc[i];
      sc[1][i] = key1 ? 1.0f : qsc[i];
    }
    const float* cos_row[2] = {sCos + 2 * p * 32, sCos + row1 * 32};
    const float* sin_row[2] = {sSin + 2 * p * 32, sSin + row1 * 32};
    uint32_t q[2][4];
    NormRotateRows<2>(cur, lane, w, cos_row, sin_row, a.eps, q);
    ScaleRow(q[0], sc[0]);
    ScaleRow(q[1], sc[1]);
    cur[0] = next[0];
    cur[1] = next[1];
    StoreHalves(q[0], sQ + (warp + kWarps * (2 * p)) * kQStride + lane * 8);
    if (!key1) {
      StoreHalves(q[1], sQ + (warp + kWarps * (2 * p + 1)) * kQStride + lane * 8);
    } else if (warp < kRows) {
      StoreHalves(q[1], sK + warp * kQStride + lane * 8);
    }
  }
  __syncthreads();

  // warp = (query tile mt, value half kh): both halves compute the same S, kh splits the head dim of the PV product
  const int mt = warp & 3;
  const int kh = warp >> 2;
  const int g = lane >> 2;
  const int t = lane & 3;
  float sa[4] = {0.f, 0.f, 0.f, 0.f};
  float sb[4] = {0.f, 0.f, 0.f, 0.f};
  const __half* qp = sQ + (mt * 16 + g) * kQStride + 4 * t;
  const __half* kp = sK + g * kQStride + 4 * t;
#pragma unroll
  for (int ks = 0; ks < 16; ++ks) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(qp + 16 * ks);
    const uint2 a1 = *reinterpret_cast<const uint2*>(qp + 8 * kQStride + 16 * ks);
    const uint2 b = *reinterpret_cast<const uint2*>(kp + 16 * ks);
    Mma16816((ks & 1) ? sb : sa, a0.x, a1.x, a0.y, a1.y, b.x, b.y);
  }

  // key j is visible to the queries of the rows >= j
  const int r0 = mt * 16 + g;
  float s[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int key = 2 * t + (c & 1);
    const int row = r0 + 8 * (c >> 1);
    s[c] = key <= (row >> 3) ? (sa[c] + sb[c]) * 0.0625f : -INFINITY;
  }
  float m0 = fmaxf(s[0], s[1]);
  float m1 = fmaxf(s[2], s[3]);
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
  const float p0 = expf(s[0] - m0), p1 = expf(s[1] - m0), p2 = expf(s[2] - m1), p3 = expf(s[3] - m1);
  float l0 = p0 + p1;
  float l1 = p2 + p3;
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const uint32_t ph0 = PackHalf2(p0, p1);
  const uint32_t ph1 = PackHalf2(p2, p3);
  const __half2 hh0 = *reinterpret_cast<const __half2*>(&ph0);
  const __half2 hh1 = *reinterpret_cast<const __half2*>(&ph1);
  const uint32_t pl0 = PackHalf2(p0 - __low2float(hh0), p1 - __high2float(hh0));
  const uint32_t pl1 = PackHalf2(p2 - __low2float(hh1), p3 - __high2float(hh1));

  uint32_t bv[4][4];
#pragma unroll
  for (int ng = 0; ng < 4; ++ng) {
    LdmatrixX4Trans(bv[ng], sV + (lane & 7) * kQStride + kh * 128 + 32 * ng + 8 * (lane >> 3));
  }
  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    Mma1688(o[nt], ph0, ph1, bv[nt >> 2][nt & 3]);
  }
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) Mma1688(o[nt], pl0, pl1, bv[nt >> 2][nt & 3]);

  float* out0 = a.partials + (static_cast<size_t>(h) * kQueries + r0) * kParts * kPartStride;
  float* out1 = out0 + static_cast<size_t>(8) * kParts * kPartStride;
  const bool has1 = r0 + 8 < kQueries;
  if (kh == 0 && t == 0) {
    *reinterpret_cast<float2*>(out0) = make_float2(m0, l0);
    if (has1) *reinterpret_cast<float2*>(out1) = make_float2(m1, l1);
  }
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int d = kh * 128 + 8 * nt + 2 * t;
    *reinterpret_cast<float2*>(out0 + kPartData + d) = make_float2(o[nt][0], o[nt][1]);
    if (has1) *reinterpret_cast<float2*>(out1 + kPartData + d) = make_float2(o[nt][2], o[nt][3]);
  }
}

// ---- kernel 1: block-key CTA (blockIdx.x == 0, z == 0) and history CTAs --------------------------------------------------
__global__ void __launch_bounds__(kThreads, 1) QsaAttnKernel(const QsaArgs a) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int h = blockIdx.y;
  const int qhalf = blockIdx.z;  // history CTAs: the query tiles 2 qhalf, 2 qhalf + 1 (queries 32 qhalf .. 32 qhalf + 31)
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long committed = a.committed[0];
  if (blockIdx.x == 0) {
    if (qhalf == 0) BlockKeyPart(a, h, committed, smem);
    return;
  }
  const int split = blockIdx.x - 1;
  // the position of this thread's key row, read without waiting for the count (unused when the row is past the count)
  const int pos_spec = tid < kChunk ? a.pos_list[a.layer * kSlots + split * kChunk + tid] : 0;
  const int count = a.counts[a.layer];
  int n_valid = count - split * kChunk;
  n_valid = n_valid < 0 ? 0 : (n_valid > kChunk ? kChunk : n_valid);
  if (n_valid == 0) {
    // an empty chunk is a partial of weight 0: the combine kernel reads every slot, without waiting for the count
    const int nq = qhalf == 0 ? kQPad / kHalves : kQueries - kQPad / kHalves;
    float* empty = a.partials + (static_cast<size_t>(h) * kQueries + qhalf * (kQPad / kHalves)) * kParts * kPartStride +
                   static_cast<size_t>(blockIdx.x) * kPartStride;
    for (int i = tid; i < nq * (kDim / 4); i += kThreads) {
      *reinterpret_cast<float4*>(empty + static_cast<size_t>(i / (kDim / 4)) * kParts * kPartStride + kPartData +
                                 4 * (i % (kDim / 4))) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < nq) {
      *reinterpret_cast<float2*>(empty + static_cast<size_t>(tid) * kParts * kPartStride) = make_float2(-INFINITY, 0.f);
    }
    return;
  }

  __half* sQh = reinterpret_cast<__half*>(smem);
  __half* sQl = sQh + kCtaQueries * kQStride;
  int8_t* sK = reinterpret_cast<int8_t*>(sQl + kCtaQueries * kQStride);
  int8_t* sV = sK + kSmemKv;
  float* sS = reinterpret_cast<float*>(sV + kSmemKv);
  float* sCos = sS + kCtaQueries * kSStride;
  float* sSin = sCos + kRows * 32;
  int* sPos = reinterpret_cast<int*>(sSin + kRows * 32);

  // per-lane constants of the query preparation (all rows of a warp share the query head 8 h + warp)
  float wq[2][8], qsc[8], ks16[8];
  LoadVec8(a.q_norm + lane * 8, wq[0]);
  LoadVec8(a.q_scale + (h * kGroup + warp) * kDim + lane * 8, qsc);
  LoadVec8(a.k_scale + h * kDim + lane * 8, ks16);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    wq[1][i] = wq[0][i];
    ks16[i] *= kQScale * 0.0625f;
  }
  uint4 qcur[2] = {LoadQueryRow(a, h, warp, lane, 4 * qhalf), LoadQueryRow(a, h, warp, lane, 4 * qhalf + 1)};
  if (tid < kChunk) sPos[tid] = tid < n_valid ? pos_spec : 0;
  FillCosSin(a, committed, sCos, sSin);
  __syncthreads();

  // K and V of the chunk as two copy groups: S needs K only
  const int64_t head_base = static_cast<int64_t>(h) * a.capacity;
  for (int i = tid; i < n_valid * 16; i += kThreads) {
    const int row = i >> 4;
    const int c = i & 15;
    CpAsync16(sK + row * kKvStride + c * 16, a.key + static_cast<size_t>(head_base + sPos[row]) * kDim + c * 16);
  }
  CpAsyncCommit();
  for (int i = tid; i < n_valid * 16; i += kThreads) {
    const int row = i >> 4;
    const int c = i & 15;
    CpAsync16(sV + row * kKvStride + c * 16, a.value + static_cast<size_t>(head_base + sPos[row]) * kDim + c * 16);
  }
  CpAsyncCommit();

  // q' of the 3 or 4 rows of the warp that belong to this CTA, two rows at a time (a loop: the cold instruction cache is a
  // cost of its own). The last pair of the second half is row 6 twice: the copy fills the pad queries of the last tile.
#pragma unroll 1
  for (int p = 2 * qhalf; p < 2 * qhalf + 2; ++p) {
    const int row[2] = {2 * p, 2 * p + 1 < kRows ? 2 * p + 1 : kRows - 1};
    const int nrow[2] = {2 * p + 2 < kRows ? 2 * p + 2 : kRows - 1, 2 * p + 3 < kRows ? 2 * p + 3 : kRows - 1};
    const uint4 qnext[2] = {LoadQueryRow(a, h, warp, lane, nrow[0]), LoadQueryRow(a, h, warp, lane, nrow[1])};
    const float* cos_row[2] = {sCos + row[0] * 32, sCos + row[1] * 32};
    const float* sin_row[2] = {sSin + row[0] * 32, sSin + row[1] * 32};
    uint32_t q[2][4];
    NormRotateRows<2>(qcur, lane, wq, cos_row, sin_row, a.eps, q);
    ScaleRow(q[0], qsc);
    ScaleRow(q[1], qsc);
    qcur[0] = qnext[0];
    qcur[1] = qnext[1];
    StoreQueryHalves(q[0], ks16, sQh, sQl, warp + kWarps * (2 * p - 4 * qhalf), lane);
    StoreQueryHalves(q[1], ks16, sQh, sQl, warp + kWarps * (2 * p + 1 - 4 * qhalf), lane);
  }
  CpAsyncWait<1>();  // the keys
  __syncthreads();

  // warp = (query tile lt of this CTA, key block c of 16 keys): S = q' K^T of 16 queries x 16 keys, an FP16 high and low
  // part of q' (two key tiles of 8)
  const int lt = warp >> 2;
  const int c = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  float s[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[j][e] = -INFINITY;
  if (16 * c < n_valid) {
    float acc_h[2][4];
    float acc_l[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc_h[j][e] = acc_l[j][e] = 0.f;
    const __half* qh = sQh + (lt * 16 + g) * kQStride + 4 * t;
    const __half* ql = sQl + (lt * 16 + g) * kQStride + 4 * t;
    const int8_t* kp = sK + (16 * c + g) * kKvStride + 4 * t;
#pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      const uint2 h0 = *reinterpret_cast<const uint2*>(qh + 16 * ks);
      const uint2 h1 = *reinterpret_cast<const uint2*>(qh + 8 * kQStride + 16 * ks);
      const uint2 l0v = *reinterpret_cast<const uint2*>(ql + 16 * ks);
      const uint2 l1v = *reinterpret_cast<const uint2*>(ql + 8 * kQStride + 16 * ks);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(kp + j * 8 * kKvStride + 16 * ks);
        uint32_t b0, b1;
        Int8ToHalf(w, b0, b1);
        Mma16816(acc_h[j], h0.x, h1.x, h0.y, h1.y, b0, b1);
        Mma16816(acc_l[j], l0v.x, l1v.x, l0v.y, l1v.y, b0, b1);
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * c + j * 8 + 2 * t + (e & 1);
        if (key < n_valid) s[j][e] = (acc_h[j][e] + acc_l[j][e]) * (1.0f / kQScale);
      }
  }
  // the scores of the tile (16 queries x 64 keys) go through shared memory: every warp of the tile needs all of them
  float* srow0 = sS + (lt * 16 + g) * kSStride + 16 * c + 2 * t;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    *reinterpret_cast<float2*>(srow0 + 8 * j) = make_float2(s[j][0], s[j][1]);
    *reinterpret_cast<float2*>(srow0 + 8 * j + 8 * kSStride) = make_float2(s[j][2], s[j][3]);
  }
  float4 vs[4];  // the value scales of the head dims of this warp
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    vs[q] = __ldg(reinterpret_cast<const float4*>(a.v_scale + h * kDim + 16 * (4 * c + q) + 4 * t));
  }
  CpAsyncWait<0>();  // the values
  __syncthreads();

  // softmax over the 64 keys of the chunk (every warp of the tile computes it for its own P fragments)
  float sv[8][4];
  float mx0 = -INFINITY, mx1 = -INFINITY;
  const float* sread0 = sS + (lt * 16 + g) * kSStride + 2 * t;
#pragma unroll
  for (int jj = 0; jj < 8; ++jj) {
    const float2 x = *reinterpret_cast<const float2*>(sread0 + 8 * jj);
    const float2 y = *reinterpret_cast<const float2*>(sread0 + 8 * jj + 8 * kSStride);
    sv[jj][0] = x.x;
    sv[jj][1] = x.y;
    sv[jj][2] = y.x;
    sv[jj][3] = y.y;
    mx0 = fmaxf(mx0, fmaxf(x.x, x.y));
    mx1 = fmaxf(mx1, fmaxf(y.x, y.y));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float ms0 = mx0 == -INFINITY ? 0.f : mx0;
  const float ms1 = mx1 == -INFINITY ? 0.f : mx1;
  float l0 = 0.f, l1 = 0.f;
  uint32_t pa[4][4];
#pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    float p[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      p[j][0] = __expf(sv[2 * bi + j][0] - ms0);
      p[j][1] = __expf(sv[2 * bi + j][1] - ms0);
      p[j][2] = __expf(sv[2 * bi + j][2] - ms1);
      p[j][3] = __expf(sv[2 * bi + j][3] - ms1);
      l0 += p[j][0] + p[j][1];
      l1 += p[j][2] + p[j][3];
    }
    pa[bi][0] = PackHalf2(p[0][0], p[0][1]);
    pa[bi][1] = PackHalf2(p[0][2], p[0][3]);
    pa[bi][2] = PackHalf2(p[1][0], p[1][1]);
    pa[bi][3] = PackHalf2(p[1][2], p[1][3]);
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

  // O = P V for the 64 head dims 64 c .. 64 c + 63 of the warp: B fragments from the INT8 values by ldmatrix.trans (byte
  // pairs of two keys), even / odd head dims as separate n tiles
  float o[4][2][4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int k = 0; k < 4; ++k) o[p][e][k] = 0.f;
#pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    if (16 * bi < n_valid) {
      const int8_t* vp = sV + (bi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * kKvStride + 16 * (lane >> 4) + 64 * c;
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        uint32_t r[4];
        LdmatrixX4Trans(r, vp + 32 * pp);
        uint32_t be0, bo0, be1, bo1;
        Int8ToHalfEvenOdd(r[0], be0, bo0);
        Int8ToHalfEvenOdd(r[1], be1, bo1);
        Mma16816(o[2 * pp][0], pa[bi][0], pa[bi][1], pa[bi][2], pa[bi][3], be0, be1);
        Mma16816(o[2 * pp][1], pa[bi][0], pa[bi][1], pa[bi][2], pa[bi][3], bo0, bo1);
        Int8ToHalfEvenOdd(r[2], be0, bo0);
        Int8ToHalfEvenOdd(r[3], be1, bo1);
        Mma16816(o[2 * pp + 1][0], pa[bi][0], pa[bi][1], pa[bi][2], pa[bi][3], be0, be1);
        Mma16816(o[2 * pp + 1][1], pa[bi][0], pa[bi][1], pa[bi][2], pa[bi][3], bo0, bo1);
      }
    }
  }

  // the partial of query r: (max, sum, 6 pad, O[256] times the value scale), 32 B aligned
  const int r0 = (2 * qhalf + lt) * 16 + g;
  const bool has1 = r0 + 8 < kQueries;
  float* out0 = a.partials + (static_cast<size_t>(h) * kQueries + r0) * kParts * kPartStride +
                static_cast<size_t>(blockIdx.x) * kPartStride;
  float* out1 = out0 + static_cast<size_t>(8) * kParts * kPartStride;
  if (c == 0 && t == 0) {
    *reinterpret_cast<float2*>(out0) = make_float2(mx0, l0);
    if (has1) *reinterpret_cast<float2*>(out1) = make_float2(mx1, l1);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int d0 = 16 * (4 * c + q) + 4 * t;
    *reinterpret_cast<float4*>(out0 + kPartData + d0) =
        make_float4(o[q][0][0] * vs[q].x, o[q][1][0] * vs[q].y, o[q][0][1] * vs[q].z, o[q][1][1] * vs[q].w);
    if (has1) {
      *reinterpret_cast<float4*>(out1 + kPartData + d0) =
          make_float4(o[q][0][2] * vs[q].x, o[q][1][2] * vs[q].y, o[q][0][3] * vs[q].z, o[q][1][3] * vs[q].w);
    }
  }
}

// ---- kernel 2: combine the partials of every (head, query) -------------------------------------------------------------
constexpr int kCombineThreads = kDim / 2;

__global__ void __launch_bounds__(kCombineThreads)
    QsaCombineKernel(const float* __restrict__ partials, const __nv_bfloat16* __restrict__ qkv,
                     const float* __restrict__ sink, __nv_bfloat16* __restrict__ out, float* __restrict__ stats) {
  const int r = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int row = r >> 3;
  const int hq = h * kGroup + (r & 7);
  const float* base = partials + static_cast<size_t>(h * kQueries + r) * kParts * kPartStride;
  // slot 0 holds the block keys, slot 1 + c the history chunk c (an empty chunk is a partial of weight 0, see the attention
  // kernel): every slot is read at once, the loads that do not depend on the partials are issued first as well
  const float sink_v = sink[hq];
  const __nv_bfloat162 gate =
      *reinterpret_cast<const __nv_bfloat162*>(qkv + static_cast<size_t>(row) * kQkvWidth + hq * 512 + kDim + 2 * tid);
  __shared__ float weights[kParts];
  __shared__ float total[2];  // global max, scaled sum

  float2 head0 = make_float2(-INFINITY, 0.f);
  float2 head1 = make_float2(-INFINITY, 0.f);
  if (tid < 32) {
    head0 = __ldcg(reinterpret_cast<const float2*>(base + tid * kPartStride));
    if (tid + 32 < kParts) head1 = __ldcg(reinterpret_cast<const float2*>(base + (tid + 32) * kPartStride));
  }
  float2 vals[kParts];
#pragma unroll
  for (int s = 0; s < kParts; ++s) {
    vals[s] = __ldcg(reinterpret_cast<const float2*>(base + s * kPartStride + kPartData + 2 * tid));
  }
  if (tid < 32) {
    const float peak = WarpMax(fmaxf(head0.x, head1.x));
    const float w0 = head0.x == -INFINITY ? 0.f : expf(head0.x - peak);
    const float w1 = head1.x == -INFINITY ? 0.f : expf(head1.x - peak);
    const float sum = WarpSum(w0 * head0.y + w1 * head1.y);
    weights[tid] = w0;
    if (tid + 32 < kParts) weights[tid + 32] = w1;
    if (tid == 0) {
      total[0] = peak;
      total[1] = sum;
    }
  }
  __syncthreads();
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int s = 0; s < kParts; ++s) {
    a0 = fmaf(weights[s], vals[s].x, a0);
    a1 = fmaf(weights[s], vals[s].y, a1);
  }
  const float peak = total[0];
  const float sum = total[1];
  const float denom = sum + expf(sink_v - peak);
  const float g0 = __bfloat162float(gate.x);
  const float g1 = __bfloat162float(gate.y);
  const float o0 = a0 / denom * (1.0f / (1.0f + expf(-g0)));
  const float o1 = a1 / denom * (1.0f / (1.0f + expf(-g1)));
  *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * (kQHeads * kDim) + hq * kDim + 2 * tid) =
      __floats2bfloat162_rn(o0, o1);
  if (tid == 0) {
    const float lse = peak + logf(sum);
    stats[row * 32 + hq] = 1.0f / (1.0f + expf(-(sink_v - lse)));
    stats[row * 32 + kQHeads + hq] = tanhf(0.1f * lse);
  }
}

struct QsaCore {
  QsaCore(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    layer_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("layer"));
    kv_row_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("kv_row"));
    epsilon_ = kernel_info.GetAttribute<float>("epsilon");
    DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(QsaAttnKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& qkv,
               const Ort::Custom::Tensor<int32_t>& pos_list, const Ort::Custom::Tensor<int32_t>& counts,
               const Ort::Custom::Tensor<int64_t>& committed, const Ort::Custom::Tensor<float>& inv_freq,
               const Ort::Custom::Tensor<int8_t>& key, const Ort::Custom::Tensor<int8_t>& value,
               const Ort::Custom::Tensor<float>& q_norm, const Ort::Custom::Tensor<float>& k_norm,
               const Ort::Custom::Tensor<float>& q_scale, const Ort::Custom::Tensor<float>& sink,
               const Ort::Custom::Tensor<float>& k_scale, const Ort::Custom::Tensor<float>& v_scale,
               Ort::Custom::Tensor<BF16>& out, Ort::Custom::Tensor<float>& stats, Ort::Custom::Tensor<float>& partials) {
    const auto& qkv_shape = qkv.Shape();
    const auto& key_shape = key.Shape();
    if (qkv_shape.size() != 2 || qkv_shape[1] != kQkvWidth || qkv_shape[0] < kv_row_ + kRows) {
      throw std::invalid_argument("Dspine2QsaCore: qkv must be [rows, 9216] with the kv rows present");
    }
    if (key_shape.size() != 4 || key_shape[1] != kKvHeads || key_shape[3] != kDim || value.Shape() != key_shape) {
      throw std::invalid_argument("Dspine2QsaCore: key / value must be [1, 2, capacity, 256]");
    }
    QsaArgs args;
    args.qkv = Ptr(qkv);
    args.pos_list = pos_list.Data();
    args.counts = counts.Data();
    args.committed = committed.Data();
    args.inv_freq = inv_freq.Data();
    args.key = key.Data();
    args.value = value.Data();
    args.q_norm = q_norm.Data();
    args.k_norm = k_norm.Data();
    args.q_scale = q_scale.Data();
    args.k_scale = k_scale.Data();
    args.v_scale = v_scale.Data();
    args.partials = partials.Allocate({kKvHeads, kQueries, kParts, kPartStride});
    args.layer = layer_;
    args.kv_row = kv_row_;
    args.capacity = key_shape[2];
    args.eps = epsilon_;
    __nv_bfloat16* out_data = Alloc(out, {kRows, kQHeads * kDim});
    float* stats_data = stats.Allocate({kRows, 2 * kQHeads});
    cudaStream_t stream = Stream(context);
    QsaAttnKernel<<<dim3(kParts, kKvHeads, kHalves), kThreads, kSmemBytes, stream>>>(args);
    QsaCombineKernel<<<dim3(kQueries, kKvHeads), kCombineThreads, 0, stream>>>(args.partials, args.qkv, sink.Data(),
                                                                               out_data, stats_data);
  }

  int layer_{};
  int kv_row_{};
  float epsilon_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<QsaCore>("Dspine2QsaCore", kProvider));

}  // namespace
}  // namespace dspine2
