// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The KV reader of a UBTree drafter: a draft layer that attends to rows of the target's INT8 sparse-attention KV cache and to
// the earlier rows of its own block, instead of keeping a cache of its own.
//
// UBTreeKvRows
//   aux [rows, width] BF16, cumulative [requests + 1] int32, past [requests] int32, kv_rows [8] int32, kv_base [requests] int32
//   -> positions [requests, layers, 2048] int32, counts [requests, layers + 1] int32, features [rows, id_column] BF16
//   The rows of aux are the target's features of the tokens a step committed. From column `id_column` on they hold the blocks
//   that the target's indexer selected, per reader layer 512 ids as id + 1 = hi * 256 + lo (hi, then lo). The ids of the last
//   committed row give the positions a layer reads: the first 1,536 selected tokens that are older than the last 512, then
//   those 512. A history of at most 2,048 tokens is read completely. counts[.., layers] is the committed length. After a tree
//   step the cache still holds the rows of the tree: accepted token i of the step is at past + kv_rows[i]. kv_base is the row
//   of the target's cache where the first KV head of a request begins (2 * capacity * its slot); it is part of `positions`.
//   `features` are the columns in front of the ids; as the drafter begins with them, this operator runs at the start of its
//   graph.
// UBTreeBlockIds
//   selection [batch * length, >= 2048] int32, the packed token list of the target's indexer, input_ids [batch, length] int64,
//   of which only the shape is read, -> ids [batch, length, 1024] BF16 for aux
// UBTreeKvAttention
//   qkv [8 * requests, 9216] BF16: 16 x [256 query | 256 output gate], then 2 x 256 keys and 2 x 256 values of the block rows
//   -> [8 * requests, 4096] BF16, the gated attention output. Queries and block keys are RMS-normalized and rotated in their first 64
//   channels. `sink` is the logit of an extra key with the value zero.
//
// Tensor cores of SM 8.0 (mma.sync) and 75 KB of shared memory per block, so it runs on every GPU from the RTX 30 series on.
// From SM 9.0 on the other kernels start while the one in front of them drains (programmatic dependent launch). The attention
// does not: its blocks would share the SMs that are free by then instead of having one each.
#include <cmath>

#include "common.h"
#include "glue_common.h"

namespace dspine2 {
namespace {

using glue::GridDependencyTrigger;
using glue::GridDependencyWait;

template <bool kEarly = true, typename... KernelArgs, typename... Args>
void Launch(void (*kernel)(KernelArgs...), dim3 grid, int block, size_t shared, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = dim3(block);
  config.dynamicSmemBytes = shared;
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = kEarly && glue::SupportsProgrammaticLaunch() ? 1 : 0;
  DSPINE2_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
}

constexpr int kRows = 8;  // rows of a draft block
constexpr int kKvHeads = 2;
constexpr int kGroup = 8;  // query heads per KV head
constexpr int kQueries = kRows * kGroup;
constexpr int kDim = 256;
constexpr int kRotary = 64;
constexpr int kQkvWidth = kKvHeads * kGroup * 2 * kDim + 2 * kKvHeads * kDim;
constexpr int kKvColumn = kKvHeads * kGroup * 2 * kDim;
constexpr int kSlots = 2048;
constexpr int kTile = 64;  // history keys per block
constexpr int kTiles = kSlots / kTile;
constexpr int kParts = kTiles + 1;  // part 0: the rows of the draft block
constexpr int kHalves = 2;          // blocks per tile, each with the queries of 4 rows
constexpr int kBlockQueries = kQueries / kHalves;
constexpr int kThreads = 256;
constexpr int kStride = kDim + 16;     // elements per shared row, so that an 8-byte access of 8 rows hits different banks
constexpr int kScoreStride = kTile + 8;
constexpr int kPartial = kDim + 8;     // floats of a partial: maximum, sum, padding, 256 values
constexpr float kUp = 256.0f;          // keeps scaled queries in the normal range of FP16

constexpr int kSharedQuery = kBlockQueries * kStride * 2;
constexpr int kSharedKv = kTile * kStride;
constexpr int kSharedScores = kBlockQueries * kScoreStride * 4;
constexpr int kSharedAngles = 2 * kRows * 32 * 4;
constexpr int kSharedBytes = kSharedQuery + 2 * kSharedKv + kSharedScores + kSharedAngles + kTile * 4;
static_assert(kSharedBytes < 99 * 1024, "GeForce GPUs allow 99 KB of dynamic shared memory");

struct Args {
  const __nv_bfloat16* qkv;
  const int32_t* positions;
  const int32_t* counts;
  const int32_t* committed;
  const int8_t* key;
  const int8_t* value;
  const float* q_norm;
  const float* k_norm;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  float* partials;  // [requests, kv heads, queries, parts, kPartial]
  int64_t capacity;
  float eps;
  int layers;  // of positions [requests, layers, kSlots] and counts [requests, layers + 1]

  __device__ void SelectRequest(int request) {
    qkv += static_cast<size_t>(request) * kRows * kQkvWidth;
    positions += static_cast<size_t>(request) * layers * kSlots;
    counts += request * (layers + 1);
    committed += request * (layers + 1);
    partials += static_cast<size_t>(request) * kKvHeads * kQueries * kParts * kPartial;
  }
};

__device__ __forceinline__ uint32_t Smem(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void Copy16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(Smem(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void CommitCopies() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void WaitCopies() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void Mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void LoadTransposed(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(Smem(p))
               : "memory");
}

// One 16-byte store. The compiler splits an assignment to a float4 into four, and each writes a part of a memory sector.
__device__ __forceinline__ void Store4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

__device__ __forceinline__ uint32_t SubHalf2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("sub.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t PackHalf(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Two INT8 values as FP16 without a convert instruction: with its sign bit flipped a byte is x + 128, the half 0x64xx is
// 1024 + xx, and 1152 is subtracted.
template <uint32_t kSelect>
__device__ __forceinline__ uint32_t BytesToHalf(uint32_t w) {
  return SubHalf2(__byte_perm(w ^ 0x80808080u, 0x64646464u, kSelect), 0x64806480u);
}

// 8 channels of a head row: RMS norm times weight, then the rotation of the first 64 channels. `lane` holds the channels
// 8 lane .. 8 lane + 7.
__device__ __forceinline__ void NormRotate(uint4 raw, const float (&weight)[8], const float* cos_row, const float* sin_row,
                                           float eps, int lane, float (&x)[8]) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t w = words[i >> 1];
    x[i] = __uint_as_float((i & 1) ? (w & 0xFFFF0000u) : (w << 16));
    sum = fmaf(x[i], x[i], sum);
  }
  const float inv = rsqrtf(WarpSum(sum) * (1.0f / kDim) + eps);
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= inv * weight[i];
  float other[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], kRotary / 2 / 8);
  if (lane < kRotary / 8) {
    const int column = (lane & 3) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float c = cos_row[column + i], s = sin_row[column + i];
      x[i] = lane < 4 ? x[i] * c - other[i] * s : x[i] * c + other[i] * s;
    }
  }
}

__device__ __forceinline__ uint4 LoadRow(const __nv_bfloat16* src, int lane) {
  return __ldcg(reinterpret_cast<const uint4*>(src + lane * 8));
}

__device__ __forceinline__ void Load8(const float* p, float (&v)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __ldg(p + i);
}

__device__ __forceinline__ const __nv_bfloat16* QueryRow(const Args& a, int head, int row) {
  return a.qkv + static_cast<size_t>(row) * kQkvWidth + head * 2 * kDim;
}

__device__ __forceinline__ float* Partial(const Args& a, int h, int query, int part) {
  return a.partials + ((static_cast<size_t>(h) * kQueries + query) * kParts + part) * kPartial;
}

// Part 0: the keys of the block. Row r sees the rows 0 .. r. 32 queries x 8 keys need no tensor cores. The loads come first,
// so that their latencies overlap.
__device__ void BlockRows(const Args& a, int h, int half, unsigned char* smem) {
  constexpr int kHalfRows = kRows / kHalves;
  float* cos_table = reinterpret_cast<float*>(smem);
  float* sin_table = cos_table + kRows * 32;
  float* keys = sin_table + kRows * 32;             // [8][256]
  float* scores = keys + kRows * kDim;              // [32][8]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint4 raw_q[kHalfRows];
#pragma unroll
  for (int i = 0; i < kHalfRows; ++i) raw_q[i] = LoadRow(QueryRow(a, h * kGroup + warp, half * kHalfRows + i), lane);
  const uint4 raw_k = LoadRow(a.qkv + static_cast<size_t>(warp) * kQkvWidth + kKvColumn + h * kDim, lane);
  const __nv_bfloat16* values = a.qkv + kKvColumn + (kKvHeads + h) * kDim + tid;
  __nv_bfloat16 raw_v[kRows];
#pragma unroll
  for (int key = 0; key < kRows; ++key) raw_v[key] = __ldcg(values + static_cast<size_t>(key) * kQkvWidth);
  float wq[8], wk[8];
  Load8(a.q_norm + lane * 8, wq);
  Load8(a.k_norm + lane * 8, wk);
  const float inv_freq = __ldg(a.inv_freq + lane);
  const float angle = static_cast<float>(__ldcg(a.committed) + warp) * inv_freq;
  sincosf(angle, &sin_table[tid], &cos_table[tid]);
  __syncthreads();
  float k[8];
  NormRotate(raw_k, wk, cos_table + warp * 32, sin_table + warp * 32, a.eps, lane, k);
#pragma unroll
  for (int i = 0; i < 8; ++i) keys[warp * kDim + lane * 8 + i] = k[i];
  __syncthreads();
  // warp = query head
#pragma unroll
  for (int i = 0; i < kHalfRows; ++i) {
    const int row = half * kHalfRows + i;
    float q[8];
    NormRotate(raw_q[i], wq, cos_table + row * 32, sin_table + row * 32, a.eps, lane, q);
    float dot[kRows];
#pragma unroll
    for (int key = 0; key < kRows; ++key) {
      dot[key] = 0.f;
#pragma unroll
      for (int c = 0; c < 8; ++c) dot[key] = fmaf(q[c], keys[key * kDim + lane * 8 + c], dot[key]);
    }
    const float score = glue::WarpSumMany<kRows, 16>(dot, lane) * 0.0625f;  // of the key lane / 4
    const int key = lane >> 2;
    if ((lane & 3) == 0) scores[(i * kGroup + warp) * kRows + key] = key <= row ? score : -INFINITY;
  }
  __syncthreads();
  // thread = (query, key)
  float top = scores[tid];
#pragma unroll
  for (int offset = 1; offset < kRows; offset <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
  const float weight = expf(scores[tid] - top);
  float sum = weight;
#pragma unroll
  for (int offset = 1; offset < kRows; offset <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  __syncthreads();
  scores[tid] = weight;
  if (tid % kRows == 0) *reinterpret_cast<float2*>(Partial(a, h, half * kBlockQueries + tid / kRows, 0)) = make_float2(top, sum);
  __syncthreads();
  float v[kRows];
#pragma unroll
  for (int key = 0; key < kRows; ++key) v[key] = __bfloat162float(raw_v[key]);
#pragma unroll 4
  for (int i = 0; i < kBlockQueries; ++i) {
    float out = 0.f;
#pragma unroll
    for (int key = 0; key < kRows; ++key) out = fmaf(scores[i * kRows + key], v[key], out);
    Partial(a, h, half * kBlockQueries + i, 0)[8 + tid] = out;
  }
}

// Grid (parts, KV heads, halves of the requests).
__global__ void __launch_bounds__(kThreads, 1) KvAttentionKernel(Args a) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int part = blockIdx.x, h = blockIdx.y, half = blockIdx.z % kHalves;
  a.SelectRequest(blockIdx.z / kHalves);
  if (part == 0) {
    BlockRows(a, h, half, smem);
    return;
  }
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tile = part - 1;
  const int first_query = half * kBlockQueries;
  // Everything that depends on nothing is loaded at once.
  uint4 raw[kRows / kHalves];
#pragma unroll
  for (int i = 0; i < kRows / kHalves; ++i) raw[i] = LoadRow(QueryRow(a, h * kGroup + warp, half * (kRows / kHalves) + i), lane);
  const int position = tid < kTile ? __ldcg(a.positions + tile * kTile + tid) : 0;
  const int committed = __ldcg(a.committed);
  float weight[8], key_scale[8];
  Load8(a.q_norm + lane * 8, weight);
  Load8(a.k_scale + h * kDim + lane * 8, key_scale);
  const float inv_freq = __ldg(a.inv_freq + lane);
  const int valid = min(kTile, __ldcg(a.counts) - tile * kTile);
  if (valid <= 0) {  // the merge skips a part whose maximum is -infinity
    if (tid < kBlockQueries) *reinterpret_cast<float2*>(Partial(a, h, first_query + tid, part)) = make_float2(-INFINITY, 0.f);
    return;
  }
  __half* queries = reinterpret_cast<__half*>(smem);
  int8_t* keys = reinterpret_cast<int8_t*>(smem + kSharedQuery);
  int8_t* values = keys + kSharedKv;
  float* scores = reinterpret_cast<float*>(values + kSharedKv);
  float* cos_table = scores + kBlockQueries * kScoreStride;
  float* sin_table = cos_table + kRows * 32;
  int* positions = reinterpret_cast<int*>(sin_table + kRows * 32);
  if (tid < kTile) positions[tid] = tid < valid ? position : 0;
  sincosf(static_cast<float>(committed + warp) * inv_freq, &sin_table[tid], &cos_table[tid]);
  __syncthreads();

  const int64_t base = static_cast<int64_t>(h) * a.capacity;
  for (int i = tid; i < valid * 16; i += kThreads) {
    const int row = i >> 4, chunk = (i & 15) * 16;
    Copy16(keys + row * kStride + chunk, a.key + (base + positions[row]) * kDim + chunk);
  }
  CommitCopies();
  for (int i = tid; i < valid * 16; i += kThreads) {
    const int row = i >> 4, chunk = (i & 15) * 16;
    Copy16(values + row * kStride + chunk, a.value + (base + positions[row]) * kDim + chunk);
  }
  CommitCopies();
  // Queries times key scale: the keys stay INT8. FP16 has more mantissa bits than the BF16 inputs.
#pragma unroll
  for (int i = 0; i < kRows / kHalves; ++i) {
    const int row = half * (kRows / kHalves) + i;
    float q[8];
    NormRotate(raw[i], weight, cos_table + row * 32, sin_table + row * 32, a.eps, lane, q);
#pragma unroll
    for (int c = 0; c < 8; ++c) q[c] *= key_scale[c] * (0.0625f * kUp);
    *reinterpret_cast<uint4*>(queries + (i * kGroup + warp) * kStride + lane * 8) =
        make_uint4(PackHalf(q[0], q[1]), PackHalf(q[2], q[3]), PackHalf(q[4], q[5]), PackHalf(q[6], q[7]));
  }
  WaitCopies<1>();
  __syncthreads();

  // warp = (16 queries, 16 keys)
  const int qt = warp >> 2, part_keys = (warp & 3) * 16;
  const int g = lane >> 2, t = lane & 3;
  float s[2][4]{};
  const __half* q_src = queries + (qt * 16 + g) * kStride + 4 * t;
  const int8_t* k_src = keys + (part_keys + g) * kStride + 4 * t;
#pragma unroll
  for (int c = 0; c < kDim; c += 16) {
    const uint2 q0 = *reinterpret_cast<const uint2*>(q_src + c);
    const uint2 q1 = *reinterpret_cast<const uint2*>(q_src + 8 * kStride + c);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t w = *reinterpret_cast<const uint32_t*>(k_src + j * 8 * kStride + c);
      Mma(s[j], q0.x, q1.x, q0.y, q1.y, BytesToHalf<0x4140>(w), BytesToHalf<0x4342>(w));
    }
  }
  float* dst = scores + (qt * 16 + g) * kScoreStride + part_keys + 2 * t;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s[j][e] = part_keys + 8 * j + 2 * t + (e & 1) < valid ? s[j][e] * (1.0f / kUp) : -INFINITY;
    }
    *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(s[j][0], s[j][1]);
    *reinterpret_cast<float2*>(dst + 8 * j + 8 * kScoreStride) = make_float2(s[j][2], s[j][3]);
  }
  float value_scale[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < 4; ++e) value_scale[i][e] = __ldg(a.v_scale + h * kDim + (warp & 3) * 64 + 16 * i + 4 * t + e);
  }
  WaitCopies<0>();
  __syncthreads();

  // Every warp of a query tile takes the softmax over the 64 keys and multiplies with 64 channels of the values.
  float x[8][4];
  float max0 = -INFINITY, max1 = -INFINITY;
  const float* src = scores + (qt * 16 + g) * kScoreStride + 2 * t;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float2 a0 = *reinterpret_cast<const float2*>(src + 8 * j);
    const float2 a1 = *reinterpret_cast<const float2*>(src + 8 * j + 8 * kScoreStride);
    x[j][0] = a0.x, x[j][1] = a0.y, x[j][2] = a1.x, x[j][3] = a1.y;
    max0 = fmaxf(max0, fmaxf(a0.x, a0.y));
    max1 = fmaxf(max1, fmaxf(a1.x, a1.y));
  }
#pragma unroll
  for (int offset = 1; offset < 4; offset <<= 1) {
    max0 = fmaxf(max0, __shfl_xor_sync(0xffffffffu, max0, offset));
    max1 = fmaxf(max1, __shfl_xor_sync(0xffffffffu, max1, offset));
  }
  float sum0 = 0.f, sum1 = 0.f;
  uint32_t p[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float p0 = expf(x[2 * i + j][0] - max0), p1 = expf(x[2 * i + j][1] - max0);
      const float p2 = expf(x[2 * i + j][2] - max1), p3 = expf(x[2 * i + j][3] - max1);
      sum0 += p0 + p1;
      sum1 += p2 + p3;
      p[i][2 * j] = PackHalf(p0, p1);
      p[i][2 * j + 1] = PackHalf(p2, p3);
    }
  }
#pragma unroll
  for (int offset = 1; offset < 4; offset <<= 1) {
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, offset);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, offset);
  }
  float o[4][2][4]{};  // [16 channels][even or odd channels]
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (16 * i < valid) {
      const int8_t* v_src = values + (i * 16 + (lane & 15)) * kStride + (warp & 3) * 64 + 16 * (lane >> 4);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t r[4];
        LoadTransposed(r, v_src + 32 * c);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          Mma(o[2 * c + e][0], p[i][0], p[i][1], p[i][2], p[i][3], BytesToHalf<0x4240>(r[2 * e]), BytesToHalf<0x4240>(r[2 * e + 1]));
          Mma(o[2 * c + e][1], p[i][0], p[i][1], p[i][2], p[i][3], BytesToHalf<0x4341>(r[2 * e]), BytesToHalf<0x4341>(r[2 * e + 1]));
        }
      }
    }
  }
  GridDependencyTrigger();  // the merge waits for the partials
  const int query = first_query + qt * 16 + g;
  float* out0 = Partial(a, h, query, part);
  float* out1 = Partial(a, h, query + 8, part);
  if ((warp & 3) == 0 && t == 0) {
    *reinterpret_cast<float2*>(out0) = make_float2(max0, sum0);
    *reinterpret_cast<float2*>(out1) = make_float2(max1, sum1);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int channel = 8 + (warp & 3) * 64 + 16 * i + 4 * t;
    const float(&f)[4] = value_scale[i];
    Store4(out0 + channel, o[i][0][0] * f[0], o[i][1][0] * f[1], o[i][0][1] * f[2], o[i][1][1] * f[3]);
    Store4(out1 + channel, o[i][0][2] * f[0], o[i][1][2] * f[1], o[i][0][3] * f[2], o[i][1][3] * f[3]);
  }
}

constexpr int kMergeThreads = kDim / 2;

// Grid (queries of all requests, KV heads): the parts, the sink and the output gate of one query.
__global__ void __launch_bounds__(kMergeThreads)
    KvMergeKernel(const float* __restrict__ partials, const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ sink,
                  __nv_bfloat16* __restrict__ out) {
  __shared__ float weights[kParts];
  __shared__ float2 total;
  const int request = blockIdx.x / kQueries, query = blockIdx.x % kQueries, h = blockIdx.y, tid = threadIdx.x;
  const int row = blockIdx.x / kGroup, head = h * kGroup + query % kGroup;
  const float* base = partials + ((static_cast<size_t>(request) * kKvHeads + h) * kQueries + query) * kParts * kPartial;
  GridDependencyTrigger();
  GridDependencyWait();
  float2 x[kParts];
#pragma unroll
  for (int i = 0; i < kParts; ++i) x[i] = __ldcg(reinterpret_cast<const float2*>(base + i * kPartial + 8 + 2 * tid));
  const float2 gate = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162*>(qkv + static_cast<size_t>(row) * kQkvWidth + head * 2 * kDim + kDim + 2 * tid));
  const float extra = sink[head];
  if (tid < 32) {
    float2 m[2] = {make_float2(-INFINITY, 0.f), make_float2(-INFINITY, 0.f)};
    m[0] = __ldcg(reinterpret_cast<const float2*>(base + tid * kPartial));
    if (tid + 32 < kParts) m[1] = __ldcg(reinterpret_cast<const float2*>(base + (tid + 32) * kPartial));
    const float top = WarpMax(fmaxf(m[0].x, m[1].x));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float w = m[i].x == -INFINITY ? 0.f : expf(m[i].x - top);
      if (tid + 32 * i < kParts) weights[tid + 32 * i] = w;
      sum = fmaf(w, m[i].y, sum);
    }
    sum = WarpSum(sum);
    if (tid == 0) total = make_float2(top, sum);
  }
  __syncthreads();
  float2 acc = make_float2(0.f, 0.f);
#pragma unroll
  for (int i = 0; i < kParts; ++i) {
    const float w = weights[i];
    if (w != 0.f) {  // an empty part has no values
      acc.x = fmaf(w, x[i].x, acc.x);
      acc.y = fmaf(w, x[i].y, acc.y);
    }
  }
  const float inv = 1.0f / (total.y + expf(extra - total.x));
  *reinterpret_cast<__nv_bfloat162*>(out + (static_cast<size_t>(row) * kKvHeads * kGroup + head) * kDim + 2 * tid) =
      __floats2bfloat162_rn(acc.x * inv / (1.0f + expf(-gate.x)), acc.y * inv / (1.0f + expf(-gate.y)));
}

constexpr int kGroups = 512, kRatio = 4, kWindow = 512, kSparse = kSlots - kWindow;

// Grid (requests * layers + rows): one block per request and reader layer, with a thread per selected block, then one per row
// for the features. The rows of aux that belong to a request follow those of the request before; padding comes last.
__global__ void __launch_bounds__(kGroups)
    KvRowsKernel(const __nv_bfloat16* __restrict__ aux, const int32_t* __restrict__ cumulative, const int32_t* __restrict__ past,
                 const int32_t* __restrict__ kv_rows, const int32_t* __restrict__ kv_base, int32_t* __restrict__ positions,
                 int32_t* __restrict__ counts, __nv_bfloat16* __restrict__ features, int width, int id_column, int layers,
                 int requests) {
  __shared__ int list[kSparse];
  __shared__ int warp_sum[kGroups / 32];
  const int block = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  GridDependencyTrigger();
  GridDependencyWait();
  if (block >= requests * layers) {
    const size_t row = block - requests * layers;
    const auto* source = reinterpret_cast<const uint4*>(aux + row * width);
    auto* destination = reinterpret_cast<uint4*>(features + row * id_column);
    for (int i = tid; i < id_column / 8; i += kGroups) destination[i] = source[i];
    return;
  }
  const int request = block / layers, layer = block % layers;
  const int rows = max(1, cumulative[request + 1] - cumulative[request] - kRows);  // committed rows of this step
  const int first_row = cumulative[request] - request * kRows;
  const int committed = past[request] + rows;
  const int base = kv_base[request];
  const int tail = committed - kWindow;
  const __nv_bfloat16* ids = aux + static_cast<size_t>(first_row + rows - 1) * width + id_column + layer * 2 * kGroups;
  const int group = static_cast<int>(__bfloat162float(ids[tid]) * 256.0f + __bfloat162float(ids[kGroups + tid])) - 1;
  // a block is older than the window as a whole or crosses its start
  const int keep = group < 0 ? 0 : max(0, min(kRatio, tail - group * kRatio));
  int rank = keep;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int other = __shfl_up_sync(0xffffffffu, rank, offset);
    if (lane >= offset) rank += other;
  }
  if (lane == 31) warp_sum[warp] = rank;
  __syncthreads();
  int before = 0;
#pragma unroll
  for (int w = 0; w < kGroups / 32; ++w) before += w < warp ? warp_sum[w] : 0;
  rank += before - keep;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRatio; ++i) {
    if (i < keep && rank + i < kSparse) list[rank + i] = group * kRatio + i;
  }
  if (tid == kGroups - 1) warp_sum[0] = min(kSparse, rank + keep);
  __syncthreads();
  const int kept = warp_sum[0];
  const bool whole = committed <= kSlots;
  for (int i = tid; i < kSlots; i += kGroups) {
    int position = 0;
    if (whole) {
      position = i < committed ? i : 0;
    } else if (i < kept) {
      position = list[i];
    } else if (i < kept + kWindow) {
      position = tail + i - kept;
    }
    const int step_row = position - past[request];
    if (rows <= kRows && step_row >= 0 && step_row < rows) position = past[request] + kv_rows[step_row];
    positions[block * kSlots + i] = base + position;
  }
  if (tid == 0) {
    int32_t* const own_counts = counts + request * (layers + 1);
    own_counts[layer] = whole ? committed : kept + kWindow;
    if (layer == 0) own_counts[layers] = committed;
  }
}

// Grid (rows): the ids of one row, 0 for the padding.
__global__ void __launch_bounds__(kGroups) BlockIdsKernel(const int32_t* __restrict__ selection, int columns,
                                                          __nv_bfloat16* __restrict__ ids) {
  GridDependencyTrigger();
  GridDependencyWait();
  const int tid = threadIdx.x;
  const int id = (selection[static_cast<size_t>(blockIdx.x) * columns + tid * kRatio] + kRatio) / kRatio;
  __nv_bfloat16* row = ids + static_cast<size_t>(blockIdx.x) * 2 * kGroups;
  row[tid] = __float2bfloat16_rn(static_cast<float>(id / 256));
  row[kGroups + tid] = __float2bfloat16_rn(static_cast<float>(id % 256));
}

struct BlockIds {
  BlockIds(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<int32_t>& selection, const Ort::Custom::Tensor<int64_t>& input_ids,
               Ort::Custom::Tensor<BF16>& ids) {
    const auto& shape = selection.Shape();
    const auto& rows = input_ids.Shape();
    if (shape.size() != 2 || shape[1] < kSlots || rows.size() != 2 || rows[0] * rows[1] != shape[0]) {
      throw std::invalid_argument("UBTreeBlockIds: selection must be [batch * length, >= 2048] for input_ids [batch, length]");
    }
    __nv_bfloat16* out = Alloc(ids, {rows[0], rows[1], 2 * kGroups});
    if (shape[0] == 0) return;
    Launch(BlockIdsKernel, dim3(static_cast<unsigned>(shape[0])), kGroups, 0, Stream(context), selection.Data(),
           static_cast<int>(shape[1]), out);
  }
};

struct KvRows {
  KvRows(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    layers_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("layers"));
    id_column_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("id_column"));
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& aux, const Ort::Custom::Tensor<int32_t>& cumulative,
               const Ort::Custom::Tensor<int32_t>& past, const Ort::Custom::Tensor<int32_t>& kv_rows,
               const Ort::Custom::Tensor<int32_t>& kv_base, Ort::Custom::Tensor<int32_t>& positions, Ort::Custom::Tensor<int32_t>& counts,
               Ort::Custom::Tensor<BF16>& features) {
    const auto& shape = aux.Shape();
    if (shape.size() != 2 || shape[1] < id_column_ + layers_ * 2 * kGroups) {
      throw std::invalid_argument("UBTreeKvRows: aux must be [rows, width] with the block ids of every layer");
    }
    if (kv_rows.NumberOfElement() != kRows) throw std::invalid_argument("UBTreeKvRows: kv_rows must have 8 values");
    const int64_t requests = past.NumberOfElement();
    if (requests < 1 || cumulative.NumberOfElement() != requests + 1 || kv_base.NumberOfElement() != requests) {
      throw std::invalid_argument("UBTreeKvRows: cumulative, past and kv_base must describe the same requests");
    }
    int32_t* position_data = positions.Allocate({requests, layers_, kSlots});
    int32_t* count_data = counts.Allocate({requests, layers_ + 1});
    __nv_bfloat16* feature_data = Alloc(features, {shape[0], id_column_});
    if (shape[1] % 8 != 0 || id_column_ % 8 != 0 || reinterpret_cast<uintptr_t>(aux.Data()) % 16 != 0) {
      throw std::invalid_argument("UBTreeKvRows: the rows of aux must be aligned to 16 bytes");
    }
    Launch(KvRowsKernel, dim3(static_cast<unsigned>(requests * layers_ + shape[0])), kGroups, 0, Stream(context), Ptr(aux), cumulative.Data(),
           past.Data(), kv_rows.Data(), kv_base.Data(), position_data, count_data, feature_data, static_cast<int>(shape[1]),
           id_column_, layers_, static_cast<int>(requests));
  }

  int layers_{};
  int id_column_{};
};

struct KvAttention {
  KvAttention(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    layer_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("layer"));
    layers_ = static_cast<int>(kernel_info.GetAttribute<int64_t>("layers"));
    epsilon_ = kernel_info.GetAttribute<float>("epsilon");
    DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(KvAttentionKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& qkv, const Ort::Custom::Tensor<int32_t>& positions,
               const Ort::Custom::Tensor<int32_t>& counts, const Ort::Custom::Tensor<int8_t>& key,
               const Ort::Custom::Tensor<int8_t>& value, const Ort::Custom::Tensor<float>& q_norm,
               const Ort::Custom::Tensor<float>& k_norm, const Ort::Custom::Tensor<float>& sink,
               const Ort::Custom::Tensor<float>& k_scale, const Ort::Custom::Tensor<float>& v_scale,
               const Ort::Custom::Tensor<float>& inv_freq, Ort::Custom::Tensor<BF16>& out, Ort::Custom::Tensor<float>& partials) {
    const auto& key_shape = key.Shape();
    if (qkv.NumberOfElement() == 0) {  // a step that only adds context to the drafter's own caches
      out.Allocate({0, kKvHeads * kGroup * kDim});
      partials.Allocate({0});
      return;
    }
    const auto& qkv_shape = qkv.Shape();
    const int64_t requests = positions.Shape().front();
    if (qkv_shape != std::vector<int64_t>{requests * kRows, kQkvWidth}) {
      throw std::invalid_argument("UBTreeKvAttention: qkv must be [8 * requests, 9216]");
    }
    if (key_shape.size() != 4 || key_shape[0] < requests || key_shape[1] != kKvHeads || key_shape[3] != kDim || value.Shape() != key_shape) {
      throw std::invalid_argument("UBTreeKvAttention: key and value must be [slots, 2, capacity, 256]");
    }
    Args args;
    args.qkv = Ptr(qkv);
    args.positions = positions.Data() + layer_ * kSlots;
    args.counts = counts.Data() + layer_;
    args.committed = counts.Data() + layers_;
    args.key = key.Data();
    args.value = value.Data();
    args.q_norm = q_norm.Data();
    args.k_norm = k_norm.Data();
    args.k_scale = k_scale.Data();
    args.v_scale = v_scale.Data();
    args.inv_freq = inv_freq.Data();
    args.partials = partials.Allocate({requests, kKvHeads, kQueries, kParts, kPartial});
    args.capacity = key_shape[2];
    args.eps = epsilon_;
    args.layers = layers_;
    __nv_bfloat16* result = Alloc(out, {requests * kRows, kKvHeads * kGroup * kDim});
    const unsigned count = static_cast<unsigned>(requests);
    const cudaStream_t stream = Stream(context);
    Launch<false>(KvAttentionKernel, dim3(kParts, kKvHeads, kHalves * count), kThreads, kSharedBytes, stream, args);
    Launch(KvMergeKernel, dim3(kQueries * count, kKvHeads), kMergeThreads, 0, stream, args.partials, args.qkv, sink.Data(), result);
  }

  int layer_{};
  int layers_{};
  float epsilon_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<KvRows>("UBTreeKvRows", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<BlockIds>("UBTreeBlockIds", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<KvAttention>("UBTreeKvAttention", kProvider));

}  // namespace
}  // namespace dspine2
