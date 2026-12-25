// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2HopRoute: the router / dynamic-vocabulary half of a QSP bridge hop (region `hop`).
//
// Inputs: cr [6, 9216] BF16 = h_q @ [lm_head_core; router_w]^T (8192 core logits | 1024 router logits), h_q [6, 2048],
// lm_head_w [vocab, 2048], cluster_token_ids [1024, 256] int64, cluster_is_novel [1024, 256] bool, beta () FP32 and the
// counters `flags` [64] int32 (zero on entry; the kernel leaves them zero).
//
//   clusters = the two largest router logits (value descending, lower index first on ties: the set torch.topk picks)
//   ids      = cluster_token_ids[clusters] [6, 512], novel = cluster_is_novel[clusters]
//   dynamic  = h_q . lm_head_w[ids] (FP32, -1e9 where not novel)
//   probs    = bf16(softmax(cat(core, dynamic) * beta))            -> p_core [6, 8192], p_dyn [6, 512] BF16
//
// Grid: 6 senders x 32 CTAs of 16 slots (two per warp). Each CTA finds its sender's top-2 clusters (cheap, redundant),
// gathers and dots its 16 rows of lm_head_w, and publishes the logits. While the gather is in flight every warp also
// publishes (max, sum of exp) of its 32 core logits, so that the last CTA of a sender only has to combine statistics: it
// loads the core logits before it knows that it is the last one (the loads overlap the arrival atomic), combines the
// statistics with warp shuffles only (every warp redundantly) and writes the probabilities.
// Extra outputs: ids [6, 512] int32 (for Dspine2HopExpect) and `dyn` [6, 1024] FP32 (scratch: the scaled dynamic logits
// | 256 float2 core statistics).
#include "hop_common.h"

namespace dspine2 {
namespace {

using namespace hop;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSlotsPerWarp = 2;
constexpr int kSlotsPerCta = kWarps * kSlotsPerWarp;
constexpr int kCtasPerSender = kSlots / kSlotsPerCta;  // 32
constexpr int kRowChunks = kHidden / 8;                // 16-byte vectors per row
constexpr int kCoreChunksPerThread = kCoreVocab / 8 / kThreads;
constexpr int kWarpGroups = kCtasPerSender * kWarps;   // 32-logit groups of the core row: one per warp of the sender
constexpr int kScratch = 2 * kSlots;                   // floats of `dyn` per sender
static_assert(kWarpGroups * 32 == kCoreVocab, "every warp owns 32 core logits");
static_assert(kWarpGroups == kScratch / 4, "one float2 of statistics per group");

// Monotonic key of a BF16 router logit: larger value first, lower index first among equal values.
__device__ __forceinline__ unsigned OrderedKey(unsigned bits, int index) {
  bits = (bits == 0x8000u) ? 0u : bits;  // -0 == +0
  const unsigned ordered = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
  return (ordered << 16) | static_cast<unsigned>(kRouterRows - 1 - index);
}

__device__ __forceinline__ void InsertTop2(unsigned key, unsigned& best, unsigned& second) {
  if (key > best) {
    second = best;
    best = key;
  } else if (key > second) {
    second = key;
  }
}

__global__ void __launch_bounds__(kThreads)
    RouteKernel(const __nv_bfloat16* __restrict__ cr, const __nv_bfloat16* __restrict__ h_q,
                const __nv_bfloat16* __restrict__ lm_head_w, const int64_t* __restrict__ cluster_ids,
                const bool* __restrict__ cluster_novel, const float* __restrict__ beta_ptr, int* flags,
                __nv_bfloat16* __restrict__ p_core, __nv_bfloat16* __restrict__ p_dyn, int* __restrict__ ids_out,
                float* scratch_out, int64_t vocab) {
  __shared__ unsigned s_top[4][2];
  __shared__ int s_last;
  const int sender = blockIdx.x / kCtasPerSender;
  const int part = blockIdx.x % kCtasPerSender;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const __nv_bfloat16* cr_row = cr + static_cast<size_t>(sender) * kCoreRouter;
  float* dyn = scratch_out + static_cast<size_t>(sender) * kScratch;
  float2* stats = reinterpret_cast<float2*>(dyn + kSlots);
  const float beta = *beta_ptr;

  // the sender row of h_q in registers (8 vectors per lane, used by both slots) and the core logit of this lane
  uint4 hq[8];
  const uint4* hp = reinterpret_cast<const uint4*>(h_q) + sender * kRowChunks;
#pragma unroll
  for (int i = 0; i < 8; ++i) hq[i] = hp[i * 32 + lane];
  const int group = part * kWarps + warp;
  const float core_logit = BfToFloat(cr_row[group * 32 + lane]) * beta;

  // ---- top-2 clusters of the 1024 router logits ----
  if (warp < 4) {
    const uint4 v = *reinterpret_cast<const uint4*>(cr_row + kCoreVocab + threadIdx.x * 8);
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
    unsigned best = 0, second = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const unsigned bits = (words[e >> 1] >> (16 * (e & 1))) & 0xffffu;
      InsertTop2(OrderedKey(bits, threadIdx.x * 8 + e), best, second);
    }
    const unsigned m1 = __reduce_max_sync(0xffffffffu, best);
    const unsigned m2 = __reduce_max_sync(0xffffffffu, best == m1 ? second : best);
    if (lane == 0) {
      s_top[warp][0] = m1;
      s_top[warp][1] = m2;
    }
  }
  __syncthreads();
  unsigned top1 = 0, top2 = 0;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    InsertTop2(s_top[w][0], top1, top2);
    InsertTop2(s_top[w][1], top1, top2);
  }
  const int cluster_first = kRouterRows - 1 - static_cast<int>(top1 & 0xffffu);
  const int cluster_second = kRouterRows - 1 - static_cast<int>(top2 & 0xffffu);

  // ---- gather and dot two slots per warp ----
  int64_t id[kSlotsPerWarp];
  bool novel[kSlotsPerWarp];
  int slot[kSlotsPerWarp];
  uint4 rv[kSlotsPerWarp][8];
#pragma unroll
  for (int j = 0; j < kSlotsPerWarp; ++j) {
    slot[j] = part * kSlotsPerCta + warp * kSlotsPerWarp + j;
    const int cluster = slot[j] < kClusterSize ? cluster_first : cluster_second;
    const int table = cluster * kClusterSize + slot[j] % kClusterSize;
    id[j] = min(max(__ldg(cluster_ids + table), static_cast<int64_t>(0)), vocab - 1);
    novel[j] = cluster_novel[table];
  }
#pragma unroll
  for (int j = 0; j < kSlotsPerWarp; ++j) {
    if (novel[j]) {
      const uint4* row = reinterpret_cast<const uint4*>(lm_head_w) + static_cast<size_t>(id[j]) * kRowChunks;
#pragma unroll
      for (int i = 0; i < 8; ++i) rv[j][i] = LoadStream(row + i * 32 + lane);
    }
  }

  // statistics of the 32 core logits of this warp, computed while the gather is in flight
  const float group_max = WarpMax(core_logit);
  const float group_sum = WarpSum(expf(core_logit - group_max));
  if (lane == 0) stats[group] = make_float2(group_max, group_sum);

#pragma unroll
  for (int j = 0; j < kSlotsPerWarp; ++j) {
    float dot = 0.f;
    if (novel[j]) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float a[8], b[8];
        Unpack8(hq[i], a);
        Unpack8(rv[j][i], b);
#pragma unroll
        for (int e = 0; e < 8; ++e) dot = fmaf(a[e], b[e], dot);
      }
      dot = WarpSum(dot);
    }
    if (lane == 0) {
      dyn[slot[j]] = (novel[j] ? dot : -1.0e9f) * beta;
      ids_out[sender * kSlots + slot[j]] = static_cast<int>(id[j]);
    }
  }

  // the core logits for the final pass, loaded before we know whether this CTA is the last one
  const uint4* core = reinterpret_cast<const uint4*>(cr_row);
  uint4 raw[kCoreChunksPerThread];
#pragma unroll
  for (int i = 0; i < kCoreChunksPerThread; ++i) raw[i] = LoadGlobal(core + i * kThreads + threadIdx.x);

  // ---- the last CTA of the sender writes the probabilities ----
  __syncthreads();
  if (threadIdx.x == 0) {
    const bool last = ArriveRelease(&flags[sender]) == kCtasPerSender - 1;
    if (last) {
      AcquireAll();
      flags[sender] = 0;
    }
    s_last = last;
  }
  __syncthreads();
  if (!s_last) return;

  float2 cs[kWarpGroups / 32];
  float4 dv[kSlots / 32 / 4];
  float y[kSlots / kThreads];
#pragma unroll
  for (int k = 0; k < kWarpGroups / 32; ++k) cs[k] = __ldcg(stats + lane + 32 * k);
#pragma unroll
  for (int k = 0; k < kSlots / 32 / 4; ++k) dv[k] = __ldcg(reinterpret_cast<const float4*>(dyn) + lane * 4 + k);
#pragma unroll
  for (int j = 0; j < kSlots / kThreads; ++j) y[j] = __ldcg(dyn + j * kThreads + threadIdx.x);

  // every warp combines the statistics of all the groups and of the 512 dynamic logits (16 per lane)
  float local_max = cs[0].x;
#pragma unroll
  for (int k = 1; k < kWarpGroups / 32; ++k) local_max = fmaxf(local_max, cs[k].x);
#pragma unroll
  for (int k = 0; k < kSlots / 32 / 4; ++k) {
    local_max = fmaxf(local_max, fmaxf(fmaxf(dv[k].x, dv[k].y), fmaxf(dv[k].z, dv[k].w)));
  }
  const float max_logit = WarpMax(local_max);
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < kWarpGroups / 32; ++k) sum += cs[k].y * expf(cs[k].x - max_logit);
#pragma unroll
  for (int k = 0; k < kSlots / 32 / 4; ++k) {
    sum += (expf(dv[k].x - max_logit) + expf(dv[k].y - max_logit)) + (expf(dv[k].z - max_logit) + expf(dv[k].w - max_logit));
  }
  const float inv_total = 1.0f / WarpSum(sum);

  uint4* out_core = reinterpret_cast<uint4*>(p_core) + static_cast<size_t>(sender) * (kCoreVocab / 8);
#pragma unroll
  for (int i = 0; i < kCoreChunksPerThread; ++i) {
    float x[8];
    Unpack8(raw[i], x);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = expf(x[e] * beta - max_logit) * inv_total;
    out_core[i * kThreads + threadIdx.x] = Pack8(x);
  }
#pragma unroll
  for (int j = 0; j < kSlots / kThreads; ++j) {
    p_dyn[sender * kSlots + j * kThreads + threadIdx.x] = __float2bfloat16_rn(expf(y[j] - max_logit) * inv_total);
  }
}

struct HopRoute {
  HopRoute(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& cr, const Ort::Custom::Tensor<BF16>& h_q,
               const Ort::Custom::Tensor<BF16>& lm_head_w, const Ort::Custom::Tensor<int64_t>& cluster_ids,
               const Ort::Custom::Tensor<bool>& cluster_novel, const Ort::Custom::Tensor<float>& beta,
               const Ort::Custom::Tensor<int32_t>& flags, Ort::Custom::Tensor<BF16>& p_core,
               Ort::Custom::Tensor<BF16>& p_dyn, Ort::Custom::Tensor<int32_t>& ids, Ort::Custom::Tensor<float>& dyn) {
    const auto& table = lm_head_w.Shape();
    if (cr.Shape() != std::vector<int64_t>{kSenders, kCoreRouter} ||
        h_q.Shape() != std::vector<int64_t>{kSenders, kHidden} || table.size() != 2 || table[1] != kHidden ||
        cluster_ids.Shape() != std::vector<int64_t>{kRouterRows, kClusterSize} ||
        cluster_novel.Shape() != std::vector<int64_t>{kRouterRows, kClusterSize} ||
        flags.Shape() != std::vector<int64_t>{kFlagCount}) {
      throw std::invalid_argument("Dspine2HopRoute: cr [6, 9216], h_q [6, 2048], lm_head_w [vocab, 2048], tables [1024, 256]");
    }
    __nv_bfloat16* core_out = Alloc(p_core, {kSenders, kCoreVocab});
    __nv_bfloat16* dyn_probs = Alloc(p_dyn, {kSenders, kSlots});
    int32_t* ids_out = ids.Allocate({kSenders, kSlots});
    float* scratch = dyn.Allocate({kSenders, kScratch});
    RouteKernel<<<kSenders * kCtasPerSender, kThreads, 0, Stream(context)>>>(
        Ptr(cr), Ptr(h_q), Ptr(lm_head_w), cluster_ids.Data(), cluster_novel.Data(), beta.Data(),
        const_cast<int*>(flags.Data()), core_out, dyn_probs, ids_out, scratch, table[0]);
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<HopRoute>("Dspine2HopRoute", kProvider));

}  // namespace
}  // namespace dspine2
