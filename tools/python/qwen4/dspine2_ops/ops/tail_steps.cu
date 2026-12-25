// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2TailSteps: the seven sequential tail steps of the DSpine2 drafter as ONE persistent kernel.
//
// Per step s (the token of step s - 1 is the anchor for s = 0), see Dspine2Onnx._tail_steps_reference:
//   e, w = embed_w[tok], lm_head_w[tok];  diff = rmsnorm(e - e_in_last[s])
//   in_lat = silu(innov_down @ [diff, spine[s]]);  h_base = h_raw[s] + innov_up @ in_lat
//   joint = [rmsnorm(h_base), rmsnorm(e), rmsnorm(w)];  m = h_base + down @ (silu(gate) * up)   (gate / up = w_gu @ joint)
//   q, k, v = w_qkv @ rmsnorm(m);  16-head causal ALiBi attention over the steps so far;  x = m + w_o @ attn
//   tok = candidates[s][argmax_c <x, lm_head_w[candidates[s][c]]>]   (fp32 logits, first maximum wins)
//
// The kernel has one CTA per SM (all resident, software grid barriers on a counter that is zeroed on the stream) and
// seven barrier-separated phases per step. Every phase is a GEMV (M = 1) whose rows are spread over all warps; the
// weights are streamed HBM -> shared memory by the asynchronous bulk copy engine (cp.async.bulk + mbarrier) through a
// small ring that every warp owns. A warp refills its ring as soon as it has consumed a chunk, and the chunk order is
// static, so the weights of the next phases (also of the next step) are already in flight while the grid waits at a
// barrier: the latency chain of the 49 barriers is hidden behind the HBM stream of the weights. Chunks that are further
// ahead than the ring is deep are announced to the L2 cache by bulk prefetches, which keeps the HBM busy while the
// grid runs through the serial token -> in_lat -> h_base chain at the start of a step. The BF16 rounding points of the
// reference are mirrored (every F.linear output is rounded to BF16 before it is used), accumulation is FP32.
#include "common.h"

namespace dspine2 {
namespace {
namespace tail {

constexpr int kHidden = 2048;
constexpr int kSteps = 7;
constexpr int kCandidates = 1024;
constexpr int kSpine = 512;
constexpr int kInnovIn = kHidden + kSpine;  // diff | spine
constexpr int kLatent = 384;
constexpr int kJoint = 3 * kHidden;
constexpr int kQkv = 3 * kHidden;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;

constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;
#ifndef DSPINE2_TAIL_SLOTS
#define DSPINE2_TAIL_SLOTS 3
#endif
constexpr int kSlots = DSPINE2_TAIL_SLOTS;  // ring slots per warp
constexpr int kSlotBytes = 4096;  // one K = 2048 BF16 row (longer rows are streamed in several chunks)
constexpr int kMaxItemSlots = 16;  // candidate-id table width per CTA (needs a grid of at least 64 CTAs)
#ifndef DSPINE2_TAIL_LOOKAHEAD
#define DSPINE2_TAIL_LOOKAHEAD 0
#endif
constexpr int kLookahead = DSPINE2_TAIL_LOOKAHEAD;  // chunks per warp announced to the L2 beyond the ring

enum : int { kPhIDown, kPhIUp, kPhGateUp, kPhDown, kPhQkv, kPhO, kPhCand, kNumPhases };

// rows ("units") of each phase and the number of ring chunks per unit
__device__ __forceinline__ int UnitsOf(int phase) {
  switch (phase) {
    case kPhIDown: return kLatent;
    case kPhIUp: return kHidden;
    case kPhGateUp: return kHidden;  // one unit = the gate row and the up row of a channel
    case kPhDown: return kHidden;
    case kPhQkv: return kQkv;
    case kPhO: return kHidden;
    default: return kCandidates;
  }
}
__device__ __forceinline__ int ChunksOf(int phase) {
  switch (phase) {
    case kPhIDown: return 2;
    case kPhGateUp: return 6;
    default: return 1;
  }
}

// scratch (BF16 activations passed between the phases; produced and consumed inside the kernel)
constexpr int kOffLat = 0;
constexpr int kOffHBase = kOffLat + kLatent;
constexpr int kOffAct = kOffHBase + kHidden;
constexpr int kOffM = kOffAct + kHidden;
constexpr int kOffX = kOffM + kHidden;
constexpr int kOffQkv = kOffX + kHidden;
constexpr int kScratchElems = kOffQkv + kSteps * kQkv;
constexpr int kSyncZero = 64;  // [0] barrier counter, 64-bit best keys of the steps from word 16 on
#ifndef DSPINE2_TAIL_TRACE
#define DSPINE2_TAIL_TRACE 0
#endif
constexpr int kSyncWords = kSyncZero + (DSPINE2_TAIL_TRACE ? 160 * 64 * 2 : 0);  // + timestamps of the trace build

// dynamic shared memory layout
constexpr int kRingBytes = kWarps * kSlots * kSlotBytes;
constexpr int kSmemXs = kRingBytes;              // BF16 [6144] GEMV input vector
constexpr int kSmemE = kSmemXs + kJoint * 2;     // BF16 [2048] raw embedding row
constexpr int kSmemW = kSmemE + kHidden * 2;     // BF16 [2048] raw lm_head row
constexpr int kSmemRed = kSmemW + kHidden * 2;   // float [4][16] block reduction
constexpr int kSmemCand = kSmemRed + 512;        // int [7][16] candidate ids of the units of this CTA
constexpr int kSmemKeys = kSmemCand + 512;       // u64 [16]
constexpr int kSmemBar = kSmemKeys + 128;        // u64 [16][3] mbarriers
constexpr int kSmemBytes = kSmemBar + 384;

struct Params {
  const __nv_bfloat16* h_raw;
  const int* candidates;
  const __nv_bfloat16* e_in_last;
  const float* u_spine;
  const long long* anchor;
  const __nv_bfloat16* embed;
  const __nv_bfloat16* lm_head;
  const __nv_bfloat16* innov_norm_w;
  const __nv_bfloat16* spine_norm_w;
  const __nv_bfloat16* innov_down;
  const __nv_bfloat16* innov_up;
  const __nv_bfloat16* hn_w;
  const __nv_bfloat16* en_w;
  const __nv_bfloat16* ln_w;
  const __nv_bfloat16* w_gu;
  const __nv_bfloat16* w_down;
  const __nv_bfloat16* pfx_norm_w;
  const __nv_bfloat16* w_qkv;
  const __nv_bfloat16* w_o;
  const float* alibi;
  float eps;
  int* tokens;
  __nv_bfloat16* scratch;
  unsigned int* sync;
};

// ---- PTX helpers ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t SmemAddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// The weight ring is filled by the bulk copy engine (sm_90+); older GPUs (or -DDSPINE2_TAIL_CPASYNC) use 16-byte cp.async.
#if defined(DSPINE2_TAIL_CPASYNC) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900)
#define DSPINE2_TAIL_TMA 0
#else
#define DSPINE2_TAIL_TMA 1
#endif

#if DSPINE2_TAIL_TMA
__device__ __forceinline__ void MbarInit(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void MbarExpectTx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool MbarTryWait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ void MbarWait(uint32_t bar, uint32_t parity) {
  uint32_t spins = 0;
  while (!MbarTryWait(bar, parity)) {
    if (++spins > (1u << 26)) __trap();
  }
}
__device__ __forceinline__ void BulkLoad(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#ifndef DSPINE2_TAIL_NO_EVICT_FIRST  // every weight byte is read once per step: let the L2 evict it first
  unsigned long long pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar), "l"(pol)
               : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
#endif
}
__device__ __forceinline__ void BulkPrefetchL2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
#else
__device__ __forceinline__ void CpAsync16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
#endif
__device__ __forceinline__ uint4 LdShared16(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
// loads of data written by other CTAs of this kernel: bypass the (not coherent) L1
__device__ __forceinline__ uint2 LdCg8(const void* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long LdCg64(const void* p) {
  unsigned long long v;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t LdCg16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float2 Bf2(uint32_t v) { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
__device__ __forceinline__ float Bf1(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ uint32_t PackBf2(float a, float b) {
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t BfBits(float a) {
  __nv_bfloat16 r = __float2bfloat16_rn(a);
  return static_cast<uint32_t>(*reinterpret_cast<unsigned short*>(&r));
}
__device__ __forceinline__ float Silu(float x) { return x / (1.f + expf(-x)); }

// ---- grid barrier -------------------------------------------------------------------------------------------------
// counter: zeroed before the launch; the barrier number n (1-based) completes when it reaches n * gridDim.x
#ifndef DSPINE2_TAIL_NOSYNC
#define DSPINE2_TAIL_NOSYNC 0  // timing experiment only: the results are garbage
#endif
__device__ __forceinline__ unsigned int GlobalTimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return static_cast<unsigned int>(t);
}
// trace build: per CTA 64 slots x (arrival, release) words behind the 64 sync words
__device__ __forceinline__ void Stamp(unsigned int* counter, int slot, int which) {
#if DSPINE2_TAIL_TRACE
  counter[64 + (blockIdx.x * 64 + slot) * 2 + which] = GlobalTimer();
#endif
}
__device__ __forceinline__ void GridSync(unsigned int* counter, unsigned int& epoch) {
  __syncthreads();
#if DSPINE2_TAIL_NOSYNC
  ++epoch;
#else
  if (threadIdx.x == 0) {
    Stamp(counter, epoch, 0);
    const unsigned int target = ++epoch * gridDim.x;
    __threadfence();
    unsigned int old;
    asm volatile("atom.add.relaxed.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(counter) : "memory");
    unsigned int v;
    const long long start = clock64();
    while (true) {
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
      if (v >= target) break;
      if (clock64() - start > 4000000000ll) __trap();
    }
    __threadfence();
    Stamp(counter, epoch - 1, 1);
  }
#endif
  __syncthreads();
}

// ---- per-warp weight ring ---------------------------------------------------------------------------------------
// a position in the static chunk sequence of a warp (all phases of all steps)
struct Cursor {
  int step, phase, item, chunk;
  bool done;
};

struct Ring {
  const Params* p;
  const int* cand;  // shared [7][16]
  uint32_t ring_addr, bar_addr;
  int lane, warp, cta, grid;
  int slot;
  uint32_t parity;
  // producer cursors (identical in all lanes)
  Cursor fill;   // next chunk to copy into the ring
  Cursor ahead;  // next chunk to announce to the L2: kLookahead chunks beyond the one that `fill` is copying
  uint32_t items_packed;  // 4 bits per phase: items of this warp

  __device__ __forceinline__ int Items(int ph) const { return (items_packed >> (4 * ph)) & 15; }

  __device__ __forceinline__ void Init() {
    items_packed = 0;
#pragma unroll
    for (int ph = 0; ph < kNumPhases; ++ph) {
      const int n = UnitsOf(ph);
      const int t = cta < n ? (n - cta + grid - 1) / grid : 0;  // unit slots of this CTA
      const int items = t > warp ? (t - warp + kWarps - 1) / kWarps : 0;
      items_packed |= static_cast<uint32_t>(items) << (4 * ph);
    }
    fill.step = fill.phase = fill.item = fill.chunk = 0;
    fill.done = false;
    Skip(fill);
    ahead = fill;
    for (int i = 0; i < kLookahead; ++i) Advance(ahead);
    slot = 0;
    parity = 0;
  }
  __device__ __forceinline__ void Skip(Cursor& c) const {
    while (!c.done && c.item >= Items(c.phase)) {
      c.item = 0;
      c.chunk = 0;
      if (++c.phase == kNumPhases) {
        c.phase = 0;
        if (++c.step == kSteps) c.done = true;
      }
    }
  }
  __device__ __forceinline__ void Advance(Cursor& c) const {
    if (c.done) return;
    if (++c.chunk == ChunksOf(c.phase)) {
      c.chunk = 0;
      ++c.item;
      Skip(c);
    }
  }
  // global address and size of the chunk under a cursor
  __device__ __forceinline__ const void* Source(const Cursor& c, uint32_t& bytes) const {
    const int unit = (warp + kWarps * c.item) * grid + cta;
    bytes = 4096;
    switch (c.phase) {
      case kPhIDown:
        bytes = c.chunk ? 1024 : 4096;
        return p->innov_down + static_cast<size_t>(unit) * kInnovIn + (c.chunk ? 2048 : 0);
      case kPhIUp:
        bytes = kLatent * 2;
        return p->innov_up + static_cast<size_t>(unit) * kLatent;
      case kPhGateUp: {
        const int row = c.chunk < 3 ? unit : kHidden + unit;
        return p->w_gu + static_cast<size_t>(row) * kJoint + (c.chunk % 3) * 2048;
      }
      case kPhDown: return p->w_down + static_cast<size_t>(unit) * kHidden;
      case kPhQkv: return p->w_qkv + static_cast<size_t>(unit) * kHidden;
      case kPhO: return p->w_o + static_cast<size_t>(unit) * kHidden;
      default: {
        const int id = cand[c.step * kMaxItemSlots + warp + kWarps * c.item];
        return p->lm_head + static_cast<size_t>(id) * kHidden;
      }
    }
  }
  // (whole warp) starts the copy of the chunk under `fill` into ring slot s and advances the cursors
  __device__ __forceinline__ void IssueNext(int s) {
#if DSPINE2_TAIL_TMA
    if (!fill.done) {
      uint32_t bytes;
      const void* src = Source(fill, bytes);
      if (lane == 0) {
        const uint32_t bar = bar_addr + 8 * s;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        MbarExpectTx(bar, bytes);
        BulkLoad(ring_addr + s * kSlotBytes, src, bytes, bar);
      }
      Advance(fill);
    }
    if (kLookahead > 0 && !ahead.done) {
      uint32_t bytes;
      const void* src = Source(ahead, bytes);
      if (lane == 0) BulkPrefetchL2(src, bytes);
      Advance(ahead);
    }
#else
    if (!fill.done) {
      uint32_t bytes;
      const void* src = Source(fill, bytes);
      const uint32_t dst = ring_addr + s * kSlotBytes;
      for (uint32_t i = lane * 16; i < bytes; i += 32 * 16) CpAsync16(dst + i, static_cast<const char*>(src) + i);
      Advance(fill);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
  }

  // waits for the oldest chunk, accumulates <w, x> over NVEC 16-byte vectors into a0 / a1, then refills the slot
  template <int NVEC>
  __device__ __forceinline__ void Consume(uint32_t x_addr, float& a0, float& a1) {
#if DSPINE2_TAIL_TMA
    MbarWait(bar_addr + 8 * slot, parity);
#else
    asm volatile("cp.async.wait_group %0;" ::"n"(kSlots - 1) : "memory");
    __syncwarp();
#endif
    const uint32_t w_addr = ring_addr + slot * kSlotBytes;
    constexpr int kIter = (NVEC + 31) / 32;
    uint4 wv[kIter], xv[kIter];
#pragma unroll
    for (int j = 0; j < kIter; ++j) {
      const int v = lane + 32 * j;
      if (NVEC % 32 == 0 || v < NVEC) {
        wv[j] = LdShared16(w_addr + 16 * v);
        xv[j] = LdShared16(x_addr + 16 * v);
      }
    }
#pragma unroll
    for (int j = 0; j < kIter; ++j) {
      const int v = lane + 32 * j;
      if (NVEC % 32 == 0 || v < NVEC) {
        float2 w0 = Bf2(wv[j].x), x0 = Bf2(xv[j].x), w1 = Bf2(wv[j].y), x1 = Bf2(xv[j].y);
        float2 w2 = Bf2(wv[j].z), x2 = Bf2(xv[j].z), w3 = Bf2(wv[j].w), x3 = Bf2(xv[j].w);
        a0 = fmaf(w0.x, x0.x, a0);
        a1 = fmaf(w0.y, x0.y, a1);
        a0 = fmaf(w1.x, x1.x, a0);
        a1 = fmaf(w1.y, x1.y, a1);
        a0 = fmaf(w2.x, x2.x, a0);
        a1 = fmaf(w2.y, x2.y, a1);
        a0 = fmaf(w3.x, x3.x, a0);
        a1 = fmaf(w3.y, x3.y, a1);
      }
    }
    __syncwarp();
    IssueNext(slot);
    if (++slot == kSlots) {
      slot = 0;
      parity ^= 1;
    }
  }
};

// ---- block level helpers ------------------------------------------------------------------------------------------
// sums of up to four per-thread values over the CTA (deterministic order); `red` is [4][kWarps] floats in shared memory
template <int N>
__device__ __forceinline__ void BlockSums(float (&v)[N], float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = WarpSum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) red[i * kWarps + warp] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) s += red[i * kWarps + w];
    v[i] = s;
  }
}

// copies BF16 [n] (n % 4 == 0) written by other CTAs from global memory into shared memory (all threads)
__device__ __forceinline__ void LoadVector(__nv_bfloat16* dst_smem, const __nv_bfloat16* src, int n) {
  for (int i = threadIdx.x * 4; i < n; i += kThreads * 4) {
    *reinterpret_cast<uint2*>(dst_smem + i) = LdCg8(src + i);
  }
}

// ---- attention over the steps so far (warp h = head h) ------------------------------------------------------------
__device__ __forceinline__ void Attention(const Params& p, int step, __nv_bfloat16* xs) {
  const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
  const __nv_bfloat16* qkv = p.scratch + kOffQkv;
  const uint2 qv = LdCg8(qkv + step * kQkv + h * kHeadDim + lane * 4);
  uint2 kv[kSteps], vv[kSteps];
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    if (j <= step) {
      kv[j] = LdCg8(qkv + j * kQkv + kHidden + h * kHeadDim + lane * 4);
      vv[j] = LdCg8(qkv + j * kQkv + 2 * kHidden + h * kHeadDim + lane * 4);
    }
  }
  const float2 q01 = Bf2(qv.x), q23 = Bf2(qv.y);
  float sc[kSteps];
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    sc[j] = 0.f;
    if (j <= step) {
      const float2 k01 = Bf2(kv[j].x), k23 = Bf2(kv[j].y);
      sc[j] = fmaf(q23.y, k23.y, fmaf(q23.x, k23.x, fmaf(q01.y, k01.y, q01.x * k01.x)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int j = 0; j < kSteps; ++j) sc[j] += __shfl_xor_sync(0xffffffffu, sc[j], off);
  }
  constexpr float kScale = 0.088388347648318447f;  // 128 ** -0.5
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    if (j <= step) {
      sc[j] = __fadd_rn(__fmul_rn(sc[j], kScale), __ldg(p.alibi + h * 49 + step * 7 + j));
      mx = fmaxf(mx, sc[j]);
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    if (j <= step) {
      sc[j] = expf(sc[j] - mx);
      sum += sc[j];
    }
  }
  float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    if (j <= step) {
      const float pj = sc[j] / sum;
      const float2 v01 = Bf2(vv[j].x), v23 = Bf2(vv[j].y);
      o[0] = fmaf(pj, v01.x, o[0]);
      o[1] = fmaf(pj, v01.y, o[1]);
      o[2] = fmaf(pj, v23.x, o[2]);
      o[3] = fmaf(pj, v23.y, o[3]);
    }
  }
  uint2 out;
  out.x = PackBf2(o[0], o[1]);
  out.y = PackBf2(o[2], o[3]);
  *reinterpret_cast<uint2*>(xs + h * kHeadDim + lane * 4) = out;
}

// ---- the kernel ----------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads, 1) TailKernel(Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x, grid = gridDim.x;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + kSmemXs);
  __nv_bfloat16* e_s = reinterpret_cast<__nv_bfloat16*>(smem + kSmemE);
  __nv_bfloat16* w_s = reinterpret_cast<__nv_bfloat16*>(smem + kSmemW);
  float* red = reinterpret_cast<float*>(smem + kSmemRed);
  int* cand = reinterpret_cast<int*>(smem + kSmemCand);
  unsigned long long* keys = reinterpret_cast<unsigned long long*>(smem + kSmemKeys);
  const uint32_t xs_addr = SmemAddr(xs);
  __nv_bfloat16* scratch = p.scratch;
  unsigned long long* best = reinterpret_cast<unsigned long long*>(p.sync + 16);

  // candidate ids of the units this CTA handles (the producer needs them ahead of time)
  if (tid < kSteps * kMaxItemSlots) {
    const int s = tid / kMaxItemSlots, t = tid % kMaxItemSlots;
    const int unit = t * grid + cta;
    cand[tid] = unit < kCandidates ? __ldg(p.candidates + s * kCandidates + unit) : 0;
  }
  Ring ring;
  ring.p = &p;
  ring.cand = cand;
  ring.ring_addr = SmemAddr(smem) + warp * kSlots * kSlotBytes;
  ring.bar_addr = SmemAddr(smem + kSmemBar) + warp * kSlots * 8;
  ring.lane = lane;
  ring.warp = warp;
  ring.cta = cta;
  ring.grid = grid;
#if DSPINE2_TAIL_TMA
  if (lane == 0) {
    for (int s = 0; s < kSlots; ++s) MbarInit(ring.bar_addr + 8 * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
  __syncthreads();
  ring.Init();
#pragma unroll
  for (int s = 0; s < kSlots; ++s) ring.IssueNext(s);
  unsigned int epoch = 0;
  if (tid == 0) Stamp(p.sync, 49, 0);

  for (int step = 0; step < kSteps; ++step) {
    // ---- phase 0: token -> e, w, diff, spine -> in_lat = silu(innov_down @ [diff, spine]) -----------------------------
    int tok;
    if (step == 0) {
      tok = static_cast<int>(__ldg(p.anchor));
    } else {
      tok = static_cast<int>(LdCg64(best + step - 1) & 0x3ffffull);
    }
    {
      float sums[2] = {0.f, 0.f};
      float d[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 nw = make_uint2(0, 0), sw = make_uint2(0, 0);
      if (tid < kHidden / 4) {
        const uint2 ev = __ldg(reinterpret_cast<const uint2*>(p.embed + static_cast<size_t>(tok) * kHidden) + tid);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.lm_head + static_cast<size_t>(tok) * kHidden) + tid);
        const uint2 iv = __ldg(reinterpret_cast<const uint2*>(p.e_in_last + step * kHidden) + tid);
        nw = __ldg(reinterpret_cast<const uint2*>(p.innov_norm_w) + tid);
        reinterpret_cast<uint2*>(e_s)[tid] = ev;
        reinterpret_cast<uint2*>(w_s)[tid] = wv;
        const float2 e01 = Bf2(ev.x), e23 = Bf2(ev.y), i01 = Bf2(iv.x), i23 = Bf2(iv.y);
        d[0] = RoundBf16(e01.x - i01.x);
        d[1] = RoundBf16(e01.y - i01.y);
        d[2] = RoundBf16(e23.x - i23.x);
        d[3] = RoundBf16(e23.y - i23.y);
        sums[0] = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
      }
      if (tid < kSpine / 4) {
        const float4 uv = __ldg(reinterpret_cast<const float4*>(p.u_spine + step * kSpine) + tid);
        sw = __ldg(reinterpret_cast<const uint2*>(p.spine_norm_w) + tid);
        u[0] = RoundBf16(uv.x);
        u[1] = RoundBf16(uv.y);
        u[2] = RoundBf16(uv.z);
        u[3] = RoundBf16(uv.w);
        sums[1] = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3];
      }
      BlockSums(sums, red);
      if (tid < kHidden / 4) {
        const float r = rsqrtf(sums[0] * (1.f / kHidden) + p.eps);
        const float2 n01 = Bf2(nw.x), n23 = Bf2(nw.y);
        uint2 o;
        o.x = PackBf2(d[0] * r * n01.x, d[1] * r * n01.y);
        o.y = PackBf2(d[2] * r * n23.x, d[3] * r * n23.y);
        reinterpret_cast<uint2*>(xs)[tid] = o;
      }
      if (tid < kSpine / 4) {
        const float r = rsqrtf(sums[1] * (1.f / kSpine) + p.eps);
        const float2 n01 = Bf2(sw.x), n23 = Bf2(sw.y);
        uint2 o;
        o.x = PackBf2(u[0] * r * n01.x, u[1] * r * n01.y);
        o.y = PackBf2(u[2] * r * n23.x, u[3] * r * n23.y);
        reinterpret_cast<uint2*>(xs + kHidden)[tid] = o;
      }
      __syncthreads();
    }
    for (int t = warp; t * grid + cta < kLatent; t += kWarps) {
      const int unit = t * grid + cta;
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<256>(xs_addr, a0, a1);
      ring.Consume<64>(xs_addr + 4096, a0, a1);
      const float acc = WarpSum(a0 + a1);
      if (lane == 0) scratch[kOffLat + unit] = __float2bfloat16_rn(Silu(RoundBf16(acc)));
    }
    GridSync(p.sync, epoch);

    // ---- phase 1: h_base = h_raw[s] + innov_up @ in_lat ---------------------------------------------------------------
    LoadVector(xs, scratch + kOffLat, kLatent);
    __syncthreads();
    for (int t = warp; t * grid + cta < kHidden; t += kWarps) {
      const int unit = t * grid + cta;
      const float base = __bfloat162float(__ldg(p.h_raw + step * kHidden + unit));
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<48>(xs_addr, a0, a1);
      const float acc = WarpSum(a0 + a1);
      if (lane == 0) scratch[kOffHBase + unit] = __float2bfloat16_rn(base + RoundBf16(acc));
    }
    GridSync(p.sync, epoch);

    // ---- phase 2: joint = [norm(h_base), norm(e), norm(w)]; act = silu(gate) * up ----------------------------------------
    {
      float sums[3] = {0.f, 0.f, 0.f};
      float hb[4] = {0.f, 0.f, 0.f, 0.f}, ev[4] = {0.f, 0.f, 0.f, 0.f}, wv[4] = {0.f, 0.f, 0.f, 0.f};
      if (tid < kHidden / 4) {
        const uint2 h = LdCg8(scratch + kOffHBase + tid * 4);
        const uint2 e = reinterpret_cast<const uint2*>(e_s)[tid];
        const uint2 w = reinterpret_cast<const uint2*>(w_s)[tid];
        float2 f;
        f = Bf2(h.x); hb[0] = f.x; hb[1] = f.y;
        f = Bf2(h.y); hb[2] = f.x; hb[3] = f.y;
        f = Bf2(e.x); ev[0] = f.x; ev[1] = f.y;
        f = Bf2(e.y); ev[2] = f.x; ev[3] = f.y;
        f = Bf2(w.x); wv[0] = f.x; wv[1] = f.y;
        f = Bf2(w.y); wv[2] = f.x; wv[3] = f.y;
        sums[0] = hb[0] * hb[0] + hb[1] * hb[1] + hb[2] * hb[2] + hb[3] * hb[3];
        sums[1] = ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2] + ev[3] * ev[3];
        sums[2] = wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2] + wv[3] * wv[3];
      }
      BlockSums(sums, red);
      if (tid < kHidden / 4) {
        const float rh = rsqrtf(sums[0] * (1.f / kHidden) + p.eps);
        const float re = rsqrtf(sums[1] * (1.f / kHidden) + p.eps);
        const float rw = rsqrtf(sums[2] * (1.f / kHidden) + p.eps);
        const uint2 nh = __ldg(reinterpret_cast<const uint2*>(p.hn_w) + tid);
        const uint2 ne = __ldg(reinterpret_cast<const uint2*>(p.en_w) + tid);
        const uint2 nl = __ldg(reinterpret_cast<const uint2*>(p.ln_w) + tid);
        float2 a, b;
        uint2 o;
        a = Bf2(nh.x); b = Bf2(nh.y);
        o.x = PackBf2(hb[0] * rh * a.x, hb[1] * rh * a.y);
        o.y = PackBf2(hb[2] * rh * b.x, hb[3] * rh * b.y);
        reinterpret_cast<uint2*>(xs)[tid] = o;
        a = Bf2(ne.x); b = Bf2(ne.y);
        o.x = PackBf2(ev[0] * re * a.x, ev[1] * re * a.y);
        o.y = PackBf2(ev[2] * re * b.x, ev[3] * re * b.y);
        reinterpret_cast<uint2*>(xs + kHidden)[tid] = o;
        a = Bf2(nl.x); b = Bf2(nl.y);
        o.x = PackBf2(wv[0] * rw * a.x, wv[1] * rw * a.y);
        o.y = PackBf2(wv[2] * rw * b.x, wv[3] * rw * b.y);
        reinterpret_cast<uint2*>(xs + 2 * kHidden)[tid] = o;
      }
      __syncthreads();
    }
    for (int t = warp; t * grid + cta < kHidden; t += kWarps) {
      const int unit = t * grid + cta;
      float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
      for (int c = 0; c < 3; ++c) ring.Consume<256>(xs_addr + c * 4096, g0, g1);
#pragma unroll
      for (int c = 0; c < 3; ++c) ring.Consume<256>(xs_addr + c * 4096, u0, u1);
      const float gate = RoundBf16(WarpSum(g0 + g1));
      const float up = RoundBf16(WarpSum(u0 + u1));
      if (lane == 0) scratch[kOffAct + unit] = __float2bfloat16_rn(Silu(gate) * up);
    }
    GridSync(p.sync, epoch);

    // ---- phase 3: m = h_base + down @ act ---------------------------------------------------------------------------------
    LoadVector(xs, scratch + kOffAct, kHidden);
    __syncthreads();
    for (int t = warp; t * grid + cta < kHidden; t += kWarps) {
      const int unit = t * grid + cta;
      const float base = Bf1(LdCg16(scratch + kOffHBase + unit));
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<256>(xs_addr, a0, a1);
      const float acc = WarpSum(a0 + a1);
      if (lane == 0) scratch[kOffM + unit] = __float2bfloat16_rn(base + RoundBf16(acc));
    }
    GridSync(p.sync, epoch);

    // ---- phase 4: qkv = w_qkv @ rmsnorm(m) -------------------------------------------------------------------------------
    {
      float sums[1] = {0.f};
      float mv[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 nw = make_uint2(0, 0);
      if (tid < kHidden / 4) {
        const uint2 m = LdCg8(scratch + kOffM + tid * 4);
        nw = __ldg(reinterpret_cast<const uint2*>(p.pfx_norm_w) + tid);
        float2 f;
        f = Bf2(m.x); mv[0] = f.x; mv[1] = f.y;
        f = Bf2(m.y); mv[2] = f.x; mv[3] = f.y;
        sums[0] = mv[0] * mv[0] + mv[1] * mv[1] + mv[2] * mv[2] + mv[3] * mv[3];
      }
      BlockSums(sums, red);
      if (tid < kHidden / 4) {
        const float r = rsqrtf(sums[0] * (1.f / kHidden) + p.eps);
        const float2 a = Bf2(nw.x), b = Bf2(nw.y);
        uint2 o;
        o.x = PackBf2(mv[0] * r * a.x, mv[1] * r * a.y);
        o.y = PackBf2(mv[2] * r * b.x, mv[3] * r * b.y);
        reinterpret_cast<uint2*>(xs)[tid] = o;
      }
      __syncthreads();
    }
    for (int t = warp; t * grid + cta < kQkv; t += kWarps) {
      const int unit = t * grid + cta;
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<256>(xs_addr, a0, a1);
      const float acc = WarpSum(a0 + a1);
      if (lane == 0) scratch[kOffQkv + step * kQkv + unit] = __float2bfloat16_rn(acc);
    }
    GridSync(p.sync, epoch);

    // ---- phase 5: attention (every CTA, redundantly) and x = m + w_o @ attn -----------------------------------------------
    Attention(p, step, xs);
    __syncthreads();
    for (int t = warp; t * grid + cta < kHidden; t += kWarps) {
      const int unit = t * grid + cta;
      const float base = Bf1(LdCg16(scratch + kOffM + unit));
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<256>(xs_addr, a0, a1);
      const float acc = WarpSum(a0 + a1);
      if (lane == 0) scratch[kOffX + unit] = __float2bfloat16_rn(base + RoundBf16(acc));
    }
    GridSync(p.sync, epoch);

    // ---- phase 6: exact logits of the shortlisted candidates, argmax -----------------------------------------------------
    LoadVector(xs, scratch + kOffX, kHidden);
    __syncthreads();
    unsigned long long key = 0;
    for (int t = warp; t * grid + cta < kCandidates; t += kWarps) {
      const int unit = t * grid + cta;
      const int id = cand[step * kMaxItemSlots + t];
      float a0 = 0.f, a1 = 0.f;
      ring.Consume<256>(xs_addr, a0, a1);
      const float logit = WarpSum(a0 + a1);
      unsigned int bits = __float_as_uint(logit);
      bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);  // order preserving
      key = (static_cast<unsigned long long>(bits) << 32) | (static_cast<unsigned long long>(kCandidates - 1 - unit) << 18) |
            static_cast<unsigned long long>(id);
    }
    if (lane == 0) keys[warp] = key;
    __syncthreads();
    if (tid == 0) {
      unsigned long long k = 0;
      for (int w = 0; w < kWarps; ++w) k = keys[w] > k ? keys[w] : k;
      if (k != 0) atomicMax(best + step, k);
    }
    GridSync(p.sync, epoch);
    if (cta == 0 && tid == 0) p.tokens[step] = static_cast<int>(LdCg64(best + step) & 0x3ffffull);
  }
  if (tid == 0) Stamp(p.sync, 49, 1);
}

// ---- ORT kernel ---------------------------------------------------------------------------------------------------
struct TailSteps {
  TailSteps(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    epsilon_ = kernel_info.GetAttribute<float>("epsilon");
    int device = 0;
    DSPINE2_CUDA_CHECK(cudaGetDevice(&device));
    int sms = 0;
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(TailKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    int per_sm = 0;
    DSPINE2_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, TailKernel, kThreads, kSmemBytes));
    if (per_sm < 1) throw std::runtime_error("Dspine2TailSteps: the persistent kernel does not fit on an SM");
    if (sms < 64) throw std::runtime_error("Dspine2TailSteps: needs a GPU with at least 64 SMs");
    grid_ = sms;  // one CTA per SM: all resident, which the software grid barrier requires
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h_raw, const Ort::Custom::Tensor<int32_t>& candidates,
               const Ort::Custom::Tensor<BF16>& e_in_last, const Ort::Custom::Tensor<float>& u_spine,
               const Ort::Custom::Tensor<int64_t>& anchor, const Ort::Custom::Tensor<BF16>& embed,
               const Ort::Custom::Tensor<BF16>& lm_head, const Ort::Custom::Tensor<BF16>& innov_norm_w,
               const Ort::Custom::Tensor<BF16>& spine_norm_w, const Ort::Custom::Tensor<BF16>& innov_down,
               const Ort::Custom::Tensor<BF16>& innov_up, const Ort::Custom::Tensor<BF16>& hn_w,
               const Ort::Custom::Tensor<BF16>& en_w, const Ort::Custom::Tensor<BF16>& ln_w,
               const Ort::Custom::Tensor<BF16>& w_gu, const Ort::Custom::Tensor<BF16>& w_down,
               const Ort::Custom::Tensor<BF16>& pfx_norm_w, const Ort::Custom::Tensor<BF16>& w_qkv,
               const Ort::Custom::Tensor<BF16>& w_o, const Ort::Custom::Tensor<float>& alibi, Ort::Custom::Tensor<int32_t>& tokens,
               Ort::Custom::Tensor<BF16>& scratch, Ort::Custom::Tensor<int32_t>& sync) {
    if (h_raw.Shape() != std::vector<int64_t>{kSteps, kHidden}) throw std::invalid_argument("Dspine2TailSteps: h_raw must be [7, 2048]");
    if (candidates.Shape() != std::vector<int64_t>{kSteps, kCandidates})
      throw std::invalid_argument("Dspine2TailSteps: candidates must be [7, 1024] int32");
    Params p;
    p.h_raw = Ptr(h_raw);
    p.candidates = candidates.Data();
    p.e_in_last = Ptr(e_in_last);
    p.u_spine = u_spine.Data();
    p.anchor = reinterpret_cast<const long long*>(anchor.Data());
    p.embed = Ptr(embed);
    p.lm_head = Ptr(lm_head);
    p.innov_norm_w = Ptr(innov_norm_w);
    p.spine_norm_w = Ptr(spine_norm_w);
    p.innov_down = Ptr(innov_down);
    p.innov_up = Ptr(innov_up);
    p.hn_w = Ptr(hn_w);
    p.en_w = Ptr(en_w);
    p.ln_w = Ptr(ln_w);
    p.w_gu = Ptr(w_gu);
    p.w_down = Ptr(w_down);
    p.pfx_norm_w = Ptr(pfx_norm_w);
    p.w_qkv = Ptr(w_qkv);
    p.w_o = Ptr(w_o);
    p.alibi = alibi.Data();
    p.eps = epsilon_;
    p.tokens = tokens.Allocate({kSteps});
    p.scratch = Alloc(scratch, {kScratchElems});
    p.sync = reinterpret_cast<unsigned int*>(sync.Allocate({kSyncWords}));
    cudaStream_t stream = Stream(context);
    DSPINE2_CUDA_CHECK(cudaMemsetAsync(p.sync, 0, kSyncZero * sizeof(unsigned int), stream));
    TailKernel<<<grid_, kThreads, kSmemBytes, stream>>>(p);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }

  float epsilon_{};
  int grid_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<TailSteps>("Dspine2TailSteps", kProvider));

}  // namespace tail
}  // namespace
}  // namespace dspine2
