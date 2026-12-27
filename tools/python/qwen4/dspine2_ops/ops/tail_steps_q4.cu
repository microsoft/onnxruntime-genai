// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2TailStepsQ4: the tail walk of the DSpine2 drafter as ONE persistent kernel, with the six big GEMV weights
// (innov_down, innov_up, w_gu, w_down, w_qkv, w_o) stored as symmetric 4-bit codes with one BF16 scale per 32 inputs (the
// format of dspine2_quantize.quantize_weight(w, 4, "mse")). See ops/tail_steps.cu for the math of a step and for the
// structure: one CTA per SM, software grid barriers, a per-warp ring of bulk-copied weight chunks.
//
// The result is a tree of seven proposals. Evaluating a node (node 0 = the anchor) puts its token into block row
// depth(node), attends to its ancestors and gives the logits of the 1024 candidates of its children. The tree is the
// best-first one: with tree_temperature > 0 the next proposal is always the most probable child not in the tree yet, the
// probability of a path being the product of the softmax (at that temperature) of the candidate logits along it. As it only
// falls along a path, these are the seven nodes with the largest expected number of accepted tokens under the tail's own
// distribution. With tree_temperature 0 every proposal extends the last one with its best candidate: the greedy chain.
//
// Noise. A target that samples with noise which is a function of the position and the token (qwen4_sample_noise.h) picks the
// token with the largest log p + noise. The optional input `noise`, int64 [4], holds its key, the position of the anchor, and
// two floats in the third word: edge_scale (low half) and noise_scale (high half). With a noise_scale, the scores of the
// candidates are logit * edge_scale + noise_scale * noise, at temperature 1.
//
// Rounds. One node at a time takes seven rounds over the weights. But the cost of a round is the weights, not the vectors (a
// tensor core operand has eight columns), and everything before the attention depends on the token and the row of a node
// alone. A round therefore evaluates up to kBatch nodes, chosen by the same best-first search with the logits of the first
// pass standing in for the children of nodes that are not evaluated yet. The walk ends when the search meets evaluated nodes
// only, so the guesses change the number of rounds (three on average instead of seven), never the tree.
//
// Weights. regions/tail.py (pack_tail_weights) packs them into 288-byte blocks, one per (16 output rows, 32 inputs): 256 B of
// codes in the register layout of the m16n8k16 MMA A operand (word [lane][k16 step], 8 nibbles per word) and 32 B of scales
// (16 * scale of the rows g and g + 8, for the 8 values of g). The blocks of a warp's slab (the inputs are split over the 16
// warps of the CTA) are contiguous, so a warp loads its share of a phase with one bulk copy, and the layout is baked for
// exactly kCtas CTAs. The codes are dequantised in registers: a nibble is moved into the mantissa of a BF16 1 + m / 16 and one
// fused multiply-add with 16 * scale and -24 * scale yields (m - 8) * scale with a single rounding, i.e. exactly the BF16
// weight of the fake-quantised reference. The accumulation is FP32; the partial sums of the 16 warps are added in a fixed
// order. The exact logits of the candidates read BF16 rows of lm_head_w (the shortlist is dynamic).
#include "common.h"
#include "qwen4_sample_noise.h"

#include <cstdlib>
#include <optional>

namespace dspine2 {
namespace {
namespace tailq4 {

constexpr int kHidden = 2048;
constexpr int kSteps = 7;  // block rows, and proposals
constexpr int kCandidates = 1024;
constexpr int kSpine = 512;
constexpr int kLatent = 384;
constexpr int kJoint = 3 * kHidden;
constexpr int kQkv = 3 * kHidden;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;

constexpr int kBatch = 4;                   // nodes a round evaluates
constexpr int kMaxNodes = kSteps * kBatch;  // evaluated nodes: every round evaluates one that the tree needs
constexpr int kGuesses = 4;                 // the shortlist starts with the best tokens of the first pass

constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;
constexpr int kCtas = 128;         // the packed weights are laid out for this grid
constexpr int kSlots = 2;          // ring slots per warp
constexpr int kUnits = kCandidates / kCtas;  // candidates per CTA and node

constexpr int kBlockBytes = 288;  // (16 rows, 32 inputs): 256 B codes + 32 B scales
constexpr int kBlockCodes = 256;
constexpr int kIDownCtas = kLatent / 16;  // CTAs that own a tile of innov_down (24)
constexpr int kIUpWarps = kLatent / 32;   // warps that own a group of the K = 384 of innov_up (12)

// scratch (BF16 activations passed between the phases; produced and consumed inside the kernel), per node of the round
constexpr int kOffLat = 0;
constexpr int kOffEw = kOffLat + kBatch * kLatent;  // norm(e), norm(w) in the order of the MMA B registers
constexpr int kOffHBase = kOffEw + kBatch * 2 * kHidden;
constexpr int kOffAct = kOffHBase + kBatch * kHidden;  // the MLP activation, later the attention output
constexpr int kOffM = kOffAct + kBatch * kHidden;
constexpr int kOffX = kOffM + kBatch * kHidden;
constexpr int kOffLogits = kOffX + kBatch * kHidden;               // float [kBatch][1024]
constexpr int kOffQkv = kOffLogits + kBatch * 2 * kCandidates;     // q|k|v of every evaluated node
constexpr int kScratchElems = kOffQkv + kMaxNodes * kQkv;
constexpr int kSyncWords = 64;  // [0] barrier counter, [1] rounds taken

// bytes of the packed weights (see regions/tail.py)
constexpr size_t kBytesIDown = static_cast<size_t>(kIDownCtas) * kWarps * 5 * kBlockBytes;
constexpr size_t kBytesIUp = static_cast<size_t>(kCtas) * kIUpWarps * 1 * kBlockBytes;
constexpr size_t kBytesGateUp = static_cast<size_t>(kCtas) * 2 * kWarps * 12 * kBlockBytes;
constexpr size_t kBytesDown = static_cast<size_t>(kCtas) * kWarps * 4 * kBlockBytes;
constexpr size_t kBytesQkv = static_cast<size_t>(kCtas) * kWarps * 12 * kBlockBytes;
constexpr size_t kBytesO = kBytesDown;

// The evaluated nodes and the ones of the running round, identical on every CTA.
struct Nodes {
  int token[kMaxNodes];
  int row[kMaxNodes];           // depth of the node = the block row its children are candidates of
  int path[kMaxNodes][kSteps];  // the nodes from the anchor to the node itself
  int child_token[kMaxNodes][kSteps];    // of an evaluated node: its best candidates by falling probability
  float child_logp[kMaxNodes][kSteps];
};
struct Search {
  int guess_token[kSteps][kGuesses];  // per block row, from the first pass
  float guess_logp[kSteps][kGuesses];
  int token[kSteps];  // the proposals
  int parent[kSteps];
  float logp[kSteps];
  int batch;     // nodes the next round evaluates
  int complete;  // the proposals are final
};

// dynamic shared memory layout
constexpr int kXsElems = kJoint + kSpine;  // GEMV input vectors of a node in the order of the MMA B registers
constexpr int kXsBytes = kXsElems * 2;
constexpr int kSumValues = 4;  // per node: values a phase reduces over the CTA
constexpr int kMaxChunks = 7 + (kBatch * kUnits + kWarps - 1) / kWarps;  // of a warp and a round
// The largest chunk of weights is 3456 B and a candidate row 4096 B, so a slot of 4096 B takes any chunk. That needs 200 KB
// of shared memory, which data center GPUs have. Consumer GPUs allow 99 KB per CTA: kCompact copies the chunks in pieces of
// three weight blocks or a quarter of a candidate row, without the bulk copy engine (the driver reserves 3.4 GB for it on an
// RTX 5090 when a kernel first uses it), and keeps the partial sums of the third tile of a phase in the part
// of the vectors that only the innovation uses. Every sum adds the same terms in the same order in both layouts.
template <bool kCompact>
struct Smem {
  static constexpr int kSlotBytes = kCompact ? 1024 : 4096;
  static constexpr int kPieceBlocks = 3;
  static constexpr int kPieces = kCompact ? 4 : 1;  // of a candidate row
  static constexpr int kPartTiles = kCompact ? 2 : 3;
  static constexpr int kXs = kWarps * kSlots * kSlotBytes;                  // BF16 [kBatch][kXsElems]
  static constexpr int kPart = kXs + kBatch * kXsBytes;                     // float [kBatch][tiles][16 warps][16 rows] partial sums
  static constexpr int kRed = kPart + kBatch * kPartTiles * kWarps * 16 * 4;  // float [kBatch * kSumValues][16] block reductions
  static constexpr int kCand = kRed + kBatch * kSumValues * kWarps * 4;     // int [7][kUnits] candidate ids of this CTA
  static constexpr int kKeys = kCand + 256;                                 // u64 [2][16]
  static constexpr int kNodes = kKeys + 256;                                // Nodes
  static constexpr int kSearch = kNodes + (kCompact ? (sizeof(Nodes) + 15) / 16 * 16 : 3072);   // Search
  static constexpr int kChunks = kSearch + (kCompact ? (sizeof(Search) + 15) / 16 * 16 : 512);  // Chunk [16][kMaxChunks]
  static constexpr int kBar = kChunks + kWarps * kMaxChunks * 16;           // u64 [16][kSlots] mbarriers
  static constexpr int kBytes = kBar + kWarps * kSlots * 8;
};
static_assert(Smem<true>::kBytes <= 99 * 1024 && 3 * kBlockBytes <= Smem<true>::kSlotBytes, "consumer GPUs allow 99 KB");
static_assert(2 * kSpine == kWarps * 16 * 4, "the third tile of a node fits in its spine");
static_assert(sizeof(Nodes) <= 3072 && sizeof(Search) <= 512 && kSteps * kUnits * 4 <= 256, "shared memory layout");
static_assert(kMaxNodes <= 32 && kBatch == 4, "the search keeps a node per lane, the MMA two nodes per lane");

struct Params {
  const __nv_bfloat16* h_raw;
  const int* candidates;
  const __nv_bfloat16* e_in_last;
  const float* u_spine;
  const long long* anchor;
  const __nv_bfloat16* p1_logits;
  size_t vocab;
  const __nv_bfloat16* embed;
  const __nv_bfloat16* lm_head;
  const __nv_bfloat16* innov_norm_w;
  const __nv_bfloat16* spine_norm_w;
  const unsigned char* innov_down;
  const unsigned char* innov_up;
  const __nv_bfloat16* hn_w;
  const __nv_bfloat16* en_w;
  const __nv_bfloat16* ln_w;
  const unsigned char* w_gu;
  const unsigned char* w_down;
  const __nv_bfloat16* pfx_norm_w;
  const unsigned char* w_qkv;
  const unsigned char* w_o;
  const float* alibi;
  float eps;
  float inv_temperature;  // of the softmax that scores the children
  bool tree;              // best-first tree, else the greedy chain
  const unsigned long long* noise;  // null: none
  int* tokens;            // per proposal: its token, its parent node (0 = the anchor) and the log probability of its path
  int* parents;
  float* log_probs;
  __nv_bfloat16* scratch;
  unsigned int* sync;
};

// ---- PTX helpers ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t SmemAddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// The bulk copy engine and its barriers need sm_90. Below that only the compact kernel, which does without them, is launched.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define DSPINE2_TAILQ4_BULK_ASM(...) __trap()
#else
#define DSPINE2_TAILQ4_BULK_ASM(...) asm volatile(__VA_ARGS__)
#endif

__device__ __forceinline__ void MbarInit(uint32_t bar, uint32_t count) {
  DSPINE2_TAILQ4_BULK_ASM("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void MbarInval(uint32_t bar) {
  DSPINE2_TAILQ4_BULK_ASM("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void MbarExpectTx(uint32_t bar, uint32_t bytes) {
  DSPINE2_TAILQ4_BULK_ASM("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool MbarTryWait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  DSPINE2_TAILQ4_BULK_ASM(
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
// no L2 cache hint: the 27 MB of weights then stay resident in the L2 between the rounds (evict_first: +19 us)
__device__ __forceinline__ void BulkLoad(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  DSPINE2_TAILQ4_BULK_ASM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
               "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ uint4 LdShared16(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint2 LdShared8(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t LdShared4(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
// loads of data written by other CTAs of this kernel: bypass the (not coherent) L1
__device__ __forceinline__ uint2 LdCg8(const void* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float LdCgFloat(const void* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t LdCg16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float2 Bf2(uint32_t v) { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
__device__ __forceinline__ float Bf1(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ void Unpack4(uint2 v, float (&f)[4]) {
  const float2 a = Bf2(v.x), b = Bf2(v.y);
  f[0] = a.x;
  f[1] = a.y;
  f[2] = b.x;
  f[3] = b.y;
}
__device__ __forceinline__ float SumSquares(const float (&f)[4]) { return f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3]; }
__device__ __forceinline__ uint32_t PackBf2(float a, float b) {
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&r);
}
// f * r * w (the product order of the reference's rmsnorm), rounded to BF16
__device__ __forceinline__ uint2 Normalized(const float (&f)[4], float r, uint2 w) {
  float n[4];
  Unpack4(w, n);
  return make_uint2(PackBf2(f[0] * r * n[0], f[1] * r * n[1]), PackBf2(f[2] * r * n[2], f[3] * r * n[3]));
}
__device__ __forceinline__ float Silu(float x) { return x / (1.f + expf(-x)); }
// a float as an unsigned integer that orders like it
__device__ __forceinline__ uint32_t OrderedBits(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
__device__ __forceinline__ float FromOrderedBits(uint32_t bits) {
  return __uint_as_float((bits & 0x80000000u) ? (bits & 0x7fffffffu) : ~bits);
}

// ---- the tensor core GEMV -----------------------------------------------------------------------------------------
// Word layout (see regions/tail.py): lane = 4 g + t of a warp holds, for one (16 rows, 16 inputs) MMA A operand, the 8
// nibbles of its registers a0..a3 = (row g, k 2t..2t+1), (row g + 8, same k), (row g, k + 8), (row g + 8, k + 8): the
// "low" element of pair p sits in nibble slot p and the "high" element in slot p + 4, slot i at bit (3 + 4 i) mod 32.
// Rotating the word right by 4 p brings both elements of pair p to the mantissa bits 3..6 of the two BF16 halves.
__device__ __forceinline__ uint32_t Dequant(uint32_t word, int rot, uint32_t scale16, uint32_t offset24) {
  const uint32_t r = rot ? __funnelshift_r(word, word, rot) : word;
  const uint32_t t = (r & 0x00780078u) | 0x3F803F80u;  // BF16 1 + m / 16 in both halves
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(t), "r"(scale16), "r"(offset24));  // (1 + m/16) 16 s - 24 s = (m - 8) s
  return d;
}
__device__ __forceinline__ void Mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one (16 rows, 32 inputs) block in shared memory at blk, x fragments of its two k16 steps
__device__ __forceinline__ void TileGroup(float (&acc)[4], uint32_t blk, int lane, uint2 x0, uint2 x1) {
  const uint2 cw = LdShared8(blk + 8 * lane);
  const uint32_t sc = LdShared4(blk + kBlockCodes + 4 * (lane >> 2));  // 16 s of row g (low half), of row g + 8
  const uint32_t s_g = __byte_perm(sc, sc, 0x1010);
  const uint32_t s_g8 = __byte_perm(sc, sc, 0x3232);
  const __nv_bfloat162 m15 = __float2bfloat162_rn(-1.5f);
  __nv_bfloat162 t_g = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_g), m15);
  __nv_bfloat162 t_g8 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&s_g8), m15);
  const uint32_t o_g = *reinterpret_cast<uint32_t*>(&t_g), o_g8 = *reinterpret_cast<uint32_t*>(&t_g8);
  Mma16816(acc, Dequant(cw.x, 0, s_g, o_g), Dequant(cw.x, 4, s_g8, o_g8), Dequant(cw.x, 8, s_g, o_g), Dequant(cw.x, 12, s_g8, o_g8),
           x0.x, x0.y);
  Mma16816(acc, Dequant(cw.y, 0, s_g, o_g), Dequant(cw.y, 4, s_g8, o_g8), Dequant(cw.y, 8, s_g, o_g), Dequant(cw.y, 12, s_g8, o_g8),
           x1.x, x1.y);
}
// NTILE tiles x NG groups of a warp slab (tiles outermost) against the groups [group, group + NG) of the vectors. Column n of
// the B operand, held by the lanes 4 n .. 4 n + 3, is node n % kBatch. kInnovation: the vector is [diff | spine], whose spine
// lies behind the joint vector.
template <int NTILE, int NG, bool kInnovation = false>
__device__ __forceinline__ void MmaSlab(uint32_t slab, uint32_t xs, int group, int lane, float (&acc)[NTILE][4]) {
  const uint32_t x = xs + ((lane >> 2) % kBatch) * kXsBytes + 8 * (lane & 3);
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
    int g = group + gi;
    if (kInnovation && g >= kHidden / 32) g += (kJoint - kHidden) / 32;
    const uint2 x0 = LdShared8(x + 64 * g);
    const uint2 x1 = LdShared8(x + 64 * g + 32);
#pragma unroll
    for (int j = 0; j < NTILE; ++j) TileGroup(acc[j], slab + (j * NG + gi) * kBlockBytes, lane, x0, x1);
  }
}
// the vector in the B register order: bytes 32 ks + 8 t + 4 half + 2 e hold x[16 ks + 8 half + 2 t + e]; a thread stores 4
// consecutive elements 4 idx .. 4 idx + 3
__device__ __forceinline__ void StoreX4(unsigned char* base, int idx, uint2 v) {
  const int q = idx & 3;
  unsigned char* p = base + 32 * (idx >> 2) + 16 * (q & 1) + 4 * (q >> 1);
  *reinterpret_cast<uint32_t*>(p) = v.x;
  *reinterpret_cast<uint32_t*>(p + 8) = v.y;
}
template <bool kCompact>
__device__ __forceinline__ float* PartAt(float* part, int node, int tile, int warp, int row) {
  if (kCompact && tile == 2) {
    unsigned char* xs = reinterpret_cast<unsigned char*>(part) - kBatch * kXsBytes;
    return reinterpret_cast<float*>(xs + node * kXsBytes + 2 * kJoint) + warp * 16 + row;
  }
  return part + ((node * Smem<kCompact>::kPartTiles + tile) * kWarps + warp) * 16 + row;
}
// the partial dot products of a warp: a lane holds the columns 2 t and 2 t + 1 (t = lane % 4) of the rows g and g + 8
template <bool kCompact, int NTILE>
__device__ __forceinline__ void PartStore(float* part, int warp, int lane, const float (&acc)[NTILE][4], int tile0 = 0) {
  const int t = lane & 3, g = lane >> 2;
  if (t < kBatch / 2) {
#pragma unroll
    for (int j = 0; j < NTILE; ++j) {
      *PartAt<kCompact>(part, 2 * t, tile0 + j, warp, g) = acc[j][0];
      *PartAt<kCompact>(part, 2 * t + 1, tile0 + j, warp, g) = acc[j][1];
      *PartAt<kCompact>(part, 2 * t, tile0 + j, warp, g + 8) = acc[j][2];
      *PartAt<kCompact>(part, 2 * t + 1, tile0 + j, warp, g + 8) = acc[j][3];
    }
  }
}
template <bool kCompact>
__device__ __forceinline__ float PartSum(float* part, int node, int tile, int row, int nwarps) {
  float s = 0.f;
  for (int w = 0; w < nwarps; ++w) s += *PartAt<kCompact>(part, node, tile, w, row);
  return s;
}

// ---- grid barrier -------------------------------------------------------------------------------------------------
// counter: zeroed before the launch; the barrier number n (1-based) completes when it reaches n * gridDim.x
__device__ __forceinline__ void GridSync(unsigned int* counter, unsigned int& epoch) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int target = ++epoch * gridDim.x;
    // release / acquire on the counter (the __syncthreads before and after order the other threads of the CTA)
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(counter) : "memory");
    unsigned int v;
    const long long start = clock64();
    while (true) {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
      if (v >= target) break;
      if (clock64() - start > 4000000000ll) __trap();
    }
  }
  __syncthreads();
}

// ---- per-warp weight ring ---------------------------------------------------------------------------------------
// one bulk copy of a warp
struct Chunk {
  const void* source;
  uint32_t bytes, pad;
};

template <bool kCompact>
struct Ring {
  using Layout = Smem<kCompact>;
  Chunk* chunks;  // shared: the copies of a round in the order of their use, the candidate rows last
  uint32_t ring_addr, bar_addr;
  int lane;
  int slot;
  uint32_t parity;
  // The next chunk to copy, and the chunks of a round. The candidate rows of a round (which depend on its nodes) come after
  // more than kSlots chunks of weights, so none of them is copied before the round has set them.
  int fill, weights, size;
  uint32_t copied;  // bytes of the chunk `fill` that are already copied (kCompact)

  // the slabs of the packed weights that belong to this warp
  __device__ __forceinline__ void Init(const Params& p, int warp, int cta) {
    int n = 0;
    const auto add = [&](const unsigned char* weights_base, size_t index, uint32_t bytes) {
      if (lane == 0) {
        chunks[n].source = weights_base + index * bytes;
        chunks[n].bytes = bytes;
      }
      ++n;
    };
    const size_t slab = static_cast<size_t>(cta) * kWarps + warp;
    if (cta < kIDownCtas) add(p.innov_down, slab, 5 * kBlockBytes);
    if (warp < kIUpWarps) add(p.innov_up, static_cast<size_t>(cta) * kIUpWarps + warp, kBlockBytes);
    add(p.w_gu, 2 * static_cast<size_t>(cta) * kWarps + warp, 12 * kBlockBytes);
    add(p.w_gu, (2 * static_cast<size_t>(cta) + 1) * kWarps + warp, 12 * kBlockBytes);
    add(p.w_down, slab, 4 * kBlockBytes);
    add(p.w_qkv, slab, 12 * kBlockBytes);
    add(p.w_o, slab, 4 * kBlockBytes);
    weights = size = n;
    fill = slot = 0;
    copied = 0;
    parity = 0;
  }
  // the candidate rows of the round: rows[b] is the block row of its node b
  __device__ __forceinline__ void SetCandidates(const Params& p, const int* cand, const int* rows, int count, int warp) {
    size = weights;
    for (int unit = warp; unit < count * kUnits; unit += kWarps) {
      if (lane == 0) {
        const int id = cand[rows[unit / kUnits] * kUnits + unit % kUnits];
        chunks[size].source = p.lm_head + static_cast<size_t>(id) * kHidden;
        chunks[size].bytes = kHidden * 2;
      }
      ++size;
    }
    __syncwarp();
  }
  // (whole warp) starts the next copy into ring slot s
  __device__ __forceinline__ void IssueNext(int s) {
    if constexpr (kCompact) {
      const uint32_t left = chunks[fill].bytes - copied;
      const uint32_t bytes = min(left, static_cast<uint32_t>(fill < weights ? Layout::kPieceBlocks * kBlockBytes : Layout::kSlotBytes));
      const unsigned char* source = static_cast<const unsigned char*>(chunks[fill].source) + copied;
      const uint32_t destination = ring_addr + s * Layout::kSlotBytes;
#pragma unroll
      for (uint32_t offset = 16 * lane; offset < Layout::kSlotBytes; offset += 512) {
        if (offset < bytes) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(destination + offset), "l"(source + offset) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      copied += bytes;
      if (bytes < left) return;
      copied = 0;
    } else if (lane == 0) {
      const uint32_t bar = bar_addr + 8 * s;
      const uint32_t bytes = chunks[fill].bytes;
      DSPINE2_TAILQ4_BULK_ASM("fence.proxy.async.shared::cta;" ::: "memory");
      MbarExpectTx(bar, bytes);
      BulkLoad(ring_addr + s * Layout::kSlotBytes, chunks[fill].source, bytes, bar);
    }
    if (++fill == size) fill = 0;
  }
  // waits for the oldest chunk and returns its shared memory address
  __device__ __forceinline__ uint32_t Wait() {
    if constexpr (kCompact) {
      asm volatile("cp.async.wait_group %0;" ::"n"(kSlots - 1) : "memory");  // all but the later slots
      __syncwarp();
    } else {
      MbarWait(bar_addr + 8 * slot, parity);
    }
    return ring_addr + slot * Layout::kSlotBytes;
  }
  __device__ __forceinline__ void NextSlot() {
    if (++slot == kSlots) {
      slot = 0;
      parity ^= 1;
    }
  }
  // done with the chunk: refills its slot
  __device__ __forceinline__ void Release() {
    __syncwarp();
    IssueNext(slot);
    NextSlot();
  }
  // waits for the chunks nobody will read
  __device__ __forceinline__ void Drain() {
    if constexpr (kCompact) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      return;
    }
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
      MbarWait(bar_addr + 8 * slot, parity);
      NextSlot();
    }
  }
  // a tensor core GEMV over one chunk: NTILE tiles x NG groups, of which the warp `warp` handles its share
  template <int NTILE, int NG, bool kInnovation = false>
  __device__ __forceinline__ void Mma(uint32_t xs, int warp, float (&acc)[NTILE][4]) {
    if constexpr (kCompact) {
      constexpr int kBlocks = NTILE * NG;
#pragma unroll
      for (int first = 0; first < kBlocks; first += Layout::kPieceBlocks) {
        const uint32_t piece = Wait();
#pragma unroll
        for (int i = first; i < kBlocks && i < first + Layout::kPieceBlocks; ++i) {
          MmaSlab<1, 1, kInnovation>(piece + (i - first) * kBlockBytes, xs, NG * warp + i % NG, lane,
                                     *reinterpret_cast<float(*)[1][4]>(&acc[i / NG]));
        }
        Release();
      }
    } else {
      const uint32_t slab = Wait();
      MmaSlab<NTILE, NG, kInnovation>(slab, xs, NG * warp, lane, acc);
      Release();
    }
  }
  // <w, x> of a BF16 row of 2048 elements (natural order) into a0 / a1
  __device__ __forceinline__ void Dot2048(uint32_t x_addr, float& a0, float& a1) {
    constexpr int kLoads = 8 / Layout::kPieces;
#pragma unroll
    for (int piece = 0; piece < Layout::kPieces; ++piece) {
      const uint32_t w_addr = Wait();
      uint4 wv[kLoads], xv[kLoads];
#pragma unroll
      for (int j = 0; j < kLoads; ++j) {
        wv[j] = LdShared16(w_addr + 16 * (lane + 32 * j));
        xv[j] = LdShared16(x_addr + 16 * (lane + 32 * (piece * kLoads + j)));
      }
#pragma unroll
      for (int j = 0; j < kLoads; ++j) {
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
      Release();
    }
  }
};

// ---- block level helpers ------------------------------------------------------------------------------------------
// sums of N <= 16 per-thread values over the CTA (deterministic order); `red` is [N][kWarps] floats in shared memory
template <int N>
__device__ __forceinline__ void BlockSums(float (&v)[N], float* red) {
  static_assert(N <= kWarps && kWarps <= 32, "a warp per value, a lane per warp");
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = WarpSum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) red[i * kWarps + warp] = v[i];
  }
  __syncthreads();
  if (warp < N) {
    const float total = WarpSum(lane < kWarps ? red[warp * kWarps + lane] : 0.f);
    if (lane == 0) red[warp * kWarps] = total;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = red[i * kWarps];
}

// Copies BF16 [kBatch][N] written by other CTAs from global memory into the vectors of the nodes (all threads): into the order
// of the MMA B registers, or as they are. The loads of all nodes, also of those the round does not have, are in flight
// together, and Load and Store can be apart to overlap them with other work.
template <int N>
struct Vectors {
  static constexpr int kQuads = N / 4;
  static constexpr int kLoads = (kBatch * kQuads + kThreads - 1) / kThreads;
  uint2 v[kLoads];

  __device__ __forceinline__ void Load(const __nv_bfloat16* src) {
#pragma unroll
    for (int k = 0; k < kLoads; ++k) {
      if (kLoads > 1 || threadIdx.x < kBatch * kQuads) v[k] = LdCg8(src + 4 * (threadIdx.x + k * kThreads));
    }
  }
  template <bool kReorder>
  __device__ __forceinline__ void Store(unsigned char* xs, int offset = 0) const {  // `offset` elements behind their start
#pragma unroll
    for (int k = 0; k < kLoads; ++k) {
      if (kLoads > 1 || threadIdx.x < kBatch * kQuads) {
        const int i = threadIdx.x + k * kThreads, b = i / kQuads, q = i % kQuads;
        unsigned char* x = xs + b * kXsBytes + 2 * offset;
        if (kReorder) {
          StoreX4(x, q, v[k]);
        } else {
          reinterpret_cast<uint2*>(x)[q] = v[k];
        }
      }
    }
  }
};
template <bool kReorder, int N>
__device__ __forceinline__ void LoadVectors(unsigned char* xs, const __nv_bfloat16* src) {
  Vectors<N> vectors;
  vectors.Load(src);
  vectors.template Store<kReorder>(xs);
}
// The root mean square normalisation of the kHidden values a thread quad-wise holds of every node, into their vectors.
__device__ __forceinline__ void NormalizeVectors(const Params& p, const __nv_bfloat16* src, const __nv_bfloat16* norm_w, unsigned char* xs,
                                                 float* red) {
  const int tid = threadIdx.x;
  uint2 v[kBatch];
#pragma unroll
  for (int b = 0; b < kBatch; ++b) v[b] = LdCg8(src + b * kHidden + tid * 4);
  const uint2 w = __ldg(reinterpret_cast<const uint2*>(norm_w) + tid);
  float sums[kBatch], f[kBatch][4];
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    Unpack4(v[b], f[b]);
    sums[b] = SumSquares(f[b]);
  }
  BlockSums(sums, red);
#pragma unroll
  for (int b = 0; b < kBatch; ++b) StoreX4(xs + b * kXsBytes, tid, Normalized(f[b], rsqrtf(sums[b] * (1.f / kHidden) + p.eps), w));
}

// ---- attention of a node over its path (warp h = head h) ----------------------------------------------------------
// `path` are the step + 1 nodes from the anchor to the node, i.e. the slots of their keys and values; the 2048 outputs go to
// `out` in the order of the MMA B registers
__device__ __forceinline__ void Attention(const Params& p, int step, const int* path, unsigned char* out) {
  const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
  const __nv_bfloat16* qkv = p.scratch + kOffQkv + h * kHeadDim + lane * 4;
  const uint2 qv = LdCg8(qkv + path[step] * kQkv);
  uint2 kv[kSteps], vv[kSteps];
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    if (j <= step) {
      const __nv_bfloat16* slot = qkv + path[j] * kQkv;
      kv[j] = LdCg8(slot + kHidden);
      vv[j] = LdCg8(slot + 2 * kHidden);
    }
  }
  float q[4];
  Unpack4(qv, q);
  float sc[kSteps];
#pragma unroll
  for (int j = 0; j < kSteps; ++j) {
    sc[j] = 0.f;
    if (j <= step) {
      float k[4];
      Unpack4(kv[j], k);
      sc[j] = fmaf(q[3], k[3], fmaf(q[2], k[2], fmaf(q[1], k[1], q[0] * k[0])));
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
      float v[4];
      Unpack4(vv[j], v);
#pragma unroll
      for (int i = 0; i < 4; ++i) o[i] = fmaf(pj, v[i], o[i]);
    }
  }
  StoreX4(out, threadIdx.x, make_uint2(PackBf2(o[0], o[1]), PackBf2(o[2], o[3])));  // elements h * 128 + lane * 4 ..
}

struct Noise {
  unsigned long long key;
  long long anchor;
  float edge_scale, noise_scale;

  __device__ __forceinline__ explicit Noise(const unsigned long long* words) : key(0), anchor(0), edge_scale(1.f), noise_scale(0.f) {
    if (words == nullptr) return;
    key = __ldg(words);
    anchor = static_cast<long long>(__ldg(words + 1));
    const unsigned long long scales = __ldg(words + 2);
    edge_scale = __uint_as_float(static_cast<uint32_t>(scales));
    noise_scale = __uint_as_float(static_cast<uint32_t>(scales >> 32));
  }
  __device__ __forceinline__ bool Active() const { return noise_scale != 0.f; }
  // of the candidates of a block row, the successors of the token at anchor + row
  __device__ __forceinline__ unsigned long long RowKey(int row) const { return Qwen4PositionNoiseKey(key, anchor + row + 1); }
  __device__ __forceinline__ float Score(float logit, unsigned long long row_key, int token) const {
    return logit * edge_scale + noise_scale * Qwen4GumbelNoise(row_key, token);
  }
};

// ---- the search ----------------------------------------------------------------------------------------------------
// The first pass's best tokens of every block row with their log probabilities among each other (all threads).
__device__ __forceinline__ void LoadGuesses(const Params& p, const Noise& noise, Search* search) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (noise.Active()) {  // the best ones are anywhere in the shortlist
    if (warp >= kSteps) return;
    constexpr int kHeld = kCandidates / 32;
    const unsigned long long row_key = noise.RowKey(warp);
    int token[kHeld];
    float score[kHeld];
#pragma unroll
    for (int i = 0; i < kHeld; ++i) token[i] = __ldg(p.candidates + warp * kCandidates + 32 * i + lane);
#pragma unroll
    for (int i = 0; i < kHeld; ++i) score[i] = __bfloat162float(__ldg(p.p1_logits + warp * p.vocab + token[i]));
#pragma unroll
    for (int i = 0; i < kHeld; ++i) score[i] = noise.Score(score[i], row_key, token[i]);
    float mine = -INFINITY;
#pragma unroll
    for (int r = 0; r < kGuesses; ++r) {
      float best = -INFINITY;
      int held = 0;
#pragma unroll
      for (int i = 0; i < kHeld; ++i) {
        if (score[i] > best) {
          best = score[i];
          held = i;
        }
      }
      const float top = WarpMax(best);
      const int winner = __ffs(__ballot_sync(0xffffffffu, best == top)) - 1;
      const int top_token = __shfl_sync(0xffffffffu, token[held], winner);
      if (lane == winner) score[held] = -INFINITY;
      if (lane == r) {
        search->guess_token[warp][r] = top_token;
        mine = top;
      }
    }
    const float mx = WarpMax(mine);
    const float sum = WarpSum(expf(mine - mx));
    if (lane < kGuesses) search->guess_logp[warp][lane] = mine - mx - logf(sum);
    return;
  }
  if (warp < kSteps) {
    float logit = -INFINITY;
    if (lane < kGuesses) {
      const int token = __ldg(p.candidates + warp * kCandidates + lane);
      logit = __bfloat162float(__ldg(p.p1_logits + warp * p.vocab + token));
      search->guess_token[warp][lane] = token;
    }
    const float mx = WarpMax(logit);
    const float sum = WarpSum(expf(logit - mx));
    if (lane < kGuesses) search->guess_logp[warp][lane] = logit - mx - logf(sum);
  }
}

// Ranks the candidates of the nodes [first, first + count) the round evaluated (their logits are complete in global memory).
// Four warps serve a node, a thread holds 8 of its candidates.
__device__ __forceinline__ void RankChildren(const Params& p, const Noise& noise, int first, int count, const float* logits, Nodes* nodes,
                                             unsigned long long* keys, float* red) {
  constexpr int kNodeWarps = kWarps / kBatch;
  constexpr int kNodeThreads = kNodeWarps * 32;
  constexpr int kHeld = kCandidates / kNodeThreads;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int b = warp / kNodeWarps, w0 = b * kNodeWarps, node = first + b;
  const int offset = (warp - w0) * 32 + lane;
  const bool active = b < count;
  const int row = active ? nodes->row[node] : 0;

  float v[kHeld];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < kHeld; ++i) {
    v[i] = LdCgFloat(logits + b * kCandidates + i * kNodeThreads + offset);
    if (!noise.Active()) mx = fmaxf(mx, v[i]);
  }
  const float inv_temperature = noise.Active() ? 1.f : p.inv_temperature;
  if (noise.Active()) {
    const unsigned long long row_key = noise.RowKey(row);
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      v[i] = noise.Score(v[i], row_key, __ldg(p.candidates + row * kCandidates + i * kNodeThreads + offset));
      mx = fmaxf(mx, v[i]);
    }
  }
  mx = WarpMax(mx);
  if (lane == 0) red[warp] = mx;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < kNodeWarps; ++w) mx = fmaxf(mx, red[w0 + w]);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kHeld; ++i) sum += expf((v[i] - mx) * inv_temperature);
  sum = WarpSum(sum);
  if (lane == 0) red[kWarps + warp] = sum;
  __syncthreads();
  sum = 0.f;
#pragma unroll
  for (int w = 0; w < kNodeWarps; ++w) sum += red[kWarps + w0 + w];
  const float log_sum = logf(sum);

  uint32_t bits[kHeld];
#pragma unroll
  for (int i = 0; i < kHeld; ++i) bits[i] = OrderedBits(v[i]);
  // a node at depth d comes after d proposals, so at most kSteps - d of its children can follow
  int ranks = 1;
  if (p.tree) {
    int top = kSteps;
    for (int i = 0; i < count; ++i) top = min(top, nodes->row[first + i]);
    ranks = kSteps - top;
  }
  int unit_of_rank = 0;
  float logp_of_rank = 0.f;
  for (int r = 0; r < ranks; ++r) {
    uint32_t best = 0;
    int held = 0;
#pragma unroll
    for (int i = 0; i < kHeld; ++i) {
      if (bits[i] > best) {
        best = bits[i];
        held = i;
      }
    }
    const uint32_t warp_best = __reduce_max_sync(0xffffffffu, best);
    const uint32_t mine = best == warp_best ? static_cast<uint32_t>(held * kNodeThreads + offset) : 0xffffu;
    const uint32_t warp_unit = __reduce_min_sync(0xffffffffu, mine);  // the first of equal logits wins
    unsigned long long* round = keys + (r & 1) * kWarps;              // the other half may still be read
    if (lane == 0) round[warp] = (static_cast<unsigned long long>(warp_best) << 32) | (0xffffu - warp_unit);
    __syncthreads();
    unsigned long long k = 0;
#pragma unroll
    for (int w = 0; w < kNodeWarps; ++w) k = round[w0 + w] > k ? round[w0 + w] : k;
    const int unit = 0xffff - static_cast<int>(k & 0xffffu);
    if (unit % kNodeThreads == offset) bits[unit / kNodeThreads] = 0;
    if (lane == r) {
      unit_of_rank = unit;
      logp_of_rank = (FromOrderedBits(static_cast<uint32_t>(k >> 32)) - mx) * inv_temperature - log_sum;
    }
  }
  if (active && warp == w0 && lane < ranks && row < kSteps) {
    nodes->child_token[node][lane] = __ldg(p.candidates + row * kCandidates + unit_of_rank);
    nodes->child_logp[node][lane] = logp_of_rank;
  }
}

// Best-first search over the nodes known so far (warp 0; the block synchronises after it). Children of evaluated nodes come
// with their exact probabilities, those of other nodes with the first pass's guesses. The first seven picks are the proposals:
// they are final once every parent, and every pick but the last, is evaluated. Otherwise the first picks that are not become
// the next round. Lane i holds the i-th picked node and, independently, the known node i.
__device__ __forceinline__ void SearchTree(const Params& p, int known, Nodes* nodes, Search* search) {
  const int lane = threadIdx.x & 31;
  constexpr uint32_t kAll = 0xffffffffu;
  // the known nodes by (parent, token)
  int known_token = -1, known_parent = -1;
  if (lane > 0 && lane < known) {
    known_token = nodes->token[lane];
    known_parent = nodes->path[lane][nodes->row[lane] - 1];
  }
  int batch = 0;
  bool final = true, complete = false;
  // the picked node of the lane: its slot in `nodes` (-1: neither known nor in the round) and its best child not picked yet
  int slot = -1, row = 0, rank = 0, next_token = 0;
  bool evaluated = false;
  float logp = 0.f, next_logp = -INFINITY;
  const auto load_next = [&]() {
    next_logp = -INFINITY;
    if (row >= kSteps) return;
    if (evaluated) {
      if (rank < (p.tree ? kSteps - row : 1)) {
        next_logp = logp + nodes->child_logp[slot][rank];
        next_token = nodes->child_token[slot][rank];
      }
    } else if (rank < (p.tree ? kGuesses : 1)) {
      next_logp = logp + search->guess_logp[row][rank];
      next_token = search->guess_token[row][rank];
    }
  };
  if (known == 0) {
    batch = 1;
    final = false;
    if (lane == 0) {
      nodes->token[0] = static_cast<int>(__ldg(p.anchor));
      nodes->row[0] = 0;
      nodes->path[0][0] = 0;
    }
    __syncwarp();
  }
  if (lane == 0) {
    slot = 0;
    evaluated = known > 0;
    load_next();
  }
  for (int pick = 1; pick < 32; ++pick) {
    const uint32_t key = OrderedBits(next_logp);
    const uint32_t best = __reduce_max_sync(kAll, key);
    if (best <= OrderedBits(-INFINITY)) break;
    const int winner = __ffs(__ballot_sync(kAll, key == best)) - 1;
    const int token = __shfl_sync(kAll, next_token, winner);
    const float child_logp = __shfl_sync(kAll, next_logp, winner);
    const int parent_slot = __shfl_sync(kAll, slot, winner);
    const int child_row = __shfl_sync(kAll, row, winner) + 1;
    const bool parent_evaluated = __shfl_sync(kAll, static_cast<int>(evaluated), winner) != 0;
    if (lane == winner) {
      ++rank;
      load_next();
    }
    if (!parent_evaluated) final = false;
    if (lane == 0 && pick <= kSteps) {
      search->token[pick - 1] = token;
      search->parent[pick - 1] = winner;
      search->logp[pick - 1] = child_logp;
    }
    int child_slot = -1;
    if (parent_slot >= 0) {
      const uint32_t match = __ballot_sync(kAll, known_token == token && known_parent == parent_slot);
      if (match != 0) child_slot = __ffs(match) - 1;
    }
    const bool child_evaluated = child_slot >= 0 && child_slot < known;
    if (!child_evaluated && child_row < kSteps) {
      if (pick < kSteps) final = false;  // the last proposal has no children: its logits are not needed
      if (child_slot < 0 && parent_slot >= 0 && batch < kBatch) {
        child_slot = known + batch++;
        if (lane == child_slot) {
          known_token = token;
          known_parent = parent_slot;
        }
        if (lane == 0) {
          nodes->token[child_slot] = token;
          nodes->row[child_slot] = child_row;
        }
        if (lane < child_row) nodes->path[child_slot][lane] = nodes->path[parent_slot][lane];
        if (lane == child_row) nodes->path[child_slot][lane] = child_slot;
        __syncwarp();
      }
    }
    if (lane == pick) {
      slot = child_slot;
      row = child_row;
      evaluated = child_evaluated;
      logp = child_logp;
      rank = 0;
      load_next();
    } else if (!p.tree) {
      next_logp = -INFINITY;  // a chain only grows at its end
    }
    if (pick >= kSteps && final) {
      complete = true;
      break;
    }
    if (!final && batch == kBatch) break;
  }
  if (lane == 0) {
    search->batch = batch;
    search->complete = complete ? 1 : 0;
  }
}

// ---- the kernel ----------------------------------------------------------------------------------------------------
template <bool kCompact>
__global__ void __launch_bounds__(kThreads, 1) TailKernel(Params p) {
  using Layout = Smem<kCompact>;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
  unsigned char* xs = smem + Layout::kXs;
  float* part = reinterpret_cast<float*>(smem + Layout::kPart);
  float* red = reinterpret_cast<float*>(smem + Layout::kRed);
  int* cand = reinterpret_cast<int*>(smem + Layout::kCand);
  unsigned long long* keys = reinterpret_cast<unsigned long long*>(smem + Layout::kKeys);
  Nodes* nodes = reinterpret_cast<Nodes*>(smem + Layout::kNodes);
  Search* search = reinterpret_cast<Search*>(smem + Layout::kSearch);
  const uint32_t xs_addr = SmemAddr(xs);
  __nv_bfloat16* scratch = p.scratch;
  float* logits = reinterpret_cast<float*>(scratch + kOffLogits);

  // candidate ids of the units this CTA handles
  if (tid < kSteps * kUnits) cand[tid] = __ldg(p.candidates + (tid / kUnits) * kCandidates + (tid % kUnits) * kCtas + cta);
  const Noise noise(p.noise);
  LoadGuesses(p, noise, search);
  Ring<kCompact> ring;
  ring.chunks = reinterpret_cast<Chunk*>(smem + Layout::kChunks) + warp * kMaxChunks;
  ring.ring_addr = SmemAddr(smem) + warp * kSlots * Layout::kSlotBytes;
  ring.bar_addr = SmemAddr(smem + Layout::kBar) + warp * kSlots * 8;
  ring.lane = lane;
  ring.Init(p, warp, cta);
  if (!kCompact && lane == 0) {
    for (int s = 0; s < kSlots; ++s) MbarInit(ring.bar_addr + 8 * s, 1);
    DSPINE2_TAILQ4_BULK_ASM("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < kSlots; ++s) ring.IssueNext(s);
  unsigned int epoch = 0;

  int known = 0;  // evaluated nodes; the round evaluates the nodes [known, known + count)
  int rounds = 0;
  while (true) {
    if (warp == 0) SearchTree(p, known, nodes, search);
    __syncthreads();
    if (search->complete || rounds == kSteps) break;
    const int count = search->batch;
    ring.SetCandidates(p, cand, nodes->row + known, count, warp);
    ++rounds;

    // ---- phase 0: token -> e, w, diff, spine -> in_lat = silu(innov_down @ [diff, spine]) -----------------------------
    // The CTAs of innov_down normalise the innovation, which replaces the joint vector's first third and lies behind it; the
    // next ones normalise e and w, the other two thirds of the joint vector, one row each.
    if (cta < kIDownCtas) {
      float sums[2 * kBatch], d[kBatch][4], u[kBatch][4];
      {
        uint2 e[kBatch], i[kBatch];
        float4 s[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {  // the vectors of the nodes the round does not have repeat the last one
          const int node = known + min(b, count - 1);
          const size_t tok = static_cast<size_t>(nodes->token[node]), row = static_cast<size_t>(nodes->row[node]);
          e[b] = __ldg(reinterpret_cast<const uint2*>(p.embed + tok * kHidden) + tid);
          i[b] = __ldg(reinterpret_cast<const uint2*>(p.e_in_last + row * kHidden) + tid);
          s[b] = __ldg(reinterpret_cast<const float4*>(p.u_spine + row * kSpine) + tid % (kSpine / 4));
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          float ev[4];
          Unpack4(e[b], ev);
          Unpack4(i[b], d[b]);
#pragma unroll
          for (int k = 0; k < 4; ++k) d[b][k] = RoundBf16(ev[k] - d[b][k]);
          u[b][0] = RoundBf16(s[b].x);
          u[b][1] = RoundBf16(s[b].y);
          u[b][2] = RoundBf16(s[b].z);
          u[b][3] = RoundBf16(s[b].w);
          sums[2 * b] = SumSquares(d[b]);
          sums[2 * b + 1] = tid < kSpine / 4 ? SumSquares(u[b]) : 0.f;
        }
      }
      const uint2 nd = __ldg(reinterpret_cast<const uint2*>(p.innov_norm_w) + tid);
      const uint2 ns = __ldg(reinterpret_cast<const uint2*>(p.spine_norm_w) + tid % (kSpine / 4));
      BlockSums(sums, red);
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        unsigned char* x = xs + b * kXsBytes;
        StoreX4(x, tid, Normalized(d[b], rsqrtf(sums[2 * b] * (1.f / kHidden) + p.eps), nd));
        if (tid < kSpine / 4) StoreX4(x + 2 * kJoint, tid, Normalized(u[b], rsqrtf(sums[2 * b + 1] * (1.f / kSpine) + p.eps), ns));
      }
      __syncthreads();
      float acc[1][4] = {};  // one tile of 16 latent rows per CTA, K = 2560 = 80 groups, 5 per warp
      ring.template Mma<1, 5, true>(xs_addr, warp, acc);
      PartStore<kCompact, 1>(part, warp, lane, acc);
      __syncthreads();
      if (tid < 16 * count) {
        const int b = tid >> 4, r = tid & 15;
        scratch[kOffLat + b * kLatent + 16 * cta + r] = __float2bfloat16_rn(Silu(RoundBf16(PartSum<kCompact>(part, b, 0, r, kWarps))));
      }
    } else if (cta < kIDownCtas + 2 * count) {
      const int b = (cta - kIDownCtas) / 2;
      const bool head = (cta - kIDownCtas) % 2 != 0;
      const size_t tok = static_cast<size_t>(nodes->token[known + b]);
      float v[4];
      Unpack4(__ldg(reinterpret_cast<const uint2*>((head ? p.lm_head : p.embed) + tok * kHidden) + tid), v);
      const uint2 nw = __ldg(reinterpret_cast<const uint2*>(head ? p.ln_w : p.en_w) + tid);
      float sum[1] = {SumSquares(v)};
      BlockSums(sum, red);
      StoreX4(reinterpret_cast<unsigned char*>(scratch + kOffEw + (2 * b + (head ? 1 : 0)) * kHidden), tid,
              Normalized(v, rsqrtf(sum[0] * (1.f / kHidden) + p.eps), nw));
    }
    GridSync(p.sync, epoch);

    // ---- phase 1: h_base = h_raw[row] + innov_up @ in_lat -------------------------------------------------------------
    Vectors<2 * kHidden> joint;  // norm(e) and norm(w), for phase 2
    joint.Load(scratch + kOffEw);
    LoadVectors<true, kLatent>(xs, scratch + kOffLat);
    __syncthreads();
    {
      float acc[1][4] = {};
      if (warp < kIUpWarps) {  // K = 384 = 12 groups, 1 per warp
        ring.template Mma<1, 1>(xs_addr, warp, acc);
        PartStore<kCompact, 1>(part, warp, lane, acc);
      }
      __syncthreads();
      if (tid < 16 * count) {
        const int b = tid >> 4, r = tid & 15, unit = 16 * cta + r;
        const float base = __bfloat162float(__ldg(p.h_raw + nodes->row[known + b] * kHidden + unit));
        scratch[kOffHBase + b * kHidden + unit] = __float2bfloat16_rn(base + RoundBf16(PartSum<kCompact>(part, b, 0, r, kIUpWarps)));
      }
    }
    joint.Store<false>(xs, kHidden);
    GridSync(p.sync, epoch);

    // ---- phase 2: joint = [norm(h_base), norm(e), norm(w)]; act = silu(gate) * up ----------------------------------------
    NormalizeVectors(p, scratch + kOffHBase, p.hn_w, xs, red);
    __syncthreads();
    // K = 6144 = 192 groups, 12 per warp; chunk 0 = the gate tile, chunk 1 = the up tile
    for (int tile = 0; tile < 2; ++tile) {
      float acc[1][4] = {};
      ring.template Mma<1, 12>(xs_addr, warp, acc);
      PartStore<kCompact, 1>(part, warp, lane, acc, tile);
    }
    __syncthreads();
    if (tid < 16 * count) {
      const int b = tid >> 4, r = tid & 15;
      const float gv = RoundBf16(PartSum<kCompact>(part, b, 0, r, kWarps));
      const float uv = RoundBf16(PartSum<kCompact>(part, b, 1, r, kWarps));
      scratch[kOffAct + b * kHidden + 16 * cta + r] = __float2bfloat16_rn(Silu(gv) * uv);
    }
    GridSync(p.sync, epoch);

    // ---- phase 3: m = h_base + down @ act ---------------------------------------------------------------------------------
    LoadVectors<true, kHidden>(xs, scratch + kOffAct);
    __syncthreads();
    {
      float acc[1][4] = {};
      ring.template Mma<1, 4>(xs_addr, warp, acc);
      PartStore<kCompact, 1>(part, warp, lane, acc);
      __syncthreads();
      if (tid < 16 * count) {
        const int b = tid >> 4, r = tid & 15, unit = b * kHidden + 16 * cta + r;
        const float base = Bf1(LdCg16(scratch + kOffHBase + unit));
        scratch[kOffM + unit] = __float2bfloat16_rn(base + RoundBf16(PartSum<kCompact>(part, b, 0, r, kWarps)));
      }
    }
    GridSync(p.sync, epoch);

    // ---- phase 4: qkv = w_qkv @ rmsnorm(m) -------------------------------------------------------------------------------
    NormalizeVectors(p, scratch + kOffM, p.pfx_norm_w, xs, red);
    __syncthreads();
    {
      float acc[3][4] = {};  // three consecutive tiles of 16 rows per CTA
      ring.template Mma<3, 4>(xs_addr, warp, acc);
      PartStore<kCompact, 3>(part, warp, lane, acc);
      __syncthreads();
      if (tid < 48 * count) {
        const int b = tid / 48, r = tid - 48 * b;
        scratch[kOffQkv + (known + b) * kQkv + 48 * cta + r] = __float2bfloat16_rn(PartSum<kCompact>(part, b, r >> 4, r & 15, kWarps));
      }
    }
    GridSync(p.sync, epoch);

    // ---- phase 5: attention (one CTA per node) and x = m + w_o @ attn -----------------------------------------------------
    if (cta < count) {
      Attention(p, nodes->row[known + cta], nodes->path[known + cta], reinterpret_cast<unsigned char*>(scratch + kOffAct + cta * kHidden));
    }
    GridSync(p.sync, epoch);
    LoadVectors<false, kHidden>(xs, scratch + kOffAct);
    __syncthreads();
    {
      float acc[1][4] = {};
      ring.template Mma<1, 4>(xs_addr, warp, acc);
      PartStore<kCompact, 1>(part, warp, lane, acc);
      __syncthreads();
      if (tid < 16 * count) {
        const int b = tid >> 4, r = tid & 15, unit = b * kHidden + 16 * cta + r;
        const float base = Bf1(LdCg16(scratch + kOffM + unit));
        scratch[kOffX + unit] = __float2bfloat16_rn(base + RoundBf16(PartSum<kCompact>(part, b, 0, r, kWarps)));
      }
    }
    GridSync(p.sync, epoch);

    // ---- phase 6: exact logits of the shortlisted candidates, ranks of the children --------------------------------------
    LoadVectors<false, kHidden>(xs, scratch + kOffX);  // natural order: the candidate rows are plain BF16
    __syncthreads();
    for (int unit = warp; unit < count * kUnits; unit += kWarps) {
      const int b = unit / kUnits;
      float a0 = 0.f, a1 = 0.f;
      ring.Dot2048(xs_addr + b * kXsBytes, a0, a1);
      const float logit = WarpSum(a0 + a1);
      if (lane == 0) logits[b * kCandidates + (unit % kUnits) * kCtas + cta] = logit;
    }
    GridSync(p.sync, epoch);
    RankChildren(p, noise, known, count, logits, nodes, keys, red);
    __syncthreads();
    known += count;
  }
  if (cta == 0 && tid < kSteps) {
    p.tokens[tid] = search->token[tid];
    p.parents[tid] = search->parent[tid];
    p.log_probs[tid] = search->logp[tid];
    if (tid == 0) p.sync[1] = rounds;
  }
  // the ring is always ahead: its last copies must land before the shared memory is reused
  ring.Drain();
  __syncwarp();
  if (!kCompact && lane == 0) {
    for (int s = 0; s < kSlots; ++s) MbarInval(ring.bar_addr + 8 * s);
  }
}

// ---- ORT kernel ---------------------------------------------------------------------------------------------------
struct TailStepsQ4 {
  TailStepsQ4(const OrtApi*, const OrtKernelInfo* info) {
    Ort::ConstKernelInfo kernel_info(info);
    epsilon_ = kernel_info.GetAttribute<float>("epsilon");
    tree_temperature_ = kernel_info.GetAttribute<float>("tree_temperature");
    if (!(tree_temperature_ >= 0.f)) throw std::invalid_argument("Dspine2TailStepsQ4: tree_temperature must not be negative");
    int device = 0;
    DSPINE2_CUDA_CHECK(cudaGetDevice(&device));
    int sms = 0, major = 0;
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    if (major < 8) throw std::runtime_error("Dspine2TailStepsQ4: needs the BF16 tensor cores of sm_80");
    int shared_bytes = 0;
    DSPINE2_CUDA_CHECK(cudaDeviceGetAttribute(&shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    compact_ = major < 9 || shared_bytes < Smem<false>::kBytes || std::getenv("DSPINE2_TAIL_COMPACT") != nullptr;
    const auto kernel = compact_ ? TailKernel<true> : TailKernel<false>;
    const int smem_bytes = compact_ ? Smem<true>::kBytes : Smem<false>::kBytes;
    DSPINE2_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    int per_sm = 0;
    DSPINE2_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, smem_bytes));
    if (per_sm < 1) throw std::runtime_error("Dspine2TailStepsQ4: the persistent kernel does not fit on an SM");
    if (sms < kCtas)
      throw std::runtime_error("Dspine2TailStepsQ4: needs a GPU with at least 128 SMs (the packed weights are laid out for 128 CTAs)");
  }

  static void CheckBytes(const Ort::Custom::Tensor<uint8_t>& t, size_t bytes, const char* name) {
    if (t.Shape() != std::vector<int64_t>{static_cast<int64_t>(bytes)})
      throw std::invalid_argument(std::string("Dspine2TailStepsQ4: ") + name + " must be uint8 [" + std::to_string(bytes) + "]");
  }

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& h_raw, const Ort::Custom::Tensor<int32_t>& candidates,
               const Ort::Custom::Tensor<BF16>& e_in_last, const Ort::Custom::Tensor<float>& u_spine,
               const Ort::Custom::Tensor<int64_t>& anchor, const Ort::Custom::Tensor<BF16>& p1_logits,
               const Ort::Custom::Tensor<BF16>& embed, const Ort::Custom::Tensor<BF16>& lm_head,
               const Ort::Custom::Tensor<BF16>& innov_norm_w, const Ort::Custom::Tensor<BF16>& spine_norm_w,
               const Ort::Custom::Tensor<uint8_t>& innov_down, const Ort::Custom::Tensor<uint8_t>& innov_up,
               const Ort::Custom::Tensor<BF16>& hn_w, const Ort::Custom::Tensor<BF16>& en_w, const Ort::Custom::Tensor<BF16>& ln_w,
               const Ort::Custom::Tensor<uint8_t>& w_gu, const Ort::Custom::Tensor<uint8_t>& w_down,
               const Ort::Custom::Tensor<BF16>& pfx_norm_w, const Ort::Custom::Tensor<uint8_t>& w_qkv,
               const Ort::Custom::Tensor<uint8_t>& w_o, const Ort::Custom::Tensor<float>& alibi,
               std::optional<const Ort::Custom::Tensor<int64_t>*> noise, Ort::Custom::Tensor<int32_t>& tokens, Ort::Custom::Tensor<int32_t>& parents, Ort::Custom::Tensor<float>& log_probs,
               Ort::Custom::Tensor<BF16>& scratch, Ort::Custom::Tensor<int32_t>& sync) {
    if (h_raw.Shape() != std::vector<int64_t>{kSteps, kHidden}) throw std::invalid_argument("Dspine2TailStepsQ4: h_raw must be [7, 2048]");
    if (candidates.Shape() != std::vector<int64_t>{kSteps, kCandidates})
      throw std::invalid_argument("Dspine2TailStepsQ4: candidates must be [7, 1024] int32");
    if (p1_logits.Shape() != std::vector<int64_t>{kSteps, lm_head.Shape()[0]})
      throw std::invalid_argument("Dspine2TailStepsQ4: p1_logits must be [7, vocabulary]");
    CheckBytes(innov_down, kBytesIDown, "innov_down");
    CheckBytes(innov_up, kBytesIUp, "innov_up");
    CheckBytes(w_gu, kBytesGateUp, "w_gu");
    CheckBytes(w_down, kBytesDown, "w_down");
    CheckBytes(w_qkv, kBytesQkv, "w_qkv");
    CheckBytes(w_o, kBytesO, "w_o");
    Params p;
    p.h_raw = Ptr(h_raw);
    p.candidates = candidates.Data();
    p.e_in_last = Ptr(e_in_last);
    p.u_spine = u_spine.Data();
    p.anchor = reinterpret_cast<const long long*>(anchor.Data());
    p.p1_logits = Ptr(p1_logits);
    p.vocab = static_cast<size_t>(p1_logits.Shape()[1]);
    p.embed = Ptr(embed);
    p.lm_head = Ptr(lm_head);
    p.innov_norm_w = Ptr(innov_norm_w);
    p.spine_norm_w = Ptr(spine_norm_w);
    p.innov_down = innov_down.Data();
    p.innov_up = innov_up.Data();
    p.hn_w = Ptr(hn_w);
    p.en_w = Ptr(en_w);
    p.ln_w = Ptr(ln_w);
    p.w_gu = w_gu.Data();
    p.w_down = w_down.Data();
    p.pfx_norm_w = Ptr(pfx_norm_w);
    p.w_qkv = w_qkv.Data();
    p.w_o = w_o.Data();
    p.alibi = alibi.Data();
    p.eps = epsilon_;
    p.noise = nullptr;
    if (noise.has_value() && *noise != nullptr) {
      if ((*noise)->Shape() != std::vector<int64_t>{4}) throw std::invalid_argument("Dspine2TailStepsQ4: noise must be int64 [4]");
      p.noise = reinterpret_cast<const unsigned long long*>((*noise)->Data());
    }
    p.tree = tree_temperature_ > 0.f;
    p.inv_temperature = p.tree ? 1.f / tree_temperature_ : 1.f;
    p.tokens = tokens.Allocate({kSteps});
    p.parents = parents.Allocate({kSteps});
    p.log_probs = log_probs.Allocate({kSteps});
    p.scratch = Alloc(scratch, {kScratchElems});
    p.sync = reinterpret_cast<unsigned int*>(sync.Allocate({kSyncWords}));
    cudaStream_t stream = Stream(context);
    DSPINE2_CUDA_CHECK(cudaMemsetAsync(p.sync, 0, kSyncWords * sizeof(unsigned int), stream));
    if (compact_) {
      TailKernel<true><<<kCtas, kThreads, Smem<true>::kBytes, stream>>>(p);
    } else {
      TailKernel<false><<<kCtas, kThreads, Smem<false>::kBytes, stream>>>(p);
    }
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }

  float epsilon_{};
  float tree_temperature_{};
  bool compact_{};
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<TailStepsQ4>("Dspine2TailStepsQ4", kProvider));

}  // namespace tailq4
}  // namespace
}  // namespace dspine2
