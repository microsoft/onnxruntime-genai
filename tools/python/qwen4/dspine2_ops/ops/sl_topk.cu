// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2SlTile + Dspine2SlSelect: Tencent's tiled vocabulary shortlist of the p1 logits, two ops of one kernel each.
//
//   logits [rows, vocab] BF16  ->  survivors [rows, tiles * 8] int32 (scratch)  ->  candidates [rows, 1024] int32 token ids
//
// Two ops instead of one op with a scratch output: the consumers index the candidates row by row (seven Gather nodes) and
// ORT fuses these into one Split only when the producer has a single output.
//
// The vocabulary is padded with -inf to ``tiles * 1024`` tokens (tiles = ceil(vocab / 1024)) and viewed per row as a
// [256 groups][tiles * 4] matrix of groups of four tokens; tile ``t`` is the columns [4t, 4t + 4) of the 256 groups
// (1024 lanes ``l = 4 * g + j``, token ``(g * tiles + t) * 4 + j``). Kernel 1 (SlTile) keeps the 8 best lanes of every tile,
// kernel 2 (SlSelect) the best 1024 of the ``tiles * 8`` survivors of the row. Ties (BF16 logits have many) are broken
// deterministically: higher value first, then the lower lane inside a tile, then the lower survivor position
// (``t * 8 + rank``); the result is therefore the stable-sort selection of the reference. The best four candidates come first,
// best first (the tail walk speculates along them); the others are NOT sorted: the clearly better survivors in survivor order,
// then the survivors that tie with the 1024th value (lowest positions first).
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kTileSize = 1024;       // tokens of a tile
constexpr int kKeep = 8;              // survivors per tile
constexpr int kCandidates = 1024;     // shortlist size
constexpr int kFront = 4;             // candidates in order at the start of the shortlist
constexpr int kSegment = 4;           // consecutive tokens of one group
constexpr int kLaneKeys = kTileSize / 32;           // tile tokens held by one lane of the warp of kernel 1
constexpr int kTilesPerBlock = 8;     // kernel 1: one warp per tile
constexpr int kSelectThreads = 1024;  // kernel 2: two survivors per thread
constexpr int kMaxSurvivors = 2 * kSelectThreads;
constexpr int kBins = 2048;           // first level histogram bins of the radix select

// BF16 bit pattern -> 16 bit key that orders like the float value.
__device__ __forceinline__ uint32_t MonotoneKey(uint32_t bits) {
  return bits ^ ((bits & 0x8000u) ? 0xFFFFu : 0x8000u);
}

// Kernel 1 of SlTile: top 8 of every tile, one warp per tile. A lane holds 32 of the 1024 tokens of its tile as sortable
// 32 bit keys ``monotone(value) << 16 | (0xFFFF - lane_id)`` (unique: the larger key is the larger value, then the lower
// lane). T, the 8th largest of the 32 lane maxima, is a lower bound of the best 8 (eight keys are >= T), so only keys >= T
// can survive: every lane collects them in four registers (a tile has only a few more than 8 of them), then eight rounds
// of warp max (REDUX) extract the survivors in descending order. A lane with more than four keys >= T (about one tile in
// 500 for random logits) sends its warp to the general path: eight rounds that take the next best key out of all 32 keys
// of every lane. The survivors are stored as keys.
template <bool kAligned>
__global__ void __launch_bounds__(kTilesPerBlock * 32)
    TileTopKernel(const __nv_bfloat16* __restrict__ logits, uint32_t* __restrict__ survivors, int vocab, int tiles) {
  const int row = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x * kTilesPerBlock + (threadIdx.x >> 5);
  if (tile >= tiles) return;
  const int columns = tiles * kSegment;
  const __nv_bfloat16* base = logits + static_cast<size_t>(row) * vocab;

  uint32_t keys[kLaneKeys];
#pragma unroll
  for (int i = 0; i < kLaneKeys / kSegment; ++i) {
    const int group = lane + 32 * i;
    const int token0 = group * columns + kSegment * tile;
    uint32_t bits[kSegment];
    bool ok[kSegment];
    if constexpr (kAligned) {
      uint2 packed = make_uint2(0u, 0u);
      const bool in_range = token0 < vocab;  // all four tokens or none: vocab % 4 == 0
      if (in_range) packed = __ldg(reinterpret_cast<const uint2*>(base + token0));
      bits[0] = packed.x & 0xFFFFu;
      bits[1] = packed.x >> 16;
      bits[2] = packed.y & 0xFFFFu;
      bits[3] = packed.y >> 16;
#pragma unroll
      for (int j = 0; j < kSegment; ++j) ok[j] = in_range;
    } else {
#pragma unroll
      for (int j = 0; j < kSegment; ++j) {
        ok[j] = token0 + j < vocab;
        bits[j] = ok[j] ? static_cast<uint32_t>(__bfloat16_as_ushort(base[token0 + j])) : 0u;
      }
    }
#pragma unroll
    for (int j = 0; j < kSegment; ++j) {
      const uint32_t lane_id = static_cast<uint32_t>(group * kSegment + j);
      keys[i * kSegment + j] = ((ok[j] ? MonotoneKey(bits[j]) : 0u) << 16) | (0xFFFFu - lane_id);
    }
  }

  uint32_t best = keys[0];
#pragma unroll
  for (int m = 1; m < kLaneKeys; ++m) best = max(best, keys[m]);

  uint32_t threshold = 0u;
  {
    uint32_t x = best;
#pragma unroll
    for (int r = 0; r < kKeep; ++r) {
      threshold = __reduce_max_sync(0xFFFFFFFFu, x);
      x = x == threshold ? 0u : x;  // the lane maxima are distinct
    }
  }
  uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;  // the keys >= threshold of the lane, descending (0: empty, keys are not 0)
  bool overflow = false;
#pragma unroll
  for (int m = 0; m < kLaneKeys; ++m) {
    const uint32_t k = keys[m];
    if (__any_sync(0xFFFFFFFFu, k >= threshold)) {
      if (k >= threshold) {
        uint32_t v = k, hi;
        hi = max(c0, v), v = min(c0, v), c0 = hi;
        hi = max(c1, v), v = min(c1, v), c1 = hi;
        hi = max(c2, v), v = min(c2, v), c2 = hi;
        hi = max(c3, v), v = min(c3, v), c3 = hi;
        overflow |= v != 0u;  // a fifth key was dropped
      }
    }
  }

  uint32_t mine = 0;
  if (!__any_sync(0xFFFFFFFFu, overflow)) {
#pragma unroll
    for (int r = 0; r < kKeep; ++r) {
      const uint32_t top = __reduce_max_sync(0xFFFFFFFFu, c0);
      if (lane == r) mine = top;
      const bool pop = c0 == top;
      c0 = pop ? c1 : c0;
      c1 = pop ? c2 : c1;
      c2 = pop ? c3 : c2;
      c3 = pop ? 0u : c3;
    }
  } else {
#pragma unroll
    for (int r = 0; r < kKeep; ++r) {
      const uint32_t top = __reduce_max_sync(0xFFFFFFFFu, best);
      if (lane == r) mine = top;
      if (r + 1 < kKeep) {
        // the next best key of the lane below the extracted one (the extracted keys are all >= top)
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
#pragma unroll
        for (int m = 0; m < kLaneKeys; m += 4) {
          b0 = keys[m + 0] < top ? max(b0, keys[m + 0]) : b0;
          b1 = keys[m + 1] < top ? max(b1, keys[m + 1]) : b1;
          b2 = keys[m + 2] < top ? max(b2, keys[m + 2]) : b2;
          b3 = keys[m + 3] < top ? max(b3, keys[m + 3]) : b3;
        }
        best = max(max(b0, b1), max(b2, b3));
      }
    }
  }
  if (lane < kKeep) survivors[(static_cast<size_t>(row) * tiles + tile) * kKeep + lane] = mine;
}

// Kernel 2: one block per row selects the best 1024 of the tiles * 8 survivors (two per thread). A two level radix
// select over the 16 bit value key finds the threshold ("descending code" dd = key_max - key): histogram of
// dd >> shift (at most 2048 bins, the survivors cover a narrow range of keys), then of the low bits inside the
// threshold bin. A block scan over the survivor order numbers the better ones and the ties.
__global__ void __launch_bounds__(kSelectThreads)
    SelectKernel(const uint32_t* __restrict__ survivors, int32_t* __restrict__ candidates, int tiles) {
  __shared__ uint32_t hist[kBins];
  __shared__ uint32_t hist_low[32];
  __shared__ uint32_t warp_sums[32];
  __shared__ uint32_t shared_min, shared_max, shared_bin, shared_before, shared_low, shared_low_before;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int count = tiles * kKeep;  // even
  const uint32_t* source = survivors + static_cast<size_t>(row) * count;

  const int p0 = 2 * tid;
  const bool valid0 = p0 < count, valid1 = p0 + 1 < count;
  uint2 loaded = make_uint2(0u, 0u);
  if (valid0) loaded = *reinterpret_cast<const uint2*>(source + p0);
  const uint32_t key0 = loaded.x >> 16, key1 = loaded.y >> 16;

  hist[tid] = 0u;
  hist[tid + kSelectThreads] = 0u;
  if (tid < 32) hist_low[tid] = 0u;
  if (tid == 0) {
    shared_min = 0xFFFFFFFFu;
    shared_max = 0u;
  }
  __syncthreads();

  uint32_t lo = 0xFFFFFFFFu, hi = 0u;
  if (valid0) {
    lo = min(lo, key0);
    hi = max(hi, key0);
  }
  if (valid1) {
    lo = min(lo, key1);
    hi = max(hi, key1);
  }
  lo = __reduce_min_sync(0xFFFFFFFFu, lo);
  hi = __reduce_max_sync(0xFFFFFFFFu, hi);
  if (lane == 0) {
    atomicMin(&shared_min, lo);
    atomicMax(&shared_max, hi);
  }
  __syncthreads();
  const uint32_t key_max = shared_max;
  const uint32_t range = key_max - shared_min;

  // the best kFront survivors (higher value, then lower position), which take the first slots
  uint32_t front[kFront];
  int front0 = -1, front1 = -1;
  {
    uint32_t a = valid0 ? (key0 << 16) | (0xFFFFu - p0) : 0u;
    uint32_t b = valid1 ? (key1 << 16) | (0xFFFFu - (p0 + 1)) : 0u;
#pragma unroll
    for (int r = 0; r < kFront; ++r) {
      const uint32_t warp_best = __reduce_max_sync(0xFFFFFFFFu, max(a, b));
      if (lane == 0) warp_sums[warp] = warp_best;
      __syncthreads();
      front[r] = __reduce_max_sync(0xFFFFFFFFu, warp_sums[lane]);  // one of the 32 warps per lane
      __syncthreads();
      if (a == front[r]) {
        front0 = r;
        a = 0u;
      }
      if (b == front[r]) {
        front1 = r;
        b = 0u;
      }
    }
  }
  const int bits = 32 - __clz(range);
  const int shift = bits > 11 ? bits - 11 : 0;
  const uint32_t low_mask = (1u << shift) - 1u;
  const uint32_t dd0 = key_max - key0, dd1 = key_max - key1;

  if (valid0) atomicAdd(&hist[dd0 >> shift], 1u);
  if (valid1) atomicAdd(&hist[dd1 >> shift], 1u);
  __syncthreads();

  // first bin whose cumulative count reaches 1024, scanning the 2 bins of every thread
  const uint2 pair = *reinterpret_cast<const uint2*>(&hist[2 * tid]);
  const uint32_t pair_sum = pair.x + pair.y;
  uint32_t inclusive = pair_sum;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  uint32_t before = inclusive - pair_sum;
  for (int w = 0; w < warp; ++w) before += warp_sums[w];
  if (before < kCandidates && before + pair_sum >= kCandidates) {
    const bool second = before + pair.x < kCandidates;
    shared_bin = 2 * tid + (second ? 1 : 0);
    shared_before = before + (second ? pair.x : 0u);
  }
  __syncthreads();
  const uint32_t threshold_bin = shared_bin;
  uint32_t threshold = threshold_bin;  // elements with dd < threshold are better than the 1024th
  uint32_t better = shared_before;     // how many there are
  if (shift > 0) {
    if (valid0 && (dd0 >> shift) == threshold_bin) atomicAdd(&hist_low[dd0 & low_mask], 1u);
    if (valid1 && (dd1 >> shift) == threshold_bin) atomicAdd(&hist_low[dd1 & low_mask], 1u);
    __syncthreads();
    if (warp == 0) {
      const uint32_t c = hist_low[lane];
      uint32_t scan = c;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, scan, offset);
        if (lane >= offset) scan += other;
      }
      const uint32_t low_before = shared_before + scan - c;
      if (low_before < kCandidates && low_before + c >= kCandidates) {
        shared_low = lane;
        shared_low_before = low_before;
      }
    }
    __syncthreads();
    threshold = (threshold_bin << shift) | shared_low;
    better = shared_low_before;
  }
  // the front survivors are among the selected ones: they are better than the threshold, or the first ones that tie with it
  uint32_t front_better = 0;
#pragma unroll
  for (int r = 0; r < kFront; ++r) front_better += key_max - (front[r] >> 16) < threshold ? 1u : 0u;
  const uint32_t ties_wanted = kCandidates - better - (kFront - front_better);
  const uint32_t first_better = kFront, first_tie = kFront + better - front_better;

  const bool better0 = valid0 && front0 < 0 && dd0 < threshold, tie0 = valid0 && front0 < 0 && dd0 == threshold;
  const bool better1 = valid1 && front1 < 0 && dd1 < threshold, tie1 = valid1 && front1 < 0 && dd1 == threshold;
  const uint32_t packed = (static_cast<uint32_t>(better0) + static_cast<uint32_t>(better1)) << 16 |
                          (static_cast<uint32_t>(tie0) + static_cast<uint32_t>(tie1));
  uint32_t scan = packed;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, scan, offset);
    if (lane >= offset) scan += other;
  }
  __syncthreads();  // warp_sums is reused
  if (lane == 31) warp_sums[warp] = scan;
  __syncthreads();
  uint32_t exclusive = scan - packed;
  for (int w = 0; w < warp; ++w) exclusive += warp_sums[w];
  uint32_t better_rank = exclusive >> 16, tie_rank = exclusive & 0xFFFFu;

  int32_t* out = candidates + static_cast<size_t>(row) * kCandidates;
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const bool is_better = e == 0 ? better0 : better1;
    const bool is_tie = e == 0 ? tie0 : tie1;
    const uint32_t value = e == 0 ? loaded.x : loaded.y;
    int slot = e == 0 ? front0 : front1;
    if (is_better) {
      slot = static_cast<int>(first_better + better_rank++);
    } else if (is_tie) {
      if (tie_rank < ties_wanted) slot = static_cast<int>(first_tie + tie_rank);
      ++tie_rank;
    }
    if (slot >= 0) {
      const uint32_t lane_id = 0xFFFFu - (value & 0xFFFFu);
      const int position = p0 + e;
      out[slot] = ((static_cast<int>(lane_id >> 2) * tiles + (position / kKeep)) << 2) | static_cast<int>(lane_id & 3);
    }
  }
}

struct SlTile {
  SlTile(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& logits,
               Ort::Custom::Tensor<int32_t>& survivors) {
    const auto& shape = logits.Shape();
    if (shape.size() != 2) throw std::invalid_argument("Dspine2SlTile: logits must be [rows, vocab]");
    const int rows = static_cast<int>(shape[0]);
    const int vocab = static_cast<int>(shape[1]);
    const int tiles = (vocab + kTileSize - 1) / kTileSize;
    if (tiles * kKeep < kCandidates || tiles * kKeep > kMaxSurvivors) {
      throw std::invalid_argument("Dspine2SlTile: the vocabulary must have between 128 and 256 tiles of 1024 tokens");
    }
    int32_t* survivors_out = survivors.Allocate({rows, static_cast<int64_t>(tiles) * kKeep});
    const dim3 grid((tiles + kTilesPerBlock - 1) / kTilesPerBlock, rows);
    auto* tile_kernel = (vocab & 3) == 0 ? TileTopKernel<true> : TileTopKernel<false>;
    tile_kernel<<<grid, kTilesPerBlock * 32, 0, Stream(context)>>>(Ptr(logits), reinterpret_cast<uint32_t*>(survivors_out),
                                                                   vocab, tiles);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

struct SlSelect {
  SlSelect(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<int32_t>& survivors,
               Ort::Custom::Tensor<int32_t>& candidates) {
    const auto& shape = survivors.Shape();
    if (shape.size() != 2 || shape[1] % kKeep != 0) {
      throw std::invalid_argument("Dspine2SlSelect: survivors must be [rows, tiles * 8]");
    }
    const int rows = static_cast<int>(shape[0]);
    const int tiles = static_cast<int>(shape[1] / kKeep);
    if (tiles * kKeep < kCandidates || tiles * kKeep > kMaxSurvivors) {
      throw std::invalid_argument("Dspine2SlSelect: the vocabulary must have between 128 and 256 tiles of 1024 tokens");
    }
    int32_t* candidates_out = candidates.Allocate({rows, kCandidates});
    SelectKernel<<<rows, kSelectThreads, 0, Stream(context)>>>(reinterpret_cast<const uint32_t*>(survivors.Data()),
                                                               candidates_out, tiles);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<SlTile>("Dspine2SlTile", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<SlSelect>("Dspine2SlSelect", kProvider));

}  // namespace
}  // namespace dspine2
