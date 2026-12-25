// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2QsaPrepare (region `qsa`): everything of the QSA readers that depends on the block position only.
//
//   aux [8, 21504] BF16, num_rows [1] int64, committed [1] int64  ->  pos_list [5, 2048] int32, counts [5] int32
//
// The QSA block ids of the last accepted row of `aux` (five layers x 512 ids, stored as two BF16 halves id + 1 = hi * 256 +
// lo) become, per layer, the compacted list of the cache positions the layer reads: the first 1536 selected tokens
// (4 per block id) that are older than the 512-token local window, then the window itself; a history of at most 2048 tokens
// is read completely. Entries >= counts[layer] are 0. The reference keeps 2560 slots plus a validity mask; attention does
// not depend on the order of the keys, so the valid ones are enough (at most 2048 of them).
//
// One CTA per layer, one thread per block id.
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kLayers = 5;
constexpr int kGroups = 512;
constexpr int kCompress = 4;
constexpr int kSlots = 2048;
constexpr int kWindow = 512;
constexpr int kSparse = 1536;
constexpr int kBlockIdCol = 16384;
constexpr int kAuxWidth = 21504;
constexpr int kThreads = kGroups;

__global__ void __launch_bounds__(kThreads)
    QsaPrepareKernel(const __nv_bfloat16* __restrict__ aux, const int64_t* __restrict__ num_rows,
                     const int64_t* __restrict__ committed_ptr, int32_t* __restrict__ pos_list,
                     int32_t* __restrict__ counts, int aux_rows) {
  __shared__ int list[kSlots];
  __shared__ int warp_sums[kThreads / 32];
  __shared__ int total_valid;

  const int layer = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long committed = committed_ptr[0];
  long long row = num_rows[0] - 1;
  row = row < 0 ? 0 : (row >= aux_rows ? aux_rows - 1 : row);
  const long long tail_start = committed - kWindow;
  const bool use_long = committed > kSlots;

  const __nv_bfloat16* ids = aux + row * kAuxWidth + kBlockIdCol + layer * 2 * kGroups;
  const int group = static_cast<int>(__bfloat162float(ids[tid]) * 256.0f + __bfloat162float(ids[kGroups + tid])) - 1;

  bool valid[kCompress];
  int valid_count = 0;
#pragma unroll
  for (int j = 0; j < kCompress; ++j) {
    const long long cand = static_cast<long long>(group) * kCompress + j;
    valid[j] = cand >= 0 && cand < tail_start;
    valid_count += valid[j];
  }

  // exclusive prefix sum of the number of valid candidates over the block ids
  int inclusive = valid_count;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if (lane >= offset) inclusive += other;
  }
  if (lane == 31) warp_sums[warp] = inclusive;
  __syncthreads();
  if (tid == 0) {
    int running = 0;
    for (int w = 0; w < kThreads / 32; ++w) {
      const int s = warp_sums[w];
      warp_sums[w] = running;
      running += s;
    }
    total_valid = running;
  }
  __syncthreads();

  int rank = warp_sums[warp] + inclusive - valid_count;
#pragma unroll
  for (int j = 0; j < kCompress; ++j) {
    if (valid[j]) {
      // the reference keeps a candidate when the running count of valid ones including itself is at most 1536
      if (rank < kSparse) list[rank] = static_cast<int>(static_cast<long long>(group) * kCompress + j);
      ++rank;
    }
  }
  __syncthreads();

  const int kept = total_valid < kSparse ? total_valid : kSparse;
  for (int i = tid; i < kSlots; i += kThreads) {
    int value = 0;
    if (use_long) {
      if (i < kept) {
        value = list[i];
      } else if (i < kept + kWindow) {
        value = static_cast<int>(tail_start + (i - kept));
      }
    } else if (i < committed) {
      value = i;
    }
    pos_list[layer * kSlots + i] = value;
  }
  if (tid == 0) {
    const long long short_count = committed < 0 ? 0 : (committed < kSlots ? committed : kSlots);
    counts[layer] = use_long ? kept + kWindow : static_cast<int>(short_count);
  }
}

struct QsaPrepare {
  QsaPrepare(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& aux,
               const Ort::Custom::Tensor<int64_t>& num_rows, const Ort::Custom::Tensor<int64_t>& committed,
               Ort::Custom::Tensor<int32_t>& pos_list, Ort::Custom::Tensor<int32_t>& counts) {
    const auto& shape = aux.Shape();
    if (shape.size() != 2 || shape[1] != kAuxWidth) {
      throw std::invalid_argument("Dspine2QsaPrepare: aux must be [rows, 21504]");
    }
    int32_t* positions = pos_list.Allocate({kLayers, kSlots});
    int32_t* count = counts.Allocate({kLayers});
    QsaPrepareKernel<<<kLayers, kThreads, 0, Stream(context)>>>(Ptr(aux), num_rows.Data(), committed.Data(), positions,
                                                                count, static_cast<int>(shape[0]));
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<QsaPrepare>("Dspine2QsaPrepare", kProvider));

}  // namespace
}  // namespace dspine2
