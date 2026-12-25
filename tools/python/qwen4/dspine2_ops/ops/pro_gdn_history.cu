// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2ProGdnHistory: the rolling tap history of the two GDN layers after this step.
//
//   history = [gdn_hist (3 rows) | the 8 fresh rows of aux_hidden_states]  per layer     (11 rows of 2048)
//   hist_new[l, s]  = history[l, num_rows + s],   hist_valid_new[s] = valid[num_rows + s]   (s = 0..2)
//
// with valid = [gdn_hist_valid (3) | ones (8)]. The fresh tap of layer l and row r is
// aux_hidden_states[r, 10240 + l * 2048 : +2048]. One block per layer; the rows are read before anything is written, so
// the op also works when the outputs alias the history inputs.
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kHidden = 2048;
constexpr int kLayers = 2;
constexpr int kKeep = 3;                   // rows of the history
constexpr int kAuxRows = 8;                // rows of aux_hidden_states
constexpr int kFreshCol = 5 * kHidden;     // first GDN tap column of an aux row
constexpr int kThreads = 256;              // 8 BF16 (one uint4) per thread and row

__global__ void __launch_bounds__(kThreads)
    GdnHistoryKernel(const __nv_bfloat16* __restrict__ aux, int aux_stride, const int64_t* __restrict__ num_rows,
                     const __nv_bfloat16* __restrict__ hist, const int32_t* __restrict__ hist_valid,
                     __nv_bfloat16* hist_new, int32_t* valid_new) {
  const int layer = blockIdx.x;
  const int first = static_cast<int>(min(max(num_rows[0], static_cast<int64_t>(0)), static_cast<int64_t>(kAuxRows)));
  uint4 rows[kKeep];
#pragma unroll
  for (int s = 0; s < kKeep; ++s) {
    const int index = first + s;  // row of the 11 row history
    const __nv_bfloat16* src = index < kKeep
                                   ? hist + (layer * kKeep + index) * kHidden
                                   : aux + static_cast<size_t>(index - kKeep) * aux_stride + kFreshCol + layer * kHidden;
    rows[s] = *reinterpret_cast<const uint4*>(src + threadIdx.x * 8);
  }
#pragma unroll
  for (int s = 0; s < kKeep; ++s) {
    *reinterpret_cast<uint4*>(hist_new + (layer * kKeep + s) * kHidden + threadIdx.x * 8) = rows[s];
  }
  if (layer == 0 && threadIdx.x < kKeep) {
    const int index = first + threadIdx.x;
    valid_new[threadIdx.x] = index < kKeep ? hist_valid[index] : 1;
  }
}

struct ProGdnHistory {
  ProGdnHistory(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& aux, const Ort::Custom::Tensor<int64_t>& num_rows,
               const Ort::Custom::Tensor<BF16>& hist, const Ort::Custom::Tensor<int32_t>& hist_valid,
               Ort::Custom::Tensor<BF16>& hist_new, Ort::Custom::Tensor<int32_t>& valid_new) {
    const auto& aux_shape = aux.Shape();
    if (aux_shape.size() != 2 || aux_shape[0] != kAuxRows || aux_shape[1] < kFreshCol + kLayers * kHidden) {
      throw std::invalid_argument("Dspine2ProGdnHistory: aux_hidden_states must be [8, >= 14336]");
    }
    if (hist.Shape() != std::vector<int64_t>{kLayers, kKeep, kHidden} || hist_valid.NumberOfElement() != kKeep) {
      throw std::invalid_argument("Dspine2ProGdnHistory: gdn_hist must be [2, 3, 2048] and gdn_hist_valid [3]");
    }
    __nv_bfloat16* hist_out = Alloc(hist_new, {kLayers, kKeep, kHidden});
    int32_t* valid_out = valid_new.Allocate({kKeep});
    GdnHistoryKernel<<<kLayers, kThreads, 0, Stream(context)>>>(Ptr(aux), static_cast<int>(aux_shape[1]), num_rows.Data(),
                                                                Ptr(hist), hist_valid.Data(), hist_out, valid_out);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<ProGdnHistory>("Dspine2ProGdnHistory", kProvider));

}  // namespace
}  // namespace dspine2
