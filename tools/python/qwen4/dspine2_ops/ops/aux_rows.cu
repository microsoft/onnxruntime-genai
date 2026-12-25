// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dspine2AuxRows: the aux_hidden_states output of the target graph, everything the drafter reads of the last verify block.
//
//   out[b, r] = [tap_0 | .. | tap_6 | h_prev | ids_0 | .. | ids_4]        21,504 bf16 columns, r = the last min(S, 8) rows
//
// tap_i [B, S, 2048] are the five feature taps and the two GDN taps, h_prev [B, min(S, 8), 2048] already holds the last rows.
// ids_j encodes the packed selection_j [B * S, capacity] int32 of a QSA layer: the first token of each of its 512 blocks of
// four (column 4 g) becomes id = token / 4 + 1, 0 for the -1 padding, stored as id / 256 (512 columns) and id % 256 (512
// columns), two exact bf16 values. The op of the target graph, not of the drafter: as ONNX nodes this takes 14 kernels and 8
// copies in every verify step.
#include "common.h"

namespace dspine2 {
namespace {

constexpr int kHidden = 2048;
constexpr int kTaps = 7;
constexpr int kVectors = kTaps + 1;  // the taps and h_prev
constexpr int kLayers = 5;
constexpr int kGroups = 512;
constexpr int kRatio = 4;
constexpr int kMaxRows = 8;
constexpr int kWidth = kVectors * kHidden + kLayers * 2 * kGroups;
constexpr int kThreads = kGroups;

struct Sources {
  const __nv_bfloat16* vectors[kVectors];
  const int32_t* selections[kLayers];
  int sequence;  // S
  int rows;      // min(S, 8)
  int capacity;  // columns of a selection
};

// A block per (part, row): the parts of a row are its vectors and its layers of ids.
__global__ void __launch_bounds__(kThreads) AuxRowsKernel(Sources in, __nv_bfloat16* __restrict__ out) {
  const int part = blockIdx.x, tid = threadIdx.x;
  const int batch = blockIdx.y / in.rows, row = blockIdx.y % in.rows;
  const int64_t token = static_cast<int64_t>(batch) * in.sequence + in.sequence - in.rows + row;
  __nv_bfloat16* dst = out + static_cast<int64_t>(blockIdx.y) * kWidth;
  if (part < kVectors) {
    constexpr int kChunk = sizeof(uint4) / sizeof(__nv_bfloat16);
    if (tid >= kHidden / kChunk) return;
    const __nv_bfloat16* src = in.vectors[part] + (part < kTaps ? token : static_cast<int64_t>(blockIdx.y)) * kHidden;
    *reinterpret_cast<uint4*>(dst + part * kHidden + tid * kChunk) = *reinterpret_cast<const uint4*>(src + tid * kChunk);
    return;
  }
  const int layer = part - kVectors;
  const int first = in.selections[layer][token * in.capacity + tid * kRatio];
  const int id = (first + kRatio) / kRatio;
  __nv_bfloat16* ids = dst + kVectors * kHidden + layer * 2 * kGroups + tid;
  ids[0] = __float2bfloat16_rn(static_cast<float>(id / 256));
  ids[kGroups] = __float2bfloat16_rn(static_cast<float>(id % 256));
}

using Vectors = Ort::Custom::Tensor<BF16>;
using Selection = Ort::Custom::Tensor<int32_t>;

struct AuxRows {
  AuxRows(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Vectors& tap0, const Vectors& tap1, const Vectors& tap2, const Vectors& tap3,
               const Vectors& tap4, const Vectors& tap5, const Vectors& tap6, const Vectors& h_prev, const Selection& sel0,
               const Selection& sel1, const Selection& sel2, const Selection& sel3, const Selection& sel4, Vectors& out) {
    const Vectors* taps[kTaps] = {&tap0, &tap1, &tap2, &tap3, &tap4, &tap5, &tap6};
    const Selection* selections[kLayers] = {&sel0, &sel1, &sel2, &sel3, &sel4};
    const std::vector<int64_t> shape = tap0.Shape();
    if (shape.size() != 3 || shape[2] != kHidden) throw std::invalid_argument("Dspine2AuxRows: a tap must be [B, S, 2048]");
    const int64_t rows = std::min<int64_t>(shape[1], kMaxRows);
    const std::vector<int64_t> selection_shape = sel0.Shape();
    if (h_prev.Shape() != std::vector<int64_t>{shape[0], rows, kHidden}) {
      throw std::invalid_argument("Dspine2AuxRows: h_prev must be [B, min(S, 8), 2048]");
    }
    if (selection_shape.size() != 2 || selection_shape[0] != shape[0] * shape[1] || selection_shape[1] < kGroups * kRatio) {
      throw std::invalid_argument("Dspine2AuxRows: a selection must be [B * S, >= 2048]");
    }
    Sources in{};
    for (int i = 0; i < kTaps; ++i) {
      if (taps[i]->Shape() != shape) throw std::invalid_argument("Dspine2AuxRows: the taps differ in shape");
      in.vectors[i] = Ptr(*taps[i]);
    }
    in.vectors[kTaps] = Ptr(h_prev);
    for (int i = 0; i < kLayers; ++i) {
      if (selections[i]->Shape() != selection_shape) throw std::invalid_argument("Dspine2AuxRows: the selections differ in shape");
      in.selections[i] = selections[i]->Data();
    }
    in.sequence = static_cast<int>(shape[1]);
    in.rows = static_cast<int>(rows);
    in.capacity = static_cast<int>(selection_shape[1]);
    __nv_bfloat16* result = Alloc(out, {shape[0], rows, kWidth});
    if (shape[0] * rows == 0) return;
    AuxRowsKernel<<<dim3(kVectors + kLayers, static_cast<unsigned int>(shape[0] * rows)), kThreads, 0, Stream(context)>>>(
        in, result);
    DSPINE2_CUDA_CHECK(cudaGetLastError());
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<AuxRows>("Dspine2AuxRows", kProvider));

}  // namespace
}  // namespace dspine2
