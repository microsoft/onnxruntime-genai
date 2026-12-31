// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// The input rows of a UBTree draft block that begins with the target's features of the last committed token.
//
// UBTreeLastRows
//   context [rows, hidden] BF16, cumulative [requests + 1] int32, input_ids [8 * blocks] int64, of which only the shape is read
//   -> last [blocks, hidden] BF16
//   The context rows of a request follow those of the request before, and `cumulative` counts them with the 8 rows of its block.
//   There is a block for every request, or none in a step that only adds context.
// UBTreeBlockInput
//   embeddings [8 * blocks, hidden] BF16, projected [blocks, 8 * hidden] BF16, row_embedding [8, hidden] BF16
//   -> their sum [8 * blocks, hidden] BF16
#include "common.h"
#include "glue_common.h"

namespace dspine2 {
namespace {

constexpr int kRows = 8;    // rows of a draft block
constexpr int kVector = 8;  // elements per thread and pass
constexpr int kThreads = 256;

__global__ void LastRowsKernel(const __nv_bfloat16* __restrict__ context, const int32_t* __restrict__ cumulative,
                               __nv_bfloat16* __restrict__ last, int hidden) {
  glue::GridDependencyTrigger();
  glue::GridDependencyWait();
  const int request = blockIdx.x;
  const int row = max(0, cumulative[request + 1] - (request + 1) * kRows - 1);
  const auto* source = reinterpret_cast<const uint4*>(context + static_cast<size_t>(row) * hidden);
  auto* destination = reinterpret_cast<uint4*>(last + static_cast<size_t>(request) * hidden);
  for (int i = threadIdx.x; i < hidden / kVector; i += kThreads) destination[i] = source[i];
}

__global__ void BlockInputKernel(const __nv_bfloat16* __restrict__ embeddings, const __nv_bfloat16* __restrict__ projected,
                                 const __nv_bfloat16* __restrict__ row_embedding, __nv_bfloat16* __restrict__ out, int hidden) {
  glue::GridDependencyTrigger();
  glue::GridDependencyWait();
  const size_t offset = static_cast<size_t>(blockIdx.x) * hidden;
  const size_t row_offset = static_cast<size_t>(blockIdx.x % kRows) * hidden;
  for (int i = threadIdx.x; i < hidden / kVector; i += kThreads) {
    const uint4 a = reinterpret_cast<const uint4*>(embeddings + offset)[i];
    const uint4 b = reinterpret_cast<const uint4*>(projected + offset)[i];
    const uint4 c = reinterpret_cast<const uint4*>(row_embedding + row_offset)[i];
    const auto sum = [](uint32_t x, uint32_t y, uint32_t z) {
      const float2 xf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&x));
      const float2 yf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&y));
      const float2 zf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&z));
      const __nv_bfloat162 s = __floats2bfloat162_rn(xf.x + yf.x + zf.x, xf.y + yf.y + zf.y);
      return *reinterpret_cast<const uint32_t*>(&s);
    };
    reinterpret_cast<uint4*>(out + offset)[i] =
        make_uint4(sum(a.x, b.x, c.x), sum(a.y, b.y, c.y), sum(a.z, b.z, c.z), sum(a.w, b.w, c.w));
  }
}

template <typename... KernelArgs, typename... Args>
void Launch(void (*kernel)(KernelArgs...), int64_t blocks, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(blocks));
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = glue::SupportsProgrammaticLaunch() ? 1 : 0;
  DSPINE2_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
}

struct LastRows {
  LastRows(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& rows, const Ort::Custom::Tensor<int32_t>& cumulative,
               const Ort::Custom::Tensor<int64_t>& input_ids, Ort::Custom::Tensor<BF16>& last) {
    const auto& shape = rows.Shape();
    const int64_t blocks = input_ids.NumberOfElement() / kRows;
    if (shape.size() != 2 || shape[1] % kVector != 0 || input_ids.NumberOfElement() % kRows != 0) {
      throw std::invalid_argument("UBTreeLastRows: context must be [rows, hidden] and input_ids whole blocks of 8 rows");
    }
    if (blocks != 0 && (blocks != cumulative.NumberOfElement() - 1 || shape[0] < 1)) {
      throw std::invalid_argument("UBTreeLastRows: every request needs a block and a context row");
    }
    __nv_bfloat16* out = Alloc(last, {blocks, shape[1]});
    if (blocks == 0) return;
    Launch(LastRowsKernel, blocks, Stream(context), Ptr(rows), cumulative.Data(), out, static_cast<int>(shape[1]));
  }
};

struct BlockInput {
  BlockInput(const OrtApi*, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* context, const Ort::Custom::Tensor<BF16>& embeddings, const Ort::Custom::Tensor<BF16>& projected,
               const Ort::Custom::Tensor<BF16>& row_embedding, Ort::Custom::Tensor<BF16>& sum) {
    const auto& shape = embeddings.Shape();
    if (shape.size() != 2 || shape[1] % kVector != 0 || projected.NumberOfElement() != embeddings.NumberOfElement() ||
        row_embedding.NumberOfElement() != kRows * shape[1]) {
      throw std::invalid_argument("UBTreeBlockInput: embeddings, projected and row_embedding do not fit");
    }
    __nv_bfloat16* out = Alloc(sum, shape);
    if (shape[0] == 0) return;
    Launch(BlockInputKernel, shape[0], Stream(context), Ptr(embeddings), Ptr(projected), Ptr(row_embedding), out,
           static_cast<int>(shape[1]));
  }
};

DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<LastRows>("UBTreeLastRows", kProvider));
DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<BlockInput>("UBTreeBlockInput", kProvider));

}  // namespace
}  // namespace dspine2
