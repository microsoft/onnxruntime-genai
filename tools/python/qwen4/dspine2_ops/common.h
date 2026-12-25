// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Shared helpers of the fused DSpine2 drafter ops: ONNX Runtime custom ops (domain com.dspine2) for the CUDA EP.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_lite_custom_op.h"

namespace dspine2 {

constexpr const char* kDomain = "com.dspine2";
constexpr const char* kProvider = "CUDAExecutionProvider";

// Element types of the lite custom-op tensors. The BF16 / FP16 wrappers have the layout of __nv_bfloat16 / __half.
using BF16 = Ort::BFloat16_t;
using FP16 = Ort::Float16_t;

inline const __nv_bfloat16* Ptr(const Ort::Custom::Tensor<BF16>& t) {
  return reinterpret_cast<const __nv_bfloat16*>(t.Data());
}
inline __nv_bfloat16* Alloc(Ort::Custom::Tensor<BF16>& t, const std::vector<int64_t>& shape) {
  return reinterpret_cast<__nv_bfloat16*>(t.Allocate(shape));
}

// The CUDA stream ORT captures / launches the node on. Every kernel of an op must be launched on it.
inline cudaStream_t Stream(OrtKernelContext* context) {
  return static_cast<cudaStream_t>(Ort::KernelContext(context).GetGPUComputeStream());
}

#define DSPINE2_CUDA_CHECK(expr)                                                                             \
  do {                                                                                                       \
    cudaError_t dspine2_err_ = (expr);                                                                       \
    if (dspine2_err_ != cudaSuccess) {                                                                       \
      throw std::runtime_error(std::string("CUDA error in " #expr ": ") + cudaGetErrorString(dspine2_err_)); \
    }                                                                                                        \
  } while (0)

// ---- op registry ------------------------------------------------------------------------------------------------
// Every ops/<name>.cu registers its custom ops with DSPINE2_REGISTER_OP at load time; library.cu adds them all to the
// com.dspine2 domain, so adding an op never edits a shared file.
using OpFactory = std::function<Ort::Custom::OrtLiteCustomOp*()>;
std::vector<OpFactory>& Registry();

struct Registrar {
  explicit Registrar(OpFactory factory) { Registry().push_back(std::move(factory)); }
};

#define DSPINE2_CONCAT_(a, b) a##b
#define DSPINE2_CONCAT(a, b) DSPINE2_CONCAT_(a, b)
// DSPINE2_REGISTER_OP(Ort::Custom::CreateLiteCustomOp<MyKernel>("Dspine2My", dspine2::kProvider));
#define DSPINE2_REGISTER_OP(factory_expression) \
  static ::dspine2::Registrar DSPINE2_CONCAT(dspine2_registrar_, __LINE__)([]() { return factory_expression; })

// ---- small device helpers ---------------------------------------------------------------------------------------
__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

// Rounds a float to BF16 and back, i.e. the value a torch ``.bfloat16().float()`` round trip produces.
__device__ __forceinline__ float RoundBf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

}  // namespace dspine2
