/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_EP_NATIVE_SAMPLING_ABI_H
#define HIP_EP_NATIVE_SAMPLING_ABI_H

#include <stddef.h>
#include <stdint.h>

enum { HIP_EP_NATIVE_SAMPLING_MAX_EOS = 16 };

// Version 1 borrows the input row and all output/workspace allocations for a
// synchronous Run. The token stays device-resident; host_token is its mapped
// completion copy. A negative token requests CPU fallback on the original row.
typedef struct HipEpNativeSamplingV1 {
  const void *logits;
  const char *logits_name;
  void *scratch;
  size_t scratch_bytes;
  int64_t *device_token;
  int32_t *host_token;
  int32_t vocab;
  int32_t top_k;
  int32_t mask_count;
  int32_t ordered_completion;
  int32_t masked[HIP_EP_NATIVE_SAMPLING_MAX_EOS];
  float top_p;
  float temperature;
  double draw;
} HipEpNativeSamplingV1;

#endif
