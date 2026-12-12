// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "ep/cuda/cuda_common.h"
#include "ep/cuda/search_cuda.cuh"

namespace {

TEST(SearchCudaKernelTest, ExpandInputSequencesPreservesPrefixAcrossChunks) {
  constexpr int batch_size = 2;
  constexpr int beam_size = 2;
  constexpr int max_length = 6;
  constexpr size_t total_slots = batch_size * beam_size * max_length;

  Generators::cuda_stream_holder stream;
  stream.Create();

  std::span<int32_t> sequences_span;
  std::span<int32_t> next_sequences_span;
  auto sequences = Generators::CudaMallocArray<int32_t>(total_slots, &sequences_span);
  auto next_sequences = Generators::CudaMallocArray<int32_t>(total_slots, &next_sequences_span);
  CUDA_CHECK(cudaMemsetAsync(sequences.get(), 0, total_slots * sizeof(int32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(next_sequences.get(), 0, total_slots * sizeof(int32_t), stream));

  int current_length = 0;
  auto append_chunk = [&](std::span<const int32_t> host_chunk) {
    std::span<int32_t> chunk_span;
    auto device_chunk = Generators::CudaMallocArray<int32_t>(host_chunk.size(), &chunk_span);
    CUDA_CHECK(cudaMemcpyAsync(device_chunk.get(), host_chunk.data(), host_chunk.size_bytes(),
                               cudaMemcpyHostToDevice, stream));
    Generators::cuda::Launch_ExpandInputSequences(
        chunk_span, sequences_span, next_sequences_span, batch_size, beam_size, current_length, max_length, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::swap(sequences_span, next_sequences_span);
    current_length += static_cast<int>(host_chunk.size()) / batch_size;
  };

  const std::array<int32_t, 4> first{2, 3, 4, 5};
  const std::array<int32_t, 2> second{6, 7};
  const std::array<int32_t, 4> third{8, 9, 10, 11};
  append_chunk(first);
  append_chunk(second);
  append_chunk(third);

  ASSERT_EQ(current_length, 5);
  std::vector<int32_t> actual(total_slots);
  CUDA_CHECK(cudaMemcpy(actual.data(), sequences_span.data(), total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost));

  const std::array<std::array<int32_t, 5>, batch_size> expected{{{2, 3, 6, 8, 9}, {4, 5, 7, 10, 11}}};
  for (int row = 0; row < batch_size * beam_size; ++row) {
    const auto* row_begin = actual.data() + row * max_length;
    EXPECT_TRUE(std::equal(expected[row / beam_size].begin(), expected[row / beam_size].end(), row_begin))
        << "row=" << row;
  }
}

}  // namespace
