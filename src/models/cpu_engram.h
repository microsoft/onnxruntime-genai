// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "config.h"
#include "cpu_embedding.h"

namespace Generators {

struct DecoderOnly_Model;
struct Tensor;

struct EngramRequestView {
  std::span<const int32_t> tokens;
  std::span<const int32_t> history;
  int64_t processed{};
};

// Executes the Engram n-gram lookup submodel on CPU for the dynamic-batching Engine, either via
// an ONNX Runtime session or (on Apple platforms) via a validated direct-disk fast path.
struct CpuEngram {
#if defined(__APPLE__)
  struct FastPath;
  CpuEngram(const DecoderOnly_Model& model, std::unique_ptr<FastPath> fp,
            ONNXTensorElementDataType out_type, int64_t out_width, int64_t out_history_length);
#endif

  // Constructs an ORT-session-backed CpuEngram. Callers that want the Apple direct-disk fast path
  // should try TryCreateFastCpuEngram() first.
  explicit CpuEngram(const DecoderOnly_Model& model);
  ~CpuEngram();

  void Run(std::span<const EngramRequestView> requests, Tensor& output,
           CpuEmbedding::Workspace& workspace, Tensor* present_tokens) const;

  bool UsesFastPath() const;
  std::string FastPathSummary() const;

  const Config::Model::Engram& config;
  OrtSession* session{};
  std::unique_ptr<OrtRunOptions> run_options;
  ONNXTensorElementDataType type{};
  int64_t width{};
  int64_t history_length{};
  int64_t pad_id{};
#if defined(__APPLE__)
  std::unique_ptr<FastPath> fast_path;
#endif
};

// Attempts to construct a direct-disk fast-path CpuEngram on Apple platforms. Returns nullptr and
// optionally populates fallback_reason when the fast path is disabled or unsupported. Throws
// std::invalid_argument if ORTGENAI_FAST_ENGRAM or ORTGENAI_ENGRAM_CACHE_ROWS has an invalid value.
std::shared_ptr<const CpuEngram> TryCreateFastCpuEngram(const DecoderOnly_Model& model,
                                                        std::string* fallback_reason = nullptr);

#if defined(__APPLE__)
struct FastCpuEngramTestRequest {
  std::vector<int32_t> tokens;
  std::vector<int32_t> history;
  int64_t processed{};
};

struct FastCpuEngramTestHandle {
  static bool CanUseDiskFastPath(const Config& config, std::string* reason = nullptr);

  static std::unique_ptr<FastCpuEngramTestHandle> TryCreate(
      const std::string& config_dir,
      const std::string& onnx_filename,
      int64_t expected_width,
      int64_t expected_history_length = 0,
      std::string* fallback_reason = nullptr);

  void Run(std::span<const FastCpuEngramTestRequest> requests,
           std::span<uint8_t> embeddings_out,
           std::span<int64_t> present_tokens_out,
           int64_t history_length,
           int64_t pad_id) const;

  int64_t HistoryLength() const;
  int64_t Width() const;
  size_t CacheCapacityRows() const;
  size_t CacheBytes() const;

  ~FastCpuEngramTestHandle();

 private:
  struct Impl;
  explicit FastCpuEngramTestHandle(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};
#endif

}  // namespace Generators
