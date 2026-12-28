// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#pragma once

#include "model.h"
#include <functional>
#include <mutex>

namespace Generators {

bool HasGpuEmbeddingHeadroom(size_t free_bytes, bool device_budgeted = false);

// One separate lookup session shared by the Engine target and its block drafter.
// Callers own the output buffers, including their CUDA graph lifetimes.
struct CpuEmbedding {
  struct Workspace {
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace();
    DeviceSpan<uint8_t> Prepare(Tensor& output);
    void Upload();
    std::vector<int64_t> engram_input_ids;
    std::vector<int64_t> engram_past_tokens;
    int64_t cached_mask_id{};
    bool has_cached_mask{false};
    std::vector<uint8_t> cached_mask_row;
    DeviceBuffer* PrepareGpuIds(std::span<const int64_t> ids, DeviceInterface* gpu_device, bool upload = true);

   private:
    void Wait();
    DeviceInterface* device_{};
    std::shared_ptr<DeviceBuffer> buffer_;
    size_t capacity_{};
    bool pending_{};
    std::shared_ptr<DeviceBuffer> gpu_ids_buffer_;
    size_t gpu_ids_capacity_{};
    bool gpu_ids_pending_{};
  };

  CpuEmbedding(Model& model, OrtEnv& env);
  void InitializeGpuPlacement(Model& model, OrtEnv& env);
  void ValidateConsumer(const SessionInfo& info, const std::string& name) const;
  // write_ids: queues device work that writes the token ids to the given address, instead of the upload of `ids`. Needs
  // TakesDeviceIds().
  void Run(std::span<const int64_t> ids, Tensor& output, Workspace& workspace,
           const std::function<void(void*)>& write_ids = {}) const;
  // Whether a lookup for `device` only queues device work, which may follow work that computes the ids.
  bool TakesDeviceIds(const DeviceInterface& device) const noexcept {
    return gpu_device_ != nullptr && device.GetType() == DeviceType::CUDA;
  }
  void RunBlockWithCachedMask(int64_t anchor_id, int64_t mask_id, size_t block_size,
                              Tensor& output, Workspace& workspace) const;

  ONNXTensorElementDataType type_{};
  int64_t hidden_size_{};

 private:
  void Prefault(int vocab_size) const;
  bool TryCreateGpuSession(Model& model, OrtEnv& env, bool is_session_recreation);

  Config::Model::Embedding config_;
  // The graph came from caller-owned memory, which deferred GPU promotion cannot reload.
  bool graph_in_memory_{};
  DeviceInterface* gpu_device_{};
  std::unique_ptr<OrtSession> session_;
  std::unique_ptr<OrtRunOptions> run_options_;
  std::once_flag gpu_placement_once_;
};

}  // namespace Generators
