// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Prompt chunks that fit into the free device memory (see PromptMemory in qwen4_graph.h).
#include "generator/generators.h"
#include "logging.h"
#include "model.h"
#include "qwen4_graph.h"

#include <algorithm>
#include <cstdlib>

namespace Generators {

namespace {

// Stays free besides the buffers and the KV pages. They are checked with every chunk, so this covers what else changes until
// the next one: small allocations of the driver, and the share of the memory that the OS grants to the process.
constexpr size_t kReserveBytes = size_t{512} << 20;

}  // namespace

Qwen4PromptBuffers FitQwen4PromptBuffers(int small_chunk, uint64_t small_bytes, int large_chunk, uint64_t large_bytes) {
  const uint64_t per_token = (large_bytes - std::min(small_bytes, large_bytes)) / std::max(large_chunk - small_chunk, 1);
  if (per_token * small_chunk <= small_bytes) return {small_bytes - per_token * small_chunk, per_token};
  // A small chunk can need less than its share, because some kernels only take their scratch from a number of rows on. A line
  // through both chunks would start below zero. Dropping that offset would put the large chunk above what it takes, and the
  // engine would give its buffers back before every chunk.
  return {0, (large_bytes + large_chunk - 1) / large_chunk};
}

Qwen4PromptChunkChoice ChooseQwen4PromptChunk(int chunk, int min_chunk, const Qwen4PromptBuffers& buffers,
                                              const Qwen4PromptMemory& memory) {
  // The buffers that the arena holds count as free: a chunk uses them again, or the arena gives them back.
  const uint64_t available = memory.free_bytes + memory.held_bytes;
  while (chunk > min_chunk && memory.needed_bytes + buffers.Bytes(chunk) > available) chunk = std::max(chunk / 2, min_chunk);
  // A larger chunk than before gets new buffers, because the arena cannot join old ones. Otherwise it is only worth giving
  // them back if the chunk does not allocate about as much again.
  const uint64_t chunk_bytes = buffers.Bytes(chunk);
  const bool release = memory.held_bytes < chunk_bytes / 10 * 9
                           ? memory.held_bytes > 0 && memory.free_bytes < memory.needed_bytes + chunk_bytes
                           : memory.held_bytes > chunk_bytes / 4 * 5 && memory.free_bytes < memory.needed_bytes;
  return {chunk, release};
}

size_t Qwen4GraphEngine::FreeDeviceMemory() const {
  size_t free_bytes = 0, total_bytes = 0;
  model_.p_device_->GetAvailableMemory(free_bytes, total_bytes);
  return free_bytes;
}


size_t Qwen4GraphEngine::TargetArenaBytes() const {
  const auto allocator = Ort::Allocator::Create(*model_.session_target_, *memory_info_);
  if (allocator->version < 23 || !allocator->GetStats) return 0;
  OrtKeyValuePairs* stats = nullptr;
  Ort::ThrowOnError(allocator->GetStats(allocator.get(), &stats));
  const char* allocated = Ort::api->GetKeyValue(stats, "TotalAllocated");
  const size_t bytes = allocated ? static_cast<size_t>(std::strtoull(allocated, nullptr, 10)) : 0;
  Ort::api->ReleaseKeyValuePairs(stats);
  return bytes;
}

size_t Qwen4GraphEngine::HeldPromptBytes() const {
  const size_t bytes = TargetArenaBytes();
  return bytes - std::min(bytes, prompt_memory_.arena_bytes);
}

size_t Qwen4GraphEngine::KvBytesToMap(int slot, size_t positions) const {
  if (!vmm_kv_enabled_) return 0;
  std::vector<size_t> watermarks = slot_mapped_kv_watermarks_;
  watermarks[slot] = std::max(watermarks[slot], KvWatermark(positions));
  size_t bytes = 0;
  for (const auto* tensors : {&store_, &shared_}) {
    for (const auto& [_, tensor] : *tensors) {
      if (!tensor->vmm.valid()) continue;
      const size_t needed = tensor->vmm.BytesForSlotTokenWatermarks(watermarks);
      bytes += needed - std::min(needed, tensor->vmm.mapped_bytes());
    }
  }
  return bytes;
}

size_t Qwen4GraphEngine::NextPromptPositions(size_t end, size_t total_expected) const {
  return std::min(end + static_cast<size_t>(fast_->chunk), std::max(end, total_expected)) + static_cast<size_t>(verify_rows_ + 8);
}

void Qwen4GraphEngine::MeasurePromptMemory() {
  if (!fast_ || fast_->min_chunk >= fast_->chunk || TargetArenaBytes() == 0) return;
  const auto run = [&](size_t tokens) {
    FastAppend(std::vector<int32_t>(tokens, static_cast<int32_t>(1000 % std::max(vocab_, 1))));
    Reset();
  };
  // With a memory pattern, ORT allocates other buffers when a shape runs for the second time.
  const int runs = model_.config_->model.decoder.session_options.enable_mem_pattern.value_or(true) ? 2 : 1;
  const auto measure = [&](int chunk) {
    prompt_memory_.release = true;
    run(2);
    prompt_memory_.arena_bytes = TargetArenaBytes();  // what is left belongs to the captured graphs
    for (int i = 0; i < runs; ++i) run(static_cast<size_t>(chunk));
    return HeldPromptBytes();
  };
  const int chunk = std::min(fast_->chunk, static_cast<int>(MaxSequenceLength()) - 1), min_chunk = std::min(fast_->min_chunk, chunk);
  const uint64_t smallest = measure(min_chunk);
  // Large chunks need less per token than small ones. The last prompt leaves its buffers for the first request.
  uint64_t largest = smallest * chunk / min_chunk;
  if (FreeDeviceMemory() + smallest >= kReserveBytes + KvBytesToMap(0, static_cast<size_t>(chunk)) + largest)
    largest = std::max<uint64_t>(measure(chunk), smallest);
  prompt_memory_.buffers = FitQwen4PromptBuffers(min_chunk, smallest, chunk, largest);
  prompt_memory_.enabled = true;
  if (g_log.enabled) {
    Log("qwen4_graph") << "prompt chunks of " << fast_->min_chunk << " to " << fast_->chunk << " tokens: "
                       << (smallest >> 20) << " to " << (largest >> 20) << " MiB of buffers, " << (FreeDeviceMemory() >> 20)
                       << " MiB free" << std::endl;
  }
}

size_t Qwen4GraphEngine::PromptChunkTokens(int slot, size_t positions) {
  if (!prompt_memory_.enabled) return static_cast<size_t>(fast_->chunk);
  const size_t needed = KvBytesToMap(slot, positions) + kReserveBytes;
  const size_t held = HeldPromptBytes();
  const size_t wanted = needed + std::max(static_cast<size_t>(prompt_memory_.buffers.Bytes(fast_->chunk)), held) - held;
  size_t free_bytes = FreeDeviceMemory();
  // First take what costs less than small chunks: pages that a longer context left behind, then snapshots, which can wait
  // in host memory.
  if (free_bytes < wanted && mapped_kv_watermark_ > KvWatermark(positions)) {
    ShrinkKvPhysicalCapacity(KvWatermark(positions));
    free_bytes = FreeDeviceMemory();
  }
  if (free_bytes < wanted && model_.memory_budget_.EvictSnapshots(wanted - free_bytes)) free_bytes = FreeDeviceMemory();
  const auto choice = ChooseQwen4PromptChunk(fast_->chunk, fast_->min_chunk, prompt_memory_.buffers, {free_bytes, needed, held});
  prompt_memory_.release = prompt_memory_.release || choice.release;
  if (g_log.enabled && (choice.release || choice.chunk < fast_->chunk)) {
    Log("qwen4_graph") << "prompt chunk " << choice.chunk << " up to position " << positions << ": " << (free_bytes >> 20)
                       << " MiB free, " << (needed >> 20) << " MiB needed besides the " << (held >> 20)
                       << " MiB of buffers" << (choice.release ? ", which are given back" : "") << std::endl;
  }
  return static_cast<size_t>(choice.chunk);
}

void Qwen4GraphEngine::KeepDeviceMemoryReserve() {
  if (!prompt_memory_.enabled) return;
  const size_t free_bytes = FreeDeviceMemory();
  if (free_bytes >= kReserveBytes) return;
  if (HeldPromptBytes() >= prompt_memory_.buffers.Bytes(fast_->min_chunk) / 2)
    prompt_memory_.release = true;
  else
    model_.memory_budget_.EvictSnapshots(kReserveBytes - free_bytes);
}

OrtRunOptions* Qwen4GraphEngine::TakeReleaseRunOptions() {
  return std::exchange(prompt_memory_.release, false) ? prompt_memory_.release_run_options.get() : nullptr;
}

OrtRunOptions* Qwen4GraphEngine::PromptRunOptions() {
  if (OrtRunOptions* release_run_options = TakeReleaseRunOptions()) return release_run_options;
  return (fast_->no_wait_run_options ? fast_->no_wait_run_options : fast_->run_options).get();
}

}  // namespace Generators