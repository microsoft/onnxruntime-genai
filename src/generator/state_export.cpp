// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Export the prompt, cache and pending logits so another generator can sample
// the next token without repeating prefill.

#include "generators.h"
#include "search.h"
#include "models/model.h"
#include "decoding/standard_decoding_strategy.h"
#include "models/io/input_ids.h"
#include "models/io/recurrent_state.h"
#include "models/kv_mirror.h"

#include <algorithm>
#include <cstring>

namespace Generators {
namespace {

// At this exact length StandardDecodingStrategy::Step replays the prompt
// before sampling, discarding the imported logits and overwriting adopted KV.
// Explicit LongRoPE models leave the legacy threshold disabled.
void RejectLegacyRopeReplay(size_t length, int threshold) {
  if (threshold != 0 && length == static_cast<size_t>(threshold))
    throw std::runtime_error("KV handoff is not supported at the legacy Phi-3 RoPE replay threshold (" +
                             std::to_string(length) + " tokens)");
}

// Priming a fresh decoder writes position zero in every KV head. If it shares
// the exported allocation, restore those rows even when AppendTokens throws.
struct ScopedFirstTokenBackup {
  ScopedFirstTokenBackup(KvBuffer* buffer, const std::vector<KvMirrorSource>& sources, KvBuffer::Export request)
      : buffer_{buffer}, request_{request} {
    if (!buffer_) return;
    for (const auto& source : sources) {
      if (source.kind == KvBufferRegion::Kind::State) continue;
      const auto range = KvMirrorRangeFor(source, buffer_->Capacity(), 0, 1);
      auto* region = buffer_->Host() + buffer_->Region(source.name).offset;
      for (uint64_t head = 0; head < range.height; ++head) {
        auto* row = region + range.dst_offset + head * range.dst_pitch;
        rows_.emplace_back(row, std::vector<uint8_t>(row, row + range.width));
      }
    }
  }

  ~ScopedFirstTokenBackup() {
    for (const auto& [row, bytes] : rows_) std::memcpy(row, bytes.data(), bytes.size());
    if (buffer_) buffer_->SetExported(request_);  // Priming invalidated the saved prefix.
  }

 private:
  KvBuffer* buffer_{};
  KvBuffer::Export request_;
  std::vector<std::pair<uint8_t*, std::vector<uint8_t>>> rows_;
};

}  // namespace

void Generator::ValidateKvHandoff(const KvBuffer& buffer, const char* operation) const {
  const auto& search = state_->params_->search;
  if (search.batch_size != 1 || search.num_beams != 1)
    throw std::runtime_error(std::string(operation) + " requires batch_size 1 and num_beams 1");
  if (guidance_logits_processor_)
    throw std::runtime_error(std::string(operation) + " does not support guidance");
  if (!dynamic_cast<const StandardDecodingStrategy*>(strategy_.get()))
    throw std::runtime_error(std::string(operation) + " supports standard decoding only");
  const auto& window = model_->config_->model.decoder.sliding_window;
  if (window && window->slide_inputs)
    throw std::runtime_error(std::string(operation) + " does not support windowed position inputs");
  if (&buffer.GetModel() != model_.get())
    throw std::runtime_error(std::string(operation) + ": the buffer was made for a different model");
  // Extra inputs and LoRA adapters are per-generator and are not transferred in the buffer.
  if (!extra_inputs_.empty())
    throw std::runtime_error(std::string(operation) + " does not support extra model inputs");
  if (!state_->adapter_names_.empty())
    throw std::runtime_error(std::string(operation) + " does not support LoRA adapters");
  if (hidden_states_input_)
    throw std::runtime_error(std::string(operation) + " does not support hidden_states inputs");
}

void Generator::SetKvMirror(std::shared_ptr<KvBuffer> buffer) {
  if (buffer) {
    ValidateKvHandoff(*buffer, "SetKvMirror");
    if (state_->kv_buffer_ && state_->kv_buffer_->SameStorage(*buffer))
      throw std::runtime_error("SetKvMirror: cannot mirror a cache into its own backing buffer");
  }
  state_->SetKvMirror(std::move(buffer));
}

void Generator::ExportStateToKvBuffer(KvBuffer& buffer) {
  ValidateKvHandoff(buffer, "ExportStateToKvBuffer");
  if (!computed_logits_ || search_->GetSequenceLength() == 0)
    throw std::runtime_error("ExportStateToKvBuffer needs pending logits: call it after AppendTokens");
  const size_t length = static_cast<size_t>(search_->GetSequenceLength());
  if (length > buffer.Capacity())
    throw std::runtime_error("ExportStateToKvBuffer: " + std::to_string(length) + " tokens exceed buffer capacity " +
                             std::to_string(buffer.Capacity()));
  RejectLegacyRopeReplay(length, phi3_rope_threshold_);
  auto logits = search_->GetLogits();
  if (logits.size() != buffer.LogitsCapacity())
    throw std::runtime_error("ExportStateToKvBuffer: the model's logits have " + std::to_string(logits.size()) +
                             " entries, the buffer holds vocab_size " + std::to_string(buffer.LogitsCapacity()));

  const auto handoff = state_->GetKvHandoff();
  const size_t valid_tokens = handoff.input_ids ? handoff.input_ids->ValidTokenCount(length) : length;
  const size_t position_prefix = handoff.positions.KvHandoffPrefixLength(length);
  std::vector<KvMirrorSource> to_copy;
  auto* mirror = state_->GetKvMirror();
  if (mirror) {
    if (&mirror->Buffer() != &buffer)
      throw std::runtime_error("ExportStateToKvBuffer: the generator mirrors into a different buffer");
    if (mirror->Covered() < length)
      throw std::runtime_error("ExportStateToKvBuffer: the KV mirror covers " + std::to_string(mirror->Covered()) +
                               " of " + std::to_string(length) +
                               " tokens; turn it on before the prompt, and on the AMDGPU provider create the "
                               "model with the provider option kv_mirror=1");
    // Some operators don't publish their state to the EP. Copy only that state, never the KV rows again.
    if (handoff.recurrent && mirror->StateLength() != length)
      handoff.recurrent->CollectKvMirrorSources(to_copy);
  } else {
    to_copy = handoff.CollectSources();
    buffer.ValidateSources(to_copy, length);
  }

  // Publish the token and logit counts only after all copies succeed.
  buffer.BeginWrite();
  if (!to_copy.empty()) {
    const bool in_place = state_->kv_buffer_ && state_->kv_buffer_->SameStorage(buffer);
    CopyKvRows(buffer, to_copy, length, KvCopyDirection::ToBuffer, in_place);
  }
  auto tokens = search_->GetSequence(0).CopyDeviceToCpu();
  std::memcpy(buffer.Tokens(), tokens.data(), length * sizeof(int32_t));
  auto logits_cpu = logits.CopyDeviceToCpu();
  std::memcpy(buffer.Logits(), logits_cpu.data(), logits_cpu.size() * sizeof(float));
  // Once published, the buffer can be reused by another request. Later exports must
  // copy the live cache, not rely on coverage from this prefill.
  if (mirror) state_->SetKvMirror(nullptr);
  buffer.SetExported({length, valid_tokens, position_prefix});
}

void Generator::ImportStateFromKvBuffer(KvBuffer& buffer) {
  ThrowErrorIfSessionTerminated(state_->session_terminated_);
  ValidateKvHandoff(buffer, "ImportStateFromKvBuffer");
  if (state_->GetKvMirror())
    throw std::runtime_error("ImportStateFromKvBuffer: disable the active KV mirror before replacing the request");
  // A multimodal pipeline may have adapters on its decoder rather than its outer state.
  const auto handoff = state_->GetKvHandoff();
  const auto request = buffer.ReadExport();
  const size_t length = request.tokens;
  if (length == 0) throw std::runtime_error("ImportStateFromKvBuffer: the buffer holds no exported state");
  const size_t vocab = buffer.LogitsCapacity();
  if (length > static_cast<size_t>(state_->params_->search.max_length))
    throw std::runtime_error("ImportStateFromKvBuffer: " + std::to_string(length) + " tokens exceed max_length " +
                             std::to_string(state_->params_->search.max_length));
  RejectLegacyRopeReplay(length, phi3_rope_threshold_);
  // Check cache support and layout before priming or replacing a running request.
  auto sources = handoff.CollectSources();
  buffer.ValidateSources(sources, length);
  auto* backing = state_->kv_buffer_.get();
  const bool in_place = backing && backing->SameStorage(buffer);
  if (backing && !in_place) backing->ReadExport();

  // Prime and restore search from the same private copy of the prompt.
  auto tokens_device = AllocateInputIdsOnDevice(cpu_span<const int32_t>{buffer.Tokens(), length});
  const auto tokens = tokens_device.CpuSpan();
  if (std::any_of(tokens.begin(), tokens.end(), [vocab](int32_t id) { return id < 0 || static_cast<size_t>(id) >= vocab; }))
    throw std::runtime_error("ImportStateFromKvBuffer: token outside the model vocabulary");
  auto logits = state_->params_->p_device->Allocate<float>(vocab);
  std::memcpy(logits.CpuSpan().data(), buffer.Logits(), vocab * sizeof(float));
  logits.CopyCpuToDevice();

  // Validation above preserves a running request. Once replacement starts we can
  // reset the decoder, but cannot republish partially overwritten KV rows.
  try {
    // Initialize a fresh decoder's inputs, position IDs and masks before replacing the request.
    if (search_->GetSequenceLength() == 0) {
      ScopedFirstTokenBackup backup(in_place ? &buffer : nullptr, sources, request);
      {
        // Priming is an implementation detail of import, not a new user prompt.
        [[maybe_unused]] auto suppress = generation_telemetry_.SuppressAppendTracking();
        AppendTokens(cpu_span<const int32_t>{tokens.data(), 1});
      }
      sources = handoff.CollectSources();  // The forward pass may have swapped recurrent state buffers.
      buffer.ValidateSources(sources, length);
    }

    search_->RewindTo(0);
    search_->AppendTokens(tokens_device);
    handoff.PrepareImport(tokens_device, request.valid_tokens, request.position_prefix);

    if (backing && !in_place) backing->BeginWrite();
    CopyKvRows(buffer, sources, length, KvCopyDirection::FromBuffer, in_place);

    SetLogits(logits);
    model_io_stale_ = true;  // The last forward was for the previous request or the priming token.
    // A seeded decoder starts the new request just like a fresh generator. The
    // export carries no RNG state and unseeded decoders keep their own stream.
    const int seed = state_->params_->search.random_seed;
    if (seed >= 0) rng_.seed(static_cast<uint32_t>(seed));
    rope_cache_length_ = static_cast<int>(length);
    strategy_->Reset();
    last_action_ = Action::standard;
    generation_telemetry_.OnImportedRequest(length);
  } catch (...) {
    computed_logits_ = false;
    model_io_stale_ = true;
    last_action_ = Action::rewound;
    try {
      RewindToLength(0);
    } catch (...) {
      state_->session_terminated_ = true;
    }
    throw;
  }
}

}  // namespace Generators
