// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
#include "decoding/standard_decoding_strategy.h"

#include "generator/generators.h"
#include "logging.h"
#include "search.h"
#include "constrained_logits_processor.h"
#include "ep/amdgpu/interface.h"
#include "ep/amdgpu/logit_reductions.h"
#include "models/decoder_only.h"
#include "models/multi_modal.h"
#include "models/io/logits.h"
#include "models/env_utils.h"
#include "sampling_distribution.h"

#include <array>
#include <cstdio>

namespace Generators {

namespace {

constexpr int kMaxTopK = 64;
constexpr int kMaxEosIds = 16;
constexpr int kMaxCandidates = kMaxTopK + kMaxEosIds + 1;

std::optional<int32_t> SelectTokenFromDevice(DeviceInterface& device, const OrtValue& row, int vocab_size,
                                             int k, int candidate_count, float top_p, float temperature,
                                             std::span<const int32_t> masked_eos, std::mt19937& rng) {
  const auto masked = [&](int32_t id) { return std::find(masked_eos.begin(), masked_eos.end(), id) != masked_eos.end(); };
  if (k == 0) {
    int32_t token = -1;
    if (RunAMDGPUFullRowReduction(device, row, vocab_size, 0, &token, nullptr) && !masked(token))
      return token;
    return std::nullopt;
  }

  std::array<int32_t, kMaxCandidates> ids{};
  std::array<float, kMaxCandidates> scores{};
  if (!RunAMDGPUFullRowReduction(device, row, vocab_size, candidate_count, ids.data(), scores.data()))
    return std::nullopt;
  const size_t top_k = static_cast<size_t>(k);
  const auto count = static_cast<size_t>(candidate_count);
  if (!FilterTopKCandidatesForSampling({ids.data(), count}, {scores.data(), count}, top_k, masked_eos))
    return std::nullopt;
  return TrySampleRankedTopK({ids.data(), count}, {scores.data(), count}, top_k, top_p, temperature, rng);
}

}  // namespace

StandardDecodingStrategy::~StandardDecodingStrategy() {
  if (amdgpu_selection_attempts_ > 0 && GetEnv("ORTGENAI_AMDGPU_TOKEN_SELECTION_DIAGNOSTICS", 1) == "1")
    std::fprintf(stderr, "AMDGPU token selection: attempted=%zu committed=%zu fallback=%zu in_graph=%zu decoder_handoffs=%zu embedding_handoffs=%zu engram_handoffs=%zu native_attempts=%zu native_commits=%zu native_ordered=%zu\n",
                 amdgpu_selection_attempts_, amdgpu_selection_commits_,
                 amdgpu_selection_attempts_ - amdgpu_selection_commits_, amdgpu_in_graph_commits_,
                 amdgpu_token_handoffs_[0], amdgpu_token_handoffs_[1], amdgpu_token_handoffs_[2],
                 amdgpu_native_attempts_, amdgpu_native_commits_, amdgpu_native_ordered_);
}

void RunStandardDecodingStep(Generator& g) {
  if (g.search_->GetSequenceLength() == 0 && !g.computed_logits_)
    throw std::runtime_error(
        "GenerateNextToken called with no prior state. Please call AppendTokens, SetLogits, or "
        "SetInputs before calling GenerateNextToken.");

  if (!g.computed_logits_) {
    auto next_tokens = g.search_->GetNextTokens();
    if (g.last_action_ == Generator::Action::rewound)
      g.search_->AppendTokens(next_tokens);
    g.ComputeLogits(next_tokens);
  }
  if (g.guidance_logits_processor_) {
    auto logits = g.GetLogits();
    g.guidance_logits_processor_->ProcessLogits(logits);
  }
  g.computed_logits_ = false;
  auto& search = g.search_->params_->search;
  g.search_->ApplyMinLength(search.min_length);
  g.search_->ApplyRepetitionPenalty(search.repetition_penalty);
  g.search_->ApplyNoRepeatNgram(search.no_repeat_ngram_size);

  if (g_log.enabled && g_log.generate_next_token) {
    auto& stream = Log("generate_next_token");
    stream << SGR::Fg_Green << "do_sample: " << SGR::Reset << search.do_sample << ' '
           << SGR::Fg_Green << "top_k: " << SGR::Reset << search.top_k << ' '
           << SGR::Fg_Green << "top_p: " << SGR::Reset << search.top_p << ' '
           << SGR::Fg_Green << "temperature: " << SGR::Reset << search.temperature << ' '
           << SGR::Fg_Cyan << "sequence length: " << SGR::Reset << g.search_->GetSequenceLength()
           << std::endl;
  }

  g.last_action_ = Generator::Action::generated;
  switch (g.sampling_method_) {
    case Generator::SamplingMethod::kGreedy:
      g.search_->SelectTop();
      return;
    case Generator::SamplingMethod::kTopKTopP:
      g.search_->SampleTopKTopP(search.top_k, search.top_p, search.temperature, g.rng_);
      return;
    case Generator::SamplingMethod::kTopK:
      g.search_->SampleTopK(search.top_k, search.temperature, g.rng_);
      return;
    case Generator::SamplingMethod::kTopP:
      g.search_->SampleTopP(search.top_p, search.temperature, g.rng_);
      return;
    default:
      throw std::runtime_error("Unknown sampling method");
  }
}

bool StandardDecodingStrategy::TryAMDGPUTokenSelection(Generator& g) {
  const auto& search = g.search_->params_->search;
  const auto& decoder = g.model_->config_->model.decoder;
  if (g.model_->p_device_->GetType() != DeviceType::AMDGPU || g.computed_logits_ || g.search_->IsDone() ||
      g.last_action_ != Generator::Action::generated || g.state_->params_->BatchBeamSize() != 1 ||
      g.guidance_logits_processor_ || g_log.enabled || search.repetition_penalty != 1.0f ||
      search.no_repeat_ngram_size != 0 || g.sampling_method_ == Generator::SamplingMethod::kTopP)
    return false;
  const bool greedy = g.sampling_method_ == Generator::SamplingMethod::kGreedy;
  if (!AMDGPU::IsTokenSelectionEnabled(!greedy))
    return false;
  const bool hip_profile = std::any_of(decoder.session_options.provider_options.begin(),
                                       decoder.session_options.provider_options.end(), [](const auto& options) {
                                         return options.name == "AMDGPU" && std::any_of(options.options.begin(), options.options.end(), [](const auto& option) {
                                                  return option.first == "profile" && option.second == "hip";
                                                });
                                       });
  const int length = g.search_->GetSequenceLength();
  if (!hip_profile || (g.rope_context_threshold_ != 0 && g.rope_cache_length_ > 0 &&
                       (g.rope_cache_length_ >= g.rope_context_threshold_) != (length >= g.rope_context_threshold_)))
    return false;

  const int vocab_size = g.model_->config_->model.vocab_size;
  const int k = greedy ? 0 : search.top_k;
  const auto& eos = g.model_->config_->model.eos_token_id;
  if (eos.size() > kMaxEosIds || (!greedy && (k < 2 || k > kMaxTopK || !std::isfinite(search.temperature) ||
                                              search.temperature <= 0.0f || !std::isfinite(search.top_p))))
    return false;
  const int candidate_count = greedy ? 0 : k + static_cast<int>(eos.size()) + 1;
  if (candidate_count > vocab_size)
    return false;

  Logits* logits = nullptr;
  if (auto* decoder_state = dynamic_cast<DecoderOnly_State*>(g.state_.get()))
    logits = decoder_state->GetTokenSelectionLogits();
  else if (auto* multimodal_state = dynamic_cast<MultiModalPipelineState*>(g.state_.get()))
    logits = multimodal_state->GetTokenSelectionLogits();
  if (!logits)
    return false;
  const bool in_graph = greedy && g.model_->HasInGraphArgMax();
  const bool mask_eos = length < search.min_length;
  const auto masked_eos = mask_eos ? std::span<const int32_t>(eos) : std::span<const int32_t>{};
  const float top_p = g.sampling_method_ == Generator::SamplingMethod::kTopK ? 0.0f : search.top_p;
  ++amdgpu_selection_attempts_;
  auto next_tokens = g.search_->GetNextTokens();
  const auto exchange = !greedy && GetEnv("ORTGENAI_ENABLE_AMDGPU_TOKEN_SELECTION", 1) == ""
                            ? AMDGPU::GetNativeSamplingExchange()
                            : nullptr;
  HipEpNativeSamplingV1 native_request{};
  const bool native = exchange && logits->BeginNativeSampling(length, next_tokens, native_request);
  if (!native && !(in_graph ? logits->BeginInGraphArgMax(mask_eos, length, next_tokens) : logits->BeginDeviceSelection(candidate_count)))
    return false;
  struct Reset {
    Logits& logits;
    ~Reset() { logits.EndDeviceSelection(); }
  } reset{*logits};

  std::optional<std::mt19937> trial_rng;
  if (native) {
    ++amdgpu_native_attempts_;
    trial_rng.emplace(g.rng_);
    native_request.vocab = vocab_size;
    native_request.top_k = k;
    native_request.mask_count = static_cast<int32_t>(masked_eos.size());
    std::copy(masked_eos.begin(), masked_eos.end(), native_request.masked);
    native_request.top_p = top_p;
    native_request.temperature = search.temperature;
    native_request.draw = std::uniform_real_distribution<double>{}(*trial_rng);
  }
  struct RestoreSampler {
    AMDGPU::ExchangeNativeSampling exchange{};
    HipEpNativeSamplingV1* previous{};
    ~RestoreSampler() {
      if (exchange)
        exchange(previous);
    }
  } restore{native ? exchange : nullptr, native ? exchange(&native_request) : nullptr};

  const auto bindings_before = logits->TokenHandoffs();
  const auto cpu_logits = g.RunWithRopeCache(next_tokens);
  for (size_t i = 0; i < amdgpu_token_handoffs_.size(); ++i)
    amdgpu_token_handoffs_[i] += logits->TokenHandoffs()[i] - bindings_before[i];
  if (!cpu_logits.empty()) {
    g.SetLogits(cpu_logits);
    return false;
  }
  std::optional<int32_t> token;
  if (native) {
    amdgpu_native_ordered_ += native_request.ordered_completion;
    const auto selected = *native_request.host_token;
    if (selected >= 0 && selected < vocab_size) {
      token = selected;
      g.rng_ = *trial_rng;
    }
  } else if (in_graph) {
    token = logits->InGraphArgMaxToken();
  } else {
    token = SelectTokenFromDevice(*g.model_->p_device_, logits->DeviceSelectionRow(), vocab_size,
                                  k, candidate_count, top_p, search.temperature, masked_eos, g.rng_);
  }
  if (token) {
    g.last_action_ = Generator::Action::generated;
    g.search_->CommitToken(*token);
    if (in_graph)
      logits->RetainInGraphToken(g.search_->GetSequenceLength(), *token);
    if (native) {
      logits->RetainNativeToken(g.search_->GetSequenceLength(), *token);
      ++amdgpu_native_commits_;
    }
    ++amdgpu_selection_commits_;
    amdgpu_in_graph_commits_ += in_graph;
    return true;
  }
  g.SetLogits(logits->CopyDeviceSelectionRowToCpu());
  return false;
}

void StandardDecodingStrategy::Step(Generator& g) {
  // Phi3 models switch rope factors at a threshold token; recompute position
  // IDs and KV cache by rewinding and re-appending the sequence.
  if (g.phi3_rope_threshold_ != 0 && g.search_->GetSequenceLength() == g.phi3_rope_threshold_) {
    auto current_seq = cpu_span<int32_t>(g.GetSequence(0).CopyDeviceToCpu());
    {
      [[maybe_unused]] auto suppress_telemetry_append_tracking =
          g.generation_telemetry_.SuppressAppendTracking();
      g.RewindToLength(0);
      g.AppendTokens(current_seq);
    }
  }
  if (!TryAMDGPUTokenSelection(g))
    RunStandardDecodingStep(g);
}

}  // namespace Generators
