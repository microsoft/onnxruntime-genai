// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
// --------------------------------------------------------------------------
// Modifications Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// Portions of this file consist of AI generated content.
// --------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <string_view>

namespace Generators {

struct ModelType {
  inline static bool IsQwen4Graph(const std::string& model_type) {
    return model_type == "qwen4_graph" || model_type == "qwen4_flash_graph" || model_type == "qwen38_flash_graph";
  }

  inline static bool IsLLM(const std::string& model_type) {
    if (model_type == "nemotron_bolt")
      return true;
    // Large-language model (LLM)
    static constexpr std::array<std::string_view, 43> LLM = {"bailing", "bailing_hybrid", "chatglm", "decoder", "ernie4_5", "gemma", "gemma2", "gemma3_text", "gemma3_vl_text", "gemma4_text", "gpt2", "gptoss", "granite", "granitemoehybrid", "hunyuandensev1", "inkling2_loop_text", "inkling2_text", "internlm2", "lfm2", "lfm2_audio_text", "lfm2_moe", "lfm2_vl_text", "lfm3", "llama", "mistral", "mistral3_text", "nemotron", "olmo", "phi", "phimoe", "phi3", "phi3small", "qwen2", "qwen2_5_vl_text", "qwen3", "qwen3_vl_text", "qwen3_5_moe_text", "qwen3_5_text", "qwen4_exp_text", "qwen4_graph", "qwen4_flash_graph", "qwen38_flash_graph", "smollm3"};
    return std::find(LLM.begin(), LLM.end(), model_type) != LLM.end();
  }

  inline static bool IsVLM(const std::string& model_type) {
    // Vision-language model (VLM)
    static constexpr std::array<std::string_view, 16> VLM = {
        "bailing_moe_v3_vl", "fara", "florence2", "gemma3", "lfm2_vl", "lfm3_vl", "llava", "mistral3",
        "nemotron_parse", "phi3v", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe", "qwen4_exp",
        "videochat_flash_qwen"};
    return std::find(VLM.begin(), VLM.end(), model_type) != VLM.end();
  }

  inline static bool IsALM(const std::string& model_type) {
    // Audio-language model (ALM): audio in, text out. "lfm2_audio" and "lfm3_audio" run the multi-modal
    // pipeline (speech encoder -> embedding -> decoder), "whisper" its own encoder-decoder model.
    static constexpr std::array<std::string_view, 3> ALM = {"lfm2_audio", "lfm3_audio", "whisper"};
    return std::find(ALM.begin(), ALM.end(), model_type) != ALM.end();
  }

  inline static bool IsMMM(const std::string& model_type) {
    // Multi-modal model (MMM)
    static constexpr std::array<std::string_view, 3> MMM = {"gemma4", "gemma4_unified", "phi4mm"};
    return std::find(MMM.begin(), MMM.end(), model_type) != MMM.end();
  }

  inline static bool IsPipe(const std::string& model_type) {
    // Pipeline (Pipe)
    static constexpr std::array<std::string_view, 5> Pipe = {"decoder-pipeline", "fara", "qwen2_5_vl", "qwen3_vl", "gemma4"};
    return std::find(Pipe.begin(), Pipe.end(), model_type) != Pipe.end();
  }

  inline static bool IsRNNT(const std::string& model_type) {
    // RNN-Transducer encoder/decoder/joiner models.
    static constexpr std::array<std::string_view, 1> rnnt_types = {"nemotron_speech"};
    return std::find(rnnt_types.begin(), rnnt_types.end(), model_type) != rnnt_types.end();
  }

  inline static bool IsTDT(const std::string& model_type) {
    static constexpr std::array<std::string_view, 1> TDT = {"parakeet_tdt"};
    return std::find(TDT.begin(), TDT.end(), model_type) != TDT.end();
  }

  // Transducer models (RNNT, TDT) bypass the standard search/logits pipeline
  // and drive a custom encoder/decoder/joiner loop via TransducerState.
  inline static bool IsTransducer(const std::string& model_type) {
    return IsRNNT(model_type) || IsTDT(model_type);
  }

  // Streaming encoder-decoder ASR models (e.g. Moonshine). Architecturally
  // distinct from transducers (audio encoder + auto-regressive transformer
  // decoder with self+cross KV cache) but share the same runtime contract:
  // bypass the search/logits pipeline and drive token emission via
  // TransducerState::StepToken().
  inline static bool IsStreamingEncDecASR(const std::string& model_type) {
    static constexpr std::array<std::string_view, 1> streaming_enc_dec = {"streaming_enc_dec_asr"};
    return std::find(streaming_enc_dec.begin(), streaming_enc_dec.end(), model_type) != streaming_enc_dec.end();
  }

  // Text-to-speech models: text in, audio out. They bypass the search/logits pipeline and
  // synthesize audio through SpeechSynthesisState.
  inline static bool IsTTS(const std::string& model_type) {
    return model_type == "kokoro";
  }

  inline static bool IsQwenVLFamily(const std::string& model_type) {
    // Models using Qwen-style three-axis mRoPE positions.
    static constexpr std::array<std::string_view, 13> QwenVL = {"bailing_moe_v3_vl", "fara", "qwen2_5_vl_text", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_text", "qwen3_5", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5_text", "qwen4_exp", "qwen4_exp_text", "videochat_flash_qwen"};
    return std::find(QwenVL.begin(), QwenVL.end(), model_type) != QwenVL.end();
  }

  inline static bool IsPixtralFamily(const std::string& model_type) {
    // Pixtral family: per-image vision loop with variable resolution
    return model_type == "mistral3";
  }

  inline static bool IsLFM2(const std::string& model_type) {
    // Liquid Foundation Model 2: hybrid attention/conv architecture with conv state cache.
    // The MoE variant (LFM2-8B-A1B, LFM2.5-8B-A1B, LFM2-24B-A2B) has the same runtime shape, and
    // "lfm2_vl_text" / "lfm2_audio_text" are LFM2-VL / LFM2-Audio checkpoints exported as plain text
    // decoders; all have the same conv/attention layer mix and need the same conv state cache.
    // LFM3 adds sliding-window attention layers, which keep a KV cache like the full ones.
    return model_type == "lfm2" || model_type == "lfm2_moe" || model_type == "lfm2_vl_text" ||
           model_type == "lfm2_audio_text" || model_type == "lfm3";
  }
};

}  // namespace Generators
