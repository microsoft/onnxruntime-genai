#pragma once
namespace Generators {

// This class keeps track of sequences generated.
struct Sequences {
  Sequences(const GeneratorParams& params)
      : max_length_{params.search.max_length},
        current_length_{0} {
    const size_t sequences_size = static_cast<size_t>(params.BatchBeamSize()) * max_length_;
    sequences_ = params.p_device->Allocate<int32_t>(sequences_size);
    if (params.search.num_beams > 1)
      sequences_next_ = params.p_device->Allocate<int32_t>(sequences_size);
  }

  // Returns a sequence of word IDs for a given beam index ( beam_index < batch_beam_size).
  DeviceSpan<int32_t> GetSequence(size_t batch_beam_index) {
    return sequences_.subspan(batch_beam_index * max_length_, current_length_);
  }

  DeviceSpan<int32_t> GetSequences() { return sequences_; }
  DeviceSpan<int32_t> GetNextSequences() { return sequences_next_; }

  // Returns current sequence length.
  int GetSequenceLength() const { return current_length_; }

  // Returns the encoder prompt tokens for a given beam index.
  DeviceSpan<int32_t> GetEncoderPromptTokens(size_t batch_beam_index) {
    return sequences_.subspan(batch_beam_index * max_length_, encoder_prompt_length_);
  }
  int GetEncoderPromptLength() const { return encoder_prompt_length_; }

  // Returns the decoder prompt tokens for a given beam index.
  DeviceSpan<int32_t> GetDecoderPromptTokens(size_t batch_beam_index) {
    return sequences_.subspan(batch_beam_index * max_length_ + encoder_prompt_length_, decoder_prompt_length_);
  }
  int GetDecoderPromptLength() const { return decoder_prompt_length_; }

  // Returns the decoder sequence (decoder prompt tokens + generated decoder tokens) for a given beam index.
  DeviceSpan<int32_t> GetDecoderSequence(size_t batch_beam_index) {
    return sequences_.subspan(batch_beam_index * max_length_ + encoder_prompt_length_, GetDecoderSequenceLength());
  }
  int GetDecoderSequenceLength() const { return current_length_ - encoder_prompt_length_; }

  void SetAppendToEncoder(bool enable) {
    append_to_encoder_ = enable;
    if (!enable && encoder_prompt_length_ > 0)
      encoder_prefill_complete_ = true;
  }
  bool AppendToEncoder() const { return append_to_encoder_; }

  void RecordPromptLength(bool is_encoder_prompt) {
    if (has_generated_tokens_)
      return;
    if (is_encoder_prompt && (!encoder_prefill_complete_ || append_to_encoder_)) {
      encoder_prompt_length_ = current_length_;
      if (!append_to_encoder_)
        encoder_prefill_complete_ = true;
    } else {
      decoder_prompt_length_ = current_length_ - encoder_prompt_length_;
    }
  }
  void MarkGenerationStarted() {
    has_generated_tokens_ = true;
    append_to_encoder_ = false;
    if (encoder_prompt_length_ > 0)
      encoder_prefill_complete_ = true;
  }
  bool HasGeneratedTokens() const { return has_generated_tokens_; }

  // After tokens are appended, this function must be called to update the state & log the tokens
  void AfterAppendNextTokens(DeviceSpan<int32_t>& next_tokens, size_t batch_beam_size);

  const int max_length_;

  // Rewind sequences to ith token
  void RewindTo(size_t index);

 private:
  // Two buffers of shape (batch_size, num_beams, max_seq_length) to store sequences.
  // At each time, there is only one buffer is active. The other one will be active in next token.
  // Each AppendNextTokenToSequences call will trigger a rotation of active buffer.
  DeviceSpan<int32_t> sequences_;
  DeviceSpan<int32_t> sequences_next_;  // This only exists for beam search, to allow for the easy reordering of sequences

  int current_length_;
  int encoder_prompt_length_{0};
  int decoder_prompt_length_{0};
  bool has_generated_tokens_{false};
  bool encoder_prefill_complete_{false};
  bool append_to_encoder_{false};
};

}  // namespace Generators