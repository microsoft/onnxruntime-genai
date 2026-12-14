#include "generator/generators.h"
#include "softmax.h"
#include "sampling_distribution.h"
#include "search.h"
#include "beam_search_scorer.h"
#include <queue>
#include <algorithm>
#include <cmath>
#include <limits>

#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace Generators {

int32_t ArgMax(std::span<const float> values) {
#if defined(_M_X64) || defined(__x86_64__)
  constexpr size_t lanes = 4;
  constexpr size_t block_size = 4 * lanes;
  if (values.size() >= block_size) {
    const float first = values.front();
    if (std::isnan(first))
      return 0;

    auto max_first = _mm_set1_ps(first);
    auto max_second = max_first;
    auto max_third = max_first;
    auto max_fourth = max_first;
    size_t offset = 0;
    for (; offset + block_size <= values.size(); offset += block_size) {
      const float* block = values.data() + offset;
      max_first = _mm_max_ps(_mm_loadu_ps(block), max_first);
      max_second = _mm_max_ps(_mm_loadu_ps(block + lanes), max_second);
      max_third = _mm_max_ps(_mm_loadu_ps(block + 2 * lanes), max_third);
      max_fourth = _mm_max_ps(_mm_loadu_ps(block + 3 * lanes), max_fourth);
    }
    const auto maxima = _mm_max_ps(_mm_max_ps(max_first, max_second), _mm_max_ps(max_third, max_fourth));
    float lane_maxima[lanes];
    _mm_storeu_ps(lane_maxima, maxima);
    float maximum = *std::max_element(lane_maxima, lane_maxima + lanes);
    for (; offset < values.size(); ++offset)
      maximum = std::max(maximum, values[offset]);

    const auto target = _mm_set1_ps(maximum);
    offset = 0;
    for (; offset + lanes <= values.size(); offset += lanes) {
      const auto mask = static_cast<unsigned>(_mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(values.data() + offset), target)));
      if (mask != 0) {
#if defined(_MSC_VER)
        unsigned long bit_index = 0;
        _BitScanForward(&bit_index, mask);
        return static_cast<int32_t>(offset + bit_index);
#else
        return static_cast<int32_t>(offset + static_cast<size_t>(__builtin_ctz(mask)));
#endif
      }
    }
    for (; offset < values.size(); ++offset) {
      if (values[offset] == maximum)
        return static_cast<int32_t>(offset);
    }
  }
#endif
  return ArgMax<float>(values);
}

Search_Cpu::Search_Cpu(const GeneratorParams& params)
    : Search{params},
      cpu_device_{*GetDeviceInterface(DeviceType::CPU)} {
  auto batch_beam_size = params.BatchBeamSize();

  sequence_lengths_ = cpu_device_.Allocate<int32_t>(batch_beam_size);
}

GreedySearch_Cpu::GreedySearch_Cpu(const GeneratorParams& params)
    : Search_Cpu(params) {
  next_tokens_ptr_ = cpu_device_.Allocate<int32_t>(params.search.batch_size);
  next_tokens_ptr_.Zero();
  next_tokens_ = cpu_span<int32_t>(next_tokens_ptr_.Span());

  eos_seen_buffer_ = AllocateArray<bool>(params.search.batch_size, &eos_seen_);
  memset(eos_seen_.data(), 0, eos_seen_.size_bytes());
}

BeamSearch_Cpu::BeamSearch_Cpu(const GeneratorParams& params)
    : Search_Cpu(params) {
  assert(params_->search.num_beams > 1);  // If 1, use GreedySearch
  beam_scorer_ = std::make_unique<BeamSearchScorer>(*params_);

  next_tokens_buffer_ = AllocateArray<int32_t>(params.BatchBeamSize(), &next_tokens_);
  memset(next_tokens_buffer_.get(), 0, next_tokens_.size_bytes());
}

BeamSearch_Cpu::~BeamSearch_Cpu() = default;

void Search_Cpu::ResetDone() {
  // Reset done count/state
  done_ = false;
}

void GreedySearch_Cpu::ResetDone() {
  Search_Cpu::ResetDone();
  not_done_count_ = params_->search.batch_size;
  memset(eos_seen_.data(), 0, eos_seen_.size_bytes());
}

DeviceSpan<float> Search_Cpu::GetLogits() const {
  return next_token_scores_;
}

void Search_Cpu::SetLogits(DeviceSpan<float> logits) {
  next_token_scores_ = logits;
  next_token_scores_.CopyDeviceToCpu();  // To the device->cpu copy once here as all later calls use CpuSpan()
}

void Search_Cpu::SaveStateForTransactionImpl(bool /*checkpoint_local_state*/) {
  auto sequence_lengths = sequence_lengths_.CpuSpan();
  transaction_sequence_lengths_.assign(sequence_lengths.begin(), sequence_lengths.end());
  transaction_done_ = done_;
}

void Search_Cpu::RestoreStateForTransactionImpl() {
  copy(std::span<const int32_t>{transaction_sequence_lengths_}, sequence_lengths_.CpuSpan());
  sequence_lengths_.CopyCpuToDevice();
  done_ = transaction_done_;
}

void GreedySearch_Cpu::SaveStateForTransactionImpl(bool checkpoint_local_state) {
  Search_Cpu::SaveStateForTransactionImpl(checkpoint_local_state);
  transaction_next_tokens_.assign(next_tokens_.begin(), next_tokens_.end());
  if (!transaction_eos_seen_)
    transaction_eos_seen_ = std::make_unique<bool[]>(eos_seen_.size());
  copy(std::span<const bool>{eos_seen_}, std::span<bool>{transaction_eos_seen_.get(), eos_seen_.size()});
  transaction_not_done_count_ = not_done_count_;
}

void GreedySearch_Cpu::RestoreStateForTransactionImpl() {
  Search_Cpu::RestoreStateForTransactionImpl();
  copy(std::span<const int32_t>{transaction_next_tokens_}, next_tokens_);
  copy(std::span<const bool>{transaction_eos_seen_.get(), eos_seen_.size()}, eos_seen_);
  not_done_count_ = transaction_not_done_count_;
}

DeviceSpan<int32_t> GreedySearch_Cpu::GetNextTokens() {
  return next_tokens_ptr_;
}

DeviceSpan<int32_t> BeamSearch_Cpu::GetNextTokens() {
  return beam_scorer_->GetNextTokens();
}

DeviceSpan<int32_t> BeamSearch_Cpu::GetNextIndices() {
  return beam_scorer_->GetNextIndices();
}

void BeamSearch_Cpu::SelectTop() {
  auto next_token_scores = next_token_scores_.CpuSpan();

  // Normalize next token scores
  for (size_t i = 0; i < params_->BatchBeamSize(); i++) {
    std::span<float> const scores = next_token_scores.subspan(i * static_cast<size_t>(params_->config.model.vocab_size), params_->config.model.vocab_size);
    LogSoftMax(scores, 1.0);
  }

  auto beam_scores = beam_scorer_->GetNextScores().Span();

  // Add beam score to next token scores. Corresponding python code is like:
  //    next_token_scores = next_token_scores + beam_scores[:, None].expand_as(next_token_scores)
  // TODO(aciddelgado): use thread pool to parallel
  int offset = 0;
  int batch_beam_index = 0;
  for (int i = 0; i < params_->search.batch_size; i++) {
    for (int j = 0; j < params_->search.num_beams; j++, batch_beam_index++) {
      for (int k = 0; k < params_->config.model.vocab_size; k++, offset++) {
        next_token_scores[offset] += beam_scores[batch_beam_index];
      }
    }
  }

  const size_t top_k = 2 * params_->search.num_beams;

  auto scores = std::make_unique<float[]>(top_k * params_->search.batch_size);     // Score of top_k tokens
  auto indices = std::make_unique<int32_t[]>(top_k * params_->search.batch_size);  // beam index of top_k tokens
  auto tokens = std::make_unique<int32_t[]>(top_k * params_->search.batch_size);   // token id of top_k tokens

  auto next_scores = std::span<float>(scores.get(), top_k * params_->search.batch_size);
  auto next_indices = std::span<int32_t>(indices.get(), top_k * params_->search.batch_size);
  auto next_tokens = std::span<int32_t>(tokens.get(), top_k * params_->search.batch_size);

  // Use partial_sort to find only the top 2*num_beams elements per batch,
  // instead of heapifying the entire vocab*beams array via priority_queue.
  const size_t total_elements = static_cast<size_t>(params_->search.num_beams) * params_->config.model.vocab_size;
  // Defense-in-depth: a plain assert() is compiled out under NDEBUG (release
  // builds), so enforce the invariant that partial_sort relies on at runtime.
  // This is normally guaranteed by the vocab_size >= 2 validation for beam
  // search in Generator::Generator.
  if (total_elements < top_k)
    throw std::runtime_error("Beam search requires num_beams * vocab_size (" + std::to_string(total_elements) + ") to be at least 2 * num_beams (" + std::to_string(top_k) + "); vocab_size is too small");

  // Reuse class member to avoid re-allocating on every call (size is constant).
  select_top_idx_.resize(total_elements);

  for (size_t batch_index = 0; batch_index < static_cast<size_t>(params_->search.batch_size); batch_index++) {
    auto token_scores_sub = next_token_scores.subspan(batch_index * total_elements, total_elements);

    // Build index array and partial_sort to find top_k elements
    std::iota(select_top_idx_.begin(), select_top_idx_.end(), 0);
    std::partial_sort(select_top_idx_.begin(), select_top_idx_.begin() + top_k, select_top_idx_.end(),
                      [&token_scores_sub](int32_t a, int32_t b) { return token_scores_sub[a] > token_scores_sub[b]; });

    auto next_indices_sub = next_indices.subspan(top_k * batch_index, top_k);
    auto next_tokens_sub = next_tokens.subspan(top_k * batch_index, top_k);
    auto next_scores_sub = next_scores.subspan(top_k * batch_index, top_k);
    for (size_t i = 0; i < top_k; i++) {
      next_indices_sub[i] = select_top_idx_[i] / params_->config.model.vocab_size;
      next_tokens_sub[i] = select_top_idx_[i] % params_->config.model.vocab_size;
      next_scores_sub[i] = token_scores_sub[select_top_idx_[i]];
    }
  }

#if 0  // TODO(ryanhill): Use logging option
  DumpSpan(std::cout, next_tokens);
  DumpSpan(std::cout, next_indices_);
  DumpSpan(std::cout, next_scores_);
#endif

  beam_scorer_->Process(sequences_, next_scores, next_tokens, next_indices);
  next_tokens_ = cpu_span<int32_t>(beam_scorer_->GetNextTokens().Span());

  AppendNextTokensToSequences();
}

void GreedySearch_Cpu::SelectTop() {
  // next_tokens = torch.argmax(scores, dim=-1)
  for (size_t batch_id = 0; batch_id < params_->search.batch_size; batch_id++) {
    if (PadIfAlreadyEOS(batch_id)) {
      continue;
    }

    std::span<const float> const scores = next_token_scores_.CpuSpan().subspan(batch_id * params_->config.model.vocab_size, params_->config.model.vocab_size);
    auto const token = ArgMax(scores);
    SetNextToken(batch_id, token);
  }

  if (!done_)
    AppendNextTokensToSequences();
}

void GreedySearch_Cpu::CommitToken(int32_t token) {
  // Speculative decoding already decided this token, so commit it exactly like SelectTop's tail
  // (SetNextToken handles EOS/done accounting, AppendNextTokensToSequences appends + checks
  // max_length) but skip the argmax since the id is known. batch_size is always 1 here.
  SetNextToken(0, token);
  if (!done_)
    AppendNextTokensToSequences();
}

void GreedySearch_Cpu::SampleTopK(int k, float temperature, std::mt19937& rng) {
  const int vocab_size = params_->config.model.vocab_size;
  SampledCategorical dist;  // reused across the batch loop

  for (size_t batch_id = 0; batch_id < params_->search.batch_size; batch_id++) {
    if (PadIfAlreadyEOS(batch_id)) {
      continue;
    }
    std::span<float> const scores = next_token_scores_.CpuSpan().subspan(batch_id * vocab_size, vocab_size);
    ComputeSampledCategorical({scores.data(), scores.size()}, k, /*top_p=*/0.0f, temperature, dist);
    SetNextToken(batch_id, SampleCategoricalToken(dist.indices, dist.probs, rng));
  }
  if (!done_)
    AppendNextTokensToSequences();
}

// Top-P (nucleus) sampling; nucleus selection shared with speculative decoding via ComputeSampledCategorical.
void GreedySearch_Cpu::SampleTopP(float p, float temperature, std::mt19937& rng) {
  const int vocab_size = params_->config.model.vocab_size;
  SampledCategorical dist;  // reused across the batch loop

  for (size_t batch_id = 0; batch_id < params_->search.batch_size; batch_id++) {
    if (PadIfAlreadyEOS(batch_id)) {
      continue;
    }

    std::span<float> scores = next_token_scores_.CpuSpan().subspan(batch_id * vocab_size, vocab_size);
    // top_k=0 -> pure nucleus path.
    ComputeSampledCategorical({scores.data(), scores.size()}, /*top_k=*/0, p, temperature, dist);
    SetNextToken(batch_id, SampleCategoricalToken(dist.indices, dist.probs, rng));
  }
  if (!done_)
    AppendNextTokensToSequences();
}

void GreedySearch_Cpu::SampleTopKTopP(int k, float p, float temperature, std::mt19937& rng) {
  assert(temperature > 0.0f);
  const int vocab_size = params_->config.model.vocab_size;
  SampledCategorical dist;  // reused across the batch loop

  for (size_t batch_id = 0; batch_id < params_->search.batch_size; batch_id++) {
    if (PadIfAlreadyEOS(batch_id)) {
      continue;
    }

    std::span<float> scores = next_token_scores_.CpuSpan().subspan(batch_id * vocab_size, vocab_size);
    ComputeSampledCategorical({scores.data(), scores.size()}, k, p, temperature, dist);
    SetNextToken(batch_id, SampleCategoricalToken(dist.indices, dist.probs, rng));
  }
  if (!done_)
    AppendNextTokensToSequences();
}

bool GreedySearch_Cpu::PadIfAlreadyEOS(size_t batch_id) {
  // If this batch entry has already seen the EOS token, append the pad token
  if (!eos_seen_[batch_id]) {
    return false;
  }

  next_tokens_[batch_id] = params_->config.model.pad_token_id;
  return true;
}

void GreedySearch_Cpu::SetNextToken(size_t batch_id, int32_t token) {
  next_tokens_[batch_id] = token;
  if (contains(params_->config.model.eos_token_id, token)) {
    eos_seen_[batch_id] = true;
    if (g_log.enabled && g_log.hit_eos)
      Log("hit_eos", "EOS seen on batch " + std::to_string(batch_id));
    if (--not_done_count_ == 0) {
      done_ = true;
    }
  }
}

void GreedySearch_Cpu::AppendNextTokensToSequences() {
  // Append next token to each sequence.
  auto sequences_span = sequences_.GetSequences().CpuSpan();
  auto current_length = sequences_.GetSequenceLength();
  auto next_tokens = next_tokens_ptr_.Span();  // always on cpu
  auto batch_beam_size = params_->BatchBeamSize();
  for (int i = 0; i < batch_beam_size; i++) {
    sequences_span[i * sequences_.max_length_ + current_length] = next_tokens[i];
  }
  sequences_.GetSequences().CopyCpuToDevice();

  sequences_.AfterAppendNextTokens(next_tokens_ptr_, batch_beam_size);

  if (sequences_.GetSequenceLength() == params_->search.max_length) {
    if (g_log.enabled && g_log.hit_max_length)
      Log("hit_max_length", "greedy cpu hit");
    done_ = true;
  }
}

void GreedySearch_Cpu::AppendTokens(DeviceSpan<int32_t>& next_tokens) {
  // Set user-defined next tokens
  auto next_tokens_cpu = next_tokens.CpuSpan();
  auto batch_size = params_->search.batch_size;
  auto tokens_count_per_batch = next_tokens_cpu.size() / batch_size;
  for (size_t j = 0; j < tokens_count_per_batch; j++) {
    for (size_t i = 0; i < batch_size; i++) {
      SetNextToken(i, next_tokens_cpu[i * tokens_count_per_batch + j]);
    }
    AppendNextTokensToSequences();
  }

  ResetDone();
  // A full sequence stays done, as on CUDA, so no sampled token is written past max_length.
  done_ = sequences_.GetSequenceLength() >= params_->search.max_length;
}

void GreedySearch_Cpu::RewindTo(size_t index) {
  ResetDone();

  // Set next tokens to the last tokens in the sequence
  if (index > 0) {
    for (int i = 0; i < params_->BatchBeamSize(); i++) {
      next_tokens_[i] = sequences_.GetSequences().Span()[(i * sequences_.max_length_) + index];
    }
  } else
    memset(next_tokens_.data(), 0, next_tokens_.size_bytes());
  sequences_.RewindTo(index);
}

void BeamSearch_Cpu::AppendTokens(DeviceSpan<int32_t>& next_tokens) {
  // Set user-defined next tokens
  auto next_tokens_cpu = next_tokens.CpuSpan();
  auto batch_beam_size = params_->BatchBeamSize();
  auto tokens_count_per_batch = next_tokens_cpu.size() / params_->search.batch_size;
  if (tokens_count_per_batch > sequences_.max_length_) {
    throw std::runtime_error("User-defined tokens exceed max_length.");
  }

  auto next_sequences_span = sequences_.GetNextSequences().Span();
  // Copy the user-defined tokens to the sequences
  for (ptrdiff_t i = 0; i < batch_beam_size; i++) {
    std::span<int32_t> target = next_sequences_span.subspan(i * sequences_.max_length_, tokens_count_per_batch);
    std::span<const int32_t> source = next_tokens_cpu.subspan((i / params_->search.num_beams) * tokens_count_per_batch, tokens_count_per_batch);
    copy(source, target);
  }
  sequences_.AfterAppendNextTokens(next_tokens, params_->search.batch_size);  // next_tokens is not expanded
}

bool BeamSearch_Cpu::IsDone() const {
  if (beam_scorer_->IsDone()) {
    return true;
  } else if (sequences_.GetSequenceLength() == params_->search.max_length) {
    return true;
  }
  return false;
}

void BeamSearch_Cpu::AppendNextTokensToSequences() {
  auto sequences_span = sequences_.GetSequences().CpuSpan();
  auto sequences_next_span = sequences_.GetNextSequences().CpuSpan();
  auto max_length = sequences_.max_length_;
  auto current_length = sequences_.GetSequenceLength();
  auto batch_beam_next_tokens = beam_scorer_->GetNextTokens().Span();
  auto batch_beam_indices = beam_scorer_->GetNextIndices().Span();
  auto batch_beam_size = params_->BatchBeamSize();

  for (ptrdiff_t i = 0; i < batch_beam_size; i++) {
    int batch_beam_index = batch_beam_indices[i];
    std::span<const int32_t> source = sequences_span.subspan(static_cast<size_t>(batch_beam_index) * max_length, current_length);
    std::span<int32_t> target = sequences_next_span.subspan(i * max_length, current_length);
    copy(source, target);

    // Append next token to each beam.
    sequences_next_span[i * max_length + current_length] = batch_beam_next_tokens[i];
  }
  auto next_tokens_device = beam_scorer_->GetNextTokens();
  sequences_.GetNextSequences().CopyCpuToDevice();
  sequences_.AfterAppendNextTokens(next_tokens_device, params_->BatchBeamSize());

  if (sequences_.GetSequenceLength() == params_->search.max_length) {
    if (g_log.enabled && g_log.hit_max_length)
      Log("hit_max_length", "beam cpu hit");
    done_ = true;
  }
}

void BeamSearch_Cpu::Finalize(size_t num_return_sequences) {
  if (finalized_)
    return;
  beam_scorer_->Finalize(sequences_, num_return_sequences);
  finalized_ = true;
}

DeviceSpan<int32_t> BeamSearch_Cpu::GetSequence(size_t index) {
  size_t batch_id = index / params_->search.num_return_sequences;
  size_t beam_id = index % params_->search.num_return_sequences;
  Finalize(params_->search.num_return_sequences);
  return beam_scorer_->GetBeamHypotheses(batch_id, beam_id);
}

DeviceSpan<int32_t> BeamSearch_Cpu::GetSequence(size_t batch_id, size_t beam_id) {
  Finalize(params_->search.num_return_sequences);
  return beam_scorer_->GetBeamHypotheses(batch_id, beam_id);
}

std::span<float> Search_Cpu::GetScores(int batch_beam_index) {
  assert(batch_beam_index >= 0 && batch_beam_index < params_->BatchBeamSize());
  return next_token_scores_.CpuSpan().subspan(static_cast<size_t>(batch_beam_index) * params_->config.model.vocab_size, params_->config.model.vocab_size);
}

void Search_Cpu::ApplyMinLength(int min_length, std::optional<int> sequence_length) {
  const int length = sequence_length.value_or(sequences_.GetSequenceLength());
  if (length >= min_length) {
    return;
  }

  const int batch_beam_size = params_->BatchBeamSize();
  for (int i = 0; i < batch_beam_size; i++) {
    std::span<float> const beam_token_scores = GetScores(i);
    ApplyMinLengthToLogits(beam_token_scores, length, min_length,
                           params_->config.model.eos_token_id);
  }
}

void Search_Cpu::ApplyRepetitionPenalty(float penalty) {
  if (penalty == 1.0f)
    return;

  const int batch_beam_size = params_->BatchBeamSize();
  for (int i = 0; i < batch_beam_size; i++) {
    std::span<float> const beam_token_scores = GetScores(i);
    std::span<const int32_t> const sequence = sequences_.GetSequence(i).CopyDeviceToCpu();
    ApplyRepetitionPenaltyToLogits(beam_token_scores, sequence, penalty, repetition_penalty_visited_);
  }
}

void Search_Cpu::ApplyNoRepeatNgram(int ngram_size) {
  if (ngram_size <= 0)
    return;

  const int sequence_length = sequences_.GetSequenceLength();
  // Need at least one complete n-gram in history before anything can be banned.
  if (sequence_length < ngram_size)
    return;

  const int prefix_length = ngram_size - 1;
  const int batch_beam_size = params_->BatchBeamSize();
  for (int i = 0; i < batch_beam_size; i++) {
    std::span<float> const beam_token_scores = GetScores(i);
    std::span<const int32_t> const sequence = sequences_.GetSequence(i).CpuSpan();

    // The prefix we are about to extend: the trailing (ngram_size - 1) tokens.
    std::span<const int32_t> const target_prefix = sequence.subspan(sequence_length - prefix_length, prefix_length);

    // Scan every historical n-gram. Its first (ngram_size - 1) tokens form a prefix
    // and its last token is what followed. If the prefix matches the trailing prefix,
    // ban that following token so the same n-gram cannot repeat.
    const int last_start = sequence_length - ngram_size;
    for (int start = 0; start <= last_start; start++) {
      bool matches = true;
      for (int j = 0; j < prefix_length; j++) {
        if (sequence[start + j] != target_prefix[j]) {
          matches = false;
          break;
        }
      }
      if (matches) {
        const int32_t banned_token = sequence[start + prefix_length];
        if (banned_token >= 0 && banned_token < params_->config.model.vocab_size)
          beam_token_scores[banned_token] = std::numeric_limits<float>::lowest();
      }
    }
  }
}

}  // namespace Generators
