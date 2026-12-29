// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "span.h"

namespace Generators::test {

// A scripted stand-in for the CUDA-graph decode loop. It reproduces the loop's observable contract without a model:
//
//  - the "model" is a function of the position: the greedy token at sequence position p is TokenAt(p), so a Request that
//    runs it sees the sequence prompt ++ TokenAt(H), TokenAt(H + 1), ... (H = prompt length) regardless of how the steps
//    were chunked, and re-ingesting a longer history (a continued turn) keeps producing TokenAt of the next position;
//  - the drafter is right on the cycles named by `accept_pattern` (cycled), so cycles commit 1 or 2 tokens; SetDrafts()
//    switches to the fold's multi-draft cycles (1..7 drafts per verify, any accepted prefix 0..drafts per cycle), also
//    on a device with several slots, where every slot cycles through the accepted counts by its own batched cycles and
//    SetSlotAcceptedCounts() gives a slot a pattern of its own (the slots of a batch then accept unequal prefixes);
//  - `dense_prefill` models the fast prefill: chunks of any size advance the ledger at bank 0 (no S=2 pairs), the hand-off
//    to the decode state happens in BeginDecode(run_cycle = true) and only once all chunks arrived, `preferred_chunk` is
//    the chunk size the device asks the executor for;
//  - the pending token / in-flight cycle / ledger bookkeeping follows Qwen4GraphEngine, and misuse (a wait without a
//    cycle in flight, an advance of something that was not waited for, prefill after decoding started, ...) throws, so the
//    tests also prove the executor drives the device in a legal order;
//  - a cycle runs asynchronously: it is enqueued by BeginDecode/Advance and completes once something synchronizes the
//    stream (WaitCycle, Drain, CheckDecodeStatus, Reset). Like the real device, Drain() completes it without consuming its
//    record (the cycle stays "in flight" until WaitCycle), and CheckDecodeStatus() synchronizes itself and reports the
//    error bits accumulated by every completed cycle, consumed or not, until Reset() clears them. `fail_cycle` makes a cycle
//    accumulate such bits when it completes, so a failure only becomes visible after the stream was drained;
//  - the batched cycles of a device with several slots complete the same way (WaitBatchDecode, Drain, CheckDecodeStatus,
//    Reset and ResetSlot synchronize), but the error bits are the slot's own: `fail_slot_cycle` names, per slot, the batched
//    cycle of that slot (1-based) that leaves bits in it, ResetSlot() clears only that slot's bits and CheckDecodeStatus()
//    reports those of every slot that started decoding, not only slot 0's. EnqueueBatchDecode() refuses a slot that is not
//    decoding (the real device would run a verify step from garbage), and AdvanceBatchDecode() records in `calls` whether the
//    executor deferred the next cycle ("advance_batch:<slots that continue>[:deferred]").
class ScriptedQwen4Device final : public Qwen4DecodeDevice {
 public:
  explicit ScriptedQwen4Device(int capacity = 68, bool mtp = true, size_t max_batch_size = 1)
      : capacity_{capacity}, mtp_{mtp}, max_batch_size_{max_batch_size}, ledger_{capacity} {
    slot_ledgers_.assign(max_batch_size_, Qwen4DecodeLedger{capacity});
    slot_ingested_.resize(max_batch_size_);
    slot_decoding_.assign(max_batch_size_, false);
    slot_pending_.assign(max_batch_size_, -1);
    slot_cycles_.assign(max_batch_size_, 0);
    slot_error_bits_.assign(max_batch_size_, 0);
    slot_expected_prefill_.assign(max_batch_size_, 0);
    slot_draft_shared_.assign(max_batch_size_, false);
  }

  // ---- script ----
  std::vector<bool> accept_pattern{true, false};
  std::map<size_t, int32_t> overrides;  // position -> token (for example the EOS id)
  int32_t TokenAt(size_t position) const {
    const auto found = overrides.find(position);
    if (found != overrides.end()) return found->second;
    return static_cast<int32_t>(10 + (position * 7) % 40);  // never the EOS id 1 or a stop-string token (< 10)
  }

  bool dense_prefill{};
  bool sampling_supported{};
  std::vector<float> sampled_logits;
  std::vector<int32_t> sampled_draft_tokens;
  std::vector<std::vector<int32_t>> sampled_draft_dist_indices;
  std::vector<std::vector<float>> sampled_draft_dist_probs;
  std::function<void(size_t, const SampledDraftCallbacks&, std::vector<int32_t>&,
                     std::vector<std::vector<int32_t>>&, std::vector<std::vector<float>>&)>
      sample_proposal;
  std::map<size_t, TokenSampler> samplers;
  std::map<size_t, SampledDraftCallbacks> sampled_draft_callbacks;
  bool SupportsSampling() const override { return sampling_supported; }
  void SetTokenSampler(size_t slot, TokenSampler sampler) override {
    if (sampler && !sampling_supported) throw std::logic_error("Scripted sampling is not enabled");
    samplers[slot] = std::move(sampler);
  }
  void SetSampledDraftCallbacks(size_t slot, SampledDraftCallbacks callbacks) override {
    sampled_draft_callbacks[slot] = std::move(callbacks);
  }
  int32_t SelectPendingToken(size_t slot) override {
    if (samplers[slot]) {
      slot_pending_[slot] = samplers[slot](sampled_logits);
      if (slot == 0) pending_ = slot_pending_[0];
    }
    return max_batch_size_ == 1 ? pending_ : slot_pending_[slot];
  }
  size_t preferred_chunk{};
  int draft_forward_override{-1};
  bool prefix_caching{};
  bool fail_capture_allocation{};
  bool fail_capture_after_eviction{};
  bool refuse_capture_after_eviction{};
  bool fail_restore{};
  size_t max_prefix_snapshots{8};

  // Called at the end of ExpectPrefillTokens(), that is between the publication of a turn's prompt length and its first
  // PrefillChunk(): a test that drives several Engines blocks here to interleave their owner threads the worst way.
  std::function<void(size_t)> on_expect_prefill;
  // The same for ExpectPrefillTokensSlot(): (slot, total).
  std::function<void(size_t, size_t)> on_expect_prefill_slot;

  // Every verify proposes `drafts` tokens and accepts the next entry of `accepted_counts` (cycled, each 0..drafts) of them
  // in order, so the cycle commits that many tokens + 1 (the correction, or the bonus when all were accepted). The record
  // then reports them like the production device does, through `accepted_count`. Call it before the first Reset().
  // The bank ring of every ledger, the per-slot ones included, follows the verify width, as on the real device.
  void SetDrafts(int drafts, std::vector<int> accepted_counts) {
    if (drafts < 1 || drafts > 7) throw std::invalid_argument("a verify proposes 1..7 drafts");
    for (const int count : accepted_counts) {
      if (count < 0 || count > drafts) throw std::invalid_argument("a verify accepts 0..drafts drafts");
    }
    drafts_ = drafts;
    accepted_counts_ = std::move(accepted_counts);
    slot_accepted_counts_.clear();
    reserved_tail = std::max(reserved_tail, drafts + 1);
    ConfigureLedger(ledger_);
    for (auto& slot_ledger : slot_ledgers_) ConfigureLedger(slot_ledger);
  }

  // The accepted counts of the batched cycles of one slot (cycled like SetDrafts()'s, each 0..drafts) instead of the
  // shared ones, so that the slots of one batch accept unequal prefixes in the same cycle. Call it after SetDrafts().
  void SetSlotAcceptedCounts(size_t slot, std::vector<int> accepted_counts) {
    if (slot >= max_batch_size_) throw std::out_of_range("no such slot");
    if (accepted_counts.empty()) throw std::invalid_argument("a slot pattern names at least one accepted count");
    for (const int count : accepted_counts) {
      if (count < 0 || count > drafts_) throw std::invalid_argument("a verify accepts 0..drafts drafts");
    }
    slot_accepted_counts_[slot] = std::move(accepted_counts);
  }

  // Every verify step runs this tree of drafts (row 0 is the root, `tokens[0]` unused) through the walk of the production
  // device. The token after a row is the slot sampler's draw from `sampled_logits`, or TokenAt() of its position.
  void SetTree(std::vector<int32_t> tokens, std::vector<int32_t> parents) {
    SetDrafts(std::max(static_cast<int>(parents.size()) - 1, 1), {0});
    tree_tokens_ = std::move(tokens);
    tree_parents_ = std::move(parents);
  }
  void SetTokenBudget(size_t slot, size_t tokens) override {
    if (slot == 0) token_budget_ = tokens;
  }

  // ---- observation ----
  struct PrefillPleHint {
    std::vector<int32_t> tokens;
    int32_t ctx0{};
    int32_t ctx1{};
    size_t before_prefill_index{};
  };
  std::vector<std::string> calls;      // "reset", "expect:<n>", "prefill:<n>", "begin:<run_cycle>", "wait", "advance:<more>", "drain"
  std::vector<int32_t> ingested;       // tokens received since the last reset, in order
  std::vector<size_t> prefill_totals;  // for every PrefillChunk, the prompt length the device was told to expect (0 = none)
  // for every PrefillChunkSlot, the slot and the prompt length the device was told to expect for it (0 = none)
  std::vector<std::pair<size_t, size_t>> slot_prefill_totals;
  std::vector<PrefillPleHint> ple_hints;
  size_t cycles_enqueued{};
  size_t handoffs{};                           // dense prefill: hand-offs performed (one per BeginDecode with a cycle)
  size_t handoff_length{};                     // prompt length at the last hand-off
  size_t status_checks{};                      // CheckDecodeStatus calls (not in `calls`, which tests compare by suffix)
  std::vector<std::string> order;              // "drain", "status" and "reset" in the order the device saw them
  bool inflight() const { return inflight_; }  // a cycle was enqueued and its record was not consumed by WaitCycle
  bool running() const { return running_; }    // ... and it has not completed on the device yet (nothing synchronized)
  size_t ledger_length() const { return ledger_.Length(); }
  size_t slot_expected_prefill(size_t s) const { return slot_expected_prefill_.at(s); }
  int ledger_bank() const { return ledger_.Bank(); }
  size_t CallCount(const std::string& name) const { return std::count(calls.begin(), calls.end(), name); }
  const std::vector<int32_t>& slot_ingested(size_t s) const { return slot_ingested_.at(s); }

  // ---- fault injection ----
  bool fail_wait{};
  bool malformed_cycle_count{};
  bool single_drafter_forward{};  // one drafter execution proposes the whole block, as the DFlash drafter does
  bool context_healthy{true};
  bool fail_status_check{};  // every CheckDecodeStatus() of a started decode reports error bits
  size_t fail_cycle{};       // 1-based cycle of a decode that accumulates error bits when it completes (0 = none)
  // Positions at the end of the store that a verify step keeps free.
  int reserved_tail{Qwen4DecodeDevice::kReservedTail};
  // Several slots: slot -> 1-based batched cycle of that slot that leaves error bits in the slot when it completes.
  std::map<size_t, size_t> fail_slot_cycle;

  // ---- Qwen4DecodeDevice ----
  void MarkContextFailed() noexcept override { context_healthy = false; }
  bool ContextIsHealthy() const noexcept override { return context_healthy; }
  int Capacity() const override { return capacity_; }
  int ReservedTail() const override { return reserved_tail; }
  bool MtpEnabled() const override { return mtp_; }
  size_t MaxBatchSize() const override { return max_batch_size_; }
  bool PrefixCachingEnabled() const override { return prefix_caching && max_batch_size_ == 1; }

  struct PrefixState final : Qwen4PrefixState {
    explicit PrefixState(const ScriptedQwen4Device& device)
        : ledger{device.ledger_}, tokens{device.ingested}, pending{device.pending_} {}
    bool IsResident() const override { return resident; }
    Qwen4DecodeLedger ledger;
    std::vector<int32_t> tokens;
    int32_t pending;
    bool resident{true};
  };

  std::shared_ptr<const Qwen4PrefixState> CapturePrefix() override {
    calls.push_back("capture");
    if (max_prefix_snapshots == 0) return nullptr;
    if (fail_capture_allocation) throw std::bad_alloc{};
    prefix_snapshots_.erase(std::remove_if(prefix_snapshots_.begin(), prefix_snapshots_.end(),
                                           [](const auto& state) { return state.expired(); }),
                            prefix_snapshots_.end());
    while (prefix_snapshots_.size() >= max_prefix_snapshots) {
      if (auto state = prefix_snapshots_.front().lock()) state->resident = false;
      prefix_snapshots_.erase(prefix_snapshots_.begin());
    }
    if (fail_capture_after_eviction) throw std::bad_alloc{};
    if (refuse_capture_after_eviction) return nullptr;
    auto state = std::make_shared<PrefixState>(*this);
    prefix_snapshots_.push_back(state);
    return state;
  }

  void RestorePrefix(const Qwen4PrefixState& state, std::span<const int32_t> tokens) override {
    if (fail_restore) throw std::runtime_error("prefix transfer failed");
    const auto& prefix = dynamic_cast<const PrefixState&>(state);
    if (decoding_ || ledger_.Length() != 0 || !prefix.resident ||
        !std::equal(tokens.begin(), tokens.end(), prefix.tokens.begin(), prefix.tokens.end()))
      throw std::logic_error("invalid prefix restoration");
    ledger_ = prefix.ledger;
    ingested = prefix.tokens;
    pending_ = prefix.pending;
    restored_prefix_ = true;
    calls.push_back("restore:" + std::to_string(tokens.size()));
  }

  void Reset() override {
    calls.push_back("reset");
    order.push_back("reset");
    Complete();  // Reset() waits for every enqueued cycle...
    ledger_.Reset();
    ingested.clear();
    inflight_ = false;
    decoding_ = false;
    pending_ = -1;
    cycle_ = 0;
    expected_prefill_ = 0;
    restored_prefix_ = false;
    error_bits_ = 0;  // ...then clears the device state, error bits included
    for (size_t s = 0; s < max_batch_size_; ++s) {
      slot_error_bits_[s] = 0;
      slot_ledgers_[s].Reset();
      slot_ingested_[s].clear();
      slot_decoding_[s] = false;
      slot_pending_[s] = -1;
      slot_cycles_[s] = 0;
      slot_expected_prefill_[s] = 0;
    }
  }

  void ResetSlot(size_t slot_idx) override {
    calls.push_back("reset_slot:" + std::to_string(slot_idx));
    order.push_back("reset_slot:" + std::to_string(slot_idx));
    Complete();  // like the real device, the slot is cleared after the stream finished: its error bits are gone with it
    slot_error_bits_.at(slot_idx) = 0;
    slot_ledgers_.at(slot_idx).Reset();
    slot_ingested_.at(slot_idx).clear();
    slot_decoding_.at(slot_idx) = false;
    slot_pending_.at(slot_idx) = -1;
    slot_cycles_.at(slot_idx) = 0;
    slot_expected_prefill_.at(slot_idx) = 0;
    if (slot_idx == 0) {
      ledger_.Reset();
      ingested.clear();
      decoding_ = false;
      pending_ = -1;
      cycle_ = 0;
    }
  }

  void Drain() noexcept override {
    calls.push_back("drain");
    order.push_back("drain");
    Complete();  // the cycle in flight finishes, but its record stays unconsumed: inflight_ is not cleared
  }

  void ExpectPrefillTokens(size_t total_tokens) override {
    calls.push_back("expect:" + std::to_string(total_tokens));
    if (decoding_ || (ledger_.Length() != 0 && !restored_prefix_))
      throw std::logic_error("the prompt length was announced after its ingestion started");
    restored_prefix_ = false;
    expected_prefill_ = total_tokens;
    if (on_expect_prefill) on_expect_prefill(total_tokens);
  }

  // The prompt length of one slot is that slot's own state: announcing it never changes what another slot was told.
  void ExpectPrefillTokensSlot(size_t slot_idx, size_t total_tokens) override {
    calls.push_back("expect_slot:" + std::to_string(slot_idx) + ":" + std::to_string(total_tokens));
    if (slot_decoding_.at(slot_idx) || slot_ledgers_.at(slot_idx).Length() != 0) {
      throw std::logic_error("the prompt length was announced after its ingestion started");
    }
    slot_expected_prefill_.at(slot_idx) = total_tokens;
    if (on_expect_prefill_slot) on_expect_prefill_slot(slot_idx, total_tokens);
  }

  void HintNextPrefillPle(std::span<const int32_t> next_tokens, int32_t ctx0, int32_t ctx1) override {
    ple_hints.push_back(PrefillPleHint{
        std::vector<int32_t>(next_tokens.begin(), next_tokens.end()),
        ctx0,
        ctx1,
        prefill_totals.size() + slot_prefill_totals.size(),
    });
  }

  void PrefillChunk(std::span<const int32_t> tokens) override {
    calls.push_back("prefill:" + std::to_string(tokens.size()));
    if (decoding_) throw std::logic_error("prefill after decoding started");
    if (tokens.empty()) throw std::logic_error("empty prefill chunk");
    prefill_totals.push_back(expected_prefill_);
    ledger_.RequireRoom(tokens.size(), "the prompt", 3);
    if (dense_prefill) {
      ledger_.AdvancePrompt(tokens.size());
    } else {
      for (size_t i = 0; i < tokens.size();) {
        const size_t step = i + 1 < tokens.size() ? 2 : 1;
        ledger_.Advance(step);
        i += step;
      }
    }
    ingested.insert(ingested.end(), tokens.begin(), tokens.end());
    pending_ = TokenAt(ledger_.Length());
  }

  void PrefillChunkSlot(size_t slot_idx, std::span<const int32_t> tokens) override {
    calls.push_back("prefill_slot:" + std::to_string(slot_idx) + ":" + std::to_string(tokens.size()));
    if (slot_decoding_.at(slot_idx)) throw std::logic_error("prefill after decoding started");
    if (tokens.empty()) throw std::logic_error("empty prefill chunk");
    slot_prefill_totals.emplace_back(slot_idx, slot_expected_prefill_.at(slot_idx));
    auto& sl = slot_ledgers_.at(slot_idx);
    sl.RequireRoom(tokens.size(), "the prompt", 3);
    if (dense_prefill) {
      sl.AdvancePrompt(tokens.size());
    } else {
      for (size_t i = 0; i < tokens.size();) {
        const size_t step = i + 1 < tokens.size() ? 2 : 1;
        sl.Advance(step);
        i += step;
      }
    }
    slot_ingested_.at(slot_idx).insert(slot_ingested_.at(slot_idx).end(), tokens.begin(), tokens.end());
    slot_pending_.at(slot_idx) = TokenAt(sl.Length());
    if (slot_idx == 0) {
      ledger_ = sl;
      ingested = slot_ingested_[0];
      pending_ = slot_pending_[0];
    }
  }

  // Records one entry per batched contiguous run, then ingests every slot like PrefillChunkSlot.
  void PrefillChunksContiguous(size_t first_slot, std::span<const std::span<const int32_t>> chunks) override {
    calls.push_back("prefill_batch:" + std::to_string(first_slot) + ":" + std::to_string(chunks.size()) + ":" +
                    std::to_string(chunks.empty() ? 0 : chunks[0].size()));
    Qwen4DecodeDevice::PrefillChunksContiguous(first_slot, chunks);
  }

  int32_t PendingToken() const override { return pending_; }
  int32_t PendingTokenSlot(size_t slot_idx) const override { return slot_pending_.at(slot_idx); }
  size_t PrefillChunkTokens() const override { return preferred_chunk; }

  void BeginDecode(bool run_cycle) override {
    calls.push_back(std::string("begin:") + (run_cycle ? "1" : "0"));
    if (decoding_) throw std::logic_error("decoding already started");
    if (ledger_.Length() == 0) throw std::logic_error("BeginDecode before the prompt was ingested");
    decoding_ = true;
    expected_prefill_ = 0;
    if (run_cycle && dense_prefill) {
      if (ingested.size() != ledger_.Length()) throw std::logic_error("hand-off before every chunk was ingested");
      ++handoffs;
      handoff_length = ledger_.Length();
    }
    if (run_cycle) Enqueue();
  }

  void BeginDecodeSlot(size_t slot_idx, bool want_more) override {
    calls.push_back("begin_slot:" + std::to_string(slot_idx) + ":" + (want_more ? "1" : "0"));
    if (slot_decoding_.at(slot_idx)) throw std::logic_error("decoding already started");
    if (slot_ledgers_.at(slot_idx).Length() == 0) throw std::logic_error("BeginDecodeSlot before prompt was ingested");
    slot_decoding_.at(slot_idx) = true;
    slot_expected_prefill_.at(slot_idx) = 0;  // spent, like the single-slot BeginDecode()
    slot_draft_shared_.at(slot_idx) = false;
    if (slot_idx == 0) decoding_ = true;
    if (want_more && dense_prefill) {
      ++handoffs;
      handoff_length = slot_ledgers_.at(slot_idx).Length();
    }
  }

  void EnqueueBatchDecode(std::span<const size_t> active_slots) override {
    if (active_slots.empty()) return;
    if (max_batch_size_ == 1 && active_slots.size() == 1 && active_slots[0] == 0) {
      if (!decoding_) throw std::logic_error("a cycle was enqueued before decoding began");
      Enqueue();
      return;
    }
    calls.push_back("enqueue_batch:" + std::to_string(active_slots.size()));
    for (size_t s : active_slots) {
      // The real device runs a verify step from the pending token of a slot whose prompt was ingested and handed off.
      if (!slot_decoding_.at(s)) throw std::logic_error("a batched cycle was enqueued for a slot that is not decoding");
      slot_ledgers_.at(s).RequireRoom(static_cast<size_t>(drafts_) + 1, "the next verify step");
      ++slot_cycles_.at(s);
    }
    inflight_ = true;
    running_ = true;
    batch_slots_.assign(active_slots.begin(), active_slots.end());
    ++cycles_enqueued;
  }

  void WaitBatchDecode(std::span<const size_t> active_slots,
                       std::span<Qwen4CycleRecord> records) override {
    calls.push_back("wait_batch:" + std::to_string(active_slots.size()));
    if (fail_wait) throw std::runtime_error("injected device failure");
    if (!inflight_) throw std::logic_error("no batch cycle in flight");
    Complete();
    inflight_ = false;
    for (size_t i = 0; i < active_slots.size(); ++i) {
      const size_t s = active_slots[i];
      const auto own = slot_accepted_counts_.find(s);
      records[i] = ScriptedRecord(slot_ledgers_.at(s).Length(), slot_cycles_.at(s),
                                  own != slot_accepted_counts_.end() ? own->second : accepted_counts_, s);
      records[i].draft_forward_shared = single_drafter_forward && slot_draft_shared_[s];
      size_t first = s;
      while (first > 0 && std::find(active_slots.begin(), active_slots.end(), first - 1) != active_slots.end()) --first;
      records[i].target_forward_group = first;
    }
  }

  void AdvanceBatchDecode(std::span<const size_t> active_slots,
                          std::span<const Qwen4CycleRecord> records,
                          std::span<const Qwen4DecodeContinuation> continuation,
                          bool defer_next_cycle) override {
    if (inflight_) throw std::logic_error("advance with a cycle still in flight");
    std::vector<size_t> next_slots;
    for (size_t i = 0; i < active_slots.size(); ++i) {
      const size_t s = active_slots[i];
      slot_ledgers_.at(s).Advance(records[i].TokenCount());
      slot_ledgers_.at(s).CheckDeviceLength(records[i].new_length);
      slot_pending_.at(s) = static_cast<int32_t>(records[i].new_pending);
      if (s == 0) {
        ledger_ = slot_ledgers_[0];
        pending_ = slot_pending_[0];
      }
      if (continuation[i] == Qwen4DecodeContinuation::LookAhead) {
        slot_draft_shared_[s] = !defer_next_cycle;
        next_slots.push_back(s);
      }
    }
    calls.push_back("advance_batch:" + std::to_string(next_slots.size()) + (defer_next_cycle ? ":deferred" : ""));
    if (!defer_next_cycle && !next_slots.empty()) {
      EnqueueBatchDecode(next_slots);
    }
  }

  Qwen4CycleRecord WaitCycle() override {
    calls.push_back("wait");
    if (fail_wait) throw std::runtime_error("injected device failure");
    if (!inflight_) throw std::logic_error("no cycle in flight");
    Complete();
    inflight_ = false;
    if (fail_cycle != 0 && cycle_ == fail_cycle) throw std::runtime_error("injected device validation failure");
    if (malformed_cycle_count) {
      Qwen4CycleRecord record;
      record.accepted_count = 100;
      record.proposed_count = 100;
      return record;
    }
    return ScriptedRecord(ledger_.Length(), cycle_, accepted_counts_);
  }

  void Advance(const Qwen4CycleRecord& record, bool want_more) override {
    calls.push_back(std::string("advance:") + (want_more ? "1" : "0"));
    if (inflight_) throw std::logic_error("advance with a cycle still in flight");
    ledger_.Advance(record.TokenCount());
    ledger_.CheckDeviceLength(record.new_length);
    pending_ = static_cast<int32_t>(record.new_pending);
    if (want_more) Enqueue();
  }

  void CheckDecodeStatus() override {
    ++status_checks;
    order.push_back("status");
    if (max_batch_size_ > 1) {
      Complete();
      for (size_t s = 0; s < max_batch_size_; ++s) {
        if (slot_decoding_[s] && (fail_status_check || slot_error_bits_[s] != 0)) {
          throw std::runtime_error("injected device error bits in slot " + std::to_string(s));
        }
      }
      return;
    }
    if (!decoding_) return;  // like the real device: nothing to check before the decode started
    Complete();              // it synchronizes the stream itself, also while a cycle is in flight or its record unconsumed
    if (fail_status_check || error_bits_ != 0) throw std::runtime_error("injected device error bits");
  }

 private:
  bool restored_prefix_{};
  std::vector<std::weak_ptr<PrefixState>> prefix_snapshots_;
  // The bank ring of the fold keeps one bank more than the rows of a verify; a verify of more than 4 rows ping-pongs
  // between two banks (the compact replay).
  void ConfigureLedger(Qwen4DecodeLedger& ledger) const {
    if (drafts_ > 3) {
      ledger.SetCompactPingPong(true, drafts_ + 1);
    } else {
      ledger.SetNumBanks(drafts_ + 2);
    }
  }

  // The record of the cycle that verifies at `length` committed tokens, the 1-based `cycle` of its decode: it accepts
  // the next entry of `accepted_counts` (cycled) of the drafts, or the legacy single draft named by `accept_pattern`
  // when there are none. The slots of a batched cycle build theirs from their own length and cycle count.
  Qwen4CycleRecord ScriptedRecord(size_t length, size_t cycle, const std::vector<int>& accepted_counts,
                                  size_t slot = 0) const {
    Qwen4CycleRecord record;
    const auto sampler = samplers.find(slot);
    if (!tree_parents_.empty()) return TreeRecord(length, slot);
    if (sampler != samplers.end() && sampler->second) {
      const auto cb = sampled_draft_callbacks.find(slot);
      auto draft_tokens = sampled_draft_tokens;
      auto draft_indices = sampled_draft_dist_indices;
      auto draft_probs = sampled_draft_dist_probs;
      if (sample_proposal && cb != sampled_draft_callbacks.end() && cb->second)
        sample_proposal(slot, cb->second, draft_tokens, draft_indices, draft_probs);
      if (!draft_tokens.empty() && cb != sampled_draft_callbacks.end() && cb->second) {
        const size_t k = std::min<size_t>(draft_tokens.size(), 7);
        std::array<int64_t, 8> preds{};
        int accepted = 0;
        bool ended_early = false;
        for (size_t j = 0; j < k; ++j) {
          std::span<const int32_t> qi;
          std::span<const float> qp;
          if (j < draft_indices.size() && j < draft_probs.size()) {
            qi = draft_indices[j];
            qp = draft_probs[j];
          }
          const auto v = cb->second.verify_draft(sampled_logits, draft_tokens[j], qi, qp);
          preds[j] = v.token;
          if (!v.accepted || v.is_stop) {
            ended_early = true;
            break;
          }
          ++accepted;
        }
        if (!ended_early) preds[k] = sampler->second(sampled_logits);
        const size_t step = static_cast<size_t>(accepted + 1);
        record.pred0 = preds[0];
        record.pred1 = preds[1];
        record.pred2 = preds[2];
        record.pred3 = preds[3];
        record.pred4 = preds[4];
        record.pred5 = preds[5];
        record.pred6 = preds[6];
        record.pred7 = preds[7];
        record.accepted = accepted > 0;
        record.accepted_count = accepted;
        record.proposed_count = static_cast<int>(k);
        record.draft_forward_count = 1;
        record.new_pending = preds[step - 1];
        record.new_length = static_cast<int64_t>(length + step);
        return record;
      }
      record.pred0 = record.new_pending = sampler->second(sampled_logits);
      record.new_length = static_cast<int64_t>(length + 1);
      record.proposed_count = record.draft_forward_count = 0;
      return record;
    }
    size_t accepted_drafts = 0;
    if (accepted_counts.empty()) {
      record.accepted = mtp_ && accept_pattern[(cycle - 1) % accept_pattern.size()];  // the legacy single-draft flag
      accepted_drafts = record.accepted ? 1 : 0;
    } else {
      accepted_drafts = mtp_ ? static_cast<size_t>(accepted_counts[(cycle - 1) % accepted_counts.size()]) : 0;
      record.accepted = accepted_drafts > 0;
      record.accepted_count = static_cast<int>(accepted_drafts);
    }
    record.proposed_count = mtp_ ? drafts_ : 1;
    record.draft_forward_count = single_drafter_forward ? 1 : record.proposed_count;
    if (draft_forward_override >= 0) record.draft_forward_count = draft_forward_override;
    // Rows after the first mismatch are meaningless; the cycle commits the accepted drafts and one token more.
    const size_t step = accepted_drafts + 1;
    const std::array<int64_t*, 8> predictions{
        &record.pred0, &record.pred1, &record.pred2, &record.pred3,
        &record.pred4, &record.pred5, &record.pred6, &record.pred7};
    for (size_t i = 0; i < predictions.size(); ++i) {
      *predictions[i] = i < step ? TokenAt(length + 1 + i) : -7;
    }
    if (record.TokenCount() != step) throw std::logic_error("the scripted record disagrees with its own token count");
    record.new_pending = *predictions[step - 1];
    record.new_length = static_cast<int64_t>(length + step);
    return record;
  }

  Qwen4CycleRecord TreeRecord(size_t length, size_t slot) const {
    const auto sampler = samplers.find(slot);
    const bool sampled = sampler != samplers.end() && sampler->second;
    const auto callbacks = sampled_draft_callbacks.find(slot);
    size_t position = length;
    const auto walk = WalkQwen4Tree(
        tree_parents_, token_budget_,
        [&](int, std::span<const int> children, int& accepted) {
          ++position;
          const int32_t token = sampled ? sampler->second(sampled_logits) : TokenAt(position);
          for (size_t c = 0; c < children.size() && accepted < 0; ++c) {
            if (tree_tokens_[static_cast<size_t>(children[c])] == token) accepted = static_cast<int>(c);
          }
          return token;
        },
        sampled && callbacks != sampled_draft_callbacks.end() ? callbacks->second.ends_turn : nullptr);
    Qwen4CycleRecord record;
    const std::array<int64_t*, 8> predictions{
        &record.pred0, &record.pred1, &record.pred2, &record.pred3,
        &record.pred4, &record.pred5, &record.pred6, &record.pred7};
    for (size_t i = 0; i < walk.tokens.size(); ++i) *predictions[i] = walk.tokens[i];
    record.accepted_count = static_cast<int>(walk.path.size()) - 1;
    record.accepted = record.accepted_count > 0;
    record.proposed_count = static_cast<int>(tree_parents_.size()) - 1;
    record.new_pending = walk.tokens.back();
    record.new_length = static_cast<int64_t>(length + walk.path.size());
    record.tree = walk.verification;
    return record;
  }

  void Enqueue() {
    ledger_.RequireRoom(static_cast<size_t>(drafts_) + 1, "the next verify step");
    inflight_ = true;
    running_ = true;
    ++cycle_;
    ++cycles_enqueued;
  }

  // The stream was synchronized: the cycle that was running completes and leaves its validation bits behind.
  void Complete() {
    if (!running_) return;
    running_ = false;
    if (fail_cycle != 0 && cycle_ == fail_cycle) error_bits_ |= 2;
    for (const size_t s : batch_slots_) {
      const auto failing = fail_slot_cycle.find(s);
      if (failing != fail_slot_cycle.end() && slot_cycles_.at(s) == failing->second) slot_error_bits_.at(s) |= 2;
    }
    batch_slots_.clear();
  }

  int capacity_;
  bool mtp_;
  int drafts_{1};
  std::vector<int32_t> tree_tokens_;  // SetTree
  std::vector<int32_t> tree_parents_;
  size_t token_budget_{8};
  std::vector<int> accepted_counts_;
  std::map<size_t, std::vector<int>> slot_accepted_counts_;  // SetSlotAcceptedCounts: a slot's own pattern
  size_t max_batch_size_{1};
  Qwen4DecodeLedger ledger_;
  std::vector<Qwen4DecodeLedger> slot_ledgers_;
  std::vector<std::vector<int32_t>> slot_ingested_;
  std::vector<bool> slot_decoding_;
  std::vector<int32_t> slot_pending_;
  std::vector<size_t> slot_cycles_;
  std::vector<int64_t> slot_error_bits_;  // the ctl[5] word of every slot
  std::vector<size_t> batch_slots_;       // the slots of the batched cycle that is running
  bool inflight_{};
  bool running_{};
  bool decoding_{};
  int32_t pending_{-1};
  size_t cycle_{};
  int64_t error_bits_{};
  size_t expected_prefill_{};                  // ExpectPrefillTokens: device-local, dropped by Reset() and BeginDecode()
  std::vector<size_t> slot_expected_prefill_;  // ExpectPrefillTokensSlot: per slot, dropped by Reset(), ResetSlot() and BeginDecodeSlot()
  std::vector<bool> slot_draft_shared_;
};

}  // namespace Generators::test
